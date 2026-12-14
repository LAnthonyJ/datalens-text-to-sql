"""Matched, independent low-rank continuations of the verified final checkpoint."""
import argparse
import hashlib
import json
import random
from pathlib import Path

from join_data import build as training_data, digest
from mix_data import build, select, grade, ARMS, SEEDS
from collections import Counter
from budgets import WEIGHTS
from infer import SYSTEM


CONFIG=dict(rank=8,alpha=16,learning_rate=.00015,updates=40,tokens=10240,
            output_budget=128,modules=["q_proj","v_proj","in_proj_qkv"])

def pack_examples(rows, sizes, total, rng):
    # Only sample whole answers. Choose from the least used feasible items first.
    if not total: return []
    lengths=sorted(set(sizes[r["id"]] for r in rows))
    possible=[True]
    for rem in range(1,total+1):
        possible.append(any(rem>=i and possible[rem-i] for i in lengths))
    assert possible[-1]
    items=[]; used=Counter()
    while total:
        ok={x for x in lengths if total>=x and possible[total-x]}
        pool=[r for r in rows if sizes[r['id']] in ok]
        n=min(used[r['id']] for r in pool)
        row=rng.choice([r for r in pool if used[r['id']]==n])
        items.append(row); used[row['id']]+=1
        total-=sizes[row["id"]]
    return items

def schedule(seed,arm,train,sizes):
    rng=random.Random(seed)
    # Both 50% schedules use identical multisets across the full run.
    rates=[25,75] if arm in ('p50','ramp') else [int(arm[1:])]*2
    batches=[]
    for rate in rates:
        j=5120*rate//100
        rows=pack_examples(train["ordinary"],sizes,5120-j,rng)+pack_examples(train["join"],sizes,j,rng)
        rng.shuffle(rows)
        batches.append(rows)
    if arm=='p50':
        rows=batches[0]+batches[1]; rng.shuffle(rows)
        batches=[rows[:len(rows)//2],rows[len(rows)//2:]]
    steps=[]
    for rows in batches:
        # Greedily balance answer tokens within each 20-step block.
        parts=[[] for _ in range(20)]; counts=[0]*20
        for row in rows:
            slot=counts.index(min(counts)); parts[slot].append(row)
            counts[slot]+=sizes[row['id']]
        assert min(counts)>0
        steps+=parts
    assert len(steps)==40
    return steps

def save(path,record):
    stage=path.with_suffix('.tmp')
    stage.write_text(json.dumps(record,separators=(',',':'))+'\n',encoding='utf8')
    stage.replace(path)

def main():
    import torch
    from torch import nn
    from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer
    from accelerate import init_empty_weights
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("base","final","work"):
        p.add_argument("--"+key,type=Path,required=True)

    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    with a.final.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==WEIGHTS["lora"]
    parts=build()
    train=training_data()
    receipt=dict(settings=CONFIG,weight=WEIGHTS["lora"],inputs={k:digest(v) for k,v in parts.items()},
        code={x:hashlib.sha256((Path(__file__).parent/x).read_text().encode()).hexdigest()
              for x in ["mixed.py","mix_data.py","join_data.py"]},
        torch=str(torch.__version__),transformers=__import__("transformers").__version__,
        device=torch.cuda.get_device_name())
    manifest=a.work/"design.json"
    if manifest.exists():assert json.loads(manifest.read_text())==receipt
    else:save(manifest,receipt)
    tok=AutoTokenizer.from_pretrained(a.base,local_files_only=True,padding_side="left")
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    cfg=AutoConfig.from_pretrained(a.base,local_files_only=True).get_text_config()
    with init_empty_weights():
        model=AutoModelForCausalLM.from_config(cfg,dtype=torch.bfloat16)
    state=torch.load(a.final,weights_only=True,map_location="cpu",mmap=True)
    model.load_state_dict(state,strict=True,assign=True)
    del state
    model.tie_weights()
    model.requires_grad_(False).to("cuda",dtype=torch.bfloat16)

    class Additive(nn.Module):
        def __init__(self,base):
            super().__init__()
            self.base=base
            self.low=nn.Linear(base.in_features,CONFIG["rank"],bias=False,device="cuda")
            self.up=nn.Linear(CONFIG["rank"],base.out_features,bias=False,device="cuda")
            nn.init.zeros_(self.up.weight)
        def forward(self,x):
            update=self.up(self.low(x.float()))*(CONFIG["alpha"]/CONFIG["rank"])
            return self.base(x)+update.to(x.dtype)

    torch.manual_seed(35)
    for name,m in list(model.named_modules()):
        if name.split(".")[-1] in CONFIG["modules"] and isinstance(m,nn.Linear):
            model.set_submodule(name,Additive(m))
    params={k:v for k,v in model.named_parameters() if v.requires_grad}
    assert len(params)>0
    print("Adapter parameters",sum(p.numel() for p in params.values()),flush=True)

    def snapshot():
        return {k:v.detach().cpu().clone() for k,v in params.items()}
    @torch.no_grad()
    def restore(weights):
        assert set(params)==set(weights)
        for k,v in params.items():
            v.copy_(weights[k])


    def prompt(r):
        return tok.apply_chat_template([{"role":"system","content":SYSTEM},{"role":"user","content":r["prompt"]}],
            tokenize=False,add_generation_prompt=True,enable_thinking=False)

    def example(r):
        x=tok(prompt(r),add_special_tokens=False).input_ids
        y=tok(r["sql"],add_special_tokens=False).input_ids+[tok.eos_token_id]
        return (x+y,[-100]*len(x)+y)
    def loss(rows):
        seq=[example(r) for r in rows]
        width=max(len(x) for x,_ in seq)
        def padded(k,val):
            return torch.tensor([xy[k]+[val]*(width-len(xy[k])) for xy in seq],device="cuda")
        ids=padded(0,pad)
        mask=torch.tensor([[1]*len(x)+[0]*(width-len(x)) for x,_ in seq],device="cuda")
        # The next-token objective is unchanged. Avoid projecting ignored prompts into the vocabulary.
        hidden=model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
        labels=padded(1,-100)[:,1:]
        active=labels.ne(-100)
        logits=model.lm_head(hidden[:,:-1][active])
        return torch.nn.functional.cross_entropy(logits.float(),labels[active])
    all_rows=train['ordinary']+train['join']
    sizes={r['id']:len(example(r)[0])-len(tok(prompt(r),add_special_tokens=False).input_ids) for r in all_rows}
    ordinary={r['id'] for r in train['ordinary']}
    def infer(tag,part):
        out=a.work/(part+"-"+tag+".jsonl")
        rows=parts[part]
        model.eval()
        if not out.exists():
            print('Generating',part,tag,flush=True)
            with out.with_suffix(".part").open("w",encoding="utf8") as f,torch.inference_mode():
                for start in range(0,len(rows),12):
                    chunk=rows[start:start+12]
                    x=tok([prompt(r) for r in chunk],return_tensors="pt",padding=True,add_special_tokens=False).to("cuda")
                    end=model.generation_config.eos_token_id
                    stops=sorted(set([tok.eos_token_id]+(end if isinstance(end,list) else [end]))-{None})
                    ids=model.generate(**x,max_new_tokens=128,do_sample=False,repetition_penalty=1.08,
                            no_repeat_ngram_size=5,eos_token_id=stops,pad_token_id=pad)
                    for r,seq in zip(chunk,ids[:,x.input_ids.shape[1]:].tolist()):
                        n=next((i for i,t in enumerate(seq) if t in stops),len(seq))
                        print(json.dumps(dict(id=r["id"],answer=tok.decode(seq[:n],skip_special_tokens=True),
                              tokens=min(len(seq),n+1),truncated=n==128)),file=f)
            out.with_suffix(".part").replace(out)
        saved=[json.loads(line) for line in out.read_text(encoding="utf8").splitlines()]
        assert [r["id"] for r in rows]==[r["id"] for r in saved]
        hits=[0,0]
        for row,q in zip(rows,saved):
            hits[int(row["multi"])]+=grade(row,q['answer'])[0]
        print(part,tag,hits,flush=True)
        return hits

    initial=snapshot()
    results={'final':infer("final","dev")}
    for arm in ARMS:results[arm]=[0,0]
    for seed in SEEDS:
        torch.manual_seed(seed)
        for m in model.modules():
            if isinstance(m,Additive):
                m.low.reset_parameters(); nn.init.zeros_(m.up.weight)
        init=snapshot()
        for arm in ARMS:
            tag=arm+"-"+str(seed)
            dest=a.work/(tag+".pt")
            if not dest.exists():
                steps=schedule(seed,arm,train,sizes)
                restore(init); torch.manual_seed(seed)
                optimizer=torch.optim.AdamW(params.values(),lr=CONFIG["learning_rate"])
                model.train(); log=[]
                for i,rows in enumerate(steps):
                    optimizer.zero_grad(set_to_none=True)
                    total=sum(sizes[r["id"]] for r in rows)
                    for start in range(0,len(rows),2):
                        micro=rows[start:start+2]
                        val=loss(micro)*sum(sizes[r["id"]] for r in micro)/total
                        if not torch.isfinite(val):raise ValueError('Nonfinite loss')
                        val.backward()
                    nn.utils.clip_grad_norm_(list(params.values()),1.0)
                    optimizer.step()
                    log.append([[r["id"],sizes[r["id"]],len(example(r)[0])-sizes[r["id"]]] for r in rows])
                    if (i+1)%10==0 or i==0:
                        print(tag,"step",i+1,"MiB",torch.cuda.max_memory_allocated()//2**20,flush=True)
                flat=[r for batch in log for r in batch]
                assert sum(n for _,n,_ in flat)==10240
                assert sum(n for k,n,_ in flat if k not in ordinary)==10240*(50 if arm=="ramp" else int(arm[1:]))//100
                save(a.work/(tag+".json"),log)
                torch.save(snapshot(),dest.with_suffix(".tmp"))
                dest.with_suffix(".tmp").replace(dest)
                del optimizer
            restore(torch.load(dest,weights_only=True,map_location="cpu"))
            hits=infer(tag,"dev")
            results[arm]=[a+b for a,b in zip(results[arm],hits)]
    frozen=dict(counts=results,selected=select(results))
    path=a.work/"selection.json"
    if path.exists():assert json.loads(path.read_text())==frozen
    else:save(path,frozen)
    print('Locked',frozen,flush=True)
    restore(initial);infer("final","test")
    for seed in SEEDS:
        for arm in ARMS:
            tag=arm+"-"+str(seed)
            restore(torch.load(a.work/(tag+".pt"),weights_only=True,map_location="cpu"))
            infer(tag,"test")
if __name__=="__main__":main()
