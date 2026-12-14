"""Matched, independent low-rank continuations of the verified final checkpoint."""
import argparse
import hashlib
import json
import random
from pathlib import Path

from join_data import build, digest
from budgets import WEIGHTS
from infer import SYSTEM

SEED=35
ARMS=["ordinary","join"]
CONFIG=dict(seed=SEED,rank=8,alpha=16,learning_rate=.00015,epochs=2,batch=2,
            accumulation=4,output_budget=128,modules=["q_proj","v_proj","in_proj_qkv"])


def main():
    import torch
    from torch import nn
    from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer
    from accelerate import init_empty_weights
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("base","final","work"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.smoke:
        a.work=a.work/"smoke"
    a.work.mkdir(exist_ok=True,parents=True)
    with a.final.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==WEIGHTS["lora"]
    parts=build()
    if a.smoke:
        parts={k:v[:8] for k,v in parts.items()}
    receipt=dict(settings=CONFIG,weight=WEIGHTS["lora"],inputs={k:digest(v) for k,v in parts.items()},
                 script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),torch=str(torch.__version__),
                 transformers=__import__("transformers").__version__,smoke=a.smoke)
    manifest=a.work/"design.json"
    if manifest.exists():
        assert json.loads(manifest.read_text())==receipt
    else:
        manifest.write_text(json.dumps(receipt,indent=2)+"\n")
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

    torch.manual_seed(SEED)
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
    initial=snapshot()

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
        return model(input_ids=ids,attention_mask=mask,labels=padded(1,-100),use_cache=False).loss
    def train(arm):
        restore(initial)
        torch.manual_seed(SEED)
        optimizer=torch.optim.AdamW(params.values(),lr=CONFIG["learning_rate"])
        best=float("inf")
        log=[]
        for epoch in (1,2):
            order=parts[arm].copy()
            random.Random(SEED+epoch).shuffle(order)
            model.train()
            for start in range(0,len(order),8):
                optimizer.zero_grad(set_to_none=True)
                for offset in range(start,start+8,2):
                    val=loss(order[offset:offset+2])/4
                    if not torch.isfinite(val):
                        raise ValueError("Nonfinite training loss")
                    val.backward()
                nn.utils.clip_grad_norm_(list(params.values()),1.0)
                optimizer.step()
            model.eval()
            with torch.no_grad():
                losses=[float(loss([r])) for r in parts["dev"]]
            avg=sum(losses)/len(losses)
            log.append(avg)
            print(arm,epoch,avg,flush=True)
            if avg<best:
                best=avg
                chosen=snapshot()
        assert any(not torch.equal(chosen[k],initial[k]) for k in params)
        return chosen,log

    selection={}
    for arm in ARMS:
        dest=a.work/(arm+".pt")
        if not dest.exists():
            weights,log=train(arm)
            torch.save(dict(weights=weights,log=log),dest.with_suffix(".tmp"))
            dest.with_suffix(".tmp").replace(dest)
        log=torch.load(dest,weights_only=True)["log"]
        selection[arm]=dict(dev_loss=log,epoch=log.index(min(log))+1)
    (a.work/"selection.json").write_text(json.dumps(selection,indent=2)+"\n")

    model.eval()
    for arm in ["final",*ARMS]:
        out=a.work/(arm+".jsonl")
        if out.exists():
            continue
        restore(initial if arm=="final" else torch.load(a.work/(arm+".pt"),weights_only=True)["weights"])
        with out.with_suffix(".part").open("w",encoding="utf8") as f,torch.inference_mode():
            for start in range(0,len(parts["test"]),8):
                rows=parts["test"][start:start+8]
                x=tok([prompt(r) for r in rows],return_tensors="pt",padding=True,add_special_tokens=False).to("cuda")
                end=model.generation_config.eos_token_id
                stops=sorted(set([tok.eos_token_id]+(end if isinstance(end,list) else [end]))-{None})
                ids=model.generate(**x,max_new_tokens=128,do_sample=False,repetition_penalty=1.08,
                           no_repeat_ngram_size=5,eos_token_id=stops,pad_token_id=pad)
                for r,seq in zip(rows,ids[:,x.input_ids.shape[1]:].tolist()):
                    n=next((i for i,t in enumerate(seq) if t in stops),len(seq))
                    print(json.dumps(dict(id=r["id"],answer=tok.decode(seq[:n],skip_special_tokens=True),
                        truncated=n==128)),file=f)
        out.with_suffix(".part").replace(out)
        print("Completed",arm,flush=True)


if __name__=="__main__":
    main()
