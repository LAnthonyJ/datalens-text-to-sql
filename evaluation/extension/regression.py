"""Diagnostic only. Replay one predetermined training seed on the older benchmarks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from budgets import WEIGHTS,DOMAIN,HERE
from join_data import build
from mix_data import grade
from infer import SYSTEM,write_atomic

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def items(path):
    return list(map(json.loads,path.read_text(encoding='utf-8-sig').splitlines()))

def load_model(a,tag):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from accelerate import init_empty_weights
    cfg=AutoConfig.from_pretrained(a.base,local_files_only=True).get_text_config()
    tok=AutoTokenizer.from_pretrained(a.base,padding_side="left",local_files_only=True)
    with init_empty_weights():
        model=AutoModelForCausalLM.from_config(cfg,dtype=torch.bfloat16)
    model.load_state_dict(torch.load(a.final,mmap=True,weights_only=True,map_location="cpu"),assign=True,strict=True)
    model.tie_weights()
    model.requires_grad_(False).to("cuda",dtype=torch.bfloat16).eval()
    if tag!="final":
        weights=torch.load(a.mixed/(tag+'.pt'),map_location="cuda",weights_only=True)
        def add(low,up):
            def apply(module,args,out):
                x=torch.nn.functional.linear(args[0].float(),low)
                return out+(torch.nn.functional.linear(x,up)*2).to(out.dtype)
            return apply
        for name,layer in model.named_modules():
            if name.split('.')[-1] in ('q_proj','v_proj','in_proj_qkv') and isinstance(layer,torch.nn.Linear):
                layer.register_forward_hook(add(weights.pop(name+'.low.weight'),weights.pop(name+'.up.weight')))
        assert not weights
    return model,tok

def generate(a,tag,packs):
    import torch
    model,tok=load_model(a,tag)
    eos=model.generation_config.eos_token_id
    stops=sorted({tok.eos_token_id,*(eos if isinstance(eos,list) else [eos])}-{None})
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for task,rows in packs.items():
        out=a.out/task
        out.mkdir(exist_ok=True)
        batch=8 if task=='prior' else 16
        for i in range(0,len(rows),batch):
            group=rows[i:i+batch]
            if all((out/(r['id']+'.json')).exists() for r in group):continue
            valid=[]
            for r in group:
                prompt=tok.apply_chat_template([dict(role="system",content=SYSTEM),dict(role="user",content=r['prompt'])],
                    tokenize=False,add_generation_prompt=True,enable_thinking=False)
                ids=tok(prompt,add_special_tokens=False).input_ids
                if len(ids)>4096:write_atomic(out/(r['id']+'.json'),dict(id=r['id'],answer='',status='input_limit'))
                else:valid.append((r,ids))
            if not valid:continue
            x=tok.pad([dict(input_ids=v) for _,v in valid],return_tensors="pt").to("cuda")
            with torch.inference_mode():
                output=model.generate(**x,max_new_tokens=128,do_sample=False,repetition_penalty=1.08,
                       no_repeat_ngram_size=5,eos_token_id=stops,pad_token_id=pad)
            for (r,_),seq in zip(valid,output[:,x.input_ids.shape[1]:].tolist(),strict=True):
                n=next((j for j,t in enumerate(seq) if t in stops),len(seq))
                write_atomic(out/(r['id']+'.json'),dict(id=r['id'],answer=tok.decode(seq[:n],skip_special_tokens=True),
                      status='length' if n==128 else 'ok'))
            if i%128==0:print(task,i,len(rows),flush=True)

def score(a,tag,packs):
    b=a.out/'business.jsonl'
    if not b.exists():
        subprocess.run([sys.executable,str(DOMAIN/'sql_cases.py'),'--pack',str(DOMAIN/'confirm-db.json'),
                        '--answers',str(a.out/'confirm-b'),'--out',str(b)],check=True)
    subprocess.run([sys.executable,str(HERE/'score_spider.py'),'--archive',str(a.source/'spider-original.zip'),
                    '--evaluator',str(a.source/'test-suite-sql-eval'),'--fixtures',str(a.source/'official-suite'),
                    '--answers',str(a.out/'spider'),'--out',str(a.out/'spider-graded')],check=True)
    with (HERE/'matched.tsv').open(encoding='utf8') as f:
        base={(r['task'],r['id']):int(r['passed']) for r in csv.DictReader(f,delimiter='\t')
              if r['arm']=='lora' and r['cap']=='128'}
    prior=items(HERE/'join/final.jsonl')
    report=[]
    for row,old in zip(packs['prior'],prior,strict=True):
        key=row['id']
        assert old['id']==key
        before=grade(row,old['answer'])[0]
        answer=read(a.out/'prior'/(key+'.json'))
        after=grade(row,answer['answer'])[0]
        report.append(['prior',key,tag,before,after])
    for rec in items(b):
        k=rec['id']
        report.append(['confirm-b',k,tag,base['confirm-b',k],int(rec['passed'])])
    for row in packs['spider']:
        k=row['id']
        current=read(a.out/'spider-graded'/(k+'.json'))
        report.append(['spider',k,tag,base['spider',k],int(current['passed'])])
    assert len(report)==len({(x[0],x[1]) for x in report})==1610
    with (a.out/'regression.tsv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['suite','id','selected','original','continued']);w.writerows(report)
    for task in packs:
        rows=[r for r in report if r[0]==task]
        print(task,len(rows),sum(r[3] for r in rows),sum(r[4] for r in rows))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('base','final','mixed','source','out'):p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--score-only',action='store_true')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    selected=read(a.mixed/'selection.json')['selected']
    tag=selected+'-35' if selected!='final' else selected
    manifests=read(HERE/'manifests.json')
    assert digest(a.final)==WEIGHTS['lora']
    packs={'prior':build()['test']}
    for task in ['confirm-b','spider']:
        src=a.source/(task+'.jsonl')
        expected=manifests[task+'-lora-128']['manifest']
        assert digest(src)==expected['inputs'] and expected['prompt']==SYSTEM
        for fname,field in [('tokenizer.json','tokenizer'),('config.json','config'),('chat_template.jinja','template')]:
            assert digest(a.base/fname)==expected[field]
        packs[task]=items(src)
    signature={'selected':tag,'script':hashlib.sha256(Path(__file__).read_text(encoding='utf8').encode()).hexdigest(),
               'adapter':digest(a.mixed/(tag+'.pt')) if selected!='final' else None}
    file=a.out/'run.json'
    if file.exists():assert read(file)==signature
    else:write_atomic(file,signature)
    if a.score_only:score(a,tag,packs)
    else:generate(a,tag,packs)
if __name__=='__main__':main()

