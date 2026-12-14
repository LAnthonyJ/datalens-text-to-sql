"""Audit budgets, selection and saved answers with no model or network."""
import argparse
from collections import Counter
from pathlib import Path
import json
import hashlib

import numpy as np
from join_data import build as old_pack, digest
from mix_data import SEEDS, ARMS, build, grade, select
from budgets import WEIGHTS

HERE=Path(__file__).resolve().parent
NAMES=['Ordinary','25% JOIN','50% JOIN','75% JOIN','JOIN only','25% then 75%']
def read(p):return json.loads(p.read_text(encoding="utf8"))
def check_budgets(root):
    data=old_pack()
    allowed={r['id']:int(kind=='join') for kind in ('ordinary','join') for r in data[kind]}
    budget={}
    lengths={}
    for seed in SEEDS:
        for arm in ARMS:
            tag=f'{arm}-{seed}'
            batches=read(root/(tag+'.json'))
            assert len(batches)==40 and all(batches)
            flat=[v for batch in batches for v in batch]
            supervised=sum(v[1] for v in flat)
            assert supervised==10240
            percent=50 if arm=='ramp' else int(arm[1:])
            assert sum(allowed[k]*n for k,n,_ in flat)*100==percent*supervised
            for k,n,m in flat:
                assert min(n,m)>0 and lengths.setdefault(k,(n,m))==(n,m)
            bag=Counter(k for k,n,m in flat)
            budget[tag]=dict(prompts=len(flat),unique=len(bag),input_tokens=sum(m for k,n,m in flat))
            if arm=='p50':control=bag
            if arm=='ramp':
                assert control==bag
                for i,pct in [(0,25),(20,75)]:
                    block=[v for b in batches[i:i+20] for v in b]
                    assert sum(v[1] for v in block)==5120
                    assert sum(allowed[k]*n for k,n,_ in block)*100==pct*5120
    return budget

def evaluate(folder,part,rows):
    scores={}
    assert len(rows)==(144 if part=='dev' else 288)
    i=np.array([r['multi'] for r in rows])
    for arm in ['final',*ARMS]:
        scored=[]
        for seed in ([None] if arm=='final' else SEEDS):
            key=arm if seed is None else f'{arm}-{seed}'
            file=folder/f'{part}-{key}.jsonl'
            answers=list(map(json.loads,file.read_text(encoding='utf8').splitlines()))
            assert [x['id'] for x in answers]==[x['id'] for x in rows]
            assert all(0<x['tokens']<=128 for x in answers)
            scored.append([grade(row,x['answer']) for row,x in zip(rows,answers,strict=True)])
        scores[arm]=np.array(scored)
    return scores,{arm:[int(a[:,~i,0].sum()),int(a[:,i,0].sum())] for arm,a in scores.items()}

def summary(root):
    manifest=read(root/'design.json')
    assert manifest['weight']==WEIGHTS['lora']
    assert manifest['settings']['tokens']==10240 and manifest['settings']['updates']==40
    for name in ['mixed.py','join_data.py','mix_data.py']:
        assert hashlib.sha256((HERE/name).read_text(encoding='utf8').encode()).hexdigest()==manifest['code'][name]
    tasks=build()
    assert manifest['inputs']=={k:digest(v) for k,v in tasks.items()}
    budget=check_budgets(root)
    _,dev=evaluate(root,'dev',tasks['dev'])
    selected=select(dev)
    assert read(root/'selection.json')==dict(counts=dev,selected=selected)
    rows=tasks['test']
    scores,counts=evaluate(root,'test',rows)
    report=dict(budget=budget,selected=selected,dev=dev,test=counts,results={})
    strata={'single':np.array([not r['multi'] for r in rows]),'multi':np.array([r['multi'] for r in rows])}
    for s in ['schema','rewrite','compose']:
        strata[s]=np.array([r['level']==s for r in rows])
    pred=scores['final'][0,:,0]
    assert len(set(r['pair'] for r in rows))==24
    blocks=np.array([r['pair'] for r in rows]).reshape(24,12)
    assert (blocks==blocks[:,0,None]).all()
    draw=np.random.default_rng(35).integers(0,24,size=(10000,24))
    for arm,a in scores.items():
        results=report['results'][arm]={}
        for name,mask in strata.items():
            seeds=a[:,mask,0].mean(axis=1)
            delta=(a[:,mask,0].mean(axis=0)-pred[mask]).reshape(24,-1).mean(axis=1)
            interval=np.percentile(delta[draw].mean(axis=1),[2.5,97.5])
            results[name]=dict(mean=float(seeds.mean()),sd=float(seeds.std(ddof=1)) if len(seeds)>1 else None,
                              per_seed=seeds.tolist(),delta=float(delta.mean()),interval=interval.tolist())
        results['valid']=float(a[:,:,1].mean())
        print(arm,*[round(results[k]['mean']*100,2) for k in strata],round(results['valid']*100,2))
    print('Selected using development data:',selected)
    return report
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',nargs='?',type=Path,default=HERE/'mixed')
    parser.add_argument('--export',action='store_true')
    args=parser.parse_args()
    s=summary(args.folder)
    dest=args.folder/'summary.json'
    if args.export:dest.write_text(json.dumps(s,indent=2)+'\n',encoding='utf8')
    else:
        expected=read(dest)
        assert all(s[k]==expected[k] for k in ['budget','selected','dev','test'])
        for arm,r in s['results'].items():
            original=expected['results'][arm]
            np.testing.assert_allclose(r['valid'],original['valid'])
            for k in ('single','multi','schema','rewrite','compose'):
                for f,v in r[k].items():
                    if v is not None:np.testing.assert_allclose(v,original[k][f],atol=1e-10)
