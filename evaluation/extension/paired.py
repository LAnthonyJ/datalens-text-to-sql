"""Exploratory paired effects in percentage points. Resample whole databases."""
import csv
from pathlib import Path
import numpy as np


def main():
    with Path(__file__).with_name("matched.tsv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    for task in ["confirm-b","spider"]:
        subset=[r for r in rows if r["task"]==task]
        dbs=sorted({r["database"] for r in subset})
        totals=np.zeros((len(dbs),5))
        configs=[("base","128"),("base","512"),("lora","128"),("lora","512")]
        for r in subset:
            i=dbs.index(r["database"])
            j=configs.index((r["arm"],r["cap"]))
            totals[i,j]+=int(r["passed"])
            totals[i,4]+=int(j==0)
        assert len(dbs)==(80 if task=="confirm-b" else 20)
        draw=np.random.default_rng(35).integers(len(dbs),size=(10000,len(dbs)))
        samples=totals[draw].sum(axis=1)
        for label,a,b in [("base 512-128",1,0),("final 512-128",3,2),("final-base 128",2,0),("final-base 512",3,1)]:
            point=100*(totals[:,a]-totals[:,b]).sum()/totals[:,4].sum()
            interval=100*(samples[:,a]-samples[:,b])/samples[:,4]
            print(task,label,round(point,2),np.percentile(interval,[2.5,97.5]).round(2))


if __name__=="__main__":
    main()
