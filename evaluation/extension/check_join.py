"""Evaluate the locked, synthetic curriculum comparison on three SQLite fixtures."""
import json
from pathlib import Path
import argparse
import sqlite3
from join_data import build, fixtures, digest
from sql_cases import execute, statement

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",type=Path,default=Path(__file__).with_name("join"))
    folder=parser.parse_args().folder
    design=json.loads((folder/"design.json").read_text())
    assert not design["smoke"]
    pack=build()
    assert design["inputs"]=={k:digest(v) for k,v in pack.items()}
    rows=pack["test"]
    assert len(rows)==96
    settings=json.loads((folder/"selection.json").read_text())
    for selected in settings.values():
        scores=selected["dev_loss"]
        assert len(scores)==2 and scores.index(min(scores))+1==selected["epoch"]
    outcomes={}
    print("arm        match  anti  zero  nonnull  filter  count   multi   single")
    for arm in ("final","ordinary","join"):
        values=[json.loads(s) for s in (folder/(arm+".jsonl")).read_text(encoding="utf8").splitlines()]
        assert [v["id"] for v in values]==[r["id"] for r in rows]
        hits={k:0 for k in ("match","anti","zero","nonnull","filter","count")}
        outcomes[arm]={}
        for row,saved in zip(rows,values,strict=True):
            correct=True
            for db,expected in fixtures(row):
                try:
                    correct &= execute(db,statement(saved["answer"]))==expected
                except (sqlite3.Error,ValueError):
                    correct=False
            outcomes[arm][row["id"]]=correct
            hits[row["kind"]]+=int(correct)
        print(arm.ljust(10),*(f"{n:5d}" for n in hits.values()),f"  {sum(list(hits.values())[:4])}/64  {sum(list(hits.values())[4:])}/32")
    for arm in ["ordinary","final"]:
        diff=[int(outcomes["join"][r["id"]])-int(outcomes[arm][r["id"]]) for r in rows if r["kind"] not in {"count","filter"}]
        print("JOIN-aware vs",arm,"wins",diff.count(1),"losses",diff.count(-1))

if __name__=="__main__":
    main()
