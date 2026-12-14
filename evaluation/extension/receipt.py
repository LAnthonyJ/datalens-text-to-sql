"""Export compact, auditable rows from both budgets. No prediction text is needed to check arithmetic."""
import argparse
import csv
import json
import re
import sqlite3
import sys
from pathlib import Path

from budgets import DOMAIN
sys.path.insert(0,str(DOMAIN))
from sql_cases import fixture,statement,execute
from spider_score import readonly_cursor


def load(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--business-only",action="store_true")
    p.add_argument("--matched-short",action="store_true")
    a=p.parse_args()
    schemas={s["id"]:s for s in load(DOMAIN/"confirm-db.json")}
    rows=[]
    for task in (["confirm-b"] if a.business_only else ["confirm-b","spider"]):
        count=480 if task=="confirm-b" else 1034
        with (DOMAIN/"results"/(task+"-grades.csv")).open(encoding="utf-8-sig") as f:
            original=list(csv.DictReader(f))
        assert len(original)==count
        for arm in ["base","lora"]:
            name=task+"-"+arm
            for cap,folder in [(128,a.work/(name+"-128") if a.matched_short else a.source/name),(512,a.work/(name+"-512"))]:
                dest=a.work/(name+f"-{cap}-grades"+("-matched" if a.matched_short and cap==128 else ""))
                if task=="confirm-b":
                    if a.business_only:
                        outcomes={}
                    else:
                        outcomes={v["id"]:v for v in map(json.loads,dest.with_suffix(".jsonl").read_text(encoding="utf8").splitlines())}
                for r in original:
                    key=r["id"]
                    dbid=r["database"]
                    ans=load(folder/(key+".json"))
                    assert key==ans["id"]
                    query=statement(ans["answer"])
                    valid=bool(re.match(r"^(?:SELECT|WITH)\b",query,re.I))
                    if task=="confirm-b":
                        s=schemas[dbid]
                        ref=s["cases"][int(key.split("-")[-1])-1]["sql"]
                        passed=True
                        for extra in [{},*s["extra"]]:
                            db=fixture(s,extra)
                            try:
                                passed &= execute(db,ref)==execute(db,query)
                            except (ValueError,sqlite3.Error):
                                valid=False
                                passed=False
                            finally:
                                db.close()
                        if not a.business_only:
                            assert passed==outcomes[key]["passed"]
                    else:
                        passed=load(dest.with_name(dest.name+"-loop")/(key+".json"))["passed"]
                        if valid:
                            db=readonly_cursor(a.source/"official-suite"/dbid/(dbid+".sqlite")).connection
                            try:
                                db.execute("EXPLAIN QUERY PLAN "+query)
                            except sqlite3.Error:
                                valid=False
                            finally:
                                db.close()
                    if cap==128 and not a.matched_short:
                        assert passed==(r[arm+"_pass"]=="True"),key
                    rows.append([task,key,dbid,r.get("category","dev"),arm,cap,int(passed),
                                 int(not valid),int(ans["status"]=="length"),ans.get("output_tokens",0)])
    with a.out.open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(["task","id","database","family","arm","cap","passed","invalid","limit","tokens"])
        w.writerows(rows)


if __name__=="__main__":
    main()
