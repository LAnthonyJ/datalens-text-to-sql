"""Run the full 512-token comparison and rescore the original 128-token receipts."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
DOMAIN=HERE.parent/"domain"
WEIGHTS={"base":"04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
         "lora":"42eb9a799888a582eae0c2135026e2f4eaf6e8ae89471ec2d12dab9f3c2ecef7"}


def run(script,*args):
    subprocess.run([sys.executable,str((HERE if script=="score_spider.py" else DOMAIN)/script),*map(str,args)],check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("base","final","source","work"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--score-only",action="store_true")
    p.add_argument("--matched-short",action="store_true",
                   help="Run or score a fresh 128-token pass in the same batches as the 512-token pass.")
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    frozen=json.loads((DOMAIN/"results/inference-receipts.json").read_text(encoding="utf8"))
    for task in ("confirm-b","spider"):
        inputs=a.source/(task+".jsonl")
        digest=hashlib.sha256(inputs.read_bytes()).hexdigest()
        for arm,weight in WEIGHTS.items():
            name=task+"-"+arm
            manifest=frozen[name]["manifest"]
            assert digest==manifest["inputs"] and weight==manifest["weight"]
            out=a.work/(name+("-128" if a.matched_short else "-512"))
            if not a.score_only:
                run("infer.py" if a.matched_short else "long_infer.py","--base",a.base,"--inputs",inputs,"--out",out,
                    "--batch",a.batch,"--weight-sha",weight,
                    *(["--checkpoint",a.final] if arm=="lora" else []))
                continue
            for cap,folder in ([(128,out)] if a.matched_short else [(128,a.source/name),(512,out)]):
                dest=a.work/(name+f"-{cap}-grades"+("-matched" if a.matched_short else ""))
                record=json.loads((folder/"manifest.json").read_text(encoding="utf8"))
                assert record["weight"]==weight and record["inputs"]==digest
                for key in ("tokenizer","template","config","prompt","context_budget","do_sample"):
                    assert record[key]==manifest[key],key
                assert record["max_new_tokens"]==cap
                if a.matched_short or cap==512:
                    assert record["batch"]==a.batch
                if task=="confirm-b":
                    if dest.with_suffix(".jsonl").exists():
                        saved=dest.with_suffix(".jsonl").read_text(encoding="utf8").splitlines()
                        if len(saved)!=480:
                            raise RuntimeError("Incomplete grades. Use a clean work folder.")
                        continue
                    run("sql_cases.py","--pack",DOMAIN/"confirm-db.json","--answers",folder,"--out",dest.with_suffix(".jsonl"))
                else:
                    run("score_spider.py","--archive",a.source/"spider-original.zip","--evaluator",
                        a.source/"test-suite-sql-eval","--fixtures",a.source/"official-suite","--answers",folder,"--out",dest.with_name(dest.name+"-loop"))


if __name__=="__main__":
    main()
