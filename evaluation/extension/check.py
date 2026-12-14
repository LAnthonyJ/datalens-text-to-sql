"""Check the size, pairing, and descriptive metrics of the released study."""
import csv
from pathlib import Path
from collections import defaultdict
import json
import sys

def audit(path):
    groups=defaultdict(dict)
    with path.open(encoding="utf8") as f:
        for row in csv.DictReader(f,delimiter="\t"):
            key=(row["task"],int(row["cap"]),row["arm"])
            assert row["id"] not in groups[key]
            assert 0<=int(row["tokens"])<=key[1]
            assert all(row[k] in ("0","1") for k in ("passed","limit","invalid"))
            groups[key][row["id"]]=row
    print("Suite / cap / arm / pass / cap reached / invalid / mean output tokens / JOIN pass")
    for task in ["confirm-b","spider"]:
        if task=="spider" and len(sys.argv)>1 and len(groups)==4:
            continue
        n=480 if task=="confirm-b" else 1034
        keys=set(groups[task,128,"base"])
        assert len(keys)==n
        for budget in [128,512]:
            for arm in ["base","lora"]:
                rows=groups[task,budget,arm]
                assert set(rows)==keys
                passes,limit,bad,tokens=[sum(int(v[k]) for v in rows.values()) for k in ("passed","limit","invalid","tokens")]
                hits=sum(int(v["passed"]) for v in rows.values() if v["family"]=="join")
                print(task,budget,arm,f"{passes}/{n}",limit,bad,round(tokens/n,1),hits if task=="confirm-b" else "-")
                if budget==128 and path.name=="budgets.tsv":
                    expected=[29,88] if task=="confirm-b" else [53,208]
                    assert passes==expected[arm=="lora"]
            if task=="confirm-b":
                old,new=[groups[task,budget,a] for a in ["base","lora"]]
                diff=[int(new[i]["passed"])-int(old[i]["passed"]) for i in keys if old[i]["family"]=="join"]
                assert len(diff)==80
                print("JOIN gains/losses",diff.count(1),diff.count(-1))


if __name__=="__main__":
    if len(sys.argv)>1:
        audit(Path(sys.argv[1]))
    else:
        manifests=json.loads(Path(__file__).with_name("manifests.json").read_text(encoding="utf8"))
        assert len(manifests)==8
        for key,info in manifests.items():
            assert info["rows"]==(480 if key.startswith("confirm-b") else 1034)
            assert info["manifest"]["batch"]==16
            if key.endswith("-128"):
                assert info["manifest"]["max_new_tokens"]==128
                larger=manifests[key[:-3]+"512"]["manifest"]
                assert all(info["manifest"][k]==larger[k] for k in
                    ["inputs","weight","prompt","tokenizer","template","config","batch","dtype","do_sample"])
                print(key,"matching prefixes",info["prefix_matches"],"identical",info["identical_answers"])
        for filename in ["budgets.tsv","matched.tsv"]:
            print(filename)
            audit(Path(__file__).with_name(filename))
