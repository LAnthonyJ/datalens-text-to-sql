"""Recount paired outcomes and verify the baseline, task identities and selection."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from join_data import build
from mix_data import grade

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def verify(root):
    matched = [row for row in read(HERE / "matched.tsv")
               if row["arm"] == "lora" and row["cap"] == "128"]
    baseline = {(r["task"], r["id"]): int(r["passed"]) for r in matched}
    families = {r["id"]: r["family"] for r in matched if r["task"] == "confirm-b"}
    assert len(matched) == len(baseline) == 1514 and len(families) == 480
    prior = (HERE / "join/final.jsonl").read_text(encoding="utf8").splitlines()
    for row, prediction in zip(build()["test"], map(json.loads, prior), strict=True):
        assert row["id"] == prediction["id"]
        baseline["prior", row["id"]] = grade(row, prediction["answer"])[0]

    records = read(root / "regression.tsv")
    assert len(records) == len(baseline) == 1610
    assert set(baseline) == {(r["suite"], r["id"]) for r in records}
    winner = json.loads((root / "selection.json").read_text(encoding="utf8"))["selected"]
    selected = winner + "-35" if winner != "final" else winner
    manifest = json.loads((root / "regression.json").read_text(encoding="utf8"))
    script = (HERE / "regression.py").read_text(encoding="utf8").encode()
    assert manifest["script"] == hashlib.sha256(script).hexdigest()
    assert manifest["selected"] == selected

    grouped = defaultdict(list)
    for row in records:
        suite, key = row["suite"], row["id"]
        assert row["selected"] == selected
        assert row["original"] == str(baseline[suite, key])
        assert row["continued"] in {"0", "1"}
        pair = int(row["original"]), int(row["continued"])
        grouped[suite].append(pair)
        if suite == "confirm-b":
            grouped[families[key]].append(pair)

    return {name: (len(pairs), sum(a for a, _ in pairs), sum(b for _, b in pairs),
                   pairs.count((0, 1)), pairs.count((1, 0)))
            for name, pairs in grouped.items()}


if __name__ == "__main__":
    print("Suite or task, questions, original, continuation, gains, losses")
    for name, counts in verify(HERE / "mixed").items():
        print(name, *counts)
