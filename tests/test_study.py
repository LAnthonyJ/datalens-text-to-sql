"""Offline checks for the extension. No model or external service required."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "evaluation" / "extension"


class StudyTests(unittest.TestCase):
    def test_join_design_and_receipts(self):
        manifest = json.loads((EXT / "join/design.json").read_text(encoding="utf8"))
        self.assertEqual(manifest["script"], hashlib.sha256((EXT / "join_study.py").read_bytes()).hexdigest())
        output = subprocess.check_output([sys.executable, str(EXT / "check_join.py")], text=True)
        for pair in ["2/64  20/32", "0/64  32/32", "62/64  2/32"]:
            self.assertIn(pair, output)

    def test_example_and_fixture_variation(self):
        output = subprocess.check_output([sys.executable, str(EXT / "example.py")], text=True)
        self.assertIn("built_year=2024", output)
        for i in range(1, 4):
            self.assertIn(f"Fixture {i}: {i+1} mills", output)

    def test_paired_budgets(self):
        def read(name):
            with (EXT / name).open(encoding="utf8") as f:
                data = list(csv.DictReader(f,delimiter="\t"))
            self.assertEqual(len(data), (480 + 1034)*4)
            self.assertTrue(all(0 <= int(v["tokens"]) <= int(v["cap"]) for v in data))
            keys = {(r["task"],r["id"],r["cap"],r["arm"]):r for r in data}
            self.assertEqual(len(keys),len(data))
            for task,qid,cap,arm in keys:
                self.assertIn((task,qid,"128" if cap=="512" else "512",arm),keys)
                self.assertIn((task,qid,cap,"base" if arm=="lora" else "lora"),keys)
            return keys
        original=read("budgets.tsv")
        matched=read("matched.tsv")
        self.assertEqual(set(original),set(matched))
        for key,row in original.items():
            if key[2]=="512":
                self.assertEqual(row,matched[key])

    def test_original_join_transitions(self):
        path = ROOT/"evaluation/domain/results/confirm-b-answers.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        joins = [r for r in records if r["category"]=="join"]
        failures = [r for r in joins if r["base_pass"] and not r["lora_pass"]]
        gains = [r for r in joins if not r["base_pass"] and r["lora_pass"]]
        self.assertEqual((len(joins),len(failures),len(gains)),(80,13,4))
        report=(EXT/"JOIN.md").read_text(encoding="utf8")
        for row in failures+gains:
            self.assertIn(row["id"],report)


if __name__=="__main__":
    unittest.main()
