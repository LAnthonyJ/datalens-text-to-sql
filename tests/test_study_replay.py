"""Results that can be checked with just Python and SQLite."""
from collections import Counter
import csv
import sys
import unittest
from pathlib import Path

EXT=Path(__file__).resolve().parents[1]/"evaluation"/"extension"
sys.path.insert(0,str(EXT))
from replay_examples import compile_examples
from mix_data import build, grade

class ReplayTests(unittest.TestCase):
    def test_four_recorded_answers(self):
        rows=compile_examples()
        self.assertEqual([x["rows"][0][0] for x in rows[0]["fixtures"]],[2,3,4])
        self.assertEqual([sum(x["correct"] for x in r["fixtures"]) for r in rows],[3,3,3,0])
        self.assertTrue(all("error" in x for x in rows[-1]["fixtures"]))

    def test_matched_totals(self):
        with (EXT/"matched.tsv").open(encoding="utf8") as f:
            data=list(csv.DictReader(f,delimiter="\t"))
        counts=Counter((r["task"],r["cap"],r["arm"]) for r in data if int(r["passed"]))
        for task,expected in [("confirm-b",[32,85,38,85]),("spider",[51,208,66,208])]:
            self.assertEqual([counts[task,cap,arm] for cap in ["128","512"] for arm in ["base","lora"]],expected)

    def test_new_splits(self):
        data=build()
        self.assertEqual([len(data[k]) for k in ["dev","test"]],[144,288])
        for items in data.values():
            for row in items:
                self.assertEqual(grade(row,row["sql"]),(1,1),row["id"])
        self.assertEqual(grade(data["test"][0],"SELECT 1"),(0,1))
