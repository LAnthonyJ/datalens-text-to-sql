"""Guard the development rule, the selected arm and all published transfer counts."""
import json
from pathlib import Path
import sys
import unittest

EXT = Path(__file__).resolve().parents[1] / "evaluation" / "extension"
sys.path.insert(0, str(EXT))
from check_regression import verify
from mix_data import ARMS, select


class MixedStudyTests(unittest.TestCase):
    def test_selection_guard_and_ties(self):
        scores = {arm: [79, 216] for arm in ARMS}
        scores["final"] = [30, 8]
        self.assertEqual(select(scores), "final")
        scores["p25"] = [80, 95]
        self.assertEqual(select(scores), "p25")
        scores["p50"] = [81, 95]
        self.assertEqual(select(scores), "p50")
        scores["p25"] = [81, 95]
        self.assertEqual(select(scores), "p25")

    def test_held_out_counts(self):
        data = json.loads((EXT / "mixed/summary.json").read_text(encoding="utf8"))
        self.assertEqual(data["selected"], "p25")
        self.assertEqual(data["test"]["final"], [61, 14])
        self.assertEqual(data["test"]["p25"], [345, 235])

    def test_regression(self):
        self.assertEqual(verify(EXT / "mixed"), {
            "prior": (96, 22, 94, 72, 0),
            "confirm-b": (480, 85, 79, 48, 54),
            "spider": (1034, 208, 186, 56, 78),
            "filter": (80, 44, 23, 5, 26),
            "distinct": (80, 6, 1, 0, 5),
            "aggregate": (80, 3, 0, 0, 3),
            "join": (80, 6, 33, 29, 2),
            "date": (80, 26, 14, 6, 18),
            "zero": (80, 0, 8, 8, 0),
        })
