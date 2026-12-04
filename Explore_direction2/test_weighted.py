"""Regression and coverage checks for the weighted training sampler."""
from pathlib import Path
import sys
import unittest

sys.path.append(str(Path(__file__).resolve().parents[1] / "Baseline"))

from weighted import WeightedFeedback, choose_probes, is_regression


def prediction(qid, *, correct=False, context="same", refusal=False):
    return {"id": qid, "visible_context_hash": context, "em": int(correct),
            "error": "", "provider_refusal": refusal}


class WeightedTests(unittest.TestCase):
    def test_regression_requires_same_question_and_context(self):
        old = prediction("a", correct=True)
        self.assertTrue(is_regression(old, prediction("a")))
        self.assertFalse(is_regression(old, prediction("a", context="different")))
        self.assertFalse(is_regression(old, prediction("b")))
        self.assertFalse(is_regression(old, prediction("a", refusal=True)))
        self.assertFalse(is_regression(None, prediction("a")))

    def test_probes_are_fixed_and_order_invariant(self):
        pool = [{"id": str(i)} for i in range(20)]
        first = choose_probes(pool, "searchqa", 42)
        self.assertEqual(len(first), 8)
        self.assertEqual(first, choose_probes(list(reversed(pool)), "searchqa", 42))

    def test_regression_gets_first_slot_and_unresolved_keeps_a_weight(self):
        rows = [prediction(qid) for qid in ("a", "b", "c", "d")]
        sampler = WeightedFeedback([row["id"] for row in rows], [], dataset="searchqa",
                                   client=NoneClient(), output=None, telemetry=None, regression_weight=1.25)
        sampler.active_regressions = {"c"}
        kinds = {"a": ("wrong_target", "high"), "b": ("wrong_target", "high"),
                 "c": ("missing_hop", "medium"), "d": ("unresolved", "low")}
        sampler.diagnoser = lambda failures, seed: (kinds, {})
        selected, _, audit = sampler.select(rows, rows[:2], rows[:3], 3, 42)
        self.assertEqual(audit["selection_order"][0], "c")
        self.assertEqual(len(selected), 3)
        self.assertGreater(audit["failure_weights"]["d"]["base_score"], 0)
        self.assertEqual(audit["failure_counts"]["wrong_target"], 2)


class NoneClient:
    config = counter = None
