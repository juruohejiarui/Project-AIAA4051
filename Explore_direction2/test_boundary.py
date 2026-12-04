import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT / "Baseline"), str(ROOT / "Explore")])

from boundary_sampling import BoundaryFeedback, boundary_case


def row(qid, question, answer, gold, evidence=None):
    return {"id": qid, "question": question, "predicted_answer": answer,
            "gold_answers": gold, "visible_context": evidence or "It was " + (gold[0] if len(answer) < len(gold[0]) else answer),
            "format_ok": True, "hard": 0, "error": "", "provider_refusal": False}


class BoundaryTests(unittest.TestCase):
    def test_both_spans_are_required_and_ambiguous_reference_is_excluded(self):
        sample = row("a", "Where is the venue?", "New York", ["New York City"])
        self.assertEqual(boundary_case(sample, "unresolved")["direction"], "missing_words")
        self.assertIsNone(boundary_case(sample, "reference_conflict"))
        self.assertIsNone(boundary_case(dict(sample, visible_context="A different venue."), "unresolved"))

    def test_selects_two_supports_and_an_opposite_case(self):
        rows = [
            row("a", "Where is the concert venue?", "New York", ["New York City"]),
            row("b", "What county contains the park?", "Orange", ["Orange County"]),
            row("c", "Where did the station open?", "Austin Texas", ["Austin"]),
            row("d", "Who directed the film?", "Garcia", ["Marta Garcia"]),
        ]
        feedback = BoundaryFeedback([r["id"] for r in rows])
        feedback.diagnoser = lambda failures, seed: ({r["id"]: ("answer_granularity", "high") for r in failures}, {})
        chosen, _, audit = feedback.select(rows, [], rows[:3], 3, 42)
        self.assertEqual(chosen, {"a", "b", "c"})
        self.assertEqual(audit["boundary_selection"]["contrast"], "c")

    def test_falls_back_when_the_opposite_direction_is_unsupported(self):
        rows = [row(str(i), f"Who is person {i}?", f"Name{i}", [f"First Name{i}"]) for i in range(3)]
        feedback = BoundaryFeedback([r["id"] for r in rows])
        feedback.diagnoser = lambda failures, seed: ({r["id"]: ("unresolved", "low") for r in failures}, {})
        chosen, _, audit = feedback.select(rows, [], rows, 3, 42)
        self.assertEqual(chosen, {"0", "1", "2"})
        self.assertEqual(audit["boundary_selection"]["mode"], "diverse_fallback")
