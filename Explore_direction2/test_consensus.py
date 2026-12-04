"""Regression checks for the frozen agreement gate."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "Baseline"))

from consensus import decide, review_needed


def response(text, *, valid=True):
    return {"predicted_answer": text, "format_ok": valid, "error": "", "provider_refusal": False}


class ConsensusTests(unittest.TestCase):
    def test_agreement_short_circuits_confirmation(self):
        base = response("the United States")
        proposal = response("United States.")
        self.assertFalse(review_needed(base, proposal))
        self.assertEqual(decide(base, proposal, None), (base, "proposal_agrees"))

    def test_only_verified_two_way_agreement_can_replace_b(self):
        base = response("Randy Travis")
        proposal = response("Paul Overstreet")
        self.assertTrue(review_needed(base, proposal))
        self.assertEqual(decide(base, proposal, response("Paul Overstreet.")), (proposal, "override"))
        self.assertEqual(decide(base, proposal, response("Don Schlitz")), (base, "unconfirmed"))
        self.assertEqual(decide(base, proposal, response("Paul Overstreet", valid=False)), (base, "unconfirmed"))

    def test_invalid_proposal_cannot_spend_a_review_call(self):
        base = response("Coen")
        proposal = response("Coen brothers", valid=False)
        self.assertFalse(review_needed(base, proposal))
        self.assertEqual(decide(base, proposal, None), (base, "invalid_proposal"))
