"""Regression checks for Option B's selection boundary and exact B fallback."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from run import DisagreementFeedback
from diagnose_failures import ModelFailureDiagnoser
from sampling_local import DiverseDisagreementFeedback, failure_label
from baseline.budget import ByteCounter
from baseline.feedback import BaselineFeedback
from baseline.io import digest


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.ids=[str(i) for i in range(8)]
        self.items=[{"id":q,"question":"Question "+q,"answers":["value "+q]} for q in self.ids]
        self.parent=[{"id":q,"dataset":"searchqa","split":"train","condition":"D","cached":False,"round":1,
                      "visible_context_hash":"context-"+q,"hard":0,"em":0,"error":"","provider_refusal":False}
                     for q in self.ids]
        self.sibling=[dict(r) for r in self.parent]
        self.method=DisagreementFeedback(self.ids)
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder=Path(tmp.name)
        for q in self.ids:
            out=folder/"predictions"/q
            out.mkdir(parents=True)
            (out/"conversation.json").write_text(json.dumps([{"role":"assistant","content":"Original parent answer "+q}]))
        self.args=self.items,folder,42,{"failure_k":3,"feedback_max_tokens":2048},ByteCounter()

    def test_matching_context_and_round_required(self):
        self.sibling[4].update(hard=1,em=1)
        self.sibling[5].update(hard=1,em=1)
        self.sibling[6].update(hard=1,em=1,visible_context_hash="different")
        self.method.observe(self.parent+self.sibling)
        text,audit=self.method.build(self.parent,*self.args)
        self.assertEqual(set(audit["priority_ids"]),{"4","5"})
        self.assertEqual(set(audit["eligible_ids"]),{"4","5"})
        self.assertEqual(len(set(audit["selected_failure_ids"])),3)
        selected=set(audit["selected_failure_ids"])
        pool=self.parent if selected==set(audit["random_B_ids"]) else [r for r in self.parent if r["id"] in selected]
        self.assertEqual(text,BaselineFeedback().build(pool,*self.args)[0])
        for r in self.parent+self.sibling:
            r.update(em=0,hard=0,round=2)
        self.method.observe(self.parent+self.sibling)
        text,audit=self.method.build(self.parent,*self.args)
        original,base_report=BaselineFeedback().build(self.parent,*self.args)
        self.assertEqual(text,original)
        self.assertEqual(audit["selected_failure_ids"],base_report["selected_failure_ids"])
        self.assertFalse(audit["eligible_ids"])

    def test_dev_cannot_enter_selection(self):
        self.sibling[0]["split"]="dev"
        with self.assertRaises(ValueError):
            self.method.observe(self.parent+self.sibling)

    def test_short_failure_pool(self):
        for r in self.parent[1:]+self.sibling:
            r.update(hard=1,em=1)
        self.method.observe(self.parent+self.sibling)
        _,audit=self.method.build(self.parent,*self.args)
        self.assertEqual(audit["selected_failure_ids"],["0"])


    def test_diverse_policy_can_replace_second_priority_with_new_cause(self):
        for row in self.parent+self.sibling:
            row["condition"] = "D_diverse"
        self.sibling[0].update(hard=1, em=1)
        self.sibling[1].update(hard=1, em=1)
        method = DiverseDisagreementFeedback(self.ids)
        method.observe(self.parent+self.sibling)
        kinds = {"0": "role", "1": "role", "2": "target", "3": "format"}
        with patch("sampling_local.failure_label", side_effect=lambda r: (kinds[r["id"]], "high")
                   if r["id"] in kinds else ("unresolved", "low")):
            text, audit = method.build(self.parent, *self.args)
        self.assertEqual(len(audit["priority_ids"]), 1)
        self.assertEqual(audit["covered_causes"], ["format", "role", "target"])
        selected = set(audit["selected_failure_ids"])
        expected, _ = BaselineFeedback().build([r for r in self.parent if r["id"] in selected], *self.args)
        self.assertEqual(text, expected)

    def test_role_swap_needs_the_relation_in_the_visible_source(self):
        statement = "Leila Lopes crowned her successor Olivia Culpo."
        row = {
            "question": "Who won Miss Universe in 2012?",
            "predicted_answer": "Leila Lopes", "gold_answers": ["Olivia Culpo"], "f1": 0,
            "format_ok": True, "raw_response": statement + " <answer>Leila Lopes</answer>",
            "visible_context": statement,
        }
        self.assertEqual(failure_label(row), ("relation_role_swap", "high"))
        row["visible_context"] = "Leila Lopes and Olivia Culpo attended."
        self.assertEqual(failure_label(row), ("unresolved", "low"))

    def test_model_diagnoses_use_the_recorded_skill_and_verify_quotes(self):
        skill = "Verify which person won the award."
        evidence = "Leila Lopes crowned her successor Olivia Culpo."
        case = {
            "question": "Who won Miss Universe in 2012?",
            "predicted_answer": "Leila Lopes", "gold_answers": ["Olivia Culpo"], "f1": 0,
            "format_ok": True, "raw_response": evidence + " <answer>Leila Lopes</answer>",
            "visible_context": evidence, "skill_hash": digest(skill),
        }
        def chat(system, user, **options):
            payload = json.loads(user)
            self.assertEqual(payload["parent_skill"], skill)
            self.assertEqual(payload["cases"][0]["reference_answers"], ["Olivia Culpo"])
            self.assertEqual(options["stage"], "failure_diagnosis")
            self.assertEqual(options["phase"], "diagnosis")
            proposals = [{"id": qid, "kind": "relation_role_swap", "confidence": "high",
                          "context_quote": quote, "response_quote": evidence}
                         for qid, quote in (("a", evidence), ("b", "An invented source sentence."))]
            return json.dumps({"diagnoses": proposals}), {"call_id": "test-diagnosis"}
        client = SimpleNamespace(counter=ByteCounter(), chat=chat, config={
            "model": {"context_window": 16000}, "operator_max_tokens": 3072,
        })
        diagnose = ModelFailureDiagnoser(client)
        diagnose.set_parents([SimpleNamespace(hash="trainer-short-hash", content=skill)])
        labels, audit = diagnose([dict(case, id="a"), dict(case, id="b")], 42)
        self.assertEqual(labels, {"a": ("relation_role_swap", "high"), "b": ("unresolved", "low")})
        self.assertEqual(audit["diagnosis_batches"][0]["usage"]["call_id"], "test-diagnosis")


if __name__=="__main__":
    unittest.main()
