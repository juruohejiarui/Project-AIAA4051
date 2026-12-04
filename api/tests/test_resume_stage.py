"""A stopped optimizer must replay its prefix exactly once and keep its original budget."""
from contextlib import ExitStack
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "api"), str(ROOT / "Baseline")]
from baseline.budget import Budget, ByteCounter
from baseline.client import ChatClient
from resume_stage import records, resume_calls


class ResumeTest(unittest.TestCase):
    def test_paid_prefix_is_verified_before_next_request(self):
        config = {"backend": "api", "top_p": 1, "timeout_seconds": 1,
                  "model": {"id": "test", "extra_body": {}, "base_url": "http://127.0.0.1/v1"}}
        limits = {"max_calls": 2, "max_generated_tokens": 100, "max_wall_hours": 1}
        options = dict(stage="qa", phase="dev", seed=42, temperature=0, maximum=16)
        response = {"model": "test", "choices": [{"message": {"content": "4"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 1}}

        def client(path):
            return ChatClient(config, Budget(path / "ledger.jsonl", limits), ByteCounter(), path / "calls.jsonl")

        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            root = Path(temp)
            old, new, bad = [root / name for name in ("old", "new", "bad")]
            stack.enter_context(patch("baseline.client.api_key", return_value="synthetic"))
            probe = stack.enter_context(patch("resume_stage.wait_for_service"))
            http = stack.enter_context(patch("baseline.client.open_model_request",
                                             side_effect=lambda *a, **k: io.BytesIO(json.dumps(response).encode())))
            saved = client(old).chat("system", "first", **options)
            journal = records(old / "calls.jsonl")
            rebuilt = client(new)
            http.reset_mock()
            with resume_calls(new, journal, {}, 120):
                self.assertEqual(rebuilt.chat("system", "first", **options), saved)
                http.assert_not_called()
                probe.assert_not_called()
                rebuilt.chat("system", "second", **options)
            self.assertEqual(http.call_count, 1)
            probe.assert_called_once()
            self.assertEqual(records(new / "calls.jsonl")[0], journal[0])
            self.assertEqual(rebuilt.budget.totals()["physical_calls"], 2)
            self.assertEqual(json.loads((new / "resume_timing.json").read_text())["prior_seconds"], 120)
            with self.assertRaisesRegex(RuntimeError, "differs from frozen protocol"):
                with resume_calls(bad, journal, {}, 120):
                    client(bad).chat("system", "changed", **options)
            self.assertEqual(http.call_count, 1)
            self.assertFalse((bad / "ledger.jsonl").exists())
