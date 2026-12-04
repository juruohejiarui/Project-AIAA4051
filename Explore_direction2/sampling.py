"""Course Option B: select failures, delegating all feedback formatting to B."""
from collections import Counter

from baseline.feedback import BaselineFeedback, selected_failures


def key(row):
    return row["id"], row["visible_context_hash"]


class DisagreementFeedback(BaselineFeedback):
    def __init__(self, train_ids, condition="D"):
        self.train_ids = set(train_ids)
        self.condition = condition
        self.round = None
        self.successes = set()

    def observe(self, rows):
        """The unchanged trainer calls this once after running both parents on the batch."""
        if not rows or len({r["round"] for r in rows}) != 1:
            raise ValueError("Expected one nonempty generation")
        if any(r["id"] not in self.train_ids or r["split"] != "train"
               or r["condition"] != self.condition or r["dataset"] != "searchqa" or r["cached"] for r in rows):
            raise ValueError("Only fresh SearchQA training outputs from this arm are eligible")
        if any(count != 2 for count in Counter(r["id"] for r in rows).values()):
            raise ValueError("Expected two parent observations per training question")
        self.round = rows[0]["round"]
        self.successes = {key(r) for r in rows if r["em"] == 1 and not r["error"] and not r["provider_refusal"]}

    def build(self, rows, items, out_dir, seed, config, counter):
        if any(r["round"] != self.round or r["split"] != "train" or r["condition"] != self.condition for r in rows):
            raise ValueError("Parent observations do not belong to the active training round")
        k = config["failure_k"]
        eligible = [r for r in rows if r["em"] == 0 and not r["error"] and not r["provider_refusal"]
                    and key(r) in self.successes]
        priority = selected_failures(eligible, min(2, k), seed)
        priority_ids = {r["id"] for r in priority}
        ordinary = selected_failures(rows, k, seed)
        if priority_ids:
            rest = [r for r in rows if r["id"] not in priority_ids]
            remainder = selected_failures(rest, k - len(priority), seed)
            ids = priority_ids | {r["id"] for r in remainder}
        else:
            ids = {r["id"] for r in ordinary}
        # B samples and renders all selected rows itself. If membership coincides,
        # pass the original pool to preserve B's original order byte for byte.
        pool = rows if ids == {r["id"] for r in ordinary} else [r for r in rows if r["id"] in ids]
        text, audit = super().build(pool, items, out_dir, seed, config, counter)
        if set(audit["selected_failure_ids"]) != ids:
            raise ValueError("The B formatter received a different failure set")
        audit.update(eligible_ids=[r["id"] for r in eligible],
                     priority_ids=[r["id"] for r in priority],
                     random_B_ids=[r["id"] for r in ordinary])
        return text, audit
