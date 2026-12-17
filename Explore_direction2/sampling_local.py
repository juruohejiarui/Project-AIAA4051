"""Course Option B: select failures, delegating all feedback formatting to B."""
from collections import Counter
from random import Random
import re

from baseline.feedback import BaselineFeedback, selected_failures


def key(row):
    """Identify one question with exactly the evidence seen by the solver."""
    return row["id"], row["visible_context_hash"]


class DisagreementFeedback(BaselineFeedback):
    """Prefer misses that the other parent solved in the same training round."""

    def __init__(self, train_ids, condition="D", dataset="searchqa"):
        self.train_ids = set(train_ids)
        self.condition = condition
        self.dataset = dataset
        self.round = None
        self.successes = set()

    def observe(self, rows):
        """The unchanged trainer calls this once after running both parents on the batch."""
        if not rows or len({r["round"] for r in rows}) != 1:
            raise ValueError("Expected one nonempty generation")
        if any(r["id"] not in self.train_ids or r["split"] != "train"
               or r["condition"] != self.condition or r["dataset"] != self.dataset or r["cached"] for r in rows):
            raise ValueError("Only fresh training outputs from this dataset and arm are eligible")
        if any(count != 2 for count in Counter(r["id"] for r in rows).values()):
            raise ValueError("Expected two parent observations per training question")
        self.round = rows[0]["round"]
        self.successes = {key(r) for r in rows if r["em"] == 1 and not r["error"] and not r["provider_refusal"]}

    def select(self, rows, eligible, ordinary, k, seed):
        priority = selected_failures(eligible, min(2, k), seed)
        priority_ids = {r["id"] for r in priority}
        if priority_ids:
            rest = [r for r in rows if r["id"] not in priority_ids]
            remainder = selected_failures(rest, k - len(priority), seed)
            ids = priority_ids | {r["id"] for r in remainder}
        else:
            ids = {r["id"] for r in ordinary}
        return ids, priority, {}

    def build(self, rows, items, out_dir, seed, config, counter):
        if any(r["round"] != self.round or r["split"] != "train" or r["condition"] != self.condition
               or r["dataset"] != self.dataset or r["id"] not in self.train_ids or r["cached"] for r in rows):
            raise ValueError("Parent observations do not belong to the active training round")
        k = config["failure_k"]
        # Claim that a miss is repairable only when the other parent succeeded
        # on this question with the same visible context.
        eligible = [r for r in rows if r["em"] == 0 and not r["error"] and not r["provider_refusal"]
                    and key(r) in self.successes]
        ordinary = selected_failures(rows, k, seed)
        ids, priority, details = self.select(rows, eligible, ordinary, k, seed)
        # B samples and renders all selected rows itself. If membership coincides,
        # pass the original pool to preserve B's original order byte for byte.
        pool = rows if ids == {r["id"] for r in ordinary} else [r for r in rows if r["id"] in ids]
        text, audit = super().build(pool, items, out_dir, seed, config, counter)
        if set(audit["selected_failure_ids"]) != ids:
            raise ValueError("The B formatter received a different failure set")
        audit.update(eligible_ids=[r["id"] for r in eligible],
                     priority_ids=[r["id"] for r in priority],
                     random_B_ids=[r["id"] for r in ordinary], **details)
        return text, audit


def failure_label(row):
    """Label observable mismatches, with limited checks against visible evidence."""
    from explore_v2.diagnostics import diagnose

    result = diagnose(row)
    if result["confidence"] != "low":
        return result["kind"], result["confidence"]

    # Check a concrete actor/successor relation in both the response and source.
    # A name appearing in the explanation alone cannot identify a wrong hop.
    prediction = row["predicted_answer"].strip()
    explanation = re.sub(r"<answer>.*?</answer>", "", row["raw_response"], flags=re.I | re.S)
    if prediction and re.search(r"\b(?:who won|who was the winner)\b", row["question"], re.I):
        for gold in row["gold_answers"]:
            if not gold.strip():
                continue
            pattern = (rf"(?<!\w){re.escape(prediction)}\b[^.!?\n]{{0,90}}\bcrowned\s+"
                       rf"(?:her|his|their)\s+successor\s+{re.escape(gold.strip())}\b")
            if all(re.search(pattern, text, re.I) for text in (explanation, row["visible_context"])):
                return "relation_role_swap", "high"
    return "unresolved", "low"


class DiverseDisagreementFeedback(DisagreementFeedback):
    """Build a small feedback batch with as many supported error types as possible."""

    def __init__(self, train_ids, condition="D_diverse", dataset="searchqa"):
        super().__init__(train_ids, condition, dataset)
        self.diagnoser = None

    def select(self, rows, eligible, ordinary, k, seed):
        failures = [row for row in rows if ordinary and row["hard"] == 0
                    and not row["error"] and not row["provider_refusal"]]
        if self.diagnoser is None:
            labels = {row["id"]: failure_label(row) for row in failures}
            diagnosis_audit = {"diagnosis_mode": "rules"}
        else:
            labels, diagnosis_audit = self.diagnoser(failures, seed)
        priority_candidates = {row["id"] for row in eligible}
        # Preserve the original seeded draw when the label and priority agree.
        order = Random(seed).sample(failures, len(failures))
        remaining = {row["id"]: row for row in order}
        selected, priority = [], []
        covered_causes = set()

        # These types describe observable errors. Low confidence and conflicting
        # references should not earn credit for covering a new cause.
        def quality(row):
            kind, confidence = labels[row["id"]]
            if kind == "reference_conflict":
                return False, -1
            return confidence != "low" and kind not in covered_causes, {"low": 0, "medium": 1, "high": 2}[confidence]

        while remaining and len(selected) < k:
            ranked = list(remaining.values())
            sibling_solvable = [row for row in ranked if row["id"] in priority_candidates]
            if not selected and sibling_solvable:
                # Reserve the first slot for a sibling-solvable miss when available.
                choice = max(sibling_solvable, key=quality)
            else:
                # A new supported cause outranks a repeated one. Within equal
                # novelty, prefer eligible rows while priority slots remain.
                choice = max(ranked, key=lambda row: (
                    labels[row["id"]][0] != "reference_conflict",
                    quality(row)[0],
                    len(selected) < 2 and row["id"] in priority_candidates,
                    quality(row)[1],
                ))
            qid = choice["id"]
            if len(selected) < 2 and qid in priority_candidates:
                priority.append(choice)
            selected.append(qid)
            kind, confidence = labels[qid]
            if confidence != "low" and kind != "reference_conflict":
                covered_causes.add(kind)
            del remaining[qid]
        return set(selected), priority, {
            "selection_order": selected,
            "failure_labels": {qid: {"kind": kind, "confidence": confidence}
                               for qid, (kind, confidence) in labels.items()},
            "covered_causes": sorted(covered_causes),
            **diagnosis_audit,
        }
