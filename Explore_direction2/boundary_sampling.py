"""Option B sampler for complementary answer-granularity failures."""
from itertools import combinations
from random import Random
import re

from baseline.evaluation import normalize_answer
from explore.pairing import jaccard
from sampling_local import DiverseDisagreementFeedback


def target_type(question):
    q = question.lower().strip()
    prefixes = {
        "quantity": r"(?:how many|how much|how (?:tall|long|far|old|high|wide)|what (?:number|percentage|ranking))\b",
        "place": r"(?:where|(?:which|what) (?:city|country|state|county|province|continent))\b",
        "person": r"who\b",
        "date": r"(?:when|(?:which|what) (?:year|date|month))\b",
        "name": r"(?:which|what) (?:name|title|company|team|group|organization)\b",
    }
    return next((kind for kind, pattern in prefixes.items() if re.match(pattern, q)), None)


def boundary_case(row, cause):
    """Identify only cited answer spans with a consistent containment direction."""
    if cause == "reference_conflict" or not row["format_ok"]:
        return None
    answer = normalize_answer(row["predicted_answer"])
    # Pad normalized spans with spaces so containment respects token boundaries.
    context = f" {normalize_answer(row['visible_context'])} "
    golds = {normalize_answer(gold) for gold in row["gold_answers"]}
    if (not answer or not golds or "" in golds or answer in golds
            or answer in {"yes", "no", "noanswer"} or golds & {"yes", "no", "noanswer"}):
        return None
    if f" {answer} " not in context or any(f" {gold} " not in context for gold in golds):
        return None
    directions = set()
    for gold in golds:
        if f" {answer} " in f" {gold} ":
            directions.add("missing_words")
        elif f" {gold} " in f" {answer} ":
            directions.add("extra_words")
        else:
            return None
    if len(directions) != 1:
        return None
    return {"direction": directions.pop(), "target_type": target_type(row["question"]),
            "predicted_span": answer, "reference_spans": sorted(golds)}


class BoundaryFeedback(DiverseDisagreementFeedback):
    def __init__(self, train_ids, dataset="searchqa"):
        super().__init__(train_ids, condition="D_boundary", dataset=dataset)

    def select(self, rows, eligible, ordinary, k, seed):
        # Start with the diverse batch so sparse boundary evidence can fall back
        # to exactly the same selection and audit.
        fallback, fallback_priority, audit = super().select(rows, eligible, ordinary, k, seed)
        failures = {row["id"]: row for row in rows if row["id"] in audit["failure_labels"]}
        cases = {}
        for qid, row in failures.items():
            case = boundary_case(row, audit["failure_labels"][qid]["kind"])
            if case is not None:
                cases[qid] = case
        audit["boundary_cases"] = cases
        audit["boundary_selection"] = {"mode": "diverse_fallback"}
        if k != 3 or len(cases) < 3:
            return fallback, fallback_priority, audit

        priority = {row["id"] for row in eligible}
        order = Random(seed).sample(list(cases), len(cases))
        by_direction = {direction: [qid for qid in order if cases[qid]["direction"] == direction]
                        for direction in ("missing_words", "extra_words")}
        near_duplicate = {frozenset((left, right)): jaccard(failures[left]["question"],
                                                           failures[right]["question"]) >= .80
                          for left, right in combinations(order, 2)}

        # Two support cases teach one correction direction. The opposite case
        # helps the optimizer avoid turning that correction into a universal rule.
        def candidate_triples():
            for direction, group in by_direction.items():
                opposite = "extra_words" if direction == "missing_words" else "missing_words"
                for first_support, second_support in combinations(group, 2):
                    if near_duplicate[frozenset((first_support, second_support))]:
                        continue
                    for contrast in by_direction[opposite]:
                        if not any(near_duplicate[frozenset((other, contrast))] for other in (first_support, second_support)):
                            yield first_support, second_support, contrast

        def rank(triple):
            first_support, second_support, contrast = triple
            types = [cases[qid]["target_type"] for qid in triple]
            return (any(qid in priority for qid in triple),
                    sum(types[2] is not None and t == types[2] for t in types[:2]),
                    types[0] is not None and types[0] == types[1],
                    sum(qid in priority for qid in (first_support, second_support, contrast)))

        chosen = max(candidate_triples(), key=rank, default=None)
        if chosen is None:
            return fallback, fallback_priority, audit
        first_support, second_support, contrast = chosen
        selected = set(chosen)
        audit["boundary_selection"] = {"mode": "paired_boundary", "support": [first_support, second_support], "contrast": contrast}
        audit["selection_order"] = list(chosen)
        audit["covered_causes"] = sorted({audit["failure_labels"][qid]["kind"] for qid in chosen
                                          if audit["failure_labels"][qid]["confidence"] != "low"
                                          and audit["failure_labels"][qid]["kind"] != "reference_conflict"})
        return selected, [row for row in eligible if row["id"] in selected], audit
