"""Estimate semantic false negatives using the expanded stratified HotpotQA audit."""
import random
from collections import Counter
from math import sqrt

from analyze_part2 import OUTPUT, digest, read_json, require, write_json

EXTRA_SEED = 4052
EXTRA_PER_STRATUM = 48
LABELS = {
    "E": "equivalent",
    "D": "scope_difference",
    "W": "answer_mismatch",
    "X": "extraction_failure",
    "R": "reference_issue",
}


def annotate(row, decision):
    label, reason, response_sha256 = decision
    require(response_sha256 == digest(row["raw_response"]), f"Stale review: {row['id']}")
    require(not row["em"] and row["format_ok"] == (label != "X"), f"Wrong scope: {row['id']}")
    return {
        **{k: row[k] for k in (
            "id", "question", "predicted_answer", "gold_answers", "em", "f1", "response_sha256"
        )},
        "equivalence_category": LABELS[label],
        "reason": reason,
        "review_batch": "expanded",
    }


def main():
    original = read_json(OUTPUT / "semantic_equivalence.json")["groups"]
    test = original["hotpotqa/test"]
    new_reviews = read_json(OUTPUT / "hotpotqa_expanded_reviews.json")
    failures = read_json(OUTPUT / "test_failure_inventory.json")["hotpotqa"]
    prior = test["reviewed_cases"]
    prior_ids = {r["id"] for r in prior}
    rng = random.Random(EXTRA_SEED)
    strata = {}
    variance = estimate = 0.0
    for positive, name in enumerate(("f1_zero", "f1_positive")):
        population = sorted(
            (r for r in failures if bool(r["f1"]) == positive), key=lambda r: r["id"]
        )
        pool = [r for r in population if r["id"] not in prior_ids]
        sampled = rng.sample(pool, EXTRA_PER_STRATUM)
        judgments = new_reviews[str(positive)]
        require(set(judgments) == {r["id"] for r in sampled}, f"Wrong sampling IDs: {name}")
        cases = [{**r, "review_batch": "original"} for r in prior if bool(r["f1"]) == positive]
        cases.extend(annotate(r, judgments[r["id"]]) for r in sampled)
        counts = Counter(r["equivalence_category"] for r in cases)
        n, population_n = len(cases), len(population)
        fraction = counts["equivalent"] / n
        weight = population_n / len(failures)
        # Sample variance of a binary indicator, with finite-population correction.
        variance += weight**2 * (1 - n / population_n) * fraction * (1 - fraction) / (n - 1)
        estimate += weight * fraction
        strata[name] = {
            "failure_population_n": population_n,
            "reviewed_n": n,
            "category_counts": dict(counts),
            "equivalent_fraction": fraction,
            "cases": cases,
        }

    dev_group = original["hotpotqa/dev"]
    dev_inventory = read_json(OUTPUT / "dev_failure_inventory.json")["hotpotqa"]
    levels = {r["id"]: r["difficulty"] for r in dev_inventory}
    dev_levels = {
        level: dict(Counter(r["equivalence_category"] for r in dev_group["reviewed_cases"]
                            if levels[r["id"]] == level))
        for level in ("easy", "medium", "hard")
    }
    require(sum(sum(counts.values()) for counts in dev_levels.values()) == dev_group["failed_n"],
            "Dev difficulty coverage changed")

    interval = [max(0, estimate - 1.96 * sqrt(variance)), min(1, estimate + 1.96 * sqrt(variance))]
    confirmed = sum(s["category_counts"]["equivalent"] for s in strata.values())
    official = test["official_correct_n"]
    n_test = test["evaluated_n"]
    write_json(OUTPUT / "hotpotqa_equivalence_expanded.json", {
        "rubric": "Credit alternative expressions of the same requested answer. "
                  "Do not credit changes in scope, quantity constraints, target, or incomplete extraction.",
        "sampling": "Original random sample plus a new simple random sample without replacement "
                    "from the unreviewed balance of each F1 stratum.",
        "additional_seed": EXTRA_SEED,
        "dev": {
            "evaluated_n": dev_group["evaluated_n"],
            "failed_n": dev_group["failed_n"],
            "official_correct_n": dev_group["official_correct_n"],
            "category_counts": dev_group["category_counts"],
            "categories_by_difficulty": dev_levels,
        },
        "test": {
            "evaluated_n": n_test,
            "official_correct_n": official,
            "failed_n": len(failures),
            "reviewed_n": sum(s["reviewed_n"] for s in strata.values()),
            "confirmed_equivalent_n": confirmed,
            "confirmed_credit_accuracy": (official + confirmed) / n_test,
            "estimated_equivalent_fraction_of_failures": estimate,
            "approximate_design_based_95_percent_interval": interval,
            "estimated_accuracy_crediting_equivalent_answers": (official + len(failures) * estimate) / n_test,
            "approximate_credited_accuracy_interval": [
                (official + len(failures) * bound) / n_test for bound in interval
            ],
            "strata": strata,
        },
    })


if __name__ == "__main__":
    main()
