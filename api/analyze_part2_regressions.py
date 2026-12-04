"""Replay answer-form rules and completion stress cases against the frozen predictions."""
import random
import re
from collections import Counter

from analyze_part2 import OUTPUT, RUN, digest, read_json, require, score, write_json
from graphskillevo.envs.searchqa.evaluator import normalize_answer

SEED = 4053
SAMPLE_SIZE = 120

# Whole-answer, question-scoped groups for a retrospective rules audit.
# Several groups were identified in the preceding failure review.
ALIASES = (
    ("academy", r"school|university", ("University of the District of Columbia", "UDC")),
    ("academy", r"school|university", ("University of Pennsylvania", "UPenn")),
    ("stage_name", r"who|which singer", ("Joanna Noëlle Levesque", "JoJo")),
    ("stage_name", r"who|which .*actor", ("Tommy Tam Fu-Wing", "Ti Lung")),
    ("stage_name", r"who", ("Gerard Marenghi", "Jerry Maren", "Gerard Marenghi (born January 24, 1920)")),
    ("stage_name", r"who|which", ("Timothy Allen Dick", "Tim Allen")),
    ("acronym", r"network|broadcaster", ("Columbia Broadcasting System", "CBS")),
    ("league", r"conference|league", ("Big Ten Conference", "Big Ten")),
    ("league", r"conference|league", ("Big 12 Conference", "Big 12")),
)
NUMBERS = dict(enumerate((
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty",
)))
NUMBER_WORDS = {word: value for value, word in NUMBERS.items()}
ATOM = r"(?:[0-9]+|%s)" % "|".join(NUMBER_WORDS)
NUMERIC_QUESTION = (
    r"how many|how old|how large|how long|how much|what .*number|"
    r"what .*rank|which .*rank|which .*numbers|these (?:2|two) numbers"
)


def number_value(answer):
    return int(answer) if answer.isdecimal() else NUMBER_WORDS[answer]


def form_rule(answer, question):
    clean = normalize_answer(answer)
    for family, scopes, variants in ALIASES:
        if re.search(scopes, question, re.I) and clean in map(normalize_answer, variants):
            return (family, normalize_answer(variants[0])), variants[0]

    raw = answer.strip().lower()
    if not re.search(NUMERIC_QUESTION, question, re.I):
        return None, answer
    # Accept grouped digits but preserve decimals, signs, inequalities and units as written.
    raw = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", raw)
    pair = re.fullmatch(rf"({ATOM})\s*(?:and|&)\s*({ATOM})", raw)
    if pair:
        lhs, rhs = [number_value(t) for t in pair.groups()]
        return ("numeric_pair", lhs, rhs), f"{lhs} and {rhs}"
    count = re.fullmatch(rf"({ATOM})", raw)
    rank = re.fullmatch(rf"number\s+({ATOM})", raw) if re.search("rank", question, re.I) else None
    if count or rank:
        value = number_value((count or rank).group(1))
        return ("number", value), NUMBERS.get(value, str(value))
    return None, answer


def alternative_match(answer, references, question):
    answer_key, _ = form_rule(answer, question)
    return answer_key is not None and any(
        answer_key == form_rule(reference, question)[0] for reference in references
    )


def official(answer, references):
    return int(score(f"<answer>{answer}</answer>", references, "hotpotqa")["em"])


def completion_examples(row):
    answer = row["predicted_answer"]
    before_tag = re.split(r"<answer>", row["raw_response"], flags=re.I)[-2]
    # Use the last model-written line that already contains the answer, if it adds text.
    target = normalize_answer(answer)
    for line in reversed(before_tag.strip().splitlines()):
        line = line.lstrip(" -#>*").strip()
        clean = normalize_answer(line)
        if re.search(rf"(?<!\w){re.escape(target)}(?!\w)", clean) and len(clean.split()) > len(target.split()):
            return line
    return None


def success_replay(row):
    question, references, answer = row["question"], row["gold_answers"], row["predicted_answer"]
    key, rewrite = form_rule(answer, question)
    completion = completion_examples(row)
    require(official(answer, references) == 1, f"Original success did not replay: {row['id']}")
    expanded = [
        ("rewrite_answer_only", rewrite),
        ("complete_sentence_wrapper", f"The answer is {answer}."),
        ("existing_explanation_inside_tag", completion),
    ]
    return {
        "id": row["id"],
        "question": question,
        "predicted_answer": answer,
        "gold_answers": references,
        "response_sha256": digest(row["raw_response"]),
        "rule_family": key[0] if key else None,
        "add_only_em": int(official(answer, references) or alternative_match(answer, references, question)),
        "variants": {
            name: {"answer": output, "official_em": official(output, references)}
            for name, output in expanded if output is not None
        },
    }


def main():
    source = RUN / "hotpotqa/test/B/outputs.json"
    rows = read_json(source)
    successes = sorted((r for r in rows if r["em"] == 1), key=lambda r: r["id"])
    require(len(rows) == len({r["id"] for r in rows}) == 1000 and len(successes) == 659,
            "Frozen test population changed")
    selected = random.Random(SEED).sample(successes, SAMPLE_SIZE)
    cases = [success_replay(r) for r in selected]
    all_rewrites = [
        r["id"] for r in successes
        if not official(form_rule(r["predicted_answer"], r["question"])[1], r["gold_answers"])
    ]

    audit = read_json(OUTPUT / "hotpotqa_equivalence_expanded.json")["test"]
    labels = {r["id"]: r for s in audit["strata"].values() for r in s["cases"]}
    new_hits = []
    for row in rows:
        if row["em"] or not row["format_ok"]:
            continue
        if not alternative_match(row["predicted_answer"], row["gold_answers"], row["question"]):
            continue
        label = labels.get(row["id"])
        numeric_key, _ = form_rule(row["predicted_answer"], row["question"])
        new_hits.append({
            "id": row["id"],
            "question": row["question"],
            "predicted_answer": row["predicted_answer"],
            "gold_answers": row["gold_answers"],
            "existing_audit": label["equivalence_category"] if label else None,
            "verification": (
                "previous_semantic_review" if label else
                "whole_answer_numeric_identity" if numeric_key[0] in ("number", "numeric_pair") else
                "needs_semantic_review"
            ),
            "response_sha256": digest(row["raw_response"]),
        })

    groupings = {}
    for name in (
        "rewrite_answer_only", "complete_sentence_wrapper", "existing_explanation_inside_tag"
    ):
        evaluated = [r for r in cases if name in r["variants"]]
        groupings[name] = {
            "evaluated": len(evaluated),
            "answers_changed": sum(r["variants"][name]["answer"] != r["predicted_answer"] for r in evaluated),
            "downgrades": sum(not r["variants"][name]["official_em"] for r in evaluated),
        }

    example_pairs = [
        ("3", "three", "How many times?"),
        ("7 and 11", "7 & 11", "Which 2 numbers?"),
        ("7 or 11", "7 & 11", "Which 2 numbers?"),
        ("Big Ten", "Big Ten Conference", "In which conference did the team play?"),
        ("Big Ten", "Big 12 Conference", "In which conference did the team play?"),
        ("JoJo", "Joanna Noëlle Levesque", "Which singer?"),
        ("over 9,000", "9,000", "How many employees?"),
        ("11.5", "115", "How many units?"),
    ]
    by_id = {r["id"]: r for r in selected}
    plausible_rewrites = []
    for qid, answer, reason in [
        ("5ae238375542994d89d5b39a", "Terry Alan Crews", "上下文同一人物的全名"),
        ("5a74d9c555429929fddd84fb", "Giuseppe Fortunino Francesco Verdi", "上下文的全名，但题目只求姓氏"),
        ("5ab55b0c554299488d4d995e", "Big 12", "将联盟名称撤去 Conference 后缀"),
        ("5abba3cd554299642a094aee", "6", "将英语数字改成阿拉伯数字"),
    ]:
        row = by_id[qid]
        require(row["em"] == 1 and (
            answer in row["visible_context"]
            or alternative_match(answer, row["gold_answers"], row["question"])
        ), f"Unsubstantiated rewrite: {qid}")
        plausible_rewrites.append({
            "id": qid,
            "question": row["question"],
            "original_answer": row["predicted_answer"],
            "rewritten_answer": answer,
            "reason": reason,
            "official_em": official(answer, row["gold_answers"]),
        })
    write_json(OUTPUT / "hotpotqa_success_regression.json", {
        "run_source": str(source),
        "source_sha256": digest(source.read_bytes()),
        "sample_seed": SEED,
        "success_population_n": len(successes),
        "success_sample_n": len(cases),
        "success_sample_add_only_downgrades": sum(not r["add_only_em"] for r in cases),
        "success_population_rewrite_downgrade_ids": all_rewrites,
        "success_sample_variants": groupings,
        "success_sample": cases,
        "targeted_example_rewrites": plausible_rewrites,
        "test_add_only_new_hits": new_hits,
        "new_hit_existing_audit_counts": dict(Counter(r["existing_audit"] for r in new_hits)),
        "rule_examples": [
            {"prediction": a, "reference": b, "question": q, "alternative_match": alternative_match(a, [b], q)}
            for a, b, q in example_pairs
        ],
    })


if __name__ == "__main__":
    main()
