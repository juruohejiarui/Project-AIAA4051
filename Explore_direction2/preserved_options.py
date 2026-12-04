"""Append evidence to B's feedback or replace at most one of B's sampled failures."""

from itertools import combinations
from random import Random
import re

from baseline.evaluation import normalize_answer
from baseline.feedback import BaselineFeedback
from boundary_sampling import boundary_case, target_type
from contrast_options import gold_span, span
from explore.pairing import jaccard
from sampling_local import DisagreementFeedback, key


def observed_boundary(row):
    """Return a supported answer-scope mismatch, without assigning a hidden reasoning error."""
    if row["error"] or row["provider_refusal"] or not row["format_ok"]:
        return None
    case = boundary_case(row, None)
    if case:
        return case["direction"]
    # A shortened entity can be absent verbatim even when its expanded form is cited.
    if gold_span(row):
        answer = normalize_answer(row["predicted_answer"])
        expanded = re.sub(r"\b(?:f c|fc)$", "football club", answer)
        references = {normalize_answer(gold) for gold in row["gold_answers"]}
        if expanded != answer and references == {expanded}:
            return "missing_words"
    return None


def independent(left, right):
    left_answers = {normalize_answer(a) for a in left["gold_answers"]}
    right_answers = {normalize_answer(a) for a in right["gold_answers"]}
    return (left["id"] != right["id"] and left_answers.isdisjoint(right_answers)
            and jaccard(left["question"], right["question"]) < 0.65)


def scope_cue(question, direction):
    if direction == "missing_words":
        return re.search(r"\b(?:abbreviat(?:ion|ed)|acronym|initials|short name|nickname|short for|what year)\b",
                         question, re.I)
    return re.search(r"\b(?:full (?:name|title|date)|official (?:name|title)|complete (?:name|title))\b",
                     question, re.I)


def answer_type(question):
    if re.search(r"\b(?:football|soccer|rugby) club\b", question, re.I):
        return "sports_club"
    if re.search(r"\bwhat year\b", question, re.I):
        return "date"
    return target_type(question)


def observed_success(row):
    quote = span(row, row["predicted_answer"])
    if not quote:
        return {}
    supports = {direction: quote for direction in ("missing_words", "extra_words")
                if scope_cue(row["question"], direction)}
    # An adjacent qualifier in the evidence and explanation was correctly left out.
    answer = re.escape(row["predicted_answer"].strip())
    qualifier = rf"(?<!\w){answer}\s*\([^()\n]{{2,50}}\)"
    match = re.search(qualifier, row["visible_context"], re.I)
    explanation = re.split(r"<answer>", row["raw_response"], maxsplit=1, flags=re.I)[0]
    if match and match.group(0).casefold() in explanation.casefold():
        supports["missing_words"] = match.group(0)
    return supports


class AppendContrast(BaselineFeedback):
    def __init__(self, ids, dataset):
        self.ids = set(ids)
        self.dataset = dataset
        self.examples = {}
        self.successes = {}

    def observe(self, rows):
        for row in rows:
            if (row["dataset"] != self.dataset or row["id"] not in self.ids
                    or row["split"] != "train" or row["condition"] != "A_append"):
                raise ValueError("Only this arm's training observations may enter the success pool")
            if row["em"] and row["format_ok"] and not row["error"] and not row["provider_refusal"] and not row["cached"]:
                self.successes[key(row)] = row
                supports = observed_success(row)
                if supports:
                    self.examples[key(row)] = (row, supports)

    def build(self, rows, items, out_dir, seed, config, counter):
        base, audit = super().build(rows, items, out_dir, seed, config, counter)
        text, appended, used = base, [], set()
        by_id = {row["id"]: row for row in rows}
        for failure_id in audit["selected_failure_ids"]:
            failure = by_id[failure_id]
            direction = observed_boundary(failure)
            if direction is None:
                continue
            target = answer_type(failure["question"])
            success_order = sorted(self.examples.values(),
                                   key=lambda example: -jaccard(failure["question"], example[0]["question"]))
            contrasts = []
            for success, supports in success_order:
                if (success["id"] in used or target is None or answer_type(success["question"]) != target
                        or direction not in supports or not independent(failure, success)):
                    continue
                contrasts.append((success, supports[direction], "boundary"))
            # A successful answer to the same item can verify the intended scope directly.
            same_question = self.successes.get(key(failure))
            if same_question is not None and same_question["id"] not in used:
                quote = span(same_question, same_question["predicted_answer"])
                if quote:
                    contrasts.append((same_question, quote, "same_question"))
            for success, quote, source in contrasts:
                supplement = (
                    f'\n\n### Answer scope contrast for trajectory {failure_id}\n'
                    f'The failed answer and the reference differ in scope ({direction}). '
                    'Decide which scope the question requests and check it against the supplied evidence.\n'
                    f'Training success: {success["question"]}\n'
                    f'Supported answer: {success["predicted_answer"]}\n'
                    f'Context excerpt: {quote}'
                )
                if counter.count(text + supplement) <= config["feedback_max_tokens"]:
                    text += supplement
                    appended.append({"failure_id": failure_id, "success_id": success["id"], "source": source})
                    used.add(success["id"])
                    break
        direct = sum(pair["source"] == "same_question" for pair in appended)
        audit.update(mode="append_contrast", base_feedback_tokens=counter.count(base),
                     feedback_tokens=counter.count(text), appended_pairs=appended,
                     same_question=direct, similar_task=len(appended) - direct,
                     unpaired=len(audit["selected_failure_ids"]) - len(appended))
        return text, audit


class CorroboratedSelection(DisagreementFeedback):
    def __init__(self, ids, dataset):
        super().__init__(ids, condition="B_corroborate", dataset=dataset)

    def select(self, rows, eligible, ordinary, k, seed):
        original = {row["id"] for row in ordinary}
        cases = {row["id"]: observed_boundary(row) for row in rows if not row["em"]}
        audit = {"sampling_decision": "keep_original", "swap": None, "supported_pair": None}

        def supports(anchor, other):
            direction = cases[anchor["id"]]
            return direction and direction == cases[other["id"]] and independent(anchor, other)

        for left, right in combinations(ordinary, 2):
            if supports(left, right):
                audit.update(sampling_decision="keep_supported_pair", supported_pair=[left["id"], right["id"]])
                return original, [], audit
        if len(ordinary) < 2:
            return original, [], audit

        pool = [row for row in rows if row["id"] in cases and row["id"] not in original]
        Random(seed).shuffle(pool)
        priority = {row["id"] for row in eligible}
        for anchor in ordinary:
            if not cases[anchor["id"]]:
                continue
            # Keep supported errors and independent breadth. Swap only an unverified or duplicate case.
            weak = [row for row in ordinary if row["id"] != anchor["id"]
                    and (not cases[row["id"]] or not independent(row, anchor))]
            if not weak:
                continue
            drop = min(weak, key=lambda row: bool(cases[row["id"]]))
            retained = [row for row in ordinary if row["id"] != drop["id"]]
            candidates = [row for row in pool if supports(anchor, row)
                          and all(independent(row, kept) for kept in retained)]
            added = max(candidates, key=lambda row: row["id"] in priority, default=None)
            if added is not None:
                audit.update(sampling_decision="add_independent_support",
                             swap={"removed": drop["id"], "added": added["id"]},
                             supported_pair=[anchor["id"], added["id"]])
                return (original - {drop["id"]}) | {added["id"]}, [added], audit
        return original, [], audit
