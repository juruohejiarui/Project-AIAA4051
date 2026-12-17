"""Training-only regression probes and weighted selection for Option B."""
from collections import Counter, defaultdict
from random import Random

from tqdm import tqdm

from baseline.evaluation import run_qa
from baseline.io import digest, read_json, write_json
from sampling_local import DiverseDisagreementFeedback, key


PROBE_COUNTS = {"searchqa": 8, "hotpotqa": 16}


def choose_probes(items, dataset, seed):
    ordered = sorted(items, key=lambda item: item["id"])
    return Random(seed).sample(ordered, min(PROBE_COUNTS[dataset], len(ordered)))


def valid(row):
    return not row["error"] and not row["provider_refusal"]


def is_regression(previous, current):
    """Compare valid answers to the same question and context along one lineage."""
    return (previous is not None and key(previous) == key(current) and valid(previous)
            and valid(current) and previous["em"] == 1 and current["em"] == 0)


class ProbeClient:
    def __init__(self, client):
        self.config, self.counter, self.client = client.config, client.counter, client

    def chat(self, *args, **kwargs):
        return self.client.chat(*args, **dict(kwargs, phase="probe"))


class WeightedFeedback(DiverseDisagreementFeedback):
    def __init__(self, train_ids, probes, *, dataset, client, output, telemetry, regression_weight):
        super().__init__(train_ids, condition="D_weighted", dataset=dataset)
        self.client, self.output, self.telemetry = ProbeClient(client), output, telemetry
        self.probes = {item["id"]: item for item in probes}
        if not self.probes.keys() <= self.train_ids:
            raise ValueError("Regression probes must come exclusively from train")
        self.regression_weight = regression_weight
        self.population, self.skills = [], {}
        self.observations, self.probe_rows = {}, {}
        self.lineage = {}
        self.cause_history = defaultdict(set)
        self.current_causes = defaultdict(set)
        self.active_regressions = set()

    def set_parents(self, population):
        self.population = population
        self.skills.update({parent.id: parent.content for parent in population})
        self.diagnoser.set_parents(population)

    def probe(self, skill, item):
        cache_key = digest(skill), item["id"]
        if cache_key not in self.observations:
            destination = self.output / "regression_probes" / cache_key[0]
            path = destination / "predictions" / item["id"] / "result.json"
            row = read_json(path) if path.exists() else None
            if row is None or not valid(row):
                row = run_qa(self.client, item, skill, split="train", round_no=self.round,
                             seed=self.client.config["seed"], condition=self.condition, out_dir=destination)
            if row["skill_hash"] != cache_key[0] or row["split"] != "train" or row["id"] != cache_key[1]:
                raise ValueError("Regression probe does not match its training skill or question")
            self.observations[cache_key] = row
        return self.observations[cache_key]

    def observe(self, rows):
        super().observe(rows)
        for kind, ids in self.current_causes.items():
            self.cause_history[kind].update(ids)
        self.current_causes.clear()
        for row in rows:
            if row["id"] in self.probes and valid(row):
                self.observations.setdefault((row["skill_hash"], row["id"]), row)
        self.probe_rows.clear()
        self.lineage.clear()
        for parent in self.population:
            identity = digest(parent.content)
            ancestor_ids = parent.parent_ids
            if len(ancestor_ids) > 1 or any(ancestor not in self.skills for ancestor in ancestor_ids):
                raise ValueError("Expected a known single mutation ancestor")
            ancestor = self.skills[ancestor_ids[0]] if ancestor_ids else None
            comparisons = {}
            for item in tqdm(self.probes.values(), ascii=True, unit="question",
                             desc=f"{self.dataset} train probes g{self.round} {parent.id}"):
                after = self.probe(parent.content, item)
                before = self.probe(ancestor, item) if ancestor is not None else None
                self.probe_rows[identity, item["id"]] = after
                comparisons[item["id"]] = {
                    "ancestor": before["em"] if before and valid(before) else None,
                    "current": after["em"] if valid(after) else None,
                    "regressed": is_regression(before, after),
                    "same_context": bool(before and key(before) == key(after)),
                    "previous_observation": before["observation_id"] if before else None,
                    "current_observation": after["observation_id"],
                }
                if valid(after) and after["em"] == 1:
                    self.successes.add(key(after))
            self.lineage[parent.id] = comparisons
            denominator = sum(p["ancestor"] == 1 and p["same_context"] and p["current"] is not None
                              for p in comparisons.values())
            regressions = sum(p["regressed"] for p in comparisons.values())
            self.telemetry.scalar(f"probe/{parent.id}/regressions", regressions, self.round)
            self.telemetry.scalar(f"probe/{parent.id}/ancestor_correct", denominator, self.round)
            write_json(self.output / "regression_probes" / f"g{self.round}_{parent.id}.json", {
                "ancestor_ids": ancestor_ids, "cases": comparisons, "ancestor_correct": denominator,
                "regressions": regressions, "regression_rate": regressions / denominator if denominator else None,
            })

    def build(self, rows, items, out_dir, seed, config, counter):
        identity, = {row["skill_hash"] for row in rows}
        comparisons = self.lineage[out_dir.parent.name]
        self.active_regressions = {qid for qid, entry in comparisons.items() if entry["regressed"]}
        present = {row["id"] for row in rows}
        extras = []
        for qid in self.probes.keys() - present:
            row = self.probe_rows[identity, qid]
            if row["em"] == 0 and valid(row):
                extras.append(dict(row, round=self.round, cached=False))
                write_json(out_dir / "predictions" / qid / "conversation.json", [
                    {"role": "assistant", "content": row["raw_response"]},
                    {"role": "system", "content": f"[EVALUATION RESULT]\nGold answers: {row['gold_answers']!r}\nEM: {row['em']}\nF1: {row['f1']}"},
                ])
        extras.sort(key=lambda row: row["id"])
        feedback, audit = super().build([*rows, *extras], [*items, *(self.probes[row["id"]] for row in extras)],
                                        out_dir, seed, config, counter)
        audit["extra_probe_failure_ids"] = [row["id"] for row in extras]
        audit["probe_comparisons"] = comparisons
        return feedback, audit

    def select(self, rows, eligible, ordinary, k, seed):
        failures = [row for row in rows if row["em"] == 0 and valid(row)]
        labels, audit = self.diagnoser(failures, seed)
        priority = {row["id"] for row in eligible}
        current = Counter(kind for kind, _ in labels.values())
        lifetime = {kind: set(ids) for kind, ids in self.cause_history.items()}
        for qid, (kind, _) in labels.items():
            lifetime.setdefault(kind, set()).add(qid)
            self.current_causes[kind].add(qid)
        # Smooth the current distribution with four pseudo-observations drawn
        # from the history of distinct question IDs for each error type.
        prior_total = sum(map(len, lifetime.values()))
        distribution = {kind: (count + 4 * len(lifetime[kind]) / max(1, prior_total)) / (len(failures) + 4)
                        for kind, count in current.items()}
        weights = {}
        for row in failures:
            qid = row["id"]
            kind, confidence = labels[qid]
            evidence_weight = {"low": 0.2, "medium": 0.65, "high": 1.0}[confidence]
            smoothed_frequency = distribution[kind]
            sibling_solved = qid in priority
            regressed = qid in self.active_regressions
            score = evidence_weight * (0.60 + 2 * smoothed_frequency) + 0.35 * sibling_solved + self.regression_weight * regressed
            if kind == "reference_conflict":
                score = 0
            weights[qid] = {
                "kind": kind, "confidence": confidence, "importance": smoothed_frequency, "evidence": evidence_weight,
                "sibling_correct": sibling_solved, "regression": regressed, "base_score": score,
                "pool": "probe" if qid in self.probes else "batch",
            }

        order = Random(seed).sample(list(weights), len(weights))
        ranked = sorted(order, key=lambda qid: weights[qid]["base_score"], reverse=True)
        selected, covered, choices = [], Counter(), []
        # Discount types already selected. The first slot can still prioritize
        # a measured regression or a miss another parent solved.
        for _ in range(min(k, len(order))):
            def marginal(qid):
                kind = weights[qid]["kind"]
                known = weights[qid]["confidence"] != "low" and kind != "reference_conflict"
                return weights[qid]["base_score"] / (1 + covered[kind]) + 0.30 * (known and not covered[kind])
            pool = order
            if not selected:
                regressions = [qid for qid in order if weights[qid]["regression"]
                               and weights[qid]["kind"] != "reference_conflict"]
                siblings = [qid for qid in order if qid in priority and weights[qid]["kind"] != "reference_conflict"]
                pool = (regressions if self.regression_weight else []) or siblings or order
            choice = max(pool, key=marginal)
            choices.append({"id": choice, "marginal_score": marginal(choice)})
            selected.append(choice)
            if weights[choice]["confidence"] != "low" and weights[choice]["kind"] != "reference_conflict":
                covered[weights[choice]["kind"]] += 1
            order.remove(choice)

        audit.update(failure_weights=weights, selection_order=selected, selection_scores=choices,
                     ranked_failure_ids=ranked,
                     covered_causes=sorted(covered), failure_counts=dict(current),
                     failure_shares={kind: count / len(failures) for kind, count in current.items()},
                     regression_weight=self.regression_weight)
        return set(selected), [row for row in eligible if row["id"] in selected], audit
