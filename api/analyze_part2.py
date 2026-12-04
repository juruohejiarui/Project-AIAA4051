"""Rebuild the Part 2 baseline inventory and statistics from the frozen local run."""
import random
import re
import sys
from collections import Counter
from itertools import combinations
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "Baseline"), str(ROOT / "Baseline/vendor/GraphSkillEvo")]

from baseline.evaluation import score
from baseline.io import digest, read_json, write_json

RUN = ROOT / "api/runs/vllm-20261202"
DATA = ROOT / "Baseline/data/prepared"
OUTPUT = ROOT / "results/part2"
SAMPLE_SEED = 4051
PER_STRATUM = 12
STRATA = ("f1_zero", "f1_positive")
CATEGORIES = {
    "format": "缺失完整答案标签或答复被截断，提取结果是残片。",
    "form": "所指实体或事实基本一致，名称、数字写法、称谓或句式不同。",
    "granularity": "核心定位大致正确，答案范围、细化层级或覆盖内容与参考不同。",
    "target": "输出实体、属性、事件、答案类型或题目约束错位。",
    "reference": "题干目标不明确、参考与题干不对应，或存在上下文支持的替代答案。",
    "unresolved": "可见证据不足以判断语义原因。",
}
SURFACE_DIAGNOSES = {
    "missing_answer_tags": "原始输出无完整答案标签，按原评测提取规则计分。",
    "valid_tags_f1_zero": "原始输出有完整标签，EM=0 且 F1=0，语义原因待复核。",
    "valid_tags_f1_positive": "原始输出有完整标签，EM=0 但 F1>0，语义原因待复核。",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_rows(path, dataset, split, ids, items, skill_hash=None):
    rows = read_json(path)
    require(len(ids) == len(rows) and len(ids) == len(set(ids)), f"{path}: count/duplicate mismatch")
    require(set(ids) == {row["id"] for row in rows} == items.keys(), f"{path}: ID mismatch")
    require([row["id"] for row in rows] == ids, f"{path}: ID order mismatch")
    for row in rows:
        item = items[row["id"]]
        require((row["dataset"], row["split"]) == (dataset, split), f"{path}: wrong split")
        require(row["question"] == item["question"] and row["gold_answers"] == item["answers"],
                f"{path}: fixed example changed: {row['id']}")
        require(row["visible_context_hash"] == digest(row["visible_context"]),
                f"{path}: context hash mismatch: {row['id']}")
        require(row["context_truncated"] == (row["visible_context"] != item["context"]),
                f"{path}: context truncation flag mismatch: {row['id']}")
        has_tags = bool(re.search(r"<answer>.*?</answer>", row["raw_response"], re.S | re.I))
        require(row["format_ok"] == has_tags, f"{path}: format flag mismatch: {row['id']}")
        require(not row["error"] and not row["provider_refusal"], f"{path}: unsuccessful request")
        if skill_hash is not None:
            require(row["skill_hash"] == skill_hash, f"{path}: skill mismatch")
        own = score(row["raw_response"], row["gold_answers"], dataset)
        require(all(row[k] == own[k] for k in ("em", "f1", "predicted_answer")),
                f"{path}: original score mismatch: {row['id']}")
    return rows


def stratum(row):
    return STRATA[row["f1"] > 0]


def surface_category(row):
    return f"valid_tags_{stratum(row)}" if row["format_ok"] else "missing_answer_tags"


def review_plan(failures, split):
    rng = random.Random(SAMPLE_SEED)
    for key in STRATA:
        population = sorted((r["id"] for r in failures if stratum(r) == key))
        sampled = population if split == "dev" else sorted(
            rng.sample(population, min(len(population), PER_STRATUM))
        )
        yield key, {"population_n": len(population), "sample_ids": sampled}


def summarize(rows):
    fails = [r for r in rows if r["em"] == 0]
    return {
        "n": len(rows),
        "failed_n": len(fails),
        "failure_rate": len(fails) / len(rows),
        "em": mean(r["em"] for r in rows),
        "f1": mean(r["f1"] for r in rows),
        "failure_mean_f1": mean(r["f1"] for r in fails) if fails else None,
        "failure_f1_counts": dict(Counter(stratum(r) for r in fails)),
        "failure_surface_counts": dict(Counter(surface_category(r) for r in fails)),
        "failure_finish_reasons": dict(Counter(
            r["attempts"][-1]["usage"]["finish_reason"] for r in fails
        )),
        "input_context_truncated_n": sum(r["context_truncated"] for r in rows),
    }


def analyze_split(dataset, split, data, run, frozen_skill):
    ids = read_json(data / f"{split}_ids.json")
    items = {i["id"]: i for i in read_json(data / f"{split}.json")}
    baseline_path = run / ("B/final_dev_outputs.json" if split == "dev" else "test/B/outputs.json")
    rows = verified_rows(baseline_path, dataset, split, ids, items, frozen_skill)
    fails = [r for r in rows if not r["em"]]
    plan = dict(review_plan(fails, split))
    reviews = read_json(OUTPUT / f"{split}_reviews.json")[dataset]
    require(set(reviews) == {i for record in plan.values() for i in record["sample_ids"]},
            f"{dataset}/{split}: review coverage differs from sampling plan")
    for qid, review in reviews.items():
        require(review["category"] in CATEGORIES, f"{qid}: unknown category")
    paired = {}
    if split == "dev":
        for arm in ("N", "I"):
            paired[arm] = {r["id"]: r for r in verified_rows(
                run / arm / "final_dev_outputs.json", dataset, split, ids, items
            )}

    inventory = []
    for row in fails:
        qid = row["id"]
        review = reviews.get(qid)
        surface = surface_category(row)
        response_hash = digest(row["raw_response"])
        if review:
            require(review["response_sha256"] == response_hash, f"{qid}: stale review")
        inventory.append({
            **{k: row[k] for k in (
                "id", "question", "gold_answers", "predicted_answer", "em", "f1",
                "observation_id", "condition", "round", "format_ok", "raw_response",
                "visible_context_hash", "context_truncated", "skill_hash"
            )},
            "response_sha256": response_hash,
            "difficulty": items[qid]["metadata"].get("level"),
            "finish_reason": row["attempts"][-1]["usage"]["finish_reason"],
            "surface_category": surface,
            "review_category": review["category"] if review else None,
            "category": review["category"] if review else surface,
            "diagnosis": review["diagnosis"] if review else SURFACE_DIAGNOSES[surface],
            "dev_comparators": {
                arm: {k: indexed[qid][k] for k in ("predicted_answer", "em", "f1")}
                for arm, indexed in paired.items()
            },
        })

    stats = summarize(rows)
    stats["source"] = str(baseline_path.relative_to(ROOT))
    stats["source_sha256"] = digest(baseline_path.read_bytes())
    stats["review_plan"] = plan
    stats["reviewed_n"] = len(reviews)
    stats["review_counts"] = dict(Counter(r["category"] for r in reviews.values()))
    for record in plan.values():
        record["review_counts"] = dict(Counter(reviews[qid]["category"] for qid in record["sample_ids"]))
    if split == "dev":
        stats["paired_transitions"] = {
            arm: dict(Counter(
                f"{int(indexed[r['id']]['em'])}->{int(r['em'])}" for r in rows
            ))
            for arm, indexed in paired.items()
        }
        stats["failed_under_all_three_arms"] = sum(
            not any(indexed[r["id"]]["em"] for indexed in paired.values()) for r in fails
        )
    if dataset == "hotpotqa":
        stats["difficulty"] = {
            level: summarize([r for r in rows if items[r["id"]]["metadata"]["level"] == level])
            for level in sorted({i["metadata"]["level"] for i in items.values()})
        }
    recorded = (
        read_json(run / "B/summary.json")["dev"] if split == "dev" else
        read_json(run / "completed.json")["results"]["B"]["metrics"]
    )
    require(stats["n"] == recorded["n"] and stats["n"] - stats["failed_n"] == recorded["correct"],
            f"{dataset}/{split}: recorded count mismatch")
    require(all(isclose(stats[k], recorded[k]) for k in ("em", "f1")),
            f"{dataset}/{split}: recorded EM/F1 mismatch")
    return stats, inventory


def main():
    metadata = {}
    for dataset, folder in (("searchqa", "searchqa"), ("hotpotqa", "hotpotqa_course")):
        data, run = DATA / folder, RUN / dataset
        best = read_json(run / "B/summary.json")["best"]
        skill = (run / "B/best_skill.md").read_text(encoding="utf-8")
        skill_hash = digest(skill)
        freeze = read_json(run / "freeze.json")
        require(skill == freeze["skills"]["B"] == best["content"], f"{dataset}: B skill changed")
        completed = read_json(run / "completed.json")
        require(completed["freeze_id"] == freeze["freeze_id"]
                and freeze["sources"]["B"] == completed["results"]["B"]["source"] == "B",
                f"{dataset}: test does not match B freeze")
        for filename in ("best_skill.md", "final_dev_outputs.json", "summary.json"):
            require(digest((run / "B" / filename).read_bytes()) == freeze["artifacts"]["B"][filename],
                    f"{dataset}: frozen hash mismatch: {filename}")
        parsed = read_json(run / "B/best_skill.json")
        require(parsed["hash"] == skill_hash, f"{dataset}: skill graph hash mismatch")
        manifest = read_json(data / "manifest.json")
        ids = {split: read_json(data / f"{split}_ids.json") for split in ("train", "dev", "test")}
        require(ids == read_json(run / "policy.json")["ids"], f"{dataset}: run split changed")
        require(all(set(a).isdisjoint(b) for a, b in combinations(ids.values(), 2)),
                f"{dataset}: fixed splits overlap")
        require({k: len(v) for k, v in ids.items()} == manifest["counts"],
                f"{dataset}: manifest counts changed")
        metadata[dataset] = {
            "selected_skill": best["id"],
            "skill_hash": skill_hash,
            "nodes": len(parsed["nodes"]),
            "routes": len(parsed["routes"]),
            "freeze_id": freeze["freeze_id"],
            "skill_file": str((run / "B/best_skill.md").relative_to(ROOT)),
            "manifest_counts": manifest["counts"],
            "split_seed": manifest["seed"],
        }

    for split in ("dev", "test"):
        inventory = {}
        summary = {
            "run": str(RUN.relative_to(ROOT)),
            "split": split,
            "review_taxonomy": CATEGORIES,
            "sample_seed": SAMPLE_SEED if split == "test" else None,
            "max_sample_per_f1_stratum": PER_STRATUM if split == "test" else None,
            "dataset_results": {},
        }
        for dataset, folder in (("searchqa", "searchqa"), ("hotpotqa", "hotpotqa_course")):
            data, run = DATA / folder, RUN / dataset
            stats, inventory[dataset] = analyze_split(dataset, split, data, run, metadata[dataset]["skill_hash"])
            summary["dataset_results"][dataset] = {**metadata[dataset], **stats}
        write_json(OUTPUT / f"{split}_failure_inventory.json", inventory)
        write_json(OUTPUT / f"{split}_statistics.json", summary)


if __name__ == "__main__":
    main()
