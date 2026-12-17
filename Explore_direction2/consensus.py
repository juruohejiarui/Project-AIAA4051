"""
回放冻结的答案复核规则。开发集用于选第三份 skill，测试集用于评估整套决策。
"""
import argparse
from collections import Counter
from pathlib import Path
from uuid import uuid4

from run_local import controls
from run_full import DATASETS, StageTelemetry, read, seal, write


def answer(row):
    """
    作用：检查记录是否为有效作答，并归一化答案。
    输入：row：包含格式、错误、拒答和预测文本的评测记录，也可以是 None。
    返回：归一化后的答案字符串。记录无效时返回空字符串。
    """
    from baseline.evaluation import normalize_answer
    if row and row["format_ok"] and not row["error"] and not row["provider_refusal"]:
        return normalize_answer(row["predicted_answer"])
    return ""


def review_needed(base, diverse):
    """
    作用：判断是否值得让第三份 skill 独立作答。
    输入：base：Original 的评测记录；diverse：挑战者的评测记录。
    返回：布尔值。挑战者答案有效且与归一化后的原版答案不同才返回 True。
    """
    proposed = answer(diverse)
    return bool(proposed and proposed != answer(base))


def decide(base, diverse, reviewer):
    """
    作用：决定最终采用哪份答案，并记录原因。
    输入：base：原版记录；diverse：挑战者记录；reviewer：第三份作答记录或 None。
    返回：(采用的评测记录, 原因代码)。满足触发条件且挑战者与复核答案一致时采用挑战者。
    """
    if review_needed(base, diverse) and answer(diverse) == answer(reviewer):
        return diverse, "override"
    if not answer(diverse):
        return base, "invalid_proposal"
    if not review_needed(base, diverse):
        return base, "proposal_agrees"
    return base, "unconfirmed"


def paired(rows, ids):
    """
    作用：检查逐题记录的顺序，以便对同一题做配对比较。
    输入：rows：评测记录列表；ids：固定划分中的有序题目 ID。
    返回：原记录列表。如果 ID 或顺序不同则抛出 ValueError。
    """
    if [row["id"] for row in rows] != ids:
        raise ValueError("Prediction IDs differ from the fixed split")
    return rows


def freeze(dataset, reference, proposal_dir, method, output, signature, shared, ids):
    """
    作用：在开发集上选复核 skill，并保存三份 skill 与实验来源。
    输入：dataset：数据集名；reference：原版目录；proposal_dir、method：挑战者目录和方案名；output：输出目录；signature：配套配置签名；shared：共享初始化目录；ids：有序开发集 ID。
    返回：冻结记录字典，同时写入 freeze.json。若两份初答 skill 相同，复核者为空。
    """
    from baseline.io import digest
    from part3_analysis import checkpoint_data

    baseline_run, challenger_run = reference / "B", proposal_dir / method
    sources = (baseline_run, challenger_run)
    skills = [(s / "best_skill.md").read_text(encoding="utf-8") for s in sources]
    proposal_freeze = read(proposal_dir / "freeze.json")
    if proposal_freeze["skills"][method] != skills[1]:
        raise ValueError("Proposal differs from its frozen skill")
    for source in sources:
        summary = read(source / "summary.json")
        if summary["status"] != "completed" or any(summary[k] != v for k, v in signature.items()):
            raise ValueError(f"Incompatible development run: {source}")
    baseline_dev, challenger_dev = [
        paired(read(run / "final_dev_outputs.json"), ids) for run in sources
    ]
    # 读取原版 B 所有轮次的记录，也包括后来被淘汰的候选。下面过滤初始和重复 skill。
    _, records, evaluations = checkpoint_data(baseline_run, shared)
    ranked = []
    seen_skill_texts = set(skills)
    distinct_proposal = skills[0] != skills[1]
    for record in records.values() if distinct_proposal else ():
        candidate = record["content"]
        if candidate in seen_skill_texts or not candidate.strip() or record["generation"] == 0:
            continue
        seen_skill_texts.add(candidate)
        reviewer_dev = paired(evaluations[record["id"]], ids)
        # 在同一批开发题上比较整套复核策略和原版。候选单独作答的得分只用于打破平局。
        outcomes = [
            (baseline_row["em"], decide(baseline_row, challenger_row, reviewer_row)[0]["em"])
            for baseline_row, challenger_row, reviewer_row in zip(
                baseline_dev, challenger_dev, reviewer_dev
            )
        ]
        repairs = sum(before == 0 and after == 1 for before, after in outcomes)
        regressions = sum(before == 1 and after == 0 for before, after in outcomes)
        ranked.append((record, repairs, regressions))
    if distinct_proposal and not ranked:
        raise ValueError("No distinct evolved B candidate available")
    def reviewer_rank(entry):
        """
        作用：为一个候选复核者生成排序键。
        输入：entry：候选 skill 记录、修复数和退化数的三元组。
        返回：依次为净修复数、负退化数、候选自身开发集 EM 和 F1 的元组。
        """
        record, repairs, regressions = entry
        return repairs - regressions, -regressions, record["val_hard"], record["val_soft"]

    winner = max(ranked, key=reviewer_rank, default=None)
    reviewer = winner[0] if winner else None
    result = {
        "dataset": dataset, "settings": signature,
        "policy": "B anchor; independent proposal; one independent B candidate; exact normalized agreement",
        "implementation_hash": digest(Path(__file__).read_bytes()),
        "reference_freeze": read(reference / "freeze.json")["freeze_id"],
        "proposer": method, "proposal_freeze": proposal_freeze["freeze_id"],
        "skills": dict(zip(("B", method, "reviewer"), [*skills, reviewer["content"] if reviewer else None])),
        "reviewer_id": reviewer["id"] if reviewer else None,
        "dev_selection": [{"id": record["id"], "repairs": fixes, "regressions": regressions,
                           "em": record["val_hard"], "f1": record["val_soft"]}
                          for record, fixes, regressions in ranked],
    }
    seal(output / "freeze.json", result)
    return result


def replay(dataset, reference, proposal_dir, output, *, method="D_diverse", review_cache=None):
    """
    作用：复用原版和挑战者的测试答案，按需重用或生成第三份答案。
    输入：dataset：数据集名；reference：原版运行根目录；proposal_dir：挑战者目录；output：输出目录；method：挑战者名；review_cache：可选的旧复核目录。
    返回：None。写入冻结记录、逐题审计、汇总指标与调用成本。
    """
    from filelock import FileLock
    from tqdm import tqdm

    config, _, splits, signature, shared, _ = controls(dataset, reference)
    from baseline.budget import Budget, TokenCounter
    from baseline.client import ChatClient
    from baseline.evaluation import qa_prompts, run_qa
    from baseline.gpu import gpu_event
    from baseline.io import digest
    from part3_analysis import checked_rows
    from report_full import compare

    reference = reference / dataset
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "queue.lock"), timeout=0):
        locked = freeze(dataset, reference, proposal_dir, method, output, signature, shared,
                        [item["id"] for item in splits["dev"]])
        skills = locked["skills"]
        distinct_proposal = skills["B"] != skills[method]
        baseline_dir = reference / "test/B"
        challenger_dir = proposal_dir / "test" / method
        cache_valid = False
        if distinct_proposal and review_cache is not None:
            prior = read(review_cache / "freeze.json")
            cache_valid = (prior["dataset"] == dataset and prior["settings"] == signature
                           and prior["skills"]["reviewer"] == skills["reviewer"])
        questions = splits["test"]
        ids = [item["id"] for item in questions]
        # 原版和挑战者已经答过固定测试集，这里读取保存的作答。
        baseline_test, challenger_test = [
            paired(read(run / "outputs.json"), ids) for run in (baseline_dir, challenger_dir)
        ]
        counter = TokenCounter(config["model"]["tokenizer_path"])
        dest = output / "reviewer"
        budget = Budget(dest / "ledger.jsonl", config["budget"])
        client = ChatClient(config, budget, counter, dest / "calls.jsonl")
        ledger, allocation = config["gpu_ledger_path"], f"agreement-{uuid4().hex}"
        telemetry = StageTelemetry(output / "tensorboard")
        decisions, selected, audit = Counter(), [], []
        started = False
        reused_reviews = 0

        def verify(row, item, arm):
            """
            作用：确保归档作答来自当前冻结的 skill 和测试题。
            输入：row：评测记录；item：固定测试题；arm：原版、挑战者或复核者的键。
            返回：None。skill、可见上下文、题目信息、划分不匹配或作答出错时抛出 ValueError。
            """
            hashes = digest(skills[arm]), digest(qa_prompts(item, skills[arm], config=config, counter=counter)[2])
            if ((row["skill_hash"], row["visible_context_hash"]) != hashes or
                    (row["id"], row["question"], row["gold_answers"], row["split"]) !=
                    (item["id"], item["question"], item["answers"], "test") or row["error"]):
                raise ValueError(f"Invalid frozen observation: {arm}/{item['id']}")

        try:
            telemetry.scalar("stage/state", 0, 0)
            write(output / "queue_state.json", {"status": "running", "stage": "replay"})
            for step, (item, old, proposal) in enumerate(
                    tqdm(zip(questions, baseline_test, challenger_test), total=len(ids), ascii=True, unit="question", desc=dataset), 1):
                verify(old, item, "B")
                verify(proposal, item, method)
                qid = item["id"]
                reviewer = None
                if distinct_proposal and review_needed(old, proposal):
                    # 优先复用当前目录里的有效复核结果，其次查兼容的旧结果。缺少可用记录才调用模型。
                    path = dest / "predictions" / qid / "result.json"
                    reviewer = read(path) if path.exists() else None
                    if (reviewer is None or reviewer["error"]) and cache_valid:
                        cached = review_cache / "reviewer" / "predictions" / qid / "result.json"
                        if cached.exists():
                            reviewer = read(cached)
                            if not reviewer["error"]:
                                reused_reviews += 1
                    if reviewer is None or reviewer["error"]:
                        if not started:
                            gpu_event(ledger, "start", allocation)
                            started = True
                        reviewer = run_qa(client, item, skills["reviewer"], split="test", round_no=-1,
                                          seed=config["seed"], condition="reviewer", out_dir=dest)
                    verify(reviewer, item, "reviewer")
                chosen, reason = (decide(old, proposal, reviewer) if distinct_proposal
                                  else (old, "identical_skill"))
                decisions[reason] += 1
                selected.append(chosen)
                telemetry.metrics("test/item", chosen, step)
                if old["em"] != proposal["em"] or (old["em"] == 0 and proposal["em"] == 0):
                    audit.append({"id": qid, "question": item["question"], "reference_answers": item["answers"],
                                  "reason": reason, "B": old["raw_response"], method: proposal["raw_response"],
                                  "reviewer": reviewer["raw_response"] if reviewer else None,
                                  "em": {"B": old["em"], method: proposal["em"], "consensus": chosen["em"]}})
            metrics = checked_rows(selected, dataset)
            checked_rows(baseline_test, dataset)
            checked_rows(challenger_test, dataset)
            # 估算新题的部署成本时计入两次初答。替换和未获确认这两种结果都计作一次复核。
            reviews = decisions["override"] + decisions["unconfirmed"]
            write(output / "paired_dialogues.json", audit)
            write(output / "completed.json", {
                "metrics": metrics, "B": compare(baseline_test, selected), method: compare(challenger_test, selected),
                "decisions": dict(decisions), "reviewer_cost": budget.totals(),
                "mean_deployment_calls": (2 + reviews / len(ids)) if distinct_proposal else 1,
                "review_cache": str(review_cache) if cache_valid else None, "reused_reviews": reused_reviews,
                "reviewer_id": locked["reviewer_id"], "retrospective": True,
            })
            telemetry.metrics("test/total", metrics, len(ids))
            telemetry.scalar("stage/state", 1, 1)
            write(output / "queue_state.json", {"status": "completed"})
        except BaseException:
            telemetry.scalar("stage/state", -1, 1)
            write(output / "queue_state.json", {"status": "failed"})
            raise
        finally:
            try:
                if started:
                    gpu_event(ledger, "stop", allocation)
            finally:
                telemetry.writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--reference", type=Path, required=True)
    proposal = parser.add_mutually_exclusive_group(required=True)
    proposal.add_argument("--diverse", type=Path, help="Legacy D_diverse run root")
    proposal.add_argument("--proposal-dir", type=Path, help="Dataset directory containing the frozen proposal run")
    parser.add_argument("--method", choices=("D_diverse", "A_append", "D_boundary"), default="D_diverse")
    parser.add_argument("--review-cache", type=Path, help="Completed consensus dataset directory with reusable reviewer outputs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.diverse is not None and args.method != "D_diverse":
        parser.error("--diverse is only for D_diverse")
    proposal_dir = args.proposal_dir or args.diverse / args.dataset
    replay(args.dataset, args.reference.resolve(), proposal_dir.resolve(), args.output.resolve(),
           method=args.method, review_cache=args.review_cache.resolve() if args.review_cache else None)
