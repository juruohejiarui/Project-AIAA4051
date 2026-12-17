"""
在已有 Original 基线的固定实验协议下运行 B_diverse 等方案。
"""
import argparse
from pathlib import Path
import sys
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "api"))

from run_full import DATASETS, StageTelemetry, dataset_runtime, read, seal, write


def controls(dataset, reference):
    """
    作用：核对本地环境和原版 B 运行是否使用同一套协议与初始化。
    输入：dataset：数据集名；reference：原版运行根目录。
    返回：配置、数据目录、固定划分、协议签名、共享初始化目录和种群哈希组成的元组。
    """
    config, data, splits, manifest = dataset_runtime(dataset, local=True)
    from baseline.budget import TokenCounter
    from baseline.io import digest
    from baseline.trainer import tree_fingerprint

    source = reference / dataset
    policy = read(source / "policy.json")
    signature = dict(config_hash=digest(config), code_hash=tree_fingerprint(),
                     data_hash=digest(manifest), tokenizer_hash=TokenCounter(config["model"]["tokenizer_path"]).identity)
    if signature != policy["settings"]:
        raise ValueError("This runtime differs from the local reference")
    for arm, status in (("shared_init", "shared_initialization_complete"), ("B", "completed")):
        summary = read(source / arm / "summary.json")
        if summary["status"] != status or any(summary[key] != value for key, value in signature.items()):
            raise ValueError(f"Incompatible reference stage: {arm}")
        if arm == "B" and summary["completed_rounds"] != config["rounds"]:
            raise ValueError("The reference B did not complete the configured rounds")
    shared = source / "shared_init"
    population_hash = digest(read(shared / "population.json"))
    if read(source / "B/shared_initialization.json")["population_hash"] != population_hash:
        raise ValueError("Reference B used a different initial population")
    return config, data, splits, signature, shared, population_hash


def evaluate_frozen(reference, output, method, config, splits, shared, policy, telemetry):
    """
    作用：验证并冻结完整轮次与共同预算下的 skill，再运行或重用固定测试作答。
    输入：reference、output：原版及当前运行目录；method：方案名；config：运行配置；splits：固定划分；shared：初始化目录；policy：实验记录；telemetry：指标记录器。
    返回：None。写入 freeze.json、测试作答和 completed.json。
    """
    from tqdm import tqdm
    from baseline.budget import Budget, TokenCounter
    from baseline.client import ChatClient
    from baseline.evaluation import qa_prompts, run_qa
    from baseline.io import digest
    from baseline.protocol import artifact_hashes
    from part3_analysis import checked_rows, checkpoint_data, choose_checkpoint
    from report_full import compare

    dataset = config["dataset"]
    reference = reference / dataset
    arms = {"B": reference / "B", method: output / method}
    summaries = {arm: read(path / "summary.json") for arm, path in arms.items()}
    caps = {key: min(summary["cost"][key] for summary in summaries.values())
            for key in ("calls", "generated_tokens")}
    skills = {arm: (path / "best_skill.md").read_text() for arm, path in arms.items()}
    matched = {}
    for arm, path in arms.items():
        points, candidates, _ = checkpoint_data(path, shared)
        checkpoint = choose_checkpoint(points, caps["calls"], caps["generated_tokens"])
        matched[arm] = checkpoint
        skills[f"matched_{arm}"] = candidates[checkpoint["best_id"]]["content"]

    prior = read(reference / "freeze.json")
    frozen = {
        "policy_hash": digest(policy), "reference_freeze": prior["freeze_id"],
        "artifacts": {arm: artifact_hashes(path) for arm, path in arms.items()},
        "skills": skills, "matched": matched, "caps": caps,
    }
    frozen["freeze_id"] = digest(frozen)
    seal(output / "freeze.json", frozen)
    counter = TokenCounter(config["model"]["tokenizer_path"])
    observations, results = {}, {}
    for arm, skill in skills.items():
        if arm in ("B", "matched_B"):
            source = next((f"reference/{prior['sources'][name]}" for name in ("B", "matched_B")
                           if skill == prior["skills"][name]), arm)
        else:
            full_arm = arm.removeprefix("matched_")
            source = full_arm if skill == skills[full_arm] else arm
        if source not in observations:
            if source.startswith("reference/"):
                rows = read(reference / "test" / source.split("/", 1)[1] / "outputs.json")
            else:
                dest = output / "test" / source
                client = ChatClient(config, Budget(dest / "ledger.jsonl", config["budget"]),
                                    counter, dest / "calls.jsonl")
                rows = []
                write(output / "queue_state.json", {"status": "running", "stage": f"test-{source}"})
                for step, item in enumerate(tqdm(splits["test"], ascii=True, unit="question",
                                                desc=f"{dataset} {source} test"), 1):
                    record = dest / "predictions" / item["id"] / "result.json"
                    row = read(record) if record.exists() else None
                    if row is None or row["error"]:
                        row = run_qa(client, item, skill, split="test", round_no=-1, seed=config["seed"],
                                     condition=source, out_dir=dest)
                    rows.append(row)
                    telemetry.metrics(f"test/{source}/item", row, step)
                write(dest / "outputs.json", rows)
            observations[source] = rows
        rows = observations[source]
        if len(rows) != len(splits["test"]):
            raise ValueError(f"Incomplete frozen test: {source}")
        for item, row in zip(splits["test"], rows):
            identity = (item["id"], item["question"], item["answers"], digest(skill),
                        digest(qa_prompts(item, skill, config=config, counter=counter)[2]))
            if identity != (row["id"], row["question"], row["gold_answers"], row["skill_hash"],
                            row["visible_context_hash"]) or row["split"] != "test":
                raise ValueError(f"Frozen test prediction differs: {source}/{item['id']}")
        metrics = checked_rows(rows, dataset)
        results[arm] = {"source": source, "metrics": metrics}
        telemetry.metrics(f"test/{arm}", metrics, len(rows))
    for b, d in (("B", method), ("matched_B", f"matched_{method}")):
        results[d]["vs_B"] = compare(observations[results[b]["source"]], observations[results[d]["source"]])
    write(output / "completed.json", {"freeze_id": frozen["freeze_id"], "caps": caps,
                                    "checkpoints": matched, "results": results})


def run(dataset, reference, output, method, *, diagnostics, check, test=False, regression_weight=1.25):
    """
    作用：配置选题器并运行 train/dev 演化，可继续冻结和评估测试集。
    输入：dataset、reference、output、method：数据集、路径和方案；diagnostics：诊断模式；check：只检查；test：执行冻结测试；regression_weight：加权方案的退化权重。
    返回：None。按选项写入运行状态、演化输出和评测结果。
    """
    config, data, splits, signature, shared, population_hash = controls(dataset, reference)
    print(f"{dataset}: verified local B and shared initialization", flush=True)
    if check:
        return
    if read(reference / "queue_state.json")["status"] != "completed":
        raise ValueError("The local reference queue must finish before starting D")

    from filelock import FileLock
    from tqdm import tqdm
    from baseline.evaluation import aggregate
    from baseline.gpu import gpu_event
    from baseline.io import digest
    from baseline.trainer import CourseTrainer
    from boundary_sampling import BoundaryFeedback
    from diagnose_failures import ModelFailureDiagnoser
    from route_sampling import ANCHOR_LIMITS, RouteFeedback
    from sampling_local import DisagreementFeedback, DiverseDisagreementFeedback
    from weighted import WeightedFeedback, choose_probes

    factories = {"D": DisagreementFeedback, "D_diverse": DiverseDisagreementFeedback,
                 "D_boundary": BoundaryFeedback}
    if method in ("A_contrast", "B_repair"):
        from contrast_options import ContrastInput, RepairSelection
        factories.update(A_contrast=ContrastInput, B_repair=RepairSelection)
    if method in ("A_append", "B_corroborate"):
        from preserved_options import AppendContrast, CorroboratedSelection
        factories.update(A_append=AppendContrast, B_corroborate=CorroboratedSelection)
    weighted = method == "D_weighted"
    routes = method == "D_routes"
    model_diagnosis = weighted or routes or method == "D_boundary" or (method == "D_diverse" and diagnostics == "model")
    files = ("sampling_local.py", "run_local.py", "diagnose_failures.py")
    train_ids = [item["id"] for item in splits["train"]]
    policy = {
        "dataset": dataset, "condition": method, "reference": str(reference),
        "settings": signature, "shared_population": population_hash,
        "ids": {split: [item["id"] for item in splits[split]] for split in splits},
        "diagnostics": diagnostics if method != "D" else None,
        "files": {name: digest((HERE / name).read_bytes()) for name in files},
    }
    if method in ("A_contrast", "B_repair"):
        policy["files"]["contrast_options.py"] = digest((HERE / "contrast_options.py").read_bytes())
        policy["diagnostics"] = "observable training evidence"
    if method in ("A_append", "B_corroborate"):
        policy["diagnostics"] = "observable training evidence"
        policy["files"].update({name: digest((HERE / name).read_bytes()) for name in
                                ("preserved_options.py", "contrast_options.py", "boundary_sampling.py")})
    probes = choose_probes(splits["train"], dataset, config["seed"]) if weighted else []
    if weighted:
        policy["probes"] = [item["id"] for item in probes]
        policy["regression_weight"] = regression_weight
        policy["files"]["weighted.py"] = digest((HERE / "weighted.py").read_bytes())
    if routes:
        policy["route_anchors_per_parent"] = ANCHOR_LIMITS[dataset]
        policy["files"].update({name: digest((HERE / name).read_bytes())
                                for name in ("route_sampling.py", "weighted.py")})
    if method == "D_boundary":
        policy["files"]["boundary_sampling.py"] = digest((HERE / "boundary_sampling.py").read_bytes())
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "queue.lock"), timeout=0):
        seal(output / "policy.json", policy)
        telemetry = StageTelemetry(output / "tensorboard" / dataset / method)
        allocation = f"option-b-{uuid4().hex}"
        ledger = config["gpu_ledger_path"]

        class ObservedTrainer(CourseTrainer):
            def generation_train(self, population, generation):
                """
                作用：在本轮训练前，把父代传给所用反馈组件。
                输入：population：本轮父代；generation：当前轮号。
                返回：None。调用基类执行本轮训练。
                """
                if method == "A_contrast":
                    self.feedback.skills = {digest(parent.content): parent.content for parent in population}
                if weighted or routes:
                    self.feedback.set_parents(population)
                elif model_diagnosis:
                    self.feedback.diagnoser.set_parents(population)
                super().generation_train(population, generation)

            def evaluate_items(self, individual, items, split, generation, destination):
                """
                作用：包装基类的逐题评估，显示进度并记录指标。
                输入：individual：当前 skill；items：题目；split：数据划分；generation：轮号；destination：输出目录。
                返回：逐题评测记录列表。
                """
                with tqdm(items, ascii=True, unit="question",
                          desc=f"{dataset} {method} {split} g{generation} {individual.id}") as progress:
                    rows = super().evaluate_items(individual, progress, split, generation, destination)
                step = self.budget.totals()["physical_calls"]
                telemetry.metrics(split, aggregate(rows), step)
                telemetry.scalar("optimization/round", generation, step)
                return rows

        started = False
        try:
            telemetry.scalar("stage/state", 0, 0)
            gpu_event(ledger, "start", allocation)
            started = True
            dest = output / method
            summary = dest / "summary.json"
            if summary.exists():
                result = read(summary)
            else:
                write(output / "queue_state.json", {"status": "running", "stage": "train-dev"})
                feedback = None if weighted or routes else factories[method](train_ids, dataset=dataset)
                trainer = ObservedTrainer(config, data, dest, condition=method, feedback=feedback)
                if weighted:
                    trainer.feedback = WeightedFeedback(train_ids, probes, dataset=dataset, client=trainer.client,
                                                        output=dest, telemetry=telemetry,
                                                        regression_weight=regression_weight)
                if routes:
                    trainer.feedback = RouteFeedback(splits["train"], dataset=dataset, client=trainer.client,
                                                     output=dest, telemetry=telemetry)
                if model_diagnosis:
                    trainer.feedback.diagnoser = ModelFailureDiagnoser(trainer.client)
                trainer.data.pop("test")
                result = trainer.train_course(shared)
            if result["status"] != "completed" or result["completed_rounds"] != config["rounds"]:
                raise ValueError(f"Incomplete development run: {result['status']}")
            if any(result[key] != value for key, value in signature.items()):
                raise ValueError("The development run differs from the frozen settings")
            for generation in range(1, config["rounds"] + 1):
                batch = Path("train_batches") / f"{generation}.json"
                if read(dest / batch) != read(reference / dataset / "B" / batch):
                    raise ValueError("The training batch differs from reference B")
            print(dataset, method, "dev:", result["dev"]["correct"], "/", result["dev"]["n"], flush=True)
            if test:
                evaluate_frozen(reference, output, method, config, splits, shared, policy, telemetry)
            write(output / "queue_state.json", {"status": "completed", "stage": "test" if test else "train-dev"})
            telemetry.scalar("stage/state", 1, 1)
        except BaseException:
            state_file = output / "queue_state.json"
            state = read(state_file) if state_file.exists() else {}
            write(state_file, dict(state, status="failed"))
            telemetry.scalar("stage/state", -1, 1)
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
    parser.add_argument("--output", type=Path)
    parser.add_argument("--method", choices=("D", "D_diverse", "D_weighted", "D_routes", "D_boundary", "A_contrast", "B_repair",
                                               "A_append", "B_corroborate"),
                        default="D_diverse")
    parser.add_argument("--diagnostics", choices=("model", "rules"),
                        help="D_diverse diagnosis mode (default: model)")
    parser.add_argument("--check", action="store_true", help="Verify reference compatibility without inference")
    parser.add_argument("--test", action="store_true", help="Freeze and evaluate final and common-budget skills")
    parser.add_argument("--regression-weight", type=float, help="D_weighted regression bonus (default: 1.25)")
    args = parser.parse_args()
    if not args.check and args.output is None:
        parser.error("--output is required for a development run")
    if args.method == "D" and args.diagnostics is not None:
        parser.error("--diagnostics applies only to D_diverse")
    if args.method in ("D_weighted", "D_routes", "D_boundary") and args.diagnostics == "rules":
        parser.error(f"{args.method} uses model diagnosis")
    if args.regression_weight is not None:
        from math import isfinite
        if args.method != "D_weighted" or not isfinite(args.regression_weight) or args.regression_weight < 0:
            parser.error("--regression-weight requires D_weighted and a finite nonnegative number")
    run(args.dataset, args.reference.resolve(), args.output.resolve() if args.output else None,
        args.method, diagnostics=args.diagnostics or "model", check=args.check, test=args.test,
        regression_weight=1.25 if args.regression_weight is None else args.regression_weight)
