"""Refresh the comparison table from completed run artifacts."""
from pathlib import Path
import json

project = Path(__file__).resolve().parents[1]
runs = project / "Explore_direction2/runs"
folder = runs / "consensus-variants-20261205"
baseline = project / "api/runs/vllm-20261202"
datasets = ("searchqa", "hotpotqa")


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def score(entry):
    m = entry["metrics"]
    return f'{m["correct"]}/{m["n"]} · {m["f1"]:.2%}'


sources = {
    "D_diverse": "vllm-20261203", "D_weighted": "weighted-20261203",
    "D_routes": "routes-20261203", "D_boundary": "boundary-20261203",
    "A_contrast": "options-20261204", "B_repair": "options-20261204",
    "A_append": "preserved-options-20261204", "B_corroborate": "preserved-options-20261204",
}
lines = [
    "# 本地 vLLM 实验汇总", "",
    "固定 SearchQA 50 题和 HotpotQA 1,000 题。分数为答对题数和 F1。", "",
    "## 单 skill 完整轮次", "",
    "| 方案 | SearchQA | HotpotQA | HotpotQA 相对 B 修复 / 退化 |", "|---|---:|---:|---:|",
]
hotpot_reference = read(baseline / "hotpotqa/test/B/outputs.json")
matched = None
for arm in ("N", "I", "B", "C", "C2b", "C2c", *sources):
    cells = []
    for dataset in datasets:
        if arm in sources:
            destination = runs / sources[arm] / dataset
            if arm in ("A_contrast", "B_repair", "A_append", "B_corroborate"):
                destination /= arm
        else:
            destination = baseline / dataset
        result = read(destination / "completed.json")
        cells.append(score(result["results"][arm]) if result else "待完成")
        if arm == "D_boundary" and dataset == "searchqa":
            matched = result["results"]["matched_D_boundary"] if result else None
        if dataset == "hotpotqa":
            paired = "—"
            if result and arm not in ("N", "I", "B"):
                entry = result["results"][arm]
                if "vs_B" in entry:
                    counts = entry["vs_B"]["counts"]
                    fixed, lost = counts["repaired"], counts["regressed"]
                else:
                    predictions = read(destination / "test" / entry["source"] / "outputs.json")
                    assert [r["id"] for r in hotpot_reference] == [r["id"] for r in predictions]
                    fixed = sum(b["em"] < r["em"] for b, r in zip(hotpot_reference, predictions))
                    lost = sum(b["em"] > r["em"] for b, r in zip(hotpot_reference, predictions))
                paired = f"{fixed} / {lost}"
            cells.append(paired)
    lines.append(f"| {arm} | {' | '.join(cells)} |")
lines.extend([
    "", f'SearchQA 共同预算下，D_boundary 为 {score(matched) if matched else "待完成"}，D_routes 为 34/50 · 78.80%。',
    "原始 D 的历史 GGUF 结果来自 SearchQA dev，D 为 23/30，B 为 24/30。", "",
    "## 一致性复核", "",
    "| 提议 skill | 数据集 | 答对题数 · F1 | 相对 B 修复 / 退化 | 平均调用 / 题 | 本轮新复核 / 复用 |",
    "|---|---|---:|---:|---:|---:|",
])
for method in ("D_diverse", "A_append", "D_boundary"):
    for dataset in datasets:
        source = runs / "consensus-20261203" if method == "D_diverse" else folder / method
        result = read(source / dataset / "completed.json")
        if result:
            counts = result["B"]["counts"]
            repairs = f'{counts["repaired"]} / {counts["regressed"]}'
            calls = f'{result["mean_deployment_calls"]:.3f}'
            review = f'{result["reviewer_cost"]["physical_calls"]} / {result.get("reused_reviews", 0)}'
            cols = (score(result), repairs, calls, review)
        else:
            cols = ("待完成", "—", "—", "—")
        lines.append(f"| {method} | {dataset} | {' | '.join(cols)} |")
lines.extend([
    "", "所有复核均使用已见测试划分进行回顾性比较。",
    "SearchQA 的 A_append 与 B 使用同一 skill，直接采用 B 的单次作答。",
    "D_boundary 和 D_diverse 在两个数据集上的最终 skill 分别一致。SearchQA 的六个反馈批次均回退到 D_diverse 选题。",
    "",
])
report = folder / "comparison.md"
temporary = report.with_suffix(".tmp")
temporary.write_text("\n".join(lines), encoding="utf-8")
temporary.replace(report)
