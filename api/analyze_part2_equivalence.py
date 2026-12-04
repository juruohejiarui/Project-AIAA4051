"""Audit semantic equivalence within the Part 2 reviewed failures of frozen B."""
from collections import Counter
from pathlib import Path

from analyze_part2 import OUTPUT, digest, read_json, require, write_json


REVIEW_RUBRIC = {
    "equivalent": "同一题目所求的实体、数值或命题；差异仅来自别名、称谓、写法或冗余类别词。",
    "scope_difference": "局部匹配，但增删了实体层级、限定词或共同属性，严格口径下不计等价。",
    "reference_span": "参考给的是支持句，预测给的是由该句支持的答案；两段文字的语义范围不同。",
    "supported_alternative": "可见上下文支持一个不同的答案或额外答案，题干未排除该解。",
    "reference_issue": "参考与题干或证据有冲突，或题干未明确所问；无法直接当作等价。",
    "answer_mismatch": "最终答案选择了不同的对象、类型或条件。",
    "extraction_failure": "没有可按常规标签提取的完整答案，不能用解释中的片段代替最终答案。",
    "unresolved": "可见证据不足以判断等价性。",
}

DEFAULT = {
    "form": "equivalent",
    "granularity": "scope_difference",
    "reference": "reference_issue",
    "target": "answer_mismatch",
    "format": "extraction_failure",
    "unresolved": "unresolved",
}

# Readjudicate reviewed pairs where the semantic relation differs from the primary error label.
OVERRIDES = {
    "5ae784f65542994a481bbd3d": ("equivalent", "题目已指定要黑手党家族；crime family 只是重述类别，Gambino 是同一家族。"),
    "5a8483bf5542997175ce1ee3": ("equivalent", "Big Ten 与 Big Ten Conference 指同一体育联盟，Conference 只展开类别。"),
    "5ab95cba554299753720f807": ("equivalent", "题目已经限定是奶酪，Gruyère 与 Gruyère cheese 指同一品种。"),
    "23a6c1fda8fc4c5fbb3b7740bee62ead": ("equivalent", "在题目限定的肯尼亚独立运动语境下，Mau Mau 唯一指向 the Mau Mau movement。"),
    "5adbd4fd5542996e68525256": ("reference_span", "题目求搭档姓名，参考是描述 Zvereva 与 Fernández 战绩的证据片段；Natasha Zvereva 是由该片段支持的直接答案。"),
    "5abb61735542993f40c73aef": ("reference_span", "题目求作者姓名，参考给两部小说获奥斯卡提名的支持句，Pat Conroy 才是所问的人名。"),
    "5aba35fd554299232ef4a277": ("supported_alternative", "职业与共同合作者都是上下文支持的共同点；输出选择了参考未收录的另一属性。"),
    "5abd81ff5542993062266cb3": ("supported_alternative", "同在 Istanbul 与同属东正教都是证据支持的共同点；输出与参考选的是不同属性。"),
    "5a74505955429979e28828eb": ("supported_alternative", "原文明确列出两名嘉宾；模型给含正确艺名在内的两人名单，参考只有一人本名。"),
    "5a7367175542991f29ee2de5": ("supported_alternative", "题目问两个对象，输出分别描述；参考只收录对其中一个对象的描述。"),
    "5a8c9f1c5542996e8ac88af1": ("reference_issue", "题目问原因，参考公司简介没有回答原因；模型的无足够资料判断与参考命题不同。"),
    "5a89ee045542992e4fca848b": ("scope_difference", "死刑判决与实际执行死刑相关但不同；不因英文表达相近而计等价。"),
    "5adf39d45542992d7e9f92e5": ("unresolved", "问题要公司，Walt Disney 可指人或公司简称；按严格口径保留指代歧义。"),
}


def analyze():
    result = {
        "rubric": REVIEW_RUBRIC,
        "scope": "B 的 dev 全部失败、SearchQA test 全部失败，以及 HotpotQA test 两层各 12 条复核样本。",
        "counting": "等价性为单次人工复核意见。敏感性结果只为已观察的等价案例加回一分。",
        "groups": {},
    }
    seen_ids = set()
    for split in ("dev", "test"):
        inventory = read_json(OUTPUT / f"{split}_failure_inventory.json")
        summary = read_json(OUTPUT / f"{split}_statistics.json")["dataset_results"]
        for dataset, rows in inventory.items():
            stats = summary[dataset]
            require(len(rows) == stats["failed_n"], "Inventory count mismatch")
            reviewed = []
            for row in rows:
                primary = row["review_category"]
                if primary is None:
                    continue
                question_id = row["id"]
                seen_ids.add(question_id)
                require(row["response_sha256"] == digest(row["raw_response"]),
                        f"Source changed for {question_id}")
                category, note = OVERRIDES.get(question_id, (DEFAULT[primary], row["diagnosis"]))
                reviewed.append({
                    "id": question_id,
                    "question": row["question"],
                    "predicted_answer": row["predicted_answer"],
                    "gold_answers": row["gold_answers"],
                    "em": row["em"],
                    "f1": row["f1"],
                    "response_sha256": row["response_sha256"],
                    "equivalence_category": category,
                    "reason": note,
                })
            require(len(reviewed) == stats["reviewed_n"], "Reviewed count mismatch")
            counts = Counter(r["equivalence_category"] for r in reviewed)
            strata = {}
            for key, plan in stats["review_plan"].items():
                selected = [r for r in reviewed if r["id"] in plan["sample_ids"]]
                require(len(selected) == len(plan["sample_ids"]), "Review stratum mismatch")
                strata[key] = {
                    "population_n": plan["population_n"],
                    "reviewed_n": len(selected),
                    "equivalent_n": sum(r["equivalence_category"] == "equivalent" for r in selected),
                }
            official_correct = stats["n"] - stats["failed_n"]
            result["groups"][f"{dataset}/{split}"] = {
                "evaluated_n": stats["n"],
                "official_correct_n": official_correct,
                "failed_n": stats["failed_n"],
                "reviewed_n": len(reviewed),
                "category_counts": dict(counts),
                "strata": strata,
                "correct_n_after_crediting_confirmed_equivalents": official_correct + counts["equivalent"],
                "failure_review_is_census": len(reviewed) == stats["failed_n"],
                "reviewed_cases": reviewed,
            }
    require(OVERRIDES.keys() <= seen_ids, "Override does not match a reviewed case")
    write_json(OUTPUT / "semantic_equivalence.json", result)


if __name__ == "__main__":
    analyze()
