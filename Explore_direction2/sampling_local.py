"""
B_diverse 所用的错题选择器。先改变选题，再交给原版 B 生成优化反馈。
"""
from collections import Counter
from random import Random
import re

from baseline.feedback import BaselineFeedback, selected_failures


def key(row):
    """
    作用：用题目和可见证据标识一次作答。
    输入：row：含题目 ID 和可见上下文哈希的评测记录。
    返回：(题目 ID, 可见上下文哈希)，用于确认两份作答可以直接比较。
    """
    return row["id"], row["visible_context_hash"]


class DisagreementFeedback(BaselineFeedback):
    """
    按同一轮两个父代的作答分歧选错题的基础类。
    """

    def __init__(self, train_ids, condition="D", dataset="searchqa"):
        """
        作用：初始化选题器，建立允许使用的训练题集合。
        输入：train_ids：训练题 ID；condition：实验方案名；dataset：数据集名。
        返回：None。当前轮和成功记录会在 observe 中更新。
        """
        self.train_ids = set(train_ids)
        self.condition = condition
        self.dataset = dataset
        self.round = None
        self.successes = set()

    def observe(self, rows):
        """
        作用：核对本轮两个父代的训练记录，并记录答对的题目和上下文。
        输入：rows：同一轮的训练作答，每道题必须有两份记录。
        返回：None。更新当前轮和成功记录；输入不符合训练约束时抛出 ValueError。
        """
        if not rows or len({r["round"] for r in rows}) != 1:
            raise ValueError("Expected one nonempty generation")
        if any(r["id"] not in self.train_ids or r["split"] != "train"
               or r["condition"] != self.condition or r["dataset"] != self.dataset or r["cached"] for r in rows):
            raise ValueError("Only fresh training outputs from this dataset and arm are eligible")
        if any(count != 2 for count in Counter(r["id"] for r in rows).values()):
            raise ValueError("Expected two parent observations per training question")
        self.round = rows[0]["round"]
        self.successes = {key(r) for r in rows if r["em"] == 1 and not r["error"] and not r["provider_refusal"]}

    def select(self, rows, eligible, ordinary, k, seed):
        """
        作用：基础分歧抽样。优先从另一父代能答对的错题中抽取最多两道，再补齐名额。
        输入：rows：当前父代的记录；eligible：另一父代能答对的错题；ordinary：原版随机选题；k：名额；seed：随机种子。
        返回：(选中题目 ID 集合, 优先题记录列表, 附加审计信息)。
        """
        priority = selected_failures(eligible, min(2, k), seed)
        priority_ids = {r["id"] for r in priority}
        if priority_ids:
            rest = [r for r in rows if r["id"] not in priority_ids]
            remainder = selected_failures(rest, k - len(priority), seed)
            ids = priority_ids | {r["id"] for r in remainder}
        else:
            ids = {r["id"] for r in ordinary}
        return ids, priority, {}

    def build(self, rows, items, out_dir, seed, config, counter):
        """
        作用：组织候选错题，调用具体选题策略，再由原版 B 生成优化器反馈。
        输入：rows：当前父代的训练作答；items：训练题；out_dir：输出目录；seed：种子；config：配置；counter：token 计数器。
        返回：(反馈文本, 审计记录)。审计记录保存原版、优先池和实际选题。
        """
        if any(r["round"] != self.round or r["split"] != "train" or r["condition"] != self.condition
               or r["dataset"] != self.dataset or r["id"] not in self.train_ids or r["cached"] for r in rows):
            raise ValueError("Parent observations do not belong to the active training round")
        k = config["failure_k"]
        # 只有另一父代在同题、同可见上下文中答对，才把这道错题放入分歧优先池。
        eligible = [r for r in rows if r["em"] == 0 and not r["error"] and not r["provider_refusal"]
                    and key(r) in self.successes]
        ordinary = selected_failures(rows, k, seed)
        ids, priority, details = self.select(rows, eligible, ordinary, k, seed)
        # 实际选题集合若与原版相同，就把原候选池交给原版生成反馈，以保留原始顺序。
        pool = rows if ids == {r["id"] for r in ordinary} else [r for r in rows if r["id"] in ids]
        text, audit = super().build(pool, items, out_dir, seed, config, counter)
        if set(audit["selected_failure_ids"]) != ids:
            raise ValueError("The B formatter received a different failure set")
        audit.update(eligible_ids=[r["id"] for r in eligible],
                     priority_ids=[r["id"] for r in priority],
                     random_B_ids=[r["id"] for r in ordinary], **details)
        return text, audit


def failure_label(row):
    """
    作用：用规则判断可从可见证据支持的错误类型。
    输入：row：包含问题、上下文、参考答案和原始作答的训练记录。
    返回：(错误类型, 置信度)。证据不足时返回 ("unresolved", "low")。
    """
    from explore_v2.diagnostics import diagnose

    result = diagnose(row)
    if result["confidence"] != "low":
        return result["kind"], result["confidence"]

    # 只有作答解释和可见原文都支持具体的角色关系，才判定为关系角色颠倒。
    prediction = row["predicted_answer"].strip()
    explanation = re.sub(r"<answer>.*?</answer>", "", row["raw_response"], flags=re.I | re.S)
    if prediction and re.search(r"\b(?:who won|who was the winner)\b", row["question"], re.I):
        for gold in row["gold_answers"]:
            if not gold.strip():
                continue
            pattern = (rf"(?<!\w){re.escape(prediction)}\b[^.!?\n]{{0,90}}\bcrowned\s+"
                       rf"(?:her|his|their)\s+successor\s+{re.escape(gold.strip())}\b")
            if all(re.search(pattern, text, re.I) for text in (explanation, row["visible_context"])):
                return "relation_role_swap", "high"
    return "unresolved", "low"


class DiverseDisagreementFeedback(DisagreementFeedback):
    """
    B_diverse 的选题类。先利用同题分歧，再尽量覆盖不同错因。
    """

    def __init__(self, train_ids, condition="D_diverse", dataset="searchqa"):
        """
        作用：初始化多样化选题器，预留可选的模型诊断器。
        输入：train_ids：训练题 ID；condition：实验方案名；dataset：数据集名。
        返回：None。未注入诊断器时使用 failure_label。
        """
        super().__init__(train_ids, condition, dataset)
        self.diagnoser = None

    def select(self, rows, eligible, ordinary, k, seed):
        """
        作用：先保留一道另一父代答对的错题，再优先选证据支持且尚未覆盖的错误类型。
        输入：rows：当前父代的记录；eligible：同题同上下文下另一父代答对的错题；ordinary：原版选题；k：名额；seed：种子。
        返回：(选中题目 ID 集合, 优先题记录列表, 审计字典)。审计字典含选题顺序、标签和覆盖类型。
        """
        failures = [row for row in rows if ordinary and row["hard"] == 0
                    and not row["error"] and not row["provider_refusal"]]
        if self.diagnoser is None:
            labels = {row["id"]: failure_label(row) for row in failures}
            diagnosis_audit = {"diagnosis_mode": "rules"}
        else:
            labels, diagnosis_audit = self.diagnoser(failures, seed)
        priority_candidates = {row["id"] for row in eligible}
        # 先按种子打乱，给后续排序中同分的候选确定一个可复现的顺序。
        order = Random(seed).sample(failures, len(failures))
        remaining = {row["id"]: row for row in order}
        selected, priority = [], []
        covered_causes = set()

        # 低置信度标签和参考答案冲突都不计作覆盖一种新错因。
        def quality(row):
            """
            作用：为一道错题计算排序依据。
            输入：row：待排序的错题。通过外层 labels 和 covered_causes 读取标签与覆盖状态。
            返回：(是否为有证据的新错因, 置信度分值)。参考冲突使用最低优先级。
            """
            kind, confidence = labels[row["id"]]
            if kind == "reference_conflict":
                return False, -1
            return confidence != "low" and kind not in covered_causes, {"low": 0, "medium": 1, "high": 2}[confidence]

        while remaining and len(selected) < k:
            ranked = list(remaining.values())
            sibling_solvable = [row for row in ranked if row["id"] in priority_candidates]
            if not selected and sibling_solvable:
                # 若另一父代有答对的题，首个名额优先从对应错题中选。
                choice = max(sibling_solvable, key=quality)
            else:
                # 优先覆盖有证据的新错因。条件相同时，在前两个名额优先考虑分歧题。
                choice = max(ranked, key=lambda row: (
                    labels[row["id"]][0] != "reference_conflict",
                    quality(row)[0],
                    len(selected) < 2 and row["id"] in priority_candidates,
                    quality(row)[1],
                ))
            qid = choice["id"]
            if len(selected) < 2 and qid in priority_candidates:
                priority.append(choice)
            selected.append(qid)
            kind, confidence = labels[qid]
            if confidence != "low" and kind != "reference_conflict":
                covered_causes.add(kind)
            del remaining[qid]
        return set(selected), priority, {
            "selection_order": selected,
            "failure_labels": {qid: {"kind": kind, "confidence": confidence}
                               for qid, (kind, confidence) in labels.items()},
            "covered_causes": sorted(covered_causes),
            **diagnosis_audit,
        }
