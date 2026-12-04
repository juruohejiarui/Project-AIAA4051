# Project 5 复现报告（2026-12-05 汇总）

> 工作区已重组为本目录为主项目。历史笔记（reference_project_notes.md 等）在重组中丢失，关键结论已并入本文。
> 部署：本机 qwen3.5-9b 网关（127.0.0.1:19198/v1，思考关闭），协议 = REF 冻结协议。

## 1. 本地全量复现结果（vllm-20261202，六臂 × 两数据集）

来源：`api/runs/vllm-20261202/comparison/comparison.json`（各臂 summary.json 齐全，status 全部完成）

### SearchQA（dev 30 / test 50）

| 臂 | dev | test | test EM | test F1 | REF test（对照） |
|---|---|---|---:|---:|---|
| N | 22/30 | 35/50 | 70.0 | 80.6 | 37/50 |
| I | 21/30 | 36/50 | 72.0 | 80.6 | 39/50 |
| B | 23/30 | 34/50 | 68.0 | 78.8 | 35/50 |
| C | 23/30 | 34/50 | 68.0 | 78.8 | 33/50 |
| C2b | 23/30 | 34/50 | 68.0 | 78.8 | 30/50 |
| C2c | **24/30** | 35/50 | 70.0 | 80.8 | 30/50 |

### HotpotQA 课程版（dev 150 / test 1000）

| 臂 | dev | test | test EM | test F1 | REF test（对照） |
|---|---|---|---:|---:|---|
| N | 105/150 | 643/1000 | 64.3 | 79.7 | 633/1000 |
| I | 106/150 | 636/1000 | 63.6 | 79.5 | 626/1000 |
| B | **110/150** | **659/1000** | **65.9** | 80.9 | 618/1000 |
| C | 109/150 | 651/1000 | 65.1 | 80.0 | 618/1000 |
| C2b | 106/150 | 636/1000 | 63.6 | 79.5 | 620/1000 |
| C2c | 107/150 | 632/1000 | 63.2 | 79.1 | 639/1000 |

**要点**：
- SearchQA：test 上 I 最高（36），进化臂（B/C/C2b）全部持平 34；C2c 略回升（35）。与 REF 方向一致（SearchQA 上进化不涨）。
- HotpotQA：**B 最优**（test 659/1000 = 65.9%，且高于我们此前所有部署的记录）；进化臂整体优于 N/I，与 REF 的 HotpotQA 趋势一致（REF 是 C 微超，我们是 B）。
- 两数据集方向不同——与 REF、论文（LiveMath 甚至下降）的"收益不一致"叙事吻合。

### 最新探索：D_diverse（Explore_direction2，vllm-20261203）

| 数据集 | test | 结果 |
|---|---|---|
| SearchQA | 50 | **37/50，EM 74.0，F1 82.5** ← 本项目至今所有臂最高 |
| HotpotQA | 1000 | **653/1000，EM 65.3，F1 80.7**（比 B 少 6 题） |

D_diverse 是两数据集综合最平衡的臂：SearchQA 冠军、HotpotQA 接近原版 B。

### Part 3 Option 实验（options-20261204 + preserved-options-20261204，2026-12-04 全部完成）

Option A（更新优化输入）× 两实现：A_contrast / A_append；Option B（失败案例选择策略）× 两实现：B_repair / B_corroborate。

| 数据集 | 臂 | dev | test | vs 基线最优 |
|---|---|---|---|---|
| SearchQA | A_contrast | **80.0%**（全项目最高 dev） | 34/50 | 低于 I 36、D 37 |
| SearchQA | B_repair | **80.0%** | 34/50 | 同上 |
| SearchQA | A_append | 76.7% | 34/50 | 同上 |
| SearchQA | B_corroborate | 76.7% | 34/50 | 同上 |
| HotpotQA | A_contrast | 71.3% | 638 | 低于 B 659 |
| HotpotQA | B_repair | 72.7% | 641 | 低于 B 659 |
| HotpotQA | A_append | 72.7% | **654** ← option 臂最佳 | 差 B 5 题 |
| HotpotQA | B_corroborate | 72.0% | 647 | 低于 B 659 |

**结论**：8 个 option 臂无一在 test 上超过既有基线冠军。SearchQA 上四个臂 test 全部钉在 34/50，尽管 A 臂 dev 达到历史最高 80%——**dev 增益完全不迁移**，是课程"同验证集反复选优风险"要求的核心实证案例。HotpotQA 上 A_append（654）逼近但未超 B（659）。

### 单 skill 完整轮次

| 方案 | SearchQA | HotpotQA | HotpotQA 相对 B 修复 / 退化 |
|---|---:|---:|---:|
| N | 35/50 · 80.60% | 643/1000 · 79.67% | — |
| I | 36/50 · 80.57% | 636/1000 · 79.50% | — |
| B | 34/50 · 78.80% | 659/1000 · 80.90% | — |
| C | 34/50 · 78.80% | 651/1000 · 79.97% | 19 / 27 |
| C2b | 34/50 · 78.80% | 636/1000 · 79.50% | 20 / 43 |
| C2c | 35/50 · 80.80% | 632/1000 · 79.08% | 18 / 45 |
| D_diverse | 37/50 · 82.47% | 653/1000 · 80.75% | 22 / 28 |
| D_weighted | 37/50 · 82.47% | 643/1000 · 79.47% | 13 / 29 |
| D_routes | 36/50 · 81.80% | 636/1000 · 78.83% | 26 / 49 |
| D_boundary | 37/50 · 82.47% | 653/1000 · 80.75% | 22 / 28 |
| A_contrast | 34/50 · 78.80% | 638/1000 · 80.03% | 22 / 43 |
| B_repair | 34/50 · 80.07% | 641/1000 · 79.66% | 17 / 35 |
| A_append | 34/50 · 78.80% | 654/1000 · 80.59% | 25 / 30 |
| B_corroborate | 34/50 · 78.80% | 647/1000 · 80.84% | 27 / 39 |

SearchQA 共同预算下，D_boundary 为 37/50 · 82.47%，D_routes 为 34/50 · 78.80%。
原始 D 的历史 GGUF 结果来自 SearchQA dev，D 为 23/30，B 为 24/30。

### 一致性复核

| 提议 skill | 数据集 | 答对题数 · F1 | 相对 B 修复 / 退化 | 平均调用 / 题 | 本轮新复核 / 复用 |
|---|---|---:|---:|---:|---:|
| D_diverse | searchqa | 36/50 · 81.47% | 2 / 0 | 2.140 | 7 / 0 |
| D_diverse | hotpotqa | 665/1000 · 81.66% | 15 / 9 | 2.104 | 104 / 0 |
| A_append | searchqa | 34/50 · 78.80% | 0 / 0 | 1.000 | 0 / 0 |
| A_append | hotpotqa | 666/1000 · 81.25% | 18 / 11 | 2.104 | 47 / 57 |
| D_boundary | searchqa | 36/50 · 81.47% | 2 / 0 | 2.140 | 0 / 7 |
| D_boundary | hotpotqa | 665/1000 · 81.66% | 15 / 9 | 2.104 | 0 / 104 |

所有复核均使用已见测试划分进行回顾性比较。
SearchQA 的 A_append 与 B 使用同一 skill，直接采用 B 的单次作答。
D_boundary 和 D_diverse 在两个数据集上的最终 skill 分别一致。SearchQA 的六个反馈批次均回退到 D_diverse 选题。

在 HotpotQA，A_append 复核比原版 B 净增 7 题。但该比较使用已见测试集，配对检验未达到 0.05。D_boundary 在两套数据上最终选出与 D_diverse 相同的 skill。其复核沿用了符合相同输入与配置的既有复核输出。

## 2. 早前会话的 SearchQA 基线复现（REF 目录内，仍然有效）

`REF/Baseline/runs/local/searchqa/repro-searchqa-20261201_210556/` + `part12/searchqa_repro/{test,test_round2}`：
- test：N 35/50、I 35/50、B 34/50；平行两轮 150/150 逐题零翻转
- 与 REF 逐题一致率 N 50/50、I 49/50、B 48/50（差异归因跨部署 + REF 部署切换/thinking 裂缝）
- I 翻转题 `255522dc…`（seminary 谜题）：thinking OFF 下稳定错，REF 在 thinking ON 的 5090 上答对 → thinking 对照实验的动因

## 3. 原始论文指标（2026-12-02 全文已获取 ✅）

**GraphSkillEvo: Evolutionary Optimization of Graph-Structured Agent Skills**，arXiv:2609.21749（2026-09-18），Sun/Zheng/Wang/Lu，代码 github.com/ruisun7/GraphSkillEvo。

**SearchQA（论文口径 400/200/1400，EM accuracy）**：

| 设定 | 模型 | No Skill | Human skill | LLM skill | SkillOpt | GraphSkillEvo |
|---|---|---:|---:|---:|---:|---:|
| No harness | GPT-5.4 | 77.50 | 77.71 | 78.19 | 82.21 | **83.80** |
| No harness | GPT-5.4-nano | 58.12 | 62.36 | 60.14 | 69.52 | **72.93** |
| Codex harness | GPT-5.4 | 79.42 | 82.36 | 81.93 | 83.02 | **83.26** |

其余四基准（nano，No harness，SkillOpt→GSE）：Spreadsheet 50.11→60.71、DocVQA 77.80→80.92、LiveMath 29.56→28.76（唯一下降）、ALFWorld 57.46→61.19；平均增益 nano +4.01 / GPT-5.4 +1.76。

**实验设定（论文原文）**：仅 GPT-5.4 与 GPT-5.4-nano（**无 Qwen、无开源权重模型、无量化/服务栈说明**——托管 API）；**medium reasoning effort**（正文确认，与 vendor yaml 一致）；同一模型兼做执行与优化；split_seed=42。

**对齐结论**：
1. 论文与 Qwen3.5-9B 无关；量化/部署只在 REF 课程实现层面存在（最终版 llama.cpp b11871 + GGUF Q4_K_M，KV cache 默认 f16）
2. 论文思考策略 = medium ON；REF 纸面协议 OFF（但其最终 test 实为 5090 默认 thinking ON，见 §2 与旧分析）；本报告中的 vLLM 对照统一关闭思考
3. 课程规模（100/30/50）与论文（1400 test）数字不可直接比；qwen3.5-9B≈nano 档，我们 SearchQA 70-74% 与论文 nano 行 58→73 量级吻合，HotpotQA 上 B 臂 +1.6pp vs N 与论文"进化有效"叙事在 HotpotQA 上一致

## 4. 待办

- [ ] Part 4：六页最终报告 + demo 材料
- [x] D_diverse 的 HotpotQA test 已完成并入 §1（653/1000）
- [ ] HotpotQA 数字与 REF 逐题 diff（如需定位差异题目，同 SearchQA 方法）
