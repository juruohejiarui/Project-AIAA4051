# Project 5 — 要求研读（原文提取 + 中文翻译）

> 来源：`AIAA4051_26Fall_Final_Research_Projects.pdf`（第 19–23 页）

---

## 一、原文（English Original）

### Project 5

**Project title:** Evolving Graph-Structured Skills for LLM Agents

**Project manager:** Jiujiu Chen

**Email:** jchen349@connect.hkust-gz.edu.cn

### Project description

LLM-based agents use language models to coordinate reasoning, actions, and feedback when solving tasks. To reuse effective procedures across tasks, agents can maintain reusable skills: explicit instructions or executable programs that can be retrieved and combined. However, existing skills may be incomplete or fail on unfamiliar cases, motivating skill updates that refine procedures using evidence from previous attempts. Feedback-driven approaches demonstrate how agents can improve through external reflective context without changing model parameters. Building on these ideas, this project uses GraphSkillEvo to investigate how graph-structured skills evolve, why they still fail, and which feedback and failure cases should guide subsequent updates.

### Codebases and datasets

- **Baseline:** GraphSkillEvo
- **Datasets:** SearchQA (GraphSkillEvo split) and HotpotQA (provided)

### Tasks

#### Part 1: Understand and reproduce the method

Run GraphSkillEvo using one fixed model throughout the comparison. The submitted project proposes an open-source model such as qwen3.5-9B. Initialize skills, execute the bounded evolutionary optimization loop, select the final skill using validation data, and evaluate it on fixed subsets of the provided SearchQA and HotpotQA test sets.

**1. Explain the Roles of the Training and Validation Sets**

- What information is obtained from training examples, and how does it influence skill updates?
- How are validation results used to rank candidates, select parents and survivors, and choose the final skill?
- Why are separate training and validation sets necessary? What risks arise from repeatedly selecting skills on the same validation set?

**2. Report Results on the Provided Datasets**

- Report Exact Match (EM), F1, and latency on the two fixed test subsets. Describe answer extraction and normalization, and clearly identify the evaluated subsets.
- Compare with initial-skill and no-skill baselines, analyze their difference in test cases.

**3. Trace and Visualize Skill Evolution**

- Visualize the skills as a flowchart produced in each iteration, starting from initialization and ending with the selected final skill.
- The flowchart should show the task-type routing, nodes, execution order, and any explicit branches or conditions.
- Discuss which changes appear helpful, ineffective, or harmful, using validation results and recorded examples.

#### Part 2: Analyze Skill Failures

During method development, construct the complete set of failed development examples on which the baseline selected skill receives EM = 0. Use these failures to investigate shared problem patterns, distinct groups, and other meaningful commonalities. Do not use held-out test failures to design the optimizer modification. After all methods and settings are frozen, construct the complete failure inventory for each fixed test subset as a final descriptive analysis. Test failures must not be fed back into skill optimization or prompt selection.

The analysis can include:

- **An error inventory:** example ID, question, reference answer(s), predicted answer, EM/F1, assigned category, and a short diagnostic explanation.
- **A failure taxonomy:** define your categories, report their counts or proportions, and explain how you handle overlapping or uncertain labels.
- **A skill-level diagnosis:** identify missing, ambiguous, ineffective, or unfollowed instructions and explain why the final skill does not resolve the case. Separate evidence-supported explanations from hypotheses.

#### Part 3: Redesign the skill optimization procedure

Based on the development-set analysis in Part 2, propose one concrete update to GraphSkillEvo's iterative skill optimization procedure. Choose either the optimization inputs or the failure-case selection policy as the primary modification, keeping the other component fixed. Evaluate the frozen modification against the original optimizer on the same held-out test subsets with matched model-call and generation-token budgets. Do not merely rewrite the final skill by hand.

- **Option A — Update the optimization inputs:** Specify what information should be added for the optimizer. Discuss whether successful examples should also be included to help preserve existing capabilities.
- **Option B — Design the failure-case selection policy:** Define an implementable policy for constructing each iteration's optimization batch. Address the source pool, selection criteria, diversity, difficulty, redundancy, persistent failures, and how the pool is refreshed after updates. Explain why your policy should be more informative than the baseline policy you inspected.

#### Optional Extension: Cross-Dataset Skill Generalization

Choose at most one extension after completing the required comparison and only within the confirmed allocation:

- **Option A:** Transfer Skill Capabilities from SearchQA to HotpotQA. Use the evolved SearchQA skill as the starting point for adaptation to HotpotQA. Identify reusable capabilities and refine or extend them using HotpotQA training feedback. Compare against both the unadapted SearchQA skill and a skill independently evolved on HotpotQA to assess the benefits of capability transfer.
- **Option B:** Jointly Update Skill Capabilities across SearchQA and HotpotQA. Iteratively update one shared skill using feedback from both datasets. Design how examples and failures are combined, resolve conflicting updates, and evaluate whether joint updates improve complementary capabilities while preserving performance on both tasks.

#### Part 4: Finish the final report and demonstration

Write a report of up to six pages covering research background, research problem, methodology, experiments, and conclusions. Implementation details may be included in an appendix. Submit the code, fixed data IDs, prompts, skill graphs, evaluation outputs, comparison tables, GPU accounting log, and demonstration materials required by the unified course format.

### References

1. **GraphSkillEvo:** Evolutionary Optimization of Graph-Structured Agent Skills. arXiv, 2026.
2. **SkillOpt:** Executive Strategy for Self-Evolving Agent Skills. Microsoft. 2026
3. **Reflexion:** Language Agents with Verbal Reinforcement Learning. NeurIPS 2023.
4. **ReAct:** Synergizing Reasoning and Acting in Language Models. ICLR 2023.

### GPU hours

**Hardware for local inference:** 1 × NVIDIA A6000.

**Proposed allocation cap:** 40 GPU-hours per team for the complete project. This is a planning limit, not a measured runtime estimate. No model-parameter training is required.

For each dataset, use at most 100 training examples for skill updates, 30 validation/development examples for selection and diagnosis, and 50 held-out test examples. Preserve the supplied partition boundaries. Select fixed IDs before inspecting outcomes, and disclose repeated validation use as a limitation.

Use at most three evolution rounds and at most two newly evaluated candidates per round, in addition to any retained current best. Fix execution and generation limits in the pilot. Apply the same limits to the original and modified optimizer, and retain the initial-skill and no-skill baselines.

Cache identical deterministic data access or tool results where valid, but do not count reused model outputs as fresh independent runs. Account for calls used to create, execute, score, and revise skills, not just final test inference.

---

## 二、中文翻译

### Project 5（项目 5）

**项目标题：** 为 LLM 智能体演化图结构化技能（Evolving Graph-Structured Skills for LLM Agents）

**项目负责人：** Jiujiu Chen

**邮箱：** jchen349@connect.hkust-gz.edu.cn

### 项目描述

基于大语言模型（LLM）的智能体在解决任务时，利用语言模型来协调推理、行动与反馈。为了在不同任务之间复用有效的处理流程，智能体可以维护一系列可复用的技能（skills）：即可以被检索和组合的显式指令或可执行程序。然而，已有技能可能并不完整，或在面对陌生情况时失效，这就需要通过技能更新来利用过往尝试中积累的证据对流程加以改进。反馈驱动（feedback-driven）的相关方法已经表明，智能体可以在不改变模型参数的前提下，借助外部反思性上下文实现自我提升。本项目在此基础上，使用 GraphSkillEvo 研究图结构化技能是如何演化的、它们为何仍会失败，以及哪些反馈和失败案例应当指导后续的更新。

### 代码库与数据集

- **基线（Baseline）：** GraphSkillEvo
- **数据集：** SearchQA（采用 GraphSkillEvo 的划分方式）与 HotpotQA（由课程提供）

### 任务

#### 第一部分：理解并复现该方法

在整个对比实验中使用同一个固定模型运行 GraphSkillEvo。提交的项目方案中建议使用开源模型，例如 qwen3.5-9B。需要完成：初始化技能、执行有界的演化优化循环、利用验证数据选出最终技能，并在所提供的 SearchQA 与 HotpotQA 测试集的固定子集上对其进行评估。

**1. 解释训练集与验证集的作用**

- 从训练样本中获取了哪些信息？这些信息如何影响技能更新？
- 验证结果如何被用于对候选技能排序、选择父代与存活者（parents and survivors），并挑选最终技能？
- 为什么必须划分独立的训练集与验证集？在同一验证集上反复挑选技能会带来什么风险？

**2. 在所提供数据集上报告结果**

- 在两个固定测试子集上报告精确匹配率（Exact Match, EM）、F1 以及延迟（latency）。描述答案抽取与归一化（normalization）的做法，并明确说明所评估的子集。
- 与「初始技能」和「无技能」两类基线进行对比，分析它们在测试用例上的差异。

**3. 追踪并可视化技能演化过程**

- 将每次迭代产生的技能可视化为流程图（flowchart），从初始化开始，直到被选出的最终技能为止。
- 流程图应展示任务类型路由（task-type routing）、节点、执行顺序，以及任何显式的分支或条件。
- 结合验证结果与记录的示例，讨论哪些改动看起来是有帮助的、哪些是无效的、哪些是有害的。

#### 第二部分：分析技能失败案例

在方法开发阶段，构建完整的失败开发样本集合——即基线所选技能获得 EM = 0 的全部开发集样本。利用这些失败案例来研究共同的问题模式、不同的失败群体，以及其他有意义的共性。**不得**使用留出（held-out）测试集上的失败案例来设计优化器的修改方案。在所有方法与设置冻结之后，再为每个固定测试子集构建完整的失败清单，作为最终的描述性分析。测试集上的失败结果绝不能反馈到技能优化或提示词（prompt）选择之中。

分析可以包括：

- **错误清单（error inventory）：** 样本 ID、问题、参考答案、模型预测答案、EM/F1、所属类别，以及一段简短的诊断性说明。
- **失败分类体系（failure taxonomy）：** 定义你自己的类别，报告各类别的数量或比例，并说明如何处理类别重叠或标签不确定的情况。
- **技能层面的诊断：** 找出缺失的、含糊的、无效的或未被遵循的指令，并解释最终技能为何无法解决该案例。须将有证据支撑的解释与纯粹的假设区分开。

#### 第三部分：重新设计技能优化流程

基于第二部分在开发集上的分析，对 GraphSkillEvo 的迭代式技能优化流程提出**一项**具体的更新。在「优化输入」与「失败案例选择策略」之中二选一作为主要修改点，另一部分保持不变。在相同的留出测试子集上、并在模型调用次数与生成 token 预算对齐的条件下，将冻结后的修改方案与原始优化器进行对比评估。**不得**仅仅手工改写最终技能。

- **选项 A —— 更新优化输入：** 明确应为优化器补充哪些信息。同时讨论是否也应纳入成功案例，以帮助保留已有能力。
- **选项 B —— 设计失败案例选择策略：** 定义一套可实现的策略，用于构造每次迭代的优化批次。需说明候选来源池、筛选标准、多样性、难度、冗余、持续性失败问题，以及更新后来源池如何刷新。解释为什么你的策略应当比你所考察的基线策略包含更多有效信息。

#### 可选扩展：跨数据集的技能泛化

必须在完成规定的对比实验之后、且在已确认的算力配额之内，最多选择以下一项扩展：

- **选项 A：** 将技能能力从 SearchQA 迁移到 HotpotQA。以演化后的 SearchQA 技能作为起点来适配 HotpotQA。识别其中可复用的能力，并利用 HotpotQA 的训练反馈对其加以精炼或扩展。同时与「未适配的 SearchQA 技能」以及「在 HotpotQA 上独立演化的技能」进行对比，以评估能力迁移带来的收益。
- **选项 B：** 在 SearchQA 与 HotpotQA 上联合更新技能能力。利用两个数据集的反馈，迭代更新一个共享技能。需设计样本与失败案例的组合方式、解决相互冲突的更新，并评估联合更新能否在保持两个任务性能的同时提升互补能力。

#### 第四部分：完成最终报告与演示

撰写一份不超过六页的报告，涵盖研究背景、研究问题、方法论、实验与结论。实现细节可放入附录。须按课程统一格式提交：代码、固定的数据 ID、提示词、技能图（skill graphs）、评估输出、对比表格、GPU 使用核算日志，以及演示材料。

### 参考文献

1. **GraphSkillEvo:** Evolutionary Optimization of Graph-Structured Agent Skills（图结构化智能体技能的演化优化）. arXiv, 2026.
2. **SkillOpt:** Executive Strategy for Self-Evolving Agent Skills（自演化智能体技能的执行策略）. Microsoft, 2026.
3. **Reflexion:** Language Agents with Verbal Reinforcement Learning（通过语言强化学习改进语言智能体）. NeurIPS 2023.
4. **ReAct:** Synergizing Reasoning and Acting in Language Models（在语言模型中协同推理与行动）. ICLR 2023.

### GPU 机时

**本地推理硬件：** 1 × NVIDIA A6000。

**建议的配额上限：** 每个团队完成整个项目共 40 GPU 小时。这是规划上限，而非实测运行时间估计。**无需进行模型参数训练。**

对每个数据集：用于技能更新的训练样本至多 100 条，用于选择与诊断的验证/开发样本 30 条，留出测试样本 50 条。必须保持给定的数据划分边界。须在查看任何结果之前预先选定固定的样本 ID，并将重复使用验证集这一情况作为局限性予以披露。

演化轮数至多三轮，每轮新评估的候选技能至多两个（此外还可保留当前的最佳技能）。须在试点（pilot）阶段就固定执行与生成的限额，并将相同的限额应用于原始优化器和修改后的优化器，同时保留「初始技能」与「无技能」两类基线。

在合理的情况下，可缓存相同的确定性数据访问或工具调用结果，但不得将复用的模型输出计为全新的独立运行。算力核算应涵盖用于创建、执行、评分和修订技能的全部模型调用，而不仅仅是最终测试阶段的推理。
