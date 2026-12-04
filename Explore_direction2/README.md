# Explore 方向二 · Option B 错题抽样

## 本地 vLLM 的融合版 D

`D_diverse` 使用当前轮、同题、同可见上下文的父代分歧作为优先信号。有优先题时先保留一道。第二题优先覆盖尚未选到且有证据的错因，若优先池内有合适的题则优先从池内选。第三题在剩余题目中补足不同错因。已知错因不足时允许重复，并用固定种子打破平分。

默认用模型诊断规则无法直接确认的错题。诊断请求包含父技能、题目、可见上下文、可见回答、最终答案和训练参考答案。程序核验模型引用的上下文和回答片段是否确实存在。要求解释才能判断的错因，还会核验引句来自答案标签之外。证据不足的错误记为待定。模型诊断的调用和生成 tokens 记入原实验账本，阶段名为 `failure_diagnosis`。

每批保存诊断、优先池、抽题次序和最终覆盖。真正发给变异算子的错题使用原版 B 的反馈格式。加 `--diagnostics rules` 可运行纯规则版，加 `--method D` 可运行原版 D。比较不同诊断模式时使用各自独立的输出目录。

兼容性检查可在参考队列运行时执行，不产生推理请求：

```bash
python Explore_direction2/run_local.py hotpotqa --reference api/runs/vllm-20261202 --check
```

实际运行入口支持 `searchqa` 或 `hotpotqa`，要求参考队列已结束。在 GNU screen 中执行，使用独立输出目录：

```bash
python -u Explore_direction2/run_local.py hotpotqa --reference api/runs/vllm-20261202 \
  --method D_diverse --test --output Explore_direction2/runs/hotpotqa-vllm-diverse
```

这个入口复用本轮 vLLM 的共享初始种群，输出三轮 train/dev、最终技能和 TensorBoard 日志。启用 `--test` 后先冻结技能，再在固定测试集上评估最终技能和共同开发预算下的技能。预算按 B 和 D 的逻辑调用与生成 token 总量分别取较小值，在该上限内取最后一个完整轮次。已有的 B 测试结果在技能完全一致时复用。

### 用两份技能复核 B

`consensus.py` 在推理阶段把 B 作为默认答案，把 D_diverse 作为第一份独立答题技能。第一份同意 B 或未给出有效答案时直接保留 B。第一份给出不同答案时，用一份独立的 B 演化候选再答一次，只有两个候选的归一化答案一致才替换。复核候选从不同于 B 和 D 最终技能的 B 演化候选中选出，只使用固定 dev 的净修复、退化数及候选成绩排序。三个技能和规则在重放前写入冻结记录。

```bash
python -u Explore_direction2/consensus.py hotpotqa \
  --reference api/runs/vllm-20261202 --diverse Explore_direction2/runs/vllm-20261203 \
  --output Explore_direction2/runs/consensus-20261203/hotpotqa
```

重放复用本机已保存的 B 和 D_diverse 答案，只有意见不同的题会新调用第三份技能。三份技能独立看到题目与原有上下文。参考答案只用于计算指标。输出包含冻结记录、模型账本、逐题对话与精确匹配变化。此结果属于已见固定测试集上的回顾分析。部署成本按每题两次答题再加发生分歧的比例计算。

### D_weighted 退化加权

每轮沿用原训练批次，并在 SearchQA 固定抽取 8 道训练探针、在 HotpotQA 固定抽取 16 道。当前技能与直接祖先对同一训练题、同一可见上下文的预测发生对转错时记为退化。相同技能的既有探针或训练作答可以复用。新增探针推理和模型诊断都从原开发预算扣除。

模型为这轮训练批次和探针中的错答诊断原因。抽样分数使用跨轮去重类别历史对本批占比进行平滑，再结合诊断置信度、同轮父代分歧和真实退化加权。存在符合条件的退化题时，首个名额优先保留给退化题。后续名额对已覆盖原因折扣，同类证据足够强时仍可重复。参考冲突降权。所有错答的权重、类别占比、退化证据和最终选题写入 `feedback.json`，变异算子收到原始反馈文本。

```bash
python -u Explore_direction2/run_local.py hotpotqa --reference api/runs/vllm-20261202 \
  --method D_weighted --test --output Explore_direction2/runs/hotpotqa-vllm-weighted
```

默认退化加分为 1.25。用 `--regression-weight 0` 可做只关闭退化加权的消融，仍运行同一套训练探针。新版冻结与 B 在共同调用和生成 token 上限下的完整轮次，保持以最终技能单次答题的测试协议。

### D_routes 路径分池

训练样本的路径标签由目标答案类型和有序推理操作构成。标注模型只读问题和当次可见上下文，并给出可从上下文核验的引句。错因仍由原诊断器根据父技能、原始回答和训练参考答案独立判断。可疑参考、无证据的路径和低置信错因不用于判定路径缺口。

每轮三个名额分别用于已有能力不稳定、路径覆盖缺口和补充样例。同题、同可见上下文的直接祖先对转错优先进入不稳定池，否则可以选同一技能在路径相同的另一道训练题上已答对的案例。缺口至少需要当前技能在同一路径上答错两道不同的训练题，且尚无当前技能答对的证据。同轮另一父代答对只作辅助。补充和空池回填优先减少题面和路径的重复。变异算子只收到原版 B 格式的错题反馈。

先复用本轮与历史 train 作答。后续轮次从直接祖先及第 1 轮入选技能的训练记录中跨路径抽取锚题，每父代每轮最多补查 4 道 SearchQA 或 8 道 HotpotQA 训练题。这些调用、路径标注和错因诊断都记入共同开发预算。运行记录区分直接父代退化、恢复过的旧退化和此前缺口路径上的首次成功。按原三轮演化与验证集选规冻结技能后，再做固定留出测试。

```bash
python -u Explore_direction2/run_local.py hotpotqa --reference api/runs/vllm-20261202 \
  --method D_routes --test --output Explore_direction2/runs/hotpotqa-vllm-routes
```

### D_boundary 答案粒度边界

只使用当前父代的训练错答。标准答案与预测都必须能在模型当时可见的上下文中定位，并在归一化后形成一致的短语包含关系。方向分为少写和多写。每批优先选两道同方向错题及一道反方向错题，尽量匹配题目要求的答案类型，并过滤题面近重复。可行组合优先保留同题父代分歧。参考冲突及不一致的多参考答案排除出该组合。符合条件的三题不足时，使用原来的 D_diverse 选题。

变异算子收到原版错题反馈，不增加额外提示，也不额外标注解题路径。记录候选、三道题的抽样角色及回退原因。课程实验仍使用相同三轮上限和单次答题，输出与 B 的共同开发预算对照。

```bash
python -u Explore_direction2/run_local.py hotpotqa --reference api/runs/vllm-20261202 \
  --method D_boundary --test --output Explore_direction2/runs/hotpotqa-vllm-boundary
```

## 历史 SearchQA 实验

[SearchQA 开发集对比报告](results/searchqa_dev/index.html) · [逐题预测、选题记录与预算](results/searchqa_dev/comparison.json)

D 在 SearchQA dev 答对 23/30。相对原版 B 的 24/30，修复 0 题、退化 1 题；相对 C2c 的 23/30，修复 0 题、退化 0 题。三组均使用 11 月 23 日的本机 Qwen3.5-9B Q4_K_M 和相同初始种群。

## 方法

沿用 B 的每轮 20 题训练批次和两份父代输出。当前父代失败、同题同可见上下文的另一父代成功时，该题可进入优先池。用原有固定种子抽最多两题，然后从剩余错题随机补到三题。普通名额也可能碰巧选到优先池里的题。只利用本组、当前轮的成功标记决定抽样资格。两份父代答题均为原运行本来就会产生的调用。

D 直接调用原版 B 的 `BaselineFeedback.build` 生成反馈。日志单独记录优先题、B 在相同父代上的随机重放、实际题目 ID。父代选择、生成算子、幸存者、最终平分规则与缓存逻辑来自同一个冻结协议快照。三个条件均为三轮、每轮最多两个新候选、相同调用和生成 token 上限。参考条件的开发记录复用，不再次计费。

## 复现

以下命令从仓库根目录执行。浏览器可直接打开 HTML，无需服务。仅用标准库从已发布的比较数据重建页面：

```powershell
python Explore_direction2/render.py
python Explore_direction2/test_sampling.py
```

已有本机参考运行的机器可重新执行模型实验。依赖本项目的 qwen3.5 环境、固定 SearchQA 数据、原版模型服务和 `Explore/runs/local/c2c-20261123-searchqa/{shared_init,B,C2c}` 原始记录。实验只做 train/dev。冻结的数据加载器会校验所有划分的完整性；模型开始前立即移除 test。运行器核对协议、模型配置、分词器、数据和初始种群哈希。

```powershell
conda activate qwen3.5
$trial = "Explore_direction2/runs/searchqa-$(Get-Date -Format yyyyMMdd-HHmmss)"
New-Item -ItemType Directory -Path $trial | Out-Null
$owned = -not (Test-Path local_model/state.json)
.\local_model\start.ps1
try {
    (Get-Content local_model/state.json -Raw | ConvertFrom-Json).session | Set-Content "$trial/gpu_session.txt" -Encoding utf8
    python Explore_direction2/run.py --output $trial
    if ($LASTEXITCODE -ne 0) { throw 'SearchQA development run failed' }
} finally {
    if ($owned) { .\local_model\stop.ps1 }
}
python Explore_direction2/report.py --output $trial --report-dir "$trial/report"
```

原始日志保存在本机 `Explore_direction2/runs/searchqa-20261129/`。从原始日志重新生成报告时会重算 dev 分数，按原始 ID、可见上下文及参考答案配对，重放抽样，在每个成功变异的实际请求中核对完整 B 反馈，并验证 test 调用为 0。报告同时展示三轮完整运行与三组都能负担的调用、生成 token 截点。此次未运行 HotpotQA 或固定 test。
