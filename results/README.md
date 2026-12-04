# 已完成实验与报告

## 下载实验结果

[GitHub Release v2026.12.05](https://github.com/juruohejiarui/Project-AIAA4051/releases/tag/v2026.12.05) 提供最终报告、训练与评测记录以及校验文件。仓库保留可运行代码和冻结配置。将下列归档下载到同一个目录，从仓库根目录解包，可恢复下文及各实验脚本引用的相对路径。

```bash
sha256sum -c SHA256SUMS.txt
tar -xzf reference-results.tar.gz
tar -xzf vllm-baseline-runs.tar.gz
tar -xzf exploration-runs.tar.gz
```


[2026-11-25 最终课程总览](final_project/index.html) · [六页论文](final_project/report.pdf) · [交互式证据附录](final_project/appendix.html) · [演示](final_project/demo.html) · [复现指南](final_project/README.md)

最终两套数据均使用同一本机模型。以下为保留原时间与模型的历史实验。

2026-11-23 新增 [SearchQA 本机成功参照检索实验与课程收尾](20261123/README.md)。本机 B、C2b、C2c 使用同一个 Q4_K_M 模型与共享初始化。以下 11 月 10 日结果使用队友的 API。

实验完成日期：2026-11-10。发布整理日期：2026-11-20。发布过程没有重新调用模型或改写实验成绩。

## 打开报告

下载或克隆整个仓库，在浏览器中打开以下 HTML。保留同目录的 `_assets` 文件夹；GitHub 的文件页面展示 HTML 源码，不会执行交互脚本。

- [Part 1/2：固定基线、SearchQA test 与失败分析](20261110/part12_20261110.html)
- [Part 3：B 与封存原版 C 的完整比较](20261110/part3_20261110.html)
- [C2b：B / C / C2b 的详细 train/dev 对比](20261110/C2b_results_20261110.html)
- [C 的问题分析及 C2 方案（运行前设计材料）](20261110/C2_design_20261110.html)
- [机器可读成绩与成本](20261110/summary.json)
- [发布文件来源及 SHA256](20261110/publication_manifest.json)

HTML 包含逐题结果与完整响应、候选技能差异和流程图、配对与反馈内容、预算账本汇总、失败分析和结果限制。JSON、CSV、SVG、技能 Markdown 和方法源文件随 `_assets` 一同发布。原报告按字节复制，原校验与审计文件一并保留。

## 当前结论

SearchQA dev：B 23/30，C 22/30，C2b 22/30。HotpotQA dev：三者均为 19/30。SearchQA 固定 test：N 35/50、I 36/50、B 34/50、C 32/50。C 与 C2b 尚未取得优于 B 的证据。

HotpotQA 课程 test 尚未取得；公开 dev 不能替代课程 test。C2b 仅运行 train/dev，没有 C2b test 成绩。每套 dev 只有 30 道且参与技能选择，只有一次 seed=42；B/C 是历史对照，服务未公开权重 revision，不能把这次结果解释为独立泛化结论。

本次 C2b 新增 615 次物理调用、1,509,898 输入 tokens、109,882 生成 tokens。预算、候选数量、失败抽样、配对规则与选择规则保持不变。

## 代码与复现范围

当前实现、测试、数据下载工具、运行入口和报告生成器位于仓库中的 `Baseline/`、`Explore/`、`api/`，详见 [Part 1/2](../api/PART12.md)、[Part 3](../api/PART3.md) 和 [C2b](../api/C2B.md)。

`20261110/protocols/` 保存两套实验实际使用的历史协议源码及 `snapshot.json`，不含 Python 缓存。C2b 方法源码同时保存在其报告附件中。这些文件保持原始字节，避免 Git 的换行转换破坏哈希。

模型权重、分词器缓存、原始下载及准备后的完整数据集、Conda 环境、服务运行文件、完整请求日志和 `.env` 不发布。报告中用于解释结果的题目、上下文片段及模型响应属于已发布评测证据。完整原始 run 目录仍保留本地；本目录是可离线查阅的结果归档，不能直接替代原运行目录来执行所有复算命令。复现实验需要另行准备数据、模型服务与凭据，历史专用入口还需要对应原运行记录与路径。

查看报告不需要 API 密钥，也不产生模型调用。
