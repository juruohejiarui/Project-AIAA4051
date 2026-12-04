"""Render the offline comparison from verified development observations."""
import html
import json
from pathlib import Path


def esc(value):
    return html.escape(str(value))


def pct(value):
    return f"{100*value:.2f}%"


def table(headers, rows):
    head="".join(f'<th scope="col">{esc(x)}</th>' for x in headers)
    body="".join("<tr>"+"".join(f"<td>{esc(v)}</td>" for v in row)+"</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


STYLE = """*{box-sizing:border-box}body{margin:0;color:#192f31;background:#f6f5ef;font:16px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}main{max-width:1120px;margin:auto;padding:38px clamp(16px,4vw,52px) 64px}h1,h2,h3{line-height:1.22;text-wrap:balance}h1{font-size:clamp(32px,5vw,56px);margin:14px 0 20px;letter-spacing:-.04em}h2{margin:42px 0 10px;font-size:26px}h3{margin:21px 0 9px;font-size:19px}.over{color:#37645c;text-transform:uppercase;font-size:13px;letter-spacing:.12em;font-weight:bold}.lead{max-width:85ch;font-size:19px}.cards{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:22px 0}.card,.box{padding:14px 20px;background:#e6efe8;border-left:4px solid #3f786c}.card strong{font-size:29px;display:block}.card p,.box p{margin:2px 0}.muted{color:#4c625e;font-size:.92em}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:.93rem;background:#fffefa;font-variant-numeric:tabular-nums}th,td{text-align:left;vertical-align:top;padding:8px 10px;border-bottom:1px solid #ccd7ce}th{background:#e2eae4;white-space:nowrap}nav{display:flex;gap:9px 20px;flex-wrap:wrap;border-block:1px solid #adbbb2;padding:9px 0}a{color:#176752}details{margin:10px 0;border-bottom:1px solid #c2cdc3;padding:6px 0}summary{cursor:pointer;font-weight:600}.q{background:white;border-left:3px solid #b3c5ba;padding:11px 16px;margin:10px 0}.q p{margin:3px 0}code{overflow-wrap:anywhere}.full th:first-child{min-width:180px}.full .scroll{max-height:700px}.full thead{position:sticky;top:0}@media(max-width:620px){.cards{grid-template-columns:1fr}main{padding-top:20px}}"""


def transition(row, other):
    old, new=row["arms"][other]["em"],row["arms"]["D"]["em"]
    return {(0,1):"修复",(1,0):"退化",(1,1):"均正确",(0,0):"均错误"}[old,new]


def render(data, destination):
    stats, pair, rows=data["stats"],data["paired_dev"],data["rows"]
    samples=data["sampling"]
    methods=("B","C2c","D")
    cards=[]
    for arm in ("B","C2c"):
        counts=pair[arm]["counts"]
        net=counts["repaired"]-counts["regressed"]
        cards.append(f'<article class="card"><span>D 相对 {arm}</span><strong>净变化 {net:+d} 题</strong>'
                     f'<p>修复 {counts["repaired"]} 题 · 退化 {counts["regressed"]} 题</p></article>')
    title="同一道题，另一父代答对时，应优先学习吗？"
    content=['<main><header><div class="over">GraphSkillEvo · Explore direction 2 · SearchQA</div>',
             f'<h1>{title}</h1><p class="lead">课程 Option B。用同一轮两份技能在同一道训练题上的表现决定抽取哪些失败。最终在同一组 30 道开发题上，逐题对比原版 B、第一方向 C2c 和新方法 D。</p></header>',
             '<div class="cards">'+''.join(cards)+'</div>',
             '<nav><a href="#scores">开发集结果</a><a href="#questions">修复与退化原题</a><a href="#sample">抽样是否生效</a><a href="#rounds">三轮演化</a><a href="#budget">预算核对</a><a href="comparison.json">下载核验数据</a></nav>']
    content.append('<h2 id="scores">最终选中技能的开发集表现</h2>')
    content.append(table(["方法","dev 正确 / 30","EM","Token F1","平均延迟（秒/题）","最终候选"],[
        [a,stats[a]["metrics"]["correct"],pct(stats[a]["metrics"]["em"]),pct(stats[a]["metrics"]["f1"]),
         f'{stats[a]["metrics"]["mean_latency_seconds"]:.3f}',stats[a]["best"]] for a in methods]))
    content.append('<p>B 随机抽错题。C2c 给训练反馈添加成功参照，按题目线索补充检索。D 只替换 B 的失败抽样器。B 与 C2c 复用已有本机记录，D 为本次新跑。SearchQA 固定 train 池 100 题，三轮各抽 20 题，两父代共用批次。每个候选在固定 dev 上评分；test 模型调用为 0。</p>')
    same=[a for a in ("B","C2c") if stats[a]["skill_hash"]==stats["D"]["skill_hash"]]
    if same:
        content.append(f'<p class="box">D 与 {esc("、".join(same))} 最终选择的技能全文哈希相同。共享初始化中的开发观测若被复用，只计一次实际调用。</p>')
    content.append('<h2 id="questions">究竟哪些答案变了</h2><p>修复指对照方法 EM=0 而 D 的 EM=1，退化指对照方法 EM=1 而 D 的 EM=0。均答错时仍可能出现 F1 差别。以下列出所有发生 EM 翻转的题。</p>')
    content.append(table(["比较方向","修复","退化","均正确","均错误","修复率¹","退化率²"],[
        [a+" → D",*[pair[a]["counts"][k] for k in ("repaired","regressed","both_correct","both_wrong")],
         pct(pair[a]["repair_rate"]),pct(pair[a]["regression_rate"])] for a in ("B","C2c")]))
    content.append('<p class="muted">¹ 分母为该对照的全部错题。² 分母为该对照的全部正确题。</p>')
    changed=[r for r in rows if any(transition(r,a) in ("修复","退化") for a in ("B","C2c"))]
    for r in changed:
        content.append(f'<article class="q"><div class="over">B → D {transition(r,"B")} · C2c → D {transition(r,"C2c")}</div>'
                       f'<h3>{esc(r["question"])}</h3><p>参考答案 &nbsp; <b>{esc(" / ".join(r["gold"]))}</b></p>')
        content.append(table(["方法","模型回答","EM","F1"],[[a,r["arms"][a]["predicted_answer"],int(r["arms"][a]["em"]),pct(r["arms"][a]["f1"])] for a in methods]))
        content.append(f'<p class="muted">原始 ID &nbsp; <code>{esc(r["id"])}</code></p></article>')
    if not changed:
        content.append('<p class="box">两组对照均无 EM 翻转。</p>')
    content.append('<details class="full"><summary>展开全部 30 题及三组预测</summary>'+
                   table(["题目","参考","B 回答","C2c 回答","D 回答","B → D","C2c → D"],
                         [[r["question"]," / ".join(r["gold"]),*[r["arms"][a]["predicted_answer"] for a in methods],
                           transition(r,"B"),transition(r,"C2c")] for r in rows])+'</details>')
    content.append('<h2 id="sample">训练时抽中了哪些题</h2><p>D 在每个父代当前批次的 EM=0 中，优先抽最多两道同题、同可见上下文且另一父代答对的题；其余名额继续按 B 的固定种子从剩余错题抽。没有符合条件的题时沿用完整 B 抽样。另一父代的答案仅用于筛选，优化器仍收到原 B 的失败文本。没有额外推理、成功示例或评审模型。</p>')
    total=sum(len(s["assigned"]) for s in samples)
    hits=sum(s["actual_hits"] for s in samples)
    normal=sum(s["default_hits"] for s in samples)
    slots=sum(not s["same_set"] for s in samples)
    unique={i for s in samples for i in set(s["assigned"]).intersection(s["eligible"])}
    content.append(f'<div class="box"><p>在 D 实际出现的父代和批次上，D 选中的同题分歧共 <b>{hits}/{total}</b> 次；用 B 的随机抽样器在这些相同记录上重放为 <b>{normal}/{total}</b> 次。六次变异中，{slots} 次的错题集合发生变化，所选分歧涉及 {len(unique)} 个不同训练 ID。</p></div>')
    content.append(table(["轮","子代","父代","可用分歧题","优先席位","实际选中分歧","同批 B 抽样重放"],[
        [s["round"],s["child"],s["parent"],len(s["eligible"]),len(s["priority"]),s["actual_hits"],s["default_hits"]] for s in samples]))
    content.append('<p class="muted">同一父代的反馈用于两次变异时计两次曝光。随机席位也可能命中分歧。重放值衡量抽样规则的直接变化；改变早期候选后，后续父代可能与历史 B 不同。</p>')
    example=next((s["extra_example"] for s in samples if s["extra_example"]),None)
    if example:
        content.append(f'<article class="q"><div class="over">新增抽中的训练例</div><h3>{esc(example["question"])}</h3>'
                       f'<p>当前父代回答 {esc(example["parent_answer"])}；另一父代回答 {esc(example["sibling_answer"])}。'
                       f'参考答案为 {esc(" / ".join(example["gold"]))}。</p><p class="muted">本例仅用于说明训练抽样。</p></article>')
    content.append('<h2 id="rounds">三轮中有没有产生更好的技能</h2>')
    content.append(table(["阶段","B 最佳正确数","C2c 最佳正确数","D 最佳正确数"],[
        ["初始化" if n==0 else f"第 {n} 轮",*[int(round(data["timeline"][a][n]["em"]*30)) for a in methods]] for n in range(4)]))
    if all(c["accepted"] and c["repaired"]==0 and c["regressed"]==0 for c in data["candidates"]):
        content.append(f'<p class="box">分歧题曝光从同批重放的 {normal} 次提高到 {hits} 次，涉及 {len(unique)} 个不同训练 ID。六个新候选均通过格式校验，但相对各自父代，没有一道 dev 题的对错发生变化。按 B 的平分处理规则，最终最佳技能仍是初始化候选。这解释了为何本轮抽样确实生效，开发集 EM 却没有提高。</p>')
    content.append('<p>D 每个新候选相对它自己的父代变化如下。修复和退化按候选分别计算，不能累加当作最终提升。</p>')
    content.append(table(["轮","子代","父代","算子","修复","退化","正确 / 30","进入下一种群"],[
        [c["round"],c["child"],c["parent"],c["operator"],c.get("repaired","—"),c.get("regressed","—"),
         c.get("correct","—"),"是" if c["survived"] else "否"] for c in data["candidates"]]))
    content.append('<h2 id="budget">同预算与实验边界</h2>')
    b=data["budget"]
    content.append(f'<p>三组共享相同初始化、模型 {esc(data["model"])}、seed 42、候选生成与验证选择规则。每组开发上限 {b["max_calls"]} 次逻辑调用、{b["max_generated_tokens"]:,} 个生成 token、{b["max_wall_hours"]} 小时。共享初始化的 61 次占用各组逻辑预算。这部分不重复计入物理调用。</p>')
    content.append(table(["方法","逻辑调用","实际新增调用","生成 token（含初始化）","未成功请求"],[
        [a,stats[a]["cost"]["calls"],stats[a]["cost"]["physical_calls"],f'{stats[a]["cost"]["generated_tokens"]:,}',stats[a]["error_requests"]] for a in methods]))
    caps=data["common_caps"]
    content.append(f'<details><summary>按三组均可负担的实际成本再比较</summary><p>分别取三组完整开发成本的最小值，得到共同上限 {caps["calls"]} 次调用和 {caps["generated_tokens"]:,} 生成 token。每组选取同时满足两项上限的最后一个完整轮次。</p>')
    content.append(table(["方法","可比轮次","dev 正确 / 30","F1","已用调用","已用生成 token"],[
        [a,x["round"],round(x["em"]*30),pct(x["f1"]),x["cost"]["calls"],x["cost"]["generated_tokens"]] for a,x in data["matched"].items()])+'</details>')
    if data["gpu"]:
        content.append(f'<p>本次 D 服务实际分配 {data["gpu"]["gpu_hours"]:.3f} GPU 小时，显卡 RTX 4070 Ti SUPER。</p>')
    content.append('<p>这是单个训练种子、30 道反复用于选择的开发题。1 道题对应 3.33 个百分点。结果适合判断是否值得扩大实验，不能单凭本轮推断未见题目上的收益。</p></main>')
    page='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Explore 方向二 · SearchQA 开发集对照</title><style>'+STYLE+'</style></head><body>'+''.join(content)+'</body></html>'
    Path(destination).write_text(page,encoding="utf-8")


if __name__=="__main__":
    import argparse
    root=Path(__file__).resolve().parent/"results/searchqa_dev"
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=root/"comparison.json")
    parser.add_argument("--output",type=Path,default=root/"index.html")
    args=parser.parse_args()
    render(json.loads(args.data.read_text(encoding="utf-8")),args.output)
