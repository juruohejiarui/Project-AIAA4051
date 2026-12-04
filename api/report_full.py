"""Show progress or compare a full team-model replication with the published GGUF run."""
import argparse
from collections import Counter
import hashlib
import html
import json
import math
from pathlib import Path
from statistics import mean
import time

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_RUN=ROOT/"api/runs/team-qwen-original-20261130"
LOCAL=ROOT/"results/final_project"
ARMS=("N","I","B","C","C2b","C2c")
DATASETS=("searchqa","hotpotqa")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify(condition, detail):
    if not condition:
        raise ValueError(detail)


def progress(root):
    state = root / "queue_state.json"
    if state.exists():
        q = read(state)
        print("Queue", q["status"], q.get("dataset", ""), q.get("stage", ""), flush=True)
    for ds in DATASETS:
        folder=root/ds
        statuses=[]
        for arm in ("shared_init",*ARMS):
            d=folder/arm
            if not d.exists():
                continue
            info=read(d/"summary.json") if (d/"summary.json").exists() else {}
            if info.get("status") in {"static_complete","completed","shared_initialization_complete"}:
                dev=info.get("dev")
                statuses.append(arm+" done"+(f" {dev['correct']}/{dev['n']}" if dev else ""))
            else:
                ledger=d/"ledger.jsonl"
                logical=physical=0
                if ledger.exists():
                    with ledger.open("rb") as f:
                        for line in f:
                            if line.endswith(b"\n"):
                                event=json.loads(line)
                                logical+=event["calls"]
                                physical+=event["physical_calls"]
                statuses.append(f"{arm} rounds_done={info.get('completed_rounds',0)} {physical} physical / {logical} logical calls")
        tested=[]
        if (folder/"test").exists():
            for arm in sorted((folder/"test").iterdir()):
                if arm.is_dir():
                    tested.append(f"{arm.name} {sum(1 for _ in (arm/'predictions').glob('*/result.json'))}")
        print(ds, " | ".join(statuses) or "pending", ("; test "+", ".join(tested)) if tested else "",flush=True)


def compare(left,right):
    verify(len(left)==len(right)>0,"Unpaired set")
    counts=Counter()
    changed=[]
    for old,new in zip(left,right):
        for k in ("id","question","gold_answers","visible_context_hash"):
            verify(old[k]==new[k],"Different input or gold: "+k)
        outcome={(0,0):"both_wrong",(1,1):"both_correct",(0,1):"repaired",(1,0):"regressed"}[old["em"],new["em"]]
        counts[outcome]+=1
        if outcome in ("repaired","regressed"):
            changed.append({"id":new["id"],"change":outcome,"old_answer":old["predicted_answer"],"new_answer":new["predicted_answer"]})
    return {"counts":{k:counts[k] for k in ("repaired","regressed","both_correct","both_wrong")},"changes":changed}


def collect(root,datasets=DATASETS,local_vllm=False):
    fixed,local,baseline=read(LOCAL/"fixed_ids.json"),read(LOCAL/"predictions.json"),read(LOCAL/"summary.json")
    evidence={}
    original_protocol=read(LOCAL/"protocols.json")
    for ds in datasets:
        base=root/ds
        policy,freeze,done=(read(base/f) for f in ("policy.json","freeze.json","completed.json"))
        verify(done["freeze_id"]==freeze["freeze_id"] and policy["ids"]==fixed[ds],"Wrong freeze or split")
        manifest_matches = policy["settings"]["data_hash"] == original_protocol[ds]["data_hash"]
        if local_vllm:
            verify(policy["config"]["backend"] == "local", "Expected a local reproduction")
        else:
            verify(manifest_matches, "Dataset manifest differs from GGUF run")
        groups={}
        test_rows={}
        for a in ARMS:
            src=done["results"][a]["source"]
            summary=read(base/a/"summary.json")
            rows=read(base/"test"/src/"outputs.json")
            dev=read(base/a/"final_dev_outputs.json")
            tst=done["results"][a]["metrics"]
            skill=hashlib.sha256(freeze["skills"][a].encode()).hexdigest()
            for split,items,metrics in (("dev",dev,summary["dev"]),("test",rows,tst)):
                verify([r["id"] for r in items]==fixed[ds][split],f"{ds} {split} ID mismatch")
                verify(all(not r["error"] and r["skill_hash"]==skill for r in items),"Bad inference rows")
                verify(sum(r["em"] for r in items)==metrics["correct"] and
                       math.isclose(mean(r["f1"] for r in items),metrics["f1"]),"Score mismatch")
            test_rows[a]=rows
            groups[a]={"dev":summary["dev"],"test":tst,"local_dev":baseline["datasets"][ds]["arms"][a]["dev"],
                       "local_test":baseline["datasets"][ds]["arms"][a]["test"],"test_source":src,"skill_hash":skill,
                       "vs_local_dev":compare(local[ds]["dev"][a],dev),"vs_local_test":compare(local[ds]["test"][a],rows),
                       "development_cost":summary["cost"],"new_test_calls":done["results"][a]["physical_calls"]}
        for a in ARMS:
            groups[a]["vs_team_B"]=compare(test_rows["B"],test_rows[a])
        matched={a:{"checkpoint":freeze["matched"][a],"test":done["results"]["matched_"+a]} for a in ("B","C")}
        totals=Counter()
        accounting={}
        aliases,fingerprints=Counter(),Counter()
        for f in base.glob("**/ledger.jsonl"):
            with f.open(encoding="utf8") as stream:
                for line in stream:
                    e=json.loads(line)
                    if e.get("physical_calls"):
                        key=e.get("deployment","local_vllm" if local_vllm else "original_team")+"/"+e.get("usage_status","unknown")
                        bucket=accounting.setdefault(key,Counter())
                        bucket.update({k:e.get(k,0) for k in ("physical_calls","prompt_tokens","generated_tokens")})
                        totals.update({k:e.get(k,0) for k in ("physical_calls","prompt_tokens","generated_tokens","reasoning_tokens")})
                        totals["failed_requests"]+=int(e["status"]!="ok")
            calls=f.with_name("calls.jsonl")
            if calls.exists():
                with calls.open(encoding="utf8") as stream:
                    for line in stream:
                        response=json.loads(line).get("raw_response")
                        if isinstance(response,dict):
                            aliases[response.get("model") or "(undisclosed)"]+=1
                            fingerprints[response.get("system_fingerprint") or "(undisclosed)"]+=1
        evidence[ds]={"freeze_id":freeze["freeze_id"],"groups":groups,"matched":matched,"caps":freeze["caps"],
                      "physical":dict(totals),"usage_by_deployment":accounting,"served_models":dict(aliases), "served_fingerprints":dict(fingerprints),
                      "reference_manifest_matches":manifest_matches,
                      "reference_tokenizer_matches":policy["settings"]["tokenizer_hash"] == original_protocol["searchqa"]["tokenizer_hash"]}
    return evidence


def table(headers,rows):
    esc=lambda x:html.escape(str(x))
    th="".join("<th>"+esc(x)+"</th>" for x in headers)
    tr="".join("<tr>"+"".join("<td>"+esc(x)+"</td>" for x in r)+"</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def report(run,dest,datasets=DATASETS,local_vllm=False):
    data=collect(run,datasets,local_vllm=local_vllm)
    service = "本地 vLLM" if local_vllm else "团队 Qwen"
    title = f"{service} 与参考 GGUF 实验"
    p=lambda x:f"{x*100:.2f}%"
    body=[f'<p class="eyebrow">AIAA 4051 · 原方案全量复现</p><h1>{title}</h1>',
          '<p>本页覆盖 '+html.escape("、".join(datasets))+f' 的六组方法。每个数据集通过{service}重新初始化、优化并冻结，再评估同一批 test。N 为无技能，I 为初始技能，B 为原始失败反馈，C 为配对反馈，C2b 与 C2c 是原方向的两个扩展。</p>']
    for ds,v in data.items():
        n=50 if ds=="searchqa" else 1000
        body.append(f"<h2>{html.escape(ds)} · {n} 道固定测试题</h2>")
        if ds=="hotpotqa" and (run/"migration_5090.json").exists():
            body.append("<p>HotpotQA 在 C2c 第三轮完成 1,312 次累计实发调用后切换部署。剩余 194 次 dev 问答及六组固定 test 使用 RTX 5090、BF16、8,192-token 窗口。六组 test 的服务一致，C2c 第三轮 dev 使用了两个部署。新网关使用默认 thinking 设置；未返回 usage 时，输入与可见输出按本地分词器估算，隐藏推理消耗未知。</p>")
            body.append(table(["部署及用量来源","实发调用","输入 tokens","生成 tokens"],[[key,b["physical_calls"],b["prompt_tokens"],b["generated_tokens"]] for key,b in v["usage_by_deployment"].items()]))
        rows=[]
        for a,g in v["groups"].items():
            c=g["vs_local_test"]["counts"]
            rows.append([a,g["dev"]["correct"],g["local_test"]["correct"],g["test"]["correct"],p(g["test"]["em"]),
                         p(g["test"]["f1"]),f"{100*(g['test']['f1']-g['local_test']['f1']):+.2f}",c["repaired"],c["regressed"],
                         f"{g['test']['mean_latency_seconds']:.2f}",g["test"]["provider_refusals"]])
        body+= [table(["条件","复跑 dev 正确","参考 test 正确","复跑 test 正确","复跑 EM","复跑 F1","F1 变化（百分点）","修复","退化","复跑秒/题","拒答"],rows),
                "<p>“修复、退化”以同一方法的参考结果为起点。下表以新服务上的 B 为起点。</p>",
                table(["复跑条件","修复","退化","净增正确题"],[
                    [a+" 相对 B",q["repaired"],q["regressed"],q["repaired"]-q["regressed"]]
                    for a in ("C","C2b","C2c") for q in [v["groups"][a]["vs_team_B"]["counts"]]]),
                "<h3>共同开发预算下的 B/C</h3>",
                table(["条件","轮次","逻辑调用","生成 tokens","test 来源","test EM","test F1"],[
                    [a,q["checkpoint"]["round"],q["checkpoint"]["cost"]["calls"],q["checkpoint"]["cost"]["generated_tokens"],
                     q["test"]["source"],p(q["test"]["metrics"]["em"]),p(q["test"]["metrics"]["f1"])] for a,q in v["matched"].items()])]
        t=v["physical"]
        body.append(f'<p>该数据集实发 {t["physical_calls"]:,} 次，请求 {t["prompt_tokens"]:,} tokens，生成 {t["generated_tokens"]:,} tokens，未成功请求 {t["failed_requests"]} 次。</p>')
        body.append('<p>服务回报的模型名为 '+html.escape("、".join(v["served_models"]))+'，服务版本标识为 '+html.escape("、".join(v["served_fingerprints"]))+'。</p>')
    if local_vllm:
        body.append("<h2>复跑设置</h2><p>固定划分、算子提示以及逻辑调用和生成预算沿用参考实验。"
                    "本地 vLLM 与参考 GGUF 使用不同推理部署，实际模型响应及技能候选可能变化。"
                    "逐题对照校验题目、参考答案和可见上下文。比较 JSON 记录了数据清单和分词器指纹是否一致。</p>")
    else:
        body+=['<h2>如何解读</h2><p>固定划分和模型调用、生成预算沿用原实验。新服务使用相同的算子提示文字，并通过团队 API 支持的 JSON Schema 请求结构化输出。两个部署使用的权重精度、修订版和服务实现可能不同，无法把差异单独归因于量化。延迟包含网络和并行条件共享服务的影响。相同冻结技能复用的测试来源记录在 JSON 中。团队 GPU 分配时间未知。</p>',
               ]
    body.append('<a href="comparison.json">完整指标与按原题 ID 的变化</a>')
    css='*{box-sizing:border-box}body{background:#f6f4ee;color:#1e3734;font:16px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;margin:0}main{max-width:1180px;margin:auto;padding:38px clamp(16px,4vw,56px) 64px}h1{font-size:clamp(30px,4vw,52px);line-height:1.18;margin:8px 0 20px}h2{margin:42px 0 9px}.eyebrow,a{color:#246858}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:.91em;background:white}th,td{padding:8px 9px;text-align:left;border-bottom:1px solid #c7d2cb;white-space:nowrap}th{background:#e1ebe2}'
    dest.mkdir(parents=True,exist_ok=True)
    (dest/"comparison.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
    (dest/"index.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>'+css+'</style><main>'+''.join(body)+'</main></html>',encoding="utf8")
    print("Verified and saved",dest/"index.html",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN)
    parser.add_argument("--destination",type=Path,default=ROOT/"results/team_qwen_original_20261130")
    parser.add_argument("--dataset",choices=DATASETS,help="Write one completed dataset's report in its own subdirectory")
    parser.add_argument("--watch",action="store_true",help="Wait for both datasets and render the final comparison")
    parser.add_argument("--local-vllm", action="store_true", help="Label and verify a local reproduction")
    args=parser.parse_args()
    datasets=(args.dataset,) if args.dataset else DATASETS
    while not all((args.run/d/"completed.json").exists() for d in datasets):
        progress(args.run)
        if not args.watch:
            break
        failed=any(f.exists() and "Traceback" in f.read_text(encoding="utf8",errors="replace")
                   for f in (args.run/"queue.err.log",args.run/"serial.err.log"))
        state=args.run/"queue_state.json"
        if failed or (state.exists() and read(state)["status"]=="failed"):
            raise SystemExit("The queue has stopped; inspect its stage logs.")
        time.sleep(45)
    else:
        report(args.run,args.destination/args.dataset if args.dataset else args.destination,datasets,local_vllm=args.local_vllm)
