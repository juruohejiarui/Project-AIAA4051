"""Audit the fixed SearchQA development comparison and render a portable HTML report."""
import argparse
from datetime import datetime
from pathlib import Path
import sys

from run import DATA, HERE, REFERENCE, ROOT, RUN, verify_controls
from baseline.analysis import compare
from baseline.budget import TokenCounter
from baseline.feedback import BaselineFeedback, selected_failures
from baseline.io import digest, read_json, read_jsonl, write_json
sys.path.append(str(ROOT/"api"))
from part3_analysis import checkpoint_data, checked_rows, choose_checkpoint
from render import render

ARMS = ("B", "C2c", "D")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit_sampling(run, reference, config):
    training = {r["id"]:r for r in read_json(DATA/"train.json")}
    counter = TokenCounter(config["model"]["tokenizer_path"])
    sent = {msg["content"] for event in read_jsonl(run/"calls.jsonl") if event["phase"]=="optimize"
            for msg in event["request"]["messages"] if msg["role"]=="user"}
    audit = []
    for h in read_json(run/"history.json"):
        gen = h["generation"]
        batch = read_json(run/"train_batches"/f"{gen}.json")
        require(all(batch == read_json(reference/a/"train_batches"/f"{gen}.json") for a in ("B","C2c")), "Different training batch")
        ids,seed = batch["ids"],batch["seed"]
        parents = [p["id"] for p in h["parent_population"]]
        folders = {p:run/"evaluations"/f"g{gen}"/p/"train" for p in parents}
        rows = {p:read_jsonl(f/"outputs.jsonl") for p,f in folders.items()}
        require(len(parents)==2 and all([r["id"] for r in rs] == ids for rs in rows.values()), "Unpaired batch")
        for rs in rows.values():
            require(all(r["split"]=="train" and r["condition"]=="D" and r["round"]==gen
                        and not r["error"] and not r["cached"] for r in rs), "Observation origin")
        for op in h["operator_records"]:
            pid, = op["parent_ids"]
            sibling, = set(parents)-{pid}
            own = rows[pid]
            eligible = [a for a,b in zip(own,rows[sibling]) if a["em"]==0 and not a["provider_refusal"]
                        and b["em"]==1 and not b["provider_refusal"] and a["visible_context_hash"]==b["visible_context_hash"]]
            f = read_json(folders[pid]/"feedback.json")
            assigned = f["selected_failure_ids"]
            k = config["failure_k"]
            normal = [r["id"] for r in selected_failures(own,k,seed)]
            expected_priority = [r["id"] for r in selected_failures(eligible,min(2,k),seed)]
            rest = [r for r in own if r["id"] not in expected_priority]
            expected = set(expected_priority) | {r["id"] for r in selected_failures(rest,k-len(expected_priority),seed)}
            require(normal==f["random_B_ids"] and f["priority_ids"]==expected_priority and
                    f["eligible_ids"]==[r["id"] for r in eligible] and set(assigned)==expected and len(assigned)==len(expected),
                    "Selection differs from the registered rule")
            # Independently replay B's formatter on the same chosen examples.
            pool = own if set(assigned)==set(normal) else [r for r in own if r["id"] in expected]
            text, plain = BaselineFeedback().build(pool,[training[key] for key in ids],folders[pid],seed,config,counter)
            require(text==f["actual_feedback"] and assigned==plain["selected_failure_ids"], "B feedback text drift")
            requests = read_json(run/"operators"/(op["child_id"]+".json"))["attempts"]
            for attempt in requests:
                if attempt["status"] == "ok":
                    # The pinned operator strips leading/trailing whitespace at the prompt boundary.
                    block = "## Reflection Context\n"+text.strip()+"\n\n"
                    require(block in attempt["prompt"] if assigned else not text, "Mutation feedback mismatch")
                    require(attempt["prompt"] in sent, "Operator prompt missing from wire request log")
            eligible_ids=set(f["eligible_ids"])
            example = next(({"id":a["id"],"question":a["question"],"parent_answer":a["predicted_answer"],
                             "sibling_answer":b["predicted_answer"],"gold":a["gold_answers"]}
                            for a,b in zip(own,rows[sibling]) if a["id"] in expected_priority and a["id"] not in normal),None)
            audit.append({"round":gen,"child":op["child_id"],"parent":pid,"assigned":assigned,"priority":expected_priority,
                          "eligible":sorted(eligible_ids),"default":normal,"default_hits":len(eligible_ids.intersection(normal)),
                          "actual_hits":len(eligible_ids.intersection(assigned)),"feedback_hash":digest(text),
                          "same_set":set(assigned)==set(normal),"extra_example":example})
    require(len(audit)==6,"Expected two mutation slots per generation")
    return audit


def compile_report(output,reference):
    config,signature,pop = verify_controls(reference)
    policy = read_json(output/"policy.json")
    require(all(policy[k]==v for k,v in signature.items()) and policy["shared_population"]==pop and
            all(digest((HERE/n).read_text(encoding="utf8"))==v for n,v in policy["files"].items()),"Policy verification")
    dev_ids = policy["splits"]["dev"]
    require(dev_ids==read_json(DATA/"dev_ids.json") and len(dev_ids)==len(set(dev_ids))==30,"Fixed development IDs")
    dirs = {"D":output/"D", "B":reference/"B", "C2c":reference/"C2c"}
    rows, stats, points, candidates = {}, {}, {}, []
    for a in ARMS:
        p = dirs[a]
        summary = read_json(p/"summary.json")
        require(all(summary[k]==v for k,v in signature.items()) and read_json(p/"config.json")==config,
                "Incompatible configuration, data, tokenizer or model")
        require(summary["status"]=="completed" and summary["completed_rounds"]==3 and
                read_json(p/"shared_initialization.json")["population_hash"]==pop,"Incomplete or incompatible run")
        rr = read_json(p/"final_dev_outputs.json")
        require([r["id"] for r in rr]==dev_ids and all(r["split"]=="dev" for r in rr),"Unexpected dev population")
        metrics = checked_rows(rr,"searchqa")
        require(metrics==summary["dev"] and all(r["skill_hash"]==digest(summary["best"]["content"]) for r in rr),
                "Final score or selected skill mismatch")
        rows[a]=rr
        ledger = read_jsonl(p/"ledger.jsonl")
        require(all(e["phase"]!="test" for e in ledger),"Test calls in development run")
        cost = summary["cost"]
        require(all(cost[k]==sum(e.get(k,0) for e in ledger) for k in cost) and
                cost["calls"]<=config["budget"]["max_calls"] and cost["generated_tokens"]<=config["budget"]["max_generated_tokens"],
                "Budget accounting mismatch")
        stats[a]={"metrics":metrics,"cost":cost,"best":summary["best"]["id"],"skill_hash":digest(summary["best"]["content"]),
                  "error_requests":sum(e["status"]!="ok" for e in ledger if e.get("physical_calls"))}
        timeline,records,byid=checkpoint_data(p,reference/"shared_init")
        points[a]=timeline
        if a=="D":
            for h in read_json(p/"history.json"):
                for op in h["operator_records"]:
                    child=op["child_id"]; parent,=op["parent_ids"]
                    c={"child":child,"parent":parent,"round":h["generation"],"operator":op["operator"],
                       "accepted":op["accepted"],"survived":child in h["survivor_ids"],"attempts":len(op["attempts"])}
                    if c["accepted"]:
                        diff=compare(byid[parent],byid[child])
                        c.update(repaired=diff["counts"]["repaired"],regressed=diff["counts"]["regressed"],
                                 correct=sum(int(r["em"]) for r in byid[child]))
                    candidates.append(c)
    comp={}
    for a in ("B","C2c"):
        cmp=compare(rows[a],rows["D"])
        comp[a]={k:v for k,v in cmp.items() if k!="transitions"}
        comp[a]["em_difference_D_minus_reference"]=comp[a].pop("em_difference_C_minus_B")
    paired=[]
    for i,e in enumerate(rows["D"]):
        require(all(rows[a][i]["question"]==e["question"] for a in ARMS),"Question mismatch")
        paired.append({"id":e["id"],"question":e["question"],"gold":e["gold_answers"],
                       "arms":{a:{k:rows[a][i][k] for k in ("predicted_answer","em","f1")} for a in ARMS}})
    cap_calls=min(s["cost"]["calls"] for s in stats.values())
    cap_tokens=min(s["cost"]["generated_tokens"] for s in stats.values())
    matched={a:choose_checkpoint(t,cap_calls,cap_tokens) for a,t in points.items()}
    session=(output/"gpu_session.txt")
    gpu=None
    if session.is_file():
        name=session.read_text(encoding="utf-8-sig").strip()
        span=[e for e in read_jsonl(Path(config["gpu_ledger_path"])) if e["session"]==name]
        if [e["action"] for e in span]==["start","stop"]:
            seconds=(datetime.fromisoformat(span[1]["utc"])-datetime.fromisoformat(span[0]["utc"])).total_seconds()
            gpu={"session":name,"gpu_hours":seconds*span[0]["gpu_count"]/3600}
    return {"dataset":"SearchQA","splits":{"train":len(policy["splits"]["train"]),"dev":len(dev_ids),"test_evaluated":0},
            "policy":policy,"model":config["model"]["id"],"budget":config["budget"],"stats":stats,"paired_dev":comp,
            "rows":paired,"timeline":points,"candidates":candidates,"sampling":audit_sampling(dirs["D"],reference,config),
            "common_caps":{"calls":cap_calls,"generated_tokens":cap_tokens},"matched":matched,"gpu":gpu}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=RUN)
    parser.add_argument("--reference",type=Path,default=REFERENCE)
    parser.add_argument("--report-dir",type=Path,default=HERE/"results/searchqa_dev")
    args=parser.parse_args()
    data=compile_report(args.output,args.reference)
    destination=args.report_dir.resolve()
    write_json(destination/"comparison.json",data)
    render(data,destination/"index.html")
    print("Verified 30 paired development questions, three rounds, original B feedback and zero test calls.")
