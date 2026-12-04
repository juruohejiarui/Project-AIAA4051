"""Compare end-to-end test throughput on fixed development prompts outside the run ledger."""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from math import ceil
from statistics import median

from dotenv import load_dotenv
from pilot_5090 import CONFIG, ROOT, cases, request_json, score
from run_full import DEFAULT_OUT, read, write


def run():
    load_dotenv(ROOT / '.env', interpolate=False)
    profile = read(CONFIG)
    profile['base_url'] = os.environ[profile.pop('base_url_env')].rstrip('/')
    key = os.environ[profile['api_key_env']]
    inputs = list(cases(profile))
    out = ROOT / 'api/runs' / ('concurrency-5090-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True)
    write(out/'design.json',dict(cases=[r['id'] for r,_,_ in inputs],levels=[1,2,4],
         min_median_speedup=1.10,min_each_speedup=1.05,rounds=3,
         criteria='zero errors, same per-item EM and F1 as serial, threshold achieved in every round; prefer smallest within 5% of fastest stable'))
    print(out,flush=True)

    def query(idx):
        row,payload,_=inputs[idx]
        at=time.perf_counter()
        try:
            raw=request_json(profile['base_url']+'/chat/completions',key,payload)
            assert raw['model'] in (profile['model'],profile['model']+'@main')
            choice=raw['choices'][0]
            text=choice['message']['content']; result=score(text,row['gold_answers'],'hotpotqa')
            return dict(id=row['id'],seconds=time.perf_counter()-at,em=result['em'],f1=result['f1'],
                        answer=result['predicted_answer'],characters=len(text),finish_reason=choice.get('finish_reason'))
        except Exception as exc:
            return dict(id=row['id'],seconds=time.perf_counter()-at,error=str(exc).replace(key,'[redacted]'))
    warm=query(0)
    if 'error' in warm:
        raise RuntimeError(warm['error'])
    batches=[]
    def batch(round_no,level):
        order=list(range(8))
        order=order[round_no:]+order[:round_no]
        at=time.perf_counter()
        with ThreadPoolExecutor(max_workers=level) as pool:
            rows=list(pool.map(query,order))
        record=dict(round=round_no,level=level,wall=time.perf_counter()-at,rows=rows)
        batches.append(record);write(out/'measurements.json',batches)
        print(round_no,level,round(record['wall'],2),'errors',sum('error' in r for r in rows),flush=True)

    def stats(level):
        selected=[b for b in batches if b['level']==level]
        ratios=[];errors=0;disagree=0;lat=[]
        for b in selected:
            baseline=next(c for c in batches if c['round']==b['round'] and c['level']==1)
            if all('error' not in r for r in [*baseline['rows'],*b['rows']]):
                ratios.append(baseline['wall']/b['wall'])
            refs={r['id']:r for r in baseline['rows']}
            for row in b['rows']:
                ref=refs[row['id']]
                if 'error' in row or 'error' in ref:
                    errors+=1
                else:
                    disagree+=int((row['em'],row['f1'])!=(ref['em'],ref['f1']))
                    lat.append(row['seconds'])
        gain=median(ratios) if ratios else None
        observed=[r for b in selected for r in b['rows']]
        return dict(speedups=ratios,median_gain=gain,errors=errors,score_changes=disagree,
                    attempted=len(observed),successful=sum('error' not in r for r in observed),
                    http_429=sum('429' in r.get('error','') for r in observed),
                    median_batch_seconds=median(b['wall'] for b in selected),p95_seconds=sorted(lat)[ceil(.95*len(lat))-1] if lat else None,
                    stable=bool(ratios) and not errors and not disagree and min(ratios)>=1.05 and gain>=1.10)
    for i, levels in enumerate(((1,2,4),(4,2,1),(2,1,4))):
        for level in levels:
            batch(i,level)
    levels=[1,2,4]
    if stats(4)['stable'] and stats(4)['median_gain']>=1.05*(stats(2)['median_gain'] or 1):
        # Each new 8-way measurement has its own contemporaneous serial control.
        for i,pair in enumerate(((8,1),(1,8),(8,1)),3):
            for level in pair: batch(i,level)
        levels.append(8)
    metrics={level:stats(level) for level in levels}
    valid=[1]+[level for level in levels[1:] if metrics[level]['stable']]
    best=max((metrics[level]['median_gain'] or 1) for level in valid)
    chosen=min(level for level in valid if (metrics[level]['median_gain'] or 1)>=best/1.05)
    result=dict(chosen=chosen,metrics=metrics,measured_at=datetime.now(timezone.utc).isoformat(),directory=str(out))
    write(out/'result.json',result)
    write(DEFAULT_OUT/'concurrency_benchmark.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    run()
