"""Time eight fixed HotpotQA dev requests against their recorded pre-switch observations."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
from statistics import median
import sys
import time
import urllib.error
import urllib.request

from dotenv import load_dotenv
from report_full import table
from run_full import DEFAULT_OUT, ROOT, read, write

CONFIG = ROOT / 'api/configs/qwen5090.json'
RESULT = ROOT / 'results/qwen5090_pilot'
sys.path.insert(0, str(ROOT / 'Baseline'))
from baseline.evaluation import score
from baseline.budget import TokenCounter


def cases(config):
    folder = DEFAULT_OUT / 'hotpotqa/B'
    observations = read(folder / 'final_dev_outputs.json')
    with (folder / 'calls.jsonl').open(encoding='utf8') as stream:
        calls = {c['call_id']: c for c in map(json.loads, stream)}
    ordered = sorted(observations, key=lambda r: (r['attempts'][-1]['usage']['prompt_tokens'], r['id']))
    for i in range(8):
        row = ordered[round(i * (len(ordered) - 1) / 7)]
        record = calls[row['attempts'][-1]['usage']['call_id']]
        assert record['phase'] == 'dev' and record['raw_response']['choices'][0]['message']['content'] == row['raw_response']
        event = record['accounting']
        request = dict(record['request'], model=config['model'], stream=False)
        # The public gateway rejects the vLLM-specific thinking-mode override.
        request.pop('chat_template_kwargs', None)
        if event['prompt_tokens'] + request['max_tokens'] + 512 > config['context_window']:
            raise ValueError('Case exceeds conservative 8192-token preflight: ' + row['id'])
        yield row, request, event


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def request_json(url, key, payload=None):
    headers = {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'}
    body = json.dumps(payload).encode('utf8') if payload is not None else None
    req = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.build_opener(NoRedirect()).open(req, timeout=300) as res:
        return json.load(res)


def render(group, path):
    rows, completed = [], []
    for item in group:
        old, new = item['before'], item.get('after')
        values = [item['id'], item['question'], old['input'], old['output'], f"{old['seconds']:.2f}"]
        if new:
            completed.append(item)
            values += [new['output'], f"{new['seconds']:.2f}", f"{old['seconds']/new['seconds']:.2f}×",
                       f"{old['em']:.0f} → {new['em']:.0f}",f"{old['f1']:.2f} → {new['f1']:.2f}", old['answer'], new['answer']]
        else:
            values += ['—', '待测', '—', f"{old['em']:.0f} → —", f"{old['f1']:.2f} → —", old['answer'], '待测']
        rows.append(values)
    blurb = f"旧端点 8 题耗时合计 {sum(i['before']['seconds'] for i in group):.1f} 秒。RTX 5090 已完成 {len(completed)}/8。"
    if completed:
        before, after = [[i[k] for i in completed] for k in ('before','after')]
        totals = [sum(r['seconds'] for r in items) for items in (before,after)]
        rates = [sum(r['visible_output'] for r in items)/t for items,t in zip((before,after), totals)]
        faster = sum(a['seconds'] < b['seconds'] for b,a in zip(before,after))
        repaired = sum(b['em'] == 0 and a['em'] == 1 for b,a in zip(before,after))
        regressed = sum(b['em'] == 1 and a['em'] == 0 for b,a in zip(before,after))
        blurb += (f" 同题总耗时 {totals[0]:.1f} → {totals[1]:.1f} 秒，耗时比 {totals[0]/totals[1]:.2f}×。"
                  f" 单题中位数 {median(r['seconds'] for r in before):.1f} → {median(r['seconds'] for r in after):.1f} 秒。"
                  f" 同一分词器估算的可见输出速度 {rates[0]:.1f} → {rates[1]:.1f} tokens/s。"
                  f" {len(after)} 题中有 {faster} 题更快。EM 答对数 {sum(r['em'] for r in before):.0f} → {sum(r['em'] for r in after):.0f}，"
                  f"修复 {repaired} 题，退化 {regressed} 题。"
                  f" 平均 F1 {sum(r['f1'] for r in before)/len(before):.3f} → {sum(r['f1'] for r in after)/len(after):.3f}。")
    heads = ['题目 ID','问题','旧输入 tokens','旧输出 tokens','旧耗时 s','新输出 tokens','新耗时 s','耗时比','EM','F1','旧答案','新答案']
    body = '<h1>RTX 5090 切换前后测速</h1><p>'+html.escape(blurb)+'</p><p>从旧 B 最终技能的 150 道 HotpotQA dev 题按输入长度等距抽取八题，覆盖最短至最长。旧服务采用历史实测，新服务以相同提示、种子和输出上限串行调用，使用非流式 HTTPS。耗时包含网络、队列和推理，输出速度用生成 tokens 除以总耗时。两端答案长度可能不同。</p>'+table(heads,rows)
    body += '<p>旧服务显式关闭 thinking。新网关拒绝 chat_template_kwargs，测速沿用新服务默认推理模式。新服务未回报 usage 时，输出 tokens 取本地 Qwen 分词器的可见响应长度；两端输出速度都用同一分词器重算。耗时为实测。</p>'
    style='body{max-width:1360px;margin:40px auto;padding:0 24px;font:16px/1.6 system-ui;color:#203a37}th,td{padding:8px;text-align:left;border-bottom:1px solid #ccd6d4}th{background:#edf2ed}.scroll{overflow:auto}table{border-collapse:collapse}td:nth-child(2){min-width:230px}'
    (path/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RTX 5090 切换测速</title><style>'+style+'</style>'+body+'</html>',encoding='utf8')


def run(args):
    cfg = read(CONFIG)
    load_dotenv(ROOT/'.env', interpolate=False)
    address_env = cfg.pop('base_url_env')
    cfg['base_url'] = os.getenv(address_env, '').strip().rstrip('/')
    if not cfg['base_url'].startswith('https://'):
        raise SystemExit(f'Set {address_env} to the current HTTPS endpoint including /v1.')
    key = args.key_file.read_text(encoding='utf-8-sig').strip() if args.key_file else os.getenv(cfg['api_key_env'],'').strip()
    group, requests = [], []
    counter = TokenCounter(ROOT/'api/runtime/tokenizer')
    RESULT.mkdir(parents=True, exist_ok=True)
    for row, payload, event in cases(cfg):
        identity = hashlib.sha256(json.dumps([cfg,payload,event['call_id']],sort_keys=True).encode()).hexdigest()
        file = RESULT / (identity + '.json')
        old = dict(input=event['prompt_tokens'], output=event['generated_tokens'], seconds=event['wall_seconds'],
                   visible_output=counter.count(row['raw_response']),
                   em=row['em'], f1=row['f1'], answer=row['predicted_answer'])
        item = dict(id=row['id'], question=row['question'], before=old)
        if file.exists():
            item['after'] = read(file)
        group.append(item)
        requests.append((payload,row['gold_answers'],file))
    render(group,RESULT)
    if args.prepare_only:
        print('Prepared eight paired requests.', RESULT/'index.html')
        return
    if not key:
        raise SystemExit(f"Missing {cfg['api_key_env']}. Set it in the repository .env or pass --key-file PATH.")
    models = request_json(cfg['base_url']+'/models',key)
    if cfg['model'] not in [m['id'] for m in models['data']]:
        raise ValueError('The configured model is not served at this URL')
    for item,(payload,gold,file) in zip(group, requests):
        if 'after' in item:
            continue
        start = time.perf_counter()
        data = request_json(cfg['base_url']+'/chat/completions', key, payload)
        seconds = time.perf_counter()-start
        if data.get('model') not in (cfg['model'], cfg['model']+'@main'):
            raise ValueError('Returned model differs from the pilot configuration')
        choice = data['choices'][0]
        out = choice['message']['content']
        metrics = score(out,gold,'hotpotqa')
        usage = data.get('usage') or {}
        visible = counter.count(out)
        item['after'] = dict(seconds=seconds, input=usage.get('prompt_tokens'), output=usage.get('completion_tokens',visible),
                             visible_output=visible,usage_reported=bool(usage),
                             em=metrics['em'], f1=metrics['f1'],answer=metrics['predicted_answer'],
                             model=data['model'],finish_reason=choice.get('finish_reason'))
        write(file,item['after'])
        render(group,RESULT)
        print(item['id'],round(seconds,2),'seconds',flush=True)
    print(RESULT/'index.html')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--key-file',type=Path)
    parser.add_argument('--prepare-only',action='store_true')
    try:
        run(parser.parse_args())
    except urllib.error.HTTPError as exc:
        raise SystemExit(f'RTX 5090 endpoint returned HTTP {exc.code}.') from None
