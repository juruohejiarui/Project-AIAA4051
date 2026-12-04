"""Transport for the remaining QA observations after the explicitly recorded deployment change."""
import os
import http.client
import urllib.error
from email.utils import parsedate_to_datetime
import time
import uuid
from urllib.parse import urlsplit
from dotenv import dotenv_values

from pilot_5090 import request_json, ROOT


def endpoint(profile):
    current=dotenv_values(ROOT/'.env',interpolate=False).get('QWEN_5090_BASE_URL') or profile['base_url']
    url=urlsplit(current)
    if url.scheme!='https' or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("Invalid HTTPS deployment URL")
    return current.rstrip('/')


def wire_request(model, messages, maximum, temperature, top_p, seed):
    return dict(model=model, messages=messages, max_tokens=maximum, temperature=temperature,
                top_p=top_p, seed=seed, stream=False)


def ready(profile):
    key = os.environ[profile['api_key_env']]
    delay = 5
    while True:
        try:
            models = request_json(endpoint(profile)+'/models',key)
            break
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 425, 429) and exc.code < 500:
                raise
        except (OSError,http.client.HTTPException):
            pass
        print(f'5090 gateway temporarily unavailable; checking /models again in {delay}s',flush=True)
        time.sleep(delay)
        delay=min(60,delay*2)
    if profile['model'] not in [m['id'] for m in models['data']]:
        raise RuntimeError('Expected 5090 model missing')


def chat(profile, client, system, user, *, maximum, stage, seed, temperature, phase):
    from baseline.client import ModelError
    from baseline.io import append_jsonl, digest
    if stage != 'qa' or phase not in ('dev','test'):
        raise ValueError('5090 continuation is limited to the remaining dev/test QA')
    payload = wire_request(profile['model'],[{'role':'system','content':system},{'role':'user','content':user}],
                           maximum,temperature,client.config['top_p'],seed)
    prompt = client.counter.count(system) + client.counter.count(user)
    if prompt + maximum + client.config['model']['context_safety_tokens'] > profile['context_window']:
        raise ValueError('Frozen QA exceeds 5090 context')
    delay = getattr(client,'_retry_not_before',0.0)-time.monotonic()
    if delay>0:
        time.sleep(delay)
    client.budget.preflight(maximum)
    cid = uuid.uuid4().hex
    event = dict(call_id=cid,stage=stage,phase=phase,calls=1,physical_calls=1,shared=False,
                 deployment='rtx5090',prompt_tokens=prompt,generated_tokens=maximum,reasoning_tokens=0,
                 status='error',usage_status='reserved_conservative')
    record = dict(call_id=cid, stage=stage, phase=phase, backend='api',demo=False, deployment='rtx5090',
                  request=payload,prompt_hash=digest([system,user]),raw_response=None)
    start = time.monotonic()
    try:
        base_url=endpoint(profile)
        record['serving_url']=base_url
        raw = request_json(base_url+'/chat/completions',os.environ[profile['api_key_env']],payload)
        record['raw_response'] = raw
        if raw.get('model') not in (profile['model'],profile['model']+'@main'):
            raise ValueError('Unexpected served model')
        choice = raw['choices'][0]
        answer = choice['message']['content']
        reported = raw.get('usage') or {}
        output = reported.get('completion_tokens', client.counter.count(answer))
        if not isinstance(output,int) or not 0 <= output <= maximum:
            raise ValueError('Completion exceeds generation cap')
        source = 'server_reported' if 'completion_tokens' in reported else 'local_tokenizer_visible_output'
        usage = dict(reported,prompt_tokens=reported.get('prompt_tokens',prompt),completion_tokens=output,
                     deployment='rtx5090',usage_status=source)
        if base_url!=profile['base_url']:
            usage['serving_url']=base_url
        event.update(prompt_tokens=usage['prompt_tokens'],generated_tokens=output,status='ok',usage_status=source,
                     reasoning_tokens=(reported.get('completion_tokens_details') or {}).get('reasoning_tokens') or 0)
        record.update(effective_usage=usage,finish_reason=choice.get('finish_reason'))
        return answer,dict(usage,call_id=cid,finish_reason=record['finish_reason'])
    except Exception as exc:
        if isinstance(exc,urllib.error.HTTPError) and exc.code==429:
            retry=(exc.headers or {}).get('Retry-After','')
            try:
                delay=float(retry)
            except ValueError:
                try:
                    delay=parsedate_to_datetime(retry).timestamp()-time.time()
                except (TypeError,ValueError,OverflowError):
                    delay=15
            client._retry_not_before=time.monotonic()+max(1,delay)
        record['error']=f'{type(exc).__name__}: {exc}'
        raise ModelError(record['error']) from None
    finally:
        event['wall_seconds']=time.monotonic()-start
        record['accounting']=event
        append_jsonl(client.log_path,record)
        client.budget.finish(event,maximum)
