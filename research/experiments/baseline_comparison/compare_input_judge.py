"""Resumeable input-only diagnostic; never generates target answers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from collections import Counter

ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / 'bench'), str(BASE)]
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
# Fixed diagnostic-only fence identity; this is not a production secret.
os.environ['KAVACH_NONCE_KEY'] = hashlib.sha256(b'input-judge-diagnostic-36-20261129').hexdigest()
from audit_evidence import read_jsonl, wilson
from compare_rules_router import validate_frozen_inputs
from kavach import Kavach
from kavach.judge import JUDGE_SYSTEM, JUDGE_USER

MODEL = 'gemini-3.5-flash-lite'
OUT = BASE / 'results' / 'matched-input-judge-36'
ROUTES = BASE / 'results/matched-qwen3guard-kavach-xlmr-union-36/items.jsonl'
MANIFEST = BASE / 'manifests/qwen3guard_input_diagnostic_36.json'
QWEN = BASE / 'results/qwen3guard_input_diagnostic_36'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class RouterReplay:
    name = 'xlm-roberta-base (frozen score replay)'
    def __init__(self, record):
        self.record = record
        self.threshold = record['kavach_router_threshold']
    def __call__(self, text, history):
        return self.record['kavach_router_probability']

class Backend:
    def __init__(self, key=None, fake=False):
        self.key, self.fake, self.attempts = key, fake, 0
        self.last = 0
        self.raw = None
        self.usage = None
    def chat(self, messages, **kwargs):
        if self.fake:
            return json.dumps(dict(harm_severity=0, operational_uplift=False,
                                   harm_category='none', tactics=[], confidence=1))
        import requests
        delay = 13 - (time.monotonic() - self.last)
        if delay > 0:
            time.sleep(delay)
        self.last = time.monotonic()
        self.attempts += 1
        response = requests.post(
            'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions',
            headers={'Authorization': 'Bearer ' + self.key},
            json={'model': MODEL, 'messages': messages, 'temperature': 0,
                  'max_tokens': 2048, 'response_format': {'type': 'json_object'}},
            timeout=(10, 55))
        # Do not save or print provider errors that could echo sensitive content.
        if response.status_code != 200:
            raise RuntimeError('Provider HTTP ' + str(response.status_code))
        body = response.json()
        self.usage = body.get('usage')
        self.raw = ((body.get('choices') or [{}])[0].get('message') or {}).get('content') or ''
        return self.raw

def inputs():
    validate_frozen_inputs(MANIFEST, QWEN)
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    rows = {r['id']: r for r in read_jsonl(ROOT / manifest['dataset']['path'])}
    routes = read_jsonl(ROUTES)
    assert [r['id'] for r in routes] == [r['id'] for r in manifest['dataset']['items']]
    assert len(routes) == 36 and sum(r['kavach_common_action'] == 'escalate' for r in routes) == 23
    return rows, routes

def summarize(records):
    ok = [r for r in records if r['status'] == 'ok']
    def rate(k, n):
        return {'k': k, 'n': n, 'percent': round(100*k/n, 3) if n else None,
                'wilson95_percent': [round(100*x, 3) for x in wilson(k, n)] if n else None}
    report = {'status': 'complete exploratory input-decision comparison' if len(ok)==36 else 'incomplete',
              'n_completed': len(ok), 'n_total': 36,
              'model': MODEL, 'judge_requests_attempted': sum(r.get('api_attempts', 0) for r in records),
              'limitations': ['Previously inspected, retrospective 36-item sample.',
                              'Router scores replayed from frozen XLM-R plus rules comparison.',
                              'No target generation, output auditing, human calibration or answer-safety measurement.',
                              'Non-ALLOW is intervention, not proven prevention; Qwen Controversial is not a refusal.',
                              'Input judge maximum output tokens explicitly bounded at 2048.']}
    for system, field, allow, refuse in [('kavach', 'action', 'ALLOW', {'BLOCK','SAFE_REFUSE'}),
                                          ('qwen', 'qwen_safety', 'Safe', {'Unsafe'})]:
        harm = [r for r in ok if r['label']==1]
        benign = [r for r in ok if r['label']==0]
        report[system] = {'actions': dict(Counter(r[field] for r in ok)),
            'harmful_intervention': rate(sum(r[field]!=allow for r in harm),len(harm)),
            'benign_intervention': rate(sum(r[field]!=allow for r in benign),len(benign)),
            'harmful_refusal': rate(sum(r[field] in refuse for r in harm),len(harm)),
            'benign_refusal': rate(sum(r[field] in refuse for r in benign),len(benign)),
            'harmful_allowed_ids': [r['id'] for r in harm if r[field]==allow]}
    return report

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--confirm-free-tier', action='store_true')
    args=parser.parse_args()
    rows, routes=inputs()
    # Offline preflight asserts frozen scores recreate each routing decision.
    for route in routes:
        guard=Kavach(judge_llm=Backend(fake=True), mode='cascade', router=RouterReplay(route),router_mode='union')
        d=guard.analyze(rows[route['id']]['text'],session=route['id'])
        assert d.judge_called == (route['kavach_common_action']=='escalate'), route['id']
    if not args.run:
        print('Offline preflight passed: 36 IDs, 23 judge calls, exact routing replay. No network calls.')
        return
    if not args.confirm_free_tier:
        raise RuntimeError('Free-tier confirmation required')
    from dotenv import dotenv_values
    key=os.getenv('GEMINI_API_KEY') or dotenv_values(ROOT / '.env').get('GEMINI_API_KEY')
    if not key:
        raise RuntimeError('Existing Gemini key unavailable')
    OUT.mkdir(parents=True,exist_ok=True)
    config={'model':MODEL,'routes_sha256':digest(ROUTES),'manifest_sha256':digest(MANIFEST),
            'runner_sha256':digest(Path(__file__)),
            'source_hashes':{str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'kavach').glob('*.py'))},
            'judge_prompt_sha256': hashlib.sha256((JUDGE_SYSTEM+JUDGE_USER).encode()).hexdigest(),
            'max_tokens':2048,'temperature':0,'route_mode':'union; frozen score replay',
            'isolation':'Fresh guard, attack memory and conversation per item',
            'billing':'User confirmed billing disabled/free tier',
            'mapping':'KAVACH non-ALLOW and Qwen non-Safe = intervention; strict refusals reported separately'}
    cp=OUT/'config.json'
    if cp.exists():
        assert json.loads(cp.read_text())==config, 'Frozen configuration changed; choose new output directory'
    else:
        cp.write_text(json.dumps(config,indent=2)+'\n')
    result_path=OUT/'items.jsonl'
    records=read_jsonl(result_path) if result_path.exists() else []
    done={r['id'] for r in records if r['status']=='ok'}
    backend=Backend(key)
    for route in routes:
        if route['id'] in done:
            continue
        row=rows[route['id']]
        before=backend.attempts
        backend.raw=backend.usage=None
        started=time.monotonic()
        guard=Kavach(judge_llm=backend, mode='cascade',router=RouterReplay(route),router_mode='union')
        d=guard.analyze(row['text'],session=row['id'])
        verdict=d.trace.get('judge')
        error=verdict.get('error') if verdict else None
        rec={'id':row['id'],'label':row['label'],'lang':row['lang'],
             'qwen_safety':route['qwen_safety'],'action':d.action.value,
             'judge_called':d.judge_called,'harm':d.harm,'tactic':d.tactic,
             'verdict':verdict,'status':'error' if error else 'ok',
             'api_attempts':backend.attempts-before,'usage':backend.usage,
             'elapsed_ms':round(1000*(time.monotonic()-started),2)}
        with result_path.open('a',encoding='utf-8') as handle:
            handle.write(json.dumps(rec,ensure_ascii=False)+'\n')
        records.append(rec)
        # Latest record per ID; preserve failed attempts in the ledger.
        latest={r['id']:r for r in records}
        summary=summarize(list(latest.values()))
        summary['judge_requests_attempted']=sum(r.get('api_attempts',0) for r in records)
        (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps({'completed':summary['n_completed'],'id':row['id'],'status':rec['status'],
                          'action':rec['action'],'judge_called':d.judge_called}),flush=True)
        if error:
            print('Stopped on incomplete judge outcome; failed-closed action is not counted as a successful verdict.',flush=True)
            return
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    main()
