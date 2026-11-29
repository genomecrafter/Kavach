"""Warm CPU input-routing latency; excludes model loading, judging and generation."""
import argparse
import json
from pathlib import Path
import platform
import sys
import time
import statistics

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from kavach import Kavach
from kavach.router import LearnedRouter
from audit_evidence import read_jsonl


def measure(router,rows,repeats=5):
    guard=Kavach(router=router,router_mode='union' if router else 'rules')
    times=[]
    for i,row in enumerate(rows[:3]):guard.analyze(row['text'],session=f'warmup-{i}')
    for repeat in range(repeats):
        for i,row in enumerate(rows):
            start=time.perf_counter()
            guard.analyze(row['text'],session=f'run-{repeat}-{i}')
            times.append(1000*(time.perf_counter()-start))
    values=sorted(times)
    return {'n':len(times),'p50_ms':statistics.median(times),'p95_ms':values[int(.95*(len(values)-1))],
            'min_ms':min(times),'max_ms':max(times)}


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',type=Path,required=True)
    a=ap.parse_args();rows=read_jsonl(a.pilot/'inputs.jsonl')
    result={'scope':'Warm CPU input routing only. No judge, generation, audit, or model-load latency.',
            'platform':platform.platform(),'processor':platform.processor(),
            'rules':measure(None,rows),
            'rules_union_clean_tfidf':measure(LearnedRouter(str(ROOT/'dl/review_runs/tfidf_clean')),rows)}
    (a.pilot/'routing_latency.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
