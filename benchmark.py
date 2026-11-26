"""Randomized fresh-process trials; tuning and holdout use different seeds."""
import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time

import numpy as np
import psutil
from threadpoolctl import threadpool_info, threadpool_limits
from knn import search

ROOT = Path(__file__).resolve().parent


def worker(c):
    rng = np.random.default_rng(c['seed'])
    x = rng.uniform(-1, 1, (c['n'], c['d']))
    q = rng.uniform(-1, 1, (c['q'], c['d']))
    digest = hashlib.sha256(x.tobytes()+q.tobytes()).hexdigest()
    proc = psutil.Process()
    with threadpool_limits(limits=c['threads'], user_api='blas'):
        effective = threadpool_info()
        search(q, x, c['k'], c['method'], c['block'])  # identical warm-up
        wall, cpu = time.perf_counter(), time.process_time()
        ids, vals = search(q, x, c['k'], c['method'], c['block'])
        elapsed, cpu_s = time.perf_counter()-wall, time.process_time()-cpu
        # Correctness after timing; reference for all measured queries.
        with threadpool_limits(limits=1, user_api='blas'):
            ref_i, ref_v = search(q, x, c['k'], 'direct', 16)
        np.testing.assert_array_equal(ids, ref_i)
        np.testing.assert_allclose(vals, ref_v, rtol=1e-10, atol=1e-10)
    mem = proc.memory_info()
    # OS lifetime peak includes warmup AND oracle; not an isolated kernel peak.
    return {**c, 'wall_s': elapsed, 'cpu_s': cpu_s, 'qps': c['q']/elapsed,
            'rss_mib': mem.rss/2**20, 'lifetime_peak_mib': getattr(mem, 'peak_wset', 0)/2**20,
            'input_sha256': digest, 'verified': True, 'blas': effective}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker')
    p.add_argument('--quick', action='store_true')
    p.add_argument('--out', default='results')
    a = p.parse_args()
    if a.worker:
        print(json.dumps(worker(json.loads(a.worker))))
        return
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    if (out/'raw.jsonl').exists():
        raise FileExistsError('Choose a fresh --out directory to preserve existing evidence')
    from verify import verify
    (out/'verification.json').write_text(json.dumps(verify(), indent=2), encoding='utf-8')
    env = dict(platform=platform.platform(), processor=platform.processor(), python=sys.version,
               numpy=np.__version__, cpu_physical=psutil.cpu_count(False), cpu_logical=psutil.cpu_count(),
               memory_gib=psutil.virtual_memory().total/2**30, blas=threadpool_info(),
               timestamp_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               affinity=psutil.Process().cpu_affinity() if hasattr(psutil.Process(), 'cpu_affinity') else None,
               seed_tuning=100, seed_holdout=200, mode='quick' if a.quick else 'full',
               packages={name: version(name) for name in ['numpy','threadpoolctl','psutil','matplotlib','reportlab']})
    (out/'environment.json').write_text(json.dumps(env, indent=2), encoding='utf-8')
    rows = []
    def run(c):
        r = subprocess.run([sys.executable, str(ROOT/'benchmark.py'), '--worker', json.dumps(c)], capture_output=True, text=True, check=True)
        row = json.loads(r.stdout)
        rows.append(row)
        with (out/'raw.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row)+'\n')
        print(c['phase'],c['label'],c['n'],round(row['wall_s']*1000,2),'ms',flush=True)
        return row
    # Never mix repeated runs into the same raw file.
    if (out/'raw.jsonl').exists():
        raise FileExistsError('Choose a fresh --out directory to preserve existing evidence')
    base = dict(n=2048 if a.quick else 4096, q=64 if a.quick else 128, d=64 if a.quick else 128, k=10)
    candidates = [dict(method='blocked',block=b,threads=t,label=f'b{b}_t{t}',phase='tune',repeat=r,seed=100,**base)
                  for b in [16,64,128] for t in [1,2,4,8] if t <= (psutil.cpu_count() or 1)
                  for r in range(2 if a.quick else 3)]
    random.Random(11).shuffle(candidates)
    for c in candidates:
        run(c)
    labels = sorted(set(r['label'] for r in rows))
    best = min(labels, key=lambda l: statistics.median(r['wall_s'] for r in rows if r['label']==l))
    winner = next(r for r in rows if r['label']==best)
    (out/'selected.json').write_text(json.dumps({k:winner[k] for k in ['block','threads','label']},indent=2),encoding='utf-8')
    trials = []
    for n in ([2048] if a.quick else [2048,8192]):
        stages = [('direct','direct',64,1), ('gram','gram',64,1),
                  ('partial','partial',64,1), ('blocked_1t','blocked',winner['block'],1),
                  ('tuned','blocked',winner['block'],winner['threads'])]
        for label, method, block, threads in stages:
            for rep in range(3 if a.quick else 7):
                trials.append(dict(base,n=n,label=label,method=method,block=block,threads=threads,
                                   phase='holdout',repeat=rep,seed=200))
    random.Random(22).shuffle(trials)
    for c in trials:
        run(c)
    summary=[]
    for n in sorted(set(r['n'] for r in rows if r['phase']=='holdout')):
        baseline=statistics.median(r['wall_s'] for r in rows if r['n']==n and r['label']=='direct' and r['phase']=='holdout')
        for label in ['direct','gram','partial','blocked_1t','tuned']:
            group=[r for r in rows if r['n']==n and r['label']==label and r['phase']=='holdout']
            vals=[r['wall_s'] for r in group]
            med=statistics.median(vals)
            boot=np.random.default_rng(42).choice(vals,size=(5000,len(vals)),replace=True)
            lo,hi=np.percentile(np.median(boot,axis=1),[2.5,97.5])
            summary.append(dict(n=n,label=label,median_ms=med*1000,min_ms=min(vals)*1000,max_ms=max(vals)*1000,
                                ci95_low_ms=lo*1000,ci95_high_ms=hi*1000,speedup=baseline/med,
                                qps=base['q']/med,repeats=len(vals),threads=group[0]['threads'],block=group[0]['block']))
    with (out/'summary.csv').open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    print('All measured outputs verified. Results:',out)


if __name__ == '__main__':
    main()
