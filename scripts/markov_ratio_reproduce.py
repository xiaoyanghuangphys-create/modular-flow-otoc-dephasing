"""Regenerate the signed temperature study, fit tables, plots and verification manifest."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
RELEASE=ROOT/'results/markov_ratio'
STAGES=['clock_series','clock_check','fixed_s','static','static_long','dynamic','infinite_size','fit_columns','dynamic_anchors','dynamic_validation',
        'fit','fit_plot','compare','summary']


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def output_hashes(out):
    return {str(p.relative_to(out)):digest(p) for folder in ['data','figures'] for p in sorted((out/folder).glob('*')) if p.is_file()} | {'summary.json':digest(out/'summary.json')}


def run(out,smoke,check,resume):
    out=out.resolve()
    if out==RELEASE or RELEASE in out.parents:raise ValueError('Choose a separate output directory')
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()) and not resume:raise ValueError('Choose a new or empty output directory, or use --resume')
    (out/'logs').mkdir(exist_ok=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(ROOT/'src'),MPLBACKEND='Agg',
             MPLCONFIGDIR=str(out/'.mpl'),XDG_CACHE_HOME=str(out/'.cache'),OMP_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',MKL_NUM_THREADS='1')
    prior=out/'logs/driver.json'
    # The expensive ED stages checkpoint by state/probe. All stages are idempotent.
    steps=[]; start=time.perf_counter()
    try:
        for name in STAGES+['verify']:
            argv=[sys.executable,str(ROOT/'scripts'/('markov_ratio_'+name+'.py')),'--out',str(out)]
            if smoke:argv.append('--smoke')
            before=time.perf_counter()
            print('Running',name,flush=True)
            subprocess.run(argv,cwd=ROOT,env=env,check=True)
            steps.append({'driver':name,'seconds':time.perf_counter()-before})
        if check:
            reference=output_hashes(RELEASE);actual=output_hashes(out)
            mismatch=sorted(k for k in reference.keys()|actual.keys() if reference.get(k)!=actual.get(k))
            if mismatch:raise ValueError(f'Outputs differ: {mismatch}')
            print(f'All {len(reference)} scientific outputs matched the release byte for byte.')
    finally:
        prior.write_text(json.dumps(dict(python=platform.python_version(),smoke=smoke,seconds=time.perf_counter()-start,steps=steps),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path);p.add_argument('--smoke',action='store_true')
    p.add_argument('--check-reference',action='store_true');p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if args.check_reference and args.smoke:p.error('A reference comparison requires the production grid')
    run(args.out,args.smoke,args.check_reference,args.resume)
