"""Rebuild the Markov-length experiment including held-out fits, classifications and figures."""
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
REFERENCE=ROOT/'results/markov_bound'
# All static profiles and the thresholds for acceptance precede fitting real front data.
STEPS=[
    ('fit',['--calibration-only'],False),
    ('static',['quantum'],True),('static',['classical'],True),('static',['gaussian'],True),
    ('static',['precision'],True),('diagonal',[],True),('noisy',[],True),
    ('static',['fit'],True),('static',['plot'],True),
    ('gibbs_dynamics',[],True),('ultrahot',[],True),('gibbs_contours',[],True),
    ('gibbs_edge',[],True),('envelope',[],True),('fit',[],False),
    ('front_sensitivity',[],False),('front_plot',[],False),('controls_plot',[],False),
    ('summary',[],False)
]


def hash_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda:f.read(1024**2),b''):h.update(buf)
    return h.hexdigest()


def science(out):
    return {str(p.relative_to(out)):hash_file(p) for name in ['data','figures'] for p in (out/name).iterdir()
            if p.is_file() and p.suffix in ['.csv','.gz','.npz','.pdf','.png']} | {'summary.json':hash_file(out/'summary.json')}


def run(out,smoke,check):
    out=out.resolve()
    if out==REFERENCE or REFERENCE in out.parents:raise ValueError('Choose a new or empty directory outside the reference release')
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):raise ValueError('The output directory must be new or empty')
    (out/'logs').mkdir()
    env=dict(os.environ, PYTHONPATH=str(ROOT/'src'),PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg',
             MPLCONFIGDIR=str(out/'.mpl'),XDG_CACHE_HOME=str(out/'.cache'),OPENBLAS_NUM_THREADS='1',
             VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    log=dict(smoke=smoke,python=platform.python_version(),platform=platform.system()+' '+platform.machine(),steps=[])
    try:
        for name,options,has_smoke in STEPS:
            argv=[sys.executable,str(ROOT/'scripts'/f'markov_bound_{name}.py'),*options,'--out',str(out)]
            if has_smoke and smoke:argv.append('--smoke')
            before=time.perf_counter()
            print('Running',name,*options,flush=True)
            subprocess.run(argv,cwd=ROOT,env=env,check=True)
            log['steps'].append(dict(driver=name,options=options,seconds=time.perf_counter()-before))
        subprocess.run([sys.executable,str(ROOT/'scripts/markov_bound_verify.py'),'--out',str(out)]+(['--smoke'] if smoke else []),cwd=ROOT,env=env,check=True)
        if check:
            reference=science(REFERENCE);fresh=science(out)
            log['byte_identical']={k:fresh[k]==reference[k] for k in sorted(fresh.keys()&reference.keys())}
            missing=reference.keys()-fresh.keys();extra=fresh.keys()-reference.keys()
            mismatch=[k for k,same in log['byte_identical'].items() if not same]
            if missing or extra or mismatch:
                raise ValueError(f'Comparison differences: missing={sorted(missing)}, extra={sorted(extra)}, different={mismatch}')
            print(f'All {len(reference)} scientific outputs match the release byte for byte.',flush=True)
    finally:
        (out/'logs/reproduction.json').write_text(json.dumps(log,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,type=Path);ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--check-reference',action='store_true')
    args=ap.parse_args()
    if args.smoke and args.check_reference:ap.error('Reference comparison uses the full configuration')
    run(args.out,args.smoke,args.check_reference)
