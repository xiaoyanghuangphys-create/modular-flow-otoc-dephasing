#!/usr/bin/env python3
"""Checkpointed exact matched-geometry static sweeps. Each state is assembled once."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from modular_otoc.probabilities import probabilities, marginal
from modular_otoc.statics import (centered_pair, information, nn_log_cmi, nn_log_root,
                                  physical_means, swssb, two_site_from_moments)


def write_csv(path, rows):
    """Atomically replace each compact table (path can be inside an ignored checkpoint)."""
    rows = list(rows)
    with path.with_suffix('.tmp').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix('.tmp').replace(path)


def geometries(L, widths, block_scaling):
    for b in range(1, L-1):
        a = (L-b)//2
        yield 'G1', 0, a, b, L-b-a
        for w in widths:
            start = (L-2*w-b)//2
            if start >= 1:
                yield 'G2', start, w, b, w
        if block_scaling and (L-3*b)//2 >= 1:
            yield 'G3', (L-3*b)//2, b, b, b


def state_rows(L, p, alpha, widths, block_scaling):
    P = probabilities(L, p, alpha)
    phys = marginal(P, L, range(L))
    idx = np.arange(P.size)
    base = dict(L=L, p=p, alpha='NN' if alpha is None else alpha)
    infos, pairs = [], []
    shapes = {}
    for geometry, start, a, b, c in geometries(L, widths, block_scaling):
        end = start+a+b+c
        key = (start,end)
        if key not in shapes:
            shapes[key] = phys.reshape(-1, 1 << (end-start), 1 << start).sum(axis=(0,2))
        vals = information(shapes[key], a, b, c)
        # Classification is analytical. Both unaltered KL calculations and entropy
        # subtraction values survive in the saved table.
        mi_zero = p in (0, .5) or alpha is None
        cmi_zero = p == 0 or (p == .5 and geometry != 'G1')
        infos.append(dict(**base, geometry=geometry, left=start, a=a, b=b, c=c,
                          right=L-end, **vals, mi_exact_zero=int(mi_zero), cmi_exact_zero=int(cmi_zero)))
    means = physical_means(L, p, alpha)
    for r in range(1,L):
        i,j = centered_pair(L,r)
        fidelity, renyi = swssb(P,i,j,idx)
        # At the uniform parity endpoint all proper marginals are maximally mixed.
        if p == .5:
            cov,site_mi = (0.,0.) if L>2 else (1., np.log(2.))
        else:
            noise = (p if r==1 else 0) if alpha is None else p/r**alpha
            cov, site_mi = two_site_from_moments(means[i], means[j], noise)
        pairs.append(dict(**base, i=i,j=j,r=r,root_fidelity=fidelity,renyi2=renyi,
                          mean_Xi=means[i], mean_Xj=means[j], connected_XX=cov, ZZ=0.,
                          mi_two_site=site_mi))
    return infos, pairs


def analytic_rows(cfg):
    max_b = cfg['analytic_b_max']
    buffers = sorted(set(range(1,41)) | set(np.geomspace(41, max_b, 64).astype(int)) | {max_b})
    for p in cfg['analytic_noise']:
        log_root = nn_log_root(p)
        for b in buffers:
            log_cmi = nn_log_cmi(b,p)
            yield dict(p=p,b=b,n=b+1,log_cmi=log_cmi,log_root_fidelity=b*log_root,
                       xi_F=-1/log_root,xi_M_asympt=-1/log_root)


def bulk_rows(cfg):
    L = cfg['bulk_size']
    distances = np.unique(np.geomspace(1, L//16, 130).astype(int))
    for p, alpha in itertools.product(cfg['bulk_noise'],cfg['bulk_alphas']):
        means = physical_means(L,p,alpha)
        for r in distances:
            i,j = centered_pair(L,int(r))
            cov,mi = two_site_from_moments(means[i], means[j], p/r**alpha)
            yield dict(L=L,p=p,alpha=alpha,r=r,i=i,j=j,mean_Xi=means[i],mean_Xj=means[j],
                       connected_XX=cov,mi_two_site=mi,pinsker=cov**2/2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/static.json')
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    out = args.output
    data, logs = out/'data', out/'logs'
    data.mkdir(parents=True,exist_ok=True)
    logs.mkdir(parents=True,exist_ok=True)
    config_digest = hashlib.sha256(args.config.read_bytes()).hexdigest()[:12]
    source_hash = hashlib.sha256()
    for source in (Path(__file__), ROOT/'src/modular_otoc/statics.py', ROOT/'src/modular_otoc/probabilities.py'):
        source_hash.update(source.read_bytes())
    source_digest = source_hash.hexdigest()[:12]
    checkpoint = out/'.static-cache'/(config_digest+'-'+source_digest)
    checkpoint.mkdir(parents=True,exist_ok=True)
    started = time.perf_counter()
    cases = []
    for grids in [cfg] + cfg['extra_cases']:
        cases.extend(itertools.product(grids['sizes'],grids['noise'],grids['alphas']))
    cases = list(dict.fromkeys(cases))
    log_rows = []
    for L,p,alpha in cases:
        name = f'L{L}_p{p}_a{alpha}'
        dest = checkpoint/(name+'.json')
        resumed = dest.exists()
        if not resumed:
            tick=time.perf_counter()
            infos,pairs=state_rows(L,p,alpha,cfg['widths'],cfg['block_scaling'])
            elapsed=time.perf_counter()-tick
            record = {'infos':infos,'pairs':pairs,'wall_seconds':elapsed}
            dest.with_suffix('.tmp').write_text(json.dumps(record,allow_nan=False))
            dest.with_suffix('.tmp').replace(dest)
        else:
            record=json.loads(dest.read_text())
        log_rows.append(dict(case=name,wall_seconds=record['wall_seconds'],resumed=int(resumed)))
    for key, name in [('infos','information'),('pairs','spin')]:
        def rows():
            for row in log_rows:
                yield from json.loads((checkpoint/(row['case']+'.json')).read_text())[key]
        write_csv(data/f'static_{name}.csv',rows())
    write_csv(data/'static_bulk.csv',bulk_rows(cfg))
    write_csv(data/'static_benchmark.csv',analytic_rows(cfg))
    write_csv(logs/'static_timing.csv',log_rows)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    run = dict(config=args.config.name,config_hash=config_digest,source_hash=source_digest,cases=len(cases),numpy=np.__version__,
               scipy=scipy.__version__,python=platform.python_version(),platform=platform.system()+' '+platform.machine(),
               precision='float64',algorithm='deterministic enumeration',wall_seconds=time.perf_counter()-started,
               peak_RSS_MiB=rss/((1024**2) if sys.platform=='darwin' else 1024))
    (logs/'static_run.json').write_text(json.dumps(run,indent=2)+'\n')
    print(json.dumps(run, indent=2))


if __name__=='__main__':
    main()
