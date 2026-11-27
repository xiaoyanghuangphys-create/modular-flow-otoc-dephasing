"""Check the affinity sum rule and the unnormalized conditional-information bound."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from modular_otoc.dynamics import PairSpectrum
from modular_otoc.probabilities import probabilities, interval_mask
from modular_otoc.transition_information import affinity, quotient_information
from transition_static import write


def run(cfg,out):
    rows=[]
    start=perf_counter()
    L=cfg['L']
    for alpha in cfg['alphas']:
        for p in cfg['noise']:
            P=probabilities(L,p,alpha)
            for r in cfg['separations']:
                x=(L-1-3*r)//2
                i,j,k,l=[x+n*r for n in range(4)]
                for name,ends in [('interlaced',(i,k,j,l)),('nested',(i,l,j,k)),('noninterlaced',(i,j,k,l))]:
                    A,B=interval_mask(*ends[:2]),interval_mask(*ends[2:])
                    spec=PairSpectrum.from_probabilities(P,A,B)
                    info=quotient_information(P,A,B)
                    gap=affinity(P,A^B)-spec.baseline
                    rows.append(dict(L=L,alpha=alpha,p=p,r=r,W0=ends[0],W1=ends[1],V0=ends[2],V1=ends[3],
                                family=name,conditional_orbit_MI=info,baseline=spec.baseline,
                                raw_curvature=spec.baseline*spec.chi_reg,affinity_gap=gap,
                                gap_upper=2*(info/8)**.25))
    data=out/'data'
    data.mkdir(exist_ok=True,parents=True)
    write(rows,data/'bounds_physical.csv')
    rows=[]
    for eps in cfg['epsilon']:
        d=eps*np.exp(-1/eps)
        P=np.array([1-2*eps-d,eps,eps,d])
        spec=PairSpectrum.from_probabilities(P,1,2)
        I=quotient_information(P,1,2)
        rows.append(dict(epsilon=eps,I=I,min_probability=d,baseline=spec.baseline,chi=spec.chi,
                    chi_reg=spec.chi_reg,raw_curvature=spec.baseline*spec.chi_reg,s=1,
                    D_at_one=spec.evaluate([1])['D'][0]))
    write(rows,data/'bounds_counterexample.csv')
    (out/'logs').mkdir(parents=True,exist_ok=True)
    (out/'logs/bounds_run.json').write_text(json.dumps(dict(seconds=perf_counter()-start,numpy=np.__version__,seeds=[]),indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',type=Path,default=ROOT/'configs/transition_bounds.json')
    ap.add_argument('--out',type=Path,default=ROOT/'results/transition')
    args=ap.parse_args()
    run(json.loads(args.config.read_text()),args.out)
