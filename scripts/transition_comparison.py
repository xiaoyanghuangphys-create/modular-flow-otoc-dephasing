"""Locate unscaled static size crossings, then compare three endpoint pairings on a fixed grid."""
import argparse
import csv
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from modular_otoc.probabilities import interval_mask, probabilities
from modular_otoc.dynamics import PairSpectrum
from modular_otoc.statics import swssb
from modular_otoc.transition_information import affinity
from transition_static import write


def sizes(cfg):
    rows=[]
    for a,noise in cfg["static_noise"].items():
        for p in noise:
            for L in cfg["sizes"]:
                P=probabilities(L,p,float(a))
                r=L//2
                i=(L-1-r)//2
                f,c=swssb(P,i,i+r)
                rows.append(dict(L=L,p=p,alpha=a,i=i,j=i+r,r=r,root=f,renyi2=c))
    return rows


def static_brackets(rows,cfg):
    br=[]
    for a,noise in cfg["static_noise"].items():
        for small,big in zip(cfg["sizes"][:-1],cfg["sizes"][1:]):
            for f in ["root","renyi2"]:
                diffs=[]
                for p in noise:
                    vals={row['L']:row[f] for row in rows if row['alpha']==a and row['p']==p}
                    diffs.append(vals[big]-vals[small])
                for i in range(1,len(noise)):
                    if diffs[i-1]*diffs[i]<0:
                        br.append(dict(alpha=a,observable=f,L1=small,L2=big,lo=noise[i-1],hi=noise[i],
                                       diff_lo=diffs[i-1],diff_hi=diffs[i]))
    return br


def dynamics(cfg):
    rows=[]
    for a,noise in cfg["static_noise"].items():
        for p in noise:
            for L in cfg["sizes"]:
                P=probabilities(L,p,float(a))
                r=cfg["separation"]
                x=(L-1-3*r)//2
                i,j,k,l=[x+u*r for u in range(4)]
                for label, ends in [('interlaced',(i,k,j,l)),('nested',(i,l,j,k)),('noninterlaced',(i,j,k,l))]:
                    A,B=interval_mask(*ends[:2]),interval_mask(*ends[2:])
                    spec=PairSpectrum.from_probabilities(P,A,B)
                    aAB=affinity(P,A^B)
                    tilt=np.sum(spec.reg_mass*np.cosh(spec.delta/4))
                    t=cfg['modular_time']
                    values=spec.evaluate([t])
                    upper=16*np.arccosh(max(1.,aAB/spec.baseline))**2
                    rows.append(dict(L=L,alpha=a,p=p,r=r,placement='center',pad_left=i,pad_right=L-1-l,
                                 W0=ends[0],W1=ends[1],V0=ends[2],V1=ends[3],A=A,B=B,
                                 n=bin(A|B).count('1'),k=bin(A&B).count('1'),family=label,s=t,
                                 baseline=spec.baseline,a_W=spec.a_w,a_V=spec.a_v,a_AB=aAB,
                                 chi_reg=spec.chi_reg,chi=spec.chi,rms_upper_squared=upper,
                                 affinity_from_tilt=spec.baseline*tilt,loss=spec.baseline*values['D'][0],
                                 **{name:value[0] for name,value in values.items()}))
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["static","dynamic","all"],default="all",nargs="?")
    ap.add_argument("--config",type=Path,default=ROOT/"configs/transition_comparison.json")
    ap.add_argument("--out",type=Path,default=ROOT/"results/transition")
    args=ap.parse_args()
    cfg=json.loads(args.config.read_text())
    start=time.perf_counter()
    data=args.out/'data'
    data.mkdir(exist_ok=True,parents=True)
    if args.mode in ['static','all']:
        rows=sizes(cfg)
        write(rows,data/'comparison_order.csv')
        br=static_brackets(rows,cfg)
        write(br,data/'comparison_brackets.csv')
    if args.mode in ['dynamic','all']:
        if not (data/'comparison_brackets.csv').exists():
            raise FileNotFoundError('Run the independent static calculation first.')
        rows=dynamics(cfg)
        write(rows,data/'comparison_flow.csv')
    (args.out/'logs').mkdir(exist_ok=True)
    elapsed=time.perf_counter()-start
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
    (args.out/'logs'/('comparison_'+args.mode+'.json')).write_text(json.dumps(dict(seconds=elapsed,peak_rss_mib=rss,
                        numpy=np.__version__,seeds=[]),indent=2)+'\n')
    print(f"{args.mode} finished in {elapsed:.2f} s")


if __name__=="__main__":
    main()
