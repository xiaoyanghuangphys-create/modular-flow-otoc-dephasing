"""Independent physical CMI scans for the local-probe Markov-length study."""
import argparse
import csv
import json
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np
import scipy
from scipy.linalg import eigh
from scipy.special import xlogy

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from modular_otoc.bulk import ProjectedInterval
from modular_otoc.markov_static import QuantumEntropies, partitions, quantum_partitions
from modular_otoc.probabilities import marginal, probabilities
from modular_otoc.quantum_flow import ising_hamiltonian, gibbs_probabilities
from modular_otoc.statics import information


def save(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def quantum(cfg):
    rows=[]
    for L in cfg["sizes"]:
        for model,gz in cfg["fields"].items():
            H=ising_hamiltonian(L,cfg["gx"],gz)
            e,U=eigh(H,driver="evd",overwrite_a=True,check_finite=False)
            del H
            for beta in (cfg["betas_L12"] if L>=12 else cfg["betas"]):
                p=gibbs_probabilities(e,beta)
                rho=(U*p)@U.T
                ents=QuantumEntropies(rho,-np.sum(xlogy(p,p)))
                common=dict(model=model,param=f"beta={beta:g}",L=L)
                rows.extend(dict(**common,**r) for r in quantum_partitions(ents))
                del ents,rho
            del U
            print(f"static Gibbs complete {model} L={L}",flush=True)
    return rows


def classical(cfg):
    rows=[]
    for alpha in [None]+cfg["alpha"]:
        noise=cfg["p"]+([.5] if alpha is None else [])
        for p in noise:
            model="NN" if alpha is None else "PL"
            pars=f"p={p:g}" if alpha is None else f"p={p:g};alpha={alpha:g}"
            def add(prob,L,geo,a,b,c,left,right):
                info=information(prob,a,b,c)
                # The positive KL formula retains small terms without entropy subtraction.
                # This floor is deliberately above the O(eps^2) squared roundoff of product laws.
                floor=1e-25
                rows.append(dict(model=model,param=pars,L=L,geometry=geo,a=a,b=b,c=c,
                            left=left,right=right,MI=info["mi"],CMI=info["cmi"],floor=floor,
                            CMI_resolved=int(info["cmi"]>floor),x_support=b+1))
            for L in cfg["classical_sizes"]:
                P=probabilities(L,p,alpha)
                for geo,a,b,c,left,right in partitions(L):
                    add(marginal(P,L,range(left,L-right)),L,geo,a,b,c,left,right)
            for width in range(3,cfg["bulk_max_width"]+1):
                R=ProjectedInterval(width,p,alpha).marginal()
                for w in range(1,5):
                    b=width-2*w
                    if b>=1:
                        add(R,"inf",f"G2_{w}",w,b,w,"inf","inf")
                if width%3==0:
                    add(R,"inf","G3",width//3,width//3,width//3,"inf","inf")
        print("static dephasing complete",alpha,flush=True)
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["quantum","classical","gaussian","precision","fit","plot","all"],nargs="?",default="all")
    ap.add_argument("--config",type=Path,default=ROOT/"configs/markov_bound_static.json")
    ap.add_argument("--out",type=Path,default=ROOT/"results/markov_bound")
    ap.add_argument("--smoke",action="store_true")
    args=ap.parse_args()
    cfg=json.loads(args.config.read_text())
    if args.smoke:
        cfg.update(sizes=[6],betas=[.4,1.],alpha=[1.75],p=[.2],classical_sizes=[8],bulk_max_width=8,
                   ff_sizes=[16],ff_betas=[1.],ff_max_buffer=6)
    for mode in (["quantum","classical","gaussian","precision","fit","plot"] if args.mode=="all" else [args.mode]):
        start=time.perf_counter()
        data=args.out/"data"
        if mode in ["quantum","classical"]:
            rows=(quantum if mode=="quantum" else classical)(cfg)
            save(data/("static_"+mode+".csv"),rows)
        elif mode=="gaussian":
            from markov_bound_static_gaussian import calculate
            save(data/"static_gaussian.csv",calculate(cfg))
        elif mode=="precision":
            from markov_bound_static_precision import calculate
            save(data/"static_precision.csv",calculate(args.smoke))
        elif mode=="fit":
            from markov_bound_static_analysis import analyze
            analyze(args.out,cfg)
        else:
            from markov_bound_static_analysis import plot
            plot(args.out)
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=="darwin" else 1024)
        meta=dict(seconds=time.perf_counter()-start,peak_rss_MiB=rss,python=platform.python_version(),
                  numpy=np.__version__,scipy=scipy.__version__,seed=None)
        (args.out/"logs").mkdir(exist_ok=True,parents=True)
        (args.out/"logs"/("static_"+mode+".json")).write_text(json.dumps(meta,indent=2)+"\n")
        print(mode,meta,flush=True)


if __name__=="__main__": main()
