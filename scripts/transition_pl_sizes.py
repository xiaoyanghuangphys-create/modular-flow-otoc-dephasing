"""Selected larger global spectra at fixed distances and growing padding."""
import argparse
import csv
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from modular_otoc.dynamics import PairSpectrum
from modular_otoc.probabilities import probabilities
from modular_otoc.string_probes import geometries


def run(cfg,out):
    rows=[]
    start=time.perf_counter()
    for grid in [cfg]+cfg.get("additional_sizes",[]):
        L=grid["L"]
        for alpha,p in grid["parameters"]:
            P=probabilities(L,p,alpha)
            for pair in geometries(L):
                if pair.family not in cfg["families"] or pair.r not in grid["r"]: continue
                a,b=pair.masks
                sp=PairSpectrum.from_probabilities(P,a,b)
                curves=sp.evaluate([cfg["s"]])
                rows.append(dict(L=L,alpha=alpha,p=p,r=pair.r,family=pair.family,s=cfg["s"],
                                 left_pad=min(pair.w0,pair.v0),right_pad=L-1-max(pair.w1,pair.v1),
                                 w0=pair.w0,w1=pair.w1,v0=pair.v0,v1=pair.v1,mask_w=a,mask_v=b,
                                 n=bin(a|b).count("1"),k=bin(a&b).count("1"),a_w=sp.a_w,a_v=sp.a_v,
                                 baseline=sp.baseline,chi=sp.chi,chi_reg=sp.chi_reg,
                                 loss=sp.baseline*curves["D"][0], **{k:v[0] for k,v in curves.items()}))
            print(f"Completed L={L}, alpha={alpha}, p={p}",flush=True)
    for sub in ["data","logs"]:
        (out/sub).mkdir(exist_ok=True,parents=True)
    with (out/"data/pl_size_extension.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=="darwin" else 1024)
    log=dict(seconds=time.perf_counter()-start,peak_rss_mib=rss,python=platform.python_version(),
             numpy=np.__version__,seed=None,states=sum(len(g["parameters"]) for g in [cfg]+cfg.get("additional_sizes",[])),rows=len(rows))
    (out/"logs/pl_size_extension.json").write_text(json.dumps(log,indent=2)+"\n")
    print(log)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/transition_pl_sizes.json")
    parser.add_argument("--out",type=Path,default=ROOT/"results/transition")
    args=parser.parse_args()
    run(json.loads(args.config.read_text()),args.out)
