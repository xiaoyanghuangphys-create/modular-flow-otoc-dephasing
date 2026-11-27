"""Trace the open-chain exterior analytically and compare with infinite-bulk windows."""
import argparse
import csv
import json
import os
import resource
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from modular_otoc.bulk import ProjectedInterval
from modular_otoc.dynamics import PairSpectrum
from modular_otoc.statics import information


def compute(cfg, out):
    start = time.perf_counter()
    rows = []
    a = cfg["block_width"]
    for p in cfg["noise"]:
        for alpha in cfg["alphas"]:
            for b in cfg["buffers"]:
                width = 2*a + b
                interval = ProjectedInterval(width,p,alpha)
                r = cfg["charge_separation"]
                i = (width-1-r)//2
                for L in [*cfg["finite_sizes"], None]:
                    if L is not None and L < width+2:
                        continue
                    left = (L-width)//2 if L is not None else None
                    right = L-width-left if L is not None else None
                    P = interval.marginal(left, right)
                    spec = PairSpectrum.from_probabilities(P,1<<(i+r),1<<i)
                    curve = spec.evaluate([cfg["time"]])
                    rows.append(dict(L="infinite" if L is None else L, alpha="NN" if alpha is None else alpha,
                        p=p, a=a, b=b, c=a, width=width, left=left, right=right,
                        i_window=i,j_window=i+r,s=cfg["time"], **information(P,a,b,a),
                        mass_error=P.sum()-1, chi=spec.chi,chi_reg=spec.chi_reg,
                        a_w=spec.a_w,a_v=spec.a_v,omega_w=spec.omega_w,baseline=spec.baseline,
                        **{name:val[0] for name,val in curve.items()}))
    (out/"data").mkdir(exist_ok=True,parents=True)
    with (out/"data/bulk_windows.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    meta=dict(rows=len(rows), seconds=time.perf_counter()-start,
              peak_rss_mib=rss/(1024**2 if sys.platform=="darwin" else 1024),
              max_mass_error=max(abs(q["mass_error"]) for q in rows),seed=None)
    (out/"logs").mkdir(exist_ok=True,parents=True)
    (out/"logs/bulk_windows.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(meta)


def plot(out):
    os.environ.setdefault("MPLCONFIGDIR",str(Path(tempfile.gettempdir())/"modular-bulk-mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (out/"data/bulk_windows.csv").open() as f:
        data=list(csv.DictReader(f))
    fig, axes=plt.subplots(2,3,figsize=(10.8,5.8),layout="constrained")
    palette=["#b04732","#b17900","#287a68","#167b9d","#2554a3","#21262b"]
    for col,alpha in enumerate(["1.25","1.75","2.5"]):
        for length,color in zip(["16","20","64","256","4096","infinite"],palette):
            s=[q for q in data if q["alpha"]==alpha and q["L"]==length and float(q["p"])==.2]
            b=[int(q["b"]) for q in s]
            for ax,field in [(axes[0,col],"cmi"),(axes[1,col],"chi")]:
                ax.semilogy(b,[float(q[field]) for q in s],".-",color=color,ms=3,lw=1.2,
                            label="Infinite" if length=="infinite" else length)
                ax.grid(alpha=.18)
            axes[0,col].set_title(r"$\alpha="+alpha+"$")
            axes[1,col].set_xlabel("Buffer b (sites), window width b + 4")
    axes[0,0].set_ylabel("G2 conditional MI (nats)")
    axes[1,0].set_ylabel(r"Window $Z$ probes, $C''(0)$")
    axes[0,2].legend(title="Chain length",fontsize=7,ncol=2)
    fig.suptitle("Finite exterior and infinite bulk   ·   p = 0.20, widths 2 and 2, charged probe distance 2")
    (out/"figures").mkdir(exist_ok=True,parents=True)
    for ext in ["png","pdf"]:
        fig.savefig(out/"figures"/("bulk_windows."+ext),dpi=175, metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",nargs="?",choices=["data","plot","all"],default="all")
    parser.add_argument("--config",type=Path,default=ROOT/"configs/bulk.json")
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    args=parser.parse_args()
    if args.action in ("data","all"):
        compute(json.loads(args.config.read_text()),args.out)
    if args.action in ("plot","all"):
        plot(args.out)
