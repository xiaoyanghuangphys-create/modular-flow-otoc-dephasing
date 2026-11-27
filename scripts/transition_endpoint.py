"""Endpoint derivatives for extended probes and high-precision finite-chain checks."""
import argparse
import csv
from decimal import Decimal, localcontext
import json
import math
import os
from pathlib import Path
import platform
import resource
import sys
import tempfile
import time

import numpy as np
import scipy
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from modular_otoc.string_endpoint import (
    bilinear_characteristic, bilinear_excess, bulk_log_couplings, bulk_single_log_amplitude,
    continuum_singular_weights, cut_log_amplitudes, disjoint_block_log_coefficient,
    leading_curvature, pair_log_coupling,
)


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def overlap_rows(cfg):
    rows = []
    for alpha in cfg["alphas"]:
        for L in cfg["lengths"]:
            r = L//8
            start = (L-1-3*r)//2
            logs = cut_log_amplitudes(L,alpha)
            common = logs[start+r:start+2*r]
            rows.append(dict(alpha=alpha,L=L,r=r,left_padding=start,right_padding=L-1-start-3*r,
                             log_single=logs[(L-2)//2],
                             log_overlap_coefficient=np.log(16.)+logsumexp(2*common),
                             excess=-2*np.exp(logsumexp(4*common)-2*logsumexp(2*common))))
    return rows


def disjoint_rows(cfg):
    rows = []
    x, weights = np.polynomial.legendre.leggauss(64)
    x = (x+1)/2
    for alpha in cfg["alphas"]:
        vals = bulk_log_couplings(3*max(cfg["block_lengths"])-1,alpha)
        beta = 2. if alpha == 2 else alpha-2
        excess_limit, amplitude = None,None
        continuum_phi = {1:None,2:None}
        if alpha>=2:
            weights_svd = continuum_singular_weights(beta)
            excess_limit = 6*np.sum(weights_svd**2)
            continuum_phi = {z:np.exp(-.5*np.sum(np.log1p(z*z*weights_svd))) for z in (1,2)}
            # Continuum constant of J(d) ~ c*d^(-beta).
            c = .25 if alpha == 2 else 2*np.exp(2*bulk_single_log_amplitude(alpha))/((alpha-1)*(alpha-2))
            kernel = (2+x[None,:]-x[:,None])**(-2*beta)
            amplitude = 16*c*c*np.sum(kernel*weights[:,None]*weights[None,:])/4
        for r in cfg["block_lengths"]:
            excess = None
            measured_phi = {1:None,2:None}
            if r<=cfg["kurtosis_max_r"]:
                pos = np.arange(r)
                entry = vals[2*r+pos[None,:]-pos[:,None]]
                mat = np.exp(entry-entry.max())
                excess = bilinear_excess(mat)
                if r<=16:
                    measured_phi = {z:bilinear_characteristic(mat,z) for z in (1,2)}
            rows.append(dict(alpha=alpha,r=r,log_coefficient=disjoint_block_log_coefficient(vals,r),
                             power_exponent=(2-2*beta if alpha>=2 else None),
                             power_amplitude=amplitude,
                             stretched_log_rate=(4/((2-alpha)*(alpha-1)) if alpha<2 else None),
                             excess=excess, continuum_excess=excess_limit, phi_at_1=measured_phi[1], phi_at_2=measured_phi[2],
                             continuum_phi_at_1=continuum_phi[1],continuum_phi_at_2=continuum_phi[2]))
    return rows


def decimal_physical_law(L,p,alpha):
    """Evolve all physical configurations independently of dual coefficient products."""
    N = 1<<L
    law = [Decimal(0)]*N
    law[0] = Decimal(1)
    for i in range(L):
        for j in range(i+1,L):
            rate = p / Decimal(j-i)**alpha
            no_error = 1-rate
            flip = (1<<i) | (1<<j)
            law = [no_error*v+rate*law[k^flip] for k,v in enumerate(law)]
    return law


def precision_rows(cfg):
    rows = []
    L = cfg["precision_L"]
    # r=2 and one site of padding on both sides for L=9.
    geometries = {"interlaced":(range(1,5),range(3,7)), "nested":(range(1,7),range(3,5)),
                  "noninterlaced":(range(1,3),range(5,7))}
    if L<9:
        raise ValueError("The decimal reference geometry requires L>=9")
    with localcontext() as context:
        context.prec = cfg["decimal_digits"]
        for alpha in cfg["precision_alphas"]:
            for t_string in cfg["precision_t"]:
                t = Decimal(t_string)
                p = (1-t)/2
                law = decimal_physical_law(L,p,Decimal(str(alpha)))
                support = [q for q,x in enumerate(law) if x]
                K = {x:-law[x].ln() for x in support}
                for name,(a,b) in geometries.items():
                    A = sum(1<<i for i in a)
                    B = sum(1<<i for i in b)
                    W,V = A^(A<<1),B^(B<<1)
                    delta = [K[q]+K[q^W^V]-K[q^W]-K[q^V] for q in support]
                    w = [(law[q]*law[q^W]*law[q^V]*law[q^W^V]).sqrt().sqrt() for q in support]
                    baseline = sum(w)
                    chi = sum(law[q]*d*d for q,d in zip(support,delta))
                    reg = sum(v*d*d for v,d in zip(w,delta))/baseline
                    power, logc = leading_curvature(L,alpha,a,b)
                    coef = np.exp(logc)
                    # Predicted fixed rescaled-time response at u=1 from independent signs.
                    dual = np.arange(1<<(L-1))
                    signs = 1-2*((dual[:,None]>>np.arange(L-1))&1)
                    common = sorted(set(a)&set(b))
                    if common:
                        amp = np.exp(cut_log_amplitudes(L,alpha)[common])
                        phase = -4*(signs[:,common]@amp)
                    else:
                        mat = np.array([[np.exp(pair_log_coupling(L,alpha,i,j)) for j in b] for i in a])
                        phase = -4*np.sum((signs[:,a]@mat)*signs[:,b],axis=1)
                    predicted = np.mean(np.cos(phase))
                    actual_cos = np.cos(np.array([float(d/t**(power//2)) for d in delta]))
                    observed = np.dot(np.array([float(m/baseline) for m in w]),actual_cos)
                    state_observed = np.dot(np.array([float(law[q]) for q in support]),actual_cos)
                    rows.append(dict(L=L,alpha=alpha,p=str(p),t=t_string,geometry=name,mask_A=A,mask_B=B,
                                     t_power=power,coefficient=coef,chi=str(chi),chi_reg=str(reg),
                                     state_scaled=float(chi/t**power),reg_scaled=float(reg/t**power),
                                     baseline=float(baseline),u=1.,normalized_coherence=observed,
                                     state_coherence=state_observed,predicted_coherence=predicted))
    return rows


def generate(cfg,out):
    start = time.perf_counter()
    dest = out/"data"
    dest.mkdir(parents=True,exist_ok=True)
    counts = {}
    for section, run in [("overlap",overlap_rows),("disjoint",disjoint_rows),("precision",precision_rows)]:
        rows = run(cfg)
        counts[section]=len(rows)
        write_rows(dest/f"endpoint_{section}.csv",rows)
    (out/"logs").mkdir(parents=True,exist_ok=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    log = dict(rows=counts, elapsed_seconds=time.perf_counter()-start,
               peak_rss_MiB=rss/(1024**2 if sys.platform=="darwin" else 1024), python=platform.python_version(),
               numpy=np.__version__,scipy=scipy.__version__,platform=platform.system()+" "+platform.machine(),
               seed=None,precision="float64 products and 70-digit decimal channel reference")
    (out/"logs/endpoint_run.json").write_text(json.dumps(log,indent=2)+"\n")
    print(log)


def read(out,name):
    with (out/"data"/f"endpoint_{name}.csv").open() as f:
        return list(csv.DictReader(f))


def plot(out):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"modular-otoc-mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    o, d, pr = (read(out,k) for k in ("overlap","disjoint","precision"))
    colors={1.25:"#284daa",1.75:"#899c14",2.:"#aa4d22",2.5:"#338051",3.:"#8a528d",3.5:"#46566a"}
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for alpha, color in colors.items():
        oa=[row for row in o if float(row["alpha"])==alpha]
        da=[row for row in d if float(row["alpha"])==alpha]
        get=lambda rows,k:np.array([float(row[k]) for row in rows])
        axes[0,0].plot(get(oa,"L"),get(oa,"log_overlap_coefficient")/np.log(10),".-",color=color,
                      label=f"α = {alpha:g}")
        if alpha>=2:
            r,logc=get(da,"r"),get(da,"log_coefficient")
            axes[0,1].plot(r,np.exp(logc),".-",color=color,label=f"α = {alpha:g}")
            asym=get(da,"power_amplitude")*r**get(da,"power_exponent")
            axes[0,1].plot(r,asym,":",color=color)
            dr=[row for row in da if row["excess"]]
            axes[1,0].plot(get(dr,"r"),get(dr,"excess"),".-",color=color)
            axes[1,0].axhline(float(dr[0]["continuum_excess"]),color=color,linestyle=":",linewidth=1)
    for name,lab,col in [("interlaced","Interlaced","#26598f"),("nested","Nested","#b43e2b"),
                         ("noninterlaced","Disjoint","#46752d")]:
        rows=[x for x in pr if x["geometry"]==name and float(x["alpha"])==1.75]
        t=get(rows,"t")
        axes[1,1].plot(t,np.abs(get(rows,"state_scaled")/get(rows,"coefficient")-1),".-",label=lab,color=col)
        axes[1,1].plot(t,np.abs(get(rows,"reg_scaled")/get(rows,"coefficient")-1),"--",color=col)
    axes[0,0].set(xscale="log",yscale="symlog",xlabel="Chain size L", ylabel=r"$\log_{10}\lim_{t\to0}\chi/t^2$",
                  title="Centered overlap, r = L/8")
    axes[0,1].set(xscale="log",yscale="log",xlabel="String length r",ylabel=r"Bulk $\lim_{t\to0}\chi/t^4$ coefficient",
                  title="Disjoint strings across a gap of r cuts")
    axes[1,0].set(xscale="log",xlabel="String length r",ylabel=r"Fourth cumulant / variance$^2$",
                  title="Disjoint phase law after endpoint and bulk limits")
    axes[1,1].set(xscale="log",yscale="log",xlabel=r"$t=1-2p$",ylabel="Relative leading-coefficient error",
                  title="Independent 70-digit check, L = 9, α = 1.75")
    axes[0,0].legend(fontsize=8,ncol=2)
    axes[0,1].legend(fontsize=8,ncol=2)
    handles,labels=axes[1,1].get_legend_handles_labels()
    axes[1,1].legend(handles=handles+[Line2D([],[],color="black",ls="--")],labels=labels+["Regulated"],fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=.15)
    dest=out/"figures"
    dest.mkdir(parents=True,exist_ok=True)
    for ext in ("png","pdf"):
        fig.savefig(dest/("endpoint_scaling."+ext),dpi=170,metadata={"CreationDate":None} if ext=="pdf" else None)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",nargs="?",choices=["data","plot","all"],default="all")
    parser.add_argument("--config",type=Path,default=ROOT/"configs/transition_endpoint.json")
    parser.add_argument("--out",type=Path,default=ROOT/"results/transition")
    args=parser.parse_args()
    if args.action in ("data","all"):
        generate(json.loads(args.config.read_text()),args.out)
    if args.action in ("plot","all"):
        plot(args.out)
