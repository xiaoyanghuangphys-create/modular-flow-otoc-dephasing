"""Exact modular phase spectra and threshold brackets. Run from the repository root."""
import argparse
import csv
import hashlib
import io
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

from modular_otoc.dynamics import PairSpectrum, quantiles, top_curvature_share
from modular_otoc.probabilities import marginal, probabilities

OBS = ("C", "D", "raw", "connected")
QLEVELS = [.01,.1,.5,.9,.99]


def csv_string(rows):
    if not rows:
        return ""
    out = io.StringIO()
    writer = csv.DictWriter(out,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def plan_pairs(length, p, cfg):
    bonds = length-1
    for r in range(1,bonds):
        i = (bonds-1-r)//2
        yield "global",0,length,"center",i,i+r
        if i>0 and p in cfg["edge_controls_p"] and r in [2,4,6,8]:
            yield "global",0,length,"edge",0,r
    if length not in cfg["subsystem_sizes"] or p not in cfg["subsystem_p"]:
        return
    for width in cfg["subsystem_widths"]:
        if width > length-2:
            continue
        center = (length-width)//2
        for r in range(1,width):
            i = (width-1-r)//2
            yield "subsystem",center,width,"center",i,i+r
            if i>0 and r in [1,2,4]:
                yield "subsystem",center,width,"edge",0,r
        for r in [1,2,4]:
            if r<width:
                yield "subsystem",0,width,"chain_edge",0,r


def save_point(path,length,model,p,ts,cfg):
    t0 = time.perf_counter()
    prob = probabilities(length,p,None if model=="NN" else model)
    marginals = {}
    summary, threshold, hist, curves = [],[],[],[]
    for kind,start,width,placement,i,j in plan_pairs(length,p,cfg):
        vec = prob
        if kind=="subsystem":
            if (start,width) not in marginals:
                marginals[start,width] = marginal(prob,length,range(start,start+width))
            vec = marginals[start,width]
        spec = PairSpectrum.from_probabilities(vec,1<<j,1<<i)
        # For distinct NN bonds and the uniform endpoint, exact identities resolve
        # roundoff. Record raw residual and check before imposing the theorem.
        frozen = p == 0.5 or (kind=="global" and model=="NN")
        residual = float(np.max(np.abs(spec.delta))) if frozen else np.nan
        if frozen:
            if residual > 2e-11:
                raise ArithmeticError("expected flat spectrum")
            spec.delta[:] = 0.0
        key = dict(kind=kind,L=length,model=model,p=p,window_start=start,width=width,
                   placement=placement,i=start+i,j=start+j,r=j-i)
        record = dict(**key,baseline=spec.baseline,a_w=spec.a_w,a_v=spec.a_v,
                      chi=spec.chi,chi_reg=spec.chi_reg,omega_w=spec.omega_w,omega_v=spec.omega_v,
                      frozen_theorem=int(frozen),unrounded_max_delta=residual,
                      ill_conditioned=int(spec.baseline < np.sqrt(np.finfo(float).eps)))
        mag = np.abs(spec.delta)
        signed = np.concatenate((spec.delta,-spec.delta))
        weights = [("P",spec.p_mass,np.concatenate((spec.p_plus,spec.p_minus))),
                   ("reg",spec.reg_mass,np.tile(spec.reg_mass*.5,2))]
        for tag,absolute_weight,signed_weight in weights:
            for form,sample,mass in [("abs",mag,absolute_weight),("signed",signed,signed_weight)]:
                for level,val in zip(QLEVELS,quantiles(sample,mass,QLEVELS)):
                    record[f"{tag}_{form}_q{round(100*level):02}"] = val
            record[tag+"_top1_share"] = top_curvature_share(mag,absolute_weight)
        summary.append(record)
        data = spec.evaluate(ts)
        curves.append([data[o] for o in OBS])
        for obs in ["C","D"]:
            for eta in cfg["thresholds"]:
                lo,hi,status = spec.arrival(eta,obs,ts,data[obs],rtol=cfg["threshold_rtol"])
                threshold.append(dict(**key,obs=obs,eta=eta,lo=lo,hi=hi,status=status))
        if (kind=="global" and placement=="center" and length==cfg["detail_L"] and
                p in cfg["detail_p"] and j-i in cfg["detail_r"] and not frozen):
            span = max(mag)
            edges = np.linspace(-span,span,81)
            for weight_name,_,signed_weight in weights:
                masses, _ = np.histogram(signed,edges,weights=signed_weight)
                for n,v in enumerate(masses):
                    hist.append(dict(**key,weight=weight_name,left=edges[n],right=edges[n+1],mass=v))
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, summary=csv_string(summary), threshold=csv_string(threshold),
                        hist=csv_string(hist), curves=np.asarray(curves), seconds=time.perf_counter()-t0)
    os.replace(tmp,path)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/dynamics.json")
    parser.add_argument("--out",default="results")
    args = parser.parse_args()
    path = Path(args.config)
    cfg = json.loads(path.read_text())
    out = Path(args.out)
    for sub in ["data","logs"]:
        (out/sub).mkdir(parents=True,exist_ok=True)
    # Checkpoint identity includes the numerical kernels and driver as well as config.
    root = Path(__file__).resolve().parents[1]
    fingerprint = hashlib.sha256(path.read_bytes())
    for src in [Path(__file__),root/"src/modular_otoc/dynamics.py",root/"src/modular_otoc/probabilities.py"]:
        fingerprint.update(src.read_bytes())
    cache = out/".dyn-checkpoints"/fingerprint.hexdigest()[:16]
    cache.mkdir(parents=True,exist_ok=True)
    ts = np.unique(np.r_[0.,1e-5,.0001,.001,np.linspace(.005,.1,12),
                         np.geomspace(.11,cfg["max_time"],cfg["time_log_points"]),
                         [x for x in [1.,4.,16.,64.,256.] if x<=cfg["max_time"]]])
    summary,threshold,hist,logs = [],[],[],[]
    for length in cfg["sizes"]+cfg["selected_sizes"]:
        chunks = []
        offset = 0
        for model in cfg["models"]:
            for p in (cfg["p"] if length in cfg["sizes"] else cfg["selected_p"]):
                ckpt = cache/f"L{length}_{model}_{p}.npz"
                if not ckpt.exists():
                    save_point(ckpt,length,model,p,ts,cfg)
                with np.load(ckpt,allow_pickle=False) as data:
                    rows = list(csv.DictReader(io.StringIO(str(data["summary"]))))
                    for n,row in enumerate(rows):
                        row["curve_row"] = n+offset
                    summary.extend(rows)
                    offset += len(rows)
                    threshold.extend(csv.DictReader(io.StringIO(str(data["threshold"]))))
                    hist.extend(csv.DictReader(io.StringIO(str(data["hist"]))))
                    chunks.append(data["curves"])
                    logs.append(dict(L=length,model=model,p=p,pairs=len(rows),seconds=float(data["seconds"])))
        np.savez_compressed(out/"data"/f"dyn_curves_L{length}.npz",times=ts,
                            observables=np.array(OBS),curves=np.concatenate(chunks))
        print(f"L={length} complete, {offset} pairs",flush=True)
    for name,rows in [("dyn_summary",summary),("dyn_thresholds",threshold),("dyn_histograms",hist)]:
        (out/"data"/(name+".csv")).write_text(csv_string(rows))
    (out/"logs"/"dyn_run.json").write_text(json.dumps(dict(
        point_runs=logs,point_cpu_wall_seconds=sum(row["seconds"] for row in logs),
        peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=="darwin" else 1024),
        numpy=np.__version__,python=sys.version.split()[0],dtype="float64",seeds=[]),indent=2)+"\n")


if __name__=="__main__":
    run()
