"""Exact global bilocal-string modular OTOCs, with independently matched product clocks."""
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
from modular_otoc.string_probes import diagnostics, geometries, product_fields

LABELS=("raw","connected","loss","coherence","D","C","D_product","D_gaussian","C_gaussian")


def table(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def cases(cfg):
    for length in cfg["sizes"]:
        base = cfg["largest_noise"] if (length>=20) else cfg["noise"]
        for alpha in cfg["alphas"]:
            ps = sorted(set(base) | set(cfg["refined_noise"].get(str(alpha),[])))
            for p in ps:
                yield length,alpha,p


def measure(prob, ixs, spec, a, b, h, mu, clock, times, cfg):
    stat,reference=diagnostics(prob,spec,a,b,h,mu)
    rates=4*h[np.array([bool((a&b) & (1<<j)) for j in range(len(h))])]
    curves=spec.evaluate(times)
    coherence=1-curves["D"]
    curves.update(loss=spec.baseline*curves["D"],coherence=coherence,
                  D_product=1-np.prod(np.cos(times[:,None]*rates),axis=1),
                  D_gaussian=-np.expm1(-.5*stat["reg_m2"]*times**2),
                  C_gaussian=1-np.exp(-.5*max(0,stat["state_variance"])*times**2)*np.cos(stat["state_mean"]*times))
    # Raw static observables at the physical endpoints of the actual masks.
    ab=a ^ b
    affinity=lambda m: np.sum(np.sqrt(prob)*np.sqrt(prob[ixs^m]))
    renyi=lambda m: np.sum(prob*prob[ixs^m])/np.sum(prob**2)
    item=dict(baseline=spec.baseline, log_baseline=np.log(spec.baseline),
              baseline_below_1em8=int(spec.baseline<1e-8),
              a_w=spec.a_w,a_v=spec.a_v,a_xor=affinity(ab),
              renyi_w=renyi(a),renyi_v=renyi(b),renyi_xor=renyi(ab),
              omega_cut=clock,omega_w=spec.omega_w,omega_v=spec.omega_v,
              chi=spec.chi,chi_reg=spec.chi_reg, **stat)
    item["D_unit_clock"]=spec.evaluate([1/clock])["D"][0] if clock else np.nan
    # Compare against two independent predictors and a cumulant expansion of this spectrum.
    if spec.chi_reg>0:
        scaled=np.array([0.25,0.5,1.,2.])
        losses=spec.evaluate(scaled/np.sqrt(spec.chi_reg))["D"]
        for label,x,y in zip(("025","050","100","200"),scaled,losses):
            item["gauss_err_"+label] = y+np.expm1(-.5*x*x)
    else:
        item.update({"gauss_err_"+label:np.nan for label in ("025","050","100","200")})
    for tmax in [1,16,cfg["dense_time_max"]]:
        use=times<=tmax
        item[f"grid_max_loss_{tmax}"]=np.max(curves["loss"][use])
    arrivals=[]
    for obs in ("D","C"):
        for eta in cfg["thresholds"]:
            lo,hi,status=spec.arrival(eta,obs,times,curves[obs],rtol=cfg["threshold_rtol"])
            arrivals.append(dict(observable=obs,eta=eta,lo=lo,hi=hi,status=status))
    allcurves=np.stack([curves[k] for k in LABELS])
    return item,arrivals,allcurves,reference


def packed_spectrum(spec,reference):
    # At the other orientation both the true and product-reference phase change sign.
    return np.vstack((spec.delta, spec.p_plus, spec.p_minus, spec.reg_mass, reference))


def run(config,out):
    cfg=json.loads(config.read_text())
    directory=out/"data"
    logs=out/"logs"
    directory.mkdir(parents=True,exist_ok=True)
    logs.mkdir(parents=True,exist_ok=True)
    times=np.unique(np.r_[cfg["fixed_times"],np.geomspace(.012,cfg["dense_time_max"],cfg["dense_samples"])])
    summary=[]; curves=[]; arrivals=[]; saved={}; timings=[]
    start=time.perf_counter()
    for length,alpha,p in cases(cfg):
        ts=time.perf_counter()
        prob=probabilities(length,p,alpha)
        ixs=np.arange(len(prob))
        mu,h=product_fields(length,p,alpha)
        mid=(length-2)//2
        clock=PairSpectrum.from_probabilities(prob,1<<mid,1<<mid).omega_w
        # Geometries occasionally coincide (e.g. a single-cut interlaced/nested control).
        cache={}
        count=0
        for pair in geometries(length,p in cfg["boundary_noise"],cfg["fixed_union"],cfg["padding_at_center"]):
            a,b=pair.masks
            is_detail=(length==cfg["detail"]["L"] and alpha in cfg["detail"]["alphas"] and
                       p in cfg["detail"]["noise"] and pair.placement=="center")
            if (a,b) not in cache:
                spec=PairSpectrum.from_probabilities(prob,a,b)
                stats,arr,curve,ref=measure(prob,ixs,spec,a,b,h,mu,clock,times,cfg)
                cache[a,b]=(stats,arr,curve,packed_spectrum(spec,ref) if is_detail else None)
            stats,arr,curve,spectrum=cache[a,b]
            row=len(summary)
            if is_detail:
                if spectrum is None:
                    raise AssertionError("centered detailed rows must be evaluated first")
                saved["row_"+str(row)]=spectrum
            outrow=dict(row=row,L=length,alpha=alpha,p=p,family=pair.family,
                        placement=pair.placement,r=pair.r,w0=pair.w0,w1=pair.w1,v0=pair.v0,v1=pair.v1,
                        left_pad=min(pair.w0,pair.v0),right_pad=length-1-max(pair.w1,pair.v1),
                        mask_w=a, mask_v=b, n=bin(a|b).count("1"),k=bin(a&b).count("1"),
                        full_spectrum_saved=int(is_detail), **stats)
            summary.append(outrow); curves.append(curve)
            arrivals.extend(dict(row=row,**d) for d in arr)
            count+=1
        timings.append(dict(L=length,alpha=alpha,p=p,seconds=time.perf_counter()-ts,rows=count))
        if len(timings)%12==0:
            print(f"{len(timings)} states, L={length}, {len(summary)} pairs in {time.perf_counter()-start:.1f} s",flush=True)
    table(directory/"pl_summary.csv",summary)
    table(directory/"pl_arrivals.csv",arrivals)
    np.savez_compressed(directory/"pl_curves.npz",times=times,labels=np.array(LABELS),curves=np.array(curves))
    np.savez_compressed(directory/"pl_spectra.npz",labels=np.array(["delta","p_plus","p_minus","reg_mass","delta_product"]),**saved)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=="darwin" else 1024)
    meta=dict(seconds=time.perf_counter()-start,peak_rss_mib=rss,python=platform.python_version(),
              numpy=np.__version__,platform=platform.system()+" "+platform.machine(),seed=None,
              states=len(timings),pairs=len(curves),full_spectra=len(saved),times=len(times),timings=timings)
    (logs/"pl_run.json").write_text(json.dumps(meta,indent=2)+"\n")
    print({k:v for k,v in meta.items() if k!="timings"})


def export_spectrum(data,row,path):
    with (data/"pl_summary.csv").open() as f:
        selected=next(d for d in csv.DictReader(f) if int(d["row"])==row)
    L,p,alpha=int(selected["L"]),float(selected["p"]),float(selected["alpha"])
    a,b=int(selected["mask_w"]),int(selected["mask_v"])
    prob=probabilities(L,p,alpha)
    spec=PairSpectrum.from_probabilities(prob,a,b)
    mu,h=product_fields(L,p,alpha)
    _,reference=diagnostics(prob,spec,a,b,h,mu)
    np.savez_compressed(path,delta=spec.delta,p_plus=spec.p_plus,p_minus=spec.p_minus,
                        reg_mass=spec.reg_mass,delta_product=reference)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config",type=Path,default=ROOT/"configs/transition_pl.json")
    ap.add_argument("--out",type=Path,default=ROOT/"results/transition")
    ap.add_argument("--export-row",type=int)
    ap.add_argument("--spectrum-file",type=Path)
    args=ap.parse_args()
    if args.export_row is None:
        run(args.config,args.out)
    else:
        if args.spectrum_file is None: ap.error("--export-row requires --spectrum-file")
        export_spectrum(args.out/"data",args.export_row,args.spectrum_file)
