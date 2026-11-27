"""Finite-window model comparison at positive coherence, without critical extrapolation."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT=Path(__file__).resolve().parents[1]


def fitted(x,y,model):
    logy=np.log(y)
    if model=="plateau_exponential":
        # y = plateau + amplitude exp[-rate*(r-r0)]. Optimize positive parameters.
        # The Jacobian is often poorly conditioned for these short spatial windows.
        x0=x[0]
        def f(par,xx):
            return np.logaddexp(par[0],par[1]-np.exp(par[2])*(xx-x0))
        result=least_squares(lambda par:f(par,x)-logy,[np.log(max(y[-1]/2,1e-20)),logy[0],-1],
                             bounds=([-42,-42,-10],[5,5,6]),max_nfev=600)
        if not result.success: return None
        par=result.x
        return lambda xx:f(par,xx),np.exp(par[1]),np.exp(par[2]),np.exp(par[0])
    coordinate={"exponential":lambda v:v,"power":np.log,"stretched_beta_half":np.sqrt}[model]
    slope,intercept=np.polyfit(coordinate(x),logy,1)
    return lambda xx:intercept+slope*coordinate(xx),np.exp(intercept),-slope,0.


def main(out):
    base=out/"data"
    with (base/"pl_summary.csv").open() as f: small=list(csv.DictReader(f))
    with (base/"pl_size_extension.csv").open() as f: extra=list(csv.DictReader(f))
    with np.load(base/"pl_curves.npz") as bundle:
        curves=bundle["curves"]
        j=np.flatnonzero(bundle["times"]==1)[0]
        raw=curves[:,list(bundle["labels"]).index("raw"),j]
        coh=curves[:,list(bundle["labels"]).index("coherence"),j]
    series={}
    for d in small+extra:
        L=int(d["L"]);alpha=float(d["alpha"]);p=float(d["p"]);r=int(d["r"])
        if d["family"]!="interlaced" or d.get("placement","center")!="center" or alpha!=1.75 or p not in (.08,.2): continue
        if "row" in d:
            idx=int(d['row']); ycoh=coh[idx];yraw=raw[idx]
        else:
            ycoh=1-float(d["D"]);yraw=float(d["raw"])
        sample=dict(baseline=float(d["baseline"]),raw=yraw,coherence=ycoh)
        series.setdefault((L,p),{})[r]=sample
    records=[]
    for (L,p),run in sorted(series.items()):
        for lo,hi in [(1,4),(2,5),(1,5),(2,6),(3,7),(1,7)]:
            if any(i not in run for i in range(lo,hi+1)): continue
            x=np.arange(lo,hi+1,dtype=float)
            for obs in ["baseline","raw","coherence"]:
                y=np.asarray([run[int(i)][obs] for i in x])
                for model in ["exponential","power","stretched_beta_half","plateau_exponential"]:
                    row=dict(L=L, alpha=1.75,p=p,s=1,family="interlaced",observable=obs,
                           r_min=lo,r_max=hi,N=len(x),model=model,status="positive_window",
                           amplitude=np.nan,rate_or_exponent=np.nan,plateau=np.nan,
                           log_rmse=np.nan,held_last_abs_log_error=np.nan)
                    if np.any(y<=0): row["status"]="sign_change_or_zero"
                    else:
                        fit=fitted(x,y,model)
                        omit=fitted(x[:-1],y[:-1],model)
                        if fit is None or omit is None: row["status"]="optimizer_unresolved"
                        else:
                            fn,amp,rate,plateau=fit
                            row.update(amplitude=amp,rate_or_exponent=rate,plateau=plateau,
                                log_rmse=np.sqrt(np.mean((fn(x)-np.log(y))**2)),
                                held_last_abs_log_error=abs(omit[0](x[-1])-np.log(y[-1])))
                    records.append(row)
    with (base/"pl_spatial_fits.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,records[0],lineterminator="\n")
        writer.writeheader(); writer.writerows(records)
    print(f"{len(records)} spatial fit comparisons")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"results/transition")
    main(parser.parse_args().out)
