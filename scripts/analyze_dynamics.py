"""Fit-window diagnostics and independent time/precision audits of selected exact spectra."""
import argparse
import csv
from decimal import Decimal, localcontext
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from modular_otoc.dynamics import PairSpectrum
from modular_otoc.probabilities import probabilities


def read_table(path):
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key,val in row.items():
            if key not in {"model","alpha","kind","placement","status","obs","geometry","weight"}:
                try:
                    row[key] = float(val)
                except ValueError:
                    pass
    return rows


def subset(rows, **where):
    return [row for row in rows if all(row[k]==v for k,v in where.items())]


def col(rows,k):
    return np.asarray([row[k] for row in rows])


def fit_curves(data, arr):
    fits=[]
    for L in [12,16,18,20]:
        for model in ["1.25","1.75","2.5"]:
            base=dict(kind="global",L=L,model=model,p=.2,placement="center")
            for name, ykey, rows in [("chi","chi",subset(data,**base)),("chi_reg","chi_reg",subset(data,**base))]+[
                (f"{obs}_{eta:g}","hi",subset(arr,**base,obs=obs,eta=eta,status="bracket"))
                for obs in ["C","D"] for eta in [.01,.1,.3]]:
                for lo,hi in [(2,6),(4,8),(6,10),(8,12),(10,14)]:
                    run=sorted([d for d in rows if lo<=d["r"]<=hi],key=lambda d:d["r"])
                    if len(run)!=hi-lo+1:
                        continue
                    x,y=col(run,"r"),np.log(col(run,ykey))
                    for model_fit in ["power","exponential"] + (["affine_time"] if ykey=="hi" else []):
                        # All fits minimize squared residuals in log of the measured observable.
                        if model_fit=="affine_time":
                            guess = [y[0],np.log(max(.001,(np.exp(y[-1])-np.exp(y[0]))/(hi-lo)))]
                            fit=least_squares(lambda a: np.log(np.exp(a[0])+np.exp(a[1])*(x-lo))-y,guess)
                            intercept,slope=fit.x
                            err=-fit.fun
                            intercept,slope=np.exp(intercept),np.exp(slope)
                            se=np.nan
                        else:
                            xx=np.log(x) if model_fit=="power" else x
                            (slope,intercept),cov=np.polyfit(xx,y,1,cov=True)
                            se=np.sqrt(cov[0,0])
                            err=y-(slope*xx+intercept)
                        fits.append(dict(L=L,alpha=model,p=.2,obs=name,r_min=lo,r_max=hi,
                                         fit=model_fit,intercept=intercept,slope=slope,
                                         slope_regression_se=se,log_rmse=np.sqrt(np.mean(err**2))))
    return fits


def audit(out):
    examples=[]
    for model in [1.25,1.75,2.5]:
        for p in [.02,.2,.48]:
            L=12
            prob=probabilities(L,p,model)
            for r in [2,5,8]:
                i=(L-2-r)//2
                w,v=1<<(i+r),1<<i
                spec=PairSpectrum.from_probabilities(prob,w,v)
                q=np.arange(len(prob))
                # Independent ungrouped four-corner reduction; extended precision where available.
                pext=prob.astype(np.longdouble)
                delta=np.log(pext[q^w]/pext)+np.log(pext[q^v]/pext[q^w^v])
                chi_ext=float(np.sum(pext*delta**2))
                coarse=np.r_[0.,np.geomspace(.003,1024.,39)]
                fine=np.sort(np.r_[coarse,(coarse[:-1]+coarse[1:])*.5])
                test=dict(L=L,alpha=model,p=p,r=r,chi=spec.chi,
                          chi_rel_reference=abs(spec.chi-chi_ext)/chi_ext,
                          onset_rel_error=abs(spec.evaluate([1e-4])["C"][0]*2e8/spec.chi-1))
                for obs in ["C","D"]:
                    for eta in [.01,.1,.3]:
                        a=spec.arrival(eta,obs,coarse,spec.evaluate(coarse)[obs])
                        b=spec.arrival(eta,obs,fine,spec.evaluate(fine)[obs],rtol=2e-8)
                        if a[2]!=b[2] or (a[2]=="bracket" and max(a[0],b[0])>min(a[1],b[1])):
                            raise AssertionError((a,b))
                        examples.append(dict(**test,obs=obs,eta=eta,status=a[2],
                                             abs_time_difference=abs((a[0]+a[1]-b[0]-b[1])*.5)))
    finite=[x for x in examples if x['status']=='bracket']
    result=dict(spectra=len(examples)//6,threshold_comparisons=len(examples),
                finite_brackets=len(finite),max_abs_refinement_change=max(x['abs_time_difference'] for x in finite),
                max_relative_chi_disagreement=max(x['chi_rel_reference'] for x in examples),
                max_relative_quadratic_error_at_1e_4=max(x['onset_rel_error'] for x in examples),
                extended_mantissa_bits=np.finfo(np.longdouble).nmant)
    high_precision = []
    with localcontext() as ctx:
        ctx.prec = 55
        length,alpha,r = 8,Decimal("1.75"),4
        for p_text in ["0.02","0.48","0.4999","0.499999"]:
            p=Decimal(p_text)
            vec=[Decimal(1)] + [Decimal(0)]*((1<<(length-1))-1)
            for i in range(length):
                for j in range(i+1,length):
                    rate=p/Decimal(j-i)**alpha
                    mask=(1<<j)-(1<<i)
                    vec=[(1-rate)*v+rate*vec[q^mask] for q,v in enumerate(vec)]
            i=(length-2-r)//2
            w,v=1<<(i+r),1<<i
            logp=[x.ln() for x in vec]
            ref=sum(x*(logp[q^w]+logp[q^v]-logp[q]-logp[q^w^v])**2 for q,x in enumerate(vec))
            tested=PairSpectrum.from_probabilities(probabilities(length,float(p),float(alpha)),w,v)
            high_precision.append(dict(L=length,p=p_text,alpha=float(alpha),r=r,
                                       reference_chi=float(ref),relative_error=abs(tested.chi/float(ref)-1)))
    result["decimal55_full_channel_checks"]=high_precision
    (out/"logs"/"dyn_precision.json").write_text(json.dumps(result,indent=2,default=int)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("results"))
    args=parser.parse_args()
    base=args.out/"data"
    rows=fit_curves(read_table(base/"dyn_summary.csv"),read_table(base/"dyn_thresholds.csv"))
    with (base/"dyn_fits.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    audit(args.out)


if __name__=="__main__":
    main()
