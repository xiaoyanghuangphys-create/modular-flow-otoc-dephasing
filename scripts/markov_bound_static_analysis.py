"""Independent CMI tail models, geometry-matched size drift, and physical static plots."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize_scalar


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def series(out):
    paths=["quantum","classical","gaussian","noisy"]
    groups=defaultdict(dict)
    for tag in paths:
        path=out/"data"/f"static_{tag}.csv"
        if path.exists():
            for row in read(path):
                key=tuple(row[k] for k in ("model","param","L","geometry"))
                groups[key][int(row["b"])]=row
    return groups


def design_fit(x,y,model):
    """Fit logs. Each returned function predicts an unsampled buffer."""
    if model=="exponential":
        c,m=np.polynomial.polynomial.polyfit(x,y,1)
        return lambda z:c+m*z,(-m,0.,0.)
    if model=="power":
        c,m=np.polynomial.polynomial.polyfit(np.log(x),y,1)
        return lambda z:c+m*np.log(z),(0.,-m,0.)
    if model=="exp_times_power":
        mat=np.column_stack((np.ones(len(x)),x,np.log(x)))
        c,m,n=np.linalg.lstsq(mat,y,rcond=None)[0]
        return lambda z:c+m*z+n*np.log(z),(-m,-n,0.)
    if model=="stretched":
        def solve(h,z):
            c,m=np.polynomial.polynomial.polyfit(x**h,y,1)
            return c+m*z**h,-m
        val=minimize_scalar(lambda h:np.sum((solve(h,x)[0]-y)**2),
                            bounds=(.10,1.),method="bounded",options={"xatol":1e-8})
        h=min([.10,val.x,1.],key=lambda xh:sum((solve(xh,x)[0]-y)**2))
        return lambda z:solve(h,z)[0],(solve(h,x)[1],h,0.)
    # Parameterize plateau relative to the end of the observed training range.
    span=x-x[0]
    def predict(t,u):
        return np.logaddexp(t[0]-t[1]*(u-x[0]), y[-1]+t[2])
    c0=np.array([y[0],max(.01,(y[0]-y[-1])/max(span[-1],1)),-2.])
    res=least_squares(lambda t:predict(t,x)-y,c0,
            bounds=([-1000,0,-100],[100,500,0]),max_nfev=180)
    return lambda z:predict(res.x,z),(res.x[1],0.,y[-1]+res.x[2])


def analyze(out,cfg):
    groups=series(out); rates=[]; fits=[]; by_size=defaultdict(list)
    for (model,par,L,geo),pts in groups.items():
        common=dict(model=model,param=par,L=L,geometry=geo)
        for b,row in sorted(pts.items()):
            by_size[model,par,geo,b,row["a"],row["c"]].append(row)
            if b-1 not in pts:continue
            prev=pts[b-1]; valid=int(row["CMI_resolved"])*int(prev["CMI_resolved"])
            y,z=float(row["CMI"]),float(prev["CMI"])
            err=float(row["floor"])/y+float(prev["floor"])/z if valid else np.nan
            rates.append(dict(**common,b_lo=b-1,b_hi=b,kappa=np.log(z/y) if valid else np.nan,
                              log_floor_proxy=err,valid=valid))
        # Shorter, full-width Gibbs chains provide a G1 shape diagnostic, not a bulk limit.
        for lo,hi in cfg["fit_windows"]:
            test=[b for b in [hi+1,hi+2] if b in pts and int(pts[b]["CMI_resolved"])]
            if hi>max(pts) or lo<min(pts):continue
            train=np.arange(lo,hi+1);valid=all(i in pts and int(pts[i]["CMI_resolved"]) for i in train)
            for form in ["exponential","exp_times_power","stretched","power","plateau_plus_exp"]:
                outrow=dict(**common,form=form,lo=lo,hi=hi,n_test=len(test),status="unresolved_floor",
                         rate=np.nan,power_or_stretch=np.nan,log_plateau=np.nan,train_log_rmse=np.nan,
                         held_log_rmse=np.nan)
                if valid:
                    y=np.log([float(pts[i]["CMI"]) for i in train])
                    fn,params=design_fit(train,y,form)
                    ytest=np.log([float(pts[i]["CMI"]) for i in test])
                    val=np.sqrt(np.mean((fn(np.array(test))-ytest)**2)) if test else np.nan
                    outrow.update(rate=params[0],power_or_stretch=params[1],log_plateau=params[2] if form=="plateau_plus_exp" else np.nan,
                                train_log_rmse=np.sqrt(np.mean((fn(train)-y)**2)),held_log_rmse=val,
                                status="held_out" if test else "no_resolved_holdout")
                fits.append(outrow)
    drift=[]
    for (model,par,geo,b,a,c),rows in by_size.items():
        rows.sort(key=lambda r:float(r["L"]))
        for left,right in zip(rows,rows[1:]):
            u,v=float(left["CMI"]),float(right["CMI"])
            good=int(left["CMI_resolved"])*int(right["CMI_resolved"])
            drift.append(dict(model=model,param=par,geometry=geo,b=b,a=a,c=c,L_from=left["L"],L_to=right["L"],
                         cmi_from=u,cmi_to=v,log_ratio=np.log(v/u) if good else np.nan,resolved=good))
    data=out/"data"
    save(data/"static_effective.csv",rates)
    save(data/"static_window_fits.csv",fits)
    save(data/"static_size_drift.csv",drift)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, NullFormatter, ScalarFormatter
    groups=series(out)
    dest=out/"figures";dest.mkdir(parents=True,exist_ok=True)
    models=[("tilted","beta=1","Tilted Gibbs, β = 1"),
            ("integrable","beta=1","Transverse Gibbs, β = 1"),
            ("PL","p=0.2;alpha=1.75","Power-law channel, p = .2, α = 1.75"),
            ("NN","p=0.2","Nearest-neighbor channel, p = .2")]
    if any(k[0]=="noisy_circuit" for k in groups):
        pars=sorted({k[1] for k in groups if k[0]=="noisy_circuit"})
        p="noise=0.35" if "noise=0.35" in pars else pars[0]
        models.append(("noisy_circuit",p,"Noisy circuit, "+p.replace("="," = ")))
    palette={"G1":"#A33F28","G2_1":"#206C94","G2_2":"#458153","G3":"#795995"}
    for model,par,title in models:
        subset={(L,g):v for (m,p,L,g),v in groups.items() if m==model and p==par}
        if not subset:continue
        largest=max([L for L,g in subset if g=="G1"],key=float)
        bulk=max([L for L,g in subset if g=="G2_1"],key=float)
        basis=[(largest,"G1"),(bulk,"G2_1"),(largest if model=="integrable" else bulk,"G2_2"),(largest,"G3")]
        fig,axes=plt.subplots(2,3,figsize=(11,5.5),layout="constrained")
        for idx,(L,g) in enumerate(basis):
            if (L,g) not in subset:continue
            pts=subset[L,g]; bs=np.array(sorted(pts)); co=palette[g]
            y=np.array([float(pts[b]["CMI"]) for b in bs]); ok=np.array([int(pts[b]["CMI_resolved"])>0 for b in bs])
            mi=np.array([float(pts[b]["MI"]) for b in bs]); mi=np.where(mi>1e-13,mi,np.nan)
            name=f"{g.replace('_',' ')}, L = {L}" if L!="inf" else g.replace("_"," ")+", bulk"
            if model=="NN":mi[:]=np.nan
            for j in range(3):
                ax=axes[0,j]
                ax.plot(bs[ok],y[ok],".-",c=co,lw=1.25,ms=4,label=name)
                if np.any(~ok):ax.plot(bs[~ok],[float(pts[b]["floor"]) for b in bs[~ok]],"x",ms=3,c=co)
                if model!="NN": ax.plot(bs,mi,":",c=co,lw=1.)
            kvalid=ok[:-1]&ok[1:]
            k=np.log(y[:-1][kvalid]/y[1:][kvalid])
            axes[1,0].plot(bs[1:][kvalid],k,".-",c=co,lw=1.1,ms=4)
        if model=="integrable":
            from modular_otoc.markov_gaussian import exact_markov_rate
            axes[1,0].axhline(exact_markov_rate(1),ls="--",c="#555",lw=1,label="exact uniform rate")
            axes[1,0].legend(fontsize=7)
        sizes=sorted({L for L,g in subset if g=="G2_1"},key=float)
        sizes=[sizes[i] for i in sorted({0,max(0,len(sizes)//2),len(sizes)-1})]
        for L,co in zip(sizes,["#B57F32","#89658E","#246C83"]):
            pair=subset[L,"G2_1"]; b=[k for k in sorted(pair) if int(pair[k]["CMI_resolved"])]
            axes[1,1].plot(b,[float(pair[k]["CMI"]) for k in b],".-",lw=1.25,ms=4,c=co,label="bulk" if L=="inf" else f"L = {L}")
        axes[1,1].legend(fontsize=7)
        last=max(subset[bulk,"G2_1"])
        bmatch=min(3,last)
        num_sizes=[L for L,g in subset if g=="G2_1" and L!="inf" and bmatch in subset[L,g]]
        num_sizes=sorted(num_sizes,key=float)
        if num_sizes:
            axes[1,2].plot([int(L) for L in num_sizes],[float(subset[L,"G2_1"][bmatch]["CMI"]) for L in num_sizes],".-",c="#246C83")
        if ("inf","G2_1") in subset:
            axes[1,2].axhline(float(subset["inf","G2_1"][bmatch]["CMI"]),ls="--",c="#6D6D6D",label="infinite exterior")
            axes[1,2].legend(fontsize=7)
        for j in [1,2]:axes[0,j].set_yscale("log")
        axes[0,2].set_xscale("log")
        axes[1,1].set_yscale("log")
        axes[1,2].ticklabel_format(axis="y",style="sci",scilimits=(-2,2),useOffset=False,useMathText=True)
        axes[1,2].yaxis.set_major_locator(MaxNLocator(4))
        axes[1,2].xaxis.set_major_locator(MaxNLocator(4,integer=True))
        if num_sizes:
            vals=[float(subset[L,"G2_1"][bmatch]["CMI"]) for L in num_sizes]
            average=np.mean(vals)
            if average>0 and np.ptp(vals)<.01*average:
                axes[1,2].set_ylim(.99*average,1.01*average)
        max_b=max(max(v) for v in subset.values())
        axes[0,2].set_xticks([t for t in [1,2,4,8,16,32] if t<=max_b])
        axes[0,2].xaxis.set_major_formatter(ScalarFormatter())
        axes[0,2].xaxis.set_minor_formatter(NullFormatter())
        axes[0,0].set_title("Linear");axes[0,1].set_title("Semilog");axes[0,2].set_title("Log–log")
        axes[1,0].set_title("Adjacent-buffer CMI rate");axes[1,1].set_title("Fixed end widths 1");axes[1,2].set_title(f"Size convergence, widths (1,{bmatch},1)")
        for ax in axes.flat:
            ax.set_xlabel("Buffer b (sites)");ax.grid(alpha=.14)
        axes[1,2].set_xlabel("Chain length L (sites)")
        axes[1,0].set_ylabel("Inverse length (sites⁻¹)")
        for ax in [*axes[0,:],axes[1,1],axes[1,2]]:ax.set_ylabel("Information (nats)")
        axes[0,0].legend(fontsize=6)
        fig.suptitle(title+"  •  CMI solid, MI dotted, resolution floor ×" if model!="NN" else title+"  •  CMI solid, MI exactly zero")
        for ext in ["png","pdf"]:
            fig.savefig(dest/f"static_{model}.{ext}",dpi=155,metadata={"CreationDate":None} if ext=="pdf" else None)
        plt.close(fig)

    data=out/"data"
    if not (data/"static_gaussian.csv").exists():return
    rows=read(data/"static_gaussian.csv")
    chosen=max(int(v["L"]) for v in rows)
    run=defaultdict(dict)
    for v in rows:
        if int(v["L"])==chosen and v["geometry"]=="G2_1":
            run[float(v["param"].split("=")[1])][int(v["b"])]=v
    temperatures=sorted(run)
    fig,axes=plt.subplots(1,3,figsize=(11,3.6),layout="constrained")
    colors=["#993B32","#B5882F","#276886"]
    for beta,color in zip([.1,.4,1.],colors):
        if beta not in run:continue
        d=run[beta];bs=np.array(sorted(d))
        cmi=np.array([float(d[b]["CMI"]) for b in bs])
        exact=float(d[bs[0]]["exact_kappa"])
        label=f"β = {beta:g}"
        axes[0].plot(bs,np.log10(cmi),".-",ms=3,color=color,label=label)
        rate=-np.diff(np.log(cmi))
        axes[1].plot(bs[1:],rate-exact,".-",ms=3,color=color,label=label)
    ref=read(data/"static_precision.csv") if (data/"static_precision.csv").exists() else []
    points=[z for z in ref if z["model"]=="integrable" and int(z["L"])==16]
    if points:
        axes[0].scatter([int(z["b"]) for z in points],[np.log10(float(z["cmi_reference"])) for z in points],s=38,facecolor="none",edgecolor="#222",label="82 digits, L = 16",zorder=4)
    from modular_otoc.markov_gaussian import exact_markov_rate
    if len(temperatures)>1:
        domain=np.geomspace(min(temperatures),max(temperatures),80)
        axes[2].plot(domain,[1/exact_markov_rate(x) for x in domain],color="#222",label="Exact thermodynamic")
    for b,m,col in [(4,"x","#A23E36"),(12,"+","#989D29"),(26,"o","#337599")]:
        points=[(beta,1/np.log(float(run[beta][b-1]["CMI"])/float(run[beta][b]["CMI"]))) for beta in temperatures if b in run[beta]]
        if points:
            x,y=zip(*points);axes[2].plot(x,y,m,color=col,mfc="none",label=f"Local slope b = {b}",ms=5)
    axes[0].set(xlabel="Buffer b (sites)",ylabel="log₁₀ CMI (nats)",title="Physical spin CMI")
    axes[1].set(xlabel="Buffer b (sites)",ylabel="Local rate − exact rate (sites⁻¹)",title="Convergence in buffer")
    axes[2].set(xlabel="Inverse temperature βJ",ylabel="Markov length (sites)",title="Independent static length",xscale="log")
    for ax in axes:
        ax.grid(alpha=.18)
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=7)
    fig.suptitle(f"Transverse-field Gibbs chain, g = 1.05, single-site ends, L = {chosen}")
    for ext in ["png","pdf"]:
        fig.savefig(dest/f"static_exact_rates.{ext}",dpi=155,metadata={"CreationDate":None} if ext=="pdf" else None)
    plt.close(fig)
