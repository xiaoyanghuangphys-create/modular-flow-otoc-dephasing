"""Regenerate PL geometry, clock, spectrum, finite-size and threshold comparisons."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR","/tmp/modular-transition-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
COLORS={"interlaced":"#007464","nested":"#bc5634","noninterlaced":"#6155a5",
        "one_overlap":"#357bb1","local":"#555d68","fixed_overlap":"#ab7c1f"}
MAIN=["interlaced","nested","noninterlaced"]


def read(path):
    with path.open() as handle:
        raw=list(csv.DictReader(handle))
    for row in raw:
        for key,val in row.items():
            try: row[key]=float(val)
            except (ValueError,TypeError): pass
    return raw


def subset(rows,**where):
    return [row for row in rows if all(row[key]==value for key,value in where.items())]


def col(rows,key):
    return np.array([row[key] for row in rows])


def table(path,rows):
    with path.open("w",newline="") as handle:
        w=csv.DictWriter(handle,rows[0],lineterminator="\n")
        w.writeheader(); w.writerows(rows)


class Figures:
    def __init__(self,out):
        self.out=out
        self.rows=read(out/"data/pl_summary.csv")
        self.arr=read(out/"data/pl_arrivals.csv")
        self.big=read(out/"data/pl_size_extension.csv")
        with np.load(out/"data/pl_curves.npz") as bundle:
            self.t=bundle["times"];self.names=list(bundle["labels"]);self.curves=bundle["curves"]
        self.files=[]
        self.cross=read(ROOT/"results/data/static_crossings.csv")
        (out/"figures").mkdir(parents=True,exist_ok=True)

    def curve(self,row,obs):
        return self.curves[int(row["row"]),self.names.index(obs)]

    def value(self,row,obs,t):
        return self.curve(row,obs)[np.flatnonzero(self.t==t)[0]]

    def save(self,fig,name):
        stem="pl_"+name
        for ext in ["png","pdf"]:
            fig.savefig(self.out/f"figures/{stem}.{ext}",dpi=170,
                        metadata={"CreationDate":None} if ext=="pdf" else None)
        plt.close(fig)
        self.files.append(stem)

    def geometry(self):
        fig, axes=plt.subplots(2,3,figsize=(11,6.3),layout="constrained")
        for fam in MAIN+["one_overlap","local","fixed_overlap"]:
            selected=subset(self.rows,L=20,alpha=1.75,p=.08,family=fam,placement="center")
            for ax,obs,ylabel in zip(axes.flat,["baseline","raw","connected","loss","D","C"],
                  ["Static baseline","Raw OTOC","Connected OTOC","Absolute loss","Normalized loss D","Squared commutator C"]):
                y=col(selected,obs) if obs=="baseline" else [self.value(q,obs,1) for q in selected]
                ax.plot(col(selected,"r"),y,".-",lw=1.4,ms=5,color=COLORS[fam],label=fam.replace("_"," "))
                ax.set(xlabel="Geometry scale r (sites)",ylabel=ylabel,xticks=[1,2,3,4,5])
        axes[0,0].legend(fontsize=7,ncol=2)
        fig.suptitle("Global neutral strings   ·   L = 20, α = 1.75, p = 0.08, s = 1")
        self.save(fig,"geometry")

    def clock(self):
        fig,axes=plt.subplots(2,3,figsize=(11.1,6.2),layout="constrained")
        for rr,alpha in enumerate([1.25,1.75]):
            for fam in MAIN:
                z=sorted(subset(self.rows,L=16,alpha=alpha,family=fam,placement="center",r=2),key=lambda q:q["p"])
                dyn=[q for q in z if q["p"]<.5]
                axes[rr,0].semilogy(col(dyn,"p"),col(dyn,"chi_reg"),".-",color=COLORS[fam],label=fam)
                axes[rr,1].plot(col(dyn,"p"),col(dyn,"D_unit_clock"),".-",color=COLORS[fam])
            for f,key in [("Matched-product field","reg_ref_m2"),("Residual","reg_residual_m2"),
                           ("Total","chi_reg")]:
                sel=sorted(subset(self.rows,L=16,alpha=alpha,placement="center",family="interlaced",r=2),key=lambda q:q["p"])
                use=[q for q in sel if q["p"]<.5]
                axes[rr,2].semilogy(col(use,"p"),col(use,key),".-",label=f)
            for ax in axes[rr]:
                for data in subset(self.cross,alpha=alpha,L_small=16,L_large=20):
                    ax.axvspan(data["bracket_lo"],data["bracket_hi"],alpha=.18,
                               color="#4889bf" if data["observable"]=="root_fidelity" else "#bd6653",lw=0)
                ax.set_xlabel(f"Nearest-bond error p (α = {alpha:g})")
        axes[0,0].set_title("Raw curvature")
        axes[0,1].set_title("One-cut clock")
        axes[0,2].set_title("Interlaced phase decomposition")
        for a in axes[:,0]: a.set_ylabel("Regulated curvature")
        for a in axes[:,1]: a.set_ylabel(r"$D(s=1/\Omega_{\rm cut})$")
        for a in axes[:,2]: a.set_ylabel("Second moment (same weights)")
        axes[0,0].legend(fontsize=8);axes[0,2].legend(fontsize=8)
        fig.suptitle("Fixed geometry r = 2, L = 16   ·   bands from root fidelity (blue) and Rényi-2 (red)")
        self.save(fig,"clock")

    def fixed(self):
        fig,axes=plt.subplots(2,3,figsize=(11.1,6.0),layout="constrained")
        for p,c in [(.01,"#4260a1"),(.08,"#257567"),(.2,"#b65439"),(.4,"#9a6687")]:
            for j,fam in enumerate(["fixed_overlap","fixed_union"]):
                field="n" if j==0 else "k"
                z=sorted(subset(self.rows,L=20,alpha=1.75,p=p,placement="center",family=fam),key=lambda row:row[field])
                for i,key in enumerate(["baseline","chi_reg"]):
                    ax=axes[i,j]
                    ax.plot(col(z,field),col(z,key),".-",color=c,label=f"{p:g}")
                    ax.set_xlabel("Union n, fixed k = 1" if j==0 else "Overlap k, fixed n = 6")
                    if i: ax.set_yscale("log")
            for i,obs in enumerate(["D","C"]):
                ax=axes[i,2]
                z=subset(self.rows,L=20,alpha=1.75,p=p,placement="center",family="interlaced",r=2)[0]
                ax.semilogx(self.t[1:],self.curve(z,obs)[1:],color=c,label=f"{p:g}")
                ax.set(xlabel="Raw modular time s",ylabel=obs,xlim=(.01,256))
        for j in [0,1]:
            axes[0,j].set_ylabel("Regulated baseline"); axes[1,j].set_ylabel("Regulated curvature")
        axes[0,0].legend(title="p",fontsize=8,ncol=2)
        axes[0,2].set_title("Interlaced, r = 2")
        fig.suptitle("Control for union and overlap   ·   centered global strings, L = 20, α = 1.75")
        self.save(fig,"fixed")

    def distribution(self):
        fig,axes=plt.subplots(2,3,figsize=(11.3,6.0),layout="constrained")
        with np.load(self.out/"data/pl_spectra.npz") as detail:
            for j,p in enumerate([.01,.1,.4]):
                z=subset(self.rows,L=12,alpha=1.75,p=p,family="interlaced",r=2,placement="center")[0]
                d,wplus,wminus,reg,ref=detail["row_"+str(int(z["row"]))]
                span=np.abs(d).max()
                bins=np.linspace(-span,span,50); signed=np.r_[d,-d]
                for weights,name,color in [(np.r_[wplus,wminus],"State P","#b65439"),(np.tile(reg*.5,2),"Regulated","#296f85")]:
                    y,edges=np.histogram(signed,bins=bins,weights=weights)
                    axes[0,j].stairs(y,edges,color=color,label=name)
                ax=axes[0,j]; ax.set(xlabel="Signed modular phase difference",ylabel="Mass per bin",title=f"p = {p:g}")
                ax=axes[1,j]
                x=self.t*np.sqrt(z["chi_reg"])
                use=(x>=.025)&(x<8)
                for obs,name,style,colr in [("coherence","Measured","-","#152e48"),("D_product","Product reference","--","#ad5233"),("D_gaussian","Gaussian from curvature",":","#348357")]:
                    yy=self.curve(z,obs)
                    ax.semilogx(x[use],(yy if obs=="coherence" else 1-yy)[use],style,color=colr,label=name)
                ax.set(xlabel=r"$s\sqrt{\chi_{\rm reg}}$",ylabel="Regulated coherence",ylim=(-1.05,1.05))
        axes[0,0].legend(fontsize=8);axes[1,0].legend(fontsize=7)
        fig.suptitle("Interlaced bilocals   ·   centered, L = 12, α = 1.75, r = 2")
        self.save(fig,"spectra")

    def sizes(self):
        fig,axes=plt.subplots(2,3,figsize=(11.1,6.3),layout="constrained")
        for j,alpha in enumerate([1.25,1.75,2.5]):
            p=.1 if alpha==1.25 else .2
            for fam in MAIN:
                for i,r in enumerate([1,2]):
                    ax=axes[i,j]
                    z=subset(self.rows,alpha=alpha,p=p,placement="center",family=fam,r=r)
                    z+=subset(self.big,alpha=alpha,p=p,family=fam,r=r)
                    z.sort(key=lambda a:a["L"])
                    ax.semilogy(col(z,"L"),col(z,"chi_reg"),".-",color=COLORS[fam],label=fam)
                    edge=subset(self.rows,alpha=alpha,p=p,placement="left",family=fam,r=r)
                    ax.semilogy(col(edge,"L"),col(edge,"chi_reg"),"x--",color=COLORS[fam],lw=.85,ms=4)
                    ax.set(xlabel="Full chain L",ylabel=f"Regulated curvature, r = {r}")
                    if i==0: ax.set_title(f"α = {alpha:g}, p = {p:g}")
        axes[0,0].legend(fontsize=7)
        fig.suptitle("Finite open chains at fixed separation   ·   centered (solid), pinned at left (dashed)")
        self.save(fig,"sizes")

    def thresholds(self):
        fig,axes=plt.subplots(2,3,figsize=(10.9,6.0),layout="constrained")
        for j,fam in enumerate(MAIN):
            z=subset(self.rows,L=20,alpha=1.75,p=.2,placement="center",family=fam)
            for i,obs in enumerate(["D","C"]):
                ax=axes[i,j]
                for eta,color in [(.05,"#26726a"),(.2,"#bb5438"),(.5,"#606db3")]:
                    lookup={int(a["row"]):a for a in self.arr if a["observable"]==obs and a["eta"]==eta}
                    trows=[lookup[int(d["row"])] for d in z]
                    ys=[q["hi"] for q in trows]
                    ax.semilogy(col(z,"r"),ys,".-",color=color,label=f"{eta:g}")
                    for pt,q in zip(z,trows):
                        if q["status"]=="no_crossing_in_window": ax.scatter(pt["r"],self.t[-1],marker="^",color=color,s=22)
                    ax.set(xlabel="Scale r",ylabel=f"{obs} first-crossing time",xticks=[1,2,3,4,5])
                if i==0: ax.set_title(fam)
        axes[0,0].legend(title="Threshold",fontsize=7)
        fig.suptitle("Global modular phase delays   ·   L = 20, α = 1.75, p = 0.20")
        self.save(fig,"thresholds")

    def predictions(self):
        records=[]
        for L in [12,16,20]:
            for alpha in [1.25,1.75,2.,2.5]:
                for fam in MAIN:
                    z=[d for d in subset(self.rows,L=L,alpha=alpha,family=fam,placement="center") if 0<d["p"]<.5]
                    for s in [.25,1.,4.]:
                        values=np.array([self.value(d,"D",s) for d in z])
                        for pred in ["matched_product","local_clock","Gaussian"]:
                            if pred=="local_clock":
                                guess=1-np.cos(2*s*col(z,"omega_cut"))**col(z,"k")
                            else:
                                guess=np.array([self.value(q,"D_product" if pred=="matched_product" else "D_gaussian",s) for q in z])
                            difference=guess-values
                            records.append(dict(L=L,alpha=alpha,family=fam,s=s,hypothesis=pred,N=len(z),
                                min_p=min(col(z,"p")),max_p=max(col(z,"p")),
                                MAE=np.abs(difference).mean(),RMSE=np.sqrt(np.mean(difference**2)),
                                max_absolute_error=np.max(np.abs(difference))))
        table(self.out/"data/pl_prediction_errors.csv",records)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"results/transition")
    args=parser.parse_args()
    plt.rcParams.update({"figure.dpi":115,"font.size":9,"axes.spines.top":False,
                         "axes.spines.right":False,"legend.frameon":False,"pdf.fonttype":42})
    figures=Figures(args.out)
    for name in ["geometry","clock","fixed","distribution","sizes","thresholds","predictions"]:
        getattr(figures,name)()
    print(figures.files)


if __name__=="__main__":
    main()
