"""Regenerate dynamical figures including the static/dynamical comparison."""
import argparse
import os
import tempfile
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR",str(Path(tempfile.gettempdir())/"modular-flow-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from analyze_dynamics import read_table,subset,col


MODEL_COLORS={"1.25":"#00796b","1.75":"#3e5aa9","2.5":"#c25537","NN":"#494949"}
DIST_COLORS=["#03655e","#296da5","#8955a0","#c35a2e"]


class Figures:
    def __init__(self,out):
        data=out/"data"
        self.out=out/"figures"
        self.out.mkdir(exist_ok=True)
        self.s=read_table(data/"dyn_summary.csv")
        self.t=read_table(data/"dyn_thresholds.csv")
        self.h=read_table(data/"dyn_histograms.csv")
        self.static=read_table(data/"static_spin.csv")
        self.info=read_table(data/"static_information.csv")
        with np.load(data/"dyn_curves_L16.npz") as data16:
            self.time=data16["times"]
            self.obs=list(data16["observables"])
            self.curves=data16["curves"]

    def curve(self,row,obs):
        return self.curves[int(row["curve_row"]),self.obs.index(obs)]

    def global_rows(self,p=.2,model="1.75",**kw):
        return subset(self.s,kind="global",L=16,model=model,p=p,placement="center",**kw)

    def save(self,fig,name):
        fig.savefig(self.out/f"dyn_{name}.png",dpi=165,facecolor="white")
        fig.savefig(self.out/f"dyn_{name}.pdf",facecolor="white",metadata={"CreationDate":None})
        plt.close(fig)

    def curvature(self):
        fig,axes=plt.subplots(2,3,figsize=(10.2,6),layout="constrained",sharex="col")
        for k,title in enumerate(["Linear","Semilog","Log–log"]):
            axes[0,k].set_title(title)
            for ax,field,lab in zip(axes[:,k],["chi","chi_reg"],[r"$C''(0)$",r"$D''(0)$"]):
                for model,color in MODEL_COLORS.items():
                    if model=="NN" and k>0:
                        continue
                    rows=self.global_rows(model=model)
                    ax.plot(col(rows,"r"),col(rows,field),".-",color=color,label=model)
                if k>0:
                    ax.set_yscale("log")
                if k==2:
                    ax.set_xscale("log")
                if k==0:
                    ax.set_ylabel(lab)
            axes[1,k].set_xlabel("Bond separation r")
        axes[0,0].legend(title=r"$\alpha$ / NN",fontsize=8)
        fig.suptitle("Global neutral bonds   ·   L = 16, p = 0.20")
        self.save(fig,"curvature")

    def phases(self):
        fig,axes=plt.subplots(2,3,figsize=(10.4,5.6),layout="constrained")
        for k,p in enumerate([.02,.2,.4]):
            for j,r in enumerate([2,10]):
                ax=axes[j,k]
                row=self.global_rows(p=p,r=r)[0]
                for weight,color,lab in [("P",DIST_COLORS[1],"State P"),("reg",DIST_COLORS[3],"Regulated")]:
                    rows=subset(self.h,model="1.75",p=p,r=r,weight=weight)
                    edges=np.r_[col(rows,"left"),rows[-1]["right"]]
                    ax.stairs(col(rows,"mass"),edges,color=color,label=lab)
                ax.set(title=f"p = {p:.2f}   ·   r = {r}",xlabel=r"Signed $\Delta K$")
                if k==0: ax.set_ylabel("Probability per bin")
                ax.text(.5,.96,f"Top 1% of P mass\n{100*row['P_top1_share']:.1f}% of curvature",
                        ha="center",va="top",transform=ax.transAxes,fontsize=7.3)
        axes[0,0].legend(loc="center left",fontsize=7)
        fig.suptitle(r"Phase differences of global neutral bonds   ·   $L=16$, $\alpha=1.75$")
        self.save(fig,"phases")

    def maps(self):
        fig,axes=plt.subplots(2,2,figsize=(9.2,6.2),layout="constrained",sharex=True,sharey=True)
        rows=self.global_rows()
        ix=self.time>=.01
        for ax,obs,title in zip(axes.flat,["C","D","raw","connected"],
                                [r"Squared commutator $C$",r"Baseline-normalized decay $D$",
                                 r"Raw regulated OTOC $\mathcal{O}$",r"Connected OTOC $\mathcal{O}-a_W a_V$"]):
            matrix=np.stack([self.curve(q,obs)[ix] for q in rows])
            params=dict(cmap="viridis",vmin=0,vmax=2) if obs in ["C","D"] else dict(cmap="RdBu_r")
            if obs not in ["C","D"]:
                lim=np.max(np.abs(matrix))
                params.update(vmin=-lim,vmax=lim)
            m=ax.pcolormesh(self.time[ix],col(rows,"r"),matrix,shading="nearest",**params)
            ax.set_xscale("log")
            ax.set_title(title)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
            fig.colorbar(m,ax=ax,shrink=.85)
        for ax in axes[-1,:]: ax.set_xlabel("Modular time s")
        for ax in axes[:,0]: ax.set_ylabel("Bond separation r")
        fig.suptitle(r"Global neutral bonds   ·   $L=16$, $p=0.20$, $\alpha=1.75$")
        self.save(fig,"maps")

    def profiles(self):
        fig,axes=plt.subplots(2,2,figsize=(9.2,6.0),layout="constrained")
        rows=self.global_rows()
        for r,color in zip([2,4,6,10],DIST_COLORS):
            row=self.global_rows(r=r)[0]
            for ax,obs in [(axes[0,0],"C"),(axes[0,1],"D")]:
                ix=self.time>=.01
                ax.semilogx(self.time[ix],self.curve(row,obs)[ix],color=color,label=f"r={r}")
                ax.set(xlabel="Modular time s",ylabel=obs)
        axes[0,0].legend(ncol=2,fontsize=8)
        for s,color in zip([1,4,16,64],DIST_COLORS):
            t=np.flatnonzero(self.time==s)[0]
            axes[1,0].plot(col(rows,"r"),[self.curve(q,"C")[t] for q in rows],".-",color=color,label=f"s={s}")
        axes[1,0].set(xlabel="Bond separation r",ylabel="C")
        axes[1,0].legend(fontsize=8,ncol=2)
        x=col(rows,"r")
        ax=axes[1,1]
        ax.plot(x,col(rows,"baseline"),"o-",ms=3,color=DIST_COLORS[1],label=r"$\mathcal{O}(0,r)$")
        ax.plot(x,col(rows,"a_w")*col(rows,"a_v"),"--",color=DIST_COLORS[3],label=r"$a_Wa_V$")
        ax.set(xlabel="Bond separation r",ylabel="Static OTOC terms")
        ax.legend(fontsize=9)
        fig.suptitle(r"Global neutral bonds   ·   $L=16$, $p=0.20$, $\alpha=1.75$")
        self.save(fig,"profiles")

    def fronts(self):
        fig,axes=plt.subplots(2,3,figsize=(11.5,6.2),layout="constrained")
        for n,obs in enumerate(["C","D"]):
            ax=axes[n,0]
            for eta,color in zip([.01,.1,.3],DIST_COLORS):
                rows=subset(self.t,kind="global",L=16,model="1.75",p=.2,obs=obs,
                            placement="center",eta=eta,status="bracket")
                ax.loglog(col(rows,"r"),col(rows,"hi"),".-",color=color,label=fr"$\eta={eta:g}$")
            ax.set(xlabel="Bond separation r",ylabel=f"{obs} threshold time")
            if n==0: ax.legend(fontsize=8)
            for k,p in enumerate([.02,.2]):
                ax=axes[n,k+1]
                for r,color in zip([2,4,6,10],DIST_COLORS):
                    row=self.global_rows(p=p,r=r)[0]
                    scaled=self.time*np.sqrt(row["chi" if obs=="C" else "chi_reg"])
                    ix=(scaled>=.01)&(scaled<=12)
                    ax.loglog(scaled[ix],self.curve(row,obs)[ix],color=color,label=f"r={r}")
                x=np.geomspace(.012,1.2,45)
                ax.plot(x,.5*x*x,"--",color="#444444",lw=1,label=r"$x^2/2$")
                ax.set(xlabel="Time × RMS phase difference",ylabel=obs,ylim=(4e-5,2.5))
                if n==0: ax.set_title(f"p = {p:.2f}")
            if n==0: axes[n,1].legend(fontsize=7,ncol=2)
        axes[0,0].set_title("p = 0.20")
        fig.suptitle(r"Global neutral bonds   ·   $L=16$, $\alpha=1.75$")
        self.save(fig,"fronts")

    def clocks(self):
        fig,axes=plt.subplots(1,2,figsize=(8.6,3.5),layout="constrained",sharey=True)
        for p,color in zip([.02,.1,.2,.3,.4,.48],plt.colormaps["plasma"](np.linspace(.08,.85,6))):
            row=self.global_rows(p=p,r=6)[0]
            t=self.time[1:]
            for ax,clock in zip(axes,[1.,row["omega_w"]]):
                ax.semilogx(t*clock,self.curve(row,"C")[1:],color=color,label=f"{p:.2f}")
        axes[0].set(xlabel="Raw modular time s",ylabel="Squared commutator C",xlim=(.01,1100))
        axes[1].set(xlabel=r"Local-clock time $s\,\Omega_W$",xlim=(.01,4000))
        axes[0].legend(title="p",ncol=2,fontsize=7)
        fig.suptitle(r"Global neutral bonds   ·   $L=16$, $\alpha=1.75$, $r=6$")
        self.save(fig,"clocks")

    def subsystem(self):
        fig,axes=plt.subplots(2,3,figsize=(10.4,6.4),layout="constrained")
        for n,model in enumerate(["NN","1.75"]):
            base=dict(kind="subsystem",model=model,p=.2,r=2)
            for width,color in zip([4,6,8,12],DIST_COLORS):
                row=subset(self.s,**base,L=16,width=width,placement="center")[0]
                axes[n,0].semilogx(self.time[1:],self.curve(row,"C")[1:],color=color,label=f"|R|={width}")
            axes[n,0].set(xlabel="Modular time s",ylabel=f"{model}   ·   C",xlim=(.005,200))
            for place,color,lab in zip(["center","edge","chain_edge"],DIST_COLORS,
                                      ["Window center","Window edge","Physical end"]):
                rows=subset(self.s,**base,L=16,placement=place)
                axes[n,1].semilogy(col(rows,"width"),col(rows,"chi"),".-",color=color,label=lab)
                rows=subset(self.s,**base,width=6,placement=place)
                axes[n,2].semilogy(col(rows,"L"),col(rows,"chi"),".-",color=color,label=lab)
            axes[n,1].set(xlabel="Window width |R|",ylabel=r"$C''(0)$")
            axes[n,2].set(xlabel="Full chain size L",ylabel=r"$C''(0)$")
        axes[0,0].set_title("Centered pair, L = 16")
        axes[0,1].set_title("Move probes, L = 16")
        axes[0,2].set_title("Grow exterior, |R| = 6")
        axes[0,0].legend(fontsize=7,ncol=2)
        axes[0,1].legend(fontsize=7)
        fig.suptitle("Single-site Z under subsystem modular flow   ·   p = 0.20, r = 2")
        self.save(fig,"subsystem")

    def joint(self):
        fig,axes=plt.subplots(2,3,figsize=(10.4,6.0),layout="constrained",sharex=True)
        for model,color in MODEL_COLORS.items():
            rows=subset(self.static,L=16,alpha=model,r=8)
            rows.sort(key=lambda q:q["p"])
            axes[0,0].plot(col(rows,"p"),col(rows,"root_fidelity"),".-",color=color,label=model)
            axes[0,1].plot(col(rows,"p"),col(rows,"renyi2"),".-",color=color)
            rows=subset(self.info,L=16,alpha=model,geometry="G1",b=4)
            rows.sort(key=lambda q:q["p"])
            axes[0,2].plot(col(rows,"p"),col(rows,"cmi"),".-",color=color)
            rows=subset(self.info,L=16,alpha=model,geometry="G2",a=2,b=4)
            rows.sort(key=lambda q:q["p"])
            if model!="NN":
                use=[q for q in rows if not q["mi_exact_zero"]]
                axes[1,0].semilogy(col(use,"p"),col(use,"mi"),".-",color=color)
            rows=subset(self.s,kind="global",L=16,model=model,r=6,placement="center")
            use=[q for q in rows if not q["frozen_theorem"]]
            if use: axes[1,1].semilogy(col(use,"p"),col(use,"chi"),".-",color=color)
            rows=subset(self.t,kind="global",L=16,model=model,r=6,placement="center",eta=.1,obs="C")
            use=[q for q in rows if q["status"]=="bracket"]
            if use: axes[1,2].semilogy(col(use,"p"),col(use,"hi"),".-",color=color)
            censored=[q for q in rows if q["status"]=="no_crossing_in_window"]
            if censored: axes[1,2].scatter(col(censored,"p"),[1024]*len(censored),marker="^",c=color,s=23)
        for ax,title in zip(axes.flat,[r"Root fidelity $r=8$",r"Normalized Rényi-2, $r=8$",
            r"G1 conditional MI, $b=4$ (nats)",r"G2 ordinary MI, $b=4$ (nats)",
            r"Global $C''(0)$, $r=6$",r"Global $s_{0.1}$, $r=6$"]):
            ax.set_title(title)
        for ax,label in zip(axes[1],["","NN and p=½: zero",""]):
            ax.set_xlabel("Pair noise p")
            if label: ax.text(.05,.06,label,transform=ax.transAxes,fontsize=7)
        axes[1,0].text(.05,.06,"NN and endpoints: zero",transform=axes[1,0].transAxes,fontsize=7)
        axes[1,2].text(.04,.95,"△ exceeds time window",va="top",transform=axes[1,2].transAxes,fontsize=7)
        axes[0,0].legend(title=r"$\alpha$ / NN",fontsize=7)
        fig.suptitle("Static diagnostics and global neutral modular dynamics   ·   L = 16")
        self.save(fig,"joint")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("results"))
    args=parser.parse_args()
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titlesize":10,"legend.frameon":False,"lines.linewidth":1.45,
                         "figure.titlesize":13,"pdf.fonttype":42})
    figures=Figures(args.out)
    for name in ["curvature","phases","maps","profiles","fronts","clocks","subsystem","joint"]:
        getattr(figures,name)()


if __name__=="__main__":
    main()
