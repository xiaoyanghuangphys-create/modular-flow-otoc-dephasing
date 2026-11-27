"""Exact NN arbitrary-string analytic sweep and scientific figures."""
import argparse
import csv
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from modular_otoc.nn_strings import field, first_D, log_cmi_two_site_blocks, spatial_lengths, string_values

CONFIG = ROOT/"configs/transition_nn.json"


def save_table(path, rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect(cfg, out):
    start=time.perf_counter()
    data=out/"data"
    data.mkdir(parents=True,exist_ok=True)
    config_p=cfg["scaling_noise"]
    time_rows,space_rows,scale_rows,threshold_rows,cmi_rows=[],[],[],[],[]
    for p in cfg["noise_time_series"]:
        for r in cfg["absolute_times_r"]:
            theta=np.linspace(0,2*np.pi,cfg["time_samples"])
            for y in theta:
                s=y/(4*field(p))
                time_rows.append(dict(p=p,r=r,s=s,local_time=y,**string_values(p,2*r,2*r,r,s)))
    save_table(data/"nn_time.csv",time_rows)
    u_min,u_max,n=cfg["scaling_u"]
    for p in config_p:
        for s in cfg["scaling_times"]:
            xi,xd,xraw=spatial_lengths(p,s)
            scale_rows.append(dict(p=p,s=s,h=field(p),mu=1-2*p,xi_M=xi,xi_D=xd,
                                   xi_raw=xraw,xi_baseline=xi/3,ratio=16*s*s*xd/xi,
                                   fixed_local_time=.25,xi_at_fixed_local_time=-1/np.log(np.cos(.25))))
            targets=np.r_[np.geomspace(u_min,u_max,n),cfg["extra_u"]]
            rs=np.unique(np.maximum(1,np.rint(xi*targets)).astype(np.int64))
            for r in rs:
                r=int(r)
                space_rows.append(dict(p=p,s=s,r=r,u=r/xi,xi_M=xi,**string_values(p,2*r,2*r,r,s)))
        xi=spatial_lengths(p,.15)[0]
        rs=sorted(set([1,2,4,8,16,32,64,128,256,512,1024,2048]+[max(1,round(y*xi)) for y in (.01,.1,1,10)]))
        for r in rs:
            for eta in cfg["thresholds"]:
                th=first_D(p,r,eta)
                vals=string_values(p,2*r,2*r,r,0.)
                threshold_rows.append(dict(p=p,r=r,eta=eta,xi_M=xi,s_eta=th,local_clock=4*field(p)*th,
                                       asymptotic=np.sqrt(-np.log1p(-eta)*xi/r)/4,
                                       chi=vals["chi"],chi_reg=vals["chi_reg"]))
    save_table(data/"nn_space.csv",space_rows)
    save_table(data/"nn_lengths.csv",scale_rows)
    save_table(data/"nn_thresholds.csv",threshold_rows)
    buffers=np.unique(np.maximum(1,2*np.rint(np.geomspace(1,cfg["cmi_max_buffer"],cfg["cmi_samples"])/2).astype(int)-1))
    # Fixed parity of n=b+1 allows direct prefactor comparisons.
    buffers=np.unique(np.r_[buffers,cfg["cmi_max_buffer"]])
    for p in cfg["cmi_noise"]:
        xi=spatial_lengths(p,.15)[0]
        for b in buffers:
            full,interior=log_cmi_two_site_blocks(b,p)
            ratio=(np.exp(interior-full)/((1-2*p)**4) if p<.5 else np.nan)
            cmi_rows.append(dict(p=p,b=b,xi_M=xi,MI=0.,log_full=full,log_interior=interior,
                                 interior_to_asymptotic_ratio=ratio,exact_interior_zero=int(p==.5)))
    save_table(data/"nn_cmi.csv",cmi_rows)
    geometries=[]
    for name,W,V in [("One-overlap",(2,3),(0,6)),("Interlaced",(0,4),(2,6)),("Nested",(0,6),(2,4)),("Disjoint",(0,2),(4,6))]:
        n=len(set(range(*W))|set(range(*V)))
        k=len(set(range(*W))&set(range(*V)))
        geometries.append(dict(geometry=name,W0=W[0],W1=W[1],V0=V[0],V1=V[1],union=n,overlap=k))
    save_table(data/"nn_geometry.csv",geometries)
    meta=dict(mode="deterministic exact analytic",python=platform.python_version(),numpy=np.__version__,
              scipy=scipy.__version__,platform=platform.system()+" "+platform.machine(),seed=None,
              elapsed_seconds=time.perf_counter()-start,
              peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=="darwin" else 1024),
              rows_by_table={"nn_time":len(time_rows),"nn_space":len(space_rows),"nn_lengths":len(scale_rows),
               "nn_thresholds":len(threshold_rows),"nn_cmi":len(cmi_rows),"nn_geometry":len(geometries)})
    (out/"logs").mkdir(parents=True,exist_ok=True)
    (out/"logs/nn_run.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps(meta,sort_keys=True))


def render(out):
    os.environ.setdefault("MPLCONFIGDIR","/tmp/modular-otoc-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "figure.dpi":140,"legend.frameon":False,"axes.axisbelow":True})
    data=out/"data"
    figs=out/"figures"
    figs.mkdir(parents=True,exist_ok=True)
    def rows(stem):
        return np.genfromtxt(data/("nn_"+stem+".csv"),delimiter=",",names=True,dtype=None,encoding="utf8")
    def save(fig,name):
        fig.savefig(figs/("nn_"+name+".png"),dpi=180,bbox_inches="tight")
        fig.savefig(figs/("nn_"+name+".pdf"),bbox_inches="tight",metadata={"CreationDate":None})
        plt.close(fig)
    colors=["#135e7d","#c35c20","#437f4f","#8a4673"]
    g=rows("geometry")
    fig,axs=plt.subplots(2,2,figsize=(8.2,3.65),layout="constrained")
    for ax,row in zip(axs.flat,g):
        ax.plot([0,6],[0,0],color="#818b90",lw=.8)
        ax.scatter(np.arange(7),np.zeros(7),s=13,facecolor="white",edgecolor="#818b90")
        for y,tag,col in [(.65,"W",colors[0]),(-.65,"V",colors[1])]:
            lo,hi=row[tag+"0"],row[tag+"1"]
            ax.plot([lo,hi],[y,y],color=col,lw=3)
            ax.vlines([lo,hi],min(y,0),max(y,0),color=col,lw=.8,ls=":")
            ax.scatter([lo,hi],[0,0],color=col,s=24)
            ax.text((lo+hi)/2,y*1.26,tag,ha="center",color=col,fontsize=8)
        ax.set(title=f"{row['geometry']}   ·   n = {row['union']}, k = {row['overlap']}",
               xlim=(-.25,6.25),ylim=(-1.05,1.05),xticks=range(7),yticks=[])
        ax.tick_params(axis="x",length=0)
        ax.spines[["bottom","left"]].set_visible(False)
    fig.supxlabel("Physical site  (segments run across the flipped dual cuts)",fontsize=9)
    save(fig,"geometry")
    t,x=rows("time"),rows("space")
    fig,axes=plt.subplots(2,3,figsize=(11,5.65),layout="constrained")
    for r,col in [(3,colors[0]),(4,colors[1])]:
        z=t[(t["p"]==.4)&(t["r"]==r)]
        for ax,cols in zip(axes[0],[(("raw","raw","-"),("connected","connected","--")),
                                    (("delta_F","ΔF","-"),),(("D","D","-"),("C","C","--"))]):
            for key,label,ls in cols:
                ax.plot(z["s"],z[key],ls,color=col,label=f"{label}, r={r}")
    for si,col in zip([.15,.35,.75],colors):
        z=x[(x["p"]==.4)&(x["s"]==si)&(x["u"]<=4.1)]
        for ax,key in zip(axes[1],["raw","delta_F","coherence"]):
            ax.plot(z["r"],z[key],color=col,label=f"s={si:g}",lw=1.5)
            ax.set_xscale("log")
    for ax,title in zip(axes[0],["Raw and connected","Unnormalized loss","Normalized losses"]):
        ax.set(title=title,xlabel="Modular time s"); ax.legend(fontsize=7,ncol=2); ax.grid(alpha=.18)
    for ax,label in zip(axes[1],["Raw OTOC","Unnormalized loss ΔF","Coherence O / O(0)"]):
        ax.set(xlabel="Separation parameter r",ylabel=label); ax.grid(alpha=.18)
    axes[1,0].legend(fontsize=7)
    fig.suptitle("Interlaced nearest-neighbor probes, p = 0.40")
    save(fig,"signals")
    lengths,th=rows("lengths"),rows("thresholds")
    fig,axes=plt.subplots(2,3,figsize=(10.8,5.7),layout="constrained")
    for si,col in zip([.15,.35,.75],colors):
        z=lengths[lengths["s"]==si]
        axes[0,0].loglog(.5-z["p"],z["xi_D"],"o-",ms=3,color=col,label=f"s={si}")
        axes[0,1].semilogx(.5-z["p"],z["ratio"],"o-",color=col,ms=3)
    axes[0,0].loglog(.5-z["p"],z["xi_M"],"k--",label="Markov")
    axes[0,0].loglog(.5-z["p"],z["xi_at_fixed_local_time"],":",color="#41494e",label="4hs = 0.25")
    axes[0,1].axhline(1,color="black",ls=":",lw=.8)
    for r,col in zip([2,16,128],colors):
        z=th[(th["eta"]==.2)&(th["r"]==r)]
        axes[0,2].loglog(.5-z["p"],z["s_eta"],"o-",ms=3,color=col,label=f"r={r}")
        axes[1,2].loglog(.5-z["p"],z["chi"],"-",color=col,label=f"C, r={r}")
        axes[1,2].loglog(.5-z["p"],z["chi_reg"],":",color=col,label=f"D, r={r}")
    for eta,col in zip([.05,.2,.5],colors):
        z=th[(th["eta"]==eta)&(th["p"]==.49)]; z=np.sort(z,order="r")
        axes[1,0].loglog(z["r"],z["s_eta"],"o-",ms=3,color=col,label=f"η={eta}")
        axes[1,0].loglog(z["r"],z["asymptotic"],"--",lw=.8,color=col)
    for p,col in zip([.4,.49,.499],colors):
        z=th[(th["p"]==p)&(th["eta"]==.2)]
        axes[1,1].loglog(z["r"],z["chi"],"-",color=col,label=f"p={p}")
        axes[1,1].loglog(z["r"],z["chi_reg"],"--",color=col)
    for ax,xlabel,ylabel in zip(axes.flat,["Distance to endpoint ½−p"]*3+["Overlap r","Overlap r","Distance to endpoint ½−p"],
            ["Length (sites)","16s² ξ_D / ξ_M","First D=0.2 time","First crossing at p=0.49","C″(0) (solid), D″(0) (dashed)","Curvature"]):
        ax.set(xlabel=xlabel,ylabel=ylabel); ax.grid(alpha=.2)
    for ax in [axes[0,0],axes[0,2],axes[1,0],axes[1,1],axes[1,2]]:
        ax.legend(fontsize=6.6,ncol=2)
    fig.suptitle("Fixed-time lengths, local-clock control and overlap accumulation")
    save(fig,"scales")
    fig,axes=plt.subplots(2,3,figsize=(10.9,5.5),layout="constrained")
    us=np.geomspace(.004,4,151)
    for si,col in zip([.15,.35,.75],colors):
        g=np.exp(-16*si*si*us); env=np.exp(-3*us)
        for ax,key,limit in zip(axes.flat,["coherence","C","raw","connected","delta_F","D"],
                [g,1-g*np.cos(8*si*us),env*g,env*g-np.exp(-4*us),env*(1-g),1-g]):
            ax.plot(us,limit,color=col,lw=1.3,label=f"s={si}")
            for p,marker in [(.40,"x"),(.499,"o")]:
                z=x[(x["p"]==p)&(x["s"]==si)&(x["u"]<=4.1)][::4]
                ax.plot(z["u"],z[key],marker,ms=3,mew=.65,mfc="none",color=col)
    for ax,name in zip(axes.flat,["Normalized coherence","State-weighted C","Raw regulated OTOC","Connected OTOC","Unnormalized loss ΔF","Regulated loss D"]):
        ax.set(xscale="log",xlabel="u = r / ξ_M",ylabel=name); ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    fig.suptitle("Interlaced double scaling  ·  lines: limit; ×: p = 0.40; ○: p = 0.499")
    save(fig,"collapse")
    cmi=rows("cmi")
    fig,axes=plt.subplots(1,3,figsize=(10.4,3.25),layout="constrained")
    for p,col in zip([.2,.4,.48,.499],colors):
        z=cmi[cmi["p"]==p]
        for ax,key in zip(axes[:2],["log_full","log_interior"]):
            ax.semilogx(z["b"],z[key]/np.log(10),color=col,label=f"p={p}")
        axes[2].semilogx(z["b"],z["interior_to_asymptotic_ratio"],color=col)
    for ax,lab in zip(axes,["log₁₀ full-chain CMI (nats)","log₁₀ interior CMI (nats)","Interior CMI / (μ⁴ J_b)"]):
        ax.set(xlabel="Buffer width b",ylabel=lab); ax.grid(alpha=.2)
    for ax in axes[:2]: ax.set_ylim(-21,1)
    axes[0].legend(fontsize=7)
    axes[2].axhline(1,color="black",ls="--",lw=.9)
    axes[2].axhline(2/np.log(2),color="black",ls=":",lw=.9)
    fig.suptitle("Nearest-neighbor conditional information, width-two interior end blocks")
    save(fig,"cmi")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["data","plot","all"],default="all",nargs="?")
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--out",type=Path,default=ROOT/"results/transition")
    args=parser.parse_args()
    if args.action in ["data","all"]: collect(json.loads(args.config.read_text()),args.out)
    if args.action in ["plot","all"]: render(args.out)
