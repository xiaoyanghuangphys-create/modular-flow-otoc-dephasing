"""Plot fixed partitions, held-out fits, static crossover diagnostics, and window controls."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
COLORS=['#2d64a1','#a23e32','#2e7954','#7c5c98']


def read(path):
    with path.open() as f:
        area=list(csv.DictReader(f))
    for row in area:
        for k,v in row.items():
            try:
                row[k]=float(v)
            except ValueError:
                pass
    return area


def select(rows,**kw):
    return [v for v in rows if all(v[k]==x for k,x in kw.items())]


def line(ax, rows, x, y, style, **kw):
    rows=sorted(rows,key=lambda v:v[x])
    ax.plot([q[x] for q in rows], [q[y] for q in rows],style,**kw)


def save(fig,out,name):
    for ext in ['pdf','png']:
        meta={'CreationDate':None} if ext=='pdf' else None
        fig.savefig(out/(name+'.'+ext),dpi=168,metadata=meta)
    plt.close(fig)


def info_fig(out,data,p):
    rows=read(data/'static_information.csv')
    fig,axes=plt.subplots(2,3,figsize=(10.9,5.9),layout='constrained')
    for j,(geom,label) in enumerate([('G1','Full chain, L = 20'),('G2_bulk','Infinite exterior, widths 2'),('G3_bulk','Infinite exterior, widths = b')]):
        axes[0,j].set_title(label)
        for alpha,col in zip([1.25,1.75,2.,2.5],COLORS):
            subset=select(rows,p=p,alpha=alpha,geometry=geom,L=20 if geom=='G1' else np.inf)
            for ax,key,axislabel in zip(axes[:,j],['mi','cmi'],['MI (nats)','CMI (nats)']):
                line(ax,subset,'b',key,'.-',color=col,label=f'{alpha:g}')
                ax.set(yscale='log',ylabel=axislabel)
        axes[1,j].set_xlabel('Buffer b (sites)')
    axes[0,2].legend(title='Exponent α',ncol=2,fontsize=8)
    fig.suptitle(f'Physical information at p = {p:g}')
    save(fig,out,'static_information')


def compare_fig(out,data):
    rows=read(data/'comparison_order.csv')
    dynamics=read(data/'comparison_flow.csv')
    bracket=read(data/'comparison_brackets.csv')
    fig,axes=plt.subplots(4,3,figsize=(10.9,9.4),layout='constrained')
    for j,(alpha,axesrow) in enumerate(zip([1.25,1.75,2,2.5],axes)):
        for i,L in enumerate([12,16,20]):
            col=COLORS[i]
            sub=select(rows,alpha=alpha,L=L)
            for k,sty in [('root','.-'),('renyi2','.--')]:
                line(axesrow[0],sub,'p',k,sty,color=col)
            for k,idx in [('loss',1),('D',2)]:
                sub=select(dynamics,alpha=alpha,L=L,family='interlaced')
                line(axesrow[idx],sub,'p',k,'.-',color=col)
        for ax in axesrow:
            for cross in select(bracket,alpha=alpha,L1=16,L2=20):
                color='#589a94' if cross['observable']=='root' else '#dfa35a'
                ax.axvspan(cross['lo'],cross['hi'],color=color,alpha=.20,zorder=0)
            ax.grid(alpha=.17)
        axesrow[0].set_ylabel(f'α = {alpha:g}')
    for ax,title in zip(axes[0],['Root fidelity (solid), Rényi-2 (dashed)','Raw loss ΔF','Normalized loss D']):
        ax.set_title(title)
    for ax in axes[-1]:
        ax.set_xlabel('Nearest-bond noise p')
    axes[0,0].legend([Line2D([],[],color=c) for c in COLORS[:3]],['L = 12','16','20'],fontsize=7)
    fig.suptitle('Independent long-distance static probes and centered interlaced OTOC at r = 2, s = 1')
    save(fig,out,'comparison_crossings')


def window_fig(out,data,p):
    rows=read(data/'static_flow_control.csv')
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.6),layout='constrained')
    for a,col in zip([1.25,1.75,2,2.5],COLORS):
        for law,style in [('global','o-'),('trace_physical_ends','x--')]:
            line(axes[0],select(rows,p=p,alpha=a,r=2,law=law),'L','chi_reg',style,color=col,ms=3)
        for r,sty in [(1,'x--'),(2,'o-')]:
            line(axes[1],select(rows,p=p,alpha=a,r=r,law='bulk_window_local_sites'),'width','chi_reg',sty,color=col,ms=3)
    axes[0].set(title='Global (solid), trace two ends (dashed)',xlabel='Finite open chain L')
    axes[1].set(title='Infinite exterior, r = 1 (dashed), 2 (solid)',xlabel='Proper window width')
    for ax in axes:
        ax.set(yscale='log',ylabel='Regulated curvature')
        ax.grid(alpha=.2)
    axes[1].legend([Line2D([],[],color=c) for c in COLORS],['1.25','1.75','2','2.5'],title='α',fontsize=8,ncol=2)
    fig.suptitle(f'Centered interlaced endpoints, p = {p:g}; left panel r = 2')
    save(fig,out,'static_flow_control')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'results/transition')
    ap.add_argument('--config',type=Path,default=ROOT/'configs/transition_static.json')
    args=ap.parse_args()
    p=json.loads(args.config.read_text())['info_comparison_p']
    out=args.out/'figures'
    out.mkdir(exist_ok=True,parents=True)
    data=args.out/'data'
    info_fig(out,data,p)
    window_fig(out,data,p)
    compare_fig(out,data)
