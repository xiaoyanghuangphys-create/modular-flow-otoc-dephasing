"""Infinite-chain momentum quadrature and the width of the thermal Majorana front."""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from modular_otoc.quantum_flow import BulkTransverseWick


def write(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def run(out, smoke=False):
    cfg=json.loads((ROOT/'configs/markov_bound_gibbs_edge.json').read_text())
    data=out/'data';figs=out/'figures'
    data.mkdir(exist_ok=True,parents=True);figs.mkdir(exist_ok=True,parents=True)
    rows,summary=[],[]
    standard,check=[BulkTransverseWick(n,cfg['g_x']) for n in [cfg['momenta'],cfg['validation_momenta']]]
    for beta in cfg['betas']:
        for x in (cfg['x'][:3] if smoke else cfg['x']):
            scale=x**(1/3)
            times=np.unique(np.maximum(0,(x+scale*np.arange(cfg['scaled_start'],
                            cfg['scaled_stop']+.01,cfg['scaled_step']))/2))
            ts=np.r_[0.,times[times>0]]
            curve=[]
            for idx,t in enumerate(ts):
                raw,c,aff=standard.traces(beta,t,[x])
                err=''
                if idx%10==0 or idx==len(ts)-1:
                    rr,cc,aa=check.traces(beta,t,[x])
                    err=max(abs(raw[0]-rr[0]),abs(c[0]-cc[0]),abs(aff[0]-aa[0]))
                val=float(aff[0]**2-raw[0].real)
                row=dict(model='integrable',param=f'beta={beta:g}',probe='XX',generator='infinite_bulk',
                         beta=beta,x=x,b=x-1,t_phys=t,s=t/beta,z=(2*t-x)/scale,
                         raw=raw[0].real,raw_imag=raw[0].imag,a=aff[0],G_F=val,C=c[0],
                         refined_grid_error=err)
                rows.append(row);curve.append(val)
            peak=int(np.argmax(curve))
            item=dict(beta=beta,x=x,G_F_peak=curve[peak],t_peak=ts[peak],
                      z_peak=(2*ts[peak]-x)/scale,
                      scaled_peak=curve[peak]*x**(2/3))
            for eta in cfg['thresholds']:
                hits=np.flatnonzero(np.asarray(curve)>=eta)
                lo,hi=(ts[hits[0]-1],ts[hits[0]]) if len(hits) and hits[0]>0 else (None,None)
                item[f't_lo_{eta}']=lo;item[f't_hi_{eta}']=hi
            summary.append(item)
    write(data/'gibbs_wick_edge.csv',rows)
    write(data/'gibbs_wick_summary.csv',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,3,figsize=(11,3.45),layout='constrained')
    color=plt.cm.viridis
    for i,x in enumerate(cfg['x']):
        if x<16: continue
        rr=[r for r in rows if r['x']==x and r['beta']==.2 and r['t_phys']>0]
        if rr: ax[0].plot([r['z'] for r in rr],[r['G_F']*x**(2/3) for r in rr],color=color(i/(len(cfg['x'])-1)),label=str(x),lw=1)
    for beta,style in zip(cfg['betas'],['o-','s--']):
        rr=[r for r in summary if r['beta']==beta]
        x=np.array([r['x'] for r in rr]);peak=np.array([r['G_F_peak'] for r in rr])
        ax[1].loglog(x,peak,style,ms=3,label=f'β = {beta:g}')
        rr=[r for r in rr if r['t_lo_0.03'] is not None and r['t_lo_0.001'] is not None]
        mid=lambda r,k:(r[f't_hi_{k}']+r[f't_lo_{k}'])/2
        ax[2].plot([r['x'] for r in rr],[mid(r,.03)-mid(r,.001) for r in rr],style,ms=3,label=f'β = {beta:g}')
    ax[0].set(xlabel=r'$(2t-x)/x^{1/3}$',ylabel=r'$x^{2/3}G_F$',title='Bulk edge, β = 0.2',xlim=(-4,8))
    if not smoke: ax[0].legend(title='x',fontsize=7,ncol=2)
    xx=np.array([16.,max(cfg['x'])]);ax[1].loglog(xx,1.5*xx**(-2/3),'k:',lw=1,label=r'$1.5x^{-2/3}$')
    ax[1].set(xlabel='Site separation x',ylabel='Maximum sampled $G_F$',title='Attenuation in the edge window');ax[1].legend(fontsize=7)
    ax[2].set(xlabel='Site separation x',xscale='log',ylabel=r'$t_{.03}-t_{.001}$',title='Physical-time threshold separation');ax[2].legend(fontsize=7)
    for axis in ax: axis.grid(alpha=.18)
    for ext in ['png','pdf']:
        fig.savefig(figs/f'gibbs_wick_edge.{ext}',dpi=155,metadata={'CreationDate':None} if ext=='pdf' else {})
    plt.close(fig)
    print(len(rows),'edge points;',len(summary),'separations/temperatures; quadrature max abs discrepancy',
          max(r['refined_grid_error'] for r in rows if r['refined_grid_error']!=''))


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--out',type=Path,default=ROOT/'results/markov_bound')
    args.add_argument('--smoke',action='store_true')
    opt=args.parse_args();run(opt.out,opt.smoke)
