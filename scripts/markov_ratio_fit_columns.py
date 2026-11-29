"""Estimate the finite-grid length with block bootstrap errors on sampled physical column traces."""
import json
from pathlib import Path

import numpy as np

from markov_ratio_fit import ROOT, OLD, read_csv, write_csv
from modular_otoc.markov_front import fit_window, sample_mask

CONFIG = json.loads((ROOT / 'configs/markov_ratio_column_fit.json').read_text())


def split_statistic(x,t,values,floor,band,win):
    """Frozen estimator's plane coefficient without the other shape models."""
    mask=sample_mask(values,floor,t,t,*band,*win,OLD['floor_multiplier'])
    mask[np.sum(mask,axis=1)<3]=False
    active=np.flatnonzero(mask.any(axis=1))
    if len(active)<3:return np.nan
    d,j=np.where(mask);train=np.ones(len(d),bool)
    for i in active:
        z=np.flatnonzero(d==i)
        if i==active[-1]:train[z]=False
        else:train[z[-int(np.ceil(len(z)/4)):]]=False
    design=np.column_stack([np.ones(train.sum()),t[j[train]],-x[d[train]]])
    coef,_,rank,_=np.linalg.lstsq(design,np.log(values[d[train],j[train]]),rcond=None)
    return 1/coef[-1] if rank==3 and min(coef[1:])>0 else np.nan


def column_stats(samples,counts):
    n=counts.sum(axis=1)[:,None,None]
    mean=np.tensordot(counts,samples,axes=(1,0))/n
    moment=np.tensordot(counts,samples**2,axes=(1,0))/n
    se=np.sqrt(np.maximum(moment-mean**2,0)/(n-1))
    err=CONFIG['propagation_vector_error_budget']
    rounding=4*np.sqrt(np.maximum(0,mean)/2)*err+2*err**2
    # fit_window accepts points at ten times its working floor.
    floor=np.maximum(CONFIG['sampling_sigma_cutoff']*se,10*rounding)/OLD['floor_multiplier']
    return mean,floor


def calculate(dest):
    cols=list(read_csv(dest/'dynamic_infinite_columns.csv'))
    ref=list(read_csv(dest/'dynamic_infinite_size.csv'))
    pairs=sorted({(int(r['L']),r['probe']) for r in cols})
    bs=CONFIG['bootstrap']['replicates']
    rng=np.random.default_rng(CONFIG['bootstrap']['seed'])
    out=[]
    for L,pr in pairs:
        z=[r for r in cols if int(r['L'])==L and r['probe']==pr]
        keys=sorted({(r['seed'],r['sample']) for r in z});seeds=sorted({k[0] for k in keys})
        x=np.array(sorted({int(r['x']) for r in z}));t=np.array(sorted({float(r['t_phys']) for r in z}))
        sample=np.full((len(keys),len(x),len(t)),np.nan)
        for r in z:sample[keys.index((r['seed'],r['sample'])),np.searchsorted(x,int(r['x'])),np.searchsorted(t,float(r['t_phys']))]=float(r['C_sample'])
        if not np.isfinite(sample).all():raise ValueError('Incomplete bootstrap units')
        n=len(keys)
        exact=np.full((len(x),len(t)),np.nan)
        for r in ref:
            if r['L']==str(L) and r['probe']==pr and r['C_exact']:
                exact[np.searchsorted(x,int(r['x'])),np.searchsorted(t,float(r['t_phys']))]=float(r['C_exact'])
        boot=rng.multinomial(n,np.ones(n)/n,size=bs)
        drop=np.array([[k[0]!=seed for k in keys] for seed in seeds],int)
        counts=np.concatenate([np.ones((1,n),int),boot,drop])
        mean,fl=column_stats(sample,counts)
        # Same random column resampling across all physical spacetime cells.
        for lo,hi in CONFIG['distance_windows']:
            if lo<x[0] or hi>x[-1]:continue
            ii=np.flatnonzero((x>=lo)&(x<=hi));xx=x[ii]
            for clock,windows in [('physical',CONFIG['time_windows']),('ray_physical',CONFIG['ray_windows'])]:
                for win in windows:
                    tt=win;values=mean[:,ii].copy();ee=exact[ii].copy();floor=fl[:,ii]
                    if clock=='ray_physical':
                        with np.errstate(divide='ignore'):vel=xx[:,None]/t
                        outside=(vel<win[0]-1e-12)|(vel>win[1]+1e-12)
                        values[:,outside]=np.nan;ee[outside]=np.nan;tt=[.25,6]
                    for band in CONFIG['bands']:
                        r,_=fit_window(xx,t,t,values[0],floor[0],band,tt,OLD)
                        row=dict(L=L,probe=pr,w_site=z[0]['w_site'],clock=clock,win_lo=win[0],win_hi=win[1],last_t=t.max(),x_lo=lo,x_hi=hi,
                                 band_lo=band[0],band_hi=band[1],M=n,points=r['points'],train_n=r.get('train_n',''),heldout_n=r.get('val_n',''),
                                 reason=r['reason'],single_shape_pass=r['accepted'],bootstrap_replicates=bs)
                        if 'kappa' in r:
                            row.update(kappa=r['kappa'],lambda_t=r['lam'],heldout=r['heldout'],best_alt=r['best_alt'],alt_heldout=r['alt_heldout'])
                            if min(r['lam'],r['kappa'])>0:row['a_eff']=1/r['kappa']
                        if np.isfinite(ee).any():
                            truth=split_statistic(xx,t,ee,np.full_like(ee,1e-14),band,tt)
                            if np.isfinite(truth):row['a_exact_same_geometry']=truth
                        estimates=[split_statistic(xx,t,vv,ff,band,tt) for vv,ff in zip(values,floor)]
                        if not np.isclose(row.get('a_eff',np.nan),estimates[0],equal_nan=True):
                            raise ArithmeticError('Mismatch in column-bootstrap estimator')
                        draws=np.array(estimates[1:bs+1]);valid=draws[np.isfinite(draws)]
                        row['bootstrap_positive']=len(valid)
                        if len(valid):
                            row['bootstrap_q16'],row['bootstrap_q84']=np.quantile(valid,[.16,.84])
                        leave=np.array(estimates[bs+1:]);leave=leave[np.isfinite(leave)]
                        row['seed_omissions_positive']=len(leave)
                        if len(leave):row['seed_omission_min'],row['seed_omission_max']=np.min(leave),np.max(leave)
                        out.append(row)
    headers=['L','probe','w_site','clock','win_lo','win_hi','last_t','x_lo','x_hi','band_lo','band_hi','M','points','train_n','heldout_n','kappa','a_eff',
             'a_exact_same_geometry','lambda_t','heldout','best_alt','alt_heldout','reason','single_shape_pass','bootstrap_replicates','bootstrap_positive',
             'bootstrap_q16','bootstrap_q84','seed_omissions_positive','seed_omission_min','seed_omission_max']
    write_csv(dest/'fit_column_windows.csv.gz',out,headers)

    # Identify the primary band and clock before looking at its fitted lengths.
    from markov_ratio_fit_plot import save
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(2,2,figsize=(9,6.6),layout='constrained')
    for j,pr in enumerate(('XX','ZZ')):
        picked=[r for r in out if r['probe']==pr and r['clock']=='physical' and r['win_lo']==1 and r['win_hi']==6
                and r['band_lo']==1e-5 and 'a_eff' in r]
        for idx,L in enumerate(sorted({r['L'] for r in picked})):
            seq=sorted([r for r in picked if r['L']==L],key=lambda r:r['x_lo'])
            pos=np.array([r['x_lo'] for r in seq])+idx*.06
            a=np.array([r['a_eff'] for r in seq]);q=np.array([[r.get('bootstrap_q16',np.nan),r.get('bootstrap_q84',np.nan)] for r in seq])
            line,=axes[0,j].plot(pos,a,'o-',ms=4,label=f'L={L}')
            axes[0,j].vlines(pos,q[:,0],q[:,1],lw=2,color=line.get_color())
            axes[1,j].plot(pos,[r['heldout'] for r in seq],'o-',color=line.get_color(),label=f'L={L} plane',ms=4)
            axes[1,j].plot(pos,[r['alt_heldout'] for r in seq],'x:',color=line.get_color(),label=f'L={L} alternative',ms=4)
        axes[0,j].set(title=f'{pr} · positive descriptive fits',ylabel='Length (sites)',xlabel='First separation of four-site-distance window')
        axes[1,j].set(title='Held-out spacetime predictions',ylabel='Log RMSE',xlabel='First separation of four-site-distance window')
        axes[1,j].axhline(.20,color='.4',ls='--',lw=1,label='Plane rejection ceiling')
        for ax in axes[:,j]:
            if ax.lines:ax.legend(fontsize=7,ncol=2)
            if not picked:ax.text(.5,.4,'Insufficient measured distances',transform=ax.transAxes,ha='center')
    fig.suptitle('Infinite-temperature physical dynamics · anchor site 1 · sampled t = 1–3')
    figdir=dest.parent/'figures';figdir.mkdir(exist_ok=True)
    save(fig,figdir,'fit_column_size')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results/markov_ratio')
    parser.add_argument('--smoke',action='store_true')
    calculate(parser.parse_args().out/'data')
