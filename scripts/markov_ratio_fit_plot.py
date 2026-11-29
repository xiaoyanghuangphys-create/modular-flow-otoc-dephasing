"""Plot signed finite-size front fits, their residuals, ray slopes and temperature limits."""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np

from markov_ratio_fit import (CFG, OLD, ROOT, SIGNALS, Grid, load_groups, read_csv,
                              write_csv, window_selection)
from modular_otoc.markov_front import fit_window


def save(fig,dest,name):
    for ext in ['pdf','png']:
        meta={'CreationDate':None,'ModDate':None} if ext=='pdf' else None
        fig.savefig(dest/(name+'.'+ext),dpi=155,metadata=meta)
    plt.close(fig)


def near(group,beta):
    available=[g for g in group if g.key['beta']>0]
    return min(available,key=lambda g:abs(np.log(g.key['beta']/beta)))


def fit_panels(grids,dest):
    center=[g for g in grids if g.key['grid']=='physical' and g.key['placement']=='center' and g.key['source']=='new']
    sizes={g.key['L'] for g in center};L=10 if 10 in sizes else max(sizes)
    window=[1,6];band=CFG['figure_band']
    types=[('XX',.000001),('XX',.7),('ZZ',.000001),('ZZ',2)]
    fig,aa=plt.subplots(4,4,figsize=(15,11),layout='constrained')
    fig.suptitle(f'Tilted Ising chain · centered single-site probes · L = {L}')
    for col,(probe,beta) in enumerate(types):
        g=near([g for g in center if g.key['L']==L and g.key['probe']==probe],beta)
        val,f=g.signal('G_F');x=g.x;t=g.times
        ii=np.flatnonzero((x>=4)&(x<=7))
        if len(ii)<4:ii=np.arange(len(x))[-4:]
        mask=window_selection(g,val,f,band,'physical',window)
        r,m=fit_window(x[ii],t,t,np.where(mask[ii],val[ii],np.nan),f[ii],band,[.0,max(t)],OLD,return_map=True)
        ax=aa[0,col]
        ci=ax.pcolormesh(t,x,np.ma.masked_where(np.abs(val)<10*f,val),shading='auto',cmap='coolwarm',
                          norm=SymLogNorm(linthresh=1e-5,vmin=-1,vmax=1))
        fig.colorbar(ci,ax=ax,pad=.02).set_label(r'$G_F$')
        ax.set(title=f'{probe}, β = {g.key["beta"]:g}',ylabel='Distance x')
        for row,kind in [(1,'fit'),(2,'alt')]:
            ax=aa[row,col]
            ax.set(xlim=(t.min(),t.max()),ylim=(min(x[ii])-.5,max(x[ii])+.5),ylabel='Distance x')
            if m is None:
                ax.text(.5,.5,'Insufficient coverage',ha='center',transform=ax.transAxes);continue
            dt=m['t'];xx=x[ii][m['d']];hh=~m['train'];res=m['y']-m[kind]
            dots=ax.scatter(t[dt],xx,c=res,s=16,marker='s',vmin=-1,vmax=1,cmap='PuOr_r')
            ax.scatter(t[dt][hh],xx[hh],s=19,marker='s',facecolors='none',linewidths=.45,edgecolors='k')
            err=r['heldout' if row==1 else 'alt_heldout']
            label='Plane' if row==1 else r['best_alt'].replace('_',' ')
            ax.set_title(f'{label} · holdout {err:.2f}',fontsize=10)
            if col==3:fig.colorbar(dots,ax=ax).set_label('Log residual')
        ax=aa[3,col]
        for i in ii:
            line=val[i].copy();line[line<10*f[i]]=np.nan
            ax.plot(t,line,lw=1,label=f'x={x[i]}')
        if m is not None:
            i=min(m['d'])+1
            take=m['d']==i
            ax.plot(t[m['t'][take]],np.exp(m['fit'][take]),'k--',lw=1.5,label='Plane')
            ax.plot(t[m['t'][take]],np.exp(m['alt'][take]),'k:',lw=1.8,label='Alternative')
        ax.axhspan(*band,color='grey',alpha=.10)
        ax.set(yscale='log',ylim=(1e-7,2),xlabel='Physical time t',ylabel=r'Positive $G_F$')
        if col==0:ax.legend(ncol=2,fontsize=7)
    save(fig,dest,'fit_spacetime')


def limit_comparisons(grids,dest):
    limits={(g.key['L'],g.key['probe'],g.key['placement']):g for g in grids
            if g.key['source']=='infinite_physical' and g.key['grid']=='physical'}
    rows=[];cell_data=defaultdict(list)
    for g in grids:
        if g.key['source']!='new' or g.key['grid']!='physical': continue
        ident=tuple(g.key[k] for k in ['L','probe','placement']);z=limits.get(ident)
        if z is None:continue
        xs,xi,xj=np.intersect1d(g.x,z.x,return_indices=True)
        ts,ti,tj=np.intersect1d(g.times,z.times,return_indices=True)
        physical=(ts>=.25)&(ts<=2)
        a=np.ix_(xi,ti[physical]); b=np.ix_(xj,tj[physical])
        for sig in SIGNALS:
            val,f=g.signal(sig);ref,ff=z.signal('C')
            diff=val[a]-ref[b];floor=f[a]+ff[b];ok=np.isfinite(diff)&np.isfinite(floor)
            if not ok.any():continue
            delta=diff[ok]
            rows.append(dict(**g.key,signal=sig,win_lo=.25,win_hi=2,n=int(ok.sum()),rms=np.sqrt(np.mean(delta**2)),
                             mean=np.mean(delta),max_abs=np.max(np.abs(delta)),floor_max=np.max(floor[ok]),
                             resolved=int((np.abs(delta)>10*floor[ok]).sum())))
            if g.key['beta']<=.075:
                cell_data[ident+(sig,)].append((g.key['beta'],xs.copy(),ts[physical],diff,floor))
    write_csv(dest/'fit_limit.csv',rows)
    corrections=[]
    for (L,pr,p,sig),samples in cell_data.items():
        samples.sort(key=lambda z:z[0])
        xs=sorted(set.intersection(*(set(z[1]) for z in samples)))
        ts=sorted(set.intersection(*(set(z[2]) for z in samples)))
        betas=np.array([z[0] for z in samples]);hold=(betas<=.001)|(betas>=.05)
        if len(set(betas[~hold]))<3 or not hold.any():continue
        vals=np.stack([z[3][np.ix_(np.searchsorted(z[1],xs),np.searchsorted(z[2],ts))] for z in samples])
        fl=np.stack([z[4][np.ix_(np.searchsorted(z[1],xs),np.searchsorted(z[2],ts))] for z in samples])
        for i,x in enumerate(xs):
            for j,t in enumerate(ts):
                y=vals[:,i,j];good=np.isfinite(y)
                resolved=good&(np.abs(y)>10*fl[:,i,j])
                train=~hold&resolved;test=hold&resolved
                row=dict(L=L,probe=pr,placement=p,signal=sig,x=x,t_phys=t,n_train=(~hold&good).sum(),n_holdout=(hold&good).sum(),
                         train_resolved=int(train.sum()),holdout_resolved=int(test.sum()),hot_resolved=int((test&(betas<=.001)).sum()),
                         warm_resolved=int((test&(betas>=.05)).sum()),status='unresolved')
                if train.sum()>=3 and test.any():
                    row['status']='resolved'
                    for name,orders in [('linear',[1]),('quadratic',[2]),('linear_quadratic',[1,2])]:
                        A=betas[:,None]**orders
                        coef=np.linalg.lstsq(A[train],y[train],rcond=None)[0]
                        err=A@coef-y
                        row['rmse_'+name]=np.sqrt(np.mean(err[test]**2))
                        for flag,head in [(test&(betas<=.001),'hot'),(test&(betas>=.05),'warm')]:
                            if flag.any():row[head+'_rmse_'+name]=np.sqrt(np.mean(err[flag]**2))
                        for n,c in zip(orders,coef):row[f'{name}_c{n}']=c
                corrections.append(row)
    write_csv(dest/'fit_limit_corrections.csv.gz',corrections,
              ['L','probe','placement','signal','x','t_phys','n_train','n_holdout','train_resolved','holdout_resolved',
               'hot_resolved','warm_resolved','status','rmse_linear','hot_rmse_linear','warm_rmse_linear','linear_c1',
               'rmse_quadratic','hot_rmse_quadratic','warm_rmse_quadratic','quadratic_c2','rmse_linear_quadratic',
               'hot_rmse_linear_quadratic','warm_rmse_linear_quadratic','linear_quadratic_c1','linear_quadratic_c2'])
    return rows


def derivative_check(grids, dest):
    """First thermal derivative from the energy-weighted commutator at exactly beta=0."""
    from scipy.linalg import eigh
    from modular_otoc.quantum_flow import ising_hamiltonian, pauli
    available=[g for g in grids if g.key['source']=='new' and g.key['placement']=='center' and
               g.key['grid']=='physical' and g.key['probe'] in ('XX','ZZ') and g.key['beta']<=.1]
    if not available: return
    L=min(g.key['L'] for g in available)
    H=ising_hamiltonian(L);E,U=eigh(H);e0=E-np.mean(E);n=len(E);rows=[]
    limits={g.key['probe']:g for g in grids if g.key['L']==L and g.key['source']=='infinite_physical' and
            g.key['grid']=='physical' and g.key['placement']=='center'}
    for pr in ('XX','ZZ'):
        samples=[g for g in available if g.key['L']==L and g.key['probe']==pr]
        if not samples or pr not in limits: continue
        ref=limits[pr]
        for x in ref.x:
            if x<2 or x>5:continue
            j=(L-1-x)//2;wi=U.T@pauli(L,j+x,pr[0])@U;v=U.T@pauli(L,j,pr[1])@U
            for t in [.5,1.,1.5,2.]:
                if t not in ref.times:continue
                z=np.exp(-1j*t*E);w=z[:,None]*wi*z.conj();A=w@v;comm=A-A.conj().T
                coeff=-.5*e0@np.sum(np.abs(comm)**2,axis=0)/n
                ii,jj=np.searchsorted(ref.x,x),np.searchsorted(ref.times,t)
                c0=ref.data['C'][ii,jj]
                for g in samples:
                    if x not in g.x or t not in g.times:continue
                    i,k=np.searchsorted(g.x,x),np.searchsorted(g.times,t);beta=g.key['beta']
                    for sig in SIGNALS:
                        val,f=g.signal(sig)
                        slope=(val[i,k]-c0)/beta
                        rows.append(dict(beta=beta,L=L,probe=pr,signal=sig,x=int(x),t_phys=t,C_infinity=c0,
                                         derivative_exact=coeff,finite_difference=slope,error=slope-coeff,
                                         derivative_floor=(f[i,k]+ref.data['floor'][ii,jj])/beta))
    write_csv(dest/'fit_thermal_derivative.csv',rows)


def size_comparison(grids, dest):
    """Hold physical separations and native clock coordinates fixed across system sizes."""
    from itertools import combinations
    from markov_ratio_fit import quartets
    groups=defaultdict(list);rows=[]
    for g in grids:
        if (g.key['probe'] in ('XX','ZZ') and g.key['source'] in ('new','infinite_physical') and
                g.key['placement']=='center' and g.key['grid'] in ('physical','modular')):
            groups[tuple(g.key[k] for k in ['source','probe','beta','grid'])].append(g)
    for (src,pr,beta,native),gs in groups.items():
        for small,large in combinations(sorted(gs,key=lambda g:g.key['L']),2):
            xx,xa,xb=np.intersect1d(small.x,large.x,return_indices=True)
            t,ta,tb=np.intersect1d(small.times,large.times,return_indices=True)
            if len(xx)<4 or len(t)<3:continue
            one=Grid(small.key,xx,t,{k:v[np.ix_(xa,ta)] for k,v in small.data.items()})
            two=Grid(large.key,xx,t,{k:v[np.ix_(xb,tb)] for k,v in large.data.items()})
            for sig in ('G_F','G_delta'):
                v,f=one.signal(sig);w,h=two.signal(sig)
                for win in CFG[native+'_windows']:
                    for band in CFG['bands'][:2]:
                        m=window_selection(one,v,f,band,native,win)&window_selection(two,w,h,band,native,win)
                        for ii in quartets(xx):
                            x=xx[ii];mask=m[ii]
                            r=dict(source=src,probe=pr,beta=beta,grid=native,signal=sig,small_L=small.key['L'],large_L=large.key['L'],
                                   x_lo=x[0],x_hi=x[-1],band_lo=band[0],band_hi=band[1],win_lo=win[0],win_hi=win[1],
                                   common_times=len(t),shared_cells=int(mask.sum()))
                            if mask.any(): r['shared_max_abs_raw_drift']=np.max(np.abs((v[ii]-w[ii])[mask]))
                            for tag,y,fl in [('small',v,f),('large',w,h)]:
                                z,_=fit_window(x,t,t,np.where(mask,y[ii],np.nan),fl[ii],band,win,OLD)
                                if 'kappa' in z and min(z['kappa'],z['lam'])>0:
                                    r[tag+'_a']=1/z['kappa'];r[tag+'_holdout']=z['heldout']
                            if 'small_a' in r and 'large_a' in r:r['relative_length_change']=r['large_a']/r['small_a']-1
                            rows.append(r)
    cols=['source','probe','beta','grid','signal','small_L','large_L','x_lo','x_hi','band_lo','band_hi','win_lo','win_hi',
          'common_times','shared_cells','shared_max_abs_raw_drift','small_a','large_a','small_holdout','large_holdout','relative_length_change']
    write_csv(dest/'fit_size_comparisons.csv.gz',rows,cols)


def offset_comparison(grids,dest):
    """Separate static offsets from movement of the two observable-dependent signal masks."""
    from markov_ratio_fit import quartets
    rows=[]
    for g in grids:
        if g.key['source']!='new' or g.key['grid']!='physical' or g.key['placement']!='center' or g.key['probe'] not in ('XX','ZZ'):continue
        t=g.times;F,f=g.signal('G_F');D,_=g.signal('G_delta')
        static=F[:,np.searchsorted(t,0)];offset=np.broadcast_to(static[:,None],F.shape)
        for window in CFG['physical_windows']:
            for band in CFG['bands'][:2]:
                mF=window_selection(g,F,f,band,'physical',window);mD=window_selection(g,D,f,band,'physical',window)
                for ii in quartets(g.x):
                    x=g.x[ii];mf=mF[ii];md=mD[ii];shared=mf&md
                    report=dict(**g.key,x_lo=x[0],x_hi=x[-1],band_lo=band[0],band_hi=band[1],win_lo=window[0],win_hi=window[1],
                                connected_cells=int(mf.sum()),loss_cells=int(md.sum()),shared_cells=int(shared.sum()),
                                connected_cells_negative_loss=int((mf&(D[ii]<-10*f[ii])).sum()))
                    if mf.any():
                        frac=offset[ii][mf]/F[ii][mf]
                        report.update(median_signed_static_fraction=np.median(frac),median_abs_static_fraction=np.median(np.abs(frac)),
                                      max_abs_static_fraction=np.max(np.abs(frac)))
                    for k,v,mask in [('F_native',F,mf),('loss_native',D,md),('F_shared',F,shared),('loss_shared',D,shared)]:
                        r,_=fit_window(x,t,t,np.where(mask,v[ii],np.nan),f[ii],band,window,OLD)
                        if 'kappa' in r and min(r['lam'],r['kappa'])>0: report[k+'_a']=1/r['kappa']
                    rows.append(report)
    write_csv(dest/'fit_offset.csv.gz',rows,['source','L','probe','placement','beta','grid','x_lo','x_hi','band_lo','band_hi','win_lo','win_hi',
                                            'connected_cells','loss_cells','shared_cells','connected_cells_negative_loss','median_signed_static_fraction',
                                            'median_abs_static_fraction','max_abs_static_fraction','F_native_a','loss_native_a','F_shared_a','loss_shared_a'])


def archival_grid_comparison(grids,dest):
    """Isolate longer observation, clock density and signal offsets in the legacy example."""
    from markov_ratio_fit import ARCHIVE
    archived=load_groups([ARCHIVE/'dynamic_gibbs.csv',ARCHIVE/'dynamic_ultrahot.csv'],archive=True)
    old={(g.key['probe'],g.key['beta']):g for g in archived if g.key['L']==10 and g.key['placement']=='center'}
    rows=[]
    for g in grids:
        if g.key['grid']!='physical' or g.key['placement']!='center' or g.key['L']!=10 or g.key['probe'] not in ('XX','ZZ'):continue
        h=old.get((g.key['probe'],g.key['beta']))
        if h is None:continue
        xs=np.arange(4,8);a=np.searchsorted(g.x,xs);b=np.searchsorted(h.x,xs)
        ts,ig,ih=np.intersect1d(g.times,h.times,return_indices=True)
        if not len(ts): continue
        for sig in SIGNALS:
            val,f=g.signal(sig);ref,ff=h.signal(sig)
            delta=val[np.ix_(a,ig)]-ref[np.ix_(b,ih)]
            discrepancy=np.nanmax(np.abs(delta))
            for tag,native,y,fl,cap in [
                ('archive_native',h.times,ref[b],ff[b],6),('new_native',g.times,val[a],f[a],6),
                ('new_capped_at_4',g.times,val[a],f[a],4),
                ('archive_shared_grid',ts,ref[np.ix_(b,ih)],ff[np.ix_(b,ih)],6),
                ('new_shared_grid',ts,val[np.ix_(a,ig)],f[np.ix_(a,ig)],6)]:
                fit,_=fit_window(xs,native,native,y,fl,CFG['figure_band'],[1,cap],OLD)
                aeff=1/fit['kappa'] if 'kappa' in fit and min(fit['lam'],fit['kappa'])>0 else np.nan
                rows.append(dict(beta=g.key['beta'],L=10,probe=g.key['probe'],signal=sig,grid_comparison=tag,
                                 effective_last_t=min(native[-1],cap),x_lo=4,x_hi=7,band_lo=1e-5,band_hi=.1,
                                 common_native_times=len(ts),max_abs_shared_signal_difference=discrepancy,positive_points=fit['points'],
                                 fit_train_n=fit.get('train_n',''),signed_kappa=fit.get('kappa',''),a_eff=aeff,
                                 holdout=fit.get('heldout',''),reason=fit['reason']))
    write_csv(dest/'fit_archive_grid_comparison.csv',rows,
              ['beta','L','probe','signal','grid_comparison','effective_last_t','x_lo','x_hi','band_lo','band_hi',
               'common_native_times','max_abs_shared_signal_difference','positive_points','fit_train_n','signed_kappa','a_eff','holdout','reason'])


def time_refinement(grids, dest):
    """Compare native and interleaved double-density traces over the same physical time cut."""
    coarse={(g.key['L'],g.key['probe'],g.key['placement'],g.key['beta']):g for g in grids if g.key['source']=='new' and g.key['grid']=='physical'}
    rows=[]
    for refined in [g for g in grids if g.key['grid']=='refinement']:
        key=tuple(refined.key[k] for k in ('L','probe','placement','beta'));orig=coarse[key]
        xx,i,j=np.intersect1d(orig.x,refined.x,return_indices=True)
        if len(xx)<4:continue
        tt=np.union1d(orig.times,refined.times)
        ic,jc=np.searchsorted(tt,orig.times),np.searchsorted(tt,refined.times)
        for sig in SIGNALS:
            v,ff=orig.signal(sig);w,ww=refined.signal(sig)
            merged=np.full((len(xx),len(tt)),np.nan);mf=merged.copy()
            merged[:,ic]=v[i];merged[:,jc]=w[j];mf[:,ic]=ff[i];mf[:,jc]=ww[j]
            for band in CFG['bands']:
                one,_=fit_window(xx,orig.times,orig.times,v[i],ff[i],band,[.25,2],OLD)
                two,_=fit_window(xx,tt,tt,merged,mf,band,[.25,2],OLD)
                errs=[]
                for a,b in zip(i,j):
                    for h,t in enumerate(refined.times):
                        left=np.searchsorted(orig.times,t)-1;right=left+1
                        if not (.25<=t<=2) or left<0 or right>=len(orig.times): continue
                        y=w[b,h];low=v[a,left];high=v[a,right]
                        if min(y,low,high)<=10*max(ww[b,h],ff[a,left],ff[a,right]) or not band[0]<=y<=band[1]:continue
                        interp=np.interp(t,orig.times[[left,right]],np.log([low,high]))
                        errs.append(interp-np.log(y))
                rec=dict(**refined.key,signal=sig,x_lo=xx[0],x_hi=xx[-1],win_lo=.25,win_hi=2,
                         band_lo=band[0],band_hi=band[1],coarse_n=one['points'],merged_n=two['points'],
                         coarse_reasons=one['reason'],merged_reasons=two['reason'],interior_midpoint_n=len(errs))
                if errs:rec['interior_midpoint_log_rmse']=np.sqrt(np.mean(np.square(errs)))
                for tag,r in [('coarse',one),('merged',two)]:
                    if 'kappa' in r:
                        rec[tag+'_kappa']=r['kappa'];rec[tag+'_lambda']=r['lam'];rec[tag+'_holdout']=r['heldout']
                        if min(r['kappa'],r['lam'])>0:rec[tag+'_a']=1/r['kappa']
                rows.append(rec)
    cols=['source','L','probe','placement','beta','grid','signal','x_lo','x_hi','win_lo','win_hi','band_lo','band_hi','coarse_n','merged_n',
          'coarse_reasons','merged_reasons','interior_midpoint_n','interior_midpoint_log_rmse',
          'coarse_kappa','coarse_lambda','coarse_holdout','coarse_a','merged_kappa','merged_lambda','merged_holdout','merged_a']
    write_csv(dest/'fit_refinement.csv',rows,cols)


def length_derivative(grids, dest):
    """Differentiate the OLS solution on the measured infinite-temperature training cells."""
    from scipy.linalg import eigh
    from modular_otoc.quantum_flow import ising_hamiltonian, real_pauli_in_basis
    endpoints=[g for g in grids if g.key['source']=='infinite_physical' and g.key['placement']=='center' and
               g.key['probe'] in ('XX','ZZ') and g.key['grid']=='physical']
    rows=[];all_cells=[];previous_size=None
    for ref in sorted((g for g in endpoints if g.key['L']<=10),key=lambda g:(g.key['L'],g.key['probe'])):
        L=ref.key['L']
        if L!=previous_size:
            E,U=eigh(ising_hamiltonian(L));e0=E-np.mean(E);n=len(E);previous_size=L
        t=ref.times;xs=ref.x;pr=ref.key['probe']
        lo=4 if L==10 else 2
        select=np.flatnonzero((xs>=lo)&(xs<=lo+3))
        if len(select)<4: select=np.arange(len(xs))[-4:]
        xx=xs[select];v,f=ref.signal('C');band=[1e-5,.1];win=[1,6]
        fit,m=fit_window(xx,t,t,v[select],f[select],band,win,OLD,return_map=True)
        if m is None or fit['kappa']<=0:continue
        yprime=[]
        d=m['d'][m['train']];j=m['t'][m['train']]
        for rd,tj in zip(d,j):
            x=xx[rd];left=(L-1-x)//2
            if not yprime or rd!=prev:
                w=real_pauli_in_basis(U,left+x,pr[0])
                vv=real_pauli_in_basis(U,left,pr[1])
            prev=rd
            z=np.exp(-1j*t[tj]*E);a=(z[:,None]*w*z.conj())@vv;comm=a-a.conj().T
            coeff=-.5*e0@np.sum(np.abs(comm)**2,axis=0)/n
            c=v[select[rd],tj]; yprime.append(coeff/c)
            all_cells.append(dict(L=L,probe=pr,x=x,t_phys=t[tj],C_infty=c,signal_derivative=coeff,log_signal_derivative=coeff/c))
        A=np.column_stack([np.ones(len(d)),t[j],-xx[d]])
        dc,dl,dk=np.linalg.lstsq(A,yprime,rcond=None)[0];k=fit['kappa'];a0=1/k
        for g in grids:
            if not (g.key['source']=='new' and g.key['L']==L and g.key['probe']==pr and g.key['grid']=='physical' and
                    g.key['placement']=='center' and g.key['beta']<=.1):continue
            for sig in SIGNALS:
                vv,ff=g.signal(sig)
                r,mm=fit_window(xx,t,t,vv[select],ff[select],band,win,OLD,return_map=True)
                if mm is None or r['kappa']<=0:continue
                same=np.array_equal(d,mm['d'][mm['train']]) and np.array_equal(j,mm['t'][mm['train']])
                beta=g.key['beta']
                rows.append(dict(L=L,probe=pr,signal=sig,beta=beta,x_lo=xx[0],x_hi=xx[-1],win_lo=1,win_hi=6,
                                 band_lo=band[0],band_hi=band[1],same_train=int(same),n_train=len(d),a_infty=a0,
                                 kappa_prime=dk,a_prime=-dk/k**2,lambda_t_prime=dl,
                                 difference_quotient=(1/r['kappa']-a0)/beta))
    write_csv(dest/'fit_length_tangent.csv',rows,
              ['L','probe','signal','beta','x_lo','x_hi','win_lo','win_hi','band_lo','band_hi','same_train','n_train',
               'a_infty','kappa_prime','a_prime','lambda_t_prime','difference_quotient'])
    write_csv(dest/'fit_length_tangent_cells.csv',all_cells,
              ['L','probe','x','t_phys','C_infty','signal_derivative','log_signal_derivative'])


def endpoint_stability(grids, dest):
    """Check finite-grid mask margins and same-cell length derivatives at beta down to zero."""
    endpoints={(g.key['L'],g.key['probe'],g.key['placement']):g for g in grids
               if g.key['source']=='infinite_physical' and g.key['grid']=='physical'}
    families=defaultdict(dict)
    keys=['L','probe','placement','signal','clock','win_lo','win_hi','x_lo','x_hi','band_lo','band_hi']
    for r in read_csv(dest/'fit_windows.csv.gz'):
        if (r['source'] not in ('infinite_physical','new') or r['grid']!='physical' or
                r['selection']!='band' or r['signal'] not in SIGNALS or float(r['beta'])>.1):
            continue
        if not r['a_eff']:continue
        families[tuple(r[k] for k in keys)][float(r['beta'])]=(float(r['a_eff']),r['train_ranges'],int(r['train_n']))
    out=[]
    for key,temps in families.items():
        if 0 not in temps:continue
        ids=dict(zip(keys,key));L=int(ids['L']);probe=ids['probe'];placement=ids['placement'];sig=ids['signal']
        endpoint=endpoints[L,probe,placement];xx=(endpoint.x>=int(ids['x_lo']))&(endpoint.x<=int(ids['x_hi']))
        t=endpoint.times;v,ff=endpoint.signal('C')
        wl,wh=float(ids['win_lo']),float(ids['win_hi'])
        lo,hi=float(ids['band_lo']),float(ids['band_hi'])
        if ids['clock']=='physical':
            domain=xx[:,None]&(t[None,:]>=wl-1e-12)&(t[None,:]<=wh+1e-12)&(t>0)
        else:
            with np.errstate(divide='ignore'):vel=endpoint.x[:,None]/t
            domain=xx[:,None]&(vel>=wl-1e-12)&(vel<=wh+1e-12)&(t>=.25)&(t<=6)
        vals=v[domain]
        if not len(vals):continue
        gap=np.min(np.minimum(np.abs(vals-lo),np.abs(vals-hi)))
        err=np.max(ff[domain]);omega=2*(L-1+1.55*L)
        lip={'G_F':3,'G_delta':2,'D':6,'C':1}[sig]*omega
        sufficient=0.
        if gap>err and lo>20*err:
            sufficient=min((gap-err)/lip,.5/omega)
        a0,idx,n=temps[0]; bs=sorted(b for b in temps if b>0)
        row=dict(**ids,a_infty=a0,min_signal_margin=gap,working_floor=err,energy_diameter_upper=omega,
                 beta_stable_if_floor_bounds_error=sufficient,infinite_train_cells=n,
                 tested_positive_temperatures=len(bs),same_training_cells=sum(temps[b][1]==idx for b in bs))
        if bs:
            b=bs[0];a,idxb,_=temps[b]
            row.update(min_beta=b,a_beta=a,same_min_beta=int(idxb==idx),initial_difference_quotient=(a-a0)/b)
        out.append(row)
    cols=keys+['a_infty','min_signal_margin','working_floor','energy_diameter_upper','beta_stable_if_floor_bounds_error',
               'infinite_train_cells','tested_positive_temperatures','same_training_cells','min_beta','a_beta','same_min_beta','initial_difference_quotient']
    write_csv(dest/'fit_endpoint_stability.csv.gz',out,cols)


def robustness(out,limits):
    data=out/'data';figdir=out/'figures'
    curves=defaultdict(list);ray_curves=defaultdict(list)
    reps={};Ls=set()
    for r in read_csv(data/'fit_windows.csv.gz'):
        if r['source']=='new' and r['placement']=='center':
            L=int(r['L']);Ls.add(L)
            if L not in reps or (r['x_lo']=='4' and r['x_hi']=='7'):reps[L]=(int(r['x_lo']),int(r['x_hi']))
        if not r['a_eff'] or r['source'] not in ('new','infinite_physical') or r['placement']!='center' or r['probe'] not in ('XX','ZZ'):
            continue
        if float(r['band_lo'])!=1e-5 or float(r['band_hi'])!=.1:continue
        if r['clock'] in ('physical','modular') and (float(r['win_lo']),float(r['win_hi']))==(1,6):
            key=(r['source'],int(r['L']),r['probe'],r['signal'],r['clock'],int(r['x_lo']),r['selection'],r['grid'])
            curves[key].append((float(r['beta']),float(r['a_eff'])))
    for r in read_csv(data/'fit_ray_rates.csv.gz'):
        if r['source']!='new' or r['grid']!='physical' or r['probe'] not in ('XX','ZZ') or r['signal']!='G_delta':continue
        key=int(r['L']),r['probe'],float(r['beta']),float(r['v'])
        ray_curves[key].append((int(r['x']),float(r['phi_eff']),float(r['phi_derivative']) if r['phi_derivative'] else np.nan,
                                float(r['kappa_loc']) if r['kappa_loc'] else np.nan))
    if not Ls: return
    L=10 if 10 in Ls else max(Ls)
    xl=reps[L][0]
    colors={'G_F':'#0072b2','G_delta':'#d55e00','D':'#009e73','C':'#8a5198'}
    fig,aa=plt.subplots(2,3,figsize=(14,7.2),layout='constrained')
    for j,probe in enumerate(('XX','ZZ')):
        ax=aa[j,0]
        for sig in SIGNALS:
            items=sorted(curves.get(('new',L,probe,sig,'physical',xl,'band','physical'),[]))
            if items:ax.plot(*np.transpose(items),'.-',label=sig,color=colors[sig],lw=1)
        ax.set(xscale='log',yscale='log',xlabel='Inverse temperature β',ylabel='Descriptive length (sites)',title=f'{probe} · varying signal, L={L}, x={xl}–{xl+3}')
        if j==0:ax.legend(fontsize=8,ncol=2)
        ax=aa[j,1]
        for clk,st in [('physical','-'),('modular',':')]:
            for source,marker in [('band','.'),('common_hot','o'),('common_grid','x')]:
                items=sorted(curves.get(('new',L,probe,'G_F',clk,xl,source,clk),[]))
                if items:ax.plot(*np.transpose(items),linestyle=st,marker=marker,ms=3,lw=1,label=f'{clk}, {source}')
        inf=curves.get(('infinite_physical',L,probe,'G_F','physical',xl,'band','physical'))
        if inf:ax.axhline(inf[0][1],color='k',lw=.8,label='Infinite-T, physical H')
        ax.set(xscale='log',yscale='log',xlabel='Inverse temperature β',ylabel='Descriptive length (sites)',title=f'{probe} · clock and coordinate selection')
        if j==0:ax.legend(fontsize=7,ncol=2)
        ax=aa[j,2]
        for sig in SIGNALS:
            pts=[r for r in limits if r['L']==L and r['probe']==probe and r['placement']=='center' and r['signal']==sig]
            if pts:
                pts.sort(key=lambda r:r['beta']);ax.plot([r['beta'] for r in pts],[r['rms'] for r in pts],'.-',color=colors[sig],lw=1,label=sig)
        ax.set(xscale='log',yscale='log',xlabel='Inverse temperature β',ylabel=r'RMS departure from $C_\infty$',title=f'{probe} · identical cells, physical t = 0.25–2')
    save(fig,figdir,'fit_high_temperature')
    fig,aa=plt.subplots(4,3,figsize=(14,11),layout='constrained')
    for i,probe in enumerate(('XX','ZZ')):
        for j,vel in enumerate([2.,3.,4.]):
            ax=aa[2*i,j];bx=aa[2*i+1,j]
            for beta in CFG['figure_temperatures']:
                a=sorted(ray_curves.get((L,probe,beta,vel),[]))
                if a:
                    x,y,sl,local=np.transpose(a)
                    line,=ax.plot(x,y,'o-',ms=3,label=f'β={beta:g}')
                    bx.plot(x,sl,'o:',ms=3,color=line.get_color(),label=f'β={beta:g}')
                    bx.plot(x,local,'s-',ms=3,color=line.get_color())
            ax.set(xlabel='Distance x',ylabel=r'$-\log(G_\Delta)/t$',title=f'{probe} · x/t={vel:g} · L={L}')
            bx.set(xlabel='Distance x',ylabel='Inverse length (1/site)')
            bx.set_title('Spatial difference (solid), ray derivative (dotted)',fontsize=9)
            if i==0 and j==1 and ax.lines:ax.legend(fontsize=8,ncol=2)
            if not ax.lines:ax.text(.5,.5,'No resolved rising cells',ha='center',transform=ax.transAxes)
    save(fig,figdir,'fit_ray_drift')


def run(out):
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    (out/'figures').mkdir(exist_ok=True,parents=True)
    grids=load_groups([out/'data/dynamic_measurements.csv.gz'])
    fit_panels(grids,out/'figures')
    limits=limit_comparisons(grids,out/'data')
    size_comparison(grids,out/'data')
    offset_comparison(grids,out/'data')
    archival_grid_comparison(grids,out/'data')
    time_refinement(grids,out/'data')
    derivative_check(grids,out/'data')
    length_derivative(grids,out/'data')
    endpoint_stability(grids,out/'data')
    robustness(out,limits)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=ROOT/'results/markov_ratio')
    ap.add_argument('--smoke',action='store_true');run(ap.parse_args().out)
