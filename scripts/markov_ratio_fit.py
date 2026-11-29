"""Matched-temperature front fits on signed data and an independent archive reanalysis."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np

from markov_bound_fit import classify, write_csv
from modular_otoc.bound_io import compressed_text
from modular_otoc.markov_front import (contour_diagnostics, distance_windows, fit_window,
                                      sample_mask, threshold_rows)

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / 'configs/markov_ratio_fit.json').read_text())
OLD = json.loads((ROOT / 'configs/markov_bound_fit.json').read_text())
ARCHIVE = ROOT / 'results/markov_bound/data'
BASE_KEYS = ['source', 'L', 'probe', 'placement', 'beta', 'grid']
SIGNALS = ['G_F', 'G_delta', 'D', 'C']
FIT_FIELDS = BASE_KEYS + [
    'signal', 'clock', 'win_lo', 'win_hi', 'x_lo', 'x_hi', 'band_lo', 'band_hi', 'selection',
    'cohort_n', 'cohort_betas', 'points', 'distances', 'supported_distances', 'min_times',
    'min_rise', 'min_shared', 'train_n', 'val_n', 'intercept', 'kappa', 'a_eff', 'lambda_t',
    'lambda_s', 'v_t', 'v_s', 'se_kappa', 'se_lambda_native', 'kappa_floor_error', 'a_floor_error',
    'clock_kappa_difference', 'clock_relative_lambda_difference', 'kappa_all', 'lambda_native_all',
    'heldout', 'train_rmse', 'best_alt', 'alt_heldout', 'lambda_spread', 'kappa_spread', 'mixed_x',
    'mixed_s', 'accepted', 'contour_pass', 'contours', 'velocity_err', 'shift_err', 'reason',
    'fit_status', 'cell_ranges', 'train_ranges'
] + ['err_' + name for name in OLD['models'] if name != 'plane']
LOC_FIELDS = BASE_KEYS + ['signal','x','x_hi','clock_time','clock_hi','value','kappa_loc','kappa_floor',
                          'lambda_loc','lambda_floor','mixed','mixed_floor','a_loc']
RAY_FIELDS = BASE_KEYS + ['signal','v','x','clock_time','bracket_lo','bracket_hi','log_signal',
                          'phi_eff','phi_derivative','kappa_loc','log_floor']
CUT_FIELDS = BASE_KEYS + ['signal','clock_time','x_lo','x_hi','n','kappa','residual_log_rmse']


def read_csv(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', newline='') as stream:
        yield from csv.DictReader(stream)


class Table:
    def __init__(self, stream, keys):
        self.writer = csv.DictWriter(stream, keys, extrasaction='ignore', lineterminator='\n')
        self.writer.writeheader()
        self.count = 0

    def put(self, row):
        self.writer.writerow({k: (format(v, '.12g') if isinstance(v, (np.floating,float)) else v)
                              for k, v in row.items()})
        self.count += 1


@dataclass
class Grid:
    key: dict
    x: np.ndarray
    times: np.ndarray
    data: dict

    def signal(self, name):
        val = self.data[name[6:]] * -1 if name.startswith('minus_') else self.data[name]
        floor = self.data['floor']
        if name == 'D':
            base = self.data['base']
            floor = np.divide(floor, base, out=np.full_like(base,np.inf),
                              where=base > CFG['floor_factor'] * floor)
        return val, floor


def grid_from_rows(key, rows):
    a = np.asarray(rows, dtype=float)
    x, xi = np.unique(a[:,0].astype(int), return_inverse=True)
    times, ti = np.unique(a[:,1], return_inverse=True)
    if len(set(zip(xi,ti))) != len(rows):
        raise ValueError(f'duplicate cell in {key}')
    data = {}
    for j, name in enumerate(SIGNALS + ['base','floor']):
        data[name] = np.full((len(x),len(times)),np.nan)
        data[name][xi,ti] = a[:,j+2]
    return Grid(dict(zip(BASE_KEYS,key)), x, times, data)


def load_groups(paths, archive=False):
    buckets = defaultdict(list)
    for path in paths:
        for row in read_csv(path):
            if archive and row['model'] != 'tilted':
                continue
            beta = float(row['beta'])
            native = 'physical' if archive else row['grid']
            if native not in ['physical','modular','refinement']:
                continue
            if archive and beta == 0:
                continue   # archive beta=0 has repeated t=0 at different modular times
            source = 'archive' if archive else ('new' if beta > 0 else
                      ('frozen' if native=='modular' else 'infinite_physical'))
            key = (source, int(row['L']), row['probe'],row['placement'],beta,native)
            t = float(row['s'] if native == 'modular' else row['t_phys'])
            if t < 0:
                continue
            buckets[key].append((int(row['x']),round(t,12),*[float(row[k]) for k in SIGNALS+['base','floor']]))
    return [grid_from_rows(k, buckets.pop(k)) for k in sorted(buckets)]


def ranges(d, t, x):
    """Per-distance inclusive native-grid index ranges, e.g. 4:3-7,9;5:6."""
    result = []
    for i in np.unique(d):
        idx = t[d==i]
        runs = np.split(idx, np.flatnonzero(np.diff(idx)!=1)+1)
        span = ','.join(str(b[0]) if len(b)==1 else f'{b[0]}-{b[-1]}' for b in runs)
        result.append(f'{x[i]}:{span}')
    return ';'.join(result)


def intervals(native):
    clock = 'modular' if native == 'modular' else 'physical'
    for tag in [clock,'ray_'+clock]:
        for win in CFG[tag+'_windows']:
            yield tag,win


def window_selection(grid, values, floor, band, clock, win):
    """Build separate time/ray windows; retain the first contiguous signed lobe per x."""
    t = grid.times
    if clock.startswith('ray_'):
        with np.errstate(divide='ignore'):
            vel = grid.x[:,None]/t
        v = np.where((vel>=win[0]-1e-12)&(vel<=win[1]+1e-12), values,np.nan)
        cuts = [.25,12 if clock=='ray_modular' else 6]
    else:
        v, cuts = values,win
    return sample_mask(v,floor,t,t,*band,*cuts,CFG['floor_factor'])


def clock_check(t, x, y, beta, native):
    """Independently solve both clock parameterizations with scale-aware QR."""
    if beta <= 0:
        return np.nan, np.nan
    st = t if native=='modular' else t/beta
    pt = beta*t if native=='modular' else t
    def solve(z):
        scale=np.std(z)
        A=np.column_stack([np.ones(len(z)),(z-np.mean(z))/scale,-x])
        v=np.linalg.lstsq(A,y,rcond=None)[0]
        return v[1]/scale,v[2]
    ls,ks=solve(st);lt,kt=solve(pt)
    return abs(ks-kt),abs(ls-beta*lt)/max(1e-12,abs(ls),abs(beta*lt))


def plane(grid, x_idx, values, floor, band, mask, crossings, id_fields, native_indices=None):
    """Run the frozen shape tests on the explicitly selected mask and report split uncertainty."""
    x=grid.x[x_idx]; t=grid.times
    masked = np.where(mask[x_idx], values[x_idx],np.nan)
    result,m=fit_window(x,t,t,masked,floor[x_idx],band,[0,float(np.max(t))],OLD,return_map=True)
    row=dict(**grid.key, **id_fields, **result)
    row['fit_status']='coverage_or_rank'
    if m is None:
        return row
    d,j,tr=m['d'],m['t'],m['train'];y=m['y']
    native=grid.key['grid'];beta=grid.key['beta']
    A=np.column_stack([np.ones(len(j)),t[j],-x[d]])
    full=np.linalg.lstsq(A,y,rcond=None)[0]
    row['kappa_all']=full[2]; row['lambda_native_all']=full[1]
    sample=t[j][tr]
    sse=np.sum((m['fit'][tr]-y[tr])**2)
    if tr.sum()>3:
        influence=np.linalg.pinv(A[tr])
        se=np.sqrt(np.sum(influence**2,axis=1)*sse/(tr.sum()-3))
        row.update(se_kappa=se[2],se_lambda_native=se[1])
    k=result['kappa'];lam=result['lam']
    row['clock_kappa_difference'],row['clock_relative_lambda_difference']=clock_check(sample,x[d][tr],y[tr],beta,native)
    if native=='modular':
        row['lambda_s']=lam
        if beta>0: row['lambda_t']=lam/beta
    else:
        row['lambda_t']=lam
        if beta>0: row['lambda_s']=lam*beta
    if min(k,lam)>0:
        row.update(a_eff=1/k,fit_status='descriptive')
        for c in ['s','t']:
            if 'lambda_'+c in row: row['v_'+c]=row['lambda_'+c]/k
        dk=row['kappa_floor_error']
        if k>dk: row['a_floor_error']=dk/(k*(k-dk))
    else:
        row['fit_status']='nonpositive_slope'
    jj=j if native_indices is None else native_indices[j]
    row.update(cell_ranges=ranges(d,jj,x),train_ranges=ranges(d[tr],jj[tr],x))
    support=(float(t[j].min()),float(t[j].max()))
    if not id_fields['clock'].startswith('ray_'):
        support=(id_fields['win_lo'],id_fields['win_hi'])
    if id_fields['clock'].startswith('ray_'):
        # Independent threshold midpoints must lie inside the same ray interval at their own x.
        crossings = [r for r in crossings if r['status']=='grid_bracket' and
                     id_fields['win_lo']<=2*r['x']/(r['lo']+r['hi'])<=id_fields['win_hi']]
    diag=contour_diagnostics(crossings,lam,k,set(x),band,support)
    tol=OLD['contour_velocity_and_shift_relative_tolerance']
    row.update(**diag,contour_pass=int(diag['contours']>=OLD['minimum_supported_thresholds'] and
                                      diag['velocity_err']<=tol and diag['shift_err']<=tol))
    return row


def quartets(x):
    # The reduced six-site smoke scan has only distances 1..4.
    if np.array_equal(x, np.arange(1,5)):
        yield np.arange(4)
    for lo,hi in CFG['distance_windows']:
        if all(v in x for v in range(lo,hi+1)):
            yield np.flatnonzero((x>=lo)&(x<=hi))


def explore(grid,sink):
    for sig in CFG['signals']:
        val,f=grid.signal(sig)
        rr=threshold_rows(grid.x,grid.times,val,f,OLD['thresholds'],CFG['floor_factor'])
        for clock,win in intervals(grid.key['grid']):
            for band in CFG['bands']:
                mask=window_selection(grid,val,f,band,clock,win)
                for ii in quartets(grid.x):
                    ids=dict(signal=sig,clock=clock,win_lo=win[0],win_hi=win[1],band_lo=band[0],band_hi=band[1],
                             selection='band',x_lo=int(grid.x[ii[0]]),x_hi=int(grid.x[ii[-1]]),cohort_n=1)
                    sink.put(plane(grid,ii,val,f,band,mask,rr,ids))


def common(grids,sink):
    """Use fully identical physical cells, including the exact training/holdout split."""
    groups=defaultdict(list)
    for g in grids:
        if g.key['source']=='new' and g.key['placement']=='center' and g.key['grid'] in ('physical','modular') and g.key['probe'] in ('XX','ZZ'):
            groups[tuple(g.key[k] for k in ['L','probe','placement','grid'])].append(g)
    for _,samples in sorted(groups.items()):
        for name,cohort in [('common_grid',samples),('common_hot',[g for g in samples if g.key['beta']<=.1])]:
            if len(cohort)<3:continue
            xs=np.array(sorted(set.intersection(*(set(g.x) for g in cohort))))
            ts=np.array(sorted(set.intersection(*(set(g.times) for g in cohort))))
            if len(xs)<4 or not len(ts):continue
            sub=[];indices=[]
            for g in cohort:
                ti=np.searchsorted(g.times,ts)
                indices.append(ti)
                loc=np.ix_(np.searchsorted(g.x,xs),ti)
                sub.append(Grid(g.key,xs,ts,{k:v[loc] for k,v in g.data.items()}))
            for sig in SIGNALS:
                rr=[];data=[]
                for g in sub:
                    val,f=g.signal(sig);data.append((val,f))
                    rr.append(threshold_rows(xs,ts,val,f,OLD['thresholds'],CFG['floor_factor']))
                for clock,win in intervals(sub[0].key['grid']):
                    if clock=='ray_modular':continue
                    for band in [CFG['bands'][1],CFG['bands'][3]]:
                        mask=np.logical_and.reduce([window_selection(g,val,f,band,clock,win) for g,(val,f) in zip(sub,data)])
                        for ii in quartets(xs):
                            ids=dict(signal=sig,clock=clock,win_lo=win[0],win_hi=win[1],band_lo=band[0],band_hi=band[1],
                                     selection=name,x_lo=xs[ii[0]],x_hi=xs[ii[-1]],cohort_n=len(cohort),
                                     cohort_betas='|'.join(format(g.key['beta'],'.8g') for g in sub))
                            for g,(val,f),cross,ti in zip(sub,data,rr,indices):
                                sink.put(plane(g,ii,val,f,band,mask,cross,ids,ti))


def registered(grids, dest, smoke):
    windows=[];arrivals=[]
    for g in grids:
        if g.key['grid']!='physical':continue
        beta=g.key['beta'];x=g.x;t=g.times
        s=t/beta if beta else t
        key=dict(model=g.key['source'],param=f'beta={beta:g}',L=g.key['L'],probe=g.key['probe'],
                 placement=g.key['placement'],generator='Gibbs' if beta else 'H_at_infinite_T')
        for sig in CFG['signals']:
            values,floor=g.signal(sig)
            rr=threshold_rows(x,s,values,floor,OLD['thresholds'],OLD['floor_multiplier'])
            arrivals.extend(dict(**key,signal=sig,**r) for r in rr)
            for tag,xx in distance_windows(x):
                qi=np.isin(x,xx)
                for bi,band in enumerate(OLD['bands']):
                    for wi,win in enumerate(OLD['time_windows']):
                        fit,_=fit_window(xx,s,t,values[qi],floor[qi],band,win,OLD)
                        if 'kappa' in fit:
                            good=(t>=win[0]-1e-12)&(t<=win[1]+1e-12)
                            support=(s[good].min(),s[good].max()) if good.any() else None
                            cd=contour_diagnostics(rr,fit['lam'],fit['kappa'],set(xx),band,support)
                            tol=OLD['contour_velocity_and_shift_relative_tolerance']
                            fit.update(**cd,contour_pass=int(cd['contours']>=2 and cd['velocity_err']<=tol and cd['shift_err']<=tol))
                        windows.append(dict(**key,signal=sig,distance_id=tag,x_lo=xx[0],x_hi=xx[-1],band_id=bi,time_id=wi,**fit))
    families=classify(windows,OLD)
    from markov_bound_fit import METRICS,KEYS
    columns=list(KEYS)+['signal','distance_id','x_lo','x_hi','band_id','time_id']+list(METRICS)+['err_'+k for k in OLD['models'] if k!='plane']
    write_csv(dest/'fit_registered.csv.gz',windows,columns)
    write_csv(dest/'fit_families.csv',families)
    write_csv(dest/'fit_thresholds.csv.gz',arrivals)
    return len(windows),sum(w['accepted'] for w in windows),sum(f['status']=='credible_finite_size_front' for f in families)


def baseline(dest):
    """Rebuild the published estimator from raw cells and independently check the prior fit rows."""
    gs=load_groups([ARCHIVE/'dynamic_gibbs.csv',ARCHIVE/'dynamic_ultrahot.csv'],archive=True)
    ref={}
    for r in read_csv(ARCHIVE/'joint_windows.csv.gz'):
        if (r['model'],r['L'],r['placement'],r['band_id'],r['time_id'],r['x_lo'],r['x_hi'],r['signal'])==('tilted','10','center','1','2','4','7','G_F'):
            ref[float(r['param'].split('=')[1]),r['probe']]=r
    static=defaultdict(dict)
    for r in read_csv(ARCHIVE/'static_quantum.csv'):
        if r['model']=='tilted' and r['L']=='12' and r['geometry']=='G2_1' and r['b'] in ['1','2']:
            static[float(r['param'].split('=')[1])][int(r['b'])]=r
    result=[]
    for g in gs:
        key=g.key
        if key['L']!=10 or key['placement']!='center' or key['probe'] not in ('XX','ZZ'):continue
        x=g.x;ii=np.flatnonzero((x>=4)&(x<=7));b=key['beta']
        val,f=g.signal('G_F')
        band=OLD['bands'][1];win=OLD['time_windows'][2];mask=window_selection(g,val,f,band,'physical',win)
        rr=threshold_rows(x,g.times,val,f,OLD['thresholds'],10)
        row=plane(g,ii,val,f,band,mask,rr,dict(signal='G_F',clock='physical',win_lo=1,win_hi=6))
        old=ref[b,key['probe']]
        s=static.get(b)
        kM=np.log(float(s[1]['CMI'])/float(s[2]['CMI'])) if s else np.nan
        result.append(dict(beta=b,probe=key['probe'],L=10,static_L=12,geometry='G2_1',b_lo=1,b_hi=2,
                           xi_M_eff=1/kM,a_eff=row['a_eff'],ratio=kM*row['a_eff'],kappa=row['kappa'],lambda_t=row['lambda_t'],
                           lambda_s=row['lambda_s'],heldout=row['heldout'],status=row['reason'],n_train=row['train_n'],n_hold=row['val_n'],
                           a_all_cells=1/row['kappa_all'],archive_abs_delta=abs(row['a_eff']-1/float(old['kappa'])),
                           last_observed_t=g.times.max(),cell_ranges=row['cell_ranges'],train_ranges=row['train_ranges']))
    write_csv(dest/'fit_baseline.csv',sorted(result,key=lambda z:(z['beta'],z['probe'])))
    return gs


def local_and_ray(grid, local, ray, cuts):
    """Save first/mixed log derivatives and estimate the rate along fixed velocities."""
    if grid.key['grid']=='refinement' or grid.key['placement']!='center' or grid.key['probe'] not in ('XX','ZZ'):
        return
    if grid.key['source'] in ('frozen','archive'):
        return
    t=grid.times; xs=grid.x
    for sig in SIGNALS:
        g,f=grid.signal(sig)
        ok=(g>CFG['floor_factor']*f)&(g<=.1)&(t>0)
        logs=np.full_like(g,np.nan);err=logs.copy()
        logs[ok]=np.log(g[ok]);err[ok]=-np.log1p(-f[ok]/g[ok])
        with np.errstate(invalid='ignore'):
            ks = -np.diff(logs,axis=0)/np.diff(xs)[:,None]
            dk = (err[1:]+err[:-1])/np.diff(xs)[:,None]
            ls = np.diff(logs,axis=1)/np.diff(t)
            dl = (err[:,1:]+err[:,:-1])/np.diff(t)
            mix = -np.diff(ks,axis=1)/np.diff(t)
            dm = (dk[:,1:]+dk[:,:-1])/np.diff(t)
        for i,j in zip(*np.where(ok)):
            row=dict(**grid.key,signal=sig,x=xs[i],clock_time=t[j],value=g[i,j])
            if i+1<len(xs) and np.isfinite(ks[i,j]):
                row.update(x_hi=xs[i+1],kappa_loc=ks[i,j],kappa_floor=dk[i,j])
                if ks[i,j]>0:row['a_loc']=1/ks[i,j]
            if j+1<len(t) and np.isfinite(ls[i,j]):
                row.update(clock_hi=t[j+1],lambda_loc=ls[i,j],lambda_floor=dl[i,j])
            if i+1<len(xs) and j+1<len(t) and np.isfinite(mix[i,j]):
                row.update(mixed=mix[i,j],mixed_floor=dm[i,j])
            if 'kappa_loc' in row or 'lambda_loc' in row:local.put(row)
        for ii in quartets(xs):
            jj=np.flatnonzero(np.all(ok[ii],axis=0))
            if not len(jj):continue
            xx=xs[ii]
            A=np.column_stack([np.ones(len(xx)),-xx])
            y=logs[np.ix_(ii,jj)]
            coef=np.linalg.lstsq(A,y,rcond=None)[0]
            res=np.sqrt(np.mean((A@coef-y)**2,axis=0))
            for n,j in enumerate(jj):
                cuts.put(dict(**grid.key,signal=sig,clock_time=t[j],x_lo=xx[0],x_hi=xx[-1],n=len(ii),kappa=coef[1,n],residual_log_rmse=res[n]))
        # Interpolate only on rising resolved small-signal samples; never extrapolate.
        for i,x in enumerate(xs):
            rows=[]
            for v in CFG['ray_velocities']:
                tv=x/v;j=np.searchsorted(t,tv,side='right')
                if j==0 or j>=len(t):continue
                j0=j-1
                if not (ok[i,j0] and ok[i,j]) or g[i,j]<g[i,j0]:continue
                a=(tv-t[j0])/(t[j]-t[j0]);y=(1-a)*logs[i,j0]+a*logs[i,j]
                row=dict(**grid.key,signal=sig,v=v,x=x,clock_time=tv,bracket_lo=t[j0],bracket_hi=t[j],
                         log_signal=y,phi_eff=-y/tv,log_floor=(1-a)*err[i,j0]+a*err[i,j])
                if i+1<len(xs) and np.all(np.isfinite(ks[i,[j0,j]])):
                    row['kappa_loc']=(1-a)*ks[i,j0]+a*ks[i,j]
                rows.append(row)
            for j,row in enumerate(rows):
                if 0<j<len(rows)-1 and (rows[j+1]['v']-rows[j-1]['v']<=1.000001):
                    row['phi_derivative']=(rows[j+1]['phi_eff']-rows[j-1]['phi_eff'])/(rows[j+1]['v']-rows[j-1]['v'])
                ray.put(row)


def calibrate(dest):
    """Generate separate noisily perturbed synthetic fields and recover both sides of equality."""
    cfg=CFG['synthetic'];rng=np.random.default_rng(cfg['seed'])
    s=np.arange(0,6.001,.05);x=np.arange(1,9)
    lam=cfg['known_lambda']; k=cfg['known_kappa']
    records=[]
    for model in ['separable_below','separable_above','curved']:
        dists=np.arange(1,13);xi=1. if model.endswith('above') else 3.
        info=-dists/xi+rng.normal(0,.0007,len(dists))
        km=-np.polyfit(dists[:9],info[:9],1)[0]
        for L in [16,20]:
            if model=='curved':
                with np.errstate(divide='ignore'):
                    smooth=.09*np.exp(-1.8*np.maximum(0,x[:,None]+2-1.6*s)**2/np.maximum(1e-9,s))
            else:
                smooth=8e-6*np.exp(lam*s-k*x[:,None])
            g=np.minimum(.11,smooth*np.exp(rng.normal(0,.00035,smooth.shape)))
            g[g<1e-8]=0.
            f=np.full_like(g,1e-9)
            rr=threshold_rows(x,s,g,f,OLD['thresholds'],10)
            for lo,xx in distance_windows(x):
                use=np.isin(x,xx)
                for bi,band in enumerate(OLD['bands']):
                    for wi,win in enumerate(OLD['time_windows']):
                        r,_=fit_window(xx,s,s,g[use],f[use],band,win,OLD)
                        if 'kappa' in r:
                            diag=contour_diagnostics(rr,r['lam'],r['kappa'],set(xx),band,win)
                            r.update(**diag,contour_pass=int(diag['contours']>=2 and diag['velocity_err']<=.35 and diag['shift_err']<=.35))
                        records.append(dict(model='synthetic_'+model,param='fixed',L=L,probe='synthetic',placement='center',generator='synthetic',
                                            signal='G_F',distance_id=lo,x_lo=xx[0],x_hi=xx[-1],band_id=bi,time_id=wi,static_rate=km,**r))
    families=classify(records,OLD)
    for f in families:
        if f['kappa']:
            km=next(r['static_rate'] for r in records if r['model']==f['model'])
            f.update(static_rate=km,ratio=km/f['kappa'])
        else: f.update(static_rate='',ratio='')
    write_csv(dest/'fit_calibration.csv',families)
    return families


def exploratory_status(dest):
    """Apply a matching-size sensitivity check to shape and contour passes in expanded windows."""
    keys=['source','probe','placement','beta','grid','signal','clock','selection']
    states=defaultdict(lambda:dict(n=0,valid=0,single=0,threshold=0,sizes=set(),pass_rows=[]))
    for r in read_csv(dest/'fit_windows.csv.gz'):
        state=states[tuple(r[k] for k in keys)]
        state['sizes'].add(int(r['L']));state['n']+=1;state['valid']+=int(bool(r['a_eff']))
        if r['accepted']=='1':
            state['single']+=1
            if r['contour_pass']=='1':
                state['threshold']+=1;state['pass_rows'].append(r)
    out=[]
    for ids,d in states.items():
        sizes=sorted(d['sizes']);compatible=False
        groups=defaultdict(list)
        if len(sizes)>=2:
            for r in d['pass_rows']:
                if int(r['L']) in sizes[-2:]:
                    groups[tuple(r[k] for k in ('x_lo','x_hi','win_lo','win_hi'))].append(r)
            for v in groups.values():
                # Both original signal bands must pass at both measured sizes in the same quartet.
                v=[r for r in v if (float(r['band_lo']),float(r['band_hi'])) in [tuple(b) for b in OLD['bands']]]
                if len({(r['L'],r['band_lo']) for r in v})!=4:continue
                slopes=['kappa','lambda_s' if v[0]['lambda_s'] else 'lambda_t']
                if all(np.ptp([float(r[k]) for r in v])<=.25*np.median([float(r[k]) for r in v]) for k in slopes):
                    compatible=True;break
        out.append(dict(**dict(zip(keys,ids)),sizes='|'.join(map(str,sizes)),windows=d['n'],positive=d['valid'],
                        single_shape_passes=d['single'],single_contour_checked_passes=d['threshold'],
                        matching_two_size_two_band=int(compatible)))
    write_csv(dest/'fit_exploratory_status.csv',out)
    return sum(r['single_shape_passes'] for r in out),sum(r['single_contour_checked_passes'] for r in out),sum(r['matching_two_size_two_band'] for r in out)


def run(out,smoke=False):
    start=time.perf_counter()
    dest=out/'data';dest.mkdir(exist_ok=True,parents=True)
    gs_archive=baseline(dest)
    grids=load_groups([dest/'dynamic_measurements.csv.gz'])
    if not grids:raise ValueError('No new time series were supplied.')
    cal=calibrate(dest)
    if sum(z['status']=='credible_finite_size_front' for z in cal)!=2:
        raise ValueError('Synthetic calibration failed')
    grids_for_fit=grids if smoke else gs_archive+grids
    with ExitStack() as stack:
        def table(name,keys):
            return Table(stack.enter_context(compressed_text(dest/(name+'.csv.gz'))),keys)
        win=table('fit_windows',FIT_FIELDS);loc=table('fit_local_slopes',LOC_FIELDS)
        ray=table('fit_ray_rates',RAY_FIELDS);cut=table('fit_spatial_cuts',CUT_FIELDS)
        axis=table('fit_native_axes',BASE_KEYS+['time_index','clock_time'])
        for idx,g in enumerate(grids_for_fit):
            for j,t in enumerate(g.times):axis.put(dict(**g.key,time_index=j,clock_time=t))
            explore(g,win)
            local_and_ray(g,loc,ray,cut)
            if idx%50==0:print(f'Processed {idx+1}/{len(grids_for_fit)} native grids, {win.count:,} windows',flush=True)
        common(grids,win)
    extra_shape,extra_threshold,extra_stable=exploratory_status(dest)
    n,passed,promoted=registered(grids,dest,smoke)
    data=dict(smoke=smoke,python=platform.python_version(),numpy=np.__version__,new_native_grids=len(grids),registered_windows=n,
              single_passes=passed,promotions=promoted,exploratory_single_passes=extra_shape,exploratory_threshold_passes=extra_threshold,
              exploratory_matching_families=extra_stable,windows=win.count,local_rows=loc.count,ray_rows=ray.count,spatial_cuts=cut.count,
              seconds=time.perf_counter()-start,peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024))
    (out/'logs').mkdir(exist_ok=True)
    (out/'logs/fit.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'results/markov_ratio')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--baseline-only',action='store_true')
    args=ap.parse_args()
    if args.baseline_only:
        (args.out/'data').mkdir(parents=True,exist_ok=True);baseline(args.out/'data')
    else:
        run(args.out,args.smoke)
