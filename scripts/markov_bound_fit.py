"""Fit and challenge positive spatiotemporal fronts on all registered windows."""
import argparse
import csv
import gzip
import io
import platform
import resource
import time
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from modular_otoc.markov_front import contour_diagnostics, distance_windows, fit_window, threshold_rows

KEYS=("model","param","L","probe","placement","generator")
SIGNALS=("G_F","G_delta","D","C","minus_G_F")
METRICS=("points","distances","supported_distances","min_times","min_rise","min_shared","accepted","reason","intercept",
         "lam","kappa","heldout","train_rmse","min_x","max_x","train_n","val_n","best_alt","alt_heldout",
         "max_train_log_floor","lambda_floor_error","kappa_floor_error","lambda_spread","kappa_spread","mixed_x","mixed_s","contours","velocity_err","shift_err","contour_pass")


def write_csv(path, rows, columns=None):
    columns=columns or list(dict.fromkeys(k for r in rows for k in r))
    if path.suffix==".gz":
        with path.open('wb') as binary:
            with gzip.GzipFile(filename='', mode='wb', fileobj=binary, mtime=0) as archive:
                with io.TextIOWrapper(archive,encoding='utf8',newline='') as stream:
                    writer=csv.DictWriter(stream,columns,extrasaction='ignore',lineterminator='\n')
                    writer.writeheader()
                    writer.writerows(rows)
    else:
        with path.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,columns,extrasaction='ignore',lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


def synthetic(cfg):
    rng=np.random.default_rng(cfg['synthetic_seed'])
    out=[]; static=[]
    for kind in ['exp_below','exp_above','quadratic','gaussian','periodic','algebraic','ray','flat']:
        for L in [16,20]:
            tt=np.arange(0,6.001,.05)
            xs=np.arange(1,9)
            b=np.arange(1,13)
            truth_xi=3. if kind=='exp_below' else 1.
            info=.11*np.exp(-b/truth_xi+rng.normal(0,0.001,len(b)))
            training=b<=9
            kM=-np.polyfit(b[training],np.log(info[training]),1)[0]
            for i in range(len(b)):
                static.append(dict(model=kind,L=L,b=b[i],CMI=info[i],xi_true=truth_xi,fit_kappa_M=kM,
                                   heldout=int(not training[i])))
            for x in xs:
                s=tt; e=8e-6*np.exp(-.55*x)
                if kind.startswith('exp_'): val=e*np.exp(1.7*s)
                elif kind=='quadratic': val=.003*np.exp(-.55*x)*s**2
                elif kind=='gaussian': val=.025*np.exp(-.55*x)*(-np.expm1(-(.9*s)**2))
                elif kind=='periodic':val=.02*np.exp(-.55*x)*(1-np.cos(1.7*s))
                elif kind=='algebraic':val=8e-6*x**-2.*np.exp(1.7*s)
                elif kind=='ray':
                    val=np.zeros_like(s)
                    val[1:]=.09*np.exp(-1.8*np.maximum(0,x+2-1.6*s[1:])**2/s[1:])
                else: val=np.zeros_like(s)
                val=np.minimum(.11,val*np.exp(rng.normal(0,.00035,len(s))))
                val[val<1e-8]=0.
                for t,v in zip(s,val):
                    out.append(dict(model="synthetic_"+kind,param="fixed",L=L,probe="calibration",placement="center",
                                    generator="synthetic",x=x,b=x-1,s=t,t_phys=t,raw=1-v,base=1-val[0],a_w=1,a_v=1,
                                    F_conn=-v,G_F=v,G_delta=v-val[0],D=(v-val[0])/(1-val[0]),C=np.nan,floor=1e-9))
    return out,static


def fields(rows):
    sx=sorted(set(float(r['s']) for r in rows if float(r['s'])>=0))
    dx=sorted(set(int(r['x']) for r in rows))
    s=np.asarray(sx);x=np.asarray(dx)
    si={t:j for j,t in enumerate(sx)}; xi={xx:i for i,xx in enumerate(dx)}
    vals={name:np.full((len(x),len(s)),np.nan) for name in (*SIGNALS[:-1],"floor","base","raw","F_conn","a_w","a_v")}
    clock=np.empty_like(s)
    for row in rows:
        t=float(row['s'])
        if t<0:continue
        i,j=xi[int(row['x'])],si[t]
        # Beta labels designate a Gibbs physical-clock window. Zero beta has frozen flow.
        clock[j]=float(row['t_phys']) if str(row['param']).startswith('beta=') else t
        for name in vals:
            vals[name][i,j]=float(row[name])
    vals['minus_G_F']=-vals['G_F']
    return x,s,clock,vals


def subset_envelopes(key,x,s,clock,g,floor,cfg,common):
    good=(np.abs(g)>=1e-6)&(np.abs(g)<=.1)&(np.abs(g)>cfg['floor_multiplier']*floor)
    good &= (clock>=.25)&(clock<=4)
    p,t=np.where(good)
    shared=np.isin(x[p],list(common[0])) & np.isin(np.round(clock[t],10),list(common[1]))
    for k in cfg['envelope_trial_spatial_rates']:
        for lam in cfg['envelope_trial_growth_rates_per_window_clock']:
            if not len(p):
                yield dict(**key,trial_k=k,trial_lambda_clock=lam,points=0,log_C_required=np.nan,at_x="",at_s="",common_points=0,log_C_common=np.nan)
                continue
            ratios=np.log(np.abs(g[p,t]))+k*x[p]-lam*clock[t]
            j=np.argmax(ratios)
            yield dict(**key,trial_k=k,trial_lambda_clock=lam,points=len(p),log_C_required=ratios[j],at_x=x[p[j]],at_s=s[t[j]],
                       common_points=int(shared.sum()),log_C_common=max(ratios[shared],default=np.nan))


def contour_scales(arrivals):
    """Observable contour slopes and inter-threshold shifts independent of any fitted plane."""
    records=[]
    family=defaultdict(dict)
    for r in arrivals:
        if r['status']=='grid_bracket':
            k=tuple(r[n] for n in KEYS)+ (r['signal'],)
            family[k].setdefault(r['eta'],{})[r['x']]=(r['lo'],r['hi'])
    for key,levels in family.items():
        ids=dict(zip((*KEYS,'signal'),key))
        for eta,items in levels.items():
            xs=np.array(sorted(items))
            if len(xs)<4:continue
            l,h=np.array([items[x] for x in xs]).T
            coef=(xs-np.mean(xs))/sum((xs-np.mean(xs))**2)
            mids=(l+h)/2
            slope=coef@mids
            slope_l=np.sum(np.minimum(coef*l,coef*h))
            slope_h=np.sum(np.maximum(coef*l,coef*h))
            err=np.sqrt(np.mean((mids-mids.mean()-slope*(xs-xs.mean()))**2))
            records.append(dict(**ids,kind='arrival_vs_x',eta=eta,eta2='',count=len(xs),x_min=min(xs),x_max=max(xs),
                                slope_or_shift=slope,lo=slope_l,hi=slope_h,v_or_lambda=1/slope if slope>0 else np.nan,
                                rmse_s=err))
        etas=sorted(levels)
        for lo,hi in zip(etas,etas[1:]):
            xs=sorted(levels[lo].keys()&levels[hi].keys())
            if len(xs)<4:continue
            al,ah=np.array([levels[lo][x] for x in xs]).T
            bl,bh=np.array([levels[hi][x] for x in xs]).T
            delta=((bl+bh)-(al+ah))/2
            shift=np.median(delta)
            records.append(dict(**ids,kind='threshold_shift',eta=lo,eta2=hi,count=len(xs),x_min=min(xs),x_max=max(xs),
                                slope_or_shift=shift,lo=np.median(bl-ah),hi=np.median(bh-al),
                                v_or_lambda=np.log(hi/lo)/shift if shift>0 else np.nan,rmse_s=rmse_local(delta-shift)))
    return records


def rmse_local(v):
    return float(np.sqrt(np.mean(v*v)))


def fraction_spread(values):
    return float(np.ptp(values)/np.median(values)) if len(values)>1 else 0.


def sustain(windows,cfg):
    """Require both bands and a common distance interval at the two largest measured sizes."""
    sizes=sorted({int(w['L']) for w in windows})
    selected=[w for w in windows if w.get('accepted') and w.get('contour_pass')]
    eligible=[]
    if len(sizes)>=2:
        for w in selected:
            if int(w['L'])!=sizes[-1]:continue
            pair=[z for z in selected if int(z['L']) in sizes[-2:] and w['time_id']==z['time_id']
                  and min(int(w['x_hi']),int(z['x_hi']))-max(int(w['x_lo']),int(z['x_lo']))+1>=cfg['min_distances']]
            # Matching across both the cutoff band and the size is required.
            if len({(z['L'],z['band_id']) for z in pair})!=len(cfg['bands'])*2:continue
            if max(fraction_spread([z[k] for z in pair]) for k in ['lam','kappa'])>cfg['maximum_relative_size_or_window_drift']:continue
            eligible=pair
            break
    return eligible


def classify(all_windows,cfg):
    by_family=defaultdict(list)
    for w in all_windows:
        by_family[tuple(w[k] for k in KEYS if k!='L')+(w['signal'],)].append(w)
    meta_keys=[k for k in KEYS if k!='L']+['signal']
    out=[]
    for group,ww in by_family.items():
        info=dict(zip(meta_keys,group))
        is_syn=info['generator']=='synthetic'
        good=sustain(ww,cfg)
        planes=[w for w in ww if 'heldout' in w]
        promoted=bool(good)
        if 'bilocal' in info['model'].lower():status="excluded_growing_support";promoted=False
        elif promoted:status="credible_finite_size_front"
        elif any(w['accepted'] for w in ww):status="unresolved_contours_or_size"
        elif any((w.get('min_rise',0)>=1 and w['min_times']>=4 and w['min_shared']>=2 and w['distances']>=4) for w in planes):
            status="no_exponential_regime_in_windows"
        elif is_syn or info['model'].lower().startswith(('nn','classical','product')):status="no_exponential_regime_in_windows"
        else:status="unresolved_coverage"
        row=dict(**info,L_values="|".join(map(str,sorted(set(int(w['L']) for w in ww)))),
                 windows=len(ww),descriptive_planes=len(planes),single_window_passes=sum(w['accepted'] for w in ww),
                 contour_checked_passes=sum(w.get('contour_pass',0) and w.get('accepted',0) for w in ww),
                 status=status,lam="",kappa="",a="",v="",lam_min="",lam_max="",kappa_min="",kappa_max="")
        if promoted:
            la=np.median([z['lam'] for z in good]);k=np.median([z['kappa'] for z in good])
            row.update(lam=la,kappa=k,a=1/k,v=la/k,lam_min=min(z['lam'] for z in good),lam_max=max(z['lam'] for z in good),
                       kappa_min=min(z['kappa'] for z in good),kappa_max=max(z['kappa'] for z in good))
        out.append(row)
    return out


def analyze(rows,cfg):
    by_key=defaultdict(list)
    for r in rows:
        by_key[tuple(r[k] for k in KEYS)].append(r)
    common={}
    for group,recs in by_key.items():
        if group[-1]=='synthetic' or 'bilocal' in str(group[0]).lower():
            continue
        pair=group[:2]+group[3:]
        xs={int(r['x']) for r in recs}
        clock_field='t_phys' if str(group[1]).startswith('beta=') else 's'
        ts={round(float(r[clock_field]),10) for r in recs if float(r['s'])>=0}
        if pair in common:
            common[pair][0].intersection_update(xs)
            common[pair][1].intersection_update(ts)
        else:common[pair]=(xs,ts)
    all_windows=[];arrivals=[];envelopes=[]
    for group,records in sorted(by_key.items()):
        x,s,clock,vs=fields(records)
        key=dict(zip(KEYS,group))
        if len(s)<2:continue
        for signal in (['G_F'] if key['generator']=='synthetic' else SIGNALS):
            g=vs[signal]; f=vs['floor']
            if signal=='D':
                f=np.divide(f,vs['base'],out=np.full_like(f,np.inf),where=vs['base']>cfg['floor_multiplier']*f)
            ident=dict(**key,signal=signal)
            rr=threshold_rows(x,s,g,f,cfg['thresholds'],cfg['floor_multiplier'])
            arrivals.extend(dict(**ident,**r) for r in rr)
            pair=group[:2]+group[3:]
            if pair in common:
                envelopes.extend(subset_envelopes(ident,x,s,clock,g,f,cfg,common[pair]))
            for dtag,xv in distance_windows(x):
                select=np.isin(x,xv)
                for bi,band in enumerate(cfg["bands"]):
                    for ti,win in enumerate(cfg['time_windows']):
                        fit,_=fit_window(xv,s,clock,g[select],f[select],band,win,cfg)
                        out=dict(**ident,distance_id=dtag,x_lo=xv[0],x_hi=xv[-1],band_id=bi,time_id=ti,**fit)
                        if 'lam' in fit:
                            active=(clock>=win[0]-1e-12)&(clock<=win[1]+1e-12)
                            a=s[active]
                            cd=contour_diagnostics(rr, fit['lam'],fit['kappa'],set(xv),band,[a.min(),a.max()] if len(a) else None)
                            tol=cfg['contour_velocity_and_shift_relative_tolerance']
                            out.update(**cd,contour_pass=int(cd['contours']>=cfg['minimum_supported_thresholds'] and cd['velocity_err']<=tol and cd['shift_err']<=tol))
                        all_windows.append(out)
    previous={}
    id_fields=tuple(k for k in KEYS if k!='L')+('signal','trial_k','trial_lambda_clock')
    for e in sorted(envelopes,key=lambda z:int(z['L'])):
        key=tuple(e[c] for c in id_fields)
        e['previous_L']=''
        e['heldout_log_excess']=e['common_heldout_log_excess']=np.nan
        if key in previous:
            prev=previous[key]
            e['previous_L']=prev['L']
            e['heldout_log_excess']=e['log_C_required']-prev['log_C_required']
            e['common_heldout_log_excess']=e['log_C_common']-prev['log_C_common']
        previous[key]=e
    return all_windows,arrivals,envelopes,classify(all_windows,cfg)


def read_raw(out,calibration_only=False):
    rows=[]
    if not calibration_only:
        directory=out/'data'
        paths=sorted([*directory.glob('dynamic_*.csv'),*directory.glob('dynamic_*.csv.gz')])
        for p in paths:
            opener=gzip.open if p.suffix=='.gz' else open
            with opener(p,'rt') as stream:
                rows.extend(csv.DictReader(stream))
    return rows


def main(out, cfg,calibration_only):
    start=time.perf_counter()
    target=out/'data';target.mkdir(exist_ok=True,parents=True)
    syn,static=synthetic(cfg)
    rows=read_raw(out,calibration_only)
    windows,arrivals,env,families=analyze(syn+rows,cfg)
    write_csv(target/'synthetic_signals.csv.gz',syn)
    write_csv(target/'synthetic_information.csv',static)
    h=list(KEYS)+["signal","distance_id","x_lo","x_hi","band_id","time_id"]+list(METRICS)+['err_'+n for n in cfg['models'] if n!='plane']
    write_csv(target/'joint_windows.csv.gz',windows,h)
    write_csv(target/'threshold_grid.csv.gz',arrivals)
    write_csv(target/'contour_scales.csv.gz',contour_scales(arrivals),
              list(KEYS)+['signal','kind','eta','eta2','count','x_min','x_max','slope_or_shift','lo','hi','v_or_lambda','rmse_s'])
    write_csv(target/'envelope_trials.csv.gz',env,list(KEYS)+["signal","trial_k","trial_lambda_clock","points","log_C_required","at_x","at_s","common_points","log_C_common","previous_L","heldout_log_excess","common_heldout_log_excess"])
    write_csv(target/'front_families.csv',families)
    log=out/'logs'
    log.mkdir(exist_ok=True)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024)
    (log/'front_fit.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,peak_rss_MiB=rss,
        python=platform.python_version(),numpy=np.__version__,seed=cfg['synthetic_seed'],physical_rows=len(rows),
        windows=len(windows),grid_thresholds=len(arrivals),signal_families=len(families)),indent=2)+'\n')
    print(f'{len(rows)} physical rows; {len(families)} signal families, {len(windows)} windows, {len(arrivals)} contour records')
    for f in families:
        if f['generator']=='synthetic': print(f['model'],f['status'],f['lam'],f['kappa'])


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'results/markov_bound')
    ap.add_argument('--config',type=Path,default=ROOT/'configs/markov_bound_fit.json')
    ap.add_argument('--calibration-only',action='store_true')
    args=ap.parse_args()
    main(args.out,json.loads(args.config.read_text()),args.calibration_only)
