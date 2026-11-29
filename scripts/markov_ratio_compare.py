"""Join independent CMI and front fits, test temperature scaling, and bound sampled prefactors."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from modular_otoc.bound_io import compressed_text

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / 'configs/markov_ratio.json').read_text())
KEYS = ['source','L','probe','placement','grid','signal','clock','win_lo','win_hi',
        'x_lo','x_hi','band_lo','band_hi','selection']
COMPARATORS = ['G2_1','G2_2','G1','G3']


def read(path):
    with (gzip.open if path.suffix == '.gz' else open)(path,'rt',newline='') as f:
        yield from csv.DictReader(f)


def val(row, key):
    try:
        return float(row[key])
    except (TypeError, ValueError, KeyError):
        return np.nan


def valid(v):
    return np.isfinite(v) and v>0


class Table:
    def __init__(self, file, fields):
        self.writer=csv.DictWriter(file,fields,extrasaction='ignore',lineterminator='\n')
        self.writer.writeheader()

    def put(self, row):
        def fmt(v):
            if isinstance(v, (float,np.floating)):
                return format(v,'.12g') if np.isfinite(v) else ''
            return v
        self.writer.writerow({k:fmt(v) for k,v in row.items()})


def uniform_bound(beta):
    """Kim--Yang--Lee Lemmas 5 and 8, optimized for contiguous path intervals."""
    bj=3.55*beta
    mu=-np.log(288*np.e*bj)-bj
    return (mu,1/mu,2*np.log(2)*np.exp(-mu)/(-np.expm1(-mu))**2) if mu>0 else (np.nan,)*3


def static_index(data):
    groups=defaultdict(list)
    for i,r in enumerate(read(data/'static_rates.csv'),1):
        if r['model']!='tilted' or r['geometry'] not in COMPARATORS:
            continue
        lo,hi=int(r['b_lo']),int(r['b_hi'])
        if hi==lo+1 and lo<=5:
            groups[(int(r['L']),float(r['beta']))].append((i,r))
    return groups


def classify(v):
    if len(v)<4:
        return 'unresolved'
    diff=np.diff(np.log(v));tol=np.log1p(.002)
    if np.max(np.abs(diff))<=tol: return 'constant within tolerance'
    if np.min(diff)>=-tol: return 'increases with beta'
    if np.max(diff)<=tol: return 'decreases with beta'
    return 'nonmonotonic'


def model_predictions(model,xi,beta,a,xt,bt):
    lx=np.log(xi);y=np.log(a);ct={}
    if model=='proportional':
        logc=float(np.mean(y-lx))
        ct={'c':np.exp(logc)}
        return np.exp(logc)*xt,ct
    if model=='power':
        nu,logc=np.polyfit(lx,y,1)
        ct={'c':np.exp(logc),'nu':nu}
        return np.exp(logc)*xt**nu,ct
    if model=='offset_power':
        xmax=max(xi)
        def prediction(z,x):
            u=(x/xmax)**z[2]
            return (1-u)*np.exp(z[0])+u*np.exp(z[1])
        def error(z):
            return np.log(prediction(z,xi))-y
        order=np.argsort(xi)
        opt=least_squares(error,[y[order[0]],y[order[-1]],1.],
                          bounds=([-30,-30,.02],[30,30,12]),max_nfev=300)
        if not opt.success:return None,{}
        a0,end=np.exp(opt.x[:2]);nu=opt.x[2]
        return prediction(opt.x,xt),dict(a0=a0,c=(end-a0)/xmax**nu,nu=nu)
    power={'finite_beta':1,'finite_beta2':2}[model]
    # Positive on the training interval. Endpoints can increase or decrease independently.
    scale=max(beta)**power
    w=beta**power/scale
    def error(z):
        return np.log((1-w)*np.exp(z[0])+w*np.exp(z[1]))-y
    opt=least_squares(error,[y[0],y[-1]],bounds=(-30,30),max_nfev=200)
    a0,end=np.exp(opt.x);c=(end-a0)/scale
    return a0+c*bt**power, dict(a0=a0,c=c,nu=power)


def join(data):
    stat=static_index(data); curves=defaultdict(dict); all_obs=defaultdict(set)
    fields=['fit_id','static_id',*KEYS,'beta','static_L','geometry','b_lo','b_hi','method','xi_eff','kappa_M_eff',
            'static_rate_floor','a_eff','kappa','a_floor_error','R_eff','R_floor_error','xi_uniform_upper',
            'a_qualified','R_qualified','fit_status','comparison_status']
    with compressed_text(data/'ratios.csv.gz') as f:
        wr=Table(f,fields)
        for i,r in enumerate(read(data/'fit_windows.csv.gz'),1):
            beta,L=val(r,'beta'),int(r['L'])
            key=tuple(r[k] for k in KEYS)
            if beta<=0:continue
            a=val(r,'a_eff');block=stat.get((L,beta),[])
            primary=next((s for _,s in block if s['geometry']=='G2_1' and int(s['b_lo'])==1),None)
            base={k:r[k] for k in KEYS}
            base.update(fit_id=i,beta=beta,static_L=L,fit_status=r.get('fit_status',''),kappa=val(r,'kappa'),
                        a_eff=a,a_floor_error=val(r,'a_floor_error'),
                        xi_uniform_upper=uniform_bound(beta)[1])
            all_obs[key].add(beta)
            outrows=block if valid(a) else [(None,primary)]
            if not outrows: outrows=[(None,None)]
            for id_s,s in outrows:
                z=base.copy()
                if s is not None:
                    kM=val(s,'kappa')
                    usable=s['valid'] in ('1','True','1.0') and valid(kM)
                    z.update(static_id=id_s or '',geometry=s['geometry'],b_lo=s['b_lo'],b_hi=s['b_hi'],
                             method=s.get('method',''),xi_eff=1/kM if usable else np.nan,
                             kappa_M_eff=kM if usable else np.nan,static_rate_floor=val(s,'log_error'))
                    if usable and valid(a):
                        ratio=a*kM;ea=val(r,'a_floor_error');ek=val(s,'log_error')
                        z.update(comparison_status='descriptive only',R_eff=ratio,
                                 R_floor_error=kM*ea+a*ek+ea*ek)
                        if s is primary:
                            curves[key][beta]={'xi':1/kM,'a':a,'ratio':ratio,'heldout':val(r,'heldout'),
                                               'train_n':val(r,'train_n'),'val_n':val(r,'val_n'),'a_all':1/val(r,'kappa_all') if valid(val(r,'kappa_all')) else np.nan}
                z.setdefault('comparison_status','dynamic unresolved' if not valid(a) else 'static unresolved')
                wr.put(z)
    return curves,all_obs,stat


def summarize_curves(data,curves,all_obs):
    with (data/'temperature_trends.csv').open('w',newline='') as t, compressed_text(data/'temperature_models.csv.gz') as m, compressed_text(data/'temperature_slopes.csv.gz') as d:
        tr=Table(t,[*KEYS,'temperatures','resolved','range','a_trend','xi_trend','R_trend','ratio_min','ratio_max','Spearman_a_xi'])
        models=Table(m,[*KEYS,'domain','holdout','model','n_train','n_test','a0','c','nu','test_log_rmse','max_relative_error','status'])
        slopes=Table(d,[*KEYS,'beta_low','beta_high','local_log_derivative','R_over_log_beta','kM_over_log_beta'])
        for key,observed in sorted(all_obs.items()):
            if key[0]!='new':continue
            rr=curves.get(key,{})
            dates=np.array(sorted(rr));meta=dict(zip(KEYS,key))
            if not len(dates):
                for group in ['hot','intermediate']:
                    tr.put(dict(**meta,range=group,temperatures=sum(CFG['join']['temperature_groups'][group][0]<=q<=CFG['join']['temperature_groups'][group][1] for q in observed),resolved=0,a_trend='unresolved',xi_trend='unresolved',R_trend='unresolved'))
                continue
            xi,a,rat=(np.array([rr[b][k] for b in dates]) for k in ['xi','a','ratio'])
            for i in range(1,len(dates)):
                dlog=np.log(xi[i]/xi[i-1])
                lb=np.log(1/dates[i])
                slopes.put(dict(**meta,beta_low=dates[i-1],beta_high=dates[i],
                                local_log_derivative=np.log(a[i]/a[i-1])/dlog if abs(dlog)>1e-10 else np.nan,
                                R_over_log_beta=rat[i]/lb if lb>0 else np.nan,kM_over_log_beta=1/(xi[i]*lb) if lb>0 else np.nan))
            for group,(b0,b1) in CFG['join']['temperature_groups'].items():
                take=(dates>=b0)&(dates<=b1)
                corr=np.nan
                if take.sum()>=4 and np.ptp(a[take])>0 and np.ptp(xi[take])>0:
                    from scipy.stats import rankdata
                    corr=np.corrcoef(rankdata(a[take]),rankdata(xi[take]))[0,1]
                tr.put(dict(**meta,range=group,temperatures=sum(b0<=tt<=b1 for tt in observed),resolved=int(take.sum()),
                            a_trend=classify(a[take]),xi_trend=classify(xi[take]),R_trend=classify(rat[take]),
                            ratio_min=min(rat[take]) if take.any() else np.nan,ratio_max=max(rat[take]) if take.any() else np.nan,Spearman_a_xi=corr))
            if meta['probe'] not in ['XX','ZZ'] or meta['placement']!='center' or meta['signal'] not in ['G_F','G_delta']:continue
            for scope,active in [('full',np.ones(len(dates),bool)),('hot_only',dates<=.1)]:
                for name,b0,b1 in CFG['join']['heldout']:
                    hold=(dates>=b0)&(dates<=b1)
                    train=active&~hold;test=active&hold
                    if train.sum()<5 or test.sum()<2:continue
                    for model in ('proportional','power','offset_power','finite_beta','finite_beta2'):
                        pred,pars=model_predictions(model,xi[train],dates[train],a[train],xi[test],dates[test])
                        z=dict(**meta,domain=scope,holdout=name,model=model,n_train=int(train.sum()),n_test=int(test.sum()),**pars)
                        if pred is None or not np.all(np.isfinite(pred)&(pred>0)):
                            z['status']='nonpositive extrapolation or optimizer failure'
                        else:
                            z.update(status='scored',test_log_rmse=np.mean(np.log(pred/a[test])**2)**.5,
                                     max_relative_error=max(abs(pred/a[test]-1)))
                        models.put(z)


def envelope(data,stat):
    extremes={}
    for r in read(data/'dynamic_measurements.csv.gz'):
        if r['grid']!='physical' or r['placement']!='center': continue
        beta,L,t,x=val(r,'beta'),int(r['L']),val(r,'t_phys'),int(r['x'])
        if beta<=0 or not .25<=t<=6:continue
        s=next((s for _,s in stat.get((L,beta),[]) if s['geometry']=='G2_1' and int(s['b_lo'])==1),None)
        if s is None or s['valid'] not in ('1','True','1.0'):continue
        g=val(r,'G_delta')
        if abs(g)<=10*val(r,'floor'):continue
        for lo,hi in [(2,5),(3,6),(4,7)]:
            if not lo<=x<=hi:continue
            for tl,th in [(.25,2),(.5,4),(1,6)]:
                if not tl<=t<=th:continue
                for lam in [1.,2.]:
                    trial=[('effective G2_1 b1:2',val(s,'kappa'))]
                    mu=uniform_bound(beta)[0]
                    if np.isfinite(mu):trial.append(('uniform rate lower bound',mu))
                    domains=['all resolved']
                    if 1e-6<=abs(g)<=1e-2:domains.append('small signal 1e-6..1e-2')
                    for reference,k in trial:
                        logc=np.log(abs(g))+k*x-lam*t
                        for domain in domains:
                            key=(L,beta,r['probe'],lo,hi,tl,th,lam,'positive' if g>0 else 'negative',reference,domain)
                            prev=extremes.get(key,(0,-np.inf,None,None,None))
                            point=(logc,x,t,k) if logc>prev[1] else prev[1:]
                            extremes[key]=(prev[0]+1,*point)
    labels='L beta probe x_lo x_hi t_lo t_hi lambda_t sign static_reference sampled_domain'.split()
    with (data/'envelope_loss.csv').open('w',newline='') as f:
        writer=Table(f,[*labels,'points','minimum_log_prefactor','max_x','max_t','trial_static_rate'])
        for k,v in sorted(extremes.items()):
            writer.put(dict(zip([*labels,'points','minimum_log_prefactor','max_x','max_t','trial_static_rate'],[*k,*v])))


def run(out):
    data=out/'data'
    with (data/'uniform_bounds.csv').open('w',newline='') as f:
        wr=Table(f,['beta','J_bound','direct_theorem_xi_upper','weighted_cluster_rate_lower','xi_uniform_upper','uniform_prefactor_for_buffer_b'])
        for beta in CFG['betas']:
            rate,xi,pref=uniform_bound(beta)
            wr.put(dict(beta=beta,J_bound=3.55,direct_theorem_xi_upper=1 if beta*3.55<=1/(256*np.exp(6)) else '',
                        weighted_cluster_rate_lower=rate,xi_uniform_upper=xi,uniform_prefactor_for_buffer_b=pref))
    curves,obs,stat=join(data)
    summarize_curves(data,curves,obs)
    envelope(data,stat)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results/markov_ratio')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args();run(args.out)
