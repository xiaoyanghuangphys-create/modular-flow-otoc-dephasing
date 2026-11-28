"""Independent spin CMI versus temperature at fixed geometry, precision and buffer."""
import argparse
import csv
from collections import defaultdict
from decimal import Decimal,localcontext
import hashlib, json, math, platform, resource, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from scipy.linalg import eigh
from scipy.special import xlogy
from modular_otoc.markov_static import QuantumEntropies,partitions,quantum_partitions
from modular_otoc.quantum_flow import gibbs_probabilities,ising_hamiltonian
from modular_otoc.markov_gaussian import covariance,gaussian_cmi,exact_markov_rate
from modular_otoc.ratio_static import leading_coefficient,precision_for,order_for,reduced_moments,evaluate_marginal,entropy,local_marginal
from markov_bound_static_analysis import design_fit
from markov_bound_static import save


def read(path):
    with path.open() as f:return list(csv.DictReader(f))

def dense(cfg,out):
    rows=[]
    archived=read(ROOT/'results/markov_bound/data/static_quantum.csv')
    for L in cfg['dense_sizes']:
        e,U=eigh(ising_hamiltonian(L,1.05,.5),driver='evd',overwrite_a=True,check_finite=False)
        for beta in (cfg['dense_L12_betas'] if L==12 else cfg['betas']):
            reference=[r for r in archived if int(r['L'])==L and float(r['param'][5:])==beta and r['model']=='tilted']
            if reference:
                for r in reference:
                    rows.append(row('tilted',beta,L,r,'archived_ED',float(r['floor']),float(r['CMI']),float(r['MI'])))
                continue
            p=gibbs_probabilities(e,beta); rho=(U*p)@U.T
            for r in quantum_partitions(QuantumEntropies(rho,-xlogy(p,p).sum())):
                rows.append(row('tilted',beta,L,r,'ED',r['floor'],r['CMI'],r['MI']))
        print('Dense static L',L,flush=True)
    save(out/'data/static_ed.csv',rows)

def row(model,beta,L,g,method,error,cmi,mi='',digits='',order=''):
    resolved=float(cmi)>float(error)
    return dict(model=model,beta=beta,L=L,geometry=g['geometry'],a=g['a'],b=g['b'],c=g['c'],left=g['left'],right=g['right'],method=method,CMI=cmi,log_CMI=math.log(float(cmi)) if resolved else '',error=error,resolved=int(resolved),MI=mi,MI_resolved=int(mi!='' and float(mi)>float(error)),digits=digits,taylor_order=order)

def precision(cfg,out):
    rows=[]
    # Only completed temperature points are cached. Source/config keys keep old
    # computations from reappearing after a change of model or accuracy policy.
    inputs=(Path(__file__).read_bytes()+(ROOT/'src/modular_otoc/ratio_static.py').read_bytes()+
            json.dumps(cfg,sort_keys=True).encode())
    cache=out/'.cache'/'static_precision'/hashlib.sha256(inputs).hexdigest()[:20]
    cache.mkdir(parents=True,exist_ok=True)
    for L in cfg['high_precision_sizes']+([12] if cfg['high_precision_L12_betas'] else []):
        betas=cfg['high_precision_L12_betas'] if L==12 else [b for b in cfg['betas'] if b<=cfg['high_precision_max_beta']]
        width=cfg['high_precision_L12_width'] if L==12 else cfg['high_precision_window_width']
        cached=lambda be:cache/f'L{L}_beta{be:g}.csv'
        all_betas=betas
        betas=[be for be in all_betas if not cached(be).exists()]
        if not betas:
            for be in all_betas:rows.extend(read(cached(be)))
            continue
        start=(L-width)//2
        geometries=[dict(geometry=g,a=a,b=b,c=c,left=l,right=r) for g,a,b,c,l,r in partitions(L)
                    if l>=start and L-r<=start+width and g in ['G2_1','G2_2','G3']]
        max_b=max(g['b'] for g in geometries)
        digits=lambda beta,extra: precision_for(beta,max_b,extra)
        orders={(be,ext):order_for(L,be,digits(be,ext)+4) for be in betas for ext in cfg['precision_digits_above_cmi']}
        print('Preparing packed integer thermal moments',L,width,max(orders.values()),flush=True)
        moments=reduced_moments(L,width,max(orders.values()))
        for be in betas:
            results=[]
            for ext in cfg['precision_digits_above_cmi']:
                prec=digits(be,ext); order=orders[be,ext]
                with localcontext() as ctx:
                    ctx.prec=prec+9
                    rho=evaluate_marginal(moments,L,be,order,prec)
                    entropy_cache={}
                    def S(sites):
                        sites=tuple(sites)
                        if sites not in entropy_cache:entropy_cache[sites]=entropy(local_marginal(rho,sites),prec)
                        return entropy_cache[sites]
                    data=[]
                    for g in geometries:
                        l=g['left']-start;a,b,c=[g[k] for k in ('a','b','c')]
                        A=tuple(range(l,l+a));B=tuple(range(l+a,l+a+b));C=tuple(range(l+a+b,l+a+b+c))
                        cmi=S(A+B)+S(B+C)-S(B)-S(A+B+C)
                        mi=S(A)+S(C)-S(A+C)
                        data.append((cmi,mi))
                    results.append(data)
            computed=[]
            for g,(v,mi),(vprev,miprev) in zip(geometries,results[1],results[0]):
                err=max(abs(v-vprev),Decimal(10)**(-digits(be,cfg['precision_digits_above_cmi'][0])+1))
                item=row('tilted',be,L,g,'integer_moments_decimal',err,v,mi,prec,order)
                item.update(coarse_CMI=vprev,coarse_MI=miprev,mi_error=max(abs(mi-miprev),err),coarse_digits=digits(be,cfg['precision_digits_above_cmi'][0]),coarse_order=orders[be,cfg['precision_digits_above_cmi'][0]])
                item['resolved']=int(v>0 and err/v<Decimal(str(cfg['relative_precision_acceptance'])))
                computed.append(item)
            tmp=cached(be).with_suffix('.pending');save(tmp,computed);tmp.replace(cached(be))
            print('HP',L,be,'b<=',max_b,flush=True)
        del moments
        for be in all_betas:rows.extend(read(cached(be)))
    save(out/'data/static_precision.csv',rows)

def transverse(cfg,out):
    rows=[]
    spec=cfg['TFIM'];L=spec['L']
    for be in cfg['betas']:
        fine=covariance(L,be,poles=spec['poles'][1])
        rough=covariance(L,be,poles=spec['poles'][0])
        for w in spec['end_widths']:
            for b in spec['buffers']:
                left=(L-b-2*w)//2;right=L-left-b-2*w
                if min(left,right)<1:continue
                g=dict(geometry=f'G2_{w}',a=w,b=b,c=w,left=left,right=right)
                v=gaussian_cmi(fine,left,w,b,w,spec['quadrature'][1])
                coarse=gaussian_cmi(rough,left,w,b,w,spec['quadrature'][0])
                err=max(np.finfo(float).eps*64*v,abs(v-coarse)*4,1e-300)
                r=row('integrable',be,L,g,'Gaussian_Schur',err,v)
                r.update(coarse_CMI=coarse,exact_kappa=exact_markov_rate(be),exact_xi=1/exact_markov_rate(be))
                rows.append(r)
    save(out/'data/static_tfim.csv',rows)
    coeff=[]
    for b in range(1,cfg['coefficients_max_b']+1):
        c=leading_coefficient(b); nxt=leading_coefficient(b+1)
        coeff.append(dict(b=b,order=4*b+2,numerator=c.numerator,denominator=c.denominator,c_b=float(c),intercept_b=math.log(c/nxt)))
    save(out/'data/static_coefficients.csv',coeff)

def hot_uniform_mu(beta):
    """Kim-Yang-Lee Lemmas 5 and 8 with one-dimensional connected supports."""
    return -math.log(288*math.e*3.55*beta)-3.55*beta

def process(cfg,out):
    folder=out/'data'
    groups={}
    for path in ['static_ed.csv','static_tfim.csv','static_precision.csv']:
        for r in read(folder/path):
            key=(r['model'],float(r['beta']),int(r['L']),r['geometry'])
            group=groups.setdefault(key,{})
            if int(r['resolved']) or int(r['b']) not in group:
                group[int(r['b'])]=r
    rates=[]; fits=[];powers=[]
    for (model,beta,L,g),data in sorted(groups.items()):
        common=dict(model=model,beta=beta,L=L,geometry=g)
        for b,row1 in sorted(data.items()):
            if b+1 not in data:continue
            row2=data[b+1];resolved=all(int(r['resolved']) for r in [row1,row2])
            rate=(float(row1['log_CMI'])-float(row2['log_CMI'])) if resolved else 0.
            err=sum(float(r['error'])/float(r['CMI']) for r in (row1,row2)) if resolved else None
            valid=bool(resolved and rate>0)
            method=row1['method'] if row1['method']==row2['method'] else row1['method']+'+'+row2['method']
            rates.append(dict(**common,b_lo=b,b_hi=b+1,kappa=rate if resolved else '',xi=1/rate if valid else '',
                 log_error=err if err is not None else '',valid=int(valid),method=method,CMI_lo=row1['CMI'],
                 CMI_hi=row2['CMI'],a_lo=row1['a'],c_lo=row1['c'],a_hi=row2['a'],c_hi=row2['c'],
                 left_lo=row1['left'],right_lo=row1['right'],left_hi=row2['left'],right_hi=row2['right'],
                 exact_uniform_xi=(1/exact_markov_rate(beta) if model=='integrable' else ''),
                 uniform_xi_upper=(1/hot_uniform_mu(beta) if model=='tilted' and hot_uniform_mu(beta)>0 else '')))
        for b,r in data.items():
            c=float(leading_coefficient(b))
            if beta>.1 or not int(r['resolved']):continue
            earlier=[(be,pg[b]) for (m,be,l,geo),pg in groups.items() if m==model and geo==g and l==L and be<beta and b in pg and int(pg[b]['resolved'])]
            be0,prev=max(earlier,key=lambda z:z[0]) if earlier else (None,None)
            power=(float(r['log_CMI'])-float(prev['log_CMI']))/math.log(beta/be0) if prev else ''
            powers.append(dict(**common,b=b,previous_beta=be0 or '',measured_power=power,exact_power=4*b+2,
                     measured_over_leading=math.exp(float(r['log_CMI'])-(4*b+2)*math.log(beta)-math.log(c)),method=r['method']))
        for lo,hi in cfg['fit_windows']:
            if max(data)<hi:continue
            train=np.arange(lo,hi+1);test=np.array([b for b in [hi+1,hi+2] if b in data and int(data[b]['resolved'])],int)
            for form in ['exponential','exp_times_power','power','stretched','plateau_plus_exp']:
                item=dict(**common,lo=lo,hi=hi,n_test=len(test),form=form,status='unresolved_training',parameter_1='',parameter_2='',log_plateau='',train_log_rmse='',holdout_log_rmse='')
                if all(b in data and int(data[b]['resolved']) for b in train):
                    y=np.array([float(data[b]['log_CMI']) for b in train])
                    fn,pars=design_fit(train,y,form)
                    pred=fn(test) if len(test) else []
                    actual=[float(data[b]['log_CMI']) for b in test]
                    item.update(parameter_1=pars[0],parameter_2=pars[1],log_plateau=pars[2] if form=='plateau_plus_exp' else '',
                        status='held_out' if len(test) else 'no_resolved_holdout',train_log_rmse=np.sqrt(np.mean((fn(train)-y)**2)),
                        holdout_log_rmse=(float(np.sqrt(np.mean((pred-np.asarray(actual))**2))) if len(test) else ''))
                fits.append(item)
    by_temp=defaultdict(list)
    for rate in rates:by_temp[(rate['model'],rate['beta'])].append(rate)
    summaries=[]
    for (model,beta),points in sorted(by_temp.items()):
        good=[p for p in points if p['valid']]
        main=[p for p in good if p['geometry']=='G2_1' and p['b_lo']==1]
        preferred=max(main,key=lambda r:r['L']) if main else None
        summaries.append(dict(model=model,beta=beta,rates_tested=len(points),positive_resolved=len(good),
            min_kappa=min((p['kappa'] for p in good),default=''),max_kappa=max((p['kappa'] for p in good),default=''),
            largest_resolved_b_hi=max((p['b_hi'] for p in good),default=''),preferred_geometry='G2_1',preferred_b_lo=1,
            preferred_b_hi=2,largest_L_G2_1=preferred['L'] if preferred else '',xi_eff_G2_1=preferred['xi'] if preferred else '',
            rigorous_uniform_upper=(1/hot_uniform_mu(beta) if model=='tilted' and hot_uniform_mu(beta)>0 else
                                     1/exact_markov_rate(beta) if model=='integrable' else ''),
            exact_uniform=(1/exact_markov_rate(beta) if model=='integrable' else '')))
    save(folder/'static_by_temperature.csv',summaries)
    size_groups=defaultdict(list)
    for (model,beta,L,geo),data in groups.items():
        for b,p in data.items():size_groups[(model,beta,geo,b,int(p['a']),int(p['c']))].append((L,p))
    size_rows=[]
    for (model,beta,geo,b,a,c),points in sorted(size_groups.items()):
        seq=sorted(points)
        for (l1,p),(l2,q) in zip(seq,seq[1:]):
            good=int(p['resolved']) and int(q['resolved'])
            size_rows.append(dict(model=model,beta=beta,geometry=geo,a=a,b=b,c=c,L1=l1,L2=l2,
                left1=p['left'],right1=p['right'],left2=q['left'],right2=q['right'],resolved=int(good),
                log_cmi_ratio=(float(q['log_CMI'])-float(p['log_CMI']) if good else '')))
    # A reduced smoke grid may have only one tilted chain size.
    with (folder/'static_size_drift.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=['model','beta','geometry','a','b','c','L1','L2','left1','right1','left2','right2','resolved','log_cmi_ratio'],lineterminator='\n')
        writer.writeheader();writer.writerows(size_rows)
    save(folder/'static_rates.csv',rates);save(folder/'static_powers.csv',powers)
    if fits:save(folder/'static_fits.csv',fits)

def figure(cfg,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    folder=out/'data'; hp=read(folder/'static_precision.csv'); ed=read(folder/'static_ed.csv'); rates=read(folder/'static_rates.csv')
    powers=read(folder/'static_powers.csv')
    fig,axes=plt.subplots(2,3,figsize=(12.2,6.7),layout='constrained')
    hotL=max(int(r['L']) for r in hp if int(r['L'])<12)
    refL=max(int(r['L']) for r in ed)
    colors=['#8c4244','#25788a','#bd7b26','#605b97','#517e42']
    vals=sorted({float(r['beta']) for r in ed})
    for beta,co in zip([b for b in [.05,.2,.7,1.5,3] if b in vals],colors):
        subset=sorted([r for r in ed if float(r['beta'])==beta and int(r['L'])==refL and r['geometry']=='G2_1'],key=lambda r:int(r['b']))
        if not subset:continue
        bs=[int(r['b']) for r in subset if int(r['resolved'])]
        vs=[float(r['log_CMI'])/math.log(10) for r in subset if int(r['resolved'])]
        axes[0,0].plot(bs,vs,'.-',c=co,label=f'β = {beta:g}')
        below=[r for r in subset if not int(r['resolved'])]
        axes[0,0].scatter([int(r['b']) for r in below],[math.log10(float(r['error'])) for r in below],marker='x',s=13,c=co)
    for b,co in zip(range(1,5),colors):
        data=sorted([r for r in hp if int(r['L'])==hotL and r['geometry']=='G2_1' and int(r['b'])==b],key=lambda r:float(r['beta']))
        if not data:continue
        bet=np.array([float(r['beta']) for r in data]);logbeta=np.log10(bet)
        pts=np.array([float(r['log_CMI'])/math.log(10) for r in data])
        ax=axes[0,1];ax.plot(logbeta,pts,'o',ms=3,c=co,label=f'b = {b}');ax.plot(logbeta,(4*b+2)*logbeta+math.log10(float(leading_coefficient(b))),'-',lw=.9,c=co)
        measure=sorted([r for r in powers if r['model']=='tilted' and int(r['L'])==hotL and r['geometry']=='G2_1' and int(r['b'])==b and r['measured_power']],key=lambda r:float(r['beta']))
        axes[0,2].plot([float(r['beta']) for r in measure],[float(r['measured_power']) for r in measure],'.-',c=co)
        axes[0,2].axhline(4*b+2,c=co,ls=':',lw=.8)
    for b,co in zip([1,2,3,5,7],colors):
        for model,L,dash in [('tilted',hotL,'-'),('integrable',cfg['TFIM']['L'],'--')]:
            data=sorted([r for r in rates if r['model']==model and int(r['L'])==L and r['geometry']=='G2_1' and int(r['b_lo'])==b and int(r['valid'])],key=lambda r:float(r['beta']))
            if not data:continue
            x=np.array([float(r['beta']) for r in data]);k=np.array([float(r['kappa']) for r in data])
            if model=='tilted':
                axes[1,0].plot(x,k,'.-',c=co,ms=3,label=f'{b}:{b+1}')
                hot=x<=.1
                axes[1,1].plot(x[hot],(k-4*np.log(1/x))[hot],'.-',c=co,ms=3)
                axes[1,1].axhline(math.log(float(leading_coefficient(b)/leading_coefficient(b+1))),c=co,ls=':',lw=.9)
            else:
                axes[1,2].plot(x,k-[exact_markov_rate(v) for v in x],'.-',c=co,ms=3,label=f'{b}:{b+1}')
    axes[0,0].set(title=f'Tilted spin CMI · ED, L = {refL}',xlabel='Buffer b (sites)',ylabel='log₁₀ CMI (nats)');axes[0,0].legend(fontsize=7);axes[0,0].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0,1].set(title=f'High precision · L = {hotL}',xlabel='log₁₀ βJ',ylabel='log₁₀ CMI (nats)');axes[0,1].legend(fontsize=7)
    axes[0,2].set(title='Measured adjacent-temperature power',xlabel='Inverse temperature βJ',ylabel='Δ log CMI / Δ log β',xscale='log')
    axes[1,0].set(title='Tilted finite-buffer rates · G2₁',xlabel='Inverse temperature βJ',ylabel='Inverse length (sites⁻¹)',xscale='log');axes[1,0].legend(fontsize=7)
    axes[1,1].set(title='Finite-buffer constant term',xlabel='Inverse temperature βJ',ylabel='κeff − 4 log(1/βJ) (sites⁻¹)',xscale='log')
    axes[1,2].set(title='Transverse control · G2₁',xlabel='Inverse temperature βJ',ylabel='κeff − exact uniform κ (sites⁻¹)',xscale='log');axes[1,2].legend(fontsize=7)
    for ax in axes.flat:ax.grid(alpha=.15)
    for ext in ['pdf','png']:
        fig.savefig(out/'figures'/f'static_temperature.{ext}',dpi=165,metadata={'CreationDate':None} if ext=='pdf' else {})
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--stage',choices=['all','dense','precision','transverse','process','figure'],default='all');args=ap.parse_args()
    cfg=json.loads((ROOT/'configs/markov_ratio_static.json').read_text());out=args.out
    for name in ['data','figures','logs']:(out/name).mkdir(exist_ok=True,parents=True)
    if args.smoke:
        s=cfg['smoke'];cfg.update(betas=s['betas'],dense_sizes=s['dense_sizes'],high_precision_sizes=s['precision_sizes'],high_precision_window_width=s['window_width'],high_precision_L12_betas=[])
        cfg['TFIM'].update(L=s['ff_L'],buffers=list(range(1,s['ff_max_b']+1)))
    for mode in (['dense','precision','transverse','process','figure'] if args.stage=='all' else [args.stage]):
        start=time.perf_counter()
        globals()[mode](cfg,out)
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
        (out/'logs'/f'static_{mode}.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,peak_MiB=rss,python=platform.python_version(),numpy=np.__version__,smoke=args.smoke),indent=2)+'\n')

if __name__=='__main__':main()
