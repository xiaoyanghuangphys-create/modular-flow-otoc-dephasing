"""Join independent static results to the locked dynamic decisions; leave undefined lengths empty."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
from markov_bound_diagonal import save


def records(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',newline='') as handle:
        yield from csv.DictReader(handle)


def parameters(code):
    return {k:float(v) for piece in code.replace(';',',').split(',') if '=' in piece for k,v in [piece.split('=')]}


def markov_constraint(model,param):
    par=parameters(param)
    beta=par.get('beta',0.)
    if model in ('integrable','stacked_Gibbs'):
        g=1.05
        delta=math.pi/(2*beta)
        if delta**2>=g**2-1:
            rate=2*math.acosh((delta**2+g*g+1)/(2*g))
            return dict(static_quality='exact asymptotic',geometry='uniform contiguous and probe-adapted',xi_M=1/rate,
                        kappa_M=rate,xi_upper=1/rate,allowable_prefactor='constant independent of all block widths and L')
    if model in ('NN','bilocal_NN'):
        p=par['p']
        rate=-math.log(2*math.sqrt(p*(1-p)))
        return dict(static_quality='exact asymptotic',geometry='uniform contiguous',xi_M=math.inf if p==.5 else 1/rate,
                    kappa_M=rate,xi_upper=math.inf if p==.5 else 1/rate,allowable_prefactor='constant')
    if model in ('classical_Ising','product') or (model=='tilted' and beta==0):
        return dict(static_quality='CMI identically zero',geometry='every contiguous b>=1',xi_M=0.,kappa_M=math.inf,
                    xi_upper=0.,allowable_prefactor='exact zero')
    if model=='tilted' and beta>0 and beta*3.55<=1/(256*math.exp(6)):
        return dict(static_quality='rigorous one-sided bound',geometry='uniform contiguous incl proper',xi_M='',
                    kappa_M='',xi_upper=1.,allowable_prefactor='constant times smaller boundary size')
    return dict(static_quality='finite-window estimates only',geometry='G1, G2, G3, probe-adapted',xi_M='',
                kappa_M='',xi_upper='',allowable_prefactor='thermodynamic rate unresolved')


def classified(info,static):
    if info['status']=='excluded_growing_support':return 'out of scope: diameter grows'
    if info['status']=='no_exponential_regime_in_windows':return 'no exponential regime in tested windows'
    if info['status']!='credible_finite_size_front':return 'unresolved'
    if info['generator']=='synthetic':return 'calibration only'
    # A finite-size pass requires independent asymptotic validation before promotion.
    if static['kappa_M']==0.:return 'vacuous bound'
    if static['kappa_M'] not in ('',math.inf):
        k=static['kappa_M']
        if float(info['kappa_min'])>=k:return 'finite-size evidence consistent'
        if float(info['kappa_max'])<k:return 'candidate violation'
    elif static['xi_upper'] and float(info['kappa_max'])<1/static['xi_upper']:return 'candidate violation'
    return 'unresolved'


def baselines(data):
    states=defaultdict(lambda:[float('inf'),-float('inf'),float('inf'),0,0])
    for path in sorted(data.glob('dynamic_*.csv*')):
        if path.suffix not in ('.gz','.csv'):continue
        for r in records(path):
            key=tuple(r[k] for k in ('model','param','probe','placement','generator'))
            z=states[key]; base=float(r['base']); floor=float(r['floor'])
            z[0]=min(z[0],base);z[1]=max(z[1],base);z[2]=min(z[2],base/floor)
            z[3]+=int(base<=10*floor);z[4]+=1
    return states


def comparison_plot(out,matrix,synthetic):
    fig,axes=plt.subplots(2,2,figsize=(10.8,7.3),layout='constrained')
    ax,az,bx,bz=axes.flat
    for a,title in [(ax,'Length comparison'),(az,'Inverse-length comparison')]:
        a.set_title(title+' · synthetic calibration')
        a.plot([0,3.4],[0,3.4],ls=':',c='.5')
        a.set(xlim=(0,3.4),ylim=(0,3.4))
    for z in synthetic:
        ax.scatter(z['xi'],z['a'],s=48);az.scatter(z['kM'],z['kappa'],s=48)
    ax.set(xlabel='Independent static ξ',ylabel='Fitted front a')
    az.set(xlabel='Independent static κM',ylabel='Fitted front κ')
    bands={}
    for z in matrix:
        if z['model']=='integrable' and z['xi_M']!='':bands[parameters(z['param'])['beta']]=z['xi_M']
    if bands:
        b=sorted(bands);bx.plot(b,[bands[t] for t in b],'o-',label='Exact uniform Markov length',color='#22608c')
    bx.axhline(0,lw=.6,c='.5')
    bx.set(xlabel='Inverse temperature β',ylabel='Static length (sites)',title='Physical integrable chain')
    bx.text(.04,.94,'Primary front length unavailable' if not any(z['model']=='integrable' and z['a'] for z in matrix) else 'Front decisions in accompanying table',va='top',transform=bx.transAxes,fontsize=9)
    if bands:bx.legend(loc='lower right',fontsize=8)
    models=['tilted','integrable','noisy_circuit','PL','NN','stacked_Gibbs']
    for j,m in enumerate(models):
        r=[z for z in matrix if z['model']==m and z['signal']=='G_F']
        count=Counter(z['classification'] for z in r); left=0
        for cat,col in [('no exponential regime in tested windows','#426f92'),('unresolved','#cbb882'),('candidate violation','#ba513d'),('finite-size evidence consistent','#4b875f')]:
            if count[cat]:bz.barh(j,count[cat],left=left,color=col,label=cat if cat not in bz.get_legend_handles_labels()[1] else '')
            left+=count[cat]
    bz.set(yticks=range(len(models)),yticklabels=['Tilted','Transverse','Noisy circuit','Power law','Nearest neighbor','Gibbs stack'],xlabel='Parameter/probe/placement families',title='Physical signed connected signal')
    if bz.patches:bz.legend(fontsize=7)
    for a in axes.flat:a.grid(alpha=.17)
    folder=out/'figures';folder.mkdir(exist_ok=True)
    for ext in ['pdf','png']:fig.savefig(folder/('length_comparison.'+ext),dpi=170,metadata={'CreationDate':None} if ext=='pdf' else None)
    plt.close(fig)


def main(out):
    data=out/'data'
    family=list(records(data/'front_families.csv'));synthetic_info=list(records(data/'synthetic_information.csv'))
    amplitude=baselines(data);matrix=[];synth=[]
    for r in family:
        m,p=r['model'],r['param']
        if r['generator']=='synthetic':
            if r['a']:
                k=float(np.median([float(z['fit_kappa_M']) for z in synthetic_info if z['model']==m[len('synthetic_'):]]))
                synth.append(dict(model=m,xi=1/k,kM=k,kappa=float(r['kappa']),a=float(r['a']),
                                  ratio=k/float(r['kappa']),lam=float(r['lam'])))
            continue
        static=markov_constraint(m,p)
        if m=='PL' and r['generator']=='bulk_window':static['geometry']='finite proper window G1 / infinite-exterior G2 and G3'
        cond=classified(r,static)
        if m=='tilted' and parameters(p).get('beta')==0:cond='no exponential regime in tested windows'
        a=r['a']
        xi=static['xi_M']
        ratio=float(a)/xi if a and isinstance(xi,float) and 0<xi<math.inf else ''
        amp=amplitude[(m,p,r['probe'],r['placement'],r['generator'])]
        commentary={'unresolved_coverage':'Coverage, sign or dynamic range too small',
                    'no_exponential_regime_in_windows':'No window meets all registered shape and coverage tests',
                    'unresolved_contours_or_size':'Fit does not survive independent contours and size tests',
                    'excluded_growing_support':'Endpoint spacing is distinct from probe-support separation'}.get(r['status'],'See numerical and geometry controls')
        if m=='integrable' and r['probe']=='XX':commentary+='; uniform fixed-threshold bulk obstruction for this probe'
        matrix.append(dict(**r,**static,classification=cond,a_over_xi=ratio,baseline_min=amp[0],baseline_max=amp[1],
                           min_baseline_over_floor=amp[2],baseline_unresolved_points=amp[3],time_distance_points=amp[4],caveat=commentary))
    save(matrix,data/'falsification_matrix.csv')
    primary=[z for z in matrix if z['signal']=='G_F' and z['model']!='bilocal_NN']
    counts={m:dict(Counter(z['classification'] for z in primary if z['model']==m)) for m in sorted(set(z['model'] for z in primary))}
    summary=dict(primary_signal='G_F=-Re F_conn',primary_families=len(primary),primary_status_by_model=counts,
                 physical_signal_families=len(matrix),all_physical_promotions=sum(bool(z['a']) for z in matrix if z['model']!='bilocal_NN'),
                 primary_promotions=sum(bool(z['a']) for z in primary),synthetic_positive_controls=synth,
                 conditional_conjecture='insufficient to establish or falsify' if not any(z['a'] for z in primary) else 'see classifications',
                 unconditional_envelope='refuted for the primary signal including its static connected part',
                 integrable_static_rate='2 acosh(((pi/(2 beta))^2+1+g^2)/(2g)) for the stated spin chains with g>=1 and (pi/(2 beta))^2>=g^2-1',
                 data_units={'x':'nearest physical sites, lattice spacings','s':'modular time','t_phys':'beta*s for Gibbs; conventional Heisenberg sign reversed','entropies':'nats'},
                 preregistration_commit='5944e1d',parent_branch='research/modular-otoc-phase-diagnostics',parent_sha='f9ad006e815e6a72005d8793a64b47840f14f553')
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    comparison_plot(out,matrix,synth)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=ROOT/'results/markov_bound')
    main(ap.parse_args().out)
