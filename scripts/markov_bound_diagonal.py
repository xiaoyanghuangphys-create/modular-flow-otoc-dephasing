"""Global XOR and proper-window modular probes, exact nulls, and envelope controls."""
import argparse
import csv
import json
import math
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from modular_otoc.bound_io import compressed_text
from modular_otoc.bulk import ProjectedInterval
from modular_otoc.dynamics import PairSpectrum
from modular_otoc.nn_strings import string_values
from modular_otoc.probabilities import interval_mask, probabilities
from modular_otoc.statics import information, nn_log_cmi, nn_log_root

COLS = ("model param L probe placement generator x b s t_phys raw base a_w a_v F_conn G_F "
        "G_delta D C floor raw_imag w_left w_right v_left v_right pad_left pad_right "
        "chi chi_reg").split()


def number(v):
    return format(v, ".15g") if isinstance(v,(float,np.floating)) else v


def save(rows, path, columns=None):
    with path.open("w",newline="") as handle:
        writer=csv.DictWriter(handle,columns or rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:number(v) for k,v in row.items()})


def geometry(L,diam,x,placement):
    left=0 if placement=="pinned" else (L-1-2*diam-x)//2
    return left,left+diam,left+diam+x,left+2*diam+x


def meta(model,param,L,probe,place,gen,x,ends):
    v0,v1,w0,w1=ends
    return dict(model=model,param=param,L=L,probe=probe,placement=place,generator=gen,x=x,b=x-1,
                w_left=w0,w_right=w1,v_left=v0,v_right=v1,pad_left=v0,pad_right=L-1-w1)


def emit(writer, metadata, times, raw, base, aw, av, fc, loss, D, C, chi, chi_reg):
    for i,s in enumerate(times):
        physical = float(metadata['param'].split('=')[1])*s if metadata['param'].startswith('beta=') else ''
        row=dict(metadata,s=s,t_phys=physical,raw=raw[i],base=base,a_w=aw,a_v=av,F_conn=fc[i],
                 G_F=-fc[i],G_delta=loss[i],D=D[i],C=C[i],raw_imag=0.,floor=5.e-14,
                 chi=chi,chi_reg=chi_reg)
        writer.writerow({k:number(v) for k,v in row.items()})


def samples(L,large,pinned,diam):
    # Positive centered padding at the same separations as the pinned controls.
    xmax=L-3-2*diam
    if large: return [r for r in (1,2,3,4,5,6,7,10,13,16) if r<=xmax]
    return list(range(1,min(14,xmax)+1))


def phases(writer,P,metadata,masks,times,thresholds,brackets):
    pair=PairSpectrum.from_probabilities(P,*masks)
    vals=pair.evaluate(times)
    base=pair.baseline
    emit(writer,metadata,times,vals['raw'],base,pair.a_w,pair.a_v,vals['connected'],
         base*vals['D'],vals['D'],vals['C'],pair.chi,pair.chi_reg)
    if not thresholds:return
    offset=pair.a_w*pair.a_v-base
    for target in thresholds:
        for signal,obs,eta in [('G_F','D',(target-offset)/base),('G_delta','D',target/base),
                                ('D','D',target),('C','C',target)]:
            if eta<=0: lo,hi,status=0.,0.,'at_initial_time'
            elif eta>=2: lo,hi,status=np.nan,np.nan,'no_crossing_possible_above_cap' if eta>2 else 'cap_equality_not_tested'
            else: lo,hi,status=pair.arrival(eta,obs,times,vals[obs],rtol=2e-6)
            brackets.append(dict(**metadata,signal=signal,eta=target,lo=lo,hi=hi,status=status,stop=times[-1]))


def window_statics(model_params,widths):
    rows=[]
    for alpha,p in model_params:
        for L in widths:
            P=ProjectedInterval(L,p,alpha).marginal()
            for b in range(1,L-1):
                a=(L-b)//2; c=L-b-a
                vals=information(P,a,b,c)
                rows.append(dict(model='PL',param=f'p={p:g};alpha={alpha:g}',L=L,generator='bulk_window',
                    geometry='whole_window_balanced',a=a,b=b,c=c,MI=vals['mi'],CMI=vals['cmi'],
                    CMI_entropy_check=vals['cmi_entropy']))
    return rows


def global_grid(cfg,smoke):
    if smoke:return [(8,1.75,.2)]
    standard=[(L,a,p) for L in cfg['sizes'] for a in cfg['alphas'] for p in cfg['noise']
              if L!=20 or p in [.08,.2]]
    return standard+[(cfg['largest_size'],a,p) for a,p in cfg['largest_parameters']]


def run(out,smoke):
    start=time.perf_counter()
    cfg=json.loads((ROOT/'configs/markov_bound_diagonal.json').read_text())
    data=out/'data';data.mkdir(exist_ok=True,parents=True)
    logs=out/'logs';logs.mkdir(exist_ok=True,parents=True)
    tcfg=cfg['times']
    times=np.unique(np.r_[np.round(np.arange(0,tcfg['stop']+tcfg['step']/2,tcfg['step']),10),tcfg['extra']])
    if smoke: times=np.array([0,.05,.25,.5,1,2.,4.])
    windows=[(1.75,.2)] if smoke else cfg['window_parameters']
    widths=[8] if smoke else cfg['window_sizes']
    save(window_statics(windows,widths),data/'static_window.csv')
    brackets=[]
    with compressed_text(data/'dynamic_diagonal.csv.gz') as handle:
        writer=csv.DictWriter(handle,COLS,lineterminator='\n');writer.writeheader()
        for idx,(L,alpha,p) in enumerate(global_grid(cfg,smoke)):
            P=probabilities(L,p,alpha)
            for diam in ([1] if L==cfg['largest_size'] else [1,2]):
                for place in (['center','pinned'] if p==.2 and alpha in [1.75,2.5] and L<24 else ['center']):
                    for x in samples(L,L>=24,place,diam):
                        ends=geometry(L,diam,x,place)
                        m=meta('PL',f'p={p:g};alpha={alpha:g}',L,f'Zpair{diam}',place,'global',x,ends)
                        thresholds=cfg['thresholds'] if (alpha,p,L,diam)==(1.75,.2,14,1) and place=='center' else []
                        phases(writer,P,m,[interval_mask(*ends[2:]),interval_mask(*ends[:2])],times,thresholds,brackets)
            if idx%20==0: print('Global diagonal state',idx,L,alpha,p,flush=True)
        for alpha,p in windows:
            for L in widths:
                P=ProjectedInterval(L,p,alpha).marginal()
                for diam in [0,1]:
                    for x in samples(L,False,False,diam):
                        ends=geometry(L,diam,x,'center')
                        def mask(i,j):return 1<<i if i==j else (1<<i)|(1<<j)
                        m=meta('PL',f'p={p:g};alpha={alpha:g}',L,'Z' if diam==0 else 'Zpair1',
                               'center','bulk_window',x,ends)
                        phases(writer,P,m,[mask(*ends[2:]),mask(*ends[:2])],times,[],brackets)
        for L in ([10] if smoke else [10,14,20,32]):
            for p in cfg['nn_noise']:
                for x in range(1,min(L-4,14)+1):
                    for label in ['NN','bilocal_NN']:
                        growing=label=='bilocal_NN'
                        if growing and 3*x+3>L:continue
                        left=(L-1-3*x)//2
                        ends=(left,left+2*x,left+x,left+3*x) if growing else geometry(L,1,x,'center')
                        m=meta(label,f'p={p:g}',L,'interlaced' if growing else 'Zpair1','center','global',x,ends)
                        if growing:m['b']=''
                        n=2*x if growing else 1
                        v=string_values(p,n,n,x if growing else 0,times)
                        emit(writer,m,times,v['raw'],v['baseline'],v['a_W'],v['a_V'],v['connected'],v['delta_F'],
                             v['D'],v['C'],v['chi'],v['chi_reg'])
        for L in ([8] if smoke else [8,10,16]):
            for x in range(1,L-2):
                m=meta('product','beta=0',L,'XZ','center','global',x,geometry(L,0,x,'center'))
                one=np.ones(len(times));zero=np.zeros(len(times))
                emit(writer,m,times,one,1.,1.,1.,zero,zero,zero,zero,0.,0.)
        envrows=[]
        for L in ([10] if smoke else [10,20,40,80]):
            for beta in cfg['classical_beta']:
                t=math.tanh(beta)
                for x in range(1,min(L-3,48)+1):
                    ends=geometry(L,0,x,'center')
                    for ancilla in [False,True]:
                        anc_aff=2*math.sqrt(cfg['ancilla_p']*(1-cfg['ancilla_p']))
                        aw=(1+anc_aff)/2 if ancilla else .5
                        cov=-(1-anc_aff)**2*t**x/4 if ancilla else -t**x/4
                        base=aw**2+cov
                        m=meta('classical_Ising',f'beta={beta:g}',L,'conditional_Pauli' if ancilla else
                               'opposite_projectors','center','global',x,ends)
                        emit(writer,m,times,np.full(len(times),base),base,aw,aw,np.full(len(times),cov),
                             np.zeros(len(times)),np.zeros(len(times)),np.zeros(len(times)),0.,0.)
                        if L==max([10] if smoke else [10,20,40,80]):
                            for layer in [False,True]:
                                xi=-1/nn_log_root(cfg['spectator_p']) if layer else 0
                                b=x-1
                                envrows.append(dict(L=L,beta=beta,x=x,b=b,probe=m['probe'],spectator_p=cfg['spectator_p'] if layer else '',
                                      G_F=-cov,xi_unif=xi,static_length=-1/np.log(t),
                                      full_CMI=(np.exp(nn_log_cmi(b,cfg['spectator_p'])) if b>0 else '') if layer else 0.,
                                      log_required_prefactor_at_s0=np.log(-cov)+x/xi if layer else 'inf'))
    if brackets:save(brackets,data/'diagonal_thresholds.csv')
    else:save([],data/'diagonal_thresholds.csv',['model','signal','eta','lo','hi','status'])
    save(envrows,data/'envelope_exact.csv')
    elapsed=time.perf_counter()-start
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024)
    (logs/'diagonal.json').write_text(json.dumps(dict(seconds=elapsed,peak_mib=rss,python=platform.python_version(),numpy=np.__version__,smoke=smoke,
                  seed=None,global_states=len(global_grid(cfg,smoke)),proper_states=len(windows)*len(widths)),indent=2)+'\n')
    print('Diagonal study seconds',elapsed,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=ROOT/'results/markov_bound')
    ap.add_argument('--smoke',action='store_true');args=ap.parse_args();run(args.out,args.smoke)
