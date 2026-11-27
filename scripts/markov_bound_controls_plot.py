"""Exact envelope, modular normalization, and missing-versus-measured length comparisons."""
import argparse
import csv
import gzip
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
PALETTE=['#22608c','#c24b34','#42805a','#735187']


def read(data,name):
    path=data/name
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',newline='') as f:return list(csv.DictReader(f))


def choose(rows,**match):
    return [z for z in rows if all(str(z[k])==str(v) for k,v in match.items())]


def values(rows,key):
    return np.asarray([float(z[key]) for z in rows])


def save(fig,path):
    for ext in ['pdf','png']:
        meta={'CreationDate':None} if ext=='pdf' else {}
        fig.savefig(path.with_suffix('.'+ext),dpi=170,bbox_inches='tight',metadata=meta)
    plt.close(fig)


def envelopes(data,figdir):
    exact=read(data,'envelope_exact.csv'); stack=read(data,'envelope_gibbs.csv')
    largest=max(int(z['L']) for z in stack)
    fig,axs=plt.subplots(2,2,figsize=(10.1,6.6),layout='constrained')
    a,b,c,d=axs.flat
    for color,beta in zip(PALETTE,['0.4','1','2']):
        cut=choose(exact,beta=beta,probe='opposite_projectors',spectator_p='0.02')
        a.plot(values(cut,'x'),values(cut,'G_F'),color=color,label=f'βJ = {beta}')
        b.plot(values(cut,'x'),values(cut,'log_required_prefactor_at_s0'),color=color)
    a.set(yscale='log',ylabel='Connected signal $G_F$',title='Classical layer and independent spectator')
    a.legend(fontsize=8)
    b.set(ylabel='Minimum log prefactor',title='Uniform Markov length 0.786 sites')
    cut=choose(stack,L=str(largest),classical_beta_J='1',s='4')
    x=values(cut,'x')
    c.plot(x,values(cut,'G_F'),'o-',color=PALETTE[0],label='Connected signal')
    resolved=values(cut,'G_delta')>6e-13
    c.plot(x[resolved],values(cut,'G_delta')[resolved],'s--',color=PALETTE[1],label='Baseline-subtracted loss')
    c.plot(x,values(cut,'purely_classical_term'),':',color=PALETTE[2],label='Static spatial contribution')
    c.set(yscale='log',ylabel='Signal at modular time 4',title='Full-rank, noncommuting Gibbs stack')
    c.legend(fontsize=8)
    for klass,col in zip(['1','2'],PALETTE):
        sub=choose(stack,L=str(largest),classical_beta_J=klass,s='4')
        d.plot(values(sub,'x'),values(sub,'log_prefactor_for_lambda1'),'o-',ms=3,color=col,label=f'Classical βJ = {klass}')
    d.set(ylabel='Lower bound on log prefactor',title='Quantum layer at β = 0.2, trial λ = 1')
    d.legend(fontsize=8)
    for ax in axs.flat:ax.set_xlabel('Support distance x (sites)');ax.grid(alpha=.18)
    save(fig,figdir/'envelope')


def dephasing(data,figdir):
    rows=read(data,'dynamic_diagonal.csv.gz')
    sub=choose(rows,model='PL',param='p=0.2;alpha=1.75',probe='Zpair1',placement='center',s='1')
    fig,axs=plt.subplots(2,2,figsize=(10.1,6.7),layout='constrained')
    a,b,c,d=axs.flat
    for L,color in zip([14,18,20,24],PALETTE):
        cut=choose(sub,L=str(L),generator='global');x=values(cut,'x')
        a.plot(x,values(cut,'G_F'),'o-',ms=3,color=color,label=f'L = {L}')
        b.plot(x,values(cut,'G_delta'),'o-',ms=3,color=color)
    a.set_yscale('symlog',linthresh=1e-4)
    a.set(ylabel='Signed $G_F$',title='Global neutral bonds, modular time 1')
    a.axhline(0,color='.5',lw=.5);a.legend(fontsize=8,ncol=2)
    b.set(yscale='log',ylabel='Absolute loss',title='Same probes after baseline subtraction')
    for L,gen,color in [(16,'bulk_window',PALETTE[1]),(20,'global',PALETTE[0]),(24,'global',PALETTE[2])]:
        cut=choose(sub,L=str(L),generator=gen)
        c.plot(values(cut,'x'),values(cut,'chi_reg'),'o-',ms=3,color=color,label=f'{gen}, {L}'.replace('_',' '))
    c.set(yscale='log',ylabel='Regulated curvature',title='Change of modular generator')
    c.legend(fontsize=8)
    for x,col in zip([2,7,13],PALETTE):
        cut=choose(rows,model='PL',param='p=0.2;alpha=1.75',probe='Zpair1',placement='center',generator='global',L='24',x=str(x))
        s=values(cut,'s');take=(s>0)&(s<=8)
        if not np.any(take):continue
        rat=2*values(cut,'D')[take]/(values(cut,'chi_reg')[take]*s[take]**2)
        d.plot(s[take],rat,'o-',ms=2.5,color=col,label=f'x = {x}')
    d.axhline(1,lw=.8,ls=':',color='k')
    d.set(xscale='log',xlabel='Modular time s',ylabel='2D / (curvature × s²)',title='Short-time Taylor test')
    if d.lines and len(d.lines)>1:d.legend(fontsize=8)
    for ax in [a,b,c]:ax.set_xlabel('Support distance x (sites)')
    for ax in axs.flat:ax.grid(alpha=.18)
    save(fig,figdir/'dephasing_controls')


def noisy(data,figdir):
    rows=read(data,'dynamic_noisy.csv.gz')
    available=max(int(z['L']) for z in rows)
    if available<8:return
    states=read(data,'noisy_states.csv'); static=read(data,'static_noisy.csv')
    fig,axs=plt.subplots(2,2,figsize=(9.8,6.5),layout='constrained')
    a,b,c,d=axs.flat
    for param,col in zip(['noise=0.15','noise=0.35','noise=0.65'],PALETTE):
        sub=choose(states,param=param)
        a.plot(values(sub,'L'),values(sub,'product_log_pair_range'),'o-',color=col,label=param)
    a.set(xlabel='Total size L',ylabel='Spread of complementary log pairs',title='Spectral test for a product state');a.legend(fontsize=8)
    for L,col in zip([7,8,9,10],PALETTE):
        cut=choose(rows,param='noise=0.35',probe='XZ',placement='center',x='4',L=str(L))
        if not cut:continue
        t=values(cut,'s');sel=(t>=0)&(t<=6)
        b.plot(t[sel],values(cut,'G_F')[sel],'.-',ms=3,color=col,label=f'L = {L}')
    b.set(xlabel='Modular time s',ylabel='Signed $G_F$',title='Fixed x = 4, noise = 0.35')
    b.axhline(0,color='.5',lw=.6);b.legend(fontsize=8)
    for measure,marker in [('MI','o-'),('CMI','s--')]:
        cut=choose(static,param='noise=0.35',L=str(available),geometry='G2_1')
        vals=values(cut,measure);x=values(cut,'b');resolved=vals>values(cut,'floor')
        c.plot(x[resolved],vals[resolved],marker,ms=4,label=measure)
        if any(~resolved):c.plot(x[~resolved],values(cut,'floor')[~resolved],marker='v',linestyle='none',ms=4,color='.5',label='Reporting floor')
    c.set(xlabel='Physical buffer b (sites)',ylabel='Information (nats)',yscale='log',title=f'Proper one-site ends, L = {available}');c.legend(fontsize=8)
    for k,col in zip(['center','center_even','pinned'],PALETTE):
        cut=choose(rows,param='noise=0.35',probe='XZ',placement=k,s='1',L='8')
        if cut:d.plot(values(cut,'x'),values(cut,'G_F'),'.-',ms=5,color=col,label=k.replace('_',' '))
    d.axhline(0,color='.5',lw=.6);d.set(xlabel='Support distance x',ylabel='Signed $G_F$',title='Brickwork translations at L = 8');d.legend(fontsize=8)
    for ax in axs.flat:ax.grid(alpha=.18)
    save(fig,figdir/'noisy_controls')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=ROOT/'results/markov_bound')
    args=ap.parse_args();data=args.out/'data';figdir=args.out/'figures';figdir.mkdir(exist_ok=True,parents=True)
    envelopes(data,figdir)
    if max(int(d['L']) for d in read(data,'noisy_states.csv'))>=8:
        dephasing(data,figdir);noisy(data,figdir)
