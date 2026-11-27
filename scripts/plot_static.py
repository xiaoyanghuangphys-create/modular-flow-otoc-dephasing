#!/usr/bin/env python3
"""Render static observables and save crossing/fit sensitivity tables from processed CSVs."""
import argparse
import csv
import os
import tempfile
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'modular-otoc-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.stats import linregress

ROOT=Path(__file__).resolve().parents[1]
BLUE,ORANGE,GREEN,RED,PURPLE='#0072B2','#D55E00','#00826E','#B0415F','#76549A'
COLORS=[BLUE, ORANGE, GREEN, PURPLE, RED]
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':8,
                     'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none',
                     'svg.hashsalt':'modular-static','savefig.bbox':'tight','figure.dpi':120})


def read(path):
    with path.open() as f:
        return [{k:v if k in ('alpha','geometry') else float(v) for k,v in row.items()} for row in csv.DictReader(f)]


def keep(rows, **kw):
    return [r for r in rows if all(r[k]==v for k,v in kw.items())]


def series(rows,x,y):
    rows=sorted(rows,key=lambda t:t[x])
    return np.array([t[x] for t in rows]),np.array([t[y] for t in rows])


def save(fig,out,name):
    fig.savefig(out/f'static_{name}.png',dpi=175)
    fig.savefig(out/f'static_{name}.svg',metadata={'Date':None})
    plt.close(fig)


def table(rows,path):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def information_panels(rows,alpha,out):
    fig,axes=plt.subplots(2,3,figsize=(10.8,5.7),layout='constrained')
    for rr,geometry in enumerate(['G1','G2']):
        for cc,ax in enumerate(axes[rr]):
            for p,color in zip([.2,.4],COLORS):
                t=keep(rows,alpha=alpha,geometry=geometry,p=p,L=16)
                if geometry=='G2':
                    t=keep(t,a=2)
                for k,ls,marker in [('mi','--','o'),('cmi','-','s')]:
                    t2=[dict(d, value=0 if d[k+'_exact_zero'] else d[k]) for d in t]
                    x,y=series(t2,'b','value')
                    select=(y>0) if cc else np.ones_like(y,dtype=bool)
                    ax.plot(x[select],y[select],ls,marker=marker,ms=2.7,lw=1.35,color=color)
                if cc:
                    ax.set_yscale('log')
                    if alpha=='NN':
                        ax.text(.98,.16,'MI = 0 exactly',transform=ax.transAxes,ha='right',fontsize=8,
                                bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=1))
                if cc==2:
                    ax.set_xscale('log')
            if cc<2:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=6))
            ax.grid(True,which='major',alpha=.18)
            if rr==0:
                ax.set_title(['Linear','Semilog','Log–log'][cc],fontweight='bold')
            if rr==1:
                ax.set_xlabel('Buffer size $b$ (sites)')
            if cc==0:
                ax.set_ylabel(('G1 · full chain' if rr==0 else 'G2 · widths 2, 2')+'\nInformation (nats)')
            if cc:
                ax.set_ylabel('Nats')
    handles=[Line2D([],[],color=c,lw=2,label=f'$p={p:.2f}$') for p,c in zip([.2,.4],COLORS)]
    handles += [Line2D([],[],color='0.2',ls=l,marker=m,ms=4,label=s) for s,l,m in [('MI','--','o'),('CMI','-','s')]]
    axes[0,0].legend(handles=handles,ncol=2,loc='best')
    model='Nearest-neighbor' if alpha=='NN' else f'Power-law $\\alpha={alpha}$'
    fig.suptitle(f'{model}   |   Matched MI and CMI, $L=16$',fontsize=13)
    save(fig,out,'information_'+('nn' if alpha=='NN' else 'power'))


def ordering(rows,out):
    fig,axes=plt.subplots(2,4,figsize=(11.4,5.4),layout='constrained',sharey=True,sharex=True)
    selected=[d for d in rows if d['r']==d['L']//2]
    for c,alpha in enumerate(['NN','1.25','1.75','2.5']):
        for rr,k in enumerate(['root_fidelity','renyi2']):
            ax=axes[rr,c]
            for L,color in zip([8,12,16,18,20],COLORS):
                x,y=series(keep(selected,alpha=alpha,L=L),'p',k)
                if L<18:
                    ax.plot(x,y,color=color,lw=1.3,label=f'{L}')
                elif x.size:
                    ax.plot(x,y,ls='',marker=('o' if L==18 else '+'),fillstyle='none',ms=3,color=color,label=f'{L}')
            ax.grid(alpha=.18)
            if rr==0:
                ax.set_title('Nearest-neighbor' if alpha=='NN' else '$\\alpha='+alpha+'$')
            else:
                ax.set_xlabel('Nearest-bond error $p$')
    axes[0,0].set_ylabel('Root fidelity (unsquared)')
    axes[1,0].set_ylabel('Purity-normalized Rényi-2')
    axes[1,2].legend(title='Chain $L$',ncol=2,loc='lower right')
    fig.suptitle('Symmetry diagnostics at centered separation $r=L/2$',fontsize=13)
    save(fig,out,'order')


def crossing_analysis(rows,out,data):
    fig,axes=plt.subplots(2,2,figsize=(8.2,5.7),layout='constrained')
    results=[]
    for c,alpha in enumerate(['1.25','1.75']):
        for rr,k in enumerate(['root_fidelity','renyi2']):
            ax=axes[rr,c]
            for L,color in zip([8,12,16],COLORS):
                def by_p(size):
                    return {t['p']:t[k] for t in keep(rows,alpha=alpha,L=size,r=size//2) if 0<t['p']<.5}
                small,big=by_p(L),by_p(L+4)
                ps=np.array(sorted(set(small) & set(big)))
                d=np.array([big[p]-small[p] for p in ps])
                for n in np.where(d[:-1]*d[1:]<0)[0]:
                    x0,x1=ps[n:n+2]
                    cross=x0-(x1-x0)*d[n]/(d[n+1]-d[n])
                    results.append(dict(alpha=alpha,observable=k,L_small=L,L_large=L+4,
                                        bracket_lo=x0,bracket_hi=x1,linear_interpolation=cross))
                window=([0,.07] if alpha=='1.25' else [.055,.13]) if rr==0 else ([.08,.14] if alpha=='1.25' else [.18,.235])
                take=(ps>=window[0])&(ps<=window[1])
                ax.plot(ps[take],d[take],'-o',ms=2.8,lw=1.2,color=color,label=f'{L} → {L+4}')
                ax.set_xlim(*window)
            ax.axhline(0,color='0.35',lw=.6)
            ax.grid(alpha=.15)
            if rr==0:
                ax.set_title('$\\alpha='+alpha+'$')
            else:
                ax.set_xlabel('Nearest-bond error $p$')
            if c==0:
                ax.set_ylabel(('Root fidelity' if rr==0 else 'Normalized Rényi-2')+'\nsize difference')
    axes[0,1].legend(title='Chain $L$',loc='upper left')
    fig.suptitle('Sign changes in size trends at $r=L/2$',fontsize=13)
    save(fig,out,'crossings')
    table(results,data/'static_crossings.csv')


def padding(rows,out):
    fig,axes=plt.subplots(2,2,figsize=(8.4,5.9),sharex=True,layout='constrained')
    for j,geometry in enumerate(['G1','G2']):
        for rr,k in enumerate(['mi','cmi']):
            ax=axes[rr,j]
            for alpha,color in zip(['1.25','1.75','2.5'],COLORS):
                t=keep(rows,geometry=geometry,b=4,p=.2,alpha=alpha)
                if j:
                    t=keep(t,a=2)
                x,y=series(t,'L',k)
                ax.plot(x,y,'-o',ms=3.4,lw=1.4,color=color,label='$\\alpha='+alpha+'$')
            if rr==0:
                ax.set_title('G1 · full chain' if not j else 'G2 · widths 2, 2')
            else:
                ax.set_xlabel('Open-chain length $L$')
            if j==0:
                ax.set_ylabel(('MI' if rr==0 else 'CMI')+' (nats)')
            ax.set_yscale('log')
            ax.grid(alpha=.18)
    axes[0,0].legend()
    fig.suptitle('Fixed buffer $b=4$ and noise $p=0.20$',fontsize=13)
    save(fig,out,'padding')


def asymptotics(bench,bulk,out,data):
    fig,axes=plt.subplots(2,2,figsize=(9.1,6.4),layout='constrained')
    for p,color in zip([.20,.40,.48,.49],COLORS):
        t=keep(bench,p=p)
        for ax,compensated in zip(axes[0],[False,True]):
            x=np.array([d['n'] for d in t]); y=np.array([d['log_cmi'] for d in t]); xi=t[0]['xi_F']
            if compensated:
                # n even shown to remove the lattice-parity offset in the asymptotic constant.
                even=x%2==0
                ax.plot(x[even],(y+x/xi+0.5*np.log(x))[even],'.-',color=color,ms=2.5,lw=1,label=f'$p={p:.2f}$')
            else:
                take=x/xi<12
                ax.plot(x[take]/xi,np.exp(y[take]),'.-',color=color,ms=2.5,lw=1,label=f'$p={p:.2f}$')
            ax.set_xscale('log')
            ax.grid(alpha=.18)
    axes[0,0].set(xlabel='$n/\\xi_F$,  $n=b+1$',ylabel='Full-chain CMI (nats)',title='Nearest-neighbor buffer ambiguity')
    axes[0,1].set(xlabel='$n$ (even)',ylabel='$\\log I+n/\\xi_F+\\frac{1}{2}\\log n$',title='Asymptotic prefactor check')
    axes[0,0].legend(ncol=2)
    fits=[]
    for alpha,color in zip(['1.25','1.75','2.5'],COLORS):
        t=keep(bulk,alpha=alpha,p=.2)
        for ax,k in zip(axes[1],['connected_XX','mi_two_site']):
            x,y=series(t,'r',k)
            ax.loglog(x,y,color=color,lw=1.4,label='$\\alpha='+alpha+'$')
            for lo,hi in [(64,4096),(256,16384)]:
                take=(x>=lo)&(x<=hi)
                fit=linregress(np.log(x[take]),np.log(y[take]))
                fits.append(dict(alpha=alpha,p=.2,L=int(t[0]['L']),observable=k,r_min=lo,r_max=hi,
                                 N=take.sum(),exponent=-fit.slope,ols_SE=fit.stderr,R2=fit.rvalue**2))
            ax.grid(alpha=.18)
            ax.set_xlabel('Spin separation $r$ (sites)')
    axes[1,0].set(ylabel='Connected $XX$',title='Open chain of 1,000,001 sites, $p=0.20$')
    axes[1,1].set(ylabel='Two-site MI (nats)',title='Same sites and parameters')
    axes[1,0].legend()
    save(fig,out,'asymptotics')
    table(fits,data/'static_bulk_fits.csv')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT/'results',help='Production data/figures root')
    args=parser.parse_args()
    data,out=args.root/'data',args.root/'figures'
    out.mkdir(parents=True,exist_ok=True)
    inf,spin,bench,bulk=(read(data/('static_'+n+'.csv')) for n in ['information','spin','benchmark','bulk'])
    for alpha in ['NN','1.75']:
        information_panels(inf,alpha,out)
    ordering(spin,out)
    crossing_analysis(spin,out,data)
    padding(inf,out)
    asymptotics(bench,bulk,out,data)


if __name__=='__main__':
    main()
