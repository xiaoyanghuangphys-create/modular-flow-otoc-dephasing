"""Summarize matched temperature data and draw the ratio and clock comparisons."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from markov_ratio_compare import ROOT, KEYS, Table, read, val, valid

COL={'XX':'#176a85','ZZ':'#b45535'}
STATIC='#3b3c52'
GREEN='#338464'


def finite(x):
    return float(x) if np.isfinite(x) else None


def writefig(fig,out,stem):
    for ext in ['png','pdf']:
        meta={'CreationDate':None, 'ModDate':None} if ext=='pdf' else {}
        fig.savefig(out/(stem+'.'+ext),dpi=170,metadata=meta)
    plt.close(fig)


def style(axes):
    for ax in np.asarray(axes).flat:
        ax.grid(True,alpha=.15,lw=.6)
        ax.spines[['top','right']].set_visible(False)
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=7,frameon=False)


def representative(r):
    return (r['placement']=='center' and r['probe'] in COL and val(r,'band_lo')==1e-5 and val(r,'band_hi')==.1
            and r['selection']=='band' and val(r,'win_lo')==1 and val(r,'win_hi')==6 and val(r,'x_lo')==4 and val(r,'x_hi')==7)


def run(out,smoke):
    dat=out/'data';figs=out/'figures';figs.mkdir(exist_ok=True)
    baseline=list(read(dat/'fit_baseline.csv'))
    stat={};other=defaultdict(dict)
    for r in read(dat/'static_rates.csv'):
        if r['model']=='tilted' and r['valid'] in ('1','True') and val(r,'b_hi')-val(r,'b_lo')==1:
            k=int(r['L']),float(r['beta'])
            other[k][r['geometry'],int(r['b_lo'])]=val(r,'xi')
            if r['geometry']=='G2_1' and val(r,'b_lo')==1:stat[k]=val(r,'xi')
    ref={};inf={};spread=defaultdict(list);nfits=0;finite_n=0;count_source=Counter()
    wall_early=[];max_clock=[0.,0.];shared=[]
    for r in read(dat/'fit_windows.csv.gz'):
        nfits+=1;count_source[r['source']]+=1
        a=val(r,'a_eff'); beta=val(r,'beta');L=int(r['L'])
        if not valid(a):continue
        finite_n+=1
        for j,k in enumerate(['clock_kappa_difference','clock_relative_lambda_difference']):
            z=val(r,k)
            if np.isfinite(z):max_clock[j]=max(max_clock[j],z)
        if r['source']=='new' and r['selection']=='common_hot' and r['clock']=='physical' and r['signal']=='G_F' and L==10 and val(r,'x_lo')==4 and val(r,'x_hi')==7 and val(r,'band_lo')==1e-5 and val(r,'win_lo')==1 and val(r,'win_hi')==6 and beta==1e-6:
            shared.append(dict(probe=r['probe'],a=a,points=int(r['points']),temperatures=int(r['cohort_n'])))
        if representative(r):
            key=(L,r['probe'],r['signal'],r['clock'])
            if r['source']=='new':ref[key,beta]=r
            if r['source']=='infinite_physical':inf[key]=a
        if (r['source']=='new' and L==10 and r['probe'] in COL and r['signal']=='G_F' and r['placement']=='center' and r['selection']=='band' and r['clock']=='physical'):
            spread[r['probe'],beta].append(a)
    # Preserve every value displayed in the summary, including the range over windows.
    detailed=[]
    for (key,b),r in sorted(ref.items()):
        L,p,s,c=key;xi=stat.get((L,b),np.nan)
        values=spread.get((p,b),[]) if L==10 and c=='physical' and s=='G_F' else []
        quant=np.quantile(values,[.1,.5,.9]) if values else [np.nan]*3
        row=dict(L=L,probe=p,signal=s,clock=c,beta=b,T=1/b,xi_eff=xi,a_eff=val(r,'a_eff'),
                 ratio=val(r,'a_eff')/xi,a_infinity=inf.get(key,np.nan),a_q10=quant[0],a_q50=quant[1],a_q90=quant[2],
                 n_overlapping_windows=len(values),test_log_RMSE=val(r,'heldout'),alt_log_RMSE=val(r,'alt_heldout'),
                 best_alternative=r['best_alt'],status=r['reason'],train=r['train_n'],holdout=r['val_n'])
        detailed.append(row)
    fields='L probe signal clock beta T xi_eff a_eff ratio a_infinity a_q10 a_q50 a_q90 n_overlapping_windows test_log_RMSE alt_log_RMSE best_alternative status train holdout'.split()
    with (dat/'main_comparison.csv').open('w',newline='') as f:
        wr=Table(f,fields)
        for row in detailed:wr.put(row)
    def select(probe,signal='G_F',clock='physical',L=10):
        return sorted([r for r in detailed if (r['probe'],r['signal'],r['clock'],r['L'])==(probe,signal,clock,L)],key=lambda z:z['beta'])
    def arr(rows,k):return np.array([v[k] for v in rows])
    fig,axs=plt.subplots(2,3,figsize=(13,7.5),layout='constrained')
    ax,bx,cx,dx,ex,fx=axs.flat
    for probe,color in COL.items():
        rows=select(probe); dates=arr(rows,'beta'); a=arr(rows,'a_eff');xi=arr(rows,'xi_eff');rat=a/xi
        old=[r for r in baseline if r['probe']==probe];bo=np.array([val(r,'beta') for r in old])
        ao=np.array([val(r,'a_eff') for r in old]);xo=np.array([val(r,'xi_M_eff') for r in old])
        if len(dates):
            ax.fill_between(dates,arr(rows,'a_q10'),arr(rows,'a_q90'),color=color,alpha=.12)
            for dest,h,z in [(ax,dates,a),(bx,1/dates,a),(cx,xi,a),(dx,dates,rat),(ex,1/dates,rat),(fx,np.log(1/dates),rat)]:
                dest.plot(h,z,'o-',ms=2.8,lw=1.4,color=color,label=probe)
            if probe=='XX':
                ax.plot(dates,xi,'-',color=STATIC,label='CMI b=1:2')
                bx.plot(1/dates,xi,'-',color=STATIC,label='CMI b=1:2')
        for dest,h,z in [(ax,bo,ao),(bx,1/bo,ao),(cx,xo,ao),(dx,bo,ao/xo),(ex,1/bo,ao/xo),(fx,np.log(1/bo),ao/xo)]:
            dest.scatter(h,z,marker='D',facecolors='none',edgecolors=color,s=25,lw=.9,label=('Archive '+probe if dest==ax else None))
    xx=np.geomspace(.012,1,100);cx.plot(xx,xx,'--',c='.4',lw=1,label='equality');cx.plot(xx,3*xx,':',c='.4',label='3 × static')
    ax.set(title='Lengths by inverse temperature',xlabel='β',ylabel='Length (lattice sites)',xscale='log',yscale='log')
    bx.set(title='Lengths by temperature',xlabel='T = 1/β',ylabel='Length (lattice sites)',xscale='log',yscale='log')
    cx.set(title='Matched-L length comparison',xlabel='Effective CMI length (sites)',ylabel='Effective dynamic length (sites)',xscale='log',yscale='log')
    dx.set(title='Ratio across β',xlabel='β',ylabel='Effective ratio');ex.set(title='Ratio across T',xlabel='T',ylabel='Effective ratio',xscale='log')
    fx.set(title='High-temperature trend',xlabel='log(1/β)',ylabel='Effective ratio')
    fig.suptitle('Centered tilted chain • signed connected signal • x = 4–7, t = 1–6\nNew data: L = 10 for both lengths. Diamonds: archival dynamics L = 10, statics L = 12. Shading: window 10th–90th percentiles.',fontsize=11.5)
    style(axs);writefig(fig,figs,'ratio_temperature')
    fig,axs=plt.subplots(2,3,figsize=(13,7.4),layout='constrained')
    ax,bx,cx,dx,ex,fx=axs.flat
    for p,col in COL.items():
        for sig,ls in [('G_F','-'),('G_delta','--')]:
            rows=select(p,sig); label=p+' '+('connected' if sig=='G_F' else 'loss')
            b=arr(rows,'beta');a=arr(rows,'a_eff');ratio=arr(rows,'ratio');ai=inf.get((10,p,sig,'physical'),np.nan)
            if len(b):
                ax.plot(b,a,ls,color=col,label=label)
                sel=b<=.1
                bx.plot(np.log(1/b[sel]),ratio[sel]/np.log(1/b[sel]),ls,color=col,label=label)
                if sig=='G_F' and np.isfinite(ai):
                    ax.axhline(ai,ls=':',c=col,lw=.9)
                    bx.axhline(4*ai,ls=':',c=col,lw=.9,label='4 a∞ '+p)
            rr=select(p,sig,'modular');bs=arr(rr,'beta')
            if len(bs):cx.plot(bs,arr(rr,'a_eff'),ls+'o',ms=3,color=col,label=label)
        for L,marker in [(10,'o'),(12,'s')]:
            rr=select(p,L=L)
            if rr:dx.plot(arr(rr,'beta'),arr(rr,'a_eff'),marker+'-',c=col,ms=3,lw=1,label=f'{p} L={L}')
    times=sorted(set(b for L,b in stat if L==10))
    if times:
        for i,c in [(1,STATIC),(2,GREEN),(3,'#955d87'),(4,'#cb8b37')]:
            ss=[(b,other[10,b].get(('G2_1',i),np.nan)) for b in times if b<=.1]
            if ss:ex.plot([np.log(1/b) for b,_ in ss],[1/v for _,v in ss],'.-',ms=3,c=c,label=f'b={i}:{i+1}')
        hot=np.array([b for b in times if b<=.1]);ex.plot(np.log(1/hot),4*np.log(1/hot),'k:',label='4 log(1/β)')
    cs=list(read(dat/'clock_series.csv'))
    for p,c in COL.items():
        for signal,ls in [('C','--'),('G_delta','-')]:
            rr=[r for r in cs if r['probe']==p and r['signal']==signal and r['first_nonzero']=='1' and val(r,'s')==1 and int(r['L'])==int(r['x'])+1]
            fx.plot([val(r,'x') for r in rr],[val(r,'power') for r in rr],ls+'o',ms=3,c=c,label=f'{p} {signal}')
    ax.set(title='Matched physical time; dotted line at β→0',xlabel='β',ylabel='Effective length (sites)',xscale='log')
    bx.set(title='Finite-buffer logarithmic divergence',xlabel='log(1/β)',ylabel='Effective ratio / log(1/β)')
    cx.set(title='Matched modular time, resolved fits only',xlabel='β',ylabel='Effective length (sites)',xscale='log')
    dx.set(title='Fixed distances, different sizes',xlabel='β',ylabel='Effective length (sites)',xscale='log')
    ex.set(title='Static adjacent-buffer rates',xlabel='log(1/β)',ylabel='Inverse length (sites⁻¹)')
    fx.set(title='First nonzero order at fixed s = 1',xlabel='Distance (sites)',ylabel='Power of β')
    fig.suptitle('Changing the clock changes the sampled spacetime domain • nominal band 10⁻⁵ to 10⁻¹',fontsize=12)
    style(axs);writefig(fig,figs,'ratio_clocks')
    fig,axs=plt.subplots(2,3,figsize=(13,7.7),layout='constrained')
    ax,bx,cx,dx,ex,fx=axs.flat
    for p,c in COL.items():
        rr=select(p);b=arr(rr,'beta');a=arr(rr,'a_eff');xi=arr(rr,'xi_eff')
        if len(b):
            ax.plot(b,a,'o-',ms=3,c=c,label=p)
            bt=(1/b)<=30
            bx.plot(1/b[bt],a[bt],'o-',ms=3,c=c,label=p)
            if p=='XX':
                ax.plot(b,xi,c=STATIC,label='CMI b=1:2')
                bx.plot(1/b[bt],xi[bt],c=STATIC,label='CMI b=1:2')
            cx.fill_between(b,arr(rr,'a_q10')/xi,arr(rr,'a_q90')/xi,color=c,alpha=.18)
            cx.plot(b,arr(rr,'a_q50')/xi,c=c,label=p)
        if len(b):
            for (g,width),sym in [(('G2_1',1),'-'),(('G2_1',2),'--'),(('G2_2',1),':')]:
                ys=[v/other[10,q].get((g,width),np.nan) for q,v in zip(b,a)]
                dx.plot(b,ys,sym,c=c,lw=1.2,label=f'{p} {g} {width}:{width+1}')
    co=defaultdict(list)
    for r in read(dat/'fit_windows.csv.gz'):
        if r['source']!='new' or r['placement']!='center' or r['probe'] not in COL or r['signal']!='G_F' or int(r['L'])!=10 or r['clock']!='physical' or val(r,'win_lo')!=1 or val(r,'win_hi')!=6 or val(r,'x_lo')!=4 or val(r,'x_hi')!=7 or val(r,'band_lo')!=1e-5:continue
        if valid(val(r,'a_eff')): co[r['probe'],r['selection']].append((val(r,'beta'),val(r,'a_eff')))
    for (p,mode),points in sorted(co.items()):
        q,v=zip(*sorted(points))
        ex.plot(q,v,{'band':'-','common_grid':'--','common_hot':':'}[mode],c=COL[p],label=f'{p} {mode.replace("_"," ")}')
    mm=defaultdict(list)
    for r in read(dat/'temperature_models.csv.gz'):
        if (r['domain']=='full' and r['holdout']=='top_hot' and r['status']=='scored' and r['L']=='10' and r['clock']=='physical'
                and r['selection']=='band' and r['probe'] in COL and r['signal']=='G_F' and r['placement']=='center'):
            mm[r['model']].append(val(r,'test_log_rmse'))
    names={'proportional':'cξ','power':'cξⁿ','offset_power':'a₀+cξⁿ','finite_beta':'a₀+cβ','finite_beta2':'a₀+cβ²'}
    for i,(m,title) in enumerate(names.items()):
        if m in mm:
            lo,md,hi=np.quantile(mm[m],[.1,.5,.9]);fx.errorbar(md,i,xerr=[[md-lo],[hi-md]],fmt='o',color=GREEN,capsize=3)
    fx.set_yticks(range(len(names)),list(names.values()))
    ax.set(xlabel='β',ylabel='Length (sites)',title='Linear scales • full temperature grid')
    bx.set(xlabel='T = 1/β',ylabel='Length (sites)',title='Linear scales • T ≤ 30')
    cx.set(xlabel='β',ylabel='Effective ratio',xscale='log',title='Window spread • median and 10–90%')
    dx.set(xlabel='β',ylabel='Effective ratio',xscale='log',title='Static geometry and buffer dependence')
    ex.set(xlabel='β',ylabel='Effective length (sites)',xscale='log',title='Identical cells across temperatures')
    fx.set(xlabel='Held-out log RMSE',title='Four hottest temperatures held out')
    fig.suptitle('Sensitivity of the descriptive comparison • centered L = 10 • overlapping windows are dependent',fontsize=12)
    style(axs);writefig(fig,figs,'ratio_robustness')
    local=list(read(dat/'clock_local.csv'))
    fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
    for probe,color in COL.items():
        for x,m in [(1,'o'),(2,'s')]:
            for ax,name in zip(axs,['C','G_delta']):
                rr=sorted([r for r in local if r['probe']==probe and int(r['x'])==x and r['signal']==name and r['branch']=='positive'],key=lambda q:val(q,'beta'))
                if rr:ax.plot([np.log(1/val(r,'beta')) for r in rr],[val(r,'R_local') for r in rr],m+'-',c=color,label=f'{probe}, x={x}→{x+1}',ms=4)
    for ax,title in zip(axs,['Squared commutator','Signed time-zero-subtracted trace']):
        ax.axhline(1,color='.4',ls=':',label='Equal local and buffer lengths')
        ax.set(title=title,xlabel='log(1/β)',ylabel='Local length / CMI b=1:2 length')
    fig.suptitle('Same finite chain and s = 1 • separate positive branches only')
    style(axs);writefig(fig,figs,'ratio_fixed_s_local')
    trends=list(read(dat/'temperature_trends.csv'))
    counts=defaultdict(Counter)
    for r in trends:
        if r['source']=='new' and r['probe'] in COL and r['placement']=='center' and r['signal'] in ['G_F','G_delta'] and r['selection']=='band':
            counts[(r['range'],r['clock'],r['signal'],'a')][r['a_trend']]+=1
            counts[(r['range'],r['clock'],r['signal'],'ratio')][r['R_trend']]+=1
    fam=list(read(dat/'fit_families.csv'))
    chosen=[r for r in detailed if r['L']==10 and r['signal']=='G_F' and r['clock']=='physical' and r['beta'] in [1e-6,.01,.1,.2,.7,1.,2.,3.]]
    sums={'base_revision':'6507d15b7011740e6d17fefed86f4d80bb409fdb','source_counts':dict(count_source),'fit_windows':nfits,
          'descriptive_positive_pairs':finite_n,'registered_decisions':dict(Counter(r['status'] for r in fam)),
          'maximum_same_cell_clock_difference':dict(kappa=max_clock[0],relative_lambda=max_clock[1]),
          'high_temperature_common_cells_nominal':shared,'representative_infinite_temperature':{p:finite(inf.get((10,p,'G_F','physical'),np.nan)) for p in COL},
          'representative':[{k:finite(v) if isinstance(v,float) else v for k,v in row.items()} for row in chosen],
          'overlapping_window_counts':{'/'.join(k):dict(v) for k,v in counts.items()},
          'qualified_physical_front':any(r['status']=='credible_finite_size_front' and r.get('generator')!='synthetic' for r in fam),
          'static_fixed_buffer':'CMI=c_b beta^(4b+2) [1+O(beta^2)] at each finite L and fixed b. The uniform inverse rate has a separate logarithmic lower bound; coefficient 4 is not established uniformly.'}
    (out/'summary.json').write_text(json.dumps(sums,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'results/markov_ratio')
    p.add_argument('--smoke',action='store_true');args=p.parse_args();run(args.out,args.smoke)
