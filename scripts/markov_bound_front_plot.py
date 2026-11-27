"""Static figures of selected physical data, rejected and accepted joint fits, and calibrations."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np

from markov_bound_fit import ROOT, KEYS, fields, read_raw
from modular_otoc.markov_front import fit_window, sample_mask


def read(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt') as f:
        return list(csv.DictReader(f))


def save(fig,root,stem):
    for suffix in ['png','pdf']:
        fig.savefig(root/(stem+'.'+suffix),dpi=145,metadata={'CreationDate':None} if suffix=='pdf' else None)
    plt.close(fig)


def cal_plot(out):
    root=out/'data'
    cases=read(root/'front_families.csv')
    windows=read(root/'joint_windows.csv.gz')
    static=read(root/'synthetic_information.csv')
    cases=[c for c in cases if c['generator']=='synthetic']
    fig,axes=plt.subplots(2,2,figsize=(9.1,7.5),layout='constrained')
    ax,inv,bar,rat=axes.ravel()
    colors=['#22678f','#b45636']
    for q,c in enumerate(sorted((r for r in cases if r['a']),key=lambda z:z['model'])):
        name=c['model'].split('synthetic_')[1]
        km=np.mean([float(r['fit_kappa_M']) for r in static if r['model']==name]);xi=1/km
        k=float(c['kappa']); a=1/k
        ax.plot(xi,a,'o',color=colors[q],label=name.replace('exp_','a ')+' ξ')
        inv.plot(km,k,'o',color=colors[q])
        for L,mk in [(16,'o'),(20,'x')]:
            local=[z for z in windows if z['model']==c['model'] and int(z['L'])==L and z['accepted']=='1' and z['contour_pass']=='1']
            if local:
                ratios=np.array([km/float(z['kappa']) for z in local])
                rat.errorbar(L+q*.18,np.median(ratios),yerr=[[np.median(ratios)-min(ratios)],[max(ratios)-np.median(ratios)]],
                             fmt=mk,color=colors[q],capsize=3)
    for p,top,xl,yl in [(ax,3.3,'Independent synthetic CMI length ξ','Joint growth length a'),(inv,1.1,'Synthetic CMI rate κM','Joint spatial rate κ')]:
        p.plot([0,top],[0,top],'--',lw=1,color='.5')
        p.set(xlabel=xl,ylabel=yl,xlim=(0,top),ylim=(0,top))
    ax.legend(fontsize=8);ax.set_title('Length comparison');inv.set_title('Inverse-length comparison')
    csort=sorted(cases,key=lambda z:z['model'])
    labels=[q['model'].replace('synthetic_','').replace('_',' ') for q in csort]
    bar.barh(labels,[int(q['single_window_passes']) for q in csort],color='#5c859a')
    bar.set(xlabel='Single-window passes, both sizes',title='All synthetic alternatives tested')
    rat.axhline(1,color='.4',ls='--');rat.set(xticks=[16,20],xlim=(15,21),xlabel='Synthetic system size',ylabel='a / ξ',title='Fit-window range and size drift')
    fig.suptitle('Known fronts and deliberately nonexponential controls')
    save(fig,out/'figures','front_calibration')


def parameter_distance(label):
    d={}
    for token in str(label).split(';'):
        try:
            k,v=token.split('=');d[k]=float(v)
        except (ValueError,TypeError):pass
    return sum(abs(d[k]-a) for k,a in [('beta',.7),('p',.2),('alpha',1.75),('noise',.3)] if k in d)


def representative(groups):
    # Prioritize the declared central parameter and centered bounded probes;
    # prefer densely sampled sizes over isolated size-extension time points.
    def rank(key):
        rows=groups[key]
        times={r['s'] for r in rows}
        probe=key[3].lower().replace('_','').replace('-','')
        dense=len(times)>=10
        return (key[4].lower() not in ('center','centered','bulk'),parameter_distance(key[1]),not dense,
                -int(key[2]),probe not in ('zz','z/z','z:z','z,z','bondbond','bond'),probe,key[5])
    return min(groups,key=rank)


def pmap(ax,s,x,z,title,fig,primary=False,floor=1e-9):
    z=np.ma.masked_invalid(z)
    if not z.count():
        ax.text(.5,.5,'No resolved samples',ha='center',va='center',transform=ax.transAxes,fontsize=8)
    else:
        if primary:
            mag=max(floor*10,np.max(abs(z)))
            norm=SymLogNorm(linthresh=max(1e-6,floor),vmin=-mag,vmax=mag)
            m=ax.pcolormesh(s,x,z,shading='auto',cmap='coolwarm',norm=norm,rasterized=True)
        else:
            mag=max(1e-8,float(np.percentile(abs(z.compressed()),95)))
            m=ax.pcolormesh(s,x,z,shading='auto',cmap='coolwarm',vmin=-mag,vmax=mag,rasterized=True)
        fig.colorbar(m,ax=ax,shrink=.76,pad=.012)
    ax.set(xlabel='Modular time s',ylabel='Support distance x',title=title)
    ax.set_facecolor('#e7e7e7')


def front_figure(out,key,rows,candidates,arr,cfg):
    x,s,clock,v=fields(rows)
    if len(x)<2 or len(s)<3:return None
    g=v['G_F']; f=v['floor']
    stem='front_'+re.sub('[^a-z0-9_]+','_',key[0].lower())
    if np.nanmax(abs(v['G_delta'])-10*f)<=0 and np.nanmax(abs(v['C'])-10*f)<=0:
        fig,(aa,ab)=plt.subplots(1,2,figsize=(8,3.2),layout='constrained')
        aa.plot(x,v['base'][:,0],'.-',label='O(0,x)')
        aa.plot(x,(v['a_w']*v['a_v'])[:,0],'x--',label='aW aV')
        aa.plot(x,g[:,0],'+-',label='G_F(0,x)')
        aa.set(xlabel='Support distance x',ylabel='Signed trace',title='Static terms')
        aa.legend(fontsize=8)
        i=min(1,len(x)-1)
        for name,style in [('G_F','-'),('G_delta','--'),('C',':')]:
            ab.plot(s,v[name][i],style,label=name)
        ab.set(xlabel='Modular time s',ylabel='Signed signal',title=f'Modular evolution at x = {x[i]}')
        ab.set_yscale('symlog',linthresh=1e-6)
        ab.legend(fontsize=8)
        fig.suptitle(f'{key[0]} · {key[1]} · L={key[2]} · {key[3]} · {key[4]}')
        save(fig,out/'figures',stem)
        return dict(figure=stem,**dict(zip(KEYS,key)),window='Static or numerically flat time traces; no growth plane qualified.')
    candidates=[z for z in candidates if z['signal']=='G_F' and z.get('heldout')]
    # Choose the most connected, comparable primary window by geometric coverage,
    # independently of residuals, slope sign, and conjecture ratio.
    def rank(z): return (-int(z['supported_distances']),
                         -int(z['min_shared']),-int(z['points']),int(z['band_id']),int(z['time_id']))
    w=min(candidates,key=rank) if candidates else None
    fig,axes=plt.subplots(3,3,figsize=(12,8.8),layout='constrained')
    a=axes.ravel()
    title='Signed growing signal; gray = floor'
    pmap(a[0],s,x,np.where(abs(g)>10*f,g,np.nan),title,fig,True,float(np.nanmedian(f)))
    t_idx=np.arange(len(s));time_limit=min(6.,np.nanmax(clock))
    possible=t_idx[(clock>0)&(clock<=time_limit)]
    j=possible[len(possible)//2] if len(possible) else len(s)//2
    a[1].plot(x,v['raw'][:,j],'.-',label='O(s,x)')
    a[1].plot(x,v['base'][:,j],'x--',label='O(0,x)')
    a[1].plot(x,(v['a_w']*v['a_v'])[:,j],':',label='aW aV')
    a[1].set(xlabel='Support distance x',title=f'Static and raw at s = {s[j]:.3g}');a[1].legend(fontsize=7)
    pick=len(x)//2
    for name,style in [('F_conn','-'),('G_delta','--'),('D','-.'),('C',':')]:
        a[2].plot(s,v[name][pick],style,label=name)
    a[2].set(xlabel='Modular time s',title=f'Signed signals at x = {x[pick]}',yscale='symlog');a[2].set_yscale('symlog',linthresh=1e-5);a[2].legend(fontsize=7)
    if w:
        subset=(x>=int(w['x_lo']))&(x<=int(w['x_hi']))
        band=cfg['bands'][int(w['band_id'])];win=cfg['time_windows'][int(w['time_id'])]
        desc,mp=fit_window(x[subset],s,clock,g[subset],f[subset],band,win,cfg,True)
        mask=mp['mask']; zv=x[subset];pv=g[subset];res=np.full_like(pv,np.nan)
        res[mp['d'],mp['t']]=mp['y']-mp['fit']
        pmap(a[3],s,zv,res,f'Plane log residual, band {band[0]:.0e}–{band[1]:.0e}',fig)
        hl=np.where(mask,np.log(np.where(pv>0,pv,1)),np.nan)
        pmap(a[4],(s[1:]+s[:-1])/2,zv,np.diff(hl,axis=1)/np.diff(s),'Local temporal slope λeff',fig)
        pmap(a[5],s,(zv[:-1]+zv[1:])/2,-np.diff(hl,axis=0)/np.diff(zv)[:,None],'Local spatial slope κeff',fig)
        dist=np.unique(mp['d']);mid=dist[len(dist)//2]
        sel=mp['d']==mid
        ts=s[(clock>=win[0]-1e-12)&(clock<=win[1]+1e-12)]
        if len(ts)>1:
            for ax in a[3:6]:
                ax.set_xlim(min(ts),max(ts))
        a[6].plot(s[mp['t'][sel]],mp['y'][sel],'.',label='data')
        a[6].plot(s[mp['t'][sel]],mp['fit'][sel],'-',label='plane')
        a[6].plot(s[mp['t'][sel]],mp['alt'][sel],'--',label=desc['best_alt'].replace('_',' '))
        a[6].set(xlabel='Modular time s',ylabel='log positive G_F',title=f'Competing predictions, x = {zv[mid]}')
        a[6].legend(fontsize=7)
        if (mp['train'][sel]==False).any():
            ids=sel & ~mp['train']; a[6].plot(s[mp['t'][ids]],mp['y'][ids],'o',mfc='none',mec='k',ms=5)
        lam=desc['lam']; k=desc['kappa']
        a[8].set_title('Fixed-time spatial cut')
        for q in [.2,.5,.8]:
            ids=np.unique(mp['t']);time=ids[int((len(ids)-1)*q)]
            vq=mp['t']==time
            a[8].plot(zv[mp['d'][vq]],mp['y'][vq],'.-',label=f's={s[time]:.2g}')
            a[8].plot(zv[mp['d'][vq]],mp['fit'][vq],'--',color=a[8].lines[-1].get_color(),lw=.9)
        a[8].set(xlabel='Support distance x',ylabel='log positive G_F');a[8].legend(fontsize=7)
        note=f"window clock {win[0]:g}–{win[1]:g}; {'passes single window' if desc['accepted'] else 'rejected'}; log prediction RMSE {desc['heldout']:.2g}"
    else:
        note='No descriptive positive four-or-more-time plane across three distances'
        for axis,lab in zip([a[3],a[4],a[5],a[6],a[8]],['Plane residuals','Temporal slope','Spatial slope','Competing predictions','Fixed-time spatial cut']):
            axis.set_title(lab);axis.text(.5,.5,'Insufficient in-band coverage',transform=axis.transAxes,ha='center',va='center',fontsize=8)
            axis.set_xticks([]);axis.set_yticks([])
        lam=k=np.nan
    for level in cfg['thresholds']:
        pts=sorted((int(r['x']),float(r['lo']),float(r['hi'])) for r in arr if r['signal']=='G_F' and float(r['eta'])==level and r['status']=='grid_bracket')
        if pts:
            xp,l,h=np.asarray(pts).T
            a[7].errorbar(xp,(l+h)/2,yerr=(h-l)/2,fmt='.-',lw=1,label=f'{level:g}')
            if w and k>0 and lam>0:
                a[7].plot(xp,(np.log(level)-desc['intercept']+k*xp)/lam,'--',color=a[7].lines[-1].get_color(),lw=.7)
    a[7].set(xlabel='Support distance x',ylabel='Modular threshold time',title='Grid brackets and plane contours')
    if a[7].lines:a[7].legend(fontsize=7)
    name=key[0];fig.suptitle(f"{name} · {key[1]} · L={key[2]} · {key[3]} · {key[4]}\n{note}",fontsize=11)
    save(fig,out/'figures',stem)
    return dict(figure=stem,**dict(zip(KEYS,key)),window=note)


def size_temperature_plot(out, windows):
    subset=[r for r in windows if r['model']=='tilted' and r['probe']=='XX' and r['placement']=='center'
            and r['distance_id']=='inner_four' and r['band_id']=='1' and r['time_id']=='1' and r['heldout']]
    if not subset:return
    fig,axes=plt.subplots(2,2,figsize=(9,6.8),layout='constrained')
    by_size=defaultdict(list)
    for r in subset:by_size[int(r['L'])].append(r)
    for L,rows in sorted(by_size.items()):
        ff=sorted((r for r in rows if r['signal']=='G_F'),key=lambda r:float(r['param'].split('=')[1]))
        if not ff:continue
        beta=np.array([float(r['param'].split('=')[1]) for r in ff])
        lam=np.array([float(r['lam']) for r in ff])
        for ax,z in zip(axes.ravel()[:3],[lam,lam/beta,[float(r['kappa']) for r in ff]]):
            ax.plot(beta,z,'o-',ms=4,lw=.9,label=f'L={L}')
    titles=['Modular time','Hamiltonian time','Spatial coefficient']
    labels=['Fitted λ','Fitted λ / β','Fitted κ']
    for ax,tt,yl in zip(axes.ravel()[:3],titles,labels):
        ax.set(xlabel='Inverse temperature βJ',ylabel=yl,title=tt)
    ax=axes[1,1]
    pick=10 if 10 in by_size else max(by_size)
    for signal in ['G_F','G_delta','D','C']:
        ff=sorted([r for r in by_size[pick] if r['signal']==signal],key=lambda r:float(r['param'].split('=')[1]))
        if ff:
            ax.plot([float(r['param'].split('=')[1]) for r in ff],[float(r['kappa']) for r in ff],'.-',label=signal)
    ax.set(xlabel='Inverse temperature βJ',ylabel='Fitted κ',title=f'Signal choice at L={pick}')
    ax.legend(fontsize=8);axes[0,0].legend(fontsize=8)
    fig.suptitle('Tilted Ising XX · descriptive plane fits on the four nearest sampled distances' + chr(10) +
                 '0.5 ≤ βs ≤ 4, signal between 10⁻⁵ and 0.1; coefficients shown before acceptance tests',fontsize=10.5)
    save(fig,out/'figures','front_temperature')


def converged_ray(out,groups,cfg):
    """Display the low-error exploratory quartet with converged Wick traces."""
    selected=[]
    for key,rows in groups.items():
        if key[1]=='beta=0.2' and key[3]=='XX' and key[4]=='center' and int(key[2])>=32:
            x,s,clock,v=fields(rows)
            part=np.isin(x,[15,16,17,18])
            if sum(part)!=4:continue
            w,mp=fit_window(x[part],s,clock,v['G_F'][part],v['floor'][part],cfg['bands'][0],[3,7],cfg,True)
            if mp is not None:selected.append((int(key[2]),w,mp,clock))
    if not selected:return
    fig,axes=plt.subplots(1,3,figsize=(11,3.45),layout='constrained')
    largest,w,mp,clock=max(selected,key=lambda v:v[0])
    for i in range(4):
        sel=mp['d']==i
        if not np.any(sel):continue
        tt=clock[mp['t'][sel]]
        col=f'C{i}'
        axes[0].plot(tt,mp['y'][sel],'.',color=col,label=f'x={15+i}')
        axes[0].plot(tt,mp['fit'][sel],'--',color=col,lw=.8)
        axes[0].plot(tt,mp['alt'][sel],'-',color=col,lw=.8)
    test=~mp['train'];tt=clock[mp['t'][test]]
    axes[1].plot(tt,(mp['fit']-mp['y'])[test],'x',label='Plane',ms=4)
    axes[1].plot(tt,(mp['alt']-mp['y'])[test],'+',label='Ray',ms=5)
    axes[1].axhline(0,lw=.6,color='.4')
    ls=[v[0] for v in sorted(selected,key=lambda v:v[0])]
    for k,style,label in [('heldout','o-','Plane'),('alt_heldout','s--','Best alternative')]:
        axes[2].plot(ls,[v[1][k] for v in sorted(selected,key=lambda v:v[0])],style,label=label,ms=4)
    axes[0].set(xlabel='Hamiltonian time βs',ylabel='log G_F',title=f'Exact samples and fits, L={largest}')
    axes[1].set(xlabel='Hamiltonian time βs',ylabel='Predicted minus observed log G_F',title='Held-out residuals')
    axes[2].set(xlabel='Chain length L',ylabel='Held-out log RMSE',title='Fixed support distances',yscale='log')
    for ax in axes:ax.legend(fontsize=7)
    fig.suptitle('Integrable XX, βJ=0.2 · x=15–18 · exploratory late window 3 ≤ βs ≤ 7',fontsize=11)
    save(fig,out/'figures','front_converged_ray')


def run(out,cfg):
    (out/'figures').mkdir(exist_ok=True,parents=True)
    cal_plot(out)
    rows=read_raw(out)
    windows=read(out/'data/joint_windows.csv.gz');arrivals=read(out/'data/threshold_grid.csv.gz')
    def key(r):return tuple(str(r[k]) for k in KEYS)
    families=defaultdict(lambda:defaultdict(list)); wgroups=defaultdict(list);agroups=defaultdict(list)
    for r in rows:families[r['model']][key(r)].append(r)
    size_temperature_plot(out,windows)
    for r in windows:wgroups[key(r)].append(r)
    for r in arrivals:agroups[key(r)].append(r)
    if 'integrable' in families:converged_ray(out,families['integrable'],cfg)
    chosen=[]
    for name,groups in sorted(families.items()):
        rep=representative(groups)
        note=front_figure(out,rep,groups[rep],wgroups[rep],agroups[rep],cfg)
        if note:chosen.append(note)
    from markov_bound_fit import write_csv
    write_csv(out/'data/front_figure_selection.csv',chosen,['figure',*KEYS,'window'])
    print('Front plots:',len(chosen),'physical, 1 calibration')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'results/markov_bound')
    ap.add_argument('--config',type=Path,default=ROOT/'configs/markov_bound_fit.json')
    a=ap.parse_args();run(a.out,json.loads(a.config.read_text()))
