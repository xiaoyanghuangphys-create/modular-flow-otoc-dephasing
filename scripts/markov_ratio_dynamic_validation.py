"""Convergence to a separately measured physical-time trace at identical spacetime cells."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SIGNALS=('G_F','G_delta','D','C')


def read(path):
    open_ = gzip.open if path.suffix=='.gz' else open
    with open_(path,'rt',newline='') as handle:
        yield from csv.DictReader(handle)


def write(path, rows):
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def coord(r):
    return (int(r['L']),r['probe'],r['placement'],int(r['x']),round(float(r['t_phys']),10))


def mask_margins(ref):
    """Fixed-size positive-band membership for beta near zero at fixed physical times."""
    output=[]
    groups=defaultdict(list)
    for (L,p,placement,x,t),value in ref.items():
        if placement=='center' and p in ('XX','ZZ'):groups[L,p].append((x,t,value))
    for (L,probe),points in sorted(groups.items()):
        span=2*((L-1)+1.55*L)
        for xmin in range(2,8):
            for tmin,tmax in [(.25,2.),(.5,4.),(1.,6.)]:
                domain=[v for x,t,v in points if xmin<=x<xmin+4 and tmin<=t<=tmax]
                if not domain:continue
                for low,high in [(1e-6,1e-2),(1e-5,.1),(1e-8,1e-4),(1e-7,1e-3)]:
                    margin=min(min(abs(v-low),abs(v-high)) for v in domain)
                    floor=64*np.finfo(float).eps*(1<<L)
                    # Rounding headroom is a working numerical margin, not an interval proof.
                    adjusted=max(margin-10*floor,0.)
                    output.append(dict(L=L,probe=probe,x_lo=xmin,x_hi=xmin+3,t_lo=tmin,t_hi=tmax,
                        low=low,high=high,cells=len(domain),in_band=sum(low<=v<=high for v in domain),
                        margin=margin,precision_headroom=10*floor,energy_span_upper=span,
                        beta_radius_G_F=adjusted/(3*span),beta_radius_G_delta=adjusted/(2*span)))
    return output


def run(out,smoke=False):
    d=out/'data';fdir=out/'figures';fdir.mkdir(parents=True,exist_ok=True)
    path=d/'dynamic_measurements.csv.gz'
    ref={coord(r):float(r['C']) for r in read(path) if r['grid']=='physical' and float(r['beta'])==0}
    write(d/'dynamic_mask_radii.csv',mask_margins(ref))
    anchor_path=d/'dynamic_ed_anchors.csv'
    if not anchor_path.is_file():
        from markov_ratio_dynamic_anchors import run as anchors
        anchors(out,smoke)
    anchors={(coord(r),float(r['beta'])):r for r in read(anchor_path)}
    anchor_errors=[];anchor_overlap=0
    historical={}
    for file in ['dynamic_gibbs.csv','dynamic_ultrahot.csv']:
        for r in read(ROOT/'results/markov_bound/data'/file):
            if r['model']=='tilted' and float(r['beta'])>0:
                historical[(coord(r),float(r['beta']))]=tuple(float(r[k]) for k in ('raw',*SIGNALS,'a_w','a_v'))
    groups=defaultdict(list);sub=[];finitegrid={};refine=[];orientations={}
    agreement=np.zeros(7);narchive=0;raw_imag=0.;connected=0.;largest_baseline=0.
    sizes=sorted({key[0] for key in ref});L0=6 if smoke else 8
    for r in read(path):
        beta=float(r['beta']);key=coord(r);L,p,placement,x,t=key;grid=r['grid']
        floor=float(r['floor']);gf,loss,dnorm,c=[float(r[k]) for k in SIGNALS]
        raw_imag=max(raw_imag,abs(float(r['raw_imag'])))
        connected=max(connected,abs(gf+float(r['F_conn0'])-loss))
        if p in ('XZ','ZX') and placement=='center' and grid=='physical':
            orientations.setdefault((L,beta,x,t),{})[p]=(gf,loss,dnorm,c)
        if beta==0.:continue
        if p in ['XX','ZZ'] and placement=='center' and x==4 and L in [L0,10,12]:
            if (grid=='physical' and t in [1.,1.5,2.,2.5]) or (
                    grid=='modular' and float(r['s']) in [1.,1.5,2.,2.5]):
                sub.append(dict(L=L,probe=p,x=x,beta=beta,grid=grid,t_phys=t,s=float(r['s']),
                                G_F=gf,G_delta=loss,D=dnorm,C=c,base=float(r['base']),floor=floor,
                                C_infinite_physical=ref.get(key) if grid=='physical' else None))
        if grid=='refinement':
            refine.append((key,beta,gf,loss))
        if grid!='physical':continue
        if L==L0 and (round(100*t)%5 in [0,2,3]) and t<=2.05:
            finitegrid[(key,beta)]=(gf,loss)
        if (key,beta) in anchors:
            anchor_overlap+=1
            anchor_errors.extend(abs(float(r[k])-float(anchors[key,beta][k]))
                                 for k in ('raw','base','a_w','a_v','G_F','G_delta','D','C'))
        if (key,beta) in historical:
            now=np.array([float(r[k]) for k in ('raw',*SIGNALS,'a_w','a_v')])
            agreement=np.maximum(agreement,np.abs(now-historical[(key,beta)]));narchive+=1
        if key not in ref:continue
        c0=ref[key]
        if 1e-6<=c0<=1e-1 and t>0:
            for signal,value in zip(SIGNALS,[gf,loss,dnorm,c]):
                groups[(L,p,placement,beta,signal)].append((value-c0,c0,floor))
        if beta==1.e-6:largest_baseline=max(largest_baseline,abs(float(r['base'])-1))
    summary=[]
    for (L,p,place,b,sig),samples in sorted(groups.items()):
        a=np.array(samples);absdif=np.abs(a[:,0])
        summary.append(dict(L=L,probe=p,placement=place,beta=b,signal=sig,matching_cells=len(a),
                            inf_band_lo=1e-6,inf_band_hi=.1,mean_signed=np.mean(a[:,0]),
                            rms=np.sqrt(np.mean(a[:,0]**2)),max_abs=max(absdif),
                            median_relative=np.median(absdif/a[:,1]),max_relative=max(absdif/a[:,1]),
                            median_floor=np.median(a[:,2])))
    write(d/'dynamic_limit_errors.csv',summary)
    write(d/'dynamic_clock_cells.csv',sub)
    refinement=[]
    for (L,p,place,x,t),beta,gf,gd in refine:
        pair=(L,p,place,x)
        a=finitegrid.get((pair+(round(t-.0125,10),),beta))
        z=finitegrid.get((pair+(round(t+.0125,10),),beta))
        if a is not None and z is not None:
            for k,sig,v in [(0,'G_F',gf),(1,'G_delta',gd)]:
                estimate=.5*(a[k]+z[k])
                refinement.append(dict(L=L,beta=beta,probe=p,placement=place,x=x,t_phys=t,signal=sig,
                    measured=v,linear_interpolation=estimate,error=estimate-v))
    if refinement:write(d/'dynamic_refinement.csv',refinement)
    orientation_groups=defaultdict(list)
    for (L,b,x,t),species in orientations.items():
        if set(species)=={'XZ','ZX'}:
            difference=np.array(species['XZ'])-species['ZX']
            orientation_groups[L,b,x].append(difference)
    checks=[]
    for (L,b,x),values in sorted(orientation_groups.items()):
        differences=np.asarray(values)
        for j,sig in enumerate(SIGNALS):
            checks.append(dict(L=L,beta=b,x=x,signal=sig,physical_cells=len(values),
                reflection_symmetric=int((L-1-x)%2==0),max_abs_XZ_minus_ZX=max(abs(differences[:,j])),
                rms_XZ_minus_ZX=np.sqrt(np.mean(differences[:,j]**2))))
    if checks:
        write(d/'dynamic_orientation.csv',checks)
        if max(r['max_abs_XZ_minus_ZX'] for r in checks if r['reflection_symmetric'])>3e-11:
            raise ValueError('Mixed Pauli orientations disagree at reflection-symmetric locations')
    size=list(read(d/'dynamic_infinite_size.csv'))
    column_list=list(read(d/'dynamic_infinite_columns.csv'))
    zscore=[abs(float(r['z_score'])) for r in size if r['z_score']]
    diagnostics=dict(direct_anchor_cells=anchor_overlap,direct_anchor_max_abs=max(anchor_errors,default=None),archive_cells=narchive,archive_max_abs=dict(zip(('raw',*SIGNALS,'a_w','a_v'),agreement)),
        conjunction_identity_max_abs=connected,raw_imag_max=raw_imag,base_minus_one_max_beta_1e6=largest_baseline,
        finite_sizes=sizes,infinite_size_validation_max_abs_z=max(zscore,default=None),
        sampled_columns=len(column_list),max_propagation_norm_residual=max(abs(float(a['norm_error'])) for a in column_list),
        max_Chebyshev_operator_norm_error_bound=max(float(a['propagator_tail']) for a in column_list))
    (out/'logs'/'dynamic_validation.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    if anchor_overlap!=len(anchors) or max(anchor_errors,default=0)>2e-11:
        raise ValueError('Independent thermal anchor validation failed')
    if narchive and max(agreement)>2.e-9:raise ValueError('Disagreement with archived direct thermal trace')
    if connected>2e-13:raise ValueError('Offset and unnormalized loss do not sum to G_F')
    plot_size_rays(out,size,smoke)
    make_plot(fdir,summary,sub,size,L0,smoke)
    print('Matched-window metrics:',len(summary),'archive overlaps:',narchive,flush=True)


def plot_size_rays(out,size,smoke):
    rows=[]
    for point in size:
        t=float(point['t_phys']); c=float(point['C']); se=float(point['sampling_se'])
        if t>0 and c>0:
            rows.append(dict(L=int(point['L']),probe=point['probe'],x=int(point['x']),
                             t_phys=t,v=int(point['x'])/t,Phi=-np.log(c)/t,
                             Phi_sampling_SE=se/(c*t),C_mean=c,C_SE=se))
    write(out/'data'/'dynamic_infinite_rays.csv',rows)
    fig,axes=plt.subplots(1,3,figsize=(12.5,3.8),layout='constrained')
    max_size=max(r['L'] for r in rows)
    clocks=[.5,1.,2.] if smoke else [1.,2.,2.5,3.]
    for ax,p in zip(axes[:2],['XX','ZZ']):
        for t in clocks:
            a=sorted([r for r in rows if r['L']==max_size and r['probe']==p and
                      r['t_phys']==t and 1.95<=r['v']<=5.55],key=lambda r:r['v'])
            ax.errorbar([r['v'] for r in a],[r['Phi'] for r in a],
                        [2*r['Phi_sampling_SE'] for r in a],label=f't={t:g}',marker='o',ms=3,capsize=2)
        ax.set(title=f'{p}, L={max_size}',xlabel='Physical velocity v=x/t',ylabel=r'$-\log C_\infty(t,x)/t$')
        ax.legend(frameon=False,fontsize=8)
    ax=axes[2]
    for p,color in [('XX','#186d81'),('ZZ','#b8532c')]:
        for i,L in enumerate(sorted({r['L'] for r in rows})[-2:]):
            a=sorted([r for r in rows if r['L']==L and r['probe']==p and abs(r['v']-4)<1e-12],
                     key=lambda r:r['x'])
            ax.errorbar([r['x']+.04*i for r in a],[r['Phi'] for r in a],
                        [2*r['Phi_sampling_SE'] for r in a],label=f'{p} L={L}',color=color,
                        ls='--' if i==0 else '-',marker='s' if i==0 else 'o',ms=3,capsize=2)
    ax.set(title='Matched physical ray v=4',xlabel='Separation x',ylabel=r'$-\log C_\infty(x/4,x)/(x/4)$')
    ax.legend(frameon=False,fontsize=8)
    for ax in axes:ax.grid(alpha=.18)
    for ext in ['png','pdf']:
        opts={'Creator':'Markov length ratio study','CreationDate':None,'ModDate':None} if ext=='pdf' else {}
        fig.savefig(out/'figures'/('dynamic_infinite_rays.'+ext),dpi=160,metadata=opts)
    plt.close(fig)


def make_plot(dest,summary,cells,size,L0,smoke):
    colors={'XX':'#17677b','ZZ':'#bd542d','G_F':'#11677a','G_delta':'#de6838','D':'#655094','C':'#466e31'}
    fig,axes=plt.subplots(2,3,figsize=(13.2,7.6),layout='constrained')
    for col,p in enumerate(['XX','ZZ']):
        ax=axes[0,col]
        for signal,style in zip(SIGNALS,['-','--','-.',':']):
            row=[r for r in summary if r['L']==L0 and r['probe']==p and r['placement']=='center' and r['signal']==signal]
            ax.loglog([r['beta'] for r in row],[r['rms'] for r in row],style,color=colors[signal],lw=1.7,label=signal)
        ax.set(title=f'{p}, L={L0} · matched physical cells',xlabel=r'$\beta J$',ylabel='RMS deviation from $C_\infty$')
        ax.legend(fontsize=8,frameon=False)
    ax=axes[0,2]
    for p in ['XX','ZZ']:
        for grid,style in [('physical','-'),('modular','--')]:
            row=sorted([r for r in cells if r['L']==L0 and r['probe']==p and r['grid']==grid and
                (r['t_phys'] if grid=='physical' else r['s'])==1.5],key=lambda r:r['beta'])
            resolved=[r for r in row if r['G_delta']>10*r['floor']]
            ax.loglog([r['beta'] for r in resolved],[r['G_delta'] for r in resolved],style,color=colors[p],
                      label=p+(' $t=1.5$' if grid=='physical' else ' $s=1.5$'))
    ax.set(title=f'Two time limits · x=4, L={L0}',xlabel=r'$\beta J$',ylabel='Positive resolved loss')
    ax.legend(fontsize=8,frameon=False)
    for col,p in enumerate(['XX','ZZ']):
        ax=axes[1,col];t=2. if smoke else 2.5
        for i,L in enumerate(sorted({int(r['L']) for r in size})):
            row=sorted([r for r in size if int(r['L'])==L and r['probe']==p and float(r['t_phys'])==t],key=lambda r:int(r['x']))
            ax.errorbar([int(r['x'])+.045*i for r in row],[float(r['C']) for r in row],
                        [2*float(r['sampling_se']) for r in row],ls=['--','-.','-'][i],marker=['s','^','o'][i],ms=3,
                        capsize=2,label=f'L={L}')
        ax.set(yscale='log',title=f'{p}, physical infinite temperature',xlabel='Site separation x',ylabel=rf'$C_\infty$ at $t={t:g}$')
        ax.legend(fontsize=8,frameon=False)
    ax=axes[1,2]
    for p in ['XX','ZZ']:
        a=[r for r in size if r['probe']==p and r['z_score']]
        ax.scatter([float(r['C_exact']) for r in a],[float(r['z_score']) for r in a],s=12,c=colors[p],alpha=.75,label=p)
    ax.axhline(0,color='gray',lw=.7);ax.axhline(2,color='gray',lw=.7,ls=':');ax.axhline(-2,color='gray',lw=.7,ls=':')
    ax.set(xscale='log',title='Sampled columns vs full trace',xlabel='Exact small-chain $C_\infty$',ylabel='Difference / sampling SE')
    ax.legend(fontsize=8,frameon=False)
    for a in axes.flat:a.grid(alpha=.15)
    for ext in ['png','pdf']:
        opts={'Creator':'Markov length ratio study','CreationDate':None,'ModDate':None} if ext=='pdf' else {}
        fig.savefig(dest/('dynamic_infinite_limit.'+ext),dpi=160,metadata=opts)
    plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=ROOT/'results/markov_ratio')
    ap.add_argument('--smoke',action='store_true');a=ap.parse_args();run(a.out,a.smoke)
