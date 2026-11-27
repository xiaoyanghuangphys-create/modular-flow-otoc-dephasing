"""Matched static, reduced-state and finite-size controls for the string OTOC study."""
import argparse
import csv
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from modular_otoc.bulk import ProjectedInterval
from modular_otoc.dynamics import PairSpectrum
from modular_otoc.probabilities import interval_mask, marginal, probabilities
from modular_otoc.statics import information, physical_means, swssb, two_site_from_moments


def write(rows, path):
    with path.open("w", newline="") as handle:
        out=csv.DictWriter(handle, rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def info_row(prob, L, alpha, p, geometry, a,b,c, left, right):
    vals=information(prob,a,b,c)
    return dict(L=L,alpha=alpha,p=p,geometry=geometry,a=a,b=b,c=c,left=left,right=right,**vals)


def response(prob, i,j,k,l, representation):
    if representation=="dual":
        masks=interval_mask(i,k),interval_mask(j,l)
    else:
        masks=(1<<i)|(1<<k),(1<<j)|(1<<l)
    spec=PairSpectrum.from_probabilities(prob,*masks)
    curves=spec.evaluate([1.])
    return dict(chi=spec.chi,chi_reg=spec.chi_reg,baseline=spec.baseline,
                a_W=spec.a_w,a_V=spec.a_v,delta_F=spec.baseline*curves["D"][0],
                **{name:v[0] for name,v in curves.items()})


def model_log(x, theta, model):
    c,beta=theta[:2]
    if model=='exponential':
        return c-beta*x
    if model=='power':
        return c-beta*np.log(x)
    if model=='stretched':
        return c-beta*x**theta[2]
    return np.logaddexp(theta[2],c-beta*x)


def fit_tail(rows, cfg):
    fits=[]
    for a, noise in cfg["noise_by_alpha"].items():
        for p in noise:
            lookup={z['b']:z for z in rows if z['geometry']=='G2_bulk' and z['alpha']==float(a) and z['p']==p}
            for lo,hi in cfg["fit_windows"]:
                x=np.arange(lo,hi+1)
                preds=np.arange(hi+1,hi+cfg["holdout_buffers"]+1)
                for obs in ['mi','cmi']:
                    y=np.log([lookup[b][obs] for b in x])
                    yval=np.log([lookup[b][obs] for b in preds])
                    for model in ['exponential','power','stretched','plateau_plus_exp']:
                        theta=[y[0],.5]
                        bounds=([-2000,0],[1000,300])
                        if model=='stretched':
                            theta.append(.6)
                            bounds=([-2000,0,.05],[1000,300,1])
                        elif model=='plateau_plus_exp':
                            theta.append(y[-1]-1)
                            bounds=([-2000,0,-2000],[1000,300,0])
                        opt=least_squares(lambda t:model_log(x,t,model)-y,theta,bounds=bounds,max_nfev=2000)
                        pred=model_log(preds,opt.x,model)
                        fits.append(dict(alpha=a,p=p,observable=obs,model=model,b_min=lo,b_max=hi,
                            test_min=preds[0],test_max=preds[-1],intercept=opt.x[0],slope=opt.x[1],
                            third=opt.x[2] if len(opt.x)>2 else '',train_log_rmse=np.sqrt(np.mean(opt.fun**2)),
                            test_log_rmse=np.sqrt(np.mean((pred-yval)**2)),converged=int(opt.success)))
    return fits


def compute(cfg,out):
    start=time.perf_counter()
    infos, order, flows=[],[],[]
    for tag,noise in cfg["noise_by_alpha"].items():
        alpha=float(tag)
        for p in noise:
            for L in cfg["sizes"]:
                P=probabilities(L,p,alpha)
                means=physical_means(L,p,alpha)
                for r in range(1,L):
                    i=(L-1-r)//2
                    f,c2=swssb(P,i,i+r)
                    cov,mi=two_site_from_moments(means[i],means[i+r],p/r**alpha)
                    order.append(dict(L=L,alpha=alpha,p=p,i=i,j=i+r,r=r,root=f,renyi2=c2,ZZ=0.,
                                      mean_X_i=means[i],mean_X_j=means[i+r],cov_XX=cov,mi_sites=mi))
                phys=marginal(P,L,range(L))
                for b in range(1,L-1):
                    a=(L-b)//2
                    infos.append(info_row(phys,L,alpha,p,"G1",a,b,L-b-a,0,0))
                for r in cfg['reduced_probe_r']:
                    x=(L-1-3*r)//2
                    if x<1:
                        continue
                    sites=[x+j*r for j in range(4)]
                    common=dict(L=L,alpha=alpha,p=p,r=r,i=sites[0],j=sites[1],k=sites[2],l=sites[3])
                    flows.append(dict(**common,width=L,window_left=0,law="global",
                                      **response(P,*sites,representation="dual")))
                    window=marginal(P,L,range(1,L-1))
                    flows.append(dict(**common,width=L-2,window_left=1,law="trace_physical_ends",
                                      **response(window,*[v-1 for v in sites],representation="physical")))
            for width in range(3, max(4+cfg['bulk_buffer_max'],3*cfg['scaled_block_max'],cfg['max_reduced_width'])+1):
                R=ProjectedInterval(width,p,alpha).marginal()
                b=width-4
                if 1<=b<=cfg['bulk_buffer_max']:
                    infos.append(info_row(R,'inf',alpha,p,'G2_bulk',2,b,2,'inf','inf'))
                if width%3==0 and width//3<=cfg['scaled_block_max']:
                    b=width//3
                    infos.append(info_row(R,'inf',alpha,p,'G3_bulk',b,b,b,'inf','inf'))
                for r in cfg['reduced_probe_r']:
                    for pad in cfg['reduced_probe_padding']:
                        if 3*r+1+2*pad!=width or width>cfg['max_reduced_width']:
                            continue
                        sites=[pad+r*j for j in range(4)]
                        flows.append(dict(L="inf",alpha=alpha,p=p,r=r,i=sites[0],j=sites[1],k=sites[2],l=sites[3],
                                width=width,window_left=0,law='bulk_window_local_sites',
                                **response(R,*sites,representation="physical")))
    data=out/'data'
    data.mkdir(exist_ok=True,parents=True)
    for rows, name in [(infos,"static_information"),(order,"static_order"),(flows,"static_flow_control"),(fit_tail(infos,cfg),"static_tail_fits")]:
        write(rows,data/(name+'.csv'))
    (out/'logs').mkdir(exist_ok=True)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
    meta=dict(elapsed_seconds=time.perf_counter()-start,peak_rss_mib=rss,python=platform.python_version(),
              numpy=np.__version__,platform=platform.machine(),seeds=[],info_rows=len(infos),order_rows=len(order),flow_rows=len(flows))
    (out/'logs/static_timing.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',type=Path,default=ROOT/'configs/transition_static.json')
    ap.add_argument('--out',type=Path,default=ROOT/'results/transition')
    args=ap.parse_args()
    compute(json.loads(args.config.read_text()),args.out)
