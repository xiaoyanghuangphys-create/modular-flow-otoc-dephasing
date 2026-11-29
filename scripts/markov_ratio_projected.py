"""Share full thermal propagators across the larger, equally timed, like-Pauli grid."""
from concurrent.futures import ThreadPoolExecutor
import csv
import os
import time

import numpy as np

from modular_otoc.ratio_projected import (cross_block, frob2, half_grams, projected_w,
    real_blocks, real_kernel, weighted_commutator)


def run_projected(cache,selected,e,u,conf,all_beta,shared):
    """Produce the same per-state cache format as the generic energy-basis path."""
    batches,setup,ticks,stream,cols=shared
    job=[j for j in selected if j[1]=='finite']
    inf=[j for j in selected if j[1]=='infinity']
    if not job or not inf:raise ValueError('Need matching finite and physical-infinite grids')
    sample=job[0][2]
    betas,requests=batches(sample,conf,all_beta)
    times=sorted(requests)
    if any(s!=sample for _,_,s,_,_ in job) or any(p not in ['XX','ZZ'] for _,_,_,p,_ in job):
        raise ValueError('Projected backend expects shared like-Pauli thermal grids')
    coords={}
    for path,kind,s,probe,x in selected:
        meta=setup(s['L'],x,probe,s.get('placement','center'),'tilted',
                   'projected_full_thermal' if kind=='finite' else 'physical_projected_commutator',1.05)
        coords[probe,x]=meta
    cache_t=cache/'projected';cache_t.mkdir(exist_ok=True)
    L=sample['L'];n=len(e);floor=64*np.finfo(float).eps*n
    sites=sorted({(probe[0],m[k]) for (probe,_),m in coords.items() for k in ['v_site','w_site']})
    masses={};therm={};half={};affinity={}
    for b in betas:
        p=np.exp(-b*(e-min(e)));p/=sum(p);masses[b]=p
        for label,weight in [('rho',p),('sqrt',np.sqrt(p))]:
            name=cache_t/f'{label}_{b:g}.npy'
            if not name.is_file():
                temp_name = name.with_name(f'{name.stem}.{os.getpid()}.tmp.npy')
                np.save(temp_name, real_kernel(u, weight))
                os.replace(temp_name, name)
            (therm if label=='rho' else half)[b]=np.load(name,mmap_mode='r')
        for spec,j in sites:
            cross=cross_block(half[b],j,spec)
            affinity[b,spec,j]=1.-4*frob2(cross)
    fields=['kind','probe','x','beta','t','norm_cross','C']
    # Each pair writes a disjoint result. Share propagators and cap working memory on the 8 GiB host.
    with ThreadPoolExecutor(max_workers=2) as pool:
        for idx, t in enumerate(times):
            path = cache_t / f'time_{idx}.csv'
            if path.exists():
                continue
            start = time.perf_counter()
            tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
            with tmp.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fields, lineterminator='\n')
                writer.writeheader()
                cos = np.cos(t*e)
                sin = -np.sin(t*e)
                if t:
                    zr, zi = pool.map(lambda w: real_kernel(u, w), (cos, sin))
                def bare(entry):
                    (probe, x), m = entry
                    iw, iv, sp = m['w_site'], m['v_site'], probe[0]
                    if t == 0:
                        return probe, x, 0., {b: 0. for b in betas}
                    a, d = projected_w(zr, zi, iw, iv, sp)
                    cinf = 4*(frob2(a)+frob2(d))/n
                    gram = half_grams(a, d)
                    cvalues = {b: weighted_commutator(gram, real_blocks(therm[b], iv, sp)) for b in betas}
                    return probe, x, cinf, cvalues
                cvals = {}
                for probe, x, cinf, values in pool.map(bare, coords.items()):
                    cvals[probe, x] = values
                    writer.writerow(dict(kind='infinity', probe=probe, x=x, beta=0., t=t, norm_cross=0., C=cinf))
                if t:
                    del zr, zi
                for b in betas:
                    q = masses[b]**.25
                    if t:
                        zr, zi = pool.map(lambda w: real_kernel(u, w), (q*cos, q*sin))
                    else:
                        zr = real_kernel(u, q)
                        zi = np.zeros_like(zr)
                    def regulated(entry):
                        (probe, x), m = entry
                        iw, iv, sp = m['w_site'], m['v_site'], probe[0]
                        a, d = projected_w(zr, zi, iw, iv, sp, cross_block(half[b], iv, sp))
                        return dict(kind='finite', probe=probe, x=x, beta=b, t=t,
                                    norm_cross=4*(frob2(a)+frob2(d)), C=cvals[probe, x][b])
                    writer.writerows(pool.map(regulated, coords.items()))
                    del zr, zi
            os.replace(tmp, path)
            print(f'Projected L={L} t={t:g} all probes and temperatures: {time.perf_counter()-start:.1f}s', flush=True)
    measured={}
    for idx,_ in enumerate(times):
        with (cache_t/f'time_{idx}.csv').open() as handle:
            for r in csv.DictReader(handle):
                measured[r['kind'],r['probe'],int(r['x']),float(r['beta']),float(r['t'])]=float(r['norm_cross']),float(r['C'])
    for path,kind,s,probe,x in selected:
        tmp=path.with_name(f'{path.name}.{os.getpid()}.tmp')
        with stream(tmp) as handle:
            writer=csv.DictWriter(handle,cols,lineterminator='\n')
            m=dict(coords[probe,x],method='projected_full_thermal' if kind=='finite' else 'physical_projected_commutator')
            iw,iv=m['w_site'],m['v_site'];sp=probe[0]
            if kind=='finite':
                for t,rq in sorted(requests.items()):
                    for b,points in rq.items():
                        f0=measured[kind,probe,x,b,0.][0]
                        f,c=measured[kind,probe,x,b,t]
                        aw,av=affinity[b,sp,iw],affinity[b,sp,iv]
                        raw=aw-f;base=aw-f0;gf=aw*av-raw;loss=f-f0
                        for grid,sm in points:
                            writer.writerow(dict(**m,beta=b,param=f'beta={b:g}',grid=grid,s=sm,t_phys=t,raw=raw,
                                raw_imag=0.,a_w=aw,a_v=av,base=base,F_conn=-gf,F_conn0=base-aw*av,
                                G_F=gf,G_delta=loss,D=loss/base if base>floor else float('nan'),C=c,floor=floor))
            else:
                for t in times:
                    c=measured[kind,probe,x,0.,t][1]
                    writer.writerow(dict(**m,beta=0.,param='beta=0',grid='physical',s='',t_phys=t,raw=1-c,
                                raw_imag=0.,a_w=1.,a_v=1.,base=1.,F_conn=-c,F_conn0=0.,
                                G_F=c,G_delta=c,D=c,C=c,floor=floor))
                for sm in ticks(conf['modular_grids']['normal']):
                    writer.writerow(dict(m,beta=0.,param='beta=0',grid='modular',s=sm,t_phys=0.,raw=1.,
                                raw_imag=0.,a_w=1.,a_v=1.,base=1.,F_conn=0.,F_conn0=0.,
                                G_F=0.,G_delta=0.,D=0.,C=0.,floor=floor,method='exact_frozen'))
        os.replace(tmp,path)
