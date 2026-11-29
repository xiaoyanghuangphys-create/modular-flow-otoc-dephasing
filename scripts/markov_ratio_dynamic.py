"""Full-ensemble thermal traces, two physical clocks and a separate physical beta=0 limit."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from modular_otoc.quantum_flow import ising_hamiltonian, real_pauli_in_basis
from markov_bound_gibbs_dynamics import COLUMNS, setup

COLS = COLUMNS + ['grid']
CONFIG = ROOT/'configs/markov_ratio_dynamic.json'


def ticks(intervals):
    return sorted({round(float(t),12) for low, high, step in intervals
                   for t in np.linspace(low, high, round((high-low)/step)+1)})


def batches(spec, cfg, all_beta):
    betas = all_beta if spec['betas']=='all' else spec['betas']
    tasks = {}
    for beta in betas:
        for grid, coords in [('physical',cfg['physical_grids'][spec['physical']]),
                             ('modular',cfg['modular_grids'][spec['modular']])]:
            for coord in ticks(coords):
                t = coord if grid=='physical' else round(beta*coord,12)
                tasks.setdefault(t, {}).setdefault(beta,[]).append((
                    spec.get('grid',grid),coord/beta if grid=='physical' else coord))
    return sorted(betas),tasks


def stream(path):
    return io.TextIOWrapper(gzip.GzipFile(filename='',fileobj=path.open('wb'),mode='wb',
                                         compresslevel=3,mtime=0),newline='')


def physical_projectors(u, site, species):
    """Return energy-basis coefficients of two orthonormal Pauli eigenspaces."""
    i=np.arange(len(u))
    a=i[(i&(1<<site))==0]
    b=a^(1<<site)
    if species=='Z':
        return u[a],u[b]
    if species=='X':
        return (u[a]+u[b])/np.sqrt(2), (u[a]-u[b])/np.sqrt(2)
    return (u[a]-1j*u[b])/np.sqrt(2), (u[a]+1j*u[b])/np.sqrt(2)


def infinite_measure(e,w,u,site,species,times):
    """Evaluate the squared commutator in the physical Pauli eigenbasis.

    For a Pauli involution, C_inf=4 Tr(P+ W(t) P- W(t))/dimension.
    No quarter-power trace or finite-beta disconnected subtraction is used.
    """
    plus,minus=physical_projectors(u,site,species)
    for t in times:
        if t==0.:
            yield 0.
            continue
        z=np.exp(-1j*t*e)
        # Neither the possible species-Y phase of W nor a global phase affects this norm.
        if not np.iscomplexobj(plus):
            co=z.real[:,None]*z.real[None,:]+z.imag[:,None]*z.imag[None,:]
            si=z.imag[:,None]*z.real[None,:]-z.real[:,None]*z.imag[None,:]
            re=(plus @ (co*w)) @ minus.T
            im=(plus @ (si*w)) @ minus.T
            norm=np.einsum('ij,ij->',re,re)+np.einsum('ij,ij->',im,im)
        else:
            M=plus @ (z[:,None]*w*z.conj()) @ minus.conj().T
            norm=np.vdot(M,M).real
        yield float(4*norm/len(e))


class Pair:
    """Evaluate only temperatures requested at a particular physical time."""
    def __init__(self,e,w,v,probe,betas):
        self.e=e; self.w=w; self.v=v; self.sign=(-1)**(probe.count('Y'))
        scaled=-np.asarray(betas)[:,None]*(e-e.min())[None,:]
        self.p=np.exp(scaled)
        self.p/=self.p.sum(axis=1)[:,None]
        self.index={b:i for i,b in enumerate(betas)}
        self.q=self.p**.25
        self.thermal={}
        self.affinities={}
        for i,b in enumerate(betas):
            q=self.q[i]
            rw=q[:,None]*w*q
            rv=q[:,None]*v*q
            self.affinities[b]=(np.einsum('ij,ij->',rw,rw),np.einsum('ij,ij->',rv,rv))
            if len(e)<=1024: self.thermal[b]=rw

    def traces(self,t,betas):
        z=np.exp(-1j*t*self.e)
        phase=z[:,None]*z.conj()
        co=np.ascontiguousarray(phase.real)
        si=np.ascontiguousarray(phase.imag)
        del phase
        re=(co*self.w)@self.v
        im=(si*self.w)@self.v
        re-=self.sign*re.T.copy()
        im+=self.sign*im.T.copy()
        norms=np.einsum('ij,ij->j',re,re)+np.einsum('ij,ij->j',im,im)
        del re,im
        for b in betas:
            i=self.index[b]
            if b in self.thermal:
                w=self.thermal[b]
            else:
                q=self.q[i]
                w=q[:,None]*self.w*q
            re=(co*w)@self.v
            im=(si*w)@self.v
            rr=self.sign*(np.einsum('ij,ji->',re,re)-np.einsum('ij,ji->',im,im))
            ri=self.sign*2*np.einsum('ij,ji->',re,im)
            yield b,float(rr),float(ri),float(.5*np.dot(self.p[i],norms))


def write_one(path,e,u,spec,cfg,all_beta,probe,x,kind):
    L=spec['L']
    meta=setup(L,x,probe,spec.get('placement','center'),'tilted',
               'full_thermal_ed' if kind=='finite' else 'physical_pauli_projectors',1.05)
    w=real_pauli_in_basis(u,meta['w_site'],probe[0])
    floor=float(64*np.finfo(float).eps*len(e))
    with stream(path) as f:
        writer=csv.DictWriter(f,COLS,lineterminator='\n')
        if kind=='infinity':
            times=ticks(cfg['physical_grids'][spec['physical']])
            for t,c in zip(times,infinite_measure(e,w,u,meta['v_site'],probe[1],times)):
                writer.writerow(dict(**meta,beta=0.,param='beta=0',grid='physical',s='',t_phys=t,
                         raw=1-c,raw_imag=0.,a_w=1.,a_v=1.,base=1.,F_conn=-c,F_conn0=0.,
                         G_F=c,G_delta=c,D=c,C=c,floor=floor))
            for s in ticks(cfg['modular_grids']['normal']):
                row=dict(meta,method='exact_frozen',beta=0.,param='beta=0',grid='modular',s=s,t_phys=0.,
                         raw=1.,raw_imag=0.,a_w=1.,a_v=1.,base=1.,F_conn=0.,F_conn0=0.,
                         G_F=0.,G_delta=0.,D=0.,C=0.,floor=floor)
                writer.writerow(row)
            return
        betas,tasks=batches(spec,cfg,all_beta)
        v=real_pauli_in_basis(u,meta['v_site'],probe[1])
        pair=Pair(e,w,v,probe,betas)
        # The refinement grid may omit zero but uses the same exact baseline.
        tasks.setdefault(0.,{})
        base={}
        for t,which in sorted(tasks.items()):
            for b,raw,im,c in pair.traces(t,betas if t==0. else which):
                if t==0.:base[b]=raw
                aw,av=pair.affinities[b]
                loss=base[b]-raw
                gf=aw*av-raw
                for grid,s in which.get(b,[]):
                    writer.writerow(dict(**meta,beta=b,param=f'beta={b:g}',grid=grid,s=s,t_phys=t,raw=raw,
                           raw_imag=im,a_w=aw,a_v=av,base=base[b],F_conn=-gf,F_conn0=base[b]-aw*av,
                           G_F=gf,G_delta=loss,D=loss/base[b] if base[b]>floor else float('nan'),C=c,floor=floor))


def locked(cfg,smoke):
    master=(ROOT/'configs/markov_ratio.json').read_bytes()
    digest=hashlib.sha256(CONFIG.read_bytes()+master+str(smoke).encode())
    source_files=(Path(__file__),ROOT/'scripts/markov_ratio_projected.py',ROOT/'src/modular_otoc/ratio_projected.py',
                  ROOT/'scripts/markov_bound_gibbs_dynamics.py',ROOT/'src/modular_otoc/quantum_flow.py')
    for source in source_files:digest.update(source.read_bytes())
    digest.update(np.__version__.encode())
    config=digest.hexdigest()[:16]
    which=cfg['smoke'] if smoke else cfg
    return config,which,which.get('betas',json.loads(master)['betas'])


def run(out,smoke=False,sizes=None):
    cfg=json.loads(CONFIG.read_text())
    tag,which,all_beta=locked(cfg,smoke)
    cache=out/'.dynamic_cache'/tag
    dat=out/'data';logs=out/'logs'
    for d in (cache,dat,logs):d.mkdir(parents=True,exist_ok=True)
    job=[]
    for kind in ['finite','infinity']:
        for k,spec in enumerate(which[kind]):
            for probe in spec['probe']:
                for x in spec['x']:
                    p=cache/f"{kind}_{k}_{probe}_{x}.csv.gz"
                    job.append((p,kind,spec,probe,x))
    start=time.perf_counter()
    for L in sorted({j[2]['L'] for j in job}):
        if sizes and L not in sizes:continue
        subset=[j for j in job if j[2]['L']==L and not j[0].is_file()]
        if not subset:continue
        ep=cache/f'spectrum_{L}.npz'
        if ep.exists():
            with np.load(ep) as f:e,u=f['e'],f['u']
        else:
            e,u=np.linalg.eigh(ising_hamiltonian(L,1.05,.5))
            tmp=ep.with_name(ep.name+f'.{os.getpid()}.npz')
            np.savez(tmp,e=e,u=u);os.replace(tmp,ep)
        if L>=12:
            from markov_ratio_projected import run_projected
            run_projected(cache,[j for j in job if j[2]['L']==L],e,u,cfg,all_beta,
                          (batches,setup,ticks,stream,COLS))
            del e,u
            continue
        for p,kind,spec,probe,x in subset:
            before=time.perf_counter()
            tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
            write_one(tmp,e,u,spec,cfg,all_beta,probe,x,kind)
            os.replace(tmp,p)
            print(f'{kind} L={L} {probe} x={x} {p.name} {time.perf_counter()-before:.2f}s',flush=True)
        del e,u
    if all(j[0].is_file() for j in job):
        target=dat/'dynamic_measurements.csv.gz'
        tmp=target.with_name(f'{target.name}.{os.getpid()}.tmp')
        with gzip.GzipFile(filename='',mode='wb',fileobj=tmp.open('wb'),mtime=0,compresslevel=5) as dst:
            dst.write((','.join(COLS)+'\n').encode())
            for p,*_ in job:
                with gzip.open(p,'rb') as src:shutil.copyfileobj(src,dst)
        os.replace(tmp,target)
    entry=dict(seconds=time.perf_counter()-start,completed=sum(j[0].is_file() for j in job),jobs=len(job),
               peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024),
               python=platform.python_version(),numpy=np.__version__,sizes=sizes,smoke=smoke)
    suffix=('_'+'_'.join(map(str,sizes))) if sizes else ''
    (logs/f'dynamic{suffix}.json').write_text(json.dumps(entry,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'results/markov_ratio')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--sizes',nargs='+',type=int)
    a=ap.parse_args();run(a.out,a.smoke,a.sizes)
