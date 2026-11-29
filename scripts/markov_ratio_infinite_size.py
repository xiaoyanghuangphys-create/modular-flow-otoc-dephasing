"""Physical infinite-temperature Hilbert-space size extension using Pauli-basis trace samples."""
import argparse
import csv
import json
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.special import gammaln, jv

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from modular_otoc.quantum_flow import ising_hamiltonian, real_pauli_in_basis
from markov_ratio_dynamic import infinite_measure


def sparse_ising(L,species):
    """Rotate to the probe's product eigenbasis. Physical site zero is the least significant bit."""
    n=1<<L; states=np.arange(n)
    z=1-2*((states[:,None]>>np.arange(L))&1)
    if species=='Z':
        diag=(z[:,:-1]*z[:,1:]).sum(axis=1)+.5*z.sum(axis=1)
        flips=[(1<<j,1.05) for j in range(L)]
    elif species=='X':
        diag=1.05*z.sum(axis=1)
        flips=[(1<<j,.5) for j in range(L)]+[(3<<j,1.) for j in range(L-1)]
    else:
        raise ValueError('The extension requires like X or Z probes')
    col=np.concatenate([states]+[states^m for m,_ in flips])
    val=np.concatenate([diag]+[np.full(n,a) for _,a in flips])
    row=np.tile(states,len(flips)+1)
    bound=(L-1)+1.55*L
    return coo_matrix((val/bound,(row,col)),shape=(n,n)).tocsr(),bound,z


def propagator_coefficients(arg,tol):
    """Bound the norm of omitted Chebyshev terms by a positive Bessel series majorant."""
    z=abs(arg)
    if z==0:return np.array([1.+0j]),0.
    k=int(z)+1
    while True:
        r=z/(2*(k+1))
        log_first=k*np.log(z/2)-gammaln(k+1)+z*z/(4*(k+1))
        tail=2*np.exp(log_first)/(1-r)
        if tail<tol:break
        k+=1
    order=np.arange(k)
    coeff=2*(1j*np.sign(arg))**order*jv(order,z)
    coeff[0]/=2
    return coeff,tail


def real_forward_many(H,initial,coeff):
    """Share the forward Chebyshev vectors for every physical time."""
    result=[a[0]*initial.astype(complex) for a in coeff]
    prev=initial;curr=H@initial
    for k in range(1,max(len(a) for a in coeff)):
        for dest,a in zip(result,coeff):
            if k<len(a):dest+=a[k]*curr
        if k+1<max(len(a) for a in coeff):
            prev,curr=curr,2*(H@curr)-prev
    return result


def backward(H,initial,coeff):
    # A real CSR matrix can propagate the real and imaginary blocks together.
    width=initial.shape[1]
    prev=np.concatenate((initial.real,initial.imag),axis=1)
    curr=H@prev
    ans=coeff[0]*initial
    for k in range(1,len(coeff)):
        ans+=coeff[k]*(curr[:,:width]+1j*curr[:,width:])
        if k+1<len(coeff):prev,curr=curr,2*(H@curr)-prev
    return ans


def sample_bank(L,species,origin,targets,times,ids,tol):
    H,norm,z=sparse_ising(L,species)
    initial=np.zeros((len(z),len(ids)))
    initial[ids,np.arange(len(ids))]=1
    expansions=[propagator_coefficients(t*norm,tol) for t in times]
    coeff=[v[0] for v in expansions]
    forward=real_forward_many(H,initial,coeff)
    # 2 * probability that W(t) changes each target Pauli sign for this column.
    groups=[[np.flatnonzero(z[:,v]!=z[k,v]) for k in ids] for v in targets]
    for t,a,(_,err),vector in zip(times,coeff,expansions,forward):
        evolved=backward(H,z[:,origin,None]*vector,a.conj())
        squares=evolved.real**2+evolved.imag**2
        norms=np.sum(squares,axis=0)
        samples=np.array([[2*np.sum(squares[g,r]) for r,g in enumerate(gr)] for gr in groups])
        yield t,samples,norms,err,len(a)-1


def run(out,smoke=False):
    cfg=json.loads((ROOT/'configs/markov_ratio_infinite_size.json').read_text())
    data=out/'data';data.mkdir(exist_ok=True,parents=True)
    logs=out/'logs';logs.mkdir(exist_ok=True,parents=True)
    summ=[];columns=[]
    start=time.perf_counter()
    sizes=[6] if smoke else cfg['sizes']
    for L in sizes:
        orig=cfg['fixed_origin']
        targets=list(range(orig+1,min(orig+cfg['max_x']+1,L-cfg['right_padding'])))
        times=[0.,.5,1.,2.] if smoke else cfg['times']
        if L==sizes[0]:
            e,u=np.linalg.eigh(ising_hamiltonian(L))
        for probe in cfg['probe']:
            spec=probe[0]
            ref={}
            if L==sizes[0]:
                ew=real_pauli_in_basis(u,orig,spec)
                for v in targets:
                    ref.update({(t,v):c for t,c in zip(times,infinite_measure(e,ew,u,v,spec,times))})
            allvals={}
            for seed in cfg['seeds']:
                ids=np.random.default_rng(seed).integers(0,1<<L,size=cfg['samples_per_seed'])
                for t,vals,norms,err,degree in sample_bank(L,spec,orig,targets,times,ids,cfg['tolerance']):
                    for v,by_sample in zip(targets,vals):
                        common=dict(L=L,probe=probe,w_site=orig,v_site=v,x=v-orig,t_phys=t)
                        for sample,(q,value,norm) in enumerate(zip(ids,by_sample,norms)):
                            columns.append(dict(**common,seed=seed,sample=sample,basis_index=int(q),
                                      C_sample=value,norm_error=norm-1,series_degree=degree,propagator_tail=err))
                        allvals.setdefault((t,v),[]).extend(by_sample)
            for (t,v),vals in sorted(allvals.items()):
                c=np.mean(vals); se=np.std(vals,ddof=1)/np.sqrt(len(vals))
                actual=ref.get((t,v));difference=c-actual if actual is not None else None
                summ.append(dict(L=L,probe=probe,w_site=orig,v_site=v,x=v-orig,t_phys=t,
                     M=len(vals),C=c,sampling_se=se,C_exact=actual,mean_minus_exact=difference,
                     z_score=difference/se if difference is not None and se>1.e-15 else None))
            print('Physical Hilbert-space propagation complete', L,probe,round(time.perf_counter()-start,1),flush=True)
    for name,records in [('dynamic_infinite_columns',columns),('dynamic_infinite_size',summ)]:
        with (data/(name+'.csv')).open('w',newline='') as file:
            writer=csv.DictWriter(file,list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
    (logs/'dynamic_infinite_size.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,
        peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024),
        python=platform.python_version(),numpy=np.__version__,rows=len(summ),sample_rows=len(columns)),indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=ROOT/'results/markov_ratio')
    ap.add_argument('--smoke',action='store_true');a=ap.parse_args();run(a.out,a.smoke)
