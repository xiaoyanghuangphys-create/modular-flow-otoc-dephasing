"""Refine first crossings for one representative global noncommuting Gibbs probe."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from modular_otoc.quantum_flow import ThermalPauliPair,ising_hamiltonian,real_pauli_in_basis


def earliest(eval_, eta, points, second, tolerance, floor):
    """First crossing with bounded chord error. Grazing and floor ambiguity stay explicit."""
    if eval_(points[0])-floor >= eta:
        return points[0],points[0],'above_at_start'
    def search(l,r,fl,fr):
        if max(fl,fr)+floor+second*(r-l)**2/8<eta:
            return None
        if r-l <= tolerance:
            if fl+floor<eta<=fr-floor:
                return l,r,'certified_bracket'
            return l,r,'possible_unresolved'
        mid=(l+r)/2; fm=eval_(mid)
        found=search(l,mid,fl,fm)
        return found if found is not None else search(mid,r,fm,fr)
    for l,r in zip(points,points[1:]):
        candidate=search(l,r,eval_(l),eval_(r))
        if candidate is not None:
            return candidate
    return None,None,'censored_through_horizon'


def run(out,smoke=False):
    cfg=json.loads((ROOT/'configs/markov_bound_gibbs_dynamics.json').read_text())
    params=cfg['contour']
    L=5 if smoke else params['L'];b=params['beta'];species=params['species'];xs=[1,2] if smoke else params['x']
    gx=cfg['gx']
    H=ising_hamiltonian(L,gx=gx,gz=.5)
    energies,u=np.linalg.eigh(H)
    rows=[]
    for x in xs:
        lv=(L-1-x)//2;rw=lv+x
        w=real_pauli_in_basis(u,rw,species);v=real_pauli_in_basis(u,lv,species)
        pair=ThermalPauliPair(energies,w,v,species,species,[b])
        cache={}
        def value(t):
            if t not in cache: cache[t]=pair.at_physical_time(t)[0]
            return cache[t]
        initial=value(0);a=initial['a_w']*initial['a_v'];base=initial['raw']
        gap=energies[:,None]-energies
        B1=np.max(np.abs(np.linalg.eigvalsh(1j*gap*w)))
        B2=np.max(np.abs(np.linalg.eigvalsh((gap*gap)*w)))
        bound=2*(B2+B1**2)
        for signal in ['G_F','G_delta','D','C']:
            def f(t):
                val=value(t)
                if signal=='C': return val['C']
                if signal=='D': return (base-val['raw'])/base
                return (a if signal=='G_F' else base)-val['raw']
            for eta in params['thresholds']:
                lo,hi,status=earliest(f,eta,cfg['times']['coarse'],bound/base if signal=='D' else bound,
                                      params['time_tolerance'],64*np.finfo(float).eps*len(u))
                rows.append(dict(model='tilted',param=f'beta={b:g}',L=L,probe=species*2,placement='center',
                                 generator='global',x=x,b=x-1,eta=eta,signal=signal,status=status,
                                 t_lo=lo,t_hi=hi,s_lo=lo/b if lo is not None else '',s_hi=hi/b if hi is not None else '',
                                 t_horizon=cfg['times']['coarse'][-1],time_tolerance=params['time_tolerance'],
                                 physical_second_bound=bound/base if signal=='D' else bound))
        print('Gibbs contours',x,'required',len(cache),'distinct physical times',flush=True)
    data=out/'data';data.mkdir(exist_ok=True,parents=True)
    with (data/'gibbs_contours.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results/markov_bound')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();run(args.out,args.smoke)
