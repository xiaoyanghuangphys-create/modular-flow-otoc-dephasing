"""Non-Gibbs-input mixed-state experiment with actual full-rank density matrices."""
import argparse
import csv
import json
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np
from scipy.linalg import eigh
from scipy.special import xlogy

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from modular_otoc.bound_io import compressed_text
from modular_otoc.markov_static import QuantumEntropies, quantum_partitions
from modular_otoc.noisy_chain import noisy_state
from modular_otoc.quantum_flow import pauli,SpectralFlow,SpectralPair
from markov_bound_diagonal import COLS,save,number,geometry,meta


def run(out,smoke):
    start=time.perf_counter()
    data=out/'data'; data.mkdir(exist_ok=True,parents=True)
    logs=out/'logs'; logs.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((ROOT/'configs/markov_bound_noisy.json').read_text())
    grid=[(L,eta) for L in cfg['sizes'] for eta in cfg['noise']]+cfg['extension']
    times=np.unique(np.r_[np.round(np.arange(0,cfg['time_max']+.001,cfg['time_step']),9),cfg['extra_times']])
    if smoke:grid=[(5,.35)];times=np.array([-.25,0,.1,.5,1.,2.])
    statics=[]; states=[]; nrows=0
    with compressed_text(data/'dynamic_noisy.csv.gz') as handle:
        wr=csv.DictWriter(handle,COLS,lineterminator='\n');wr.writeheader()
        for L,eta in grid:
            rho=noisy_state(L,eta,cfg)
            p,U=eigh(rho,driver='evd',check_finite=False)
            param=f'noise={eta:g}'
            if p.min()<=0 or abs(np.sum(p)-1)>2.e-13:raise ArithmeticError('Nonpositive or unnormalized full state')
            for d in quantum_partitions(QuantumEntropies(rho,-xlogy(p,p).sum())):
                statics.append(dict(model='noisy_circuit',param=param,L=L,**d))
            # The all-replaced term of the channel is (eta/2)^L times identity.
            if p.min()<(eta/2)**L-1e-14:raise ArithmeticError('Full-rank channel lower bound failed')
            Kvalues=np.log(p)
            anti=Kvalues+Kvalues[::-1]
            eigen_res=np.linalg.norm(rho@U-U*p,ord='fro')
            pair_floor=max(4.e-14,12*np.finfo(float).eps*(1+abs(min(Kvalues))))
            flow=SpectralFlow(p,U)
            ops={}
            def op(site,letter):
                idx=site,letter
                if idx not in ops:ops[idx]=flow.in_basis(pauli(L,site,letter))
                return ops[idx]
            record=dict(model='noisy_circuit',param=param,L=L,trace=float(np.trace(rho).real),
                  min_eig=p.min(),max_eig=p.max(),condition=p.max()/p.min(),rigorous_min=(eta/2)**L,
                  eigen_residual=eigen_res,discarded_weight=0.,product_log_pair_range=np.ptp(anti),
                  commutator_Xcenter=np.linalg.norm((p[:,None]-p)*op(L//2,'X'),ord='fro'),
                  hermiticity=np.linalg.norm(rho-rho.conj().T),max_raw_imag=0.,
                  max_time_asymmetry=0.,floor=pair_floor)
            places=['center']
            if eta==.35 and L<=8:places.append('pinned')
            if eta==.35 and L>=8:places.append('center_even')
            for place in places:
                for species in (['XZ'] if L>=9 or place=='center_even' else cfg['probes']):
                    for x in range(1,L-2):
                        ends=geometry(L,0,x,place)
                        if place=='center_even':
                            left=min((i for i in range(2,L-x-1,2)),key=lambda i:abs(2*i+x-L+1),default=None)
                            if left is None:continue
                            ends=(left,left,left+x,left+x)
                        m=meta('noisy_circuit',param,L,species,place,'global',x,ends)
                        v0,_,w0,_=ends
                        pair=SpectralPair(flow,op(w0,species[0]),op(v0,species[1]))
                        series=[pair.at(float(s)) for s in times]
                        at=dict(zip(times,[v['raw'] for v in series]))
                        base=at[0.]
                        for s,val in zip(times,series):
                            raw,im,C=val['raw'],val['raw_imag'],val['C']
                            fc=raw-pair.a_w*pair.a_v
                            loss=base-raw
                            record['max_raw_imag']=max(record['max_raw_imag'],abs(im))
                            if -s in at:record['max_time_asymmetry']=max(record['max_time_asymmetry'],abs(raw-at[-s]))
                            row=dict(m,s=s,t_phys='',raw=raw,base=base,a_w=pair.a_w,a_v=pair.a_v,F_conn=fc,G_F=-fc,
                                     G_delta=loss,D=loss/base if base>pair_floor else np.nan,C=C,
                                     floor=pair_floor,raw_imag=im,chi='',chi_reg='')
                            wr.writerow({k:number(v) for k,v in row.items()}); nrows+=1
            states.append(record)
            print(f'Completed noisy L={L}, noise={eta}, cumulative {time.perf_counter()-start:.2f} s',flush=True)
    save(statics,data/'static_noisy.csv')
    save(states,data/'noisy_states.csv')
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024)
    (logs/'noisy.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,peak_mib=rss,python=platform.python_version(),
            numpy=np.__version__,rows=nrows,states=len(grid),smoke=smoke,seed=None),indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=ROOT/'results/markov_bound')
    ap.add_argument('--smoke',action='store_true'); args=ap.parse_args();run(args.out,args.smoke)
