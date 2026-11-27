"""Positive-temperature tilted Gibbs dynamics within a rigorous high-temperature CMI regime."""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np

from markov_bound_gibbs_dynamics import COLUMNS, package, setup
from modular_otoc.quantum_flow import ThermalPauliPair, ising_hamiltonian, real_pauli_in_basis

ROOT=Path(__file__).resolve().parents[1]


def run(out,smoke):
    cfg=json.loads((ROOT/'configs/markov_bound_ultrahot.json').read_text())
    grids=[dict(L=5,x=[1,2])] if smoke else cfg['grids']
    times=[0.,.25,1.] if smoke else cfg['physical_times']
    dest=out/'data';dest.mkdir(parents=True,exist_ok=True)
    log=out/'logs';log.mkdir(parents=True,exist_ok=True)
    beta=cfg['beta'];start=time.perf_counter()
    discrepancy=0.
    temporary=dest/'dynamic_ultrahot.tmp'
    with temporary.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=COLUMNS+['infinite_T_physical_C','infinite_T_physical_raw'],lineterminator='\n')
        writer.writeheader()
        for scan in grids:
            L=scan['L']
            e,u=np.linalg.eigh(ising_hamiltonian(L,cfg['gx'],cfg['gz']))
            for probe in cfg['probes']:
                for x in scan['x']:
                    meta=setup(L,x,probe,'center','tilted','energy_basis',cfg['gx'])
                    w=real_pauli_in_basis(u,meta['w_site'],probe[0])
                    v=real_pauli_in_basis(u,meta['v_site'],probe[1])
                    pair=ThermalPauliPair(e,w,v,*probe,[beta,0.])
                    for k,t in enumerate(times):
                        val,physical=pair.at_physical_time(t)
                        if k==0: base=val['raw']
                        row=package(val,base,beta,t,64*np.finfo(float).eps*len(u),meta)
                        row.update(infinite_T_physical_C=physical['C'],infinite_T_physical_raw=physical['raw'])
                        discrepancy=max(discrepancy,abs(physical['C']+physical['raw']-1))
                        writer.writerow(row)
            print('Ultrahot positive Gibbs calculation complete at L',L,flush=True)
    temporary.replace(dest/'dynamic_ultrahot.csv')
    (log/'gibbs_ultrahot.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,
       beta=beta,physical_infinite_T_trace_identity_error=discrepancy,
       numpy=np.__version__,python=platform.python_version()),indent=2)+'\n')


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--out',type=Path,default=ROOT/'results/markov_bound')
    arg.add_argument('--smoke',action='store_true')
    opts=arg.parse_args();run(opts.out,opts.smoke)
