"""Direct energy-basis anchor records to cross-check the projected calculation."""
import argparse
import csv
from pathlib import Path

import numpy as np

from markov_ratio_dynamic import Pair, setup
from modular_otoc.quantum_flow import ising_hamiltonian, real_pauli_in_basis

ROOT=Path(__file__).resolve().parents[1]


def run(out,smoke=False):
    L=6 if smoke else 12
    e,u=np.linalg.eigh(ising_hamiltonian(L))
    probes=[('XX',4),('ZZ',4 if smoke else 8)]
    betas=[.2,2.]
    rows=[]
    for probe,x in probes:
        m=setup(L,x,probe,'center','tilted','direct_anchor',1.05)
        w=real_pauli_in_basis(u,m['w_site'],probe[0])
        v=real_pauli_in_basis(u,m['v_site'],probe[1])
        pair=Pair(e,w,v,probe,betas)
        base={}
        for t in [0.,1.5]:
            for b,r,im,c in pair.traces(t,betas):
                if t==0:base[b]=r
                aw,av=pair.affinities[b]
                rows.append(dict(L=L,probe=probe,placement='center',x=x,beta=b,t_phys=t,raw=r,raw_imag=im,
                                 C=c,a_w=aw,a_v=av,G_F=aw*av-r,G_delta=base[b]-r,D=(base[b]-r)/base[b],
                                 base=base[b]))
    d=out/'data';d.mkdir(exist_ok=True,parents=True)
    with (d/'dynamic_ed_anchors.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
    print('Direct full-Hilbert-space benchmark records:',len(rows),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=ROOT/'results/markov_ratio')
    ap.add_argument('--smoke',action='store_true');a=ap.parse_args();run(a.out,a.smoke)
