"""Local bounded projectors dressed with spreading Pauli operators on an independent Gibbs layer."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from modular_otoc.bound_io import compressed_text
from modular_otoc.quantum_flow import TransverseWick
from markov_bound_diagonal import COLS,geometry,meta,number,save


def run(out,smoke):
    cfg=json.loads((ROOT/'configs/markov_bound_envelope.json').read_text())
    beta,g=cfg['quantum_beta'],cfg['gx']
    rate=4*np.arcsinh(np.pi/(2*beta*(1+abs(g))))
    rows=[]
    for L in ([8] if smoke else cfg['sizes']):
        free=TransverseWick(L,g)
        for x in cfg['distances']:
            if x>L-3:continue
            i,_,j,_=geometry(L,0,x,'center')
            base=free.traces(beta,0.,j,i)['raw']
            times=cfg['modular_times'] if smoke else np.unique(np.r_[np.arange(0,30.01,.5),cfg['modular_times']])
            for s in times:
                val=free.traces(beta,beta*s,j,i)
                raw=val['raw']
                gf_q=val['a_w']*val['a_v']-raw
                for classical in cfg['classical_beta_J']:
                    corr=np.tanh(classical)**x
                    opposite=(1-corr)/4
                    gf=(gf_q+corr*raw)/4
                    rows.append(dict(model='ising_times_transverse',L=L,x=x,b=x-1,v=i,w=j,beta=beta,
                                classical_beta_J=classical,generator='global',s=s,t_phys=beta*s,
                                G_F_free=gf_q,raw_free=raw,base_free=base,C_free=val['C'],
                                raw=opposite*raw,base=opposite*base,a_w=val['a_w']/2,a_v=val['a_v']/2,
                                F_conn=-gf,G_F=gf,G_delta=opposite*(base-raw),D=(base-raw)/base,
                                C=opposite*val['C'],raw_imag=opposite*val['raw_imag'],
                                purely_classical_term=corr*raw/4,xi_M_unif_upper=1/rate,
                                xi_static=-1/np.log(np.tanh(classical)),
                                log_prefactor_for_lambda1=np.log(abs(gf))+rate*x-s if gf else -np.inf))
    data=out/'data';data.mkdir(exist_ok=True,parents=True)
    save([r for r in rows if r['s'] in cfg['modular_times']],data/'envelope_gibbs.csv')
    with compressed_text(data/'dynamic_stack.csv.gz') as handle:
        writer=csv.DictWriter(handle,COLS,lineterminator='\n')
        writer.writeheader()
        for z in rows:
            cfg_label=f"beta={beta:g};classical={z['classical_beta_J']:g}"
            entry=meta('stacked_Gibbs',cfg_label,z['L'],'projector_X','center','global',z['x'],
                       (z['v'],z['v'],z['w'],z['w']))
            entry.update({k:z[k] for k in ('s','t_phys','raw','base','a_w','a_v','F_conn','G_F','G_delta','D','C','raw_imag')})
            entry.update(floor=6e-13,chi='',chi_reg='')
            writer.writerow({k:number(v) for k,v in entry.items()})


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=ROOT/'results/markov_bound')
    ap.add_argument('--smoke',action='store_true');args=ap.parse_args();run(args.out,args.smoke)
