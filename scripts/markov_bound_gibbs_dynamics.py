"""Full Gibbs energy-basis dynamics and the independent Majorana large-chain control."""
import argparse
import csv
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from modular_otoc.quantum_flow import (ThermalPauliPair, TransverseWick,
    ising_hamiltonian, real_pauli_in_basis)

COLUMNS = ('model param L probe placement generator x b s t_phys raw base a_w a_v F_conn '
           'G_F G_delta D C floor raw_imag F_conn0 w_site v_site beta gx gz method').split()


def package(values, base, beta, t, floor, meta):
    raw,aw,av = values['raw'],values['a_w'],values['a_v']
    connected,loss = raw-aw*av,base-raw
    return dict(**meta,param=f'beta={beta:g}',beta=beta,
                s=t/beta if beta else t,t_phys=t if beta else 0.,
                raw=raw,base=base,a_w=aw,a_v=av,F_conn=connected,G_F=-connected,
                G_delta=loss,D=loss/base if base>floor else float('nan'),C=values['C'],
                floor=floor,raw_imag=values['raw_imag'],F_conn0=base-aw*av)


def setup(L, x, spec, placement, model, method, gx):
    left = 0 if placement=='pinned' else (L-1-x)//2
    return dict(model=model, L=L,probe=spec,placement=placement,generator='global',
                x=x,b=x-1,w_site=left+x,v_site=left,gx=gx,
                gz=.5 if model=='tilted' else 0., method=method)


def grid(clock, config):
    a = config['times'][clock]
    return a if isinstance(a,list) else np.arange(0,a['stop']+a['step']/2,a['step'])


def temperatures(block, cfg):
    return cfg['full_betas'] if block['betas']=='full' else block['betas']


def dense_rows(blocks, cfg, writer):
    count=0
    previous=None
    for block in blocks:
        L,model=block['L'],block['model']
        if (L,model)!=previous:
            e,u=np.linalg.eigh(ising_hamiltonian(L,cfg['gx'],.5 if model=='tilted' else 0.))
            previous=L,model
        beta=temperatures(block,cfg)
        time_grid=grid(block['clock'],cfg)
        for probe in block['probes']:
            for x in block['x']:
                meta=setup(L,x,probe,block.get('placement','center'),model,'energy_basis',cfg['gx'])
                w=real_pauli_in_basis(u,meta['w_site'],probe[0])
                v=real_pauli_in_basis(u,meta['v_site'],probe[1])
                pair=ThermalPauliPair(e,w,v,probe[0],probe[1],beta)
                for k,t in enumerate(time_grid):
                    vals=pair.at_physical_time(t)
                    if k==0:
                        baseline=[a['raw'] for a in vals]
                    for b,base,obs in zip(beta,baseline,vals):
                        writer.writerow(package(obs,base,b,t,64*np.finfo(float).eps*len(e),meta))
                        count+=1
                del pair,w,v
        print(f"Dense {model} L={L} {block['probes']} {block.get('placement','center')}, cumulative rows {count}",flush=True)
    return count


def wick_rows(blocks,cfg,writer):
    count=0
    for block in blocks:
        for L in block['sizes']:
            system=TransverseWick(L,cfg['gx'])
            times=grid(block['clock'],cfg)
            for x in range(1,min(block['max_x'],L-3)+1):
                meta=setup(L,x,'XX',block.get('placement','center'),'integrable','majorana_wick',cfg['gx'])
                for b in temperatures(block,cfg):
                    for k,t in enumerate(times):
                        obs=system.traces(b,t,meta['w_site'],meta['v_site'])
                        if k==0:
                            base=obs['raw']
                        writer.writerow(package(obs,base,b,t,64*np.finfo(float).eps*2*L,meta))
                        count+=1
            print(f"Wick L={L} {block.get('placement','center')}, cumulative rows {count}",flush=True)
    return count


def frozen_rows(cfg,writer):
    for L in [8,10]:
        for x in range(1,L-2):
            meta=setup(L,x,'XX','center','tilted','exact_identity',cfg['gx'])
            obs=dict(raw=1.,C=0.,a_w=1.,a_v=1.,raw_imag=0.)
            for s in cfg['times']['standard']:
                writer.writerow(package(obs,1.,0.,s,1e-15,meta))


def run(out, smoke, mode):
    cfg=json.loads((ROOT/'configs/markov_bound_gibbs_dynamics.json').read_text())
    blocks=cfg['smoke'] if smoke else cfg
    dat=out/'data'; logs=out/'logs'
    dat.mkdir(exist_ok=True,parents=True); logs.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    if mode=='all': stages=['wick','dense']
    else: stages=[mode]
    for stage in stages:
        path=dat/f'_gibbs_{stage}.tmp'
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=COLUMNS,lineterminator='\n')
            writer.writeheader()
            if stage=='wick':
                count=wick_rows(blocks['wick'],cfg,writer)
            else:
                count=dense_rows(blocks['dense'],cfg,writer)
                frozen_rows(cfg,writer)
        print(f"{stage} measured {count} finite-temperature rows",flush=True)
    if all((dat/f'_gibbs_{s}.tmp').exists() for s in ['wick','dense']):
        with (dat/'dynamic_gibbs.csv').open('w') as f:
            for stage in ['dense','wick']:
                with (dat/f'_gibbs_{stage}.tmp').open() as src:
                    if stage=='wick': next(src)
                    for line in src: f.write(line)
        for stage in ['wick','dense']: (dat/f'_gibbs_{stage}.tmp').unlink()
    meta=dict(elapsed_s=time.perf_counter()-start,mode=mode,python=platform.python_version(),
              numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
              peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024))
    (logs/f'gibbs_dynamic_{mode}.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results/markov_bound')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--mode',choices=['dense','wick','all'],default='all')
    args=parser.parse_args()
    run(args.out,args.smoke,args.mode)
