"""Independent spin-basis references for both thermal time limits and Pauli signs."""
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from markov_ratio_dynamic import Pair, batches, infinite_measure, ticks
from modular_otoc.quantum_flow import ising_hamiltonian, pauli, real_pauli_in_basis


@pytest.mark.parametrize('probe',['XX','ZZ','YY','XZ','ZX','YZ'])
def test_ratio_traces_against_spin_basis(probe):
    L=4; iw=3;iv=1
    H=ising_hamiltonian(L);e,u=np.linalg.eigh(H)
    W,V=pauli(L,iw,probe[0]),pauli(L,iv,probe[1])
    w,v=real_pauli_in_basis(u,iw,probe[0]),real_pauli_in_basis(u,iv,probe[1])
    betas=[1.e-6,.2,1.5]
    pair=Pair(e,w,v,probe,betas)
    for t,cinf in zip([0.,.04,.9,-.6],infinite_measure(e,w,u,iv,probe[1],[0.,.04,.9,-.6])):
        evolution=expm(-1j*t*H)
        wt=evolution@W@evolution.conj().T
        comm=wt@V-V@wt
        norm=comm.conj().T@comm
        np.testing.assert_allclose(cinf,np.trace(norm).real/(2*len(H)),atol=2e-14)
        for b,raw,im,c in pair.traces(t,betas):
            thermal=expm(-b*H);Z=np.trace(thermal)
            quarter=expm(-.25*b*H)/Z**.25
            expected=np.trace(np.linalg.matrix_power(quarter@wt@quarter@V,2))
            np.testing.assert_allclose(raw+1j*im,expected,atol=8e-14)
            np.testing.assert_allclose(c,np.trace(thermal@norm).real/(2*Z),atol=3e-14)
            aw,av=pair.affinities[b]
            for op,a in [(W,aw),(V,av)]:
                half=quarter@quarter
                np.testing.assert_allclose(a,np.trace(half@op@half@op),atol=6e-14)


def test_distinct_clock_coordinates():
    cfg={'physical_grids':{'grid':[[0,1,.25]]},'modular_grids':{'grid':[[0,1,.25]]}}
    spec={'betas':'all','physical':'grid','modular':'grid'}
    _,tasks=batches(spec,cfg,[.001,.25,1])
    assert ('physical',1000.) in tasks[1.][.001]
    assert ('modular',1.) in tasks[.001][.001]
    assert tasks[.25][1]==[('physical',.25),('modular',.25)]
    assert len(ticks([[0,1,.25],[1,2,.5]]))==7


@pytest.mark.parametrize('species',['X','Z'])
def test_sampled_basis_columns_controlled_by_dense_vectors(species):
    from markov_ratio_infinite_size import sample_bank
    L=4;origin=1;targets=[0,2,3]
    H=ising_hamiltonian(L);h=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
    if species=='X':
        u=h
        for _ in range(1,L):u=np.kron(u,h)
        H=u@H@u.T
    ids=np.array([0,1,5,8,13])
    W=pauli(L,origin,'Z')
    for t,vals,norms,err,degree in sample_bank(L,species,origin,targets,[0.,.6,2.],ids,2e-14):
        U=expm(-1j*t*H);basis=U@W@U.conj().T
        for v,actual in zip(targets,vals):
            full=np.arange(1<<L)
            ref=[2*np.sum(abs(basis[((full^k)&(1<<v))!=0,k])**2) for k in ids]
            np.testing.assert_allclose(actual,ref,atol=3e-14)
        np.testing.assert_allclose(norms,1.,atol=3e-14)
        assert err<=2e-14


def test_full_projected_thermal_grid_matches_energy_basis(tmp_path):
    import csv
    import gzip
    from markov_ratio_dynamic import setup, stream, COLS, write_one
    from markov_ratio_projected import run_projected
    L=5; betas=[1e-6,.7,2.]
    e,u=np.linalg.eigh(ising_hamiltonian(L))
    config={'physical_grids':{'test':[[0,1.5,.5]]},'modular_grids':{'normal':[[0,1,.5]],'none':[]}}
    finite=dict(L=L,probe=['XX','ZZ'],x=[1,2],betas=betas,physical='test',modular='none')
    infinity=dict(L=L,probe=['XX','ZZ'],x=[1,2],physical='test')
    jobs=[]
    for kind,spec in [('finite',finite),('infinity',infinity)]:
        for p in spec['probe']:
            for x in spec['x']:
                jobs.append((tmp_path/f'{kind}-{p}-{x}.gz',kind,spec,p,x))
    run_projected(tmp_path,jobs,e,u,config,betas,(batches,setup,ticks,stream,COLS))
    for path,kind,spec,p,x in jobs:
        other=path.with_suffix('.reference.gz')
        write_one(other,e,u,spec,config,betas,p,x,kind)
        with gzip.open(path,'rt') as f,gzip.open(other,'rt') as g:
            rows=list(csv.DictReader(f,fieldnames=COLS));ref=list(csv.DictReader(g,fieldnames=COLS))
        assert len(rows)==len(ref)
        for a,b in zip(rows,ref):
            assert (a['x'],a['s'],a['grid'])==(b['x'],b['s'],b['grid'])
            for k in ['G_F','G_delta','D','C','base','a_w','a_v','raw']:
                np.testing.assert_allclose(float(a[k]),float(b[k]),atol=1e-13)
