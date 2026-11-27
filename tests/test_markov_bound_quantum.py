"""Independent small-chain quantum modular traces and the thermal Wick benchmark."""
import numpy as np
import pytest
from scipy.linalg import expm

from modular_otoc.quantum_flow import (SpectralFlow, ThermalPauliPair, TransverseWick,
    gibbs_probabilities, ising_hamiltonian, pauli, real_pauli_in_basis)


def direct(L, H, beta, t, w, v):
    rho = expm(-beta*H)
    partition = np.trace(rho)
    rho /= partition
    quarter = expm(-.25*beta*H)/partition**.25
    half = quarter@quarter
    u = expm(-1j*t*H)
    wt = u@w@u.conj().T
    m = quarter@wt@quarter@v
    comm = wt@v-v@wt
    return (np.trace(m@m), np.trace(rho@comm.conj().T@comm)/2,
            np.trace(half@w@half@w), np.trace(half@v@half@v))


def test_hamiltonian_convention():
    x = np.array([[0.,1.],[1.,0.]])
    z = np.diag([1.,-1.]); eye=np.eye(2)
    for field in [0,.5]:
        expected = np.kron(z,z)+1.05*(np.kron(x,eye)+np.kron(eye,x))+field*(np.kron(z,eye)+np.kron(eye,z))
        np.testing.assert_allclose(ising_hamiltonian(2,gz=field),expected)


@pytest.mark.parametrize('names',['XX','XY','YZ','ZZ','YY'])
@pytest.mark.parametrize('s',[-.76,0.,.86])
def test_dense_energy_flow(names, s):
    L, beta=4,.72
    H=ising_hamiltonian(L)
    e,u=np.linalg.eigh(H)
    w,v=pauli(L,3,names[0]),pauli(L,0,names[1])
    p=SpectralFlow(gibbs_probabilities(e,beta),u).pair(w,v)
    result=p.at(s)
    expected=direct(L,H,beta,beta*s,w,v)
    np.testing.assert_allclose([result['raw']+1j*result['raw_imag'], result['C'],p.a_w,p.a_v],
                               expected,atol=7e-14)
    real=ThermalPauliPair(e,real_pauli_in_basis(u,3,names[0]),real_pauli_in_basis(u,0,names[1]),
                           *names,[.15,beta]).at_physical_time(beta*s)[1]
    np.testing.assert_allclose([real['raw']+1j*real['raw_imag'], real['C'],real['a_w'],real['a_v']],
                               expected,atol=7e-14)


@pytest.mark.parametrize('L',[3,4,5,7])
@pytest.mark.parametrize('beta',[.1,.7,2.])
def test_pfaffian_against_direct_spin_trace(L,beta):
    j = 1 if L>3 else 0
    for t in [-.81,1.29]:
        H=ising_hamiltonian(L,gz=0)
        expected=direct(L,H,beta,t,pauli(L,L-1,'X'),pauli(L,j,'X'))
        val=TransverseWick(L).traces(beta,t,L-1,j)
        np.testing.assert_allclose([val['raw']+1j*val['raw_imag'],val['C'], val['a_w'], val['a_v']],
                                   expected,atol=2e-13)


def test_noncommuting_complex_state_time_sign():
    rng=np.random.default_rng(2731)
    a=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4))
    rho=a@a.conj().T+np.eye(4);rho/=np.trace(rho)
    p,u=np.linalg.eigh(rho)
    w,v=pauli(2,1,'Y'),pauli(2,0,'X')
    pair=SpectralFlow(p,u).pair(w,v)
    vals=[]
    for s in [-.8,.8]:
        val=pair.at(s)
        K=(u*(-np.log(p)))@u.conj().T
        expected=direct(2,K,1,s,w,v)
        np.testing.assert_allclose([val['raw']+1j*val['raw_imag'],val['C']],expected[:2],atol=2e-14)
        vals.append(val['raw'])
    assert abs(vals[0]-vals[1])>1e-4


def test_frozen_product_with_nontrivial_paulis():
    p=np.ones(16)/16
    state=SpectralFlow(p,np.eye(16))
    pair=state.pair(pauli(4,2,'Y'),pauli(4,0,'Z'))
    assert pair.at(19.)=={'raw':1.,'C':0.,'raw_imag':0.}


def test_infinite_wick_matches_center_of_large_open_chain():
    from modular_otoc.quantum_flow import BulkTransverseWick
    model=TransverseWick(96)
    bulk=BulkTransverseWick(1024)
    x=np.array([1,2,6,8,13])
    for beta,t in [(0.2,.73),(.7,4.),(1.5,2.4)]:
        raw, comm, a=bulk.traces(beta,t,x)
        expected=[]
        for d in x:
            left=(95-d)//2
            out=model.traces(beta,t,left+d,left)
            expected.append([out['raw'],out['C'],out['a_w']])
        np.testing.assert_allclose(np.array([raw,comm,a]).T,expected,atol=8e-14)


@pytest.mark.parametrize('names',['XX','YY','ZZ','ZX','YZ'])
def test_leading_tilted_spatial_commutator_order(names):
    L=5
    H=ising_hamiltonian(L,gz=.5)
    for x in [1,2,3]:
        v=pauli(L,0,names[1])
        op=pauli(L,x,names[0])
        n=2*x-1+int(names[0]=='Z')+int(names[1]=='Z')
        for _ in range(n):
            np.testing.assert_allclose(op@v-v@op,0.,atol=1e-11)
            op=H@op-op@H
        comm=op@v-v@op
        squared=comm.conj().T@comm
        expected=4.**(n+1)*1.05**(2*(n-x))
        np.testing.assert_allclose(squared/expected,np.eye(2**L),rtol=4e-13,atol=4e-13)


def test_first_crossing_curvature_certificate():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'scripts/markov_bound_gibbs_contours.py'
    spec=importlib.util.spec_from_file_location('gibbs_contours',path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # This time grid misses the whole first lobe. The bounded-chord search must detect it.
    lo,hi,status=mod.earliest(lambda t: np.sin(t)**2,.2,[0.,np.pi,2*np.pi],2.,1e-4,1e-14)
    assert status=='certified_bracket'
    assert lo<=np.arcsin(np.sqrt(.2))<=hi
    assert mod.earliest(lambda t:.01,.1,[0.,1.],0.,1e-4,1e-14)==(None,None,'censored_through_horizon')
