"""Independent direct state/channel checks for the noisy and envelope experiments."""
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import eigh

from modular_otoc.markov_static import QuantumEntropies, reduced_density
from modular_otoc.noisy_chain import circuit_vector,local_noise,noisy_state
from modular_otoc.quantum_flow import ising_hamiltonian,pauli,SpectralFlow,TransverseWick

CFG=json.loads((Path(__file__).resolve().parents[1]/'configs/markov_bound_noisy.json').read_text())


def trace_direct(rho,w,v,s):
    p,u=eigh(rho)
    def power(z):return (u*p**z)@u.conj().T
    w_time=power(1j*s)@w@power(-1j*s)
    r=power(.25)
    O=np.trace(np.linalg.matrix_power(r@w_time@r@v,2))
    comm=w_time@v-v@w_time
    C=np.trace(rho@comm.conj().T@comm)/2
    return O,C


@pytest.mark.parametrize("noise",[.15,.35,.65])
def test_noisy_state_kraus_and_spectrum(noise):
    L=4
    psi=circuit_vector(L,CFG);rho=np.outer(psi,psi.conj())
    for i in range(L):
        reference=(1-3*noise/4)*rho
        for letter in "XYZ":
            op=pauli(L,i,letter)
            reference+=noise/4*(op@rho@op)
        np.testing.assert_allclose(local_noise(rho,i,noise),reference,atol=5e-16)
        rho=reference
    p,U=eigh(rho)
    assert p.min()>=(noise/2)**L-1e-15
    assert np.ptp(np.log(p)+np.log(p[::-1]))>1e-3
    np.testing.assert_allclose(noisy_state(L,noise,CFG),rho,atol=4e-16)
    W,V=pauli(L,3,'Y'),pauli(L,0,'X')
    pair=SpectralFlow(p,U).pair(W,V)
    for s in [-.3,0,.45]:
        o,c=trace_direct(rho,W,V,s)
        r=pair.at(s)
        np.testing.assert_allclose([r['raw']+1j*r['raw_imag'],r['C']],[o,c],atol=1e-13)


def test_disconnected_sites_have_disjoint_backwards_lightcones():
    rho=noisy_state(7,.35,CFG)
    ac=reduced_density(rho,[0,6])
    expected=np.kron(reduced_density(rho,[6]),reduced_density(rho,[0]))
    np.testing.assert_allclose(ac,expected,atol=8e-16)


@pytest.mark.parametrize("with_ancilla",[False,True])
def test_classical_connected_envelope_from_full_trace(with_ancilla):
    L=3;beta=.7;q=.15;states=np.arange(1<<L)
    z=1-2*((states[:,None]>>np.arange(L))&1)
    p=np.exp(beta*np.sum(z[:,1:]*z[:,:-1],axis=1));p/=p.sum()
    up=np.diag((1+z[:,0])/2);dn=np.diag((1-z[:,2])/2)
    if with_ancilla:
        anc=np.array([np.prod([q if bit else 1-q for bit in ((i>>np.arange(L))&1)]) for i in states])
        eye=np.eye(len(p));W=np.kron(up,pauli(L,0,'X'))+np.kron(eye-up,pauli(L,0,'Z'))
        V=np.kron(dn,pauli(L,2,'X'))+np.kron(eye-dn,pauli(L,2,'Z'))
        p=np.kron(p,anc);d=1-2*np.sqrt(q*(1-q))
    else:W,V=up,dn;d=1.
    pair=SpectralFlow(p,np.eye(len(p))).pair(W,V)
    for s in [0,.35,2.]:
        val=pair.at(s)
        np.testing.assert_allclose(pair.a_w*pair.a_v-val['raw'],d*d*np.tanh(beta)**2/4,atol=1e-14)
        assert val['C']<1e-26


def test_two_layer_noncommuting_gibbs_factorization():
    L=3;beta=.2;bc=1.;x=2
    E,U=eigh(ising_hamiltonian(L,1.05,0.));p=np.exp(-beta*E);p/=p.sum()
    q=np.arange(1<<L);z=1-2*((q[:,None]>>np.arange(L))&1)
    pc=np.exp(bc*(z[:,:-1]*z[:,1:]).sum(axis=1));pc/=pc.sum()
    P=np.diag((1+z[:,0])/2);Q=np.diag((1-z[:,2])/2)
    W=np.kron(Q,pauli(L,2,'X'));V=np.kron(P,pauli(L,0,'X'))
    rho=np.kron(np.diag(pc),(U*p)@U.conj().T)
    w=TransverseWick(L)
    for s in [0,1,4]:
        raw,comm=trace_direct(rho,W,V,s)
        v=w.traces(beta,beta*s,2,0)
        both=(1-np.tanh(bc)**x)/4
        np.testing.assert_allclose([raw,comm],[both*v['raw'],both*v['C']],atol=2e-14)


@pytest.mark.parametrize('beta',[.4,1,2])
def test_classical_chain_markov_property(beta):
    L=6;n=np.arange(1<<L);z=1-2*((n[:,None]>>np.arange(L))&1)
    p=np.exp(beta*(z[:,:-1]*z[:,1:]).sum(axis=1));p/=p.sum()
    ent=QuantumEntropies(np.diag(p))
    for width,b in itertools.product([1,2],[1,2]):
        a=tuple(range(width));B=tuple(range(width,width+b));c=(width+b,)
        I=ent.entropy(a+B)+ent.entropy(B+c)-ent.entropy(B)-ent.entropy(a+B+c)
        assert abs(I)<3e-15
