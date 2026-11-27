"""Physical-marginal, Gaussian-channel and exact spatial-rate checks."""
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.linalg import eigh

from modular_otoc.quantum_flow import gibbs_probabilities, ising_hamiltonian
from modular_otoc.markov_static import QuantumEntropies, quantum_partitions, reduced_density
from modular_otoc.markov_gaussian import covariance, exact_markov_rate, gaussian_cmi, spin_pair_density

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from markov_bound_static_analysis import design_fit


def test_partial_trace_disconnected_complex():
    rng=np.random.default_rng(781)
    a=rng.normal(size=(16,16))+1j*rng.normal(size=(16,16))
    rho=a@a.conj().T;rho/=rho.trace()
    out=np.zeros((4,4),complex)
    for i in range(16):
        for j in range(16):
            if (i ^ j) & 6==0:
                u=(i&1)+2*(i>>3); v=(j&1)+2*(j>>3)
                out[u,v]+=rho[i,j]
    np.testing.assert_allclose(reduced_density(rho,[0,3]),out,rtol=0,atol=3e-16)
    for row in quantum_partitions(QuantumEntropies(rho)):
        assert row["CMI"]>=-row["floor"]


@pytest.mark.parametrize("beta",[.1,1.,2.])
def test_majorana_matches_spin_entropy_and_disconnected_mi(beta):
    L=6
    e,U=eigh(ising_hamiltonian(L,1.05,0))
    rho=(U*gibbs_probabilities(e,beta))@U.T
    M=covariance(L,beta)
    for row in quantum_partitions(QuantumEntropies(rho)):
        found=gaussian_cmi(M,*[row[k] for k in ["left","a","b","c"]],64)
        np.testing.assert_allclose(found,row["CMI"],rtol=1e-9,atol=1e-13)
    for i,j in [(0,5),(1,3),(2,3)]:
        np.testing.assert_allclose(spin_pair_density(M,i,j),reduced_density(rho,[i,j]),atol=3e-14)


@pytest.mark.parametrize("g,beta",[(1,.2),(1.05,.4),(1.05,2.),(1.4,1.)])
def test_spatial_rate_and_first_pole_with_arbitrary_padding(g,beta):
    L=44;d=np.pi/(2*beta)
    k=exact_markov_rate(beta,g)
    if g==1:
        np.testing.assert_allclose(k,4*np.arcsinh(d/2))
    D=[1.,d*d+g*g]
    for i in range(2,L+1):
        D.append((d*d+g*g+1)*D[-1]-g*g*D[-2])
    T=np.diag(np.resize([g,1.],2*L-1),1)
    T+=T.T
    resolvent=np.linalg.inv(1j*d*np.eye(2*L)-T)
    M=covariance(L,beta,g)
    for i,j in [(0,L-1),(0,10),(1,12),(8,24),(L-8,L-2)]:
        first=g**(j-i+1)*D[i]*D[L-j-1]/D[L]
        np.testing.assert_allclose(abs(resolvent[2*i,2*j+1]),first,rtol=2e-13,atol=0)
        assert abs(M[2*i,2*j+1])>=(2/beta)*first*(1-3e-13)
    b=28
    # Independent positive Schur evaluation approaches the rate from finite b.
    values=[gaussian_cmi(M,(L-width-2)//2,1,width,1,80) for width in [b-1,b]]
    np.testing.assert_allclose(np.log(values[0]/values[1]),k,atol=.035,rtol=0)


def test_invalid_theorem_range():
    with pytest.raises(ValueError):exact_markov_rate(12.,1.05)


def test_tail_model_calibration():
    rng=np.random.default_rng(179)
    b=np.arange(4.,14.)
    y=np.log(.3)-b/1.7-.5*np.log(b)+rng.normal(0,1e-5,len(b))
    fn, (rate,power,_)=design_fit(b[:-2],y[:-2],"exp_times_power")
    np.testing.assert_allclose([rate,power],[1/1.7,.5],rtol=2e-4)
    np.testing.assert_allclose(fn(b[-2:]),y[-2:],atol=1e-4)
