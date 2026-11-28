"""A spin-basis evaluation independent of the integer path and Gaussian coefficient methods."""
from decimal import Decimal,localcontext
from fractions import Fraction
import numpy as np
import pytest
from modular_otoc.markov_static import reduced_density
from modular_otoc.markov_gaussian import covariance,gaussian_cmi
from modular_otoc.quantum_flow import ising_hamiltonian
from modular_otoc.ratio_static import (FixedRightMatrix,entropy,evaluate_marginal,
                                        leading_coefficient,local_marginal,reduced_moments)


def test_integer_moments_against_explicit_spin_matrix():
    L=5; width=3
    H=ising_hamiltonian(L,1.05,.5)
    gauge=np.array([(-1)**bin(i).count('1') for i in range(2**L)])
    T=np.rint(-20*H*gauge[:,None]*gauge[None,:]+(20*(L-1)+10*L)*np.eye(2**L)).astype(np.int64)
    moment=np.eye(2**L,dtype=np.int64)
    rows=reduced_moments(L,width,5)
    for row in rows:
        np.testing.assert_array_equal(row,reduced_density(moment,[1,2,3]))
        moment=moment@T


def test_fixed_point_product_signed_rounding():
    A=[[-2,4],[7,-8]];B=[[0,-1],[-7,4]]
    assert FixedRightMatrix(B,3).multiply(A)==((np.array(A)@B)//8).tolist()


def test_reference_decimal_thermal_subtraction():
    # Archived independent direct spin-matrix exponential, L=4, G1 b=2.
    from pathlib import Path
    import csv
    root=Path(__file__).resolve().parents[1]
    with (root/'results/markov_bound/data/static_precision.csv').open() as f:
        old=next(Decimal(r['cmi_reference']) for r in csv.DictReader(f)
                 if r['model']=='tilted' and r['geometry']=='G1' and int(r['L'])==4)
    with localcontext() as ctx:
        ctx.prec=62
        rho=evaluate_marginal(reduced_moments(4,4,57),4,.05,57,53)
        spans=[[0,1,2],[1,2,3],[1,2],[0,1,2,3]]
        ent=[entropy(local_marginal(rho,s),51) for s in spans]
        val=ent[0]+ent[1]-ent[2]-ent[3]
        assert abs(val/old-1)<Decimal('1e-25')


def test_exact_leading_coefficient_and_transverse_validation():
    assert leading_coefficient(1)==Fraction(49,1000)
    beta=.001
    M=covariance(16,beta)
    for w in (1,2):
        for b in (1,2,3,4,5):
            v=gaussian_cmi(M,(16-2*w-b)//2,w,b,w,80)
            assert v/(float(leading_coefficient(b))*beta**(4*b+2))==pytest.approx(1,rel=4e-5)


def test_blocked_and_reflection_reduced_entropy_against_direct_series():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from markov_ratio_static_long import block_entropy, reflection_blocks
    with localcontext() as ctx:
        ctx.prec=65
        rho=evaluate_marginal(reduced_moments(4,2,38),4,.002,38,58)
        assert sorted(len(b) for b in reflection_blocks(rho))==[1,3]
        assert abs(block_entropy(rho,51)-entropy(rho,51))<Decimal('1e-49')
        # Record an asymmetric case as a check of the full-block fallback.
        rho[0,1]+=Decimal('1e-20');rho[1,0]=rho[0,1]
        assert len(reflection_blocks(rho))==1
        assert abs(block_entropy(rho,51)-entropy(rho,51))<Decimal('1e-49')


@pytest.mark.parametrize("which",["buffer_field","bond"])
def test_essential_path_couplings_make_exact_markov_cuts(which):
    from scipy.linalg import expm
    from modular_otoc.markov_static import QuantumEntropies
    L=6
    H=ising_hamiltonian(L,1.05,.5)
    def cmi(H):
        mat=expm(-.7*H);state=QuantumEntropies(mat/np.trace(mat))
        return state.entropy((1,2,3))+state.entropy((2,3,4))-state.entropy((2,3))-state.entropy((1,2,3,4))
    assert cmi(H)>1e-7
    if which=="buffer_field":
        for i in range(2**L):H[i,i^(1<<2)]-=1.05
    else:
        for i in range(2**L):H[i,i]-=(1-2*((i>>2)&1))*(1-2*((i>>3)&1))
    assert abs(cmi(H))<3e-14
