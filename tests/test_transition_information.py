import numpy as np
import pytest
from modular_otoc.probabilities import probabilities
from modular_otoc.transition_information import affinity, ising_overlap, orbit_constraint


@pytest.mark.parametrize("alpha", [None, 1.25, 1.75, 2., 2.5])
@pytest.mark.parametrize("p", [.015,.2,.48,.5])
def test_auxiliary_ising_is_purity_overlap(alpha, p):
    L=8
    prob=probabilities(L,p,alpha)
    ids=np.arange(prob.size)
    for i,j in [(0,7),(2,5)]:
        mask=(1<<j)-(1<<i)
        ref=(prob @ prob[ids^mask])/(prob @ prob)
        assert abs(ising_overlap(L,p,alpha,[i,j])-ref) < 7e-15


@pytest.mark.parametrize("masks", [(0,0),(0,9),(5,5),(3,6),(24,7)])
def test_four_corner_affinity_constraints(masks):
    A,B=masks
    p=probabilities(7,.082,1.75)
    v=orbit_constraint(p,A,B)
    lower=min(affinity(p,A),affinity(p,B),v["affinity_ab"])
    base=v["baseline"]
    assert base<=lower+1e-14
    assert abs(v["imaginary_time"]-v["affinity_ab"])<3e-15
    upper=16*np.arccosh(max(v['affinity_ab']/base,1))**2
    assert v["chi_reg"]<=upper+1e-12


def test_unnormalized_curvature_bound_without_a_probability_floor():
    from modular_otoc.transition_information import quotient_information
    from modular_otoc.dynamics import PairSpectrum
    for p in [.012,.082,.2,.48]:
        prob=probabilities(9,p,1.75)
        for A,B in [(1,2),(7,12),(37,90),(127,62),(6,25)]:
            spec=PairSpectrum.from_probabilities(prob,A,B)
            I=quotient_information(prob,A,B)
            gap=affinity(prob,A^B)-spec.baseline
            assert spec.baseline*spec.chi_reg <= 32*gap+4e-13
            assert gap<=2*(I/8)**.25+4e-13
