import numpy as np
import pytest

from modular_otoc.probabilities import marginal, probabilities
from modular_otoc.statics import (information, nn_log_cmi, nn_log_root, physical_means,
                                  swssb, two_site_from_moments)


@pytest.mark.parametrize('p',[0.,.003,.20,.487,.50])
def test_nn_whole_chain_information_and_fidelity(p):
    L=7
    P=probabilities(L,p,None)
    physical=marginal(P,L,range(L))
    for b in range(1,L-1):
        a=(L-b)//2
        d=information(physical,a,b,L-a-b)
        assert abs(d['mi']) < 3e-28
        assert abs(d['mi_entropy']) < 5e-14
        np.testing.assert_allclose(d['cmi'],np.exp(nn_log_cmi(b,p)),atol=2e-14)
        np.testing.assert_allclose(d['cmi'],d['cmi_entropy'],atol=2e-14)
    for r in range(1,L):
        f,r2=swssb(P,0,r)
        np.testing.assert_allclose(f,(2*np.sqrt(p*(1-p)))**r,atol=1e-14)
        np.testing.assert_allclose(r2,(2*p*(1-p)/((1-p)**2+p**2))**r,atol=1e-14)


@pytest.mark.parametrize('alpha',[None,1.25,1.75,3.0])
@pytest.mark.parametrize('p',[.02,.30,.499,.5])
def test_interior_and_two_site(p,alpha):
    L=9
    P=probabilities(L,p,alpha)
    m=physical_means(L,p,alpha)
    for i,j in [(1,3),(1,5),(3,6)]:
        joint=marginal(P,L,[i,j]).reshape(2,2)
        calculated=joint[0,0]+joint[1,1]-joint[1,0]-joint[0,1]
        edge=p/(j-i)**alpha if alpha is not None else 0.
        cov,mi=(0.,0.) if p==.5 else two_site_from_moments(m[i],m[j],edge)
        np.testing.assert_allclose(calculated-m[i]*m[j],cov,atol=1e-14)
        info=information(marginal(P,L,range(i,j+1)),1,j-i-1,1)
        np.testing.assert_allclose(info['mi'],mi,atol=2e-14)
        np.testing.assert_allclose(info['cmi'],info['cmi_entropy'],atol=2e-14)
        if p==.5:
            assert info['cmi']<1e-28


def test_large_buffer_and_log_stability():
    p=.2
    y0,y1=nn_log_cmi(10000,p),nn_log_cmi(20000,p)
    np.testing.assert_allclose((y1-y0+np.log(2)/2)/10000,nn_log_root(p),rtol=1e-6)
    assert np.isfinite(nn_log_cmi(200000,.02))


@pytest.mark.parametrize('p',[.02,.27,.49,.5])
def test_nn_two_boundary_entropy_difference(p):
    # Every interval below has a physical spin on both sides after tracing.
    for L,a,b,c in [(9,2,1,2),(10,2,3,2),(9,1,4,2)]:
        P=probabilities(L,p,None)
        start=(L-a-b-c)//2
        d=information(marginal(P,L,range(start,start+a+b+c)),a,b,c)
        def ambiguity(n):
            return np.exp(nn_log_cmi(n,p))
        exact=ambiguity(b)+ambiguity(a+b+c)-ambiguity(a+b)-ambiguity(b+c)
        assert abs(d['cmi']-exact)<5e-14
        assert d['mi']<1e-27
