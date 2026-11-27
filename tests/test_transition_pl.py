import numpy as np
import pytest

from modular_otoc.dynamics import PairSpectrum, orbit_representatives
from modular_otoc.probabilities import probabilities
from modular_otoc.string_probes import diagnostics, geometries, product_fields, product_phase


@pytest.mark.parametrize("masks",[(0,0),(0,5),(7,0),(5,5),(13,6),(9,6)])
def test_degenerate_orbits_against_corner_sum(masks):
    p=probabilities(6,.13,1.75)
    q=np.arange(p.size)
    a,b=masks
    sp=PairSpectrum.from_probabilities(p,a,b)
    delta=np.log(p[q^a])+np.log(p[q^b])-np.log(p)-np.log(p[q^a^b])
    w=(p*p[q^a]*p[q^b]*p[q^a^b])**.25
    t=np.array([0.,.17,.8,2.2,7.])
    E=sp.evaluate(t)
    np.testing.assert_allclose(E["C"], np.sum(p*(1-np.cos(t[:,None]*delta)),axis=1),atol=1e-14)
    np.testing.assert_allclose(E["raw"], np.sum(w*np.cos(t[:,None]*delta),axis=1),atol=1e-14)
    np.testing.assert_allclose(sp.a_w,np.sqrt(p*p[q^a]).sum())
    np.testing.assert_allclose(sp.a_v,np.sqrt(p*p[q^b]).sum())
    np.testing.assert_allclose(sp.omega_w**2,np.sum(p*np.log(p/p[q^a])**2),atol=1e-14)
    np.testing.assert_allclose(sp.p_mass.sum(),1.)
    np.testing.assert_allclose(sp.reg_mass.sum(),1.)
    if a==b:
        np.testing.assert_allclose(sp.a_w,sp.baseline)


def test_log_normalization():
    P=np.array([1.,1e-315,2e-315,5e-315])
    spec=PairSpectrum.from_probabilities(P,1,2)
    longlog=np.log(P.astype(np.longdouble))
    ref=float(4*np.exp(np.mean(longlog)))
    assert np.isclose(spec.baseline/ref,1,rtol=2e-12)
    assert spec.reg_mass[0]==1


def test_projected_fields_and_covariance():
    length,p,alpha=10,.18,1.25
    P=probabilities(length,p,alpha)
    q=np.arange(len(P))
    mu,h=product_fields(length,p,alpha)
    for j in range(length-1):
        np.testing.assert_allclose(mu[j],np.sum(P*(1-2*((q>>j)&1))))
    for a,b in [(13,30),(7,7),(1,4)]:
        spec=PairSpectrum.from_probabilities(P,a,b)
        out,dref=diagnostics(P,spec,a,b,h,mu)
        for tag,chi in [("state",spec.chi),("reg",spec.chi_reg)]:
            np.testing.assert_allclose(out[tag+"_ref_m2"]+out[tag+"_residual_m2"]+2*out[tag+"_cross_moment"],chi,atol=1e-14)
        d=product_phase(q,a&b,h)
        np.testing.assert_allclose(out["state_ref_mean"],np.sum(P*d),rtol=1e-13,atol=1e-14)
        np.testing.assert_allclose(out["state_ref_m2"],np.sum(P*d**2))
        np.testing.assert_allclose(out["reg_ref_mean"],0.)


def test_all_geometry_masks():
    entries=list(geometries(20,True))
    assert {e.family for e in entries}=={"local","one_overlap","interlaced","nested","noninterlaced","fixed_overlap","fixed_union"}
    for e in entries:
        a,b=e.masks
        n,k=bin(a|b).count("1"),bin(a&b).count("1")
        if e.family in ("interlaced","nested"):
            assert (n,k)==(3*e.r,e.r)
        if e.family=="noninterlaced" or e.family=="local":
            assert k==0
        if e.family in ("fixed_overlap","one_overlap"):
            assert k==1 and n==3*e.r
        if e.placement=="center":
            assert 0<min(e.v0,e.w0) and max(e.w1,e.v1)<19
        else:
            assert min(e.w0,e.v0)==0
        if e.family=="fixed_union":
            assert n==6


@pytest.mark.parametrize("pair",[(15,60),(63,12),(3,48),(3,3),(0,12)])
def test_dense_power_law_strings(pair):
    from scipy.linalg import hadamard
    length,p,alpha=7,.17,1.75
    sites=np.arange(2**length)
    # Begin with the actual computational-Z-basis rank-one density matrix.
    matrix=np.full((len(sites),len(sites)),1/len(sites))
    for i in range(length):
        for j in range(i+1,length):
            signs=1-2*(((sites>>i)^(sites>>j))&1)
            rate=p/(j-i)**alpha
            matrix*=1-rate+rate*signs[:,None]*signs
    H=hadamard(2**length)/np.sqrt(2**length)
    even=[s for s in sites if bin(s).count("1")%2==0]
    sector=H[:,even]
    rho=sector.T@matrix@sector
    vals,vec=np.linalg.eigh(rho)
    assert min(vals)>0
    y=(vec*vals**.25)@vec.T
    a,b=pair
    def physical_operator(dualmask):
        mask=dualmask^(dualmask<<1)
        signs=np.array([(-1)**bin(s&mask).count("1") for s in sites])
        return sector.T@(signs[:,None]*sector)
    w,v=physical_operator(a),physical_operator(b)
    spec=PairSpectrum.from_probabilities(probabilities(length,p,alpha),a,b)
    for t in [0,.2,1.3]:
        U=(vec*np.exp(1j*t*np.log(vals)))@vec.T
        ws=U@w@U.conj().T
        reg=y@ws@y@v
        comm=ws@v-v@ws
        dense_raw=np.trace(reg@reg)
        dense_c=.5*np.trace(rho@comm.conj().T@comm)
        curves=spec.evaluate(t)
        np.testing.assert_allclose(curves["raw"][0],dense_raw,atol=3e-13)
        np.testing.assert_allclose(curves["C"][0],dense_c,atol=3e-13)
