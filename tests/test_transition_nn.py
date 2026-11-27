from decimal import Decimal, localcontext
from itertools import product

import numpy as np
import pytest

from modular_otoc.dynamics import PairSpectrum
from modular_otoc.nn_strings import field, first_D, log_cmi_two_site_blocks, spatial_lengths, string_values
from modular_otoc.probabilities import marginal, probabilities
from modular_otoc.statics import information, nn_log_cmi
from test_dense import dense_channel, even_isometry, x_string, z_string


def size(mask):
    return bin(mask).count("1")


def z_for_dual(L, mask):
    physical = mask ^ (mask << 1)
    return z_string(L, [i for i in range(L) if physical & (1 << i)])


@pytest.mark.parametrize("L", [4, 5, 6])
@pytest.mark.parametrize("p", [.08, .3, .499, .5])
def test_dense_arbitrary_strings(L, p):
    rho = dense_channel(L, p, None)
    embed = even_isometry(L)
    vals, vec = np.linalg.eigh(embed.T @ rho @ embed)
    assert min(vals) > 0
    def mat(exponent):
        return (vec * vals**exponent) @ vec.T
    Q, H = mat(.25), mat(.5)
    all_bits = (1 << (L-1))-1
    for a,b in [(0,0),(0,all_bits),(1,1),(all_bits,all_bits),(5,3),(5,2),
                (all_bits,2),(1, 1 << (L-2)),(all_bits ^ 2,all_bits ^ 1)]:
        W, V = [embed.T @ z_for_dual(L,x) @ embed for x in (a,b)]
        aw, av = [np.trace(H @ x @ H @ x) for x in (W,V)]
        for s in (0., .41, -.76):
            t = mat(1j*s)
            Wt = t @ W @ t.conj().T
            route = Q @ Wt @ Q @ V
            raw = np.trace(route @ route)
            comm = Wt @ V - V @ Wt
            c = .5*np.trace((embed.T @ rho @ embed) @ comm.conj().T @ comm)
            out = string_values(p, size(a), size(b), size(a & b), s)
            np.testing.assert_allclose([raw, raw-aw*av,c,aw,av], [out[k] for k in
                                       ("raw","connected","C","a_W","a_V")], atol=1e-12,rtol=1e-10)


@pytest.mark.parametrize("p", [.012, .28, .497, .5])
def test_arbitrary_masks_against_original_kernel(p):
    P=probabilities(5,p)
    for a,b in product(range(1,16), repeat=2):
        if a == b:
            continue  # the old kernel supports linearly independent nonzero masks
        spec = PairSpectrum.from_probabilities(P,a,b)
        times = [0,.17,.99,3.1415]
        dense = spec.evaluate(times)
        out = string_values(p,size(a),size(b),size(a&b),times)
        for col in ("C","D","raw","connected"):
            np.testing.assert_allclose(out[col],dense[col],atol=7e-14)
        np.testing.assert_allclose([out["chi"],out["chi_reg"]],[spec.chi,spec.chi_reg],atol=5e-12)


def test_local_neutral_factorization_and_odd_projection():
    L=6
    E=even_isometry(L)
    full=dense_channel(L,.23,None)
    R=E.T @ full @ E
    ev,U=np.linalg.eigh(R)
    base=lambda power: (U*ev**power)@U.T
    W=E.T@(x_string(L,[1])+.22*z_string(L,[0,1]))@E
    V=E.T@(x_string(L,[4])-.35*z_string(L,[3,4]))@E
    odd=z_string(L,[0])
    np.testing.assert_allclose(E.T@odd@E,0,atol=3e-16)
    H,Q=base(.5),base(.25)
    aw,av=[np.trace(H@x@H@x) for x in (W,V)]
    for s in [.1,.3,1.]:
        t=base(1j*s)
        Ws=t@W@t.conj().T
        np.testing.assert_allclose(Ws@V-V@Ws,0.,atol=5e-14)
        R4=Q@Ws@Q@V
        np.testing.assert_allclose(np.trace(R4@R4),aw*av,atol=4e-14)


@pytest.mark.parametrize("p",[.08,.2,.4,.49,.5])
def test_interior_conditional_positive_formula(p):
    for b in (1,2,4,7):
        L=b+6
        M=marginal(probabilities(L,p),L,range(1,L-1))
        data=information(M,2,b,2)
        full, interior=log_cmi_two_site_blocks(b,p)
        np.testing.assert_allclose(full,nn_log_cmi(b,p),atol=4e-14)
        np.testing.assert_allclose(np.exp(interior),data["cmi"],rtol=1e-10,atol=2e-31)


def test_endpoints_revivals_and_underflow():
    for k in [1,2,3,8,9]:
        p=.25
        t=np.pi/(4*field(p))
        row=string_values(p,2*k,2*k,k,[0,.5*t,t,2*t])
        np.testing.assert_allclose(row["coherence"],[1,0,(-1)**k,1],atol=1e-15)
        np.testing.assert_allclose(row["C"][[0,2,3]],[0,1-(-1)**k,0],atol=1e-15)
    flat=string_values(.5,10,7,5,[0,11,1e6])
    np.testing.assert_equal(flat["raw"],np.ones(3))
    np.testing.assert_equal(flat["C"],np.zeros(3))
    assert first_D(.5,3,.1)==np.inf
    with pytest.raises(ValueError): string_values(0,2,2,1,.3)
    signal=string_values(.08,10000,10000,10000,.01)
    assert signal["baseline"]==0 and signal["log_baseline"] < -700 and signal["D"] > 0
    with pytest.raises(ValueError): string_values(.1,2,2,3,0)


def test_decimal_endpoint_cumulants_and_interior_cmi():
    with localcontext() as ctx:
        ctx.prec=70
        p=.499999
        x=Decimal.from_float(p)
        one=Decimal(1)
        h=((one-x)/x).ln()/2
        th=4*h*Decimal(".35")
        # 10 terms suffice to < 1e-76 for this small argument.
        from math import factorial
        c=sum((-1)**j*th**(2*j)/Decimal(factorial(2*j)) for j in range(10))
        s=sum((-1)**j*th**(2*j+1)/Decimal(factorial(2*j+1)) for j in range(10))
        mu=1-2*x
        k=20000000001
        a,b=c,mu*s
        u,v=one,Decimal(0)
        m=k
        while m:
            if m%2: u,v=u*a-v*b,u*b+v*a
            a,b=a*a-b*b,2*a*b
            m//=2
        row=string_values(p,2*k,2*k,k,.35)
        np.testing.assert_allclose([row["D"],row["C"]], [float(1-c**k),float(1-u)],rtol=3e-14)
        # Independent decimal ambiguity J via all binomial outcomes.
        from math import comb
        def J(buf):
            n=buf+1
            result=Decimal(0)
            for k_ in range(n+1):
                left=x**k_*(1-x)**(n-k_)
                right=x**(n-k_)*(1-x)**k_
                result+=comb(n,k_)*left*((left+right)/left).ln()
            return result
        exact=J(10)-2*J(12)+J(14)
        np.testing.assert_allclose(np.exp(log_cmi_two_site_blocks(10,p)[1]),float(exact),rtol=1e-13)
    eta=.1
    first=first_D(p,k,eta)
    np.testing.assert_allclose(string_values(p,2*k,2*k,k,first)["D"],eta,rtol=3e-14)
    xi,xi_d,_=spatial_lengths(p,.35)
    assert abs(16*.35**2*xi_d/xi - 1)<3e-11
