"""Contiguous spin CMI of the open transverse Ising Gibbs state, with stable tails."""
from functools import lru_cache

import numpy as np
from scipy.linalg import cholesky, solve_banded, solve_triangular
from scipy.special import roots_legendre, zeta
from scipy.sparse import diags


def covariance(L, beta, gx=1.05, poles=12):
    """Gauge of iΓ = -tanh(βT) for alternating real tridiagonal Majorana T.

    Resolvents preserve small far-corner entries. The high-frequency tail is
    summed by its convergent Neumann expansion with exact Hurwitz-zeta sums.
    """
    n=2*L
    edges=np.resize([gx,1.],n-1)
    T=diags([edges,edges],[-1,1],shape=(n,n),format="csr")
    band=np.zeros((3,n),complex)
    band[0,1:]=band[2,:-1]=edges
    ident=np.eye(n)
    result=np.zeros((n,n))
    for k in range(poles):
        band[1]=-1j*np.pi*(k+.5)/beta
        result+=solve_banded((1,1),band,ident,check_finite=False).real
    power=T.toarray()
    squared=T@T
    for j in range(16):
        degree=2*j+2
        coeff=(-1)**j*(beta/np.pi)**degree*zeta(degree,poles+.5)
        result+=coeff*power
        power=squared@power
    mat=-result/beta*2
    return (mat+mat.T)/2


@lru_cache(maxsize=16)
def quadrature(n):
    nodes,weights=roots_legendre(n)
    u=.5*(nodes+1)
    # t=1-u² clusters the nodes at the low-temperature endpoint.
    return 1-u*u,weights*u


def gaussian_cmi(M, left,a,b,c,nodes):
    A=slice(2*left,2*(left+a)); B=slice(A.stop,A.stop+2*b); C=slice(B.stop,B.stop+2*c)
    aa,bb,cc=M[A,A],M[B,B],M[C,C]
    ba,bc,ac=M[B,A],M[B,C],M[A,C]
    # Batched Cholesky whitening avoids eigenvectors of nearly degenerate
    # buffer blocks, which can mix remotely separated tiny entries.
    ts,ws=quadrature(nodes)
    t=ts[:,None,None]
    lb=np.linalg.cholesky(np.eye(2*b)+t*bb)
    ba_white=np.linalg.solve(lb,np.broadcast_to(ba,(nodes,)+ba.shape))
    bc_white=np.linalg.solve(lb,np.broadcast_to(bc,(nodes,)+bc.shape))
    tr=lambda v:v.transpose(0,2,1)
    apart=np.eye(2*a)+t*aa-t*t*(tr(ba_white)@ba_white)
    cpart=np.eye(2*c)+t*cc-t*t*(tr(bc_white)@bc_white)
    # Factor t out analytically before division by t^2 in the entropy integral.
    cross=ac-t*(tr(ba_white)@bc_white)
    cross=np.linalg.solve(np.linalg.cholesky(apart),cross)
    cross=tr(np.linalg.solve(np.linalg.cholesky(cpart),tr(cross)))
    sing=np.linalg.svd(cross,compute_uv=False)
    squares=sing**2*ts[:,None]**2
    return float(.5*np.sum(ws*(-np.log1p(-squares).sum(axis=1))/ts**2))


def spin_pair_density(M, i,j):
    """Two physical spins, retaining the Jordan–Wigner string for Y and Z."""
    if not i<j: raise ValueError("require i < j")
    # For sorted distinct Majoranas, Wick contracts C_ab=<c_a c_b>
    # = -(D M D*)_ab with D_aa=(-i)^a.
    phase=(-1j)**np.arange(len(M))
    corr=-phase[:,None]*M*phase.conj()[None,:]
    def op(site,kind):
        if kind=="X":return 1j,[2*site,2*site+1]
        return 1j**site,list(range(2*site))+[2*site+(kind=="Y")]
    def expectation(ops):
        word=[]; pref=1.
        for c,keys in ops:
            pref*=c
            for index in keys:
                p=np.searchsorted(word,index)
                duplicate=p<len(word) and word[p]==index
                pref*=(-1)**int(len(word)-p-int(duplicate))
                if duplicate:word.pop(p)
                else:word.insert(p,index)
        # Only even-odd contractions survive. The Pfaffian reduces to a
        # determinant after the permutation grouping even and odd Majoranas.
        even=[k for k in word if k%2==0]; odd=[k for k in word if k%2]
        if len(even)!=len(odd): return 0.
        m=len(even)
        inversions=sum(sum(o<e for o in odd) for e in even)
        det=np.linalg.det(corr[np.ix_(even,odd)]) if m else 1
        return (pref*(-1)**(inversions+m*(m-1)//2)*det).real
    X=np.array([[0,1],[1,0.]])
    Y=np.array([[0,-1j],[1j,0]])
    Z=np.diag([1.,-1]); one=np.eye(2)
    out=np.eye(4,dtype=complex)
    out+=expectation([op(i,"X")])*np.kron(one,X)
    out+=expectation([op(j,"X")])*np.kron(X,one)
    for symbol,pauli in zip("XYZ",[X,Y,Z]):
        out+=expectation([op(i,symbol),op(j,symbol)])*np.kron(pauli,pauli)
    return out/4


def uniform_rate_bound(beta,gx=1.05):
    """A rigorous lower bound on the optimal uniform CMI inverse length."""
    return 4*np.arcsinh(np.pi/(2*beta*(1+abs(gx))))


def exact_markov_rate(beta, gx=1.05):
    """Uniform spin CMI inverse length for g>=1, (pi/2beta)^2>=g^2−1."""
    if beta<=0 or gx<1 or (np.pi/(2*beta))**2 < gx*gx-1:
        raise ValueError("parameters outside the proved finite-temperature interval")
    return 2*np.arccosh(((np.pi/(2*beta))**2+1+gx*gx)/(2*gx))
