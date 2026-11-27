"""Finite-dimensional global modular flow and the open transverse-Ising Wick control.

Physical site zero is the least significant computational-basis bit.
"""
import numpy as np
from scipy.linalg import eigh
from scipy.special import logsumexp


def ising_hamiltonian(L, gx=1.05, gz=.5):
    states = np.arange(1 << L)
    z = 1 - 2*((states[:, None] >> np.arange(L)) & 1)
    h = np.diag((z[:, :-1]*z[:, 1:]).sum(axis=1) + float(gz)*z.sum(axis=1))
    for site in range(L):
        h[states, states ^ (1 << site)] = gx
    return h


def pauli(L, site, species):
    if not 0 <= site < L or species not in ('X', 'Y', 'Z'):
        raise ValueError("Invalid local Pauli operator")
    n = 1 << L
    q = np.arange(n)
    sign = 1-2*((q >> site) & 1)
    if species == 'Z':
        return np.diag(sign.astype(float))
    op = np.zeros((n,n), dtype=complex if species == 'Y' else float)
    op[q ^ (1 << site), q] = 1 if species == 'X' else 1j*sign
    return op


def gibbs_probabilities(energies, beta):
    log_mass = -beta*(energies-energies.min())
    return np.exp(log_mass - logsumexp(log_mass))


class SpectralFlow:
    """Flows of a full-rank state or previously restricted positive support."""
    def __init__(self, probabilities, eigenvectors):
        self.p = np.asarray(probabilities, dtype=float)
        self.vectors = np.asarray(eigenvectors)
        if np.any(self.p <= 0) or not np.isclose(self.p.sum(), 1., rtol=1e-12, atol=0):
            raise ValueError("Need normalized positive eigenvalues on actual support")
        self.k = -np.log(self.p)
        self.k -= self.k.min()
        self.qtr = self.p**.25

    def in_basis(self, operator):
        return self.vectors.conj().T @ operator @ self.vectors

    def pair(self, w, v):
        return SpectralPair(self, self.in_basis(w), self.in_basis(v))


class SpectralPair:
    """W,V are Hermitian operators in the eigenbasis of the state."""
    def __init__(self, state, w, v):
        self.state = state
        self.w = w
        self.v = v
        q = state.qtr
        self.regw = q[:, None] * w * q
        self.a_w = float(np.vdot(self.regw, self.regw).real)
        regv = q[:, None] * v * q
        self.a_v = float(np.vdot(regv, regv).real)

    def at(self, s):
        z = np.exp(-1j*s*self.state.k)
        phase = z[:, None] * z.conj()
        product = (phase*self.regw) @ self.v
        raw = np.einsum('ij,ji->', product, product)
        product = (phase*self.w) @ self.v
        comm = product-product.conj().T
        norm_cols = np.einsum('ij,ij->j', comm.conj(), comm).real
        return dict(raw=float(raw.real), C=float(.5*np.dot(self.state.p, norm_cols)),
                    raw_imag=float(raw.imag))


class TransverseWick:
    """Exact Gibbs traces for local X=i gamma_(2j) gamma_(2j+1), open H=ZZ+gx X."""
    def __init__(self, L, gx=1.05):
        self.L = L
        upper = np.resize(np.array([gx, 1.]), 2*L-1)
        a = np.diag(upper, 1)-np.diag(upper,-1)
        self.e, self.u = eigh(1j*a)

    def thermal_kernel(self, beta, du):
        # e^(uH) gamma e^(-uH) and ordered Gibbs contractions with 0 <= Re(du) <= beta.
        return 2*np.exp(-2*self.e*du-np.logaddexp(0.,-2*beta*self.e))

    def traces(self, beta, t, iw, iv):
        labels = [2*q+i for q in (iw,iv,iw,iv) for i in (0,1)]
        small = self.u[labels]
        pair_weights = small[:,None,:]*small.conj()[None,:,:]
        kernels = {}
        def wick_product(contour, indices):
            tau = np.repeat(np.array(contour, dtype=complex), 2)
            cov = np.zeros((len(indices),len(indices)), dtype=complex)
            for i in range(len(indices)):
                for j in range(i+1,len(indices)):
                    du = tau[i]-tau[j]
                    if du not in kernels:
                        kernels[du] = self.thermal_kernel(beta, du)
                    cov[i,j] = np.dot(pair_weights[indices[i],indices[j]], kernels[du])
            return (1j**(len(indices)//2))*wick(cov)
        raw = wick_product([.75*beta-1j*t,.5*beta,.25*beta-1j*t,0j], list(range(8)))
        bare = wick_product([-1j*t,0j,-1j*t,0j], list(range(8)))
        aw = wick_product([beta/2,0j], [0,1,4,5]).real
        av = wick_product([beta/2,0j], [2,3,6,7]).real
        return dict(raw=float(raw.real),raw_imag=float(raw.imag),C=float(1-bare.real),
                    a_w=float(aw),a_v=float(av))


def _wick_terms(indices):
    if not indices:
        yield 1, [], []
        return
    for j in range(1,len(indices)):
        for sign, left, right in _wick_terms(indices[1:j]+indices[j+1:]):
            yield sign*(-1)**(j-1), [indices[0]]+left, [indices[j]]+right


def _pairings(n):
    signs, left, right = zip(*_wick_terms(list(range(n))))
    return np.array(signs), np.array(left), np.array(right)


_PAIRINGS = {n: _pairings(n) for n in [4,8]}


def wick(upper):
    signs, left, right = _PAIRINGS[len(upper)]
    return np.dot(signs, np.prod(upper[left,right], axis=1))


def real_pauli_in_basis(vectors, site, species):
    """Return R where the physical Pauli in a real energy basis equals i^is_Y R."""
    q = np.arange(len(vectors))
    z = 1-2*((q>>site)&1)
    if species == 'Z':
        transformed = z[:,None]*vectors
    else:
        transformed = vectors[q^(1<<site)]
        if species == 'Y':
            transformed = -z[:,None]*transformed
        elif species != 'X':
            raise ValueError('Unknown Pauli species')
    return np.ascontiguousarray(vectors.T @ transformed)


class ThermalPauliPair:
    """Exact full Gibbs ensemble; share the physical-time commutator across temperatures."""
    def __init__(self, energies, w_real, v_real, w_name, v_name, betas):
        self.energies = energies
        self.w = w_real
        self.v = v_real
        self.sign = (-1)**((w_name=='Y')+(v_name=='Y'))
        self.p = np.array([gibbs_probabilities(energies,b) for b in betas])
        self.qw, self.aw, self.av = [], [], []
        for p in self.p:
            q = p**.25
            regw = q[:,None]*w_real*q
            regv = q[:,None]*v_real*q
            self.qw.append(regw)
            self.aw.append(float(np.einsum('ij,ij->', regw, regw)))
            self.av.append(float(np.einsum('ij,ij->', regv, regv)))

    def at_physical_time(self, t):
        z = np.exp(-1j*t*self.energies)
        phase = z[:,None]*z.conj()
        co, si = np.ascontiguousarray(phase.real), np.ascontiguousarray(phase.imag)
        del phase
        re = (co*self.w) @ self.v
        im = (si*self.w) @ self.v
        rc, ic = re-self.sign*re.T, im+self.sign*im.T
        norms = np.einsum('ij,ij->j',rc,rc) + np.einsum('ij,ij->j',ic,ic)
        del rc,ic,re,im
        cs = .5 * (self.p @ norms)
        values = []
        for i,w in enumerate(self.qw):
            re = (co*w) @ self.v
            im = (si*w) @ self.v
            rr = np.einsum('ij,ji->',re,re)-np.einsum('ij,ji->',im,im)
            ri = 2*np.einsum('ij,ji->',re,im)
            values.append(dict(raw=self.sign*rr, raw_imag=self.sign*ri, C=cs[i],
                               a_w=self.aw[i],a_v=self.av[i]))
        return values


class BulkTransverseWick:
    """Periodic-momentum quadrature for the infinite-volume local X thermal trace."""
    def __init__(self, points, gx=1.05):
        self.points = points
        k = 2*np.pi*np.arange(points)/points
        upper = 1j*(gx-np.exp(-1j*k))
        self.energy = np.abs(upper)
        if self.energy.min() == 0:
            raise ValueError("Bulk eigenprojectors here require the gapped dispersion")
        self.off = upper/self.energy

    def traces(self, beta, t, distances):
        dist=np.asarray(distances)
        table={}
        def kernel(du):
            if du not in table:
                e=self.energy
                pos=np.exp(-2*e*du - np.logaddexp(0.,-2*beta*e))
                neg=np.exp(2*e*du - np.logaddexp(0.,2*beta*e))
                scalar=pos+neg
                off=pos-neg
                table[du]=np.fft.ifft(np.stack([scalar,self.off*off,self.off.conj()*off]),axis=1)
            return table[du]
        def trace(contour, whose):
            n=2*len(whose)
            cov=np.zeros((len(dist),n,n),complex)
            for i in range(n):
                for j in range(i+1,n):
                    spectra=kernel(contour[i//2]-contour[j//2])
                    displacement=(whose[i//2]-whose[j//2])*dist
                    component=0 if i%2==j%2 else (1 if i%2==0 else 2)
                    cov[:,i,j]=spectra[component,displacement%self.points]
            sign,left,right=_PAIRINGS[n]
            return ((1j**(n//2))*(np.prod(cov[:,left,right],axis=2)@sign))
        raw=trace([.75*beta-1j*t,.5*beta,.25*beta-1j*t,0j],[1,0,1,0])
        bare=trace([-1j*t,0j,-1j*t,0j],[1,0,1,0])
        affinity=trace([.5*beta,0j],[0,0]).real
        return raw, 1-bare.real, affinity
