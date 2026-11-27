"""Physical spin marginals and independent static Markov-length diagnostics."""
import numpy as np
from scipy.linalg import eigvalsh
from scipy.special import xlogy


def reduced_density(rho, sites):
    """Trace the complement. Site zero is the least-significant bit."""
    n = len(rho).bit_length()-1
    sites = tuple(sites)
    if rho.shape != (2**n, 2**n) or tuple(sorted(set(sites))) != sites or any(i<0 or i>=n for i in sites):
        raise ValueError("expected a square spin state and ascending distinct physical sites")
    keep = set(sites)
    axes = list(reversed(range(n)))
    second = [n+i if i in keep else i for i in axes]
    out = list(reversed(sites))+[n+i for i in reversed(sites)]
    return np.einsum(rho.reshape((2,)*(2*n)), axes+second, out).reshape(2**len(sites), -1)


class QuantumEntropies:
    def __init__(self, rho, global_entropy=None):
        self.rho = np.asarray(rho)
        self.L = len(rho).bit_length()-1
        self.cache = {(): 0.}
        if global_entropy is not None:
            self.cache[tuple(range(self.L))] = global_entropy

    def entropy(self, sites):
        key = tuple(sites)
        if key not in self.cache:
            matrix = reduced_density(self.rho,key)
            weights = eigvalsh(matrix,check_finite=False,driver="evd")
            if weights[0] < -1e-12 or abs(weights.sum()-1) > 1e-10:
                raise ValueError("invalid spin marginal")
            self.cache[key] = -xlogy(weights[weights>0],weights[weights>0]).sum()
        return self.cache[key]


def partitions(L, max_buffer=None):
    """Full cuts and proper centered windows. G2_1 and G2_2 are probe-adapted."""
    if max_buffer is None:
        max_buffer = L-2
    for b in range(1,min(L-2,max_buffer)+1):
        a = (L-b)//2
        yield "G1", a,b,L-b-a, 0,0
        # A fixed-width full-chain sequence is obtained by joining rows across L.
        for w in range(1,5):
            width=2*w+b
            if width <= L-2:
                left=(L-width)//2
                yield f"G2_{w}",w,b,w,left,L-left-width
        if 3*b <= L-2:
            left=(L-3*b)//2
            yield "G3",b,b,b,left,L-left-3*b


def quantum_partitions(entropies):
    """Return MI, CMI, distances and a conservative double-precision reporting floor."""
    for name,a,b,c,left,right in partitions(entropies.L):
        lo=left
        A=tuple(range(lo,lo+a))
        B=tuple(range(lo+a,lo+a+b))
        C=tuple(range(lo+a+b,lo+a+b+c))
        vals=[entropies.entropy(k) for k in (A+B,B+C,B,A+B+C,A,C,A+C)]
        ab,bc,buffer,abc,sa,sc,ac=vals
        cmi=(ab-buffer)+(bc-abc)
        mi=(sa-ac)+sc
        floor=128*np.finfo(float).eps*(1+abs(ab)+abs(bc)+abs(buffer)+abs(abc))
        yield dict(geometry=name,a=a,b=b,c=c,left=left,right=right,
                   MI=mi,CMI=cmi,floor=floor,CMI_resolved=int(cmi>floor),x_support=b+1)
