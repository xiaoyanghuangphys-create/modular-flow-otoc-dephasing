"""Finite-temperature static references and exact leading spin-chain CMI coefficients."""
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from math import ceil, factorial, log10, log2
import numpy as np


@lru_cache(maxsize=64)
def leading_coefficient(b, gx=Fraction(21, 20)):
    """Integrate the squared shortest-path coefficient in the Gaussian Schur form."""
    # sinh(z)/(cosh(z)-t*sinh(z)), represented as a z-series of t-polynomials
    orders = [[Fraction(0)]]
    for n in range(1, 2*b+2):
        terms = [Fraction(0)]*n
        if n%2: terms[0] = Fraction(1, factorial(n))
        for k in range(1, n+1):
            multiplier = Fraction(1 if k%2 else -1, factorial(k))
            for j, a in enumerate(orders[n-k]):
                if a:
                    terms[j+(k%2)] += multiplier*a
        orders.append(terms)
    p = orders[-1]
    return gx**(2*b)*sum(a*c/Fraction(i+j+1) for i,a in enumerate(p) for j,c in enumerate(p))/2


def order_for(L,beta,digits):
    """Absolute operator-norm Taylor bound for exp(beta T/20); T nonnegative."""
    radius=beta*(2*(L-1)+1.0*L+1.05*L)
    bound=1.
    for n in range(1,400):
        bound*=radius/n
        if n>2*radius and bound < 10.**(-digits-3):
            return n
    raise ArithmeticError("thermal series exceeds its configured maximum order")


def reduced_moments(L,width,order):
    """Exact integer partial traces of shifted, gauged 20*(-H) powers.

    Pack positive column entries into wide binary lanes. Independent exterior
    column blocks avoid allocation of an arbitrary-precision 2**L square array.
    """
    d=2**L; n=2**width; left=(L-width)//2
    stride=2**left; blockdim=n*stride
    states=range(d); flip=[1<<k for k in range(L)]
    shift=20*(L-1)+10*L
    diag=[]
    for i in states:
        z=[1-2*((i>>j)&1) for j in range(L)]
        diag.append(shift-20*sum(a*c for a,c in zip(z,z[1:]))-10*sum(z))
    norm=max(diag)+21*L
    nbytes=ceil((order*log2(norm)+L+4)/8)
    unit=8*nbytes
    mask=(1<<(unit*blockdim))-1
    collected=[np.full((n,n),0,dtype=object) for k in range(order+1)]
    # A column batch is a fixed high-bit exterior. The runtime is dominated
    # by nonnegative sparse matrix-times-packed-vector recurrences.
    for outer in range(d//blockdim):
        base=outer*blockdim
        prev=[0]*d
        for col in range(blockdim):prev[base+col]=1<<(unit*col)
        for k,target in enumerate(collected):
            for i in range(n):
                start=base+i*stride
                summed=sum(prev[start+lo]>>(lo*unit) for lo in range(stride))&mask
                raw=summed.to_bytes(blockdim*nbytes,'little')
                for j in range(n):
                    pos=j*stride*nbytes
                    target[i,j]+=int.from_bytes(raw[pos:pos+nbytes],'little')
            if k<order:
                prev=[a*v+21*sum(prev[i^f] for f in flip) for i,(a,v) in enumerate(zip(diag,prev))]
    return collected


def evaluate_marginal(moments,L,beta,n,digits):
    """Normalized centered window; exact moments, decimal exponential sum."""
    if np.trace(moments[0]) != 2**L or n >= len(moments):
        raise ValueError("thermal moment table has the wrong chain size or order")
    with localcontext() as ctx:
        ctx.prec=digits+9
        factor=Decimal(1); step=Decimal(str(beta))/20
        result=moments[0]*factor
        for k in range(1,n+1):
            factor*=step/k
            result+=moments[k]*factor
        return result/np.trace(result)


class FixedRightMatrix:
    """Signed matrix products with exact integer lanes and fixed-point rounding."""
    def __init__(self, matrix, bits):
        self.n=len(matrix); self.bits=bits; self.bias=1<<(bits+2)
        self.lane=(2*(bits+4)+ceil(log2(self.n))+2+7)//8
        self.rows=[int.from_bytes(b''.join((x+self.bias).to_bytes(self.lane,'little') for x in r),'little') for r in matrix]
        self.col_bias=[self.bias*sum(col)+self.n*self.bias**2 for col in zip(*matrix)]
    def multiply(self, left):
        out=[]
        for row in left:
            raw=sum((x+self.bias)*b for x,b in zip(row,self.rows)).to_bytes(self.lane*self.n,'little')
            rb=self.bias*sum(row)
            out.append([(int.from_bytes(raw[i*self.lane:(i+1)*self.lane],'little')-rb-cb)>>self.bits
                        for i,cb in enumerate(self.col_bias)])
        return out


def entropy(rho,digits):
    """Arbitrary-precision spin entropy with a convergent log series."""
    with localcontext() as ctx:
        ctx.prec=digits+9
        d=len(rho); u=np.asarray(rho,dtype=float)*d
        eig=np.linalg.eigvalsh(u)
        # Scalar preconditioner accelerates the log series; its approximate
        # value affects convergence only, since its logarithm is restored below.
        alpha=Decimal(str(2/(eig[0]+eig[-1])))
        radius=max(abs(1-float(alpha)*eig[0]),abs(1-float(alpha)*eig[-1]))+1e-11
        if not 0<radius<1:raise ArithmeticError("density entropy series did not converge")
        bits=ceil(log2(10)*(digits+5))
        scale=1<<bits
        A=[[int(((1 if i==j else 0)-alpha*d*rho[i,j])*scale) for j in range(d)] for i in range(d)]
        powA=A
        right=FixedRightMatrix(A,bits)
        series=Decimal(sum(A[i][i] for i in range(d)))/scale
        for k in range(2,2000):
            powA=right.multiply(powA)
            tr=sum(powA[i][i] for i in range(d))
            series-=Decimal(tr)/(scale*k*(k-1))
            if radius**(k+1)/((1-radius)*k*(k+1)*float(alpha))<10**(-digits-1):break
        else:raise ArithmeticError("maximum entropy series order reached")
        return (alpha*d).ln()+series/(alpha*d)


def local_marginal(matrix, sites):
    """Partial trace for real Decimal matrices. Sites are least-significant-bit first."""
    L=len(matrix).bit_length()-1
    keep=list(sites); env=[i for i in range(L) if i not in keep]
    def indices(selected):
        return [sum(((k>>j)&1)<<v for j,v in enumerate(selected)) for k in range(1<<len(selected))]
    inner=np.array(indices(keep))
    return sum(matrix[np.ix_(inner+e,inner+e)] for e in indices(env))


def precision_for(beta,b,extra):
    coefficient=float(leading_coefficient(b))
    return max(26,ceil(-log10(coefficient)-(4*b+2)*log10(beta))+extra)
