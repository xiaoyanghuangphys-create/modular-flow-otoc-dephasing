"""Independent base-ten high-precision thermal information checks, no extra packages."""
from decimal import Decimal as D, localcontext
import numpy as np
from scipy.linalg import eigh
from modular_otoc.markov_gaussian import covariance, gaussian_cmi
from modular_otoc.quantum_flow import gibbs_probabilities, ising_hamiltonian
from modular_otoc.markov_static import QuantumEntropies, reduced_density


def eye(n):
    a=np.full((n,n),D(0),dtype=object)
    np.fill_diagonal(a,D(1))
    return a


def matrix_exp(A,precision):
    ident=eye(len(A)); total=ident.copy(); term=ident
    for k in range(1,1000):
        term=term@A/D(k)
        total+=term
        if max(abs(x) for x in term.flat)<D(10)**(-precision-4):
            return total
    raise ArithmeticError("Taylor exponential has not converged")


def invert(A):
    n=len(A); a=np.hstack([A.copy(),eye(n)])
    for i in range(n):
        p=max(range(i,n),key=lambda row:abs(a[row,i]))
        a[[p,i]]=a[[i,p]]
        a[i]/=a[i,i]
        for j in range(n):
            if j!=i: a[j]-=a[j,i]*a[i]
    return a[:,n:]


def thermal_spin(L,beta,gz,precision):
    n=2**L; H=np.zeros((n,n),dtype=int).astype(object)
    for i in range(n):
        z=[1-2*((i>>j)&1) for j in range(L)]
        H[i,i]=sum(a*b for a,b in zip(z,z[1:]))+gz*sum(z)
        for s in range(L):
            H[i,i^(1<<s)]=D("1.05")
    exp=matrix_exp(-beta*H,precision)
    return exp/np.trace(exp)


def decimal_spin_marginal(rho,sites):
    n=len(rho).bit_length()-1
    exterior=sorted(set(range(n))-set(sites))
    reduced=np.zeros((2**len(sites),)*2,dtype=int).astype(object)
    def embed(value,keep):
        return sum(((value>>k)&1)<<i for k,i in enumerate(keep))
    physical=[embed(i,sites) for i in range(len(reduced))]
    for e in range(2**len(exterior)):
        idx=[j|embed(e,exterior) for j in physical]
        reduced+=rho[np.ix_(idx,idx)]
    return reduced


def near_uniform_entropy(rho,tol):
    d=len(rho); A=d*rho-eye(d)
    # ||A||_∞<1 certifies convergence, and bounds all subsequent powers.
    radius=max(sum(abs(v) for v in row) for row in A)
    if radius>=1:raise ArithmeticError("high-temperature series bound unavailable")
    power=A.copy(); out=D(d).ln()
    for k in range(2,1000):
        power=power@A
        out-=D((-1)**k)*np.trace(power)/(d*k*(k-1))
        if radius**(k+1)/((1-radius)*k*(k+1)) < tol:return out
    raise ArithmeticError("entropy series failed")


def gaussian_entropy(M,beta,width,tol):
    # ||M||<=tanh(2.05 beta)<2.05 beta in this high-temperature check.
    radius=D("2.05")*beta
    sq=M@M; term=sq.copy(); total=width*D(2).ln()
    for k in range(1,1000):
        total-=np.trace(term)/(2*(2*k)*(2*k-1))
        if width*radius**(2*k+2)/((1-radius*radius)*(2*k+2)*(2*k+1))<tol:return total
        term=term@sq
    raise ArithmeticError("Gaussian entropy series failed")


def calculate(smoke=False):
    rows=[]
    with localcontext() as ctx:
        ctx.prec=82
        tol=D('1e-72')
        for L in ([4] if smoke else [4,5]):
            beta=D(".05");gz=D(".5")
            rho=thermal_spin(L,beta,gz,72)
            ix=[range(L-1),range(1,L),range(1,L-1),range(L)]
            S=[near_uniform_entropy(decimal_spin_marginal(rho,s),tol) for s in ix]
            truth=(S[0]+S[1])-(S[2]+S[3])
            e,U=eigh(ising_hamiltonian(L,1.05,float(gz)))
            probs=gibbs_probabilities(e,float(beta))
            cache=QuantumEntropies((U*probs)@U.T)
            v=[cache.entropy(s) for s in ix]
            actual=(v[0]-v[2])+(v[1]-v[3])
            rows.append(dict(model="tilted",L=L,beta=beta,b=L-2,geometry="G1",decimal_digits=82,
                       cmi_reference=str(truth),cmi_double=actual,relative_error=(actual-float(truth))/float(truth),mi_reference="",mi_double=""))
        L=16 if not smoke else 8
        beta=D(".1")
        T=np.full((2*L,2*L),D(0),dtype=object)
        for i in range(2*L-1):T[i,i+1]=T[i+1,i]=D('1.05') if i%2==0 else D(1)
        I=eye(2*L)
        M=2*invert(I+matrix_exp(2*beta*T,72))-I
        approx=covariance(L,float(beta))
        for b in ([2] if smoke else [2,5,8,12]):
            left=(L-b-2)//2
            spans=[(left,b+1),(left+1,b+1),(left+1,b),(left,b+2)]
            def block(start,n):return M[2*start:2*(start+n),2*start:2*(start+n)]
            S=[gaussian_entropy(block(j,w),beta,w,tol) for j,w in spans]
            truth=(S[0]+S[1])-(S[2]+S[3])
            actual=gaussian_cmi(approx,left,1,b,1,48)
            rows.append(dict(model="integrable",L=L,beta=beta,b=b,geometry="G2_1",decimal_digits=82,
                       cmi_reference=str(truth),cmi_double=actual,relative_error=(actual-float(truth))/float(truth),mi_reference="",mi_double=""))
    # The very hot tilted state: retain the MI and CMI as independent decimals.
    with localcontext() as ctx:
        ctx.prec=102
        beta=D("0.000001"); L=4
        rho=thermal_spin(L,beta,D(".5"),94)
        sites=[(0,1),(1,2),(1,),(0,1,2),(0,),(2,),(0,2)]
        S=[near_uniform_entropy(decimal_spin_marginal(rho,k),D("1e-90")) for k in sites]
        truth=(S[0]+S[1])-(S[2]+S[3])
        mi=(S[4]+S[5])-S[6]
        e,U=eigh(ising_hamiltonian(L,1.05,.5))
        w=gibbs_probabilities(e,float(beta))
        cache=QuantumEntropies((U*w)@U.T)
        v=[cache.entropy(k) for k in sites]
        actual=(v[0]-v[2])+(v[1]-v[3])
        rows.append(dict(model="tilted",L=L,beta=beta,b=1,geometry="left_proper_1_1_1",decimal_digits=102,
                         cmi_reference=str(truth),cmi_double=actual,relative_error=(actual-float(truth))/float(truth),
                         mi_reference=str(mi),mi_double=v[4]+v[5]-v[6]))
    return rows
