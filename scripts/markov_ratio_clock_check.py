"""Check exact fixed-s coefficients with independent high-precision thermal spin matrices."""
import argparse
import csv
from decimal import Decimal as D, localcontext
from pathlib import Path

import numpy as np
from modular_otoc.quantum_flow import pauli
from markov_ratio_clock_series import ROOT


def direct_loss(L, probe, x, beta, s, digits):
    """Evaluate actual thermal matrices via separate convergent Taylor expansions."""
    with localcontext() as ctx:
        ctx.prec = digits
        n = 2**L
        eye = np.eye(n, dtype=int).astype(object)
        h = np.zeros((n,n),dtype=int).astype(object)
        states=np.arange(n)
        z = 1-2*((states[:,None]>>np.arange(L))&1)
        for j in range(n):
            h[j,j] = D(int((z[j,1:]*z[j,:-1]).sum()))+D('.5')*int(z[j].sum())
        for j in range(L):
            h[states,states^(1<<j)] = D('1.05')
        thermal=eye.copy(); cosine=eye.copy(); sine=np.zeros_like(eye)
        term=eye.copy()
        for k in range(1,256):
            term=(term@h)*beta/D(k)
            thermal+=term*(D('-.25')**k)
            amp=term * s**k
            if k%4==0:cosine+=amp
            if k%4==1:sine+=amp
            if k%4==2:cosine-=amp
            if k%4==3:sine-=amp
            if max(abs(v) for v in term.flat)*max(1,s)**k<D(10)**(-digits-1):
                break
        else:
            raise ArithmeticError('Thermal and propagator series did not converge')
        left=(L-1-x)//2
        w=pauli(L,left+x,probe[0]).astype(int).astype(object)
        v=pauli(L,left,probe[1]).astype(int).astype(object)
        wr=cosine@w@cosine+sine@w@sine
        wi=cosine@w@sine-sine@w@cosine
        m0=thermal@w@thermal@v
        mr=thermal@wr@thermal@v
        mi=thermal@wi@thermal@v
        z2=thermal@thermal
        return ((m0*m0.T).sum()-(mr*mr.T).sum()+(mi*mi.T).sum())/(z2*z2.T).sum()


def run(out, smoke):
    data=out/'data'
    fields='L x probe beta s power predicted_leading direct_low direct_high low_digits high_digits relative_precision_error relative_leading_error'.split()
    with (data/'clock_series.csv').open() as source, (data/'clock_precision.csv').open('w',newline='') as target:
        writer=csv.DictWriter(target,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for r in csv.DictReader(source):
            x,L=int(r['x']),int(r['L'])
            if r['signal']!='G_delta' or r['s']!='1.0' or r['first_nonzero']!='1' or r['probe'] not in ('XX','ZZ') or L!=x+1 or x>(2 if smoke else 4):
                continue
            for beta in [D('0.0001'),D('0.001')]:
                k=int(r['power'])
                digits=int(-k*beta.log10())+22
                with localcontext() as ctx:
                    ctx.prec=digits+20
                    leading=D(r['numerator'])/D(r['denominator'])*beta**k
                    obs=direct_loss(L,r['probe'],x,beta,D(1),digits)
                    ref=direct_loss(L,r['probe'],x,beta,D(1),digits+18)
                    precision=float(abs((obs-ref)/ref))
                    err=float(abs((ref-leading)/leading))
                    assert precision<1e-13 and err<.15, (r,beta,precision,err)
                    writer.writerow(dict(L=L,x=x,probe=r['probe'],beta=beta,s=1,power=k,
                        predicted_leading=leading,direct_low=obs,direct_high=ref,low_digits=digits,
                        high_digits=digits+18,relative_precision_error=precision,relative_leading_error=err))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results/markov_ratio')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args();run(args.out,args.smoke)
