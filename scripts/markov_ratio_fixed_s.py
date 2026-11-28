"""Resolve local fixed-s lengths and spin CMI in the same small thermal chain."""
import argparse
import csv
from decimal import Decimal as D, localcontext
import json
from pathlib import Path
import numpy as np
from markov_ratio_clock_series import ROOT, hamiltonian_parts, left_apply
from modular_otoc.ratio_static import entropy,local_marginal


def right_pauli(matrix, site, probe):
    indices=np.arange(len(matrix))
    if probe=='X':return matrix[:,indices^(1<<site)]
    return matrix*(1-2*((indices>>site)&1))[None,:]


def moments(L,beta,s,digits):
    n=2**L;eye=np.eye(n,dtype=int).astype(object)
    term=eye.copy();half=eye.copy();rho=eye.copy();co=eye.copy();si=np.zeros_like(eye)
    re=eye.copy();im=np.zeros_like(eye);a=D(1);b=D(0);q=D('-.25')
    h=hamiltonian_parts(L)
    for k in range(1,256):
        term=left_apply(h,term)*beta/(20*k)
        rho+=term*((-1)**k);half+=term*D('-.5')**k
        a,b=q*a+s*b,q*b-s*a
        re+=term*a;im+=term*b
        if k%2:si+=term*(-1)**((k+1)//2)*s**k
        else:co+=term*(-1)**(k//2)*s**k
        if max(abs(v) for v in term.flat)*max(D(1),abs(a),abs(b),abs(s)**k)<D(10)**(-digits-3):
            return rho,half,co,si,re,im
    raise ArithmeticError('Series not converged')


def thermal_data(L,beta,s,digits,distances):
    with localcontext() as ctx:
        ctx.prec=digits
        rho,half,co,si,re,im=moments(L,beta,s,digits)
        z=rho.trace();rho/=z
        cms=[]
        for buf in (1,2):
            left=(L-2-buf)//2;ends=list(range(left,left+buf+2))
            subsets=(ends[:-1],ends[1:],ends[1:-1],ends)
            ab,bc,b,abc=(entropy(local_marginal(rho,reg),digits) for reg in subsets)
            cms.append(ab+bc-b-abc)
        kM=(cms[0]/cms[1]).ln()
        out={}
        def evolved(a,b,site,p):
            ar=right_pauli(a,site,p);br=right_pauli(b,site,p)
            return ar@a.T+br@b.T,br@a.T-ar@b.T
        # qWq at t=0 uses directly expanded exp(-beta H/4).
        quarter=moments(L,beta,D(0),digits)[-2]
        for p in ('X','Z'):
            cache={}
            for x in distances:
                v=(L-1-x)//2;w=v+x
                if w not in cache:
                    cache[w]=(evolved(re,im,w,p),evolved(co,si,w,p),
                              right_pauli(quarter,w,p)@quarter.T)
                (ar,ai),(wr,wi),a0=cache[w]
                mr=right_pauli(ar,v,p);mi=right_pauli(ai,v,p);m0=right_pauli(a0,v,p)
                raw=((mr*mr.T).sum()-(mi*mi.T).sum())/z
                base=(m0*m0.T).sum()/z
                aw=right_pauli(half,w,p);av=right_pauli(half,v,p)
                disc=(aw*aw.T).sum()*(av*av.T).sum()/z**2
                pr=right_pauli(wr,v,p);pi=right_pauli(wi,v,p)
                cr=(pr-pr.T)@half;ci=(pi+pi.T)@half
                c=((cr*cr).sum()+(ci*ci).sum())/(2*z)
                out[p+p,x]=dict(C=c,G_delta=base-raw,G_F=disc-raw,D=(base-raw)/base,
                                 raw=raw,base=base,static_rate=kM,CMI_b1=cms[0],CMI_b2=cms[1])
        return out


def run(out,smoke):
    cfg=json.loads((ROOT/'configs/markov_ratio_fixed_s.json').read_text())
    if smoke:cfg.update(cfg['smoke'])
    xs=cfg['distances'];L=cfg['L']
    with (out/'data/clock_local.csv').open('w',newline='') as f:
        cols='L beta s x x_next probe signal value next_value abs_precision_change CMI_b1 CMI_b2 static_kappa kappa_local R_local branch precision_low precision_high'.split()
        wr=csv.DictWriter(f,cols,lineterminator='\n');wr.writeheader()
        for value in cfg['betas']:
            beta=D(value);s=D(cfg['s'])
            digits=[(4*max(xs)+2)*int(-beta.log10())+e for e in cfg['extra_digits']]
            low,hi=[thermal_data(L,beta,s,nd,xs) for nd in digits]
            for probe in cfg['probes']:
                for x in xs[:-1]:
                    r=hi[probe,x];q=hi[probe,x+1]
                    for name in ('C','G_F','G_delta','D'):
                        a,b=r[name],q[name]
                        same=a*b>0
                        k=(abs(a)/abs(b)).ln() if same else None
                        ratio=r['static_rate']/k if same and k>0 else ''
                        err=max(abs(a-low[probe,x][name]),abs(b-low[probe,x+1][name]))
                        assert err<min(abs(a),abs(b))*D('1e-8'), (probe,x,name,beta,err)
                        wr.writerow(dict(L=L,beta=beta,s=s,x=x,x_next=x+1,probe=probe,signal=name,
                            value=a,next_value=b,abs_precision_change=err,CMI_b1=r['CMI_b1'],CMI_b2=r['CMI_b2'],
                            static_kappa=r['static_rate'],kappa_local=k if same else '',R_local=ratio,
                            branch=('positive' if a>0 else 'negative') if same else 'different signs',
                            precision_low=digits[0],precision_high=digits[1]))
            print('Checked fixed modular clock at beta',value,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'results/markov_ratio')
    p.add_argument('--smoke',action='store_true');a=p.parse_args();run(a.out,a.smoke)
