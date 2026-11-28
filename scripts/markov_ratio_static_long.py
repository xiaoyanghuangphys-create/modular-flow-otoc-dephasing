"""Supplemental direct long-buffer tilted Gibbs measurements at the hot endpoint."""
import argparse, json, math, resource, sys, time
from decimal import Decimal,localcontext
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from modular_otoc.ratio_static import (FixedRightMatrix,evaluate_marginal,leading_coefficient,
                                      local_marginal,order_for,precision_for,reduced_moments)
from markov_ratio_static import row
from markov_bound_static import save


def reflection_blocks(matrix):
    """Exact similarity reduction for a reflection-symmetric spin marginal."""
    n=len(matrix)
    flip=[int(format(i,f'0{n.bit_length()-1}b')[::-1],2) for i in range(n)]
    if not np.array_equal(matrix,matrix[np.ix_(flip,flip)]):
        return [matrix]
    blocks=[]
    for sign in (1,-1):
        reps=[i for i in range(n) if i<flip[i] or (sign==1 and i==flip[i])]
        if not reps:continue
        # Each orbit basis vector is |i>+sign*|flip(i)> (fixed orbits use |i>).
        block=matrix[np.ix_(reps,reps)].copy()
        for j,q in enumerate(reps):
            if q!=flip[q]:block[:,j]+=sign*matrix[reps,flip[q]]
        blocks.append(block)
    return blocks


def trace_deficit(block,digits,radius):
    """-Tr[(I-E)log(I-E)]; use a square-root number of matrix products."""
    n=len(block)
    bits=math.ceil(math.log2(10)*(digits+7)); scale=1<<bits
    E=[[int(v*scale) for v in row] for row in block]
    cutoff=2
    while radius**(cutoff+1)/((1-radius)*cutoff*(cutoff+1))>10**(-digits-1):cutoff+=1
    width=max(2,math.isqrt(cutoff))
    right=FixedRightMatrix(E,bits)
    small=[None,E]
    for j in range(2,width+1):small.append(right.multiply(small[-1]))
    big_right=FixedRightMatrix(small[width],bits)
    def trace(X):return sum(X[i][i] for i in range(n))
    def frob_trace(X,Y):return sum(sum(a*b for a,b in zip(row,col)) for row,col in zip(X,zip(*Y)))
    accum=Decimal(trace(E))/scale
    for k in range(2,width+1):
        accum-=Decimal(trace(small[k]))/(scale*k*(k-1))
    big=small[-1];base=width
    while base<cutoff:
        for j in range(1,min(width,cutoff-base)+1):
            k=base+j
            accum-=Decimal(frob_trace(big,small[j]))/(scale**2*k*(k-1))
        base+=width
        if base<cutoff:big=big_right.multiply(big)
    return accum


def block_entropy(rho,digits):
    """Separate the exact spin-reflection sectors wherever the interval permits."""
    d=len(rho)
    E=np.eye(d,dtype=int)-d*rho
    # The row norm of the original symmetric E is a certified bound on its
    # spectral radius, valid also in both invariant blocks. The tiny margin
    # exceeds rounding in conversion of this scalar to a binary float.
    radius=float(max(sum(abs(v) for v in row) for row in E))*(1+1e-12)+1e-16
    if radius>=.9:raise ValueError("Supplemental high-temperature entropy convergence too slow")
    return Decimal(d).ln()+sum(trace_deficit(z,digits,radius) for z in reflection_blocks(E))/d


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    cfg=json.loads((ROOT/'configs/markov_ratio_static_long.json').read_text())
    L,width,bs=(cfg['smoke']['L'],cfg['smoke']['width'],cfg['smoke']['buffers']) if args.smoke else (cfg['L'],cfg['window_width'],cfg['buffers'])
    be=cfg['beta'];start=time.perf_counter();guard=cfg['extra_digits']
    levels=[precision_for(be,max(bs),e) for e in guard];orders=[order_for(L,be,d+4) for d in levels]
    moments=reduced_moments(L,width,max(orders));results=[];left=(L-width)//2
    for digits,k in zip(levels,orders):
        with localcontext() as ctx:
            ctx.prec=digits+12
            rho=evaluate_marginal(moments,L,be,k,digits)
            cache={}
            def S(sites):
                sites=tuple(sites)
                if sites not in cache:
                    print('Entropy',digits,'digits;',len(sites),'sites',flush=True)
                    cache[sites]=block_entropy(local_marginal(rho,sites),digits)
                return cache[sites]
            values={}
            for b in bs:
                l=(L-b-2)//2-left;A=(l,);B=tuple(range(l+1,l+1+b));C=(l+b+1,)
                values[b]=(S(A+B)+S(B+C)-S(B)-S(A+B+C),S(A)+S(C)-S(A+C))
            results.append(values)
    rows=[]
    for b in bs:
        l=(L-b-2)//2;g=dict(geometry='G2_1',a=1,b=b,c=1,left=l,right=L-l-b-2)
        v,mi=results[-1][b];coarse,cmi=results[0][b]
        error=max(abs(v-coarse),Decimal(10)**(-levels[0]+1))
        r=row('tilted',be,L,g,'blocked_integer_moments_decimal',error,v,mi,levels[-1],orders[-1])
        r.update(coarse_CMI=coarse,coarse_MI=cmi,coarse_digits=levels[0],coarse_order=orders[0],mi_error=max(error,abs(mi-cmi)),
                 observed_over_exact_leading=float(v)/float(leading_coefficient(b))/be**(4*b+2))
        r['resolved']=int(v>0 and error/v<Decimal(str(cfg['maximum_relative_change'])))
        rows.append(r)
    (args.out/'data').mkdir(exist_ok=True,parents=True);(args.out/'logs').mkdir(exist_ok=True,parents=True)
    save(args.out/'data/static_long.csv',rows)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
    (args.out/'logs/static_long.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,peak_MiB=rss,smoke=args.smoke),indent=2)+'\n')

if __name__=='__main__':main()
