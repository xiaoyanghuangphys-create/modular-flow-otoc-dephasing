"""Exact rational Taylor coefficients at fixed modular time in finite tilted Ising chains."""
import argparse
import csv
from fractions import Fraction as F
from math import comb, factorial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def hamiltonian_parts(L, conjugations=()):
    """Integer 20 H, conjugated by a Pauli string; same bit order as the ED backend."""
    states = np.arange(2**L)
    z = 1 - 2 * ((states[:, None] >> np.arange(L)) & 1)
    flip = np.full(L, 21, dtype=int)
    for site, species in conjugations:
        if species in 'XY':
            z[:, site] *= -1
        if species in 'YZ':
            flip[site] *= -1
    diagonal = 20 * (z[:, 1:] * z[:, :-1]).sum(axis=1) + 10 * z.sum(axis=1)
    return diagonal.astype(object), flip.tolist(), [states ^ (1 << i) for i in range(L)]


def left_apply(parts, a):
    diagonal, strengths, flips = parts
    out = diagonal[:, None] * a
    for weight, index in zip(strengths, flips):
        out += weight * a[index]
    return out


def conjugate(a, ops):
    indices = np.arange(len(a))
    perm = indices.copy()
    signs = np.ones(len(a), dtype=int)
    for site, species in ops:
        if species in 'XY':
            perm ^= 1 << site
        if species in 'YZ':
            signs *= 1 - 2 * ((indices >> site) & 1)
    return signs[:, None] * a[np.ix_(perm, perm)] * signs[None, :]


def derivative_matrices(L, w, degree, multiplier, phase):
    """Derivatives of exp[(r-iq)y 20H] exp[(r+iq)y 20WHW], y=beta/80."""
    h, hw = hamiltonian_parts(L), hamiltonian_parts(L, w)
    real, imag = np.eye(2**L, dtype=object), np.zeros((2**L, 2**L), dtype=object)
    terms = [(real, imag)]
    for _ in range(degree):
        left = left_apply(h, real)
        right = left_apply(hw, real.T).T
        if phase:
            left_i = left_apply(h, imag)
            right_i = left_apply(hw, imag.T).T
            real = multiplier * (left + right) + phase * (left_i - right_i)
            imag = multiplier * (left_i + right_i) + phase * (right - left)
        else:
            real = multiplier * (left + right)
        terms.append((real, imag))
    return terms


def partition_or_affinity(L, w, degree):
    terms = derivative_matrices(L, w, degree, -2, 0)
    return [F(int(a.trace()), 2**L * factorial(k) * 80**k) for k, (a, _) in enumerate(terms)]


def four_point(L, w, v, degree, s):
    phase = 4 * s
    if phase.denominator != 1:
        raise ValueError('4s must be an integer for this integer scaling')
    terms = derivative_matrices(L, w, degree, -1, int(phase))
    rotated = [(conjugate(r,w+v).T,conjugate(i,w+v).T) for r,i in terms]
    coeffs = []
    for k in range(degree + 1):
        summed = 0
        for m in range(k + 1):
            a, b = terms[m]
            c, d = rotated[k-m]
            summed += comb(k,m) * ((a*c).sum() - (b*d).sum())
        coeffs.append(F(int(summed), 2**L * factorial(k) * 80**k))
    return coeffs


def divide(num, den):
    out = []
    for k, value in enumerate(num):
        out.append((value - sum(den[j] * out[k-j] for j in range(1,k+1))) / den[0])
    return out


def product(a, b):
    return [sum(a[i] * b[k-i] for i in range(k+1)) for k in range(len(a))]


def coefficients(L, x, species, times, degree):
    left = (L - 1 - x) // 2
    w, v = [(left+x, species[0])], [(left, species[1])]
    z = partition_or_affinity(L, [], degree)
    aw = divide(partition_or_affinity(L,w,degree), z)
    av = divide(partition_or_affinity(L,v,degree), z)
    disc = product(aw,av)
    base = divide(four_point(L,w,v,degree,F(0)), z)
    for s in times:
        raw = base if not s else divide(four_point(L,w,v,degree,s), z)
        gf = [a-b for a,b in zip(disc,raw)]
        loss = [a-b for a,b in zip(base,raw)]
        for sig,coef in [('G_F',gf),('G_delta',loss)]:
            yield s,sig,coef


def run(out, smoke):
    target = out/'data'; target.mkdir(parents=True, exist_ok=True)
    fields = 'L x b probe w_site v_site s signal power coeff numerator denominator first_nonzero method'.split()
    with (target/'clock_series.csv').open('w',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=fields,lineterminator='\n')
        writer.writeheader()
        for x in range(1, 3 if smoke else 7):
            for L in ([x+1,x+3] if x<=(1 if smoke else 4) else [x+1]):
                for probe in (['XX','ZZ','ZX','XZ','YY'] if x<=2 else ['XX','ZZ']):
                    n = 2*x-1+probe.count('Z')
                    degree = 2*n+2
                    times = [F(0),F(1)] if smoke else [F(0),F(1,2),F(1),F(2)]
                    if x >= 5:
                        times = [F(0), F(1)]
                    left = (L-1-x)//2
                    for s,sig,cs in coefficients(L,x,probe,times,degree):
                        nz = next((k for k,v in enumerate(cs) if v),None)
                        for k,c in enumerate(cs):
                            writer.writerow(dict(L=L,x=x,b=x-1,probe=probe,w_site=left+x,v_site=left,s=float(s),
                                signal=sig,power=k,coeff=float(c),numerator=c.numerator,denominator=c.denominator,
                                first_nonzero=int(nz==k),method='exact integer Hamiltonian series'))
                    for s in times:
                        c = F(2**(2*n+1),factorial(n)**2)*F(21,20)**(2*(n-x))*s**(2*n)
                        writer.writerow(dict(L=L,x=x,b=x-1,probe=probe,w_site=left+x,v_site=left,s=float(s),
                            signal='C',power=2*n,coeff=float(c),numerator=c.numerator,denominator=c.denominator,
                            first_nonzero=int(bool(c)),method='shortest nested-commutator path'))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results/markov_ratio')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    run(args.out,args.smoke)
