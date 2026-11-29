"""Exact projected-block traces for like X or Z thermal probes in a large dense chain."""
import numpy as np


def real_kernel(u,weights):
    return (u*weights)@u.T


def real_blocks(matrix,site,species):
    """Return diagonal Pauli blocks of a real symmetric thermal matrix."""
    a=np.flatnonzero((np.arange(len(matrix))&(1<<site))==0);b=a^(1<<site)
    aa=matrix[np.ix_(a,a)]
    bb=matrix[np.ix_(b,b)]
    if species=='Z':return aa,bb
    ab=matrix[np.ix_(a,b)]
    return .5*(aa+bb+ab+ab.T),.5*(aa+bb-ab-ab.T)


def cross_block(matrix,site,species):
    a=np.flatnonzero((np.arange(len(matrix))&(1<<site))==0);b=a^(1<<site)
    ab=matrix[np.ix_(a,b)]
    if species=='Z':return ab
    return .5*(matrix[np.ix_(a,a)]-matrix[np.ix_(b,b)]+ab.T-ab)


def unitary_blocks(matrix,iw,iv,species):
    """Blocks U_{+,+} and U_{-,+} in independently chosen row/column Pauli bases."""
    a=np.flatnonzero((np.arange(len(matrix))&(1<<iv))==0);b=a^(1<<iv)
    i=np.flatnonzero((np.arange(len(matrix))&(1<<iw))==0)
    ai=matrix[np.ix_(a,i)]
    bi=matrix[np.ix_(b,i)]
    if species=='Z':return ai,bi
    j=i^(1<<iw)
    ai+=matrix[np.ix_(a,j)]
    bi+=matrix[np.ix_(b,j)]
    return .5*(ai+bi),.5*(ai-bi)


def projected_w(ur,ui,iw,iv,species,cross=None):
    """Compute P+^V U W U* P-^V using the two half-dimension subspaces."""
    a,c=unitary_blocks(ur,iw,iv,species)
    b,d=unitary_blocks(ui,iw,iv,species)
    ac=a@c.T
    bd=b@d.T
    imag=2*((a+b)@(c-d).T-ac+bd)
    real=2*(ac+bd)
    if cross is not None:real-=cross
    return real,imag


def frob2(z):
    return np.einsum('ij,ij->',z,z)


def half_grams(real,imag):
    return real@real.T+imag@imag.T,real.T@real+imag.T@imag


def weighted_commutator(gram,thermal):
    return 2*sum(np.einsum('ij,ij->',g,h) for g,h in zip(gram,thermal))
