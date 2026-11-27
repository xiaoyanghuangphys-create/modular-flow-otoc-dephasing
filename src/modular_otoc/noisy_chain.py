"""Depth-two non-Clifford state preparation and physical site depolarization."""
import numpy as np


def onsite(psi,i,matrix):
    indices=np.arange(len(psi))
    lo=indices[(indices & (1<<i))==0]
    hi=lo | (1<<i)
    a,b=psi[lo],psi[hi]
    psi[lo]=matrix[0,0]*a+matrix[0,1]*b
    psi[hi]=matrix[1,0]*a+matrix[1,1]*b


def ry(angle):
    c,s=np.cos(angle/2),np.sin(angle/2)
    return np.array([[c,-s],[s,c]])


def circuit_vector(L,cfg):
    if L<1: raise ValueError("Need a positive chain length")
    state=np.zeros(1<<L,dtype=complex)
    state[0]=1.
    sites=np.arange(len(state))
    for i in range(L):
        onsite(state,i,ry(cfg["input_y"]))
    def entangle(start,angle):
        for i in range(start,L-1,2):
            zz=1-2*(((sites>>i)^(sites>>(i+1))) & 1)
            state[:] *= np.exp(-1j*angle*zz)
    entangle(0,cfg["even_angle"])
    for i in range(L):
        rz=np.diag(np.exp(np.array([-1j,1j])*cfg["local_z"]/2))
        onsite(state,i,ry(cfg["local_y"])@rz)
    entangle(1,cfg["odd_angle"])
    return state


def local_noise(rho, site, strength):
    """(1-strength) rho + strength I_i/2 (x) Tr_i(rho)."""
    if not 0<=strength<=1: raise ValueError("noise must be a probability")
    ids=np.arange(len(rho))
    lo=ids[(ids&(1<<site))==0]
    hi=lo|(1<<site)
    low,high=np.ix_(lo,lo),np.ix_(hi,hi)
    replacement=.5*strength*(rho[low]+rho[high])
    new=(1-strength)*rho
    new[low]+=replacement
    new[high]+=replacement
    return new


def noisy_state(L,noise,cfg):
    psi=circuit_vector(L,cfg)
    rho=np.outer(psi,psi.conj())
    for site in range(L):
        rho=local_noise(rho,site,noise)
    return rho
