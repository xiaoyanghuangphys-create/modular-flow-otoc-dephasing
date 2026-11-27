"""Geometries, product references and phase diagnostics for global even-sector strings."""
from dataclasses import dataclass

import numpy as np

from .dynamics import orbit_representatives, quantiles, top_curvature_share
from .probabilities import interval_mask


@dataclass(frozen=True)
class Probe:
    family: str
    placement: str
    r: int
    w0: int
    w1: int
    v0: int
    v1: int

    @property
    def masks(self):
        return interval_mask(self.w0,self.w1), interval_mask(self.v0,self.v1)


def geometries(length, boundary=False, fixed_union=6, min_padding=1):
    """r indexes one segment of the 3r hull; fixed-union control instead uses r=0."""
    if min_padding < 1:
        raise ValueError("centered strings require positive exterior padding")
    for place in (("center","left") if boundary else ("center",)):
        for r in range(1, (length-1-2*min_padding)//3 + 1):
            n=3*r
            middle=(n+1)//2
            families = [
                ("local", (0,1,n-1,n)),
                ("one_overlap",(n//2,n//2+1,0,n)),
                ("interlaced",(0,2*r,r,n)),
                ("nested",(0,n,r,2*r)),
                ("noninterlaced",(0,r,2*r,n)),
                ("fixed_overlap",(0,middle,middle-1,n))]
            x=(length-1-n)//2 if place=="center" else 0
            for name, endpoints in families:
                yield Probe(name,place,r,*(x+v for v in endpoints))
        if fixed_union + 1 + 2*min_padding <= length:
            x = (length-1-fixed_union)//2 if place=="center" else 0
            for k in range(fixed_union+1):
                u = (fixed_union+k)//2
                yield Probe("fixed_union",place,0,x,x+u,x+u-k,x+fixed_union)


def product_fields(length,p,alpha):
    """Cut means and fields of the product law matching every one-cut marginal."""
    log_mu=np.zeros(length-1)
    if p == 0.5:
        return log_mu,log_mu.copy()
    for i in range(length-1):
        for j in range(i+1,length):
            log_mu[i:j] += np.log1p(-2*p/(j-i)**alpha)
    mu=np.exp(log_mu)
    return mu,np.arctanh(mu)


def product_phase(q,mask,h):
    phase=np.zeros(len(q))
    for j in range(len(h)):
        if (mask >> j) & 1:
            phase -= 4*h[j]*(1-2*((q >> j) & 1))
    return phase


def diagnostics(prob, spec, a,b,h,mu):
    """Covariances under identical orbit weights and independent external predictions."""
    i=np.arange(len(h))
    shared=((a & b) >> i) & 1
    h0=h[shared.astype(bool)]
    mu0=mu[shared.astype(bool)]
    chi_prod=16*((h0*mu0).sum()**2+np.sum(h0**2*(1-mu0**2)))
    item=dict(product_chi=chi_prod, product_reg_chi=16*np.sum(h0**2))
    q=orbit_representatives(len(prob),a,b)
    ref=product_phase(q,a & b,h)
    residual=spec.delta-ref
    mag=np.abs(spec.delta)
    mag_order=np.argsort(mag,kind="stable")
    v=mag[mag_order]
    for tag,mass,signed_mass in (("reg",spec.reg_mass,np.zeros_like(spec.reg_mass)),
                                 ("state",spec.p_mass,spec.p_plus-spec.p_minus)):
        weight=mass.sum()
        mean=(signed_mass*spec.delta).sum()/weight
        m2=np.sum(mass*spec.delta**2)/weight
        m3=np.sum(signed_mass*spec.delta**3)/weight
        m4=np.sum(mass*spec.delta**4)/weight
        variance=m2-mean**2
        central4=m4-4*mean*m3+6*mean**2*m2-3*mean**4
        ref_mean=np.sum(signed_mass*ref)/weight
        res_mean=np.sum(signed_mass*residual)/weight
        cross=np.sum(mass*ref*residual)/weight
        mm=mass[mag_order]
        cdf=np.cumsum(mm)
        levels=[.1,.5,.9,.99]
        qs=v[np.minimum(np.searchsorted(cdf,np.array(levels)*cdf[-1]),len(v)-1)]
        signed=np.concatenate([spec.delta,-spec.delta])
        signed_w=(np.tile(mass*.5,2) if tag=="reg" else np.concatenate((spec.p_plus,spec.p_minus)))
        signed_qs=quantiles(signed,signed_w,levels)
        item.update({f"{tag}_{k}":val for k,val in dict(
            mean=mean, m2=m2, m4=m4, variance=variance, kappa4=central4-3*variance**2,
            excess=m4/m2**2-3 if m2 else np.nan,
            ref_m2=np.sum(mass*ref**2)/weight, residual_m2=np.sum(mass*residual**2)/weight,
            cross_moment=cross, ref_mean=ref_mean, residual_mean=res_mean, covariance=cross-ref_mean*res_mean,
            top1=top_curvature_share(mag,mass),
            **{f"abs_q{int(100*f)}":z for f,z in zip(levels,qs)},
            **{f"signed_q{int(100*f)}":z for f,z in zip(levels,signed_qs)}).items()})
    return item,ref
