"""Stable physical CMI and two-spin MI for the open integrable control."""
import numpy as np
from scipy.special import xlogy
from modular_otoc.markov_gaussian import covariance, gaussian_cmi, spin_pair_density, uniform_rate_bound, exact_markov_rate
from modular_otoc.markov_static import reduced_density


def spin_mi(rho):
    # Product comparison through the entropy identity. Report the cancellation
    # floor separately; a failed difference provides no spin-MI rate.
    def entropy(d):
        v=np.linalg.eigvalsh(d);return -xlogy(v,v).sum()
    return entropy(reduced_density(rho,[0]))+entropy(reduced_density(rho,[1]))-entropy(rho)


def calculate(cfg):
    rows=[]
    for L in cfg["ff_sizes"]:
        for beta in cfg["ff_betas"]:
            m=covariance(L,beta,cfg["gx"],12)
            check=covariance(L,beta,cfg["gx"],8)
            for w in cfg["ff_end_widths"]:
                for b in range(1,min(L-2-2*w,cfg["ff_max_buffer"])+1):
                    left=(L-b-2*w)//2
                    inputs=(left,w,b,w)
                    cmi=gaussian_cmi(m,*inputs,cfg["quadrature"][-1])
                    coarse=gaussian_cmi(check,*inputs,cfg["quadrature"][0])
                    diff=abs(cmi-coarse)
                    floor=max(4*diff,64*np.finfo(float).eps*cmi,1e-270)
                    mi=spin_mi(spin_pair_density(m,left,left+b+1)) if w==1 else np.nan
                    rows.append(dict(model="integrable",param=f"beta={beta:g}",L=L,
                             geometry=f"G2_{w}",a=w,b=b,c=w,left=left,right=L-b-2*w-left,
                             MI=mi,CMI=cmi,floor=floor,CMI_resolved=int(cmi>floor),
                             x_support=b+1,method="Majorana_Schur",check_CMI=coarse,
                             MI_floor=1e-13,uniform_kappa_lower=uniform_rate_bound(beta,cfg["gx"]),
                             exact_kappa=exact_markov_rate(beta,cfg["gx"]),exact_xi=1/exact_markov_rate(beta,cfg["gx"])))
        print("Majorana Gibbs CMI complete",L,flush=True)
    return rows
