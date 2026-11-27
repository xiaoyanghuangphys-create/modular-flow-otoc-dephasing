"""Independent check of the lossless signed-law exporter and canonical byte order."""
import csv
import hashlib
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

from modular_otoc.dynamics import PairSpectrum
from modular_otoc.probabilities import probabilities


def test_census_and_export_reproduce_signed_four_corner_moments(tmp_path):
    script=Path(__file__).resolve().parents[1]/"scripts/transition_spectra.py"
    data=tmp_path/"data"
    data.mkdir()
    L,p,alpha=5,.18,1.75
    prob=probabilities(L,p,alpha)
    q=np.arange(len(prob))
    packed={}
    rows=[]
    for n,(a,b) in enumerate([(3,6),(7,7)]):
        s=PairSpectrum.from_probabilities(prob,a,b)
        rows.append(dict(row=n,L=L,p=p,alpha=alpha,mask_w=a,mask_v=b,r=1,family="test",
                         placement="center",full_spectrum_saved=1,baseline=s.baseline,
                         chi=s.chi,chi_reg=s.chi_reg))
        packed[f"row_{n}"]=np.vstack([s.delta,s.p_plus,s.p_minus,s.reg_mass])
    np.savez(data/"pl_spectra.npz",labels=["delta","p_plus","p_minus","reg_mass"],**packed)
    with (data/"pl_summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0])); writer.writeheader(); writer.writerows(rows)
    subprocess.run([sys.executable,script,"--out",tmp_path],check=True,capture_output=True)
    with (data/"pl_spectrum_index.csv").open() as f:
        index=list(csv.DictReader(f))
    for n,(a,b) in enumerate([(3,6),(7,7)]):
        dst=tmp_path/f"actual{n}.npz"
        subprocess.run([sys.executable,script,"--out",tmp_path,"--export",f"main:{n}",
                        "--file",dst],check=True,capture_output=True)
        with np.load(dst) as saved:
            fields=[saved[k] for k in ("phase","state_weight","regulated_weight")]
        byte_series=b"".join(struct.pack("<d",float(v)) for field in fields for v in field)
        assert hashlib.sha256(byte_series).hexdigest()==index[n]["sha256"]
        d,state,reg=fields
        exact=np.log(prob[q^a])+np.log(prob[q^b])-np.log(prob)-np.log(prob[q^a^b])
        w=(prob*prob[q^a]*prob[q^b]*prob[q^a^b])**.25
        for t in [.17,1.5,4.5]:
            np.testing.assert_allclose(np.sum(state*np.exp(1j*t*d)),np.sum(prob*np.exp(1j*t*exact)),atol=3e-14)
            np.testing.assert_allclose(np.sum(reg*np.exp(1j*t*d)),np.sum(w*np.exp(1j*t*exact))/w.sum(),atol=3e-14)
