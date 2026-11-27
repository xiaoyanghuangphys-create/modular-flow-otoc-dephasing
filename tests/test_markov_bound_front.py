import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from markov_bound_fit import analyze, synthetic
from modular_otoc.markov_front import (contour_diagnostics, distance_windows, first_run,
                                       fit_window, sample_mask, threshold_rows)

CFG=json.loads((ROOT/'configs/markov_bound_fit.json').read_text())


def test_all_calibration_families_and_separate_cmi():
    rows,stat=synthetic(CFG)
    _,_,_,result=analyze(rows,CFG)
    positive={r['model']:r for r in result if r['status']=='credible_finite_size_front'}
    assert set(positive)=={'synthetic_exp_below','synthetic_exp_above'}
    for key in positive:
        r=positive[key]
        assert r['kappa']==pytest.approx(.55,rel=.001)
        assert r['lam']==pytest.approx(1.7,rel=.001)
        khat=np.mean([v['fit_kappa_M'] for v in stat if 'synthetic_'+v['model']==key])
        assert (khat/r['kappa']>1)==key.endswith('above')
    assert all(r['status']=='no_exponential_regime_in_windows' for r in result if r['model'] not in positive)


def test_reversal_signed_floor_and_duplicate_distances():
    mask=np.array([0,1,1,0,1],bool)
    np.testing.assert_array_equal(first_run(mask),[1,2])
    s=np.arange(5.)
    vals=np.array([[0,1,-1,1,1.]])
    pf=np.zeros_like(vals)
    np.testing.assert_array_equal(sample_mask(vals,pf,s,s,.1,10,0,4,10)[0],[False,True,False,False,False])
    assert len(list(distance_windows(np.arange(1,5))))==2
    assert not sample_mask(vals,np.ones_like(vals),s,s,.1,10,0,4,10).any()


def test_full_brackets_and_shift():
    s=np.arange(0,10.01,.01);x=np.arange(1,7)
    v=np.exp(.9*s[None,:]-.4*x[:,None]-6)
    levels=[.005,.01,.03]
    rr=threshold_rows(x,s,v,np.zeros_like(v),levels,10)
    for r in rr:
        assert r['status']=='grid_bracket'
        truth=(np.log(r['eta'])+.4*r['x']+6)/.9
        assert r['lo']<=truth<=r['hi']
    d=contour_diagnostics(rr,.9,.4,set(x),[min(levels),max(levels)])
    assert d['contours']==3 and max(d['velocity_err'],d['shift_err'])<.02


def test_clock_rescaling_changes_only_lambda():
    x=np.arange(1,6);t=np.arange(0,6.01,.08)
    v=8e-6*np.exp(1.7*t[None,:]-.55*x[:,None])
    args=(x,t,t,v,np.zeros_like(v),[1e-6,.01],[.5,4],CFG)
    a,_=fit_window(*args)
    b,_=fit_window(x,t/.2,*args[2:])
    assert a['accepted'] and b['accepted']
    assert a['kappa']==pytest.approx(b['kappa'])
    assert b['lam']==pytest.approx(a['lam']*.2)
