from fractions import Fraction as F
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from markov_ratio_compare import classify, model_predictions, uniform_bound
from markov_ratio_clock_series import coefficients


@pytest.mark.parametrize('model', ['proportional','power','offset_power','finite_beta','finite_beta2'])
def test_temperature_relations_recover_exact_training_family(model):
    b=np.geomspace(.015,2,16); x=1/(5+np.log(1+1/b))
    xt=x[::3]; bt=b[::3]
    fun={
        'proportional':lambda x,b:2.3*x,'power':lambda x,b:1.7*x**.72,
        'offset_power':lambda x,b:.16+1.1*x**1.3,'finite_beta':lambda x,b:.3+.12*b,
        'finite_beta2':lambda x,b:.8-.12*b**2,
    }[model]
    pred,_=model_predictions(model,x,b,fun(x,b),xt,bt)
    np.testing.assert_allclose(pred,fun(xt,bt),rtol=2e-5)


def test_overlapping_window_classifications():
    assert classify([1,1.001,1.0004,.9999])=='constant within tolerance'
    assert classify([.1,.2,.19,.4])=='nonmonotonic'
    assert classify([.2,.3])=='unresolved'


def test_uniform_bound_uses_cluster_weight_and_decreases_at_high_t():
    for b in [1e-6,1e-5,1e-4]:
        mu,xi,pref=uniform_bound(b)
        assert xi>0 and pref>0
        bj=b*3.55
        assert 9*bj*np.exp(bj+mu+np.log(2)+1)==pytest.approx(1/16)
    assert uniform_bound(1e-6)[1]<uniform_bound(1e-4)[1]
    assert np.isnan(uniform_bound(.1)[0])


@pytest.mark.parametrize(('probe','x','power','sign'),[('XX',2,6,1),('ZZ',2,10,1),('ZZ',3,13,-1)])
def test_fixed_modular_regulated_loss_starts_at_exact_power(probe,x,power,sign):
    rows=list(coefficients(x+1,x,probe,[F(1)],power))
    loss=next(c for s,g,c in rows if g=='G_delta')
    assert all(v==0 for v in loss[:power])
    assert sign*loss[power]>0


def test_same_state_clock_comparison_uses_static_and_dynamic_at_one_temperature():
    from decimal import Decimal as D
    from markov_ratio_fixed_s import thermal_data
    b=D('.0001')
    result=thermal_data(4,b,D(1),52,[1,2])
    left,right=result['XX',1],result['XX',2]
    assert float(left['CMI_b1']/b**6)==pytest.approx(.049,rel=1e-6)
    assert float(left['CMI_b2']/b**10)==pytest.approx(.0046305,rel=1e-6)
    assert float(right['C']/b**6)==pytest.approx(3.92,rel=1e-6)
    assert float(right['G_delta']/b**6)==pytest.approx(6.3546875,rel=1e-6)
