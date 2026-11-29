"""Regression checks for the train/holdout estimator and same-cell clock comparisons."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import markov_ratio_fit as analysis


def grid(beta, grid, native, x, values, probe='XX'):
    raw={sig:values.copy() for sig in analysis.SIGNALS}
    raw['floor']=np.full_like(values,1e-13)
    raw['base']=np.ones_like(values)
    return analysis.Grid(dict(source='new',L=8,probe=probe,placement='center',beta=beta,grid=grid),np.asarray(x),native,raw)


class Buffer:
    def __init__(self):
        self.rows=[]

    def put(self,row):
        self.rows.append(row)


def test_coordinate_codec_reproduces_held_out_holes():
    d=np.array([0,0,0,1,1,1]);j=np.array([2,3,7,0,2,3])
    assert analysis.ranges(d,j,np.array([4,5]))=='4:2-3,7;5:0,2-3'


def test_time_rescaling_and_exact_plane_fit():
    x=np.arange(2,6);t=np.arange(0,4.01,.05);beta=1e-6
    field=1.5e-4*np.exp(1.4*t-.55*x[:,None])
    g=grid(beta,'physical',t,x,field)
    ix=np.arange(len(x))
    band=[1e-6,1e-1];win=[.5,4]
    v,f=g.signal('G_F')
    r=analysis.plane(g,ix,v,f,band,analysis.window_selection(g,v,f,band,'physical',win),[],
                     dict(signal='G_F',clock='physical',win_lo=.5,win_hi=4))
    assert np.isclose(r['kappa'],.55) and np.isclose(r['lambda_t'],1.4)
    assert np.isclose(r['lambda_s'],beta*1.4)
    assert r['clock_kappa_difference']<1e-11
    assert r['clock_relative_lambda_difference']<1e-12
    assert r['cell_ranges']!=r['train_ranges'] and '5:' not in r['train_ranges']


def test_common_bands_share_cells_even_with_beta_specific_holes():
    x=np.arange(2,6);t=np.arange(.25,4.01,.05)
    samples=[]
    for i,beta in enumerate([.01,.02,.05]):
        g=1.5e-4*np.exp(1.4*t-.6*x[:,None])
        g[:,6+i]=0.
        samples.append(grid(beta,'physical',t,x,g))
    sink=Buffer();analysis.common(samples,sink)
    cases=[r for r in sink.rows if r['signal']=='G_F' and r['clock']=='physical' and r['win_lo']==.5 and
           r['win_hi']==4 and r['band_lo']==1e-5 and r['selection']=='common_hot']
    assert len(cases)==3 and len({r['cohort_betas'] for r in cases})==1
    assert all(r['points']==cases[0]['points'] for r in cases)
    assert len({r.get('cell_ranges') for r in cases})==1


def test_signed_lobes_and_baseline_floor():
    x=np.arange(2,6);t=np.array([1.,2.,3.,4.])
    v=np.tile([1e-4,-1e-4,1e-4,1e-4],(4,1))
    g=grid(.2,'physical',t,x,v)
    a,f=g.signal('G_F')
    m=analysis.window_selection(g,a,f,[1e-5,.1],'physical',[1,4])
    assert np.array_equal(np.flatnonzero(m[0]),[0])
    a,f=g.signal('minus_G_F')
    assert np.array_equal(np.flatnonzero(analysis.window_selection(g,a,f,[1e-5,.1],'physical',[1,4])[0]),[1])
    g.data['base'][0,0]=0
    assert np.isinf(g.signal('D')[1][0,0])


def test_independent_synthetic_controls(tmp_path):
    cases=analysis.calibrate(tmp_path)
    ratios=[r['ratio'] for r in cases if r['status']=='credible_finite_size_front']
    assert len(ratios)==2 and min(ratios)<1<max(ratios)
    assert next(r for r in cases if r['model']=='synthetic_curved')['status']=='no_exponential_regime_in_windows'


def test_common_first_thermal_derivative_including_quarter_powers():
    from scipy.linalg import eigh, expm
    from modular_otoc.quantum_flow import ising_hamiltonian, pauli
    L=3;H=ising_hamiltonian(L);E,U=eigh(H);w=pauli(L,2,'X');v=pauli(L,0,'Z')
    evo=expm(-1j*1.4*H);a=evo@w@evo.conj().T
    comm=a@v-v@a
    expected=-np.trace((H-np.trace(H)/len(H)*np.eye(len(H)))@comm.conj().T@comm).real/(2*len(H))
    assert abs(expected)>1e-3

    def signals(beta):
        p=np.exp(-beta*E);p/=p.sum()
        q=(U*p**.25)@U.T;r=q@q
        def trace(b):
            m=q@b@q@v
            return np.trace(m@m).real
        raw=trace(a);base=trace(w);rho=r@r
        affinity=np.trace(r@w@r@w).real*np.trace(r@v@r@v).real
        return np.array([affinity-raw,base-raw,1-raw/base,.5*np.trace(rho@comm.conj().T@comm).real])

    h=1e-5
    np.testing.assert_allclose((signals(h)-signals(-h))/(2*h),expected,rtol=2e-7,atol=2e-10)
