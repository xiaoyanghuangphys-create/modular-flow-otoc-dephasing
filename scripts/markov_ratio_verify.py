"""Verify independently selected ratio data, signed identities, figures and release inputs."""
import argparse
from collections import Counter
from fractions import Fraction as F
import json
import math
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from markov_ratio_compare import ROOT, read, val, uniform_bound
from markov_ratio_reproduce import RELEASE, STAGES, digest
from transition_manifest import local_sources, check_report_links

DISPLAY_REPORT=ROOT/'report/modular_otoc_markov_length_ratio.md'


def require(test,message):
    if not test: raise ValueError(message)


def driver(path):
    s=path.name
    if s.startswith('static_long'):return 'static_long'
    if s.startswith('static'):return 'static'
    if s.startswith('clock_series'):return 'clock_series'
    if s.startswith('clock_precision'):return 'clock_check'
    if s.startswith('clock_local'):return 'fixed_s'
    if s.startswith(('dynamic_infinite_columns','dynamic_infinite_size')):return 'infinite_size'
    if s.startswith('dynamic_measurements'):return 'dynamic'
    if s.startswith('dynamic_anchors') or s.startswith('dynamic_ed_anchors'):return 'dynamic_anchors'
    if s.startswith('dynamic_'):return 'dynamic_validation'
    if s.startswith(('fit_column','fit_large','fit_infinite_size')):return 'fit_columns'
    if s.startswith(('fit_limit','fit_length_tangent','fit_thermal_derivative','fit_endpoint_stability','fit_refinement','fit_archive_grid_comparison','fit_offset','fit_size_comparisons')) or (s.startswith('fit_') and path.suffix in ('.pdf','.png')):return 'fit_plot'
    if s.startswith('fit_'):return 'fit'
    if s.startswith(('temperature_','envelope_loss','uniform_bounds','ratios.csv')):return 'compare'
    if s.startswith(('ratio_','main_comparison')) or s=='summary.json':return 'summary'
    raise ValueError(f'No provenance for {s}')


def numerical(out,smoke):
    data=out/'data'
    counts=Counter();maxerr=0.;grid=set()
    for r in read(data/'dynamic_measurements.csv.gz'):
        beta,t,s=val(r,'beta'),val(r,'t_phys'),val(r,'s')
        f,loss,gf,base,raw=map(lambda k:val(r,k),['floor','G_delta','G_F','base','raw'])
        if beta>0:
            require(abs(t-beta*s)<3e-11*(1+abs(t)),'mismatched Gibbs clocks')
            grid.add(beta);counts['finite_beta_rows']+=1
        else:
            if r['grid']=='modular':require(t==0 and abs(gf)<=f,'unfrozen modular null')
            counts['beta_zero_'+r['grid']]+=1
        err=max(abs(loss-(base-raw)),abs(gf+val(r,'F_conn')),abs(gf+val(r,'F_conn0')-loss),
                abs(gf-(val(r,'a_w')*val(r,'a_v')-raw)))
        require(err<=5*f and abs(val(r,'raw_imag'))<=5*f and val(r,'C')>=-5*f,'signed trace validation failed')
        maxerr=max(maxerr,err)
    counts['distinct_finite_betas']=len(grid)
    if not smoke:require(len(grid)==34,'temperature coverage')
    for r in read(data/'static_rates.csv'):
        if int(r['valid']):
            lo,hi,k=val(r,'CMI_lo'),val(r,'CMI_hi'),val(r,'kappa')
            require(lo>hi>0 and abs(math.log(lo)-math.log(hi)-k)<1e-9,'CMI rate mismatch')
            counts['positive_static_rates']+=1
    for r in read(data/'clock_series.csv'):
        c=F(int(r['numerator']),int(r['denominator']))
        require(float(c)==val(r,'coeff'),'rational coefficient mismatch')
    for r in read(data/'clock_precision.csv'):
        require(val(r,'relative_precision_error')<1e-13 and val(r,'relative_leading_error')<.15,'Taylor verification')
        counts['decimal_dynamic_comparisons']+=1
    for r in read(data/'ratios.csv.gz'):
        counts['ratio_table_rows']+=1
        if r['comparison_status']=='descriptive only':
            a,xi,R=val(r,'a_eff'),val(r,'xi_eff'),val(r,'R_eff')
            require(a>0 and xi>0 and abs(a/xi-R)<=2e-10*(1+abs(R)),'ratio arithmetic')
            counts['resolved_effective_comparisons']+=1
        require(r['a_qualified']=='' and r['R_qualified']=='','qualified comparator requires further evidence')
    for r in read(data/'fit_baseline.csv'):
        require(val(r,'archive_abs_delta')<1e-9,'archival estimator mismatch')
        counts['archival_reproductions']+=1
    for r in read(data/'uniform_bounds.csv'):
        b=val(r,'beta'); mu=uniform_bound(b)[0]
        if math.isfinite(mu):
            require(abs(mu*val(r,'xi_uniform_upper')-1)<1e-10,'uniform bound')
    summary=json.loads((out/'summary.json').read_text())
    families=list(read(data/'fit_families.csv'))
    require(summary['qualified_physical_front']==any(r['status']=='credible_finite_size_front' and r.get('generator')!='synthetic' for r in families),'genuine-front classification mismatch')
    png={p.stem for p in (out/'figures').glob('*.png')}
    require(png=={p.stem for p in (out/'figures').glob('*.pdf')},'unpaired figures')
    for p in (out/'figures').iterdir():
        with p.open('rb') as h: require(h.read(4) in (b'%PDF',b'\x89PNG'),'invalid figure signature')
    counts['figure_pairs']=len(png)
    return dict(counts=dict(sorted(counts.items())),max_signed_identity_abs=maxerr)


def manifest(out,smoke):
    artifacts={}
    for path in sorted([out/'summary.json',*(out/'data').iterdir(),*(out/'figures').iterdir()]):
        name=driver(path)
        rel='scripts/markov_ratio_'+name+'.py'
        artifacts[str(path.relative_to(out))]=dict(bytes=path.stat().st_size,sha256=digest(path),script=rel,
            command=f'PYTHONPATH=src python3 {rel} --out OUTPUT'+(' --smoke' if smoke else ''))
    sources=set()
    for script in sorted((ROOT/'scripts').glob('markov_ratio_*.py')):
        sources.update(local_sources(str(script.relative_to(ROOT))))
    sources.update([str(p.relative_to(ROOT)) for p in (ROOT/'configs').glob('markov_ratio*.json')])
    sources.update(['configs/markov_bound_fit.json','requirements.txt','scripts/markov_ratio_reproduce.py'])
    # Include original tables used for archival reproducibility and validation.
    sources.update(['results/markov_bound/data/'+s for s in ['static_quantum.csv','static_precision.csv','static_gaussian.csv','joint_windows.csv.gz','dynamic_gibbs.csv','dynamic_ultrahot.csv','front_sliding_quartets.csv.gz']])
    sources.update(['configs/markov_bound_gibbs_dynamics.json','configs/markov_bound_static.json'])
    return dict(base_revision='6507d15b7011740e6d17fefed86f4d80bb409fdb',smoke=smoke,
                artifacts=artifacts,input_sha256={s:digest(ROOT/s) for s in sorted(sources)},
                checks=numerical(out,smoke))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=RELEASE)
    p.add_argument('--smoke',action='store_true');p.add_argument('--check',action='store_true')
    args=p.parse_args();m=manifest(args.out,args.smoke);target=args.out/'manifest.json'
    if args.check:
        require(m==json.loads(target.read_text()),'scientific artifact, input or consistency-check mismatch')
        if DISPLAY_REPORT.is_file():print(f'Validated {check_report_links(DISPLAY_REPORT)} local manuscript links.')
    else:
        target.write_text(json.dumps(m,indent=2,allow_nan=False)+'\n')
    print('Verified',len(m['artifacts']),'scientific artifacts.',m['checks'])
