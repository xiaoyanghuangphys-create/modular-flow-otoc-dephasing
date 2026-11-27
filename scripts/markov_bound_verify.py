"""Check the saved Markov-bound study and record its scientific artifact provenance."""
import argparse
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path

from transition_manifest import check_report_links, local_sources, sha256

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / 'results/markov_bound'
REPORT = ROOT / 'report/modular_otoc_markov_length_bound.md'
DYNAMIC = ['dynamic_diagonal.csv.gz','dynamic_noisy.csv.gz','dynamic_gibbs.csv',
           'dynamic_stack.csv.gz','dynamic_ultrahot.csv']
STATIC = ['static_classical.csv','static_quantum.csv','static_gaussian.csv','static_noisy.csv']
IDENT = ('model','param','L','probe','placement','generator','x')
FRONT_MODELS = ['nn','pl','bilocal_nn','integrable','tilted','product','classical_ising',
                'noisy_circuit','stacked_gibbs']


def records(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf8', newline='') as stream:
        yield from csv.DictReader(stream)


def check(ok, description):
    if not ok:
        raise ValueError(description)


def numerical_checks(out, smoke):
    data = out/'data'
    counts = Counter()
    maxima = Counter()
    observed = {}
    family_counts = Counter()
    family_key = ('model','param','probe','placement','generator')
    for name in DYNAMIC + ['synthetic_signals.csv.gz']:
        for row in records(data/name):
            raw,base,aw,av,fc,gf,loss,rel,c,eps = (float(row[k]) for k in
                ('raw','base','a_w','a_v','F_conn','G_F','G_delta','D','C','floor'))
            ref = tuple(row[k] for k in IDENT)
            t = float(row['s'])
            label = str((name,ref,t))
            check(all(math.isfinite(v) for v in (raw,base,aw,av,fc,gf,loss,eps)) and eps>0, label)
            if row['model']!='bilocal_NN':
                check(int(row['b'])==int(row['x'])-1, f'Support/buffer offset {label}')
            err = max(abs(fc-(raw-aw*av)),abs(gf+fc),abs(loss-(base-raw)))
            if math.isfinite(rel):
                err = max(err,abs(loss-base*rel))
            else:
                check(base<=10*eps, f'Unexplained unresolved normalization {label}')
            check(err<=max(2e-14,4*eps), f'Signed trace identities differ by {err}: {label}')
            if t==0:
                check(abs(raw-base)<=max(2e-14,4*eps), f'Initial baseline {label}')
            if row['param'].startswith('beta='):
                beta = float(row['param'].split(';')[0].split('=')[1])
                check(math.isclose(float(row['t_phys']),beta*t,abs_tol=2e-13,rel_tol=2e-13), f'Clock {label}')
            if row['generator']!='synthetic':
                family_counts[tuple(row[k] for k in family_key)] += 1
                imag = abs(float(row['raw_imag']))
                check(imag <= max(4*eps,2e-14) and -4*eps<=c<=2+4*eps, f'Trace reality or C bounds {label}')
                maxima['imaginary_trace'] = max(maxima['imaginary_trace'],imag)
                if row['model'] in ('NN','product') or row.get('method')=='exact_identity':
                    check(max(abs(loss),abs(c))<=4*eps, f'Exact local null {label}')
            if t>=0:
                k=ref+(t,)
                check(k not in observed, f'Duplicate sample {label}')
                observed[k]=(gf,loss,rel,c,-gf)
            counts[name] += 1
            maxima['signed_trace_identity'] = max(maxima['signed_trace_identity'],err)
    signals = ['G_F','G_delta','D','C','minus_G_F']
    for row in records(data/'threshold_grid.csv.gz'):
        counts['threshold_rows'] += 1
        st = row['status']; lo,hi=(float(row[k]) for k in ('lo','hi'))
        eta = float(row['eta'])
        if st in ('grid_bracket','already_above'):
            key=tuple(row[k] for k in IDENT)
            a,b=(observed[key+(time,)][signals.index(row['signal'])] for time in (lo,hi))
            check(lo<=hi and b>=eta and (st=='already_above' or a<eta), f'Invalid observed bracket {row}')
        else:
            check(st in ('unresolved','sampled_flat','censored_at_samples','floor_ambiguous')
                  and math.isnan(lo) and math.isnan(hi), f'Unknown threshold status {row}')
    for row in records(data/'gibbs_contours.csv'):
        if row['status']=='certified_bracket':
            b=float(row['param'].split('=')[1]); lo,hi=float(row['t_lo']),float(row['t_hi'])
            check(0<=lo<hi<=float(row['t_horizon']) and hi-lo<=float(row['time_tolerance'])*(1+1e-8)
                  and math.isclose(lo,b*float(row['s_lo']),abs_tol=1e-13)
                  and math.isclose(hi,b*float(row['s_hi']),abs_tol=1e-13),f'Invalid refined bracket {row}')
            counts['certified_gibbs_brackets'] += 1
    for row in records(data/'diagonal_thresholds.csv'):
        if row['status']=='bracket':
            check(0<=float(row['lo'])<=float(row['hi'])<=float(row['stop']),f'Invalid phase bracket {row}')
    for row in records(data/'static_gaussian.csv'):
        beta=float(row['param'].split('=')[1]); g=1.05; d=math.pi/(2*beta)
        if row.get('exact_kappa'):
            rate=2*math.acosh((d*d+g*g+1)/(2*g))
            check(math.isclose(rate,float(row['exact_kappa']),rel_tol=1e-12)
                  and math.isclose(1/rate,float(row['exact_xi']),rel_tol=1e-12),f'Incorrect physical-site Markov rate {row}')
            counts['exact_rate_rows'] += 1
        cmi,other,floor=(float(row[k]) for k in ('CMI','check_CMI','floor'))
        check(cmi>=-floor and abs(cmi-other)<=max(6*floor,3e-12*abs(cmi)),f'Gaussian CMI resolution {row}')
    for row in records(data/'static_precision.csv'):
        if row['model']=='integrable':
            check(abs(float(row['relative_error']))<1e-9, f'Gaussian CMI vs decimal reference {row}')
    for row in records(data/'noisy_states.csv'):
        check(abs(float(row['trace'])-1)<1e-12 and float(row['min_eig'])>0
              and float(row['discarded_weight'])==0, f'Noisy state full rank {row}')
    summary = json.loads((out/'summary.json').read_text())
    positive={'synthetic_exp_above','synthetic_exp_below'}
    synth={r['model']:r for r in summary['synthetic_positive_controls']}
    check(set(synth)==positive,'Recovered synthetic frontier families differ from the constructed positives')
    for name,row in synth.items():
        check(abs(row['lam']-1.7)<.01 and abs(row['kappa']-.55)<.01 and
              ((row['ratio']>1)==name.endswith('above')), f'Failed synthetic calibration {name}')
    negatives=set()
    for row in records(data/'front_families.csv'):
        if row['generator']=='synthetic' and row['model'] not in positive:
            negatives.add(row['model'])
            check(not row['a'] and int(row['single_window_passes'])==0, f'Synthetic false positive {row}')
        if row['a']:
            lam,k=float(row['lam']),float(row['kappa'])
            check(lam>0 and k>0 and math.isclose(float(row['a']),1/k,rel_tol=1e-10) and
                  math.isclose(float(row['v']),lam/k,rel_tol=1e-10), f'Front units {row}')
    check(negatives=={'synthetic_'+s for s in ('flat','algebraic','quadratic','periodic','ray','gaussian')},
          'A required synthetic negative control is missing')
    matrix=list(records(data/'falsification_matrix.csv'))
    recorded=set()
    for row in matrix:
        key=tuple(row[k] for k in family_key)
        check(key in family_counts and int(row['time_distance_points'])==family_counts[key],
              f'Falsification row missing measurements for {key}')
        recorded.add(key+(row['signal'],))
    check(recorded=={key+(signal,) for key in family_counts for signal in signals}
          and len(matrix)==len(recorded),'Incomplete model-by-signal classifications')
    primary=[r for r in matrix if r['signal']=='G_F' and r['model']!='bilocal_NN']
    check(summary['physical_signal_families']==len(matrix) and summary['primary_families']==len(primary)
          and summary['primary_promotions']==sum(bool(r['a']) for r in primary),'Classification counts do not match summary')
    check(counts['exact_rate_rows']>0 and counts['certified_gibbs_brackets']>0,'Missing rate or threshold controls')
    counts['falsification_rows'] = len(matrix)
    return dict(counts=dict(sorted(counts.items())),residual_maxima=dict(maxima))


def make_manifest(out, smoke):
    numerical=numerical_checks(out,smoke)
    artifacts={}
    deps={'requirements.txt','scripts/markov_bound_verify.py','scripts/transition_manifest.py',
          'scripts/markov_bound_reproduce.py'}
    def add(driver, outputs, configs=(), parents=(), mode='', supports_smoke=True):
        script='scripts/markov_bound_'+driver+'.py'
        sources=list(local_sources(script))
        cfgs=['configs/markov_bound_'+k+'.json' for k in configs]
        argv=['python3',script]+([mode] if mode else [])+['--out','<output-root>']
        if smoke and supports_smoke:argv.append('--smoke')
        for item in outputs:
            path=out/item
            check(path.is_file(),f'Missing registered output {item}')
            check(item not in artifacts,f'Duplicate provenance record {item}')
            for parent in parents:
                check((out/parent).is_file(),f'Missing upstream numerical input {parent}')
            artifacts[item]=dict(bytes=path.stat().st_size,sha256=sha256(path),command=' '.join(argv),
                                 sources=sources,configs=cfgs,inputs=list(parents))
        deps.update(sources);deps.update(cfgs)
    def tables(*names):
        return ['data/'+name for name in names]
    def figures(*stems):
        return ['figures/'+name+'.'+ext for name in stems for ext in ('png','pdf')]
    for m in ('quantum','classical','gaussian','precision'):
        add('static',tables('static_'+m+'.csv'),['static'],mode=m)
    add('diagonal',tables('static_window.csv','dynamic_diagonal.csv.gz','diagonal_thresholds.csv','envelope_exact.csv'),['diagonal'])
    add('noisy',tables('dynamic_noisy.csv.gz','static_noisy.csv','noisy_states.csv'),['noisy'])
    add('gibbs_dynamics',tables('dynamic_gibbs.csv'),['gibbs_dynamics'])
    add('ultrahot',tables('dynamic_ultrahot.csv'),['ultrahot'])
    add('gibbs_contours',tables('gibbs_contours.csv'),['gibbs_dynamics'])
    add('gibbs_edge',tables('gibbs_wick_edge.csv','gibbs_wick_summary.csv'),['gibbs_edge'])
    add('gibbs_edge',figures('gibbs_wick_edge'),['gibbs_edge'],tables('gibbs_wick_edge.csv','gibbs_wick_summary.csv'))
    add('envelope',tables('dynamic_stack.csv.gz','envelope_gibbs.csv'),['envelope'])
    add('static',tables('static_effective.csv','static_window_fits.csv','static_size_drift.csv'),['static'],tables(*STATIC),mode='fit')
    for stem in ('tilted','integrable','PL','NN','noisy_circuit'):
        add('static',figures('static_'+stem),['static'],tables(*STATIC),mode='plot')
    add('static',figures('static_exact_rates'),['static'],tables('static_gaussian.csv','static_precision.csv'),mode='plot')
    add('fit',tables('synthetic_signals.csv.gz','synthetic_information.csv'),['fit'],supports_smoke=False)
    raw=tables(*DYNAMIC)
    front_inputs=raw+tables('synthetic_signals.csv.gz')
    add('fit',tables('joint_windows.csv.gz','threshold_grid.csv.gz','envelope_trials.csv.gz'),['fit'],front_inputs,supports_smoke=False)
    add('fit',tables('front_families.csv'),['fit'],tables('joint_windows.csv.gz'),supports_smoke=False)
    add('fit',tables('contour_scales.csv.gz'),['fit'],tables('threshold_grid.csv.gz'),supports_smoke=False)
    add('front_sensitivity',tables('front_sliding_quartets.csv.gz'),['fit','fit_sensitivity'],
        raw,supports_smoke=False)
    plot_inputs=raw+tables('joint_windows.csv.gz','threshold_grid.csv.gz')
    selection=list(records(out/'data/front_figure_selection.csv'))
    stems={r['figure'] for r in selection}
    required={'front_'+n for n in FRONT_MODELS}
    check(stems.issubset(required) and (smoke or stems==required),'Unexpected representative figures')
    add('front_plot',tables('front_figure_selection.csv')+figures(*sorted(stems)),['fit'],plot_inputs,supports_smoke=False)
    add('front_plot',figures('front_calibration'),['fit'],
        tables('front_families.csv','joint_windows.csv.gz','synthetic_information.csv'),supports_smoke=False)
    for stem,inputs in [('front_converged_ray',raw),('front_temperature',tables('joint_windows.csv.gz'))]:
        if not smoke or (out/'figures'/f'{stem}.png').exists():
            add('front_plot',figures(stem),['fit'],inputs,supports_smoke=False)
    add('controls_plot',figures('envelope'),parents=tables('envelope_exact.csv','envelope_gibbs.csv'),supports_smoke=False)
    if not smoke:
        add('controls_plot',figures('dephasing_controls'),parents=tables('dynamic_diagonal.csv.gz'),supports_smoke=False)
        add('controls_plot',figures('noisy_controls'),parents=tables('dynamic_noisy.csv.gz','noisy_states.csv','static_noisy.csv'),supports_smoke=False)
    join=raw+tables('front_families.csv','synthetic_information.csv')
    add('summary',tables('falsification_matrix.csv')+['summary.json'],parents=join,supports_smoke=False)
    add('summary',figures('length_comparison'),parents=tables('falsification_matrix.csv','synthetic_information.csv'),supports_smoke=False)
    actual={str(p.relative_to(out)) for sub in ['data','figures'] for p in (out/sub).iterdir() if p.is_file()}
    actual.add('summary.json')
    check(actual==set(artifacts),f'Unexpected files in release: {sorted(actual-set(artifacts))}')
    return dict(format_version=1,smoke=smoke,base_revision='f9ad006e815e6a72005d8793a64b47840f14f553',
                path_convention='Inputs and artifact keys are relative to the output root. Configurations and sources are repository-relative. Inputs may also be in-memory tables written by the same command.',
                artifacts=dict(sorted(artifacts.items())),dependency_sha256={p:sha256(ROOT/p) for p in sorted(deps)},
                numerical_verification=numerical)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=RELEASE)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--check',action='store_true',help='Compare with the saved manifest and check local manuscript links')
    arg=parser.parse_args()
    manifest=make_manifest(arg.out,arg.smoke)
    path=arg.out/'manifest.json'
    if arg.check:
        existing=json.loads(path.read_text())
        if existing!=manifest:
            changed=[key for key in sorted(set(existing.get('artifacts',{}))|set(manifest['artifacts']))
                     if existing.get('artifacts',{}).get(key)!=manifest['artifacts'].get(key)]
            raise ValueError(f'Manifest mismatch: {changed or "source hashes, metadata or numerical checks"}')
        if REPORT.exists():
            print(f'Verified {check_report_links(REPORT)} local manuscript links.')
    else:
        pending=path.with_suffix('.json.tmp')
        pending.write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
        pending.replace(path)
    results=manifest['numerical_verification']['counts']
    print(f"Verified {len(manifest['artifacts'])} data, figure and summary artifacts; "
          f"{results['threshold_rows']} sampled thresholds and {results['exact_rate_rows']} exact CMI rates.")


if __name__=='__main__':
    main()
