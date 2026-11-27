"""Check intermediate-distance Gibbs rays and extended time windows after the main calibration."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from markov_bound_fit import KEYS, METRICS, ROOT, fields, read_raw, write_csv
from modular_otoc.markov_front import fit_window, contour_diagnostics, threshold_rows


def run(out, cfg, extra):
    groups=defaultdict(list)
    for r in read_raw(out):
        if r['model'] in extra['models']:
            groups[tuple(r[k] for k in KEYS)].append(r)
    result=[]
    for key,rr in sorted(groups.items()):
        x,s,clock,m=fields(rr)
        if len(x)<4 or len(s)<4:continue
        sig=extra['signal'];g=m[sig];f=m['floor']
        contours=threshold_rows(x,s,g,f,cfg['thresholds'],cfg['floor_multiplier'])
        for i in range(len(x)-3):
            part=slice(i,i+4)
            xx=x[part]
            if xx[-1]-xx[0]!=3:continue
            for bi,band in enumerate(cfg['bands']):
                for ti,window in enumerate(extra['time_windows']):
                    fit,_=fit_window(xx,s,clock,g[part],f[part],band,window,cfg)
                    if 'lam' in fit:
                        active=(clock>=window[0]-1e-12)&(clock<=window[1]+1e-12)
                        tc=s[active]
                        check=contour_diagnostics(contours,fit['lam'],fit['kappa'],set(xx),band,
                                                  (min(tc),max(tc)) if len(tc) else None)
                        tol=cfg['contour_velocity_and_shift_relative_tolerance']
                        fit.update(**check,contour_pass=int(check['contours']>=cfg['minimum_supported_thresholds']
                                   and check['velocity_err']<=tol and check['shift_err']<=tol))
                    result.append(dict(**dict(zip(KEYS,key)),signal=sig,x_lo=xx[0],x_hi=xx[-1],band_id=bi,
                                       time_id=ti,clock_lo=window[0],clock_hi=window[1],**fit))
    h=list(KEYS)+['signal','x_lo','x_hi','band_id','time_id','clock_lo','clock_hi']+list(METRICS)+['err_'+n for n in cfg['models'] if n!='plane']
    write_csv(out/'data/front_sliding_quartets.csv.gz',result,h)
    print(f'{len(result)} exploratory windows, {sum(r["accepted"] for r in result)} single-window passes')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'results/markov_bound')
    ap.add_argument('--config',type=Path,default=ROOT/'configs/markov_bound_fit_sensitivity.json')
    args=ap.parse_args()
    run(args.out,json.loads((ROOT/'configs/markov_bound_fit.json').read_text()),json.loads(args.config.read_text()))
