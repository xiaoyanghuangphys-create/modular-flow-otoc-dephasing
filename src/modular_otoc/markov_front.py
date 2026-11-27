"""Predeclared signed small-signal tests for a separable modular growth front."""
import numpy as np


def first_run(mask):
    indices = np.flatnonzero(mask)
    if not len(indices):
        return indices
    breaks = np.flatnonzero(np.diff(indices) > 1)
    return indices if not len(breaks) else indices[:breaks[0]+1]


def distance_windows(x):
    choices = {"all": x, "omit_nearest": x[1:], "inner_four": x[:4], "outer_four": x[-4:]}
    seen = set()
    for name, points in choices.items():
        key = tuple(points)
        if key and key not in seen:
            seen.add(key)
            yield name, points


def sample_mask(values, floor, times, clock, lo, hi, t0, t1, factor):
    """First contiguous sign-consistent in-band run at each distance within these time cuts."""
    eligible = (values >= lo) & (values <= hi) & (values >= floor*factor)
    eligible &= np.isfinite(values) & (times > 0) & (clock >= t0-1e-12) & (clock <= t1+1e-12)
    mask = np.zeros_like(eligible)
    for i, line in enumerate(eligible):
        mask[i, first_run(line)] = True
    return mask


def linear(x, y, train, offset=None):
    offset = 0. if offset is None else offset
    target = (y-offset)[train]
    coef, _, rank, _ = np.linalg.lstsq(x[train], target, rcond=None)
    if rank < x.shape[1]:
        return None, None
    return x@coef+offset, coef


def rmse(values):
    return float(np.sqrt(np.mean(np.square(values))))


def regressions(s, x, y, train):
    """Fit on train only, including selection of each nonlinear frequency."""
    one = np.ones_like(s)
    fits = {}
    def add(name, columns, offset=None, check=None):
        pred, coef = linear(np.column_stack(columns), y, train, offset)
        if pred is None or (check is not None and not check(coef)):
            return
        te = ~train
        fits[name] = (rmse((y-pred)[train]), rmse((y-pred)[te]), pred, coef)
    add("plane", [one,s,-x])
    add("static_spatial", [one,-x])
    add("quadratic_time", [one,-x], 2*np.log(s))
    add("power_time", [one,np.log(s),-x])
    add("power_distance", [one,s,-np.log(x)])
    add("stretched_distance", [one,s,-np.sqrt(x)])
    # The diffusive ray term follows from -d*(x-vs)^2/s, allowing
    # an arbitrary offset and exponential envelope in s and x.
    add("quadratic_ray", [one,s,-x,-x*x/s], check=lambda c: c[-1]>0)
    design = np.column_stack([one,-x])
    train_design = design[train]
    if len(np.unique(x[train])) > 1:
        # Profile the temporal shape on a fixed frequency grid. Both fits
        # retain a free distance exponent and overall amplitude.
        om = np.geomspace(.125, 12, 23) / np.max(s[train])
        z = np.outer(s, om)
        for name, shapes in [
            ("gaussian_dephasing", -np.expm1(-.5*z*z)),
            ("oscillatory_dephasing", 2*np.sin(.5*z)**2),
        ]:
            logs = np.log(np.maximum(shapes,np.finfo(float).tiny))
            coef = np.linalg.lstsq(train_design, (y[:,None]-logs)[train], rcond=None)[0]
            pred = design @ coef + logs
            residual = y[:,None]-pred
            err = np.sqrt(np.mean(residual[train]**2,axis=0))
            j = int(np.argmin(err))
            fits[name] = (err[j], rmse(residual[~train,j]), pred[:,j], coef[:,j])
    return fits


def local_slopes(values, mask, times, x):
    """Local first differences and mixed differences on all intact rectangles."""
    logs = np.zeros_like(values)
    logs[mask] = np.log(values[mask])
    dt, dx = np.diff(times), np.diff(x)
    tmask = mask[:,1:] & mask[:,:-1]
    xmask = mask[1:] & mask[:-1]
    ts = np.diff(logs,axis=1)/dt[None,:]
    xs = -np.diff(logs,axis=0)/dx[:,None]
    mixed = np.diff(ts,axis=0)/dx[:,None]
    m = tmask[1:] & tmask[:-1]
    return ts[tmask], xs[xmask], mixed[m]


def fit_window(x, times, clock, values, floor, band, window, cfg, return_map=False):
    mask = sample_mask(values,floor,times,clock,*band,*window,cfg["floor_multiplier"])
    counts = mask.sum(axis=1)
    rises = [np.log(v[m][-1]/v[m][0]) if sum(m)>1 else 0. for v,m in zip(values,mask)]
    adjacent = [int((a&b).sum()) for a,b in zip(mask[:-1],mask[1:])]
    r = dict(points=int(mask.sum()), distances=len(x), supported_distances=int((counts>=cfg["min_times_per_distance"]).sum()),
             min_times=int(min(counts)), min_rise=float(min(rises)), min_shared=min(adjacent,default=0))
    reasons = []
    if len(x)<cfg["min_distances"]: reasons.append("distances")
    if min(counts)<cfg["min_times_per_distance"]: reasons.append("times")
    if min(rises)<cfg["min_log_rise_each_distance"]: reasons.append("rise")
    if not adjacent or min(adjacent)<cfg["min_adjacent_distance_shared_times"]: reasons.append("overlap")
    # Rejected windows with some coverage still get a descriptive plane.
    active = np.flatnonzero(counts>=3)
    if len(active)<3:
        return dict(r, accepted=0, reason="|".join(reasons or ["coverage"])), None
    mask[counts<3] = False
    d,t = np.where(mask)
    s,xx,y = times[t],x[d],np.log(values[d,t])
    train = np.ones(len(y),bool)
    for i in active:
        indices=np.flatnonzero(d==i)
        if i==active[-1]:
            train[indices]=False
        else:
            train[indices[-max(1,int(np.ceil(len(indices)/4))):]]=False
    fits=regressions(s,xx,y,train)
    if "plane" not in fits:
        return dict(r, accepted=0, reason="|".join(reasons+["rank"])), None
    fit= fits["plane"]
    c,lam,k = fit[3]
    r.update(intercept=c, lam=lam,kappa=k, heldout=fit[1],train_rmse=fit[0],min_x=int(x[active[0]]),
             max_x=int(x[active[-1]]),train_n=int(sum(train)),val_n=int(sum(~train)))
    # Worst-case coefficient changes for independent additive errors bounded
    # by each stored numerical floor; conditioning and cancellation amplify
    # these errors through the pseudoinverse, even on noiseless simulations.
    f_ratio=np.clip(floor[d[train],t[train]]/values[d[train],t[train]],0,np.nextafter(1.,0.))
    log_budget=-np.log1p(-f_ratio)
    influence=np.linalg.pinv(np.column_stack([np.ones(sum(train)),s[train],-xx[train]]))
    propagated=np.abs(influence)@log_budget
    r.update(max_train_log_floor=max(log_budget),lambda_floor_error=propagated[1],kappa_floor_error=propagated[2])
    if min(lam,k)<=0: reasons.append("sign")
    if fit[0]>cfg["max_train_log_rmse"]: reasons.append("train_error")
    if fit[1]>cfg["max_validation_log_rmse"]: reasons.append("prediction")
    alternatives={n:v[1] for n,v in fits.items() if n!="plane"}
    best=min(alternatives,key=alternatives.get)
    r.update(best_alt=best,alt_heldout=alternatives[best],**{"err_"+n:v for n,v in alternatives.items()})
    if alternatives[best]<cfg['preferred_alternative_error_ratio']*fit[1] and fit[1]-alternatives[best]>cfg['alternative_improvement_floor_log_rmse']:
        reasons.append("alternative")
    ts,xs,mixed = local_slopes(values,mask,times,x)
    for name,v,den in [("lambda_spread",ts,lam),("kappa_spread",xs,k)]:
        spread=(np.percentile(v,90)-np.percentile(v,10))/abs(den) if len(v) and abs(den)>1e-14 else np.inf
        r[name]=spread
        if spread>cfg["max_relative_slope_spread_q10_q90"]: reasons.append(name)
    md = np.quantile(np.abs(mixed),.90) if len(mixed) else np.inf
    r['mixed_x']=md*(max(xx)-min(xx))/max(abs(lam),1e-14)
    r['mixed_s']=md*(max(s)-min(s))/max(abs(k),1e-14)
    if max(r['mixed_x'],r['mixed_s'])>cfg['max_relative_mixed_drift']: reasons.append('mixed')
    r.update(accepted=int(not reasons),reason="|".join(reasons) if reasons else "passes")
    out=None
    if return_map:
        out=dict(d=d,t=t,mask=mask,train=train,y=y,fit=fit[2],alt=fits[best][2])
    return r,out


def threshold_rows(x,s,g,floor,thresholds,factor):
    """Sample-grid crossing enclosures; absence only certifies sampled observations."""
    out=[]
    for i,dist in enumerate(x):
        for eta in thresholds:
            v,f=g[i],factor*floor[i]
            ok=np.isfinite(v+f)
            if not np.any(ok): status='unresolved'; lo=hi=np.nan
            elif np.all(v[ok]==v[ok][0]) and np.all(ok):
                status='sampled_flat'; lo=hi=np.nan
            elif np.any(ok & (v>=eta+f)):
                j=np.flatnonzero(ok & (v>=eta+f))[0]
                if j==0: status='already_above'; lo=hi=s[0]
                else:
                    prior=np.flatnonzero(ok[:j] & (v[:j]<eta-f[:j]))
                    if len(prior):
                        lo,hi=s[prior[-1]],s[j];status='grid_bracket'
                    else:lo=hi=np.nan;status='floor_ambiguous'
            else: status='censored_at_samples';lo=hi=np.nan
            out.append(dict(x=int(dist),eta=eta,lo=lo,hi=hi,status=status))
    return out


def contour_diagnostics(rows, lam, k, selected_x, band, times=None):
    """Compare both independently inferred contour velocities and threshold shifts."""
    family={}
    for r in rows:
        if r['status']!='grid_bracket' or r['x'] not in selected_x or not band[0]<=r['eta']<=band[1]:
            continue
        mid=(r['lo']+r['hi'])/2
        if times is not None and not times[0]<=mid<=times[1]:continue
        family.setdefault(r['eta'],{})[r['x']]=mid
    velocities=[]; shifts=[]
    for eta,points in family.items():
        if len(points)>=4:
            slope=np.polyfit(list(points),list(points.values()),1)[0]
            velocities.append(1/slope if slope>0 else np.inf)
    levels=sorted(family)
    for a,b in zip(levels,levels[1:]):
        common=sorted(family[a].keys()&family[b].keys())
        if len(common)>=4:
            observed=np.median([family[b][x]-family[a][x] for x in common])
            shifts.append(abs(observed*lam/np.log(b/a)-1))
    if lam<=0 or k<=0: return dict(contours=0,velocity_err=np.nan,shift_err=np.nan)
    return dict(contours=len(velocities),velocity_err=max((abs(v*k/lam-1) for v in velocities),default=np.nan),
                shift_err=max(shifts,default=np.nan))
