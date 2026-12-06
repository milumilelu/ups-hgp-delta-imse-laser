"""Uniform scoring from sealed Pack B forecasts. Bootstrap units are draws (B1) or splits."""
from functools import lru_cache

import numpy as np
import pandas as pd

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .replay_inputs import (DEPLOY, EXTERNAL, GP, INORGANIC, KEYS, MAT, NO, OFFSET,
                                        RIGID, SEED, TARGET, THERM, V1)

SCORES=["rmse_um","mae_um","log_rmse","r2","deep_rmse_um","deep_bias_um","deep_under_frac",
        "picp_95","log_nll","rel_width_95","frac_sd_obs_lt_0p001"]
VIOL=[a+"_violation" for a in ["N","h","f"]]
TAIL=["p90_rmse_um","max_rmse_um"]
THREE="three_inorganic"
FOUR="four_material"


def terminal_index(frame):
    group=frame.groupby(["cond_id","N"],sort=False).ngroup().to_numpy()
    order=np.argsort(group,kind="stable")
    counts=np.bincount(group)
    first=np.r_[0,np.cumsum(counts)[:-1]]
    return order,first,counts


def terminal_mean(v,index):
    order,first,counts=index
    return np.add.reduceat(v[...,order],first,axis=-1)/counts


def measure(pred,slots,cut):
    terminal=terminal_index(slots)
    yslots=slots.depth_um.to_numpy()
    y=terminal_mean(yslots,terminal)
    mu,lat,sd=pred.transpose(1,0,2)
    assert np.isfinite(mu).all()
    p=terminal_mean(np.exp(mu),terminal)
    e=p-y
    deep=y>cut
    assert deep.any()
    deep_err=e[:,deep]
    metrics=dict(rmse_um=np.sqrt((e**2).mean(1)),mae_um=abs(e).mean(1),
        log_rmse=np.sqrt((np.log(p/y)**2).mean(1)),r2=1-(e**2).sum(1)/((y-y.mean())**2).sum(),
        deep_rmse_um=np.sqrt((deep_err**2).mean(1)),deep_bias_um=deep_err.mean(1),
        deep_under_frac=(deep_err<0).mean(1),q75_um=cut,n_slots=len(slots),n_terminals=len(y),n_deep=int(deep.sum()))
    ok=np.isfinite(sd).all(1)
    assert np.isfinite(lat[ok]).all() and np.all(sd[ok]>=0) and np.isnan(sd[~ok]).all()
    err=np.log(yslots)-mu[ok]
    safe=np.maximum(sd[ok],1e-6)
    for name,value in [
            ("picp_95",(abs(err)<=1.96*sd[ok]).mean(1)),
            ("log_nll",(.5*np.log(2*np.pi*safe**2)+.5*(err/safe)**2).mean(1)),
            ("rel_width_95",np.median(np.exp(1.96*sd[ok]),axis=1)),
            ("frac_sd_obs_lt_0p001",(sd[ok]<1e-3).mean(1))]:
        a=np.full(len(pred),np.nan)
        a[ok]=value
        metrics[name]=a
    return pd.DataFrame(metrics)


def with_routes(data):
    route=np.where(data.material.eq("CFRP"),NO,THERM)
    return pd.concat([data,data[data.model==route].assign(model=DEPLOY),
                      data[data.model==np.char.add(route.astype(str),"_offset")].assign(model=OFFSET)],
                     ignore_index=True)


@lru_cache(None)
def resampling(material,n):
    rng=np.random.default_rng(SEED+MAT.index(material))
    ix=rng.integers(n,size=(10000,n))
    counts=np.zeros((10000,n))
    np.add.at(counts,(np.arange(10000)[:,None],ix),1)
    return ix,counts/n


def statistics(values,m,metrics,tails):
    n=len(values)
    assert n in (20,50)
    ix,weights=resampling(m,n)
    point=values.mean(0)
    draws=weights@values
    if tails:
        rmse=values[:,metrics.index("rmse_um")]
        boot=rmse[ix]
        point=np.r_[point,np.quantile(rmse,.9),rmse.max()]
        draws=np.column_stack([draws,np.quantile(boot,.9,axis=1),boot.max(1)])
    return point,draws


def pairlist(active,available):
    pairs=[]
    if active:
        for model,strategy in available:
            for ref in [(model,"random"),(model,"maximin_phys"),(GP,"maximin_phys")]:
                if ref in available and ref!=(model,strategy):
                    pairs.append(((model,strategy),ref))
    else:
        for model in [DEPLOY,OFFSET]:
            pairs.extend(((model,"random"),(ref,"random")) for ref in EXTERNAL+[TARGET])
        pairs+= [((OFFSET,"random"),(DEPLOY,"random")),((THERM,"random"),(V1,"random")),
                 ((V1,"random"),(RIGID,"random")),((NO,"random"),(RIGID,"random")),
                 ((NO+"_offset","random"),(NO,"random")),((THERM,"random"),(NO,"random"))]
    return list(dict.fromkeys(pairs))


def summarize(units,active=False):
    exp=units.experiment.iloc[0]
    metrics=SCORES+(VIOL if exp=="B2" else [])
    fields=metrics+(TAIL if active else [])
    summary=[]; paired=[]
    for (view,k),g in units.groupby(["view","K"]):
        cache={}
        for (m,model,strategy),s in g.groupby(["material","model","strategy"]):
            cache[m,model,strategy]=statistics(s.sort_values("split")[metrics].to_numpy(),m,metrics,active)
        scopes={m:[m] for m in g.material.unique()}
        scopes[THREE]=INORGANIC
        if exp!="B1":
            scopes[FOUR]=MAT
        for scope,mats in scopes.items():
            available=set.intersection(*[{(mo,st) for m,mo,st in cache if m==mat} for mat in mats])
            stats={}
            key=dict(view=view,K=k,scope=scope,n_materials=len(mats),units_per_material=50 if exp=="B1" else 20)
            for model,strategy in sorted(available):
                ps,bs=zip(*[cache[m,model,strategy] for m in mats])
                point=np.mean(ps,axis=0); boot=np.mean(bs,axis=0)
                stats[model,strategy]=point,boot
                lo,hi=np.quantile(boot[:,0],[.025,.975])
                summary.append(dict(**key,model=model,strategy=strategy,**dict(zip(fields,point)),
                                    rmse_ci_low=lo,rmse_ci_high=hi))
            for method,ref in pairlist(active,available):
                if method not in stats or ref not in stats:
                    continue
                delta=stats[method][0]-stats[ref][0]
                dist=stats[method][1]-stats[ref][1]
                for i,metric in enumerate(fields):
                    if not np.isfinite(delta[i]):
                        continue
                    lo,hi=np.quantile(dist[:,i],[.025,.975])
                    paired.append(dict(**key,model=method[0],strategy=method[1],reference=ref[0],
                        ref_strategy=ref[1],metric=metric,delta=delta[i],ci_low=lo,ci_high=hi,bootstrap=10000))
    return pd.DataFrame(summary),pd.DataFrame(paired)


def draw_counts(b2,units):
    sums=[]
    for level,frame in [("draw",b2),("split",units)]:
        keys=["material","split","K"]+(["rep"] if level=="draw" else [])
        base=frame.copy()
        cols=[]
        for model,label in [(GP,"public_gp"),(TARGET,"target_phys")]:
            ref=frame[frame.model==model][keys+["rmse_um"]].rename(columns=dict(rmse_um="ref"))
            merged=base.merge(ref,on=keys,validate="many_to_one",sort=False)
            diff=merged.rmse_um-merged.ref
            for nm,mask in [("wins",diff<0),("negative",diff>0),("ties",diff==0)]:
                col=f"{level}_{nm}_vs_{label}"
                base[col]=mask.to_numpy(dtype=int)
                cols.append(col)
        gr=base.groupby(["material","K","model"])
        table=gr[cols].sum()
        rm=gr.rmse_um
        table[level+"_n"]=rm.size()
        table[level+"_mean"]=rm.mean()
        table[level+"_median"]=rm.median()
        table[level+"_p90"]=rm.quantile(.9)
        table[level+"_max"]=rm.max()
        sums.append(table)
    return pd.concat(sums,axis=1).reset_index().rename(columns=dict(material="scope"))
