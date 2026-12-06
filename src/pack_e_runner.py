"""Pack E: fit new baselines, then score against previously frozen Pack D rows."""
import argparse
import json
import os
import pickle
import tempfile
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable]="1"

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .replay_inputs import reveal
from .pack_b_evaluation import FOUR, THREE, statistics, terminal_index, terminal_mean
from .mixture_evaluation import mixture_stats
from .pack_c_models import matern, subset
from .pack_d_models import FULL, GRID, TargetPosterior
from .pack_e_baselines import AR, AT, LV, METHODS, TREE, fit_target, frozen_main, source_gp, tradaboost
from .paths import DATA, OUTPUTS, REPLAY
from .plan_c_stage0_contract import AXES, CANON, INORGANIC, MAT, direct_features, labels, prepare, sources
from .plan_c_stage1_gp import standardized

B=REPLAY
D=OUTPUTS/"pack_d_20261125"
OUT=OUTPUTS/"pack_e_20261125"
WORK=OUTPUTS/"pack_e_forecasts"
ALC="active_log_alc"
LOG="active_log_var"
DELTA="active_linear_var"
IMSE="active_delta_imse"
POLICIES=[LOG,ALC,DELTA,IMSE,"maximin_phys","random"]
METRICS=["rmse_um","deep_rmse_um","mae_um","log_rmse","r2","deep_bias_um","deep_under_frac",
         "picp_95","log_nll","rel_width_95"]


def save(path,obj):
    with path.with_suffix(".tmp").open("wb") as stream:
        pickle.dump(obj,stream,protocol=5)
    path.with_suffix(".tmp").replace(path)


def read(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def data_inputs():
    admitted=pd.read_csv(B/"slot_inputs.csv",usecols=["row_id"])
    route=pd.read_csv(CANON,usecols=["row_id"])
    inputs=pd.read_csv(CANON,skiprows=1+np.flatnonzero(~route.row_id.isin(admitted.row_id)),
                       usecols=["material","row_id","block","cond_id",*AXES])
    return prepare(inputs.assign(depth_um=np.nan)).reset_index(drop=True)


def source_material(m):
    threadpool_limits(limits=1)
    data=data_inputs()
    src=data[data.material.isin(sources(m))]
    target=data[data.material==m].reset_index(drop=True)
    x=direct_features(src)
    center,scale=standardized(x)
    x=(x-center)/scale
    q=(direct_features(target)-center)/scale
    y=np.log(labels(src.row_id).loc[src.row_id].to_numpy())
    names=sources(m)
    groups=np.array([names.index(i) for i in src.material])
    bases={}
    rows=[]
    for model in [AR,LV,AT]:
        bases[model],diag=source_gp(model,x,y,groups,q)
        rows.append(dict(material=m,model=model,operation="source_fit",**diag))
    saved=pd.read_csv(D/"source_fits_pack_d.csv",float_precision="round_trip")
    row=saved[(saved.material==m)&(saved.model==FULL)].iloc[0]
    names=json.loads(row.source_order)
    groups=np.array([names.index(i) for i in src.material])
    refs=pd.read_csv(DATA/"material_references.csv").set_index("material").loc[names,["log_a_ref","log_threshold_ref"]]
    thermal=matern(np.sqrt(3.)*cdist(refs,refs)/row.ell_th)
    bases[FULL]=frozen_main(x,y,groups,q,row,thermal,np.array(json.loads(row.cross_kernel)))
    save(WORK/f"source_{m}.pkl",dict(xs=x,ys=y,q=q,bases=bases,target=target[["cond_id","row_id","block"]],rows=rows))
    return m


def make_jobs():
    outer=pd.read_csv(B/"b2_outer_splits.csv")
    selected=pd.read_csv(B/"b2_selected_labels.csv").sort_values("order")
    ladder_cal=pd.read_csv(REPLAY/"plan_c_selected_labels.csv",usecols=["material","draw","K","row_id"])
    jobs=[]
    for m in MAT:
        t=read(WORK/f"source_{m}.pkl")["target"]
        loc=pd.Series(np.arange(len(t)),index=t.row_id)
        design=t.block.eq("design")
        def items(g):
            return [(int(k),loc.loc[s.row_id].to_numpy()) for k,s in g.groupby("K")]
        for draw,g in ladder_cal[ladder_cal.material==m].groupby("draw"):
            if m in INORGANIC:
                jobs.append(("B1",m,draw,-1,items(g),np.flatnonzero(~design)))
        for split,g in outer[outer.material==m].groupby("split"):
            test=np.flatnonzero(design & t.cond_id.isin(g[g.pool=="test"].cond_id))
            cand=loc.loc[sorted(g[g.pool=="candidate"].representative)].to_numpy()
            jobs.append(("B3",m,split,-1,cand,test))
            draws=selected[(selected.material==m)&(selected.split==split)]
            for rep,s in draws.groupby("rep"):
                jobs.append(("B2",m,split,rep,items(s),test))
    return jobs


def init_worker():
    global CACHE
    CACHE={}
    threadpool_limits(limits=1)


def material_data(m):
    if m not in CACHE:
        CACHE[m]=read(WORK/f"source_{m}.pkl")
    return CACHE[m]


def active(data,ix,test):
    ids=data["target"].row_id.to_numpy()
    cond=data["target"].cond_id.to_numpy()
    base=data["bases"][FULL]
    local=subset(base,ix)
    sel=[]
    log_depth=[]
    diagnostics=[]
    rows=[]
    forecasts=[]
    points=np.arange(len(ix))
    for k in range(1,11):
        start=perf_counter()
        mu,cov=TargetPosterior(local,sel,np.asarray(log_depth)).predict(points,GRID,FULL,covariance=True)
        var=np.maximum(cov.diagonal(),1e-15)
        score=(cov**2).sum(0)/(var+base["noise"])
        score[sel]=-np.inf
        j=int(score.argmax())
        elapsed=1000*(perf_counter()-start)
        depth=reveal(ids[ix[j]])
        diagnostics.append(dict(K=k,row_id=ids[ix[j]],cond_id=cond[ix[j]],depth_um=depth,
                      acquisition=score[j],pre_log_mean=mu[j],pre_latent_variance=var[j],
                      mean_squared_correlation=np.mean(cov[:,j]**2/(var*var[j])),
                      predicted_depth_percentile=(mu<=mu[j]).mean()))
        sel.append(j)
        log_depth.append(np.log(depth))
        start=perf_counter()
        result=TargetPosterior(base,ix[sel],np.asarray(log_depth)).predict(test,GRID,FULL)
        rows.append(dict(K=k,model=FULL,strategy=ALC,operation="active_update",acquire_ms=elapsed,
                         predict_ms=1000*(perf_counter()-start)))
        forecasts.append((k,FULL,ALC,result))
    return forecasts,rows,diagnostics


def job_file(job):
    exp,m,split,rep=job[:4]
    return WORK/f"forecast_{exp}_{m}_{split}_{rep}.pkl"


def fit_job(job):
    exp,m,split,rep,draw,test=job
    data=material_data(m)
    t=data["target"]
    ids=t.row_id.to_numpy()
    if exp=="B3":
        forecasts,rows,trajectory=active(data,draw,test)
    else:
        forecasts,rows,trajectory=[],[],[]
        for k,ix in draw:
            y=np.log([reveal(i) for i in ids[ix]])
            seed=20261125+MAT.index(m)*1000000+(100000 if exp=="B1" else 0)+int(split)*1000+(int(rep)+1)*100+k
            for model in METHODS:
                if model==TREE:
                    mean,sd,diag=tradaboost(data["xs"],data["ys"],data["q"][ix],y,data["q"][test],seed)
                else:
                    mean,sd,diag=fit_target(model,data["bases"][model],ix,y,test)
                rows.append(dict(K=k,model=model,strategy="random",operation="target_fit_predict",**diag))
                forecasts.append((k,model,"random",(mean,sd)))
    save(job_file(job),(ids[test],forecasts,rows,trajectory))
    return exp,m


def fit(workers):
    WORK.mkdir(parents=True,exist_ok=True)
    with Pool(min(4,workers)) as pool:
        for m in pool.imap_unordered(source_material,[m for m in MAT if not (WORK/f"source_{m}.pkl").exists()]):
            print("source ready",m,flush=True)
    jobs=[j for j in make_jobs() if not job_file(j).exists()]
    print("fitting",len(jobs),"trajectories",flush=True)
    with Pool(workers,initializer=init_worker) as pool:
        for n,(exp,m) in enumerate(pool.imap_unordered(fit_job,jobs),1):
            if n%25==0 or n==len(jobs):
                print("frozen",n,"/",len(jobs),exp,m,flush=True)


def init_score(slots):
    global SLOTS
    SLOTS=slots
    threadpool_limits(limits=1)


def score_job(job):
    exp,m,split,rep=job[:4]
    ids,forecasts,diag,trace=read(job_file(job))
    key=dict(experiment=exp,material=m,split=split,rep=rep)
    slots=SLOTS.loc[ids]
    depth=slots.depth_um.to_numpy()
    log_y=np.log(depth)
    def view(mask):
        term=terminal_index(slots[mask])
        return mask,term,terminal_mean(depth[mask],term)
    all_slots=np.ones(len(depth),bool)
    full=view(all_slots)
    cut=np.quantile(full[2],.75)
    views={"ladder":full,"ladder_strict_disjoint":view(slots.strict.to_numpy())} if exp=="B1" else {"design":full}
    z=ndtri(.975)
    rows=[]
    for k,model,policy,p in forecasts:
        if exp=="B3":
            dist=mixture_stats(*p,log_y,0.)
            mu,low,high,nll=[dist[c] for c in ["mean","low","high","nll"]]
            obs=dist["obs"]
        else:
            mu,obs=p
            low,high=mu-z*obs,mu+z*obs
            nll=.5*np.log(2*np.pi)+np.log(obs)+.5*((log_y-mu)/obs)**2
        for name,(mask,term,y) in views.items():
            point=terminal_mean(np.exp(mu[mask]),term)
            err=point-y
            deep=err[y>cut]
            prob=model!=TREE
            rows.append(dict(**key,K=k,model=model,strategy=policy,view=name,n_slots=int(mask.sum()),
                n_terminals=len(y),n_deep=len(deep),q75_um=cut,rmse_um=np.sqrt(np.mean(err**2)),
                mae_um=abs(err).mean(),log_rmse=np.sqrt(np.mean(np.log(point/y)**2)),
                r2=1-(err@err)/np.sum((y-y.mean())**2),deep_rmse_um=np.sqrt(np.mean(deep**2)),
                deep_bias_um=deep.mean(),deep_under_frac=(deep<0).mean(),
                picp_95=((low[mask]<=log_y[mask])&(log_y[mask]<=high[mask])).mean() if prob else np.nan,
                log_nll=nll[mask].mean(),rel_width_95=np.median(np.exp(high[mask]-mu[mask])-np.exp(low[mask]-mu[mask]))))
    return rows,[dict(**key,**row) for row in diag],[dict(**key,model=FULL,strategy=ALC,**row) for row in trace]


def comparisons(active):
    if not active:
        return {f"{FULL} - {model}":{FULL:1.,model:-1.} for model in METHODS}
    pairs=[(ALC,s) for s in POLICIES if s!=ALC]+[(IMSE,s) for s in [LOG,DELTA,"maximin_phys","random"]]+[(DELTA,LOG)]
    contrasts={f"{a} - {b}":{a:1.,b:-1.} for a,b in pairs}
    contrasts.update(global_minus_local={ALC:.5,LOG:-.5,IMSE:.5,DELTA:-.5},
                     delta_minus_log={DELTA:.5,LOG:-.5,IMSE:.5,ALC:-.5},
                     interaction={IMSE:1.,DELTA:-1.,ALC:-1.,LOG:1.})
    return contrasts


def summarize(df,active):
    method="strategy" if active else "model"
    groups=["view","K","material","split",method]
    units=df.groupby(groups,as_index=False)[METRICS].mean()
    summary=[]
    paired=[]
    for (view_name,k),block in units.groupby(["view","K"]):
        cache={}
        for (m,name),g in block.groupby(["material",method]):
            cache[m,name]=statistics(g.sort_values("split")[METRICS].to_numpy(),m,METRICS,False)
        scopes={m:[m] for m in MAT if m in set(block.material)}
        scopes[THREE]=INORGANIC
        if "CFRP" in scopes:
            scopes[FOUR]=MAT
        for scope,mats in scopes.items():
            key=dict(view=view_name,K=k,scope=scope,n_materials=len(mats),units_per_material=50 if view_name.startswith("ladder") else 20)
            estimates={}
            for name in block[method].unique():
                ps,bs=zip(*(cache[m,name] for m in mats))
                point,boot=np.mean(ps,axis=0),np.mean(bs,axis=0)
                estimates[name]=(point,boot)
                lo,hi=np.quantile(boot[:,0],[.025,.975])
                summary.append(dict(**key,**{method:name},**dict(zip(METRICS,point)),rmse_lo=lo,rmse_hi=hi))
            for name,weights in comparisons(active).items():
                point=sum(a*estimates[s][0] for s,a in weights.items())
                boot=sum(a*estimates[s][1] for s,a in weights.items())
                lo,hi=np.quantile(boot,[.025,.975],axis=0)
                for metric,p,l,h in zip(METRICS,point,lo,hi):
                    paired.append(dict(**key,contrast=name,metric=metric,delta=p,ci_low=l,ci_high=h))
    return pd.DataFrame(summary),pd.DataFrame(paired)


def evaluate(workers):
    OUT.mkdir(exist_ok=True)
    jobs=make_jobs()
    slots=pd.read_csv(B/"slot_inputs.csv").set_index("row_id")
    # Open held-out outcomes only in this scoring process, after forecast fitting.
    slots["depth_um"]=labels(slots.index)
    source_rows=[d for m in MAT for d in read(WORK/f"source_{m}.pkl")["rows"]]
    scores,diags,traces=[],list(source_rows),[]
    with Pool(workers,initializer=init_score,initargs=(slots,)) as pool:
        for rows,diag,trace in pool.imap_unordered(score_job,jobs):
            scores.extend(rows)
            diags.extend(diag)
            traces.extend(trace)
    sort=["experiment","material","split","rep","K","model","strategy"]
    old=pd.read_csv(D/"draw_metrics_pack_d.csv.gz")
    old=old[old.model==FULL]
    e1=old[(old.experiment=="B2")&(old.strategy=="random")&old.K.isin([5,10,15,20])]
    e2=old[old.experiment=="B1"]
    deterministic=old[(old.experiment=="B3") & old.strategy.isin(POLICIES)]
    random=old[(old.experiment=="B2")&((old.strategy=="random_curve")|((old.strategy=="random")&old.K.isin([5,10])))].assign(
        experiment="B3",strategy="random")
    meta=["view","n_slots","n_terminals","n_deep","q75_um"]
    old=pd.concat([e1,e2,deterministic,random],ignore_index=True)
    new=pd.DataFrame(scores)
    split_keys=["experiment","material","split","view"]
    sample_sizes=new[split_keys+meta[1:]].drop_duplicates()
    old=old[sort+["view"]+METRICS].merge(sample_sizes,on=split_keys,how="left")
    all_rows=pd.concat([new.assign(origin="pack_e"),old.assign(origin="pack_d")],
                       ignore_index=True).sort_values(sort+["view"])
    all_rows.to_csv(OUT/"draw_metrics_pack_e.csv.gz",index=False)
    diagnostics=pd.DataFrame(diags).sort_values(["material","model","operation","experiment","split","rep","K"])
    diagnostics.to_csv(OUT/"runtime_and_fit_diagnostics_pack_e.csv",index=False)
    trace=pd.DataFrame(traces).sort_values(["material","split","K"])
    trace.to_csv(OUT/"e3_active_log_alc_trajectory.csv",index=False)
    with threadpool_limits(limits=1):
        design,p1=summarize(all_rows[all_rows.experiment=="B2"],False)
        ladder,p2=summarize(all_rows[all_rows.experiment=="B1"],False)
        active,p3=summarize(all_rows[all_rows.experiment=="B3"],True)
    macro=design.scope.isin([THREE,FOUR])
    for name,table in [("e1_design_macro_summary",design[macro]),("e1_design_summary_by_material_K",design[~macro]),
                       ("e1_design_paired_vs_upshgp",p1),("e2_ladder_summary",ladder),("e2_ladder_paired_vs_upshgp",p2),
                       ("e3_active_2x2_summary_K5_K10",active[active.K.isin([5,10])]),
                       ("e3_active_2x2_learning_curve",active),("e3_active_2x2_paired",p3)]:
        table.to_csv(OUT/(name+".csv"),index=False)



if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["fit","evaluate"])
    parser.add_argument("--workers",type=int,default=min(16,os.cpu_count() or 1))
    args=parser.parse_args()
    if args.command=="fit":
        fit(args.workers)
    else:
        evaluate(args.workers)
