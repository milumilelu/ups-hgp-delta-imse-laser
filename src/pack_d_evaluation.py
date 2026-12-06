"""Score independent Pack D frozen mixtures, pair with the identical historical rows."""
from multiprocessing import Pool

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .replay_inputs import DEPLOY, EXTERNAL, GP, KEYS, OFFSET, TARGET
from .pack_b_evaluation import FOUR, THREE, TAIL, measure, statistics, terminal_index, terminal_mean
from .mixture_evaluation import CORE, IMSE, mixture_stats
from .pack_c_models import FULL as C_FULL
from .pack_d_models import DOUBLE, FULL, HALF, INDEP, MAP
from .paths import REPLAY
from .plan_c_stage0_contract import INORGANIC, MAT, labels


def init_score(slots,noises,old):
    global SLOTS,NOISE,OLD_ROWS
    SLOTS,NOISE,OLD_ROWS=slots,noises,old
    threadpool_limits(limits=1)


def score_file(path):
    exp,m,s,r=path.stem.split("_")
    key=dict(experiment=exp,material=m,split=int(s),rep=int(r))
    old=OLD_ROWS[exp,m,int(s),int(r)].copy()
    parts=[]; audits=[]
    with np.load(path) as new:
        ids=new["row_id"]
        slots=SLOTS.loc[ids]
        assert slots.material.eq(m).all() and (m!="CFRP" or slots.block.eq("design").all())
        y=np.log(slots.depth_um.to_numpy())
        cut=np.quantile(terminal_mean(slots.depth_um.to_numpy(),terminal_index(slots)),.75)
        views={"design":np.ones(len(ids),bool)} if exp!="B1" else {
               "ladder":np.ones(len(ids),bool),"ladder_strict_disjoint":slots.strict.to_numpy()}
        cached={}
        for i,(name,k,policy) in enumerate(zip(new["model"],new["K"],new["strategy"])):
            noise=NOISE[m,FULL if name in [MAP,INDEP,"quadrature241"] else name]
            dist=mixture_stats(*(new[str(i)+label] for label in ["w","mu","sd"]),y,noise)
            if name==FULL:
                cached[k]=dist
            if name=="quadrature241":
                coarse=cached[k]
                audits.append(dict(**key,K=k,check="grid121_vs241",**{
                    "max_abs_"+field:np.max(abs(value-coarse[field])) for field,value in dist.items()}))
                continue
            mu,obs=dist["mean"],dist["obs"]
            lo,hi=dist["low"],dist["high"]
            for view,mask in views.items():
                pred=np.stack([mu[mask],dist["latent"][mask],obs[mask]])[None,:,:]
                row=measure(pred,slots[mask],cut).iloc[0].to_dict()
                row.update(picp_95_moment=row["picp_95"],log_nll_moment=row["log_nll"],
                           picp_95=np.mean((y[mask]>=lo[mask])&(y[mask]<=hi[mask])),
                           log_nll=dist["nll"][mask].mean(),rel_width_95=np.median(
                           np.exp(hi[mask]-mu[mask])-np.exp(lo[mask]-mu[mask])))
                parts.append(dict(**key,view=view,model=name,strategy=policy,K=k,**row))
    return pd.concat([pd.DataFrame(parts),old],ignore_index=True),audits


def summarize(data,active=False):
    summary=[];paired=[]
    tails=data.experiment.iloc[0]!="B1"
    fields=CORE+(TAIL if tails else [])
    for (view,k),group in data.groupby(["view","K"]):
        cache={}; neg={}
        for (m,name,policy),g in group.groupby(["material","model","strategy"]):
            g=g.sort_values("split")
            cache[m,name,policy]=statistics(g[CORE].to_numpy(),m,CORE,tails)
            if not active and tails:
                refs=group[(group.material==m)&(group.strategy==policy)]
                counts=[]
                for ref in [GP,TARGET]:
                    comp=refs[refs.model==ref].sort_values("split")
                    assert np.array_equal(comp.split,g.split)
                    counts.append(int(np.sum(g.rmse_um.to_numpy()>comp.rmse_um.to_numpy())))
                neg[m,name,policy]=counts
        scopes={m:[m] for m in group.material.unique()}
        scopes[THREE]=INORGANIC
        if tails:
            scopes[FOUR]=MAT
        for scope,mats in scopes.items():
            common=set.intersection(*[{(n,p) for mm,n,p in cache if mm==m} for m in mats])
            stats={}
            key=dict(view=view,scope=scope,K=k,units_per_material=(20 if tails else 50),n_materials=len(mats))
            for name,policy in sorted(common):
                points,draws=zip(*(cache[m,name,policy] for m in mats))
                point=np.mean(points,0);boot=np.mean(draws,0)
                stats[name,policy]=point,boot
                entry=dict(**key,model=name,strategy=policy,**dict(zip(fields,point)))
                if neg:
                    entry["neg_folds_vs_public_gp"],entry["neg_folds_vs_target_phys"]=np.sum([neg[m,name,policy] for m in mats],axis=0)
                    entry["fold_comparisons"]=len(mats)*20
                summary.append(entry)
            anchor=(FULL,IMSE if active else "random")
            for ref in sorted(common-{anchor}):
                delta=stats[anchor][0]-stats[ref][0]
                bs=stats[anchor][1]-stats[ref][1]
                for col,d,b in zip(fields,delta,bs.T):
                    if np.isfinite(d):
                        lo,hi=np.quantile(b,[.025,.975])
                        paired.append(dict(**key,model=FULL,strategy=anchor[1],reference=ref[0],ref_strategy=ref[1],
                                           metric=col,delta=d,ci_low=lo,ci_high=hi,bootstrap=10000))
    return pd.DataFrame(summary),pd.DataFrame(paired)



def evaluate(out):
    nesting=pd.read_csv(out/"nesting_checks.csv")
    kernel=pd.read_csv(out/"thermal_kernel_checks.csv")
    assert len(nesting)==232 and nesting[["max_abs_mean","max_abs_latent_sd"]].to_numpy().max()<1e-9
    assert len(kernel)==12 and kernel[["schur","min_eigenvalue"]].to_numpy().min()>0
    slots=pd.read_csv(REPLAY/"slot_inputs.csv").set_index("row_id")
    assert slots.loc[slots.material=="CFRP","block"].eq("design").all()
    slots["depth_um"]=labels(slots.index)
    fits=pd.read_csv(out/"source_fits_pack_d.csv")
    noise=fits.set_index(["material","model"]).sigma_eps.pow(2).to_dict()
    old=pd.read_csv(REPLAY/"historical_scores.csv.gz")
    groups={key:g for key,g in old.groupby(["experiment","material","split","rep"])}
    frames=[]; checks=[]
    with Pool(4,initializer=init_score,initargs=(slots,noise,groups)) as pool:
        for i,(part,rows) in enumerate(pool.imap_unordered(score_file,sorted((out/"frozen").glob("*.npz"))),1):
            frames.append(part); checks.extend(rows)
            if i%100==0:
                print("scored",i,"/630",flush=True)
    scores=pd.concat(frames,ignore_index=True)
    same=(scores.model==FULL)&(scores.material!="CFRP")&(scores.experiment!="B3")&(scores.strategy=="random")
    scores=pd.concat([scores,scores[same].assign(model=INDEP)],ignore_index=True)
    scores=scores[KEYS+["view"]+CORE].sort_values(KEYS+["view"])
    assert not scores.duplicated(KEYS+["view"]).any() and len(checks)==40
    scores.to_csv(out/"draw_metrics_pack_d.csv.gz",index=False)
    audit=pd.DataFrame(checks).sort_values(["material","split","K"])
    audit.to_csv(out/"quadrature_convergence.csv",index=False)
    timing=pd.read_csv(out/"runtime_benchmarks.csv").assign(check="runtime")
    pd.concat([kernel.assign(check="thermal_positive_definite"),nesting,audit,timing],ignore_index=True).to_csv(
        out/"nesting_and_quadrature_checks.csv",index=False)
    b1=scores[scores.experiment=="B1"]
    b2=scores[(scores.experiment=="B2")&(scores.strategy=="random")]
    cols=["experiment","material","split","K","model","strategy","view"]
    units=b2.groupby(cols,as_index=False)[CORE].mean()
    assert b2.groupby(cols).size().eq(5).all()
    assert len(b1[b1.model==FULL])==1200 and len(b2[b2.model==FULL])==1600
    sm,paired=summarize(b1)
    sm.to_csv(out/"d1_ladder_summary.csv",index=False)
    paired.to_csv(out/"d1_ladder_paired.csv",index=False)
    sm,paired=summarize(units)
    sm[sm.scope.isin(MAT)].to_csv(out/"d2_outer_summary_by_material_K.csv",index=False)
    sm[~sm.scope.isin(MAT)].to_csv(out/"d2_outer_macro_summary.csv",index=False)
    paired.to_csv(out/"d2_outer_paired_comparisons.csv",index=False)
    contest=paired[paired.scope.isin(MAT)&paired.reference.isin(EXTERNAL+[DEPLOY,OFFSET])&paired.metric.eq("rmse_um")].copy()
    assert len(contest)==112
    contest["lower_mean"]=contest.delta<0
    contest["paired_win"]=contest.ci_high<0
    contest["paired_loss"]=contest.ci_low>0
    contest.to_csv(out/"d2_material_benchmark_decisions.csv",index=False)
    deterministic=scores[scores.experiment=="B3"].copy()
    random=scores[(scores.experiment=="B2") & scores.model.eq(FULL) &
                  (scores.strategy.eq("random_curve") | scores.K.isin([5,10]))].assign(experiment="B3",strategy="random")
    curves=pd.concat([deterministic[deterministic.model.isin([FULL,MAP])],random])
    trace=pd.read_csv(out/"d3_trajectory_diagnostics.csv")
    detail=curves.merge(trace,on=KEYS,validate="one_to_one")
    assert len(detail)==len(trace)==8000
    trace_fields=["depth_um","pre_log_mean","pre_latent_variance","mean_squared_correlation","predicted_depth_percentile",
                  "leverage_percentile","min_distance_previous"]
    curve=detail.groupby(cols,as_index=False)[CORE+trace_fields].mean()
    curve["replicates"]=np.where(curve.strategy=="random",5,1)
    assert len(curve)==4800
    curve.to_csv(out/"d3_active_learning_curve.csv",index=False)
    historical_random=units[(units.model.isin([C_FULL,DEPLOY,OFFSET,GP]))&units.K.isin([5,10])].assign(experiment="B3")
    b3=pd.concat([curve,deterministic[~deterministic.model.isin([FULL,MAP])],historical_random],ignore_index=True)
    b3=b3[b3.K.isin([5,10])]
    assert not b3.duplicated(cols).any()
    sm,paired=summarize(b3,True)
    sm.to_csv(out/"d3_active_summary_K5_K10.csv",index=False)
    paired.to_csv(out/"d3_active_paired_comparisons.csv",index=False)
