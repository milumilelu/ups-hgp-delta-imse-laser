"""Pack D atomic forecasts on Pack B/C frozen acquisitions and test rows."""
import argparse
import tempfile
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .paths import DATA, OUTPUTS, REPLAY
from .plan_c_stage0_contract import INORGANIC, MAT, labels, sources
from .process_features import direct_features
from .replay_inputs import POLICIES, eligible, jobs_for, reveal
from .pack_c_models import nesting, subset
from .pack_d_models import (AUDIT_GRID, FACTORS, FULL, GRID, INDEP, MAP, TargetPosterior, fit_source, thermal_kernel)

OUT=OUTPUTS/"pack_d_20261125"
def trajectory(base,phys,ids,cond,model,policy,order=None):
    """This interface contains precisely the 40 candidates and a selected-slot label reader."""
    assert list(ids)==sorted(ids) and len(set(cond))==len(ids)==40
    scale=phys.std(0)
    z=(phys-phys.mean(0))/np.where(scale==0,1,scale)
    distances=cdist(z,z)
    chosen=[]; depths=[]; diagnostics=[]; times=[]
    for k in range(1,11):
        start=perf_counter()
        obj=TargetPosterior(base,chosen,np.log(depths))
        mu,cov=obj.predict(np.arange(40),GRID,model,covariance=True)
        var=np.maximum(np.diag(cov),1e-15)
        if policy=="random":
            i=int(order[k-1])
        elif policy=="maximin_phys":
            score=distances[:,chosen].min(1) if chosen else -np.linalg.norm(z-z.mean(0),axis=1)
        elif policy=="active_log_var":
            score=var.copy()
        elif policy=="active_linear_var":
            score=2*mu+np.log(np.maximum(var,1e-12))
        else:
            score=np.exp(2*(mu-mu.max()))@np.square(cov)/(var+base["noise"])
        if policy!="random":
            score[chosen]=-np.inf
            i=int(score.argmax())
        times.append(1000*(perf_counter()-start))
        # Only the winning identifier can be observed.
        depth=reveal(ids[i])
        leverage=np.mean(cov[:,i]**2/(var*var[i]))
        diagnostics.append(dict(K=k,row_id=ids[i],cond_id=cond[i],depth_um=depth,pre_log_mean=mu[i],
                    pre_latent_variance=var[i],mean_squared_correlation=leverage,
                    min_distance_previous=distances[i,chosen].min() if chosen else np.nan,
                    predicted_depth_percentile=(mu<=mu[i]).mean(),leverage_percentile=(
                        (np.mean(cov**2/(var[:,None]*var),axis=0)<=leverage+1e-14).mean())))
        chosen.append(i);depths.append(depth)
    return np.array(chosen),np.log(depths),diagnostics,times


def init_state(state):
    global S
    S=state
    threadpool_limits(limits=1)


def fit_trajectory(job):
    exp,split,rep,items,test=job
    keys=dict(material=S["material"],experiment=exp,split=split,rep=rep)
    arrays={"row_id":S["ids"][test].astype(str)}
    indices=[];timings=[];checks=[];selected=[]
    def save(name,k,strategy,result):
        prefix=str(len(indices))
        indices.append((name,k,strategy))
        for label,arr in zip(["w","mu","sd"],result):
            arrays[prefix+label]=arr
    def prediction(base,ix,y,mode,name,k,strategy,grid=GRID):
        start=perf_counter()
        result=TargetPosterior(base,ix,y).predict(test,grid,mode)
        weights,means,sds=result
        mean=weights@means
        obs_sd=np.sqrt(weights@((means-mean)**2+sds**2))
        arrays[str(len(indices))+"moments"]=np.stack([mean,obs_sd])
        timings.append(dict(**keys,K=k,model=name,strategy=strategy,operation="target_update",ms=1000*(perf_counter()-start)))
        save(name,k,strategy,result)
    if exp=="B3":
        candidates=items
        base=S["bases"][FULL]
        local=subset(base,candidates)
        for model,policy in [(FULL,p) for p in POLICIES]+[(MAP,"active_delta_imse")]:
            order,y,rows,times=trajectory(local,S["x"][candidates],S["ids"][candidates],S["conds"][candidates],model,policy)
            selected.extend(dict(**keys,model=model,strategy=policy,**row) for row in rows)
            if policy=="active_delta_imse":
                timings.extend(dict(**keys,K=i+1,model=model,strategy=policy,operation="acquisition_step",ms=t) for i,t in enumerate(times))
            for k in range(1,11):
                prediction(base,candidates[order[:k]],y[:k],model,model,k,policy)
    else:
        for k,ix in items:
            y=np.log([reveal(i) for i in S["ids"][ix]])
            for model in [FULL,MAP,HALF,DOUBLE]+([INDEP] if S["material"]=="CFRP" else []):
                base=S["bases"][FULL if model==MAP else model]
                prediction(base,ix,y,model,model,k,"random")
            if exp=="B2" and split<5 and rep==0 and k in [5,10]:
                prediction(S["bases"][FULL],ix,y,FULL,"quadrature241",k,"random",AUDIT_GRID)
            if (exp=="B1" and split<10) or (exp=="B2" and rep==0 and split<7):
                dm,ds=nesting(S["joint"],S["bases"][FULL],ix,y,test)
                checks.append(dict(**keys,K=k,check="sigma0_joint",max_abs_mean=dm,max_abs_latent_sd=ds))
    if exp=="B2":
        candidates=S["candidates"][split]
        local=subset(S["bases"][FULL],candidates)
        pos={j:i for i,j in enumerate(candidates)}
        prefix=np.array([pos[j] for j in dict(items)[10]])
        order,y,rows,_=trajectory(local,S["x"][candidates],S["ids"][candidates],S["conds"][candidates],FULL,"random",prefix)
        selected.extend(dict(**(keys|{"experiment":"B3"}),model=FULL,strategy="random",**row) for row in rows)
        for k in range(1,11):
            if k not in [5,10]:
                prediction(S["bases"][FULL],candidates[order[:k]],y[:k],FULL,FULL,k,"random_curve")
    arrays["model"]=np.array([i[0] for i in indices])
    arrays["K"]=np.array([i[1] for i in indices])
    arrays["strategy"]=np.array([i[2] for i in indices])
    np.savez_compressed(S["folder"]/"frozen"/f"{exp}_{S['material']}_{split}_{rep}.npz",**arrays)
    return selected,timings,checks


def fit(folder):
    data = eligible()
    (folder/"frozen").mkdir()
    refs=pd.read_csv(DATA/"material_references.csv").set_index("material")
    thermal={m:refs.loc[m,["log_a_ref","log_threshold_ref"]].to_numpy(float) for m in INORGANIC}
    outer=pd.read_csv(REPLAY/"b2_outer_splits.csv")
    selected=pd.read_csv(REPLAY/"b2_selected_labels.csv")
    cal=pd.read_csv(REPLAY/"plan_c_selected_labels.csv",usecols=["material","draw","K","row_id"])
    fits=[]; timings=[]; nest=[]; trajectories=[]
    kernel_rows=[]
    kernels={}
    for m in MAT:
        for model,factor in FACTORS.items():
            kernel=thermal_kernel(m,sources(m),thermal,factor)
            kernels[m,model]=kernel
            kernel_rows.append(dict(material=m,model=model,**kernel[2]))
    for m in MAT:
        src=data[data.material.isin(sources(m))]
        assert not src.material.isin([m,"CFRP"]).any()
        target=data[data.material==m].reset_index(drop=True)
        x=direct_features(target)
        sy=np.log(labels(src.row_id).loc[src.row_id].to_numpy())
        jobs=jobs_for(m,target,cal,outer,selected)
        source_jobs=[(name,m,direct_features(src),sy,src.material.to_numpy(),x,sources(m),*kernels[m,name]) for name in FACTORS]
        bases={}; joint=None
        with Pool(4,initializer=init_state,initargs=({},)) as pool:
            for name,base,raw,diag in pool.imap_unordered(fit_source,source_jobs):
                bases[name]=base
                if raw is not None:
                    joint=raw
                fits.append(diag)
                print(m,name,"source frozen",flush=True)
        if m=="CFRP":
            bases[INDEP]=dict(mean=np.full(len(x),joint["mu"]),cov=joint["prior"],proc=bases[FULL]["proc"],noise=bases[FULL]["noise"])
        candidates={s:ix for exp,s,_,ix,_ in jobs if exp=="B3"}
        state=dict(candidates=candidates,material=m,folder=folder,bases=bases,joint=joint,ids=target.row_id.to_numpy(),conds=target.cond_id.to_numpy(),x=x)
        with Pool(4,initializer=init_state,initargs=(state,)) as pool:
            for i,(p,t,n) in enumerate(pool.imap_unordered(fit_trajectory,jobs),1):
                trajectories.extend(p);timings.extend(t);nest.extend(n)
                if i%50==0 or i==len(jobs):
                    print(m,i,"/",len(jobs),flush=True)
    assert len(nest)==232 and len(trajectories)==8000 and len(fits)==12
    pd.DataFrame(fits).sort_values(["material","model"]).to_csv(folder/"source_fits_pack_d.csv",index=False)
    pd.DataFrame(kernel_rows).to_csv(folder/"thermal_kernel_checks.csv",index=False)
    pd.DataFrame(nest).to_csv(folder/"nesting_checks.csv",index=False)
    pd.DataFrame(trajectories).sort_values(["material","split","model","strategy","K"]).to_csv(folder/"d3_trajectory_diagnostics.csv",index=False)
    t=pd.DataFrame(timings)
    t=pd.concat([t,pd.DataFrame([dict(model=f["model"],operation="source_fit",ms=f["runtime_ms"]) for f in fits])])
    t.groupby(["operation","model"]).ms.agg(n="size",mean_ms="mean",p95_ms=lambda a:a.quantile(.95),max_ms="max").to_csv(folder/"runtime_benchmarks.csv")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("step",choices=["fit","evaluate"])
    with threadpool_limits(limits=1):
        if parser.parse_args().step=="fit":
            if OUT.exists():
                raise FileExistsError(OUT)
            OUTPUTS.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=OUTPUTS,prefix="pack_d_fitting_") as tmp:
                stage=Path(tmp)/OUT.name
                stage.mkdir()
                fit(stage)
                stage.rename(OUT)
            print("Pack D predictions frozen",flush=True)
        else:
            from .pack_d_evaluation import evaluate
            evaluate(OUT)
