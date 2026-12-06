"""Freeze the four LOMO folds first; descriptive label audit is a separate command."""
import argparse
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .paths import DATA, OUTPUTS, REPLAY
from .process_features import BUDGETS, MATERIALS as INORGANIC, SEED, direct_features, prepare

MAT = (*INORGANIC, "CFRP")
OUT = OUTPUTS / "stage0"
CANON = DATA / "e0_canonical_slots.csv"
KEY = ["material","draw","K"]
AXES = ["tau_fs","f_kHz","h_um","v_mm_s","N"]
TERMS = ["cond_id","N"]


def metadata():
    return pd.read_csv(CANON, usecols=["material","row_id","block","in_current_scope","cond_id",*AXES])


def labels(ids):
    meta = pd.read_csv(CANON, usecols=["row_id","material","block"])
    wanted = meta.row_id.isin(ids) & (meta.material.ne("CFRP") | meta.block.eq("design"))
    return pd.read_csv(CANON, skiprows=1+np.flatnonzero(~wanted), usecols=["row_id","depth_um"]).set_index("row_id").depth_um


def frame():
    return prepare(metadata().assign(depth_um=np.nan)).reset_index(drop=True)


def sources(m):
    return [s for s in INORGANIC if s != m]


def design():
    OUT.mkdir(parents=True, exist_ok=False)
    pool = pd.read_csv(REPLAY/"fixed_pools.csv")
    chosen = pd.read_csv(REPLAY/"selected_labels.csv")
    c = frame().query("material=='CFRP'").sort_values("row_id")
    cond = np.array(sorted(c.cond_id.unique()))
    assert len(c)==127 and len(cond)==115 and c.block.eq("design").all()
    candidates = np.random.default_rng(SEED+3).permutation(cond)[:40]
    cpool = pd.DataFrame({"material":"CFRP","cond_id":cond,"pool":np.where(np.isin(cond,candidates),"candidate","test")})
    reps = c.drop_duplicates("cond_id")
    rows = []
    for draw in range(50):
        order = np.random.default_rng(SEED+30100+draw).permutation(candidates)
        for k in BUDGETS:
            sub = reps[reps.cond_id.isin(order[:k])].assign(draw=draw,K=k)
            rows.append(sub[chosen.columns])
    p = pd.concat([pool,cpool],ignore_index=True)
    sel = pd.concat([chosen,*rows],ignore_index=True)
    p.to_csv(OUT/"plan_c_pools.csv",index=False)
    sel.to_csv(OUT/"plan_c_selected_labels.csv",index=False)
    pd.testing.assert_frame_equal(pool,pd.read_csv(OUT/"plan_c_pools.csv").query("material!='CFRP'"))
    pd.testing.assert_frame_equal(chosen,pd.read_csv(OUT/"plan_c_selected_labels.csv").query("material!='CFRP'"))
    assert sel.merge(p,on=["material","cond_id"]).pool.eq("candidate").all()
    assert p.groupby(["material","cond_id"]).size().eq(1).all()
    for (_,_,k),g in sel.groupby(KEY):
        assert len(g)==g.cond_id.nunique()==k
    protocol = dict(seed=SEED, budgets=BUDGETS,draws=50,source_folds={m:sources(m) for m in MAT},
        source_blocks=["design","ladder"],target_block="design",cfrp_eligible="design only, never a source",
        constants={"P_W":5.3333,"W0_UM":4.0},eligibility="inorganic positive membership from frozen split IDs; verify scoped positive IDs independently in audit; CFRP scoped design",
        pools="inorganic tables reused in order; CFRP index=3, first 40 permuted sorted IDs, lexicographically first row_id",
        labels="one slot per distinct condition; whole basic conditions held out",
        audit="depth distributions audit only; overlap is fraction inside all five marginal source ranges in physical coordinates",
        scoring="terminal means in micrometres before any metric; test quartiles only in evaluate")
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf8")
    print("Frozen 4 folds; both inorganic tables match saved rows exactly.")


def audit():
    data = frame()
    eligible = metadata().query("in_current_scope and (material!='CFRP' or block=='design')")
    y = labels(eligible.row_id)
    assert set(y[y>0].index)==set(data.row_id)
    data["depth_um"] = data.row_id.map(y)
    pools = pd.read_csv(OUT/"plan_c_pools.csv")
    rows = []
    for m in MAT:
        src = data[data.material.isin(sources(m))]
        x = direct_features(src)
        target = data[(data.material==m)&(data.block=="design")].merge(pools,on=["material","cond_id"])
        cand = target[target.pool=="candidate"]
        for name,g in [("source",src),("candidate_all",cand),("candidate_representative",cand.sort_values("row_id").drop_duplicates("cond_id")),("test",target[target.pool=="test"])]:
            u = direct_features(g)
            inside = (u>=x.min(axis=0)) & (u<=x.max(axis=0))
            rows.append(dict(material=m,role=name,n_slots=len(g),basic_conditions=len(g.drop_duplicates(["material","cond_id"])),
                terminals=len(g.drop_duplicates(["material",*TERMS])),depth_min=g.depth_um.min(),depth_median=g.depth_um.median(),
                depth_mean=g.depth_um.mean(),depth_max=g.depth_um.max(),v_min=g.v_mm_s.min(),v_max=g.v_mm_s.max(),
                fraction_source_box=inside.all(axis=1).mean(),**{f"overlap_u{i}":v for i,v in enumerate(inside.mean(axis=0))}))
    pd.DataFrame(rows).to_csv(OUT/"plan_c_data_audit.csv",index=False)
    print(pd.DataFrame(rows)[["material","role","n_slots","terminals","fraction_source_box"]].to_string(index=False))


def score_terminals(t, q75):
    y, p = t.depth_um.to_numpy(), t.pred_um.to_numpy()
    e = p-y
    deep = e[y>q75]
    return dict(rmse_um=np.sqrt(np.mean(e**2)),mae_um=np.mean(abs(e)),log_rmse=np.sqrt(np.mean(np.log(p/y)**2)),
        r2=1-np.sum(e**2)/np.sum((y-y.mean())**2),q75_um=q75,deep_rmse_um=np.sqrt(np.mean(deep**2)),
        deep_bias_um=deep.mean(),deep_under_frac=(deep<0).mean(),n_terminals=len(y))


def evaluate_predictions(pred, monotone):
    truth = labels(pred.row_id.unique())
    p = pred.assign(depth_um=pred.row_id.map(truth))
    keys = KEY+["model"]
    t = p.groupby(keys+TERMS,as_index=False)[["depth_um","pred_um"]].mean()
    cut = t.drop_duplicates(["material",*TERMS]).groupby("material").depth_um.quantile(.75)
    metrics = pd.DataFrame([{**dict(zip(keys,k)),**score_terminals(g,cut[k[0]])} for k,g in t.groupby(keys)])
    metrics = metrics.merge(monotone,on=keys,validate="one_to_one")
    base = metrics[metrics.model=="target_phys_gp"][KEY+["rmse_um"]].rename(columns={"rmse_um":"target_rmse"})
    metrics = metrics.merge(base,on=KEY)
    metrics["delta_rmse_um"] = metrics.rmse_um-metrics.target_rmse
    return metrics,t


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step",choices=["design","evaluate"])
    with threadpool_limits(limits=1):
        {"design":design,"evaluate":audit}[parser.parse_args().step]()
