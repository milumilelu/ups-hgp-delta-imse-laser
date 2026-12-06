"""Recorded splits, label revelation, and historical model identifiers."""

from functools import lru_cache

import numpy as np
import pandas as pd

from .paths import REPLAY
from .plan_c_stage0_contract import BUDGETS, INORGANIC, MAT, labels, metadata
from .process_features import prepare

SEED = 20261125
DEPLOY = "ours_v2_by_metadata"
OFFSET = "ours_v2_offset_by_metadata"
RIGID = "abl_pool_phys_rigid"
V1 = "ours_v1_thermal_rigid"
THERM = "ours_v2_thermal_adapt"
NO = "ours_v2_nothermal_adapt"
GP = "pub_gp_raw_cap10"
POOL_RAW = "pub_naive_pool_raw"
TARGET = "target_phys_gp"
EXTERNAL = [GP, "pub_svr_raw", POOL_RAW, "pub_mtgp_raw", "pub_mtgp_phys"]
KEYS = ["experiment", "material", "split", "rep", "strategy", "K", "model"]
POLICIES = ["maximin_phys", "active_log_var", "active_linear_var", "active_delta_imse"]


@lru_cache(None)
def test_rows():
    rows = pd.read_csv(REPLAY / "test_rows.csv")
    keys = ["experiment", "material", "split", "rep"]
    return {key: group.row_id.to_numpy() for key, group in rows.groupby(keys, sort=False)}


@lru_cache(None)
def reveal(row_id):
    return float(labels([row_id]).loc[row_id])


def eligible():
    return prepare(metadata().assign(depth_um=np.nan)).reset_index(drop=True)


def jobs_for(m,target,stage0,outer,selected):
    lookup=pd.Series(np.arange(len(target)),index=target.row_id)
    design=target[target.block=="design"]
    ladder=target[target.block=="ladder"]
    jobs=[]
    def add(exp,split,rep,items,test):
        ids = test_rows()[exp, m, split, rep]
        assert set(ids)==set(test.row_id)
        jobs.append((exp,split,rep,items,lookup.loc[ids].to_numpy()))
    if m in INORGANIC:
        strict=set(ladder.cond_id)-set(design.cond_id)
        for draw,s in stage0[stage0.material==m].groupby("draw"):
            items=[]
            for k,g in s.groupby("K"):
                ix=lookup.loc[g.row_id].to_numpy()
                group=target.iloc[ix]
                assert group.block.eq("design").all() and group.cond_id.nunique()==k and set(group.cond_id).isdisjoint(strict)
                items.append((k,ix))
            assert [k for k,_ in items]==list(BUDGETS)
            add("B1",draw,-1,items,ladder)
    else:
        assert len(ladder)==0 and (len(design),design.cond_id.nunique())==(127,115)
    for split,g in outer[outer.material==m].groupby("split"):
        cand=g[g.pool=="candidate"].sort_values("order")
        tests=g[g.pool=="test"]
        assert set(cand.cond_id).isdisjoint(tests.cond_id) and len(cand)==40
        perm=np.random.default_rng(SEED+1000*MAT.index(m)+split).permutation(sorted(design.cond_id.unique()))
        assert np.array_equal(perm,g.sort_values("order").cond_id)
        representatives=design.sort_values("row_id").drop_duplicates("cond_id").set_index("cond_id").row_id
        assert np.array_equal(cand.representative,representatives.loc[cand.cond_id])
        test=design[design.cond_id.isin(tests.cond_id)]
        for rep,s in selected[(selected.material==m)&(selected.split==split)].groupby("rep"):
            items=[]
            perm=np.random.default_rng(SEED+100000+1000*MAT.index(m)+50*split+rep).permutation(cand.cond_id)
            for k,gk in s.groupby("K"):
                gk=gk.sort_values("order")
                assert np.array_equal(gk.cond_id,perm[:k]) and np.array_equal(gk.row_id,representatives.loc[gk.cond_id])
                items.append((k,lookup.loc[gk.row_id].to_numpy()))
            add("B2",split,rep,items,test)
        add("B3",split,-1,lookup.loc[sorted(cand.representative)].to_numpy(),test)
    assert len(jobs)==(170 if m in INORGANIC else 120)
    return jobs
