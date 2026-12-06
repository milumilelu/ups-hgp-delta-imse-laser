"""Run the supplementary S1–S6 diagnostics."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, ndtr, ndtri
from scipy.stats import qmc, spearmanr
from threadpoolctl import threadpool_limits

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .paths import DATA, OUTPUTS, REPLAY
from .replay_inputs import DEPLOY, EXTERNAL, OFFSET
from .pack_b_evaluation import FOUR, THREE, statistics, terminal_index, terminal_mean
from .mixture_evaluation import IMSE, mix_quantile, mixture_stats
from .pack_c_models import subset
from .pack_d_models import FULL, GRID, TargetPosterior, fit_source, thermal_kernel
from .pack_e_baselines import AR, AT, LV, METHODS, frozen_main
from .pack_e_runner import WORK, data_inputs, read
from .plan_c_stage0_contract import BUDGETS, INORGANIC, MAT
from .plan_c_stage0_contract import direct_features, labels, sources
from .plan_c_stage1_gp import standardized
from .process_features import W0_UM, prepare

PACK_D = OUTPUTS / "pack_d_20261125"
PACK_E = OUTPUTS / "pack_e_20261125"
PACK_E_FORECASTS = WORK
OUT = OUTPUTS / "supplement"
LADDER = "ladder_strict_disjoint"
SEED = 20261204
RAW = "UPS-HGP (Raw-Log)"
PHYSICAL = "UPS-HGP (Full, Physical-Load)"
POOL = "Delta-IMSE (40-pool)"
SOBOL = "Delta-IMSE-Grid"
SCORES = ["rmse_um", "deep_rmse_um", "deep_bias_um", "picp_95", "log_nll", "rel_width_95"]
PRIMARY = ["rmse_um", "deep_rmse_um", "picp_95", "log_nll"]
DEEP = ["deep_picp_95", "deep_rel_width_95", "deep_bias_um"]
POINT = ["rmse_um", "deep_rmse_um", "deep_bias_um", "overall_bias_um"]
Z95 = ndtri(.975)


def first_pass_pair():
    slots = pd.read_csv(DATA / "e0_canonical_slots.csv")
    pair = slots.query(
        "material == 'ZrO2' and session == 'zro2_60_pass' and N == 1 and tau_fs == 1000 and f_kHz == 40"
    ).sort_values("h_um")
    return prepare(pair)


def periodic_area_field(row, phase_nodes):
    # The first nonconstant along-scan harmonic is below 2e-88 for this pair.
    phase = (np.arange(phase_nodes) + .5) / phase_nodes
    harmonic = np.arange(1, 17)
    coefficient = np.exp(-np.pi**2 * W0_UM**2 * harmonic**2 / (2 * row.h_um**2))
    normalized = 1 + 2 * np.sum(coefficient[:, None] *
                                np.cos(2 * np.pi * harmonic[:, None] * phase), axis=0)
    return row.q_pass_J_cm2 * normalized


def survival_bound(field_a, field_b):
    thresholds = np.unique(np.r_[field_a, field_b])
    count_a = len(field_a) - np.searchsorted(np.sort(field_a), thresholds, side="right")
    count_b = len(field_b) - np.searchsorted(np.sort(field_b), thresholds, side="right")
    active = count_a > 0
    ratio = (count_b[active] / len(field_b)) / (count_a[active] / len(field_a))
    index = np.argmin(ratio)
    return min(1.0, float(ratio[index])), float(thresholds[active][index])


def first_pass_capacity():
    pair = first_pass_pair()
    field_a, field_b = [periodic_area_field(row, 16384) for row in pair.itertuples()]
    monotone_bound, monotone_threshold = survival_bound(field_a, field_b)
    log_a, log_b = np.log(field_a), np.log(field_b)

    def threshold_ratio(log_threshold):
        epsilon = .25
        a = (epsilon * np.logaddexp(0, (log_a - log_threshold) / epsilon)).mean()
        b = (epsilon * np.logaddexp(0, (log_b - log_threshold) / epsilon)).mean()
        return b / a

    log_thresholds = np.linspace(-20, 25, 1001)
    index = np.argmin([threshold_ratio(value) for value in log_thresholds])
    fit = minimize_scalar(threshold_ratio, bounds=(log_thresholds[index - 1], log_thresholds[index + 1]),
                          method="bounded")
    observed = pair.depth_um.iloc[1] / pair.depth_um.iloc[0]
    return dict(
        contrast="ZrO2, zro2_60_pass, tau1000fs, f40kHz; A(h6,v25), B(h10,v15)",
        observed_depth_ratio_B_over_A=observed,
        soft_log_minimum_ratio_area_integral=fit.fun,
        soft_log_threshold_at_minimum_J_cm2=np.exp(fit.x),
        monotone_nonnegative_response_ratio_lower_bound=monotone_bound,
        monotone_bound_threshold_J_cm2=monotone_threshold,
        minimum_two_point_log_RMSE_soft_log=.5 * np.log(fit.fun / observed),
        minimum_two_point_log_RMSE_any_monotone=.5 * np.log(monotone_bound / observed),
        first_pass_scale_ratio_B_over_A_required_at_most=observed / fit.fun,
    )


def print_phase_grid(phase_counts):
    pair = first_pass_pair()
    previous = None
    print("N_phi,lower_bound,difference_from_previous")
    for nodes in phase_counts:
        fields = [periodic_area_field(row, nodes) for row in pair.itertuples()]
        bound, _ = survival_bound(*fields)
        difference = "" if previous is None else f"{bound - previous:+.16f}"
        print(f"{nodes},{bound:.16f},{difference}")
        previous = bound


def write(name, table):
    table.to_csv(OUT / f"{name}.csv", index=False)
    return table


def scopes(materials):
    result = {m: [m] for m in materials}
    result[FOUR if "CFRP" in materials else THREE] = list(materials)
    return result


def summarize(draws, method, metrics, contrast=None):
    """Use the same cluster indices for all methods within each material."""
    keys = ["view", "K", "material", "split", method]
    units = draws.groupby(keys, as_index=False)[metrics].mean()
    summary, intervals = [], []
    for (view, k), block in units.groupby(["view", "K"]):
        cache = {
            (m, name): statistics(g.sort_values("split")[metrics].to_numpy(), m, metrics, False)
            for (m, name), g in block.groupby(["material", method])
        }
        for scope, materials in scopes(block.material.unique()).items():
            key = dict(view=view, scope=scope, K=k, units_per_material=50 if view == "ladder" else 20,
                       n_materials=len(materials))
            estimates = {}
            for name in block[method].unique():
                pts, bs = zip(*(cache[m, name] for m in materials))
                value, boot = np.mean(pts, axis=0), np.mean(bs, axis=0)
                estimates[name] = (value, boot)
                summary.append(dict(**key, **{method: name}, **dict(zip(metrics, value))))
                lo, hi = np.quantile(boot, [.025, .975], axis=0)
                intervals.extend(dict(**key, **{method: name}, metric=metric,
                                      estimate=p, ci_low=l, ci_high=h, bootstrap=10000)
                                 for metric, p, l, h in zip(metrics, value, lo, hi))
            if contrast is not None:
                left, right = contrast
                value = estimates[left][0] - estimates[right][0]
                boot = estimates[left][1] - estimates[right][1]
                lo, hi = np.quantile(boot, [.025, .975], axis=0)
                intervals.extend(dict(**key, **{method: left}, reference=right, metric=metric,
                                      estimate=p, ci_low=l, ci_high=h, bootstrap=10000)
                                 for metric, p, l, h in zip(metrics, value, lo, hi))
    return pd.DataFrame(summary), pd.DataFrame(intervals)


def mixture(archive, k, strategy="random", model=FULL):
    i, = np.flatnonzero((archive["model"] == model) & (archive["K"] == k) &
                        (archive["strategy"] == strategy))
    return tuple(archive[f"{i}{name}"] for name in ("w", "mu", "sd"))


class TestSlots:
    def __init__(self, slots, ladder=False):
        depth = slots.depth_um.to_numpy()
        self.cut = np.quantile(terminal_mean(depth, terminal_index(slots)), .75)
        self.mask = slots.strict.to_numpy() if ladder else np.ones(len(slots), dtype=bool)
        self.slots = slots[self.mask]
        self.log_depth = np.log(depth)
        self.term = terminal_index(self.slots)
        self.truth = terminal_mean(depth[self.mask], self.term)

    def point_scores(self, slot_point, inclusive=False):
        point = terminal_mean(slot_point, self.term)
        error = point - self.truth
        deep = error[self.truth >= self.cut] if inclusive else error[self.truth > self.cut]
        return dict(rmse_um=np.sqrt(np.mean(error ** 2)), deep_rmse_um=np.sqrt(np.mean(deep ** 2)),
                    deep_bias_um=deep.mean(), overall_bias_um=error.mean())

    def interval_scores(self, dist):
        mask = self.mask
        lo, hi, mu = (dist[k][mask] for k in ("low", "high", "mean"))
        y = self.log_depth[mask]
        return dict(picp_95=np.mean((lo <= y) & (y <= hi)), log_nll=dist["nll"][mask].mean(),
                    rel_width_95=np.median(np.exp(hi - mu) - np.exp(lo - mu)))

    def scores(self, dist):
        return self.point_scores(np.exp(dist["mean"][self.mask])) | self.interval_scores(dist)

    def deep_scores(self, mu, lo, hi):
        # Use the terminal truth to identify deep grooves, then score each interval on its slot.
        order, _, n = self.term
        deep = np.empty(len(order), dtype=bool)
        deep[order] = np.repeat(self.truth >= self.cut, n)
        mu, lo, hi = mu[self.mask], lo[self.mask], hi[self.mask]
        y = self.log_depth[self.mask]
        return dict(deep_picp_95=np.mean((lo[deep] <= y[deep]) & (y[deep] <= hi[deep])),
                    deep_rel_width_95=np.median(np.exp(hi[deep] - mu[deep]) - np.exp(lo[deep] - mu[deep])),
                    deep_bias_um=self.point_scores(np.exp(mu), inclusive=True)["deep_bias_um"],
                    n_deep_slots=int(deep.sum()), q75_um=self.cut)


def random_jobs(material, lookup, outer, selected, ladder_cal, slots):
    if material in INORGANIC:
        rows = slots[(slots.material == material) & (slots.block == "ladder")]
        test = TestSlots(rows, ladder=True)
        test_ix = lookup.loc[rows.index].to_numpy()
        for draw, group in ladder_cal[ladder_cal.material == material].groupby("draw"):
            yield "ladder", draw, -1, test_ix, test, group
    design = slots[(slots.material == material) & (slots.block == "design")]
    for split, group in outer[outer.material == material].groupby("split"):
        rows = design[design.cond_id.isin(group.loc[group.pool == "test", "cond_id"])]
        test = TestSlots(rows)
        test_ix = lookup.loc[rows.index].to_numpy()
        picks = selected[(selected.material == material) & (selected.split == split)]
        for rep, group in picks.groupby("rep"):
            yield "design", split, rep, test_ix, test, group


def fit_base(material, x, y, tasks, query, names, kernel):
    return fit_source((FULL, material, x, y, tasks, query, names, *kernel))


def score_base(base, lookup, jobs, budgets, depth):
    for view, split, rep, test_ix, test, selected in jobs:
        if view == "ladder" and budgets != BUDGETS:
            continue
        for k, rows in selected[selected.K.isin(budgets)].groupby("K"):
            ix = lookup.loc[rows.row_id].to_numpy()
            y = np.log(depth.loc[rows.row_id].to_numpy())
            forecast = TargetPosterior(base, ix, y).predict(test_ix, GRID, FULL)
            dist = mixture_stats(*forecast, test.log_depth, base["noise"])
            yield dict(view=view, split=split, rep=rep, K=k, **test.scores(dist))


def slot_diagnostics(test, dist, q_energy):
    y = test.log_depth
    z = (y - dist["mean"]) / dist["obs"]
    covered = (dist["low"] <= y) & (y <= dist["high"])
    records = [dict(grouping="all", quartile="all", n_slots=len(z), z_mean=z.mean(),
                    z_sd=z.std(ddof=1), z_abs_gt_1p96=(abs(z) > 1.96).mean(),
                    z_lt_minus_1p96=(z < -1.96).mean(), z_gt_1p96=(z > 1.96).mean(),
                    picp_95=covered.mean(), mean_sd_obs=dist["obs"].mean())]
    for name, values in (("truth_depth", np.exp(y)), ("Q_N", q_energy)):
        cuts = np.quantile(values, [.25, .5, .75])
        bins = np.searchsorted(cuts, values, side="left")
        for i in range(4):
            mask = bins == i
            if mask.any():
                records.append(dict(grouping=name, quartile=f"Q{i + 1}", n_slots=mask.sum(),
                                    picp_95=covered[mask].mean(), mean_sd_obs=dist["obs"][mask].mean()))
    return records


def replicate_noise(slots):
    rows = []
    for material, target in slots.groupby("material"):
        target = target.assign(log_depth=np.log(target.depth_um))
        design = target[target.block == "design"]
        group = design.groupby(["cond_id", "N"]).log_depth.agg(["size", "var"]).dropna()
        dof = group["size"] - 1
        pooled = np.sqrt((dof * group["var"]).sum() / dof.sum()) if len(group) else np.nan
        block_mean = target.groupby(["cond_id", "N", "block"]).log_depth.mean().unstack("block")
        paired = block_mean.dropna() if "ladder" in block_mean else block_mean.iloc[:0]
        cross_sd = np.sqrt(np.mean(paired.var(axis=1))) if len(paired) else np.nan
        rows.append(dict(material=material, replicate_groups=len(group), replicate_slots=group["size"].sum(),
                         replicate_log_depth_sd=pooled, cross_block_matched_groups=len(paired),
                         cross_block_log_depth_sd=cross_sd))
    return pd.DataFrame(rows)


def add_replicate_noise(diag, slots, saved):
    diag = diag.merge(replicate_noise(slots), on="material")
    diag["source_noise_sd"] = diag.material.map(saved.sigma_eps)
    diag["source_to_replicate_sd"] = diag.source_noise_sd / diag.replicate_log_depth_sd
    diag["source_to_cross_block_sd"] = diag.source_noise_sd / diag.cross_block_log_depth_sd
    return diag


def decision_scores(test, forecast, dist, noise):
    w, mu, sd = forecast
    w, mu, sd = w[:, None], mu[:, test.mask], sd[:, test.mask]
    latent = np.maximum(sd ** 2 - noise, 0.)
    ln_point = {
        "geom_mean": dist["mean"][test.mask],
        "mix_median": mix_quantile(w[:, 0], mu, sd, .5),
        "latent_arith_mean": logsumexp(mu + .5 * latent, b=w, axis=0),
        "obs_arith_mean": logsumexp(mu + .5 * sd ** 2, b=w, axis=0),
        "quantile_060": mix_quantile(w[:, 0], mu, sd, .60),
        "quantile_065": mix_quantile(w[:, 0], mu, sd, .65),
    }
    coverage = test.interval_scores(dist)["picp_95"]
    float_limit = np.log(np.finfo(float).max)
    # If conversion overflows, cap only the overflowing points and keep RMSE representable.
    cap = np.sqrt(np.finfo(float).max) / 1024
    for rule, log_point in ln_point.items():
        overflow = log_point >= float_limit
        point = np.exp(np.where(overflow, np.log(cap), log_point))
        yield dict(rule=rule, **test.point_scores(point), picp_95=coverage, max_pred_um=point.max(),
                   max_unclipped_pred_um=np.inf if overflow.any() else point.max(),
                   max_unclipped_log_pred=log_point.max(), clipped_points=overflow.sum(),
                   clip_threshold_um=cap if overflow.any() else np.nan)


def frozen_diagnostics(slots, energy, saved):
    diagnostic, deep, decisions, quadrature = [], [], [], []
    for path in sorted((PACK_D / "frozen").glob("B[12]_*.npz")):
        exp, material, split, rep = path.stem.split("_")
        split, rep = int(split), int(rep)
        ladder = exp == "B1"
        noise = saved.loc[material, "sigma_eps"] ** 2
        key = dict(view="ladder" if ladder else "design", material=material, split=split, rep=rep)
        with np.load(path) as archive:
            test = TestSlots(slots.loc[archive["row_id"]], ladder)
            for k in BUDGETS:
                forecast = mixture(archive, k)
                dist = mixture_stats(*forecast, test.log_depth, noise)
                row = dict(**key, K=k)
                if k in (5, 10):
                    decisions.extend(dict(**row, **score) for score in decision_scores(test, forecast, dist, noise))
                if not ladder and k in (5, 10, 20):
                    diagnostic.extend(dict(**row, **score) for score in
                                      slot_diagnostics(test, dist, energy.loc[test.slots.index].to_numpy()))
                if ladder:
                    deep.append(dict(**row, model=FULL, **test.deep_scores(dist["mean"], dist["low"], dist["high"])))
                elif split < 5 and rep == 0 and k in (5, 10):
                    fine = mixture_stats(*mixture(archive, k, model="quadrature241"), test.log_depth, noise)
                    errors = {f: abs(fine[f] - dist[f]) for f in ("mean", "latent", "obs", "nll")}
                    errors["picp_95"] = np.array([abs(test.interval_scores(fine)["picp_95"] -
                                                     test.interval_scores(dist)["picp_95"])])
                    quadrature.append((material, split, k, errors))
            if ladder:
                # Pack E forecasts store their own row IDs and Gaussian observation SDs.
                ids, forecasts, _, _ = read(PACK_E_FORECASTS / f"forecast_{path.stem}.pkl")
                history = TestSlots(slots.loc[ids], ladder=True)
                for k, model, _, (mu, sd) in forecasts:
                    if model in (AR, AT, LV):
                        deep.append(dict(**key, K=k, model=model, **history.deep_scores(mu, mu - Z95 * sd, mu + Z95 * sd)))
    return pd.DataFrame(diagnostic), pd.DataFrame(deep), pd.DataFrame(decisions), quadrature


def describe_decisions(draws):
    measures = POINT + ["picp_95"]
    keys = ["view", "K", "material", "rule"]
    unit = draws.groupby(keys + ["split"], as_index=False)[measures].mean()
    spread = dict(max_pred_um=("max_pred_um", "max"), max_unclipped_pred_um=("max_unclipped_pred_um", "max"),
                  max_unclipped_log_pred=("max_unclipped_log_pred", "max"), clipped_points=("clipped_points", "sum"),
                  clip_threshold_um=("clip_threshold_um", "max"))
    by_material = unit.groupby(keys, as_index=False)[measures].mean().merge(
        draws.groupby(keys, as_index=False).agg(**spread), on=keys)
    macro_keys = ["view", "K", "rule"]
    macro = by_material.groupby(macro_keys, as_index=False)[measures].mean().merge(
        draws.groupby(macro_keys, as_index=False).agg(**spread), on=macro_keys)
    return macro, by_material


def frozen_base(src_x, src_y, groups, query, fit, kernel, cross):
    center, scale = standardized(src_x)
    return frozen_main((src_x - center) / scale, src_y, groups, (query - center) / scale,
                       fit, kernel, cross)


def component_posterior(obj, query):
    """Per-node joint moments from the same covariance pencil as Conditional.predict."""
    sigma, w = obj.weights(GRID, FULL)
    s2 = sigma[:, None, None] ** 2
    base = obj.base
    qq = np.ix_(query, query)
    mu = np.broadcast_to(base["mean"][query], (len(w), len(query))).copy()
    cov = base["cov"][qq] + s2 * base["proc"][qq]
    if len(obj.ix):
        qi = np.ix_(query, obj.ix)
        cross = base["cov"][qi] @ obj.T + s2 * (base["proc"][qi] @ obj.T)
        scaled = cross / (1 + s2 * obj.ev)
        mu += scaled @ obj.r
        cov -= scaled @ cross.transpose(0, 2, 1)
    return w, mu, cov


def delta_score(mean, cov, domain, candidates, noise):
    risk_mean = mean[domain]
    risk = np.exp(2 * (risk_mean - risk_mean.max()))
    cross = cov[np.ix_(domain, candidates)]
    return risk @ (cross ** 2) / (np.maximum(cov.diagonal()[candidates], 1e-15) + noise)


def truncated_variance(weights, mu, v, lo, hi):
    """Variance of exp(f) conditional on f in the fixed slot-specific central interval."""
    sd = np.sqrt(v)
    a, b = (lo - mu) / sd, (hi - mu) / sd
    p = np.einsum("...gn,...gn->...n", weights, ndtr(b) - ndtr(a))
    m1 = np.einsum("...gn,...gn->...n", weights,
                   np.exp(mu + .5 * v) * (ndtr(b - sd) - ndtr(a - sd)))
    m2 = np.einsum("...gn,...gn->...n", weights,
                   np.exp(2 * (mu + v)) * (ndtr(b - 2 * sd) - ndtr(a - 2 * sd)))
    return m2 / p - (m1 / p) ** 2


def mc_ranks(material, split, k, base, ids, chosen, log_depth):
    obj = TargetPosterior(base, chosen, log_depth)
    pool = np.arange(len(ids))
    w, mu, cov = component_posterior(obj, pool)
    v = np.maximum(np.diagonal(cov, axis1=1, axis2=2), 1e-15)
    sd_obs = np.sqrt(v + base["noise"])
    mean = w @ mu
    centered = mu - mean
    moment_cov = np.einsum("g,gij->ij", w, cov) + centered.T @ (w[:, None] * centered)
    candidates = np.setdiff1d(pool, chosen)
    delta = delta_score(mean, moment_cov, pool, candidates, base["noise"])

    lo, hi = (mix_quantile(w, mu, np.sqrt(v), q) for q in (.005, .995))
    before = (w @ np.exp(2 * (mu + v)) - (w @ np.exp(mu + .5 * v)) ** 2).mean()
    before_trunc = truncated_variance(w[:, None], mu, v, lo, hi).mean()
    rng = np.random.default_rng(np.random.SeedSequence([SEED, MAT.index(material), split, k]))
    g = rng.choice(len(w), size=400, p=w)
    normals = rng.standard_normal(400)
    logw = np.full_like(w, -np.inf)
    np.log(w, out=logw, where=w > 0)
    after, after_trunc = [], []
    for c in candidates:
        y = mu[g, c] + sd_obs[g, c] * normals
        residual = y[:, None] - mu[:, c]
        log_post = logw - np.log(sd_obs[:, c]) - .5 * (residual / sd_obs[:, c]) ** 2
        post = np.exp(log_post - logsumexp(log_post, axis=1, keepdims=True))[:, :, None]
        slope = cov[:, c, :] / sd_obs[:, c, None] ** 2
        updated_v = np.maximum(v - slope * cov[:, c, :], 1e-15)
        updated_mu = mu + residual[:, :, None] * slope
        # Exact component moments for each virtual observation, including its updated grid weights.
        first = np.einsum("sgn,sgn->sn", post, np.exp(updated_mu + .5 * updated_v))
        second = np.einsum("sgn,sgn->sn", post, np.exp(2 * (updated_mu + updated_v)))
        after.append(np.mean(second - first ** 2))
        after_trunc.append(truncated_variance(post, updated_mu, updated_v, lo, hi).mean())
    delta_top = delta.argmax()
    rows = []
    for method, expected, initial in (("raw", after, before), ("truncated_99", after_trunc, before_trunc)):
        expected = np.asarray(expected)
        # The prior variance is common to every candidate. Rank directly by the
        # negative posterior risk so subtraction of a large prior cannot erase ranks.
        top = np.argsort(expected, kind="stable")[:3]
        values = initial - expected
        rows.append(dict(material=material, split=split, k=k, variance=method, mc_samples=400,
                         n_candidates=len(candidates), spearman_rho=spearmanr(delta, -expected).statistic,
                         top1_match=int(delta_top == top[0]), top3_hit=int(delta_top in top),
                         delta_top1_row_id=ids[candidates[delta_top]], mc_top1_row_id=ids[candidates[top[0]]],
                         prior_variance_um2=initial, delta_top1_mc_gain_um2=values[delta_top],
                         delta_top1_expected_posterior_variance_um2=expected[delta_top],
                         best_mc_gain_um2=values[top[0]], best_expected_posterior_variance_um2=expected[top[0]],
                         negative_mc_gains=(values < 0).sum()))
    return rows


def active_grid(material, src, sy, names, physical, fit, kernel, cross, outer, trace, lookup, slots):
    src_x = direct_features(src)
    groups = np.array([names.index(m) for m in src.material])
    target_base = frozen_base(src_x, sy, groups, physical, fit, kernel, cross)
    grid_rows, mc_jobs = [], []
    for split, fold in outer[outer.material == material].groupby("split"):
        ids = np.array(sorted(fold.loc[fold.pool == "candidate", "representative"]))
        cand = lookup.loc[ids].to_numpy()
        phys = physical[cand]
        rng = np.random.default_rng(np.random.SeedSequence([SEED, MAT.index(material), split]))
        unit = qmc.Sobol(d=phys.shape[1], scramble=True, rng=rng).random_base2(8)
        grid = phys.min(0) + unit * (phys.max(0) - phys.min(0))
        base = frozen_base(src_x, sy, groups, np.vstack([phys, grid]), fit, kernel, cross)
        pool = np.arange(len(ids))
        domain = np.arange(len(ids), len(ids) + len(grid))
        chosen, log_depth = [], []
        for k in range(1, 11):
            obj = TargetPosterior(base, chosen, np.asarray(log_depth))
            query = np.arange(len(base["mean"]))
            mu, cov = obj.predict(query, GRID, FULL, covariance=True)
            a = delta_score(mu, cov, domain, pool, base["noise"])
            a[chosen] = -np.inf
            pos = int(a.argmax())
            chosen.append(pos)
            log_depth.append(np.log(slots.loc[ids[pos], "depth_um"]))
            if k in (5, 10):
                with np.load(PACK_D / "frozen" / f"B3_{material}_{split}_-1.npz") as archive:
                    test_ids = archive["row_id"]
                test = TestSlots(slots.loc[test_ids])
                obj = TargetPosterior(target_base, cand[chosen], np.asarray(log_depth))
                forecast = obj.predict(lookup.loc[test_ids].to_numpy(), GRID, FULL)
                dist = mixture_stats(*forecast, test.log_depth, base["noise"])
                grid_rows.append(dict(view="design", material=material, split=split, K=k,
                                      strategy=SOBOL, **test.scores(dist)))
        if split < 5:
            baseline = trace[(trace.material == material) & (trace.split == split)]
            local = subset(target_base, cand)
            index = pd.Series(pool, index=ids)
            for k in (1, 3, 5):
                prior = baseline[baseline.K < k].sort_values("K")
                mc_jobs.append((material, split, k, local, ids, index.loc[prior.row_id].to_numpy(),
                                np.log(prior.depth_um.to_numpy())))
    return grid_rows, mc_jobs


def mc_job(args):
    return mc_ranks(*args)


def thermal_sensitivity(refs, saved, jobs, depth, default):
    rows, fallbacks = [], []
    for material in INORGANIC:
        own = default[(default.scope == material) & (default.K == 5)].iloc[0]
        macro = default[(default.scope == FOUR) & (default.K == 5)].iloc[0]
        for scope, row in ((material, own), (FOUR, macro)):
            rows.append(dict(perturbed_material=material, setting="default", alpha_factor=1., e_factor=1.,
                             scope=scope, K=5, **row[PRIMARY].to_dict()))
        for setting, a, e in (("minus20", .8, .8), ("plus20", 1.2, 1.2), ("alpha_minus20_e_plus20", .8, 1.2)):
            print(f"Task 5a {material} {setting}", flush=True)
            perturbed = refs | {material: refs[material] + np.log([a, e]) * [.5, 1.]}
            by_material = []
            for m in MAT:
                src, target, lookup, folds = jobs[m]
                names = sources(m)
                src_x, query = direct_features(src), direct_features(target)
                sy = np.log(depth.loc[src.row_id].to_numpy())
                kernel = thermal_kernel(m, names, perturbed, 1.)
                if m == material:
                    groups = np.array([names.index(s) for s in src.material])
                    base = frozen_base(src_x, sy, groups, query, saved.loc[m], *kernel[:2])
                else:
                    _, base, _, diag = fit_base(m, src_x, sy, src.material.to_numpy(), query, names, kernel)
                    if diag["fallback"]:
                        fallbacks.append(f"Task 5a {material} {setting} {m}")
                scores = pd.DataFrame(score_base(base, lookup, folds, (5,), depth))
                values = scores.groupby("split")[PRIMARY].mean().mean()
                by_material.append(values)
                if m == material:
                    own = values
            for scope, values in ((material, own), (FOUR, pd.DataFrame(by_material).mean())):
                rows.append(dict(perturbed_material=material, setting=setting, alpha_factor=a, e_factor=e,
                                 scope=scope, K=5, **values.to_dict()))
    return pd.DataFrame(rows), fallbacks


def cfrp_weights(refs, saved, jobs, depth, default):
    material = "CFRP"
    src, target, lookup, folds = jobs[material]
    names = sources(material)
    kernel, _, _ = thermal_kernel(material, names, refs, 1.)
    w_inv = np.linalg.solve(kernel, np.ones(len(names)))
    w_inv /= w_inv.sum()
    w_inv = np.maximum(w_inv, 0.)
    w_inv /= w_inv.sum()
    weight_sets = {"uniform": np.full(3, 1/3), "AlSiC_060": [.6, .2, .2], "SiC_060": [.2, .6, .2],
                   "ZrO2_060": [.2, .2, .6], "inverse_clipped": w_inv}
    groups = np.array([names.index(s) for s in src.material])
    src_x, query = direct_features(src), direct_features(target)
    sy = np.log(depth.loc[src.row_id].to_numpy())
    rows = []
    for setting, w in weight_sets.items():
        cross = kernel @ w
        joint = np.block([[kernel, cross[:, None]], [cross[None, :], np.ones((1, 1))]])
        if setting == "uniform":
            values = default[(default.scope == material) & default.K.isin([5, 10])].set_index("K")[PRIMARY]
        else:
            base = frozen_base(src_x, sy, groups, query, saved.loc[material], kernel, cross)
            draws = pd.DataFrame(score_base(base, lookup, folds, (5, 10), depth))
            values = draws.groupby(["K", "split"])[PRIMARY].mean().groupby("K").mean()
        for k, row in values.iterrows():
            rows.append(dict(material=material, setting=setting, K=k,
                             **{f"weight_{m}": a for m, a in zip(names, w)},
                             schur=1 - np.dot(w, cross), min_eigenvalue=np.linalg.eigvalsh(joint)[0],
                             **row.to_dict()))
    return pd.DataFrame(rows)


def summarize_quadrature(errors):
    audit = pd.read_csv(PACK_D / "quadrature_convergence.csv")
    columns = dict(mean="log_mean", latent="latent_sd", obs="obs_sd", nll="log_nll", picp_95="picp_95")
    rows = []
    for field, metric in columns.items():
        diffs = [pair[field] for _, _, _, pair in errors]
        values = np.concatenate(diffs)
        maxima = audit[f"max_abs_{field}"] if field != "picp_95" else values
        rows.append(dict(metric=metric, nodes_coarse=121, nodes_fine=241, upper_coarse=8, upper_fine=12,
                         n_folds=len(audit), n_values=len(values), unit="fold" if field == "picp_95" else "slot",
                         max_abs_error=maxima.max(), median_abs_error=np.median(values),
                         median_fold_max_abs_error=np.median(maxima)))
    return pd.DataFrame(rows)


def historical_pairs():
    design = pd.read_csv(PACK_D / "d2_outer_paired_comparisons.csv")
    design = design[(design.scope == FOUR) & design.reference.isin(EXTERNAL + [DEPLOY, OFFSET])]
    ladder = pd.read_csv(PACK_E / "e2_ladder_paired_vs_upshgp.csv")
    contrasts = {f"{FULL} - {reference}": reference for reference in METHODS}
    ladder = ladder[(ladder.scope == THREE) & (ladder.view == LADDER) & ladder.contrast.isin(contrasts)].copy()
    ladder = ladder.assign(view="ladder", reference=ladder.contrast.map(contrasts),
                           model=FULL, bootstrap=10000, n_materials=len(INORGANIC))
    columns = ["view", "scope", "K", "model", "reference", "metric", "delta", "ci_low", "ci_high",
               "units_per_material", "n_materials", "bootstrap"]
    return pd.concat([design[columns].assign(source="Pack D"), ladder[columns].assign(source="Pack E")],
                     ignore_index=True).sort_values(["view", "K", "reference", "metric"])


def markdown(table):
    def format_cell(value):
        if isinstance(value, (float, np.floating)):
            return f"{value:.5g}" if not np.isnan(value) else "—"
        return str(value)

    return [
        "| " + " | ".join(table.columns) + " |",
        "| " + " | ".join(["---"] * len(table.columns)) + " |",
        *("| " + " | ".join(map(format_cell, row)) + " |" for row in table.itertuples(index=False, name=None)),
        "",
    ]


def report(t1, paired, calibration, diagnostics, deep, decision, rank, integration,
           thermal, weights, quadrature, full_pairs, fallbacks):
    lines = ["# 补强实验汇总", "", "日期 2026-12-04", "",
             "design 使用 Pack B 的 20 个外部分折，先对同一折内的 5 次随机标定取平均。"
             "主动采样每折一条确定性轨迹。ladder 使用 50 次标定抽样与 191 个严格非重叠槽位。"
             "宏平均对材料等权，区间使用 Pack B 的 10,000 次材料分层 Bootstrap。"
             "误差与偏差以 μm 为单位，PICP 以比例表示，NLL 在对数深度尺度计算。", ""]

    def section(title, *paragraphs):
        lines.extend([f"## {title}", "", *[line for p in paragraphs for line in (p, "")]])

    def table(frame, columns):
        lines.extend(markdown(frame[columns]))

    macro = t1[t1.scope.isin([FOUR, THREE])]
    delta = paired[paired.scope.isin([FOUR, THREE]) & paired.metric.isin(["rmse_um", "deep_rmse_um"])].copy()
    delta["点估计及方向"] = np.select([delta.ci_high < 0, delta.ci_low > 0],
                                       ["Physical-Load 较低", "Raw-Log 较低"], default="区间含零")
    section("1. 物理负载坐标消融",
            "两种输入都只用源材料作标准化。配对差值为 Physical-Load 减 Raw-Log。"
            "逐材料与六项指标的区间见 t1_coord_ablation_paired.csv。")
    table(macro, ["view", "K", "model", *SCORES])
    table(delta, ["view", "K", "metric", "delta", "ci_low", "ci_high", "点估计及方向"])

    section("2. 逐材料覆盖率、SiC 欠覆盖与 ladder 深槽",
            "设计集诊断按每个测试折的真实深度与累计能量密度 Q_N 分别划四分位，同值归入同一组。"
            "重复槽位离散度按 design 中相同工艺条件和 pass 数的组内方差作自由度加权合并。"
            "跨区块统计以相同设置的 design 和 ladder 各区块平均 log 深度为一对，包含区块间差异。"
            "标准化残差采用混合分布的观测标准差。覆盖率采用精确混合分位数。",
            "ladder 保留 Pack D 的全 ladder 终端真值第 75 百分位数阈值，再取严格非重叠视图中达到阈值的深槽。"
            "覆盖率和相对宽度按槽位计算，偏差按终端深度计算。"
            "LVGP、AT-GP 和 MFGP-TL 使用 Pack E 冻结的逐槽高斯预测。")
    table(calibration, ["scope", "K", "picp_95", "picp_95_ci_low", "picp_95_ci_high", "rmse_um", "deep_rmse_um",
                        "log_nll", "rel_width_95"])
    all_rows = diagnostics[diagnostics.grouping == "all"]
    table(all_rows, ["material", "K", "source_noise_sd", "replicate_groups", "replicate_log_depth_sd",
                     "source_to_replicate_sd", "z_mean", "z_sd", "z_abs_gt_1p96", "z_lt_minus_1p96", "z_gt_1p96"])
    table(all_rows[all_rows.K == 5], ["material", "cross_block_matched_groups", "cross_block_log_depth_sd",
                                      "source_to_cross_block_sd"])
    sic = all_rows[(all_rows.material == "SiC") & (all_rows.K == 5)].iloc[0]
    sic_bins = diagnostics[(diagnostics.material == "SiC") & (diagnostics.K == 5) & (diagnostics.grouping != "all")]
    worst = sic_bins.loc[sic_bins.picp_95.idxmin()]
    sic_curve = calibration[calibration.scope == "SiC"].sort_values("K")
    sic_rates = "、".join(f"{p:.2%}" for p in sic_curve.picp_95)
    lines.extend([
        f"SiC 在 K=5 的 PICP95 为 {sic.picp_95:.2%}，观测标准化残差均值为 {sic.z_mean:+.3f}、"
        f"标准差为 {sic.z_sd:.3f}，下尾／上尾越界率为 {sic.z_lt_minus_1p96:.2%}／{sic.z_gt_1p96:.2%}。"
        f"局部覆盖最低的是 {worst.grouping} 的 {worst.quartile}，PICP95 为 {worst.picp_95:.2%}，"
        f"平均观测 SD 为 {worst.mean_sd_obs:.3f}。SiC 随 K=5、10、15、20 的覆盖率依次为 {sic_rates}。"
        f"最低累计能量密度四分位的覆盖率为 {sic_bins.loc[(sic_bins.grouping == 'Q_N') & (sic_bins.quartile == 'Q1'), 'picp_95'].iloc[0]:.2%}。"
        "残差的过度离散与两侧越界、浅槽及低能量区间的欠覆盖相符。", "",
        f"SiC 的源库噪声 SD 为 {sic.source_noise_sd:.3f}。design 同设置重复组数为 {int(sic.replicate_groups)}，"
        f"因此组内噪声比缺失。{int(sic.cross_block_matched_groups)} 组跨区块匹配设置的 log 深度 SD 为 "
        f"{sic.cross_block_log_depth_sd:.3f}，源噪声与该离散度之比为 {sic.source_to_cross_block_sd:.2f}。"
        "这一跨区块对比同时包含加工区块差异，无法据此单独量化重复测量噪声。", "",
    ])
    table(sic_bins, ["grouping", "quartile", "picp_95", "mean_sd_obs"])
    table(deep[deep.scope == THREE], ["K", "model", "metric", "estimate", "ci_low", "ci_high"])

    section("3. 物理尺度的六种点预测",
            "点预测先在槽位计算，再按终端取均值。最大值为跨材料、跨折或轮次的单槽预测最大值。"
            "PICP95 由同一组观测预测区间确定。潜在算术均值逐节点扣除冻结观测噪声方差。")
    table(decision, ["view", "K", "rule", *POINT, "picp_95", "max_pred_um"])
    clipped = decision.clipped_points.sum()
    if clipped:
        lines.extend([f"共出现 {clipped} 个超过双精度指数范围的单槽点预测。"
                      "CSV 记录截断阈值、未截断最大值及其自然对数。", ""])
    else:
        lines.extend(["点预测指数转换溢出 0 次。两张 CSV 同时保留未截断最大值。", ""])

    section("4. Delta-IMSE 排序与积分域",
            "每步对每个未选候选点取 400 个虚拟观测，按贝叶斯公式更新 121 个混合权重，"
            "以 40 个候选点潜在物理深度的平均后验方差为风险。原始矩对应 [0, 8] 上的注册离散后验。"
            "稳健计算将每个积分槽位的潜在深度条件化在采样前固定的中央 99% 区间。"
            "Top-3 命中指 Delta-IMSE 首选落在 MC 排名前三。按期望后验方差从小到大排序，"
            "相当于按方差下降从大到小排序，并保留负估计。"
            "原始 lognormal 的右尾会放大有限抽样误差，截断风险也受条件化边界影响。",
            "Sobol 积分域用每折候选池五维轴向包络内的 256 个无标签点。"
            "两种策略均从相同的 40 个槽位中选点。配对差值为 Grid 减 40-pool。")
    rank_summary = rank.groupby(["variance", "k"], as_index=False).agg(
        n_steps=("split", "size"), mean_spearman=("spearman_rho", "mean"), median_spearman=("spearman_rho", "median"),
        top1_rate=("top1_match", "mean"), top3_rate=("top3_hit", "mean"), negative_mc_gains=("negative_mc_gains", "sum"))
    table(rank_summary, list(rank_summary))
    table(integration[integration.scope == FOUR],
          ["K", "record", "strategy", "metric", "estimate", "ci_low", "ci_high"])

    inverse = weights[weights.setting == "inverse_clipped"].iloc[0]
    section("5. 热学扰动、CFRP 先验、求积与配对区间",
            "扰动参数为热扩散率和热感受率。扰动同时传入目标和源的热学核。"
            "源核变动时重新拟合源超参数，源核保持一致时沿用冻结超参数。"
            f"CFRP 反冗余权重按 AlSiC、SiC、ZrO₂ 顺序为 "
            f"{inverse.weight_AlSiC:.4f}、{inverse.weight_SiC:.4f}、{inverse.weight_ZrO2:.4f}。")
    table(thermal, ["perturbed_material", "setting", "scope", *PRIMARY])
    table(weights, ["setting", "K", "weight_AlSiC", "weight_SiC", "weight_ZrO2",
                    "schur", "min_eigenvalue", *PRIMARY])
    lines.extend(["求积比较包含 Pack D 已审计的 40 个材料×外折×预算单元。"
                  "PICP95 差值按折计算，其他指标的中位绝对误差按所有审计槽位计算。", ""])
    table(quadrature, ["metric", "n_values", "unit", "max_abs_error", "median_abs_error", "median_fold_max_abs_error"])
    design = full_pairs[full_pairs.view == "design"]
    ladder = full_pairs[full_pairs.view == "ladder"]
    lines.extend([f"全量配对表包含 design 的 {len(design[['K', 'reference']].drop_duplicates())} 组"
                  f" Pack D 注册基线对比（{len(design)} 条指标记录），以及严格 ladder 的 "
                  f"{len(ladder[['K', 'reference']].drop_duplicates())} 组 Pack E 基线对比"
                  f"（{len(ladder)} 条指标记录）。差值为 UPS-HGP 减对应基线。", ""])
    table(full_pairs[full_pairs.metric == "rmse_um"], ["view", "K", "reference", "delta", "ci_low", "ci_high"])

    capacity = first_pass_capacity()
    section("6. 执行异常与数值说明",
            f"源优化没有成功起点而回退至有限目标值的情形为 {len(fallbacks)} 次。"
            + (" 涉及 " + "、".join(fallbacks) + "。" if fallbacks else ""),
            f"原始 MC 方差下降有 {int(rank[rank.variance == 'raw'].negative_mc_gains.sum())} 个负估计，"
            f"中央 99% 截断计算有 {int(rank[rank.variance == 'truncated_99'].negative_mc_gains.sum())} 个。"
            "各步骤的取值与负估计数见 t4a_delta_imse_mc_rank_check.csv。")
    section("附录. 单 pass 等能量对",
            f"ZrO₂ 等能量对 {capacity['contrast']} 的实测 B/A 深度比为 "
            f"{capacity['observed_depth_ratio_B_over_A']:.6f}。"
            f"任意非负单调响应的数学下界为 {capacity['monotone_nonnegative_response_ratio_lower_bound']:.6f}"
            f"（阈值 {capacity['monotone_bound_threshold_J_cm2']:.3f} J/cm²），"
            f"soft-log 面积积分下界为 {capacity['soft_log_minimum_ratio_area_integral']:.6f}"
            f"（阈值 {capacity['soft_log_threshold_at_minimum_J_cm2']:.3f} J/cm²），"
            f"对应最小两点 log-RMSE 分别为 {capacity['minimum_two_point_log_RMSE_any_monotone']:.6f} "
            f"与 {capacity['minimum_two_point_log_RMSE_soft_log']:.6f}。"
            f"soft-log 要求的首 pass 尺度比 B/A 至多为 {capacity['first_pass_scale_ratio_B_over_A_required_at_most']:.6f}。")
    (OUT / "SUMMARY_SUPPLEMENT.md").write_text("\n".join(lines), encoding="utf-8")


def main():

    OUT.mkdir(parents=True, exist_ok=True)
    print("Reading frozen inputs", flush=True)
    data = data_inputs()
    slots = pd.read_csv(REPLAY / "slot_inputs.csv").set_index("row_id")
    depth = labels(slots.index)
    slots["depth_um"] = depth
    energy = pd.Series(np.exp(direct_features(data)[:, -1]), index=data.row_id)
    outer = pd.read_csv(REPLAY / "b2_outer_splits.csv")
    selected = pd.read_csv(REPLAY / "b2_selected_labels.csv").sort_values("order")
    ladder_cal = pd.read_csv(REPLAY / "plan_c_selected_labels.csv", usecols=["material", "draw", "K", "row_id"])
    ref_table = pd.read_csv(DATA / "material_references.csv").set_index("material")
    refs = {m: ref_table.loc[m, ["log_a_ref", "log_threshold_ref"]].to_numpy(float) for m in INORGANIC}
    saved = pd.read_csv(PACK_D / "source_fits_pack_d.csv", float_precision="round_trip")
    saved = saved[saved.model == FULL].set_index("material")
    history = pd.read_csv(PACK_D / "draw_metrics_pack_d.csv.gz")
    full = history[(history.model == FULL) & (history.strategy == "random") &
                   (((history.experiment == "B1") & (history.view == LADDER)) | (history.experiment == "B2"))]
    full = full.replace({"view": {LADDER: "ladder"}}).assign(model=PHYSICAL)
    trace = pd.read_csv(PACK_D / "d3_trajectory_diagnostics.csv")
    trace = trace[(trace.model == FULL) & (trace.strategy == IMSE) & (trace.rep == -1)]

    fits, jobs, raw_rows, grid_rows, mc_jobs, fallbacks = {}, {}, [], [], [], []
    raw_axes = ["v_mm_s", "f_kHz", "h_um", "N", "tau_fs"]
    for m in MAT:
        print(f"Task 1 {m} Raw-Log", flush=True)
        names = sources(m)
        src = data[data.material.isin(names)]
        target = data[data.material == m]
        ix = pd.Series(np.arange(len(target)), index=target.row_id)
        folds = list(random_jobs(m, ix, outer, selected, ladder_cal, slots))
        jobs[m] = src, target, ix, folds
        sy = np.log(depth.loc[src.row_id].to_numpy())
        kernel = thermal_kernel(m, names, refs, 1.)
        fits[m] = sy, kernel
        _, base, _, diag = fit_base(m, np.log(src[raw_axes].to_numpy()), sy, src.material.to_numpy(),
                                     np.log(target[raw_axes].to_numpy()), names, kernel)
        if diag["fallback"]:
            fallbacks.append(f"Task 1 {m}")
        raw_rows.extend(dict(material=m, model=RAW, **row) for row in score_base(base, ix, folds, BUDGETS, depth))
    t1, paired = summarize(pd.concat([full, pd.DataFrame(raw_rows)], ignore_index=True),
                           "model", SCORES, (PHYSICAL, RAW))
    t1 = write("t1_coord_ablation_summary", t1)
    paired = write("t1_coord_ablation_paired", paired[paired.reference.notna()].rename(columns={"estimate": "delta"}))
    calibration, ci = summarize(full[full.view == "design"], "model", SCORES)
    ci = ci[ci.metric == "picp_95"].rename(columns={"ci_low": "picp_95_ci_low", "ci_high": "picp_95_ci_high"})
    calibration = write("t2_per_material_calibration_design",
                        calibration[calibration.scope.isin(MAT)].merge(
                            ci[["scope", "K", "picp_95_ci_low", "picp_95_ci_high"]], on=["scope", "K"]))

    print("Tasks 2, 3 and 5c: scoring frozen mixtures", flush=True)
    diagnostic, deep, decisions, errors = frozen_diagnostics(slots, energy, saved)
    keys = ["material", "K", "grouping", "quartile"]
    fields = ["z_mean", "z_sd", "z_abs_gt_1p96", "z_lt_minus_1p96", "z_gt_1p96", "picp_95", "mean_sd_obs"]
    diag = diagnostic.groupby(keys + ["split"])[fields].mean().groupby(keys, as_index=False).mean()
    diag = diag.merge(diagnostic.groupby(keys).n_slots.sum().rename("n_scored_slot_predictions").reset_index(), on=keys)
    diag = write("t2_sic_undercoverage_diagnostics", add_replicate_noise(diag, slots, saved))
    _, deep_ci = summarize(deep, "model", DEEP)
    sizes = deep.groupby(["material", "K"], as_index=False)[["n_deep_slots", "q75_um"]].first()
    sizes = sizes.rename(columns={"material": "scope"})
    counts = sizes.groupby("K", as_index=False).n_deep_slots.sum().assign(scope=THREE)
    deep_ci = write("t2_ladder_deep_coverage", deep_ci.merge(pd.concat([sizes, counts]), on=["scope", "K"]))
    decision, material_decision = describe_decisions(decisions)
    decision = write("t3_decision_rules_macro", decision)
    write("t3_decision_rules_by_material", material_decision)
    quad = write("t5c_quadrature_convergence_summary", summarize_quadrature(errors))
    full_pairs = write("t5d_full_paired_ci_tables", historical_pairs())

    for m in MAT:
        print(f"Task 4b {m} Sobol integration", flush=True)
        src, target, ix, _ = jobs[m]
        sy, (kernel, cross, _) = fits[m]
        scores, cases = active_grid(m, src, sy, sources(m), direct_features(target), saved.loc[m],
                                    kernel, cross, outer, trace, ix, slots)
        grid_rows.extend(scores)
        mc_jobs.extend(cases)
    pool = history[(history.experiment == "B3") & (history.model == FULL) & (history.strategy == IMSE) &
                   history.K.isin([5, 10])].assign(strategy=POOL)
    _, domains = summarize(pd.concat([pool, pd.DataFrame(grid_rows)], ignore_index=True), "strategy", PRIMARY,
                           (SOBOL, POOL))
    domains["record"] = np.where(domains.reference.notna(), "paired_difference", "score")
    domains = write("t4b_integration_domain_comparison", domains)

    print("Task 4a: 400 Monte Carlo observations per candidate", flush=True)
    ranks = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for i, rows in enumerate(executor.map(mc_job, mc_jobs), 1):
            ranks.extend(rows)
            if i % 5 == 0:
                print(f"Task 4a {i}/{len(mc_jobs)} states", flush=True)
    rank = write("t4a_delta_imse_mc_rank_check", pd.DataFrame(ranks))

    default = t1[(t1.view == "design") & (t1.model == PHYSICAL)]
    thermal, thermal_fallbacks = thermal_sensitivity(refs, saved, jobs, depth, default)
    thermal = write("t5a_all_inorganic_thermal_sensitivity", thermal)
    weights = write("t5b_cfrp_empirical_prior_weights", cfrp_weights(refs, saved, jobs, depth, default))
    report(t1, paired, calibration, diag, deep_ci, decision, rank, domains, thermal, weights, quad,
           full_pairs, fallbacks + thermal_fallbacks)
    print(f"Finished: {OUT}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s1-phase-grid", nargs="+", type=int, metavar="N_PHI",
                        help="print the S1 survival bound at each phase resolution")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.s1_phase_grid:
            print_phase_grid(args.s1_phase_grid)
        else:
            main()
