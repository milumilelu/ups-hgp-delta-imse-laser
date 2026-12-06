"""Draw the reproducible benchmark figures at their final publication dimensions."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .pack_b_evaluation import resampling
from .paths import OUTPUTS, PUBLISHED
from .plot_fig1_eaai_v5 import draw as draw_framework

PDF = PREVIEW = OUTPUTS / "figures"


def configure(results):
    global D, E, F
    D = results / "pack_d_20261125"
    E = results / "pack_e_20261125"
    F = results / "supplement"

NAVY = "#004488"
TEAL = "#009988"
INK = "#222A31"
MUTED = "#4C5863"
GRAY = "#7A8691"
PALE = "#A4AEB5"
ROSE = "#B86B77"
GOLD = "#CC9933"
ORANGE = "#D98245"
RED = "#A33F49"
GRID = "#788895"
GREEN_BAND = "#E7F2EB"

OURS, AT, LV, MF = "upshgp_fullbayes", "pub_atgp", "pub_lvgp", "pub_mfgp_tl"
POOL, MT, TREE, TARGET = "pub_naive_pool_raw", "pub_mtgp_phys", "pub_tradaboost_r2", "pub_gp_raw_cap10"
IMSE, DALM, ALC, LALM = "active_delta_imse", "active_linear_var", "active_log_alc", "active_log_var"
MAXIMIN, RANDOM, TARGET_ACTIVE = "maximin_phys", "random", "target_gp_maximin"
DESIGN_METHODS = [OURS, AT, LV, MF, POOL, MT, TREE, TARGET]
LADDER_METHODS = [OURS, LV, AT, MF, TREE]
ACTIVE_METHODS = [IMSE, DALM, ALC, LALM, MAXIMIN, RANDOM, TARGET_ACTIVE]
MATERIALS = ["AlSiC", "SiC", "ZrO2", "CFRP"]
MAT = {"AlSiC": "AlSiC", "SiC": "SiC", "ZrO2": r"ZrO$_2$", "CFRP": "CFRP"}
BUDGETS = [5, 10, 15, 20]
MACRO = "view == 'design' and scope == 'four_material'"
STRICT = "view == 'ladder_strict_disjoint' and scope == 'three_inorganic'"
STYLE = {
    OURS: ("UPS-HGP", NAVY, "-", "o", 2.2),
    AT: ("AT-GP", GOLD, "--", "s", 1.25),
    LV: ("LVGP", ROSE, "-.", "^", 1.25),
    MF: ("MFGP-TL", TEAL, "-", "D", 1.6),
    POOL: ("Naive Pooled GP", GRAY, ":", "v", 1.2),
    MT: ("MTGP-Phys", ORANGE, "-.", "P", 1.25),
    TREE: ("TrAdaBoost.R2", "#8B738F", ":", "X", 1.25),
    TARGET: ("Target-Only GP", "#333333", "--", "d", 1.2),
    IMSE: ("Delta-IMSE", NAVY, "-", "o", 2.2),
    DALM: ("Delta-ALM", TEAL, "-", "s", 1.6),
    ALC: ("Log-ALC", ORANGE, "--", "^", 1.25),
    LALM: ("Log-ALM", ROSE, (0, (2, 2)), "v", 1.25),
    MAXIMIN: ("Maximin", "#81909A", ":", "D", 1.25),
    RANDOM: ("Random", "#A4AEB5", ":", "x", 1.25),
    TARGET_ACTIVE: ("Target-Only GP + Maximin", "#333333", "--", "*", 1.3),
}

SANS = "Arial" if "Arial" in font_manager.get_font_names() else "DejaVu Sans"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [SANS, "DejaVu Sans"], "font.size": 8,
    "mathtext.fontset": "custom", "mathtext.rm": SANS, "mathtext.it": f"{SANS}:italic",
    "mathtext.bf": f"{SANS}:bold", "mathtext.bfit": f"{SANS}:bold:italic", "mathtext.sf": SANS,
    "mathtext.cal": "STIXGeneral:italic", "mathtext.tt": "DejaVu Sans Mono", "mathtext.fallback": "stix",
    "pdf.fonttype": 42, "axes.unicode_minus": False, "axes.labelsize": 8.7,
    "axes.linewidth": .7, "axes.edgecolor": GRAY, "axes.labelcolor": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.color": INK, "ytick.color": INK,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.pad": 2.2, "ytick.major.pad": 2.2, "legend.fontsize": 8,
    "legend.frameon": False, "savefig.facecolor": "white",
})


def canvas(height):
    return plt.figure(figsize=(180 / 25.4, height / 25.4), layout=None)


def position(fig, x, y):
    return x / 180, y / (fig.get_figheight() * 25.4)


def text(fig, x, y, label, **kwargs):
    return fig.text(*position(fig, x, y), label, va="center", **kwargs)


def axis(fig, x, y, width, height, grid="y"):
    ax = fig.add_axes([*position(fig, x, y), *position(fig, width, height)])
    ax.set_axisbelow(True)
    if grid is not None:
        ax.grid(axis=grid, color=GRID, alpha=.22, lw=.6, ls="--")
    return ax


def panel(fig, x, y, letter, title):
    text(fig, x, y, f"({letter})", fontsize=9.6, fontweight="bold", color=NAVY)
    text(fig, x + 7, y, title, fontsize=9.6, fontweight="bold")


def save(fig, stem):
    fig.savefig(PDF / f"{stem}.pdf", bbox_inches=None)
    fig.savefig(PREVIEW / f"{stem}.png", dpi=300, bbox_inches=None)
    plt.close(fig)
    print(stem, flush=True)


def style(method, label=None):
    name, color, ls, marker, width = STYLE[method]
    return dict(label=name if label is None else label, color=color, ls=ls, marker=marker, lw=width,
                ms=6 if method == TARGET_ACTIVE else 4.3, markeredgewidth=.7)


def layer(method):
    return 5 if method in (OURS, IMSE) else 3


def curve(ax, data, method, group="model", metric="rmse_um"):
    rows = data[data[group] == method].sort_values("K")
    ax.plot(rows.K, rows[metric], **style(method), zorder=layer(method))


def legend(fig, methods, y, ncol, x=90, labels=None, fontsize=None, labelspacing=.4):
    names = labels or {}
    handles = [Line2D([], [], **style(m, names.get(m))) for m in methods]
    fig.legend(handles=handles, ncols=ncol, loc="upper center", bbox_to_anchor=position(fig, x, y),
               borderaxespad=0, columnspacing=1.1, handletextpad=.45, handlelength=2.15,
               fontsize=fontsize, labelspacing=labelspacing)


def budget(ax, sequential=False):
    ax.set_xticks(range(1, 11) if sequential else BUDGETS)
    ax.set_xlim((.7, 10.3) if sequential else (4, 21))
    ax.set_xlabel(r"Calibration budget $K$")


def nominal(ax, vertical=False, band=True):
    line = ax.axvline if vertical else ax.axhline
    span = ax.axvspan if vertical else ax.axhspan
    if band:
        span(.93, .97, color=GREEN_BAND, lw=0, zorder=0)
    line(.95, color=GRAY, lw=.85, ls="--", zorder=1)


def whisker(ax, point, y, low, high, method):
    _, color, _, marker, _ = STYLE[method]
    linewidth = 2.2 if method == OURS else 1.2
    ax.errorbar(point, y, xerr=[[point - low], [high - point]], color=color, fmt=marker,
                ms=4.5, lw=linewidth, capsize=2.1, capthick=linewidth * .7, zorder=layer(method))


def framework():
    timings = pd.read_csv(D / "runtime_benchmarks.csv").query("model == @OURS").set_index("operation").mean_ms
    save(draw_framework(timings["target_update"], timings["acquisition_step"]), "fig1_framework_overview")



def design_benchmark():
    current = pd.read_csv(E / "e1_design_macro_summary.csv").query(MACRO)
    historical = pd.read_csv(D / "d2_outer_summary_by_material_K.csv")
    historical = historical[historical.model.isin([POOL, MT, TARGET])]
    metrics = ["rmse_um", "picp_95", "log_nll"]
    historical = historical.groupby(["model", "K"], as_index=False)[metrics].mean()
    data = pd.concat([current, historical], ignore_index=True)
    fig = canvas(82)
    legend(fig, DESIGN_METHODS, 80.5, 4, labels={OURS: "UPS-HGP (Ours)"},
           fontsize=8.9, labelspacing=.20)
    panel(fig, 4, 64.5, "a", "Four-material macro RMSE")
    panel(fig, 76, 64.5, "b", r"Accuracy and calibration at $K=5$")
    a = axis(fig, 15, 16.4, 53, 41)
    b = axis(fig, 88.5, 16.4, 54.5, 41)
    for method in DESIGN_METHODS:
        curve(a, data, method)
    budget(a)
    a.set(ylabel="Macro RMSE (μm)", ylim=(7.4, 21.5), yticks=[8, 12, 16, 20])

    nominal(b, vertical=True)
    b.set(xlim=(.66, .99), ylim=(9.5, 21.5), yticks=[10, 12, 14, 16, 18, 20],
          xlabel="Four-material macro PICP95", ylabel="Macro RMSE (μm)")
    b.set_xticks([.70, .80, .90, .95], ["0.70", "0.80", "0.90", "0.95"])
    at_five = data[data.K == 5].set_index("model")
    text(fig, 151, 55.2, "Method", weight="bold")
    text(fig, 177, 55.2, "NLL", ha="right", weight="bold")
    for method, y in zip([m for m in DESIGN_METHODS if m != TREE], np.linspace(49.6, 22.6, 7)):
        row = at_five.loc[method]
        name, color, _, mark, _ = STYLE[method]
        b.plot(row.picp_95, row.rmse_um, marker=mark, ms=5.1, color=color, ls="none", zorder=layer(method))
        symbol = Line2D([], [], marker=mark, ms=4.4, color=color, ls="none", transform=fig.transFigure)
        symbol.set_data(*[[coord] for coord in position(fig, 147.8, y)])
        fig.add_artist(symbol)
        text(fig, 151, y, name.replace("Naive Pooled GP", "Naive Pooled"),
             weight="bold" if method == OURS else "normal")
        text(fig, 177, y, f"{row.log_nll:.2f}", ha="right")
    b.annotate("Better", xy=(.814, 10.15), xytext=(.715, 11.8), color=MUTED,
               arrowprops=dict(arrowstyle="->", color=MUTED, lw=.85))
    text(fig, 88.5, 4.1, f"Point-only: TrAdaBoost.R2 RMSE {at_five.loc[TREE, 'rmse_um']:.2f} μm", color=MUTED)
    save(fig, "fig3_design_macro_benchmark")


def pooled_intervals():
    scores = pd.read_csv(D / "draw_metrics_pack_d.csv.gz",
                         usecols=["experiment", "view", "K", "material", "model", "split", "strategy", "rmse_um"])
    selected = scores.query("experiment == 'B2' and view == 'design' and K == 5 "
                            "and model == @POOL and strategy == 'random'")
    rows = []
    for material, group in selected.groupby("material"):
        split_means = group.groupby("split", sort=True).rmse_um.mean().to_numpy()
        _, weights = resampling(material, len(split_means))
        low, high = np.quantile(weights @ split_means, [.025, .975])
        rows.append(dict(scope=material, model=POOL, rmse_lo=low, rmse_hi=high))
    return pd.DataFrame(rows)


def material_comparison():
    methods = [OURS, AT, LV, MF, POOL]
    current = pd.read_csv(E / "e1_design_summary_by_material_K.csv").query("view == 'design' and K == 5")
    historic = pd.read_csv(D / "d2_outer_summary_by_material_K.csv").query("view == 'design' and K == 5")
    pooled = historic[historic.model == POOL].merge(pooled_intervals(), on=["scope", "model"])
    data = pd.concat([current, pooled], ignore_index=True).set_index(["scope", "model"])
    fits = pd.read_csv(E / "runtime_and_fit_diagnostics_pack_e.csv")
    fits = fits.query("experiment == 'B2' and K == 5 and model == @AT and operation == 'target_fit_predict'")
    prior = pd.read_csv(D / "thermal_kernel_checks.csv").query("model == @OURS and material == 'CFRP'").iloc[0]

    fig = canvas(88)
    panel(fig, 4, 82.5, "a", r"Per-material RMSE at $K=5$")
    panel(fig, 98, 82.5, "b", r"AT-GP source correlation at $K=5$")
    for j, material in enumerate(MATERIALS):
        col, row = j % 2, j // 2
        left, bottom = 29 + 35 * col, 49 - 35 * row
        ax = axis(fig, left, bottom, 26.5, 23.5, "x")
        g = data.loc[material].loc[methods]
        for i, method in enumerate(methods):
            v = g.loc[method]
            whisker(ax, v.rmse_um, 4 - i, v.rmse_lo, v.rmse_hi, method)
        lo, hi = g.rmse_lo.min(), g.rmse_hi.max()
        pad = .12 * (hi - lo)
        ax.set(xlim=(lo - pad, hi + pad), ylim=(-.55, 4.55))
        ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=3, integer=True))
        ax.set_yticks(range(5), [STYLE[m][0] for m in methods[::-1]] if col == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_title(MAT[material], fontsize=9.2, weight="bold", pad=3.5)
    text(fig, 59.7, 4.5, "RMSE (μm) · 95% bootstrap CI", ha="center")

    b = axis(fig, 113, 14, 63, 59)
    rng = np.random.default_rng(20261204)
    for j, m in enumerate(MATERIALS):
        group = fits[fits.material == m]
        values = group.lambda_target.to_numpy()
        limit = group.lambda_limit.iloc[0]
        b.boxplot(values, positions=[j], widths=.38, showfliers=False, patch_artist=True,
                  boxprops=dict(facecolor="#F5EAD0", edgecolor="#816A3B", lw=.85),
                  medianprops=dict(color=INK, lw=1.2), whiskerprops=dict(color=MUTED, lw=.8),
                  capprops=dict(color=MUTED, lw=.8))
        b.scatter(j + rng.uniform(-.17, .17, len(values)), values,
                  s=7, lw=0, color="#86733E", alpha=.30, zorder=2.1)
        b.hlines(limit, j - .31, j + .31, lw=1.2, ls="--", color=RED, zorder=4)
        # Show extra precision for the frozen 0.98752 bounds reported at about 0.987 in the brief.
        bound = f"{limit:.4f}" if m in ("SiC", "ZrO2") else f"{limit:.3f}"
        b.text(j, 1.026, bound, color=RED, ha="center", va="bottom", transform=b.get_xaxis_transform())
    b.set(xlim=(-.5, 3.5), ylim=(-.34, 1.06), ylabel=r"Estimated correlation $\hat{\lambda}_t$",
          yticks=[-.25, 0, .25, .5, .75, 1])
    b.set_xticks(range(4), list(MAT.values()))
    b.text(.975, .055, "UPS-HGP (CFRP, Prop. 1)\nPrior variance split:\n"
           f"{1-prior.schur:.1%} shared\n{prior.schur:.1%} target-free",
           transform=b.transAxes, ha="right", va="bottom", multialignment="left", linespacing=1.17, color=NAVY,
           bbox=dict(facecolor="#EBF2F8", edgecolor="#B2C6D9", boxstyle="round,pad=.5", lw=.7))
    text(fig, 113, 4.5, "PD bound:  M = 2 (inorganics) · M = 3 (CFRP)", color=RED)
    save(fig, "fig4_per_material_and_atgp_mechanism")


def active_factorial():
    learning = pd.read_csv(E / "e3_active_2x2_learning_curve.csv").query(MACRO)
    historical = pd.read_csv(D / "d3_active_summary_K5_K10.csv").query(MACRO)
    ref = historical.query("model == @TARGET and strategy == @MAXIMIN").sort_values("K")
    paired = pd.read_csv(E / "e3_active_2x2_paired.csv").query(MACRO)
    paired = paired[paired.metric == "rmse_um"].set_index(["contrast", "K"])
    fig = canvas(84)
    legend(fig, ACTIVE_METHODS, 82.5, 4)
    panel(fig, 4, 63.5, "a", "Sequential calibration")
    panel(fig, 84, 63.5, "b", "Paired RMSE differences")
    a = axis(fig, 15, 17, 60, 41.5)
    b = axis(fig, 115.5, 17, 46, 36.5, "x")
    for method in ACTIVE_METHODS[:-1]:
        curve(a, learning, method, "strategy")
    a.plot(ref.K, ref.rmse_um, **style(TARGET_ACTIVE), zorder=4)
    budget(a, sequential=True)
    a.set_ylabel("Four-material macro RMSE (μm)")
    ours = learning.query("strategy == @IMSE and K == 5").rmse_um.iloc[0]
    baseline = ref.set_index("K").loc[5, "rmse_um"]
    drop = 100 * (ours / baseline - 1)
    a.annotate("", xy=(5.11, baseline), xytext=(5.11, ours),
               arrowprops=dict(arrowstyle="<->", color=NAVY, lw=.9, shrinkA=3, shrinkB=3, mutation_scale=8))
    reduction = f"{drop:.1f}%".replace("-", "−")
    a.text(5.48, (baseline + ours) / 2, f"{reduction}\n{baseline:.2f} → {ours:.2f} μm",
           color=NAVY, weight="bold", fontsize=8.3, linespacing=1.05, va="center", zorder=6)

    comparisons = [
        ("Physical weighting\n(Delta − Log)", "delta_minus_log", 1),
        ("Global vs. local", "global_minus_local", 1),
        ("Delta-IMSE\n− Log-ALC", f"{ALC} - {IMSE}", -1),
        ("Delta-IMSE\n− Delta-ALM", f"{IMSE} - {DALM}", 1),
    ]
    b.set(xlim=(-3.04, .55), ylim=(-.55, 3.55), xticks=[-3, -2, -1, 0], yticks=[],
          xlabel="RMSE difference (μm)")
    b.spines["left"].set_visible(False)
    b.axvline(0, color=GRAY, ls="--", lw=.85, zorder=1)
    styles = [(5, .155, "o", NAVY), (10, -.155, "s", "#47766D")]
    for i, (label, contrast, sign) in enumerate(comparisons):
        y = 3 - i
        b.text(-.060, y, label, transform=b.get_yaxis_transform(), ha="right", va="center", linespacing=1.05)
        if i:
            b.axhline(y + .51, color="#DCE4EA", lw=.55, zorder=0)
        for k, shift, mark, color in styles:
            record = paired.loc[contrast, k]
            value = sign * record.delta
            lo, hi = sorted([sign * record.ci_low, sign * record.ci_high])
            b.errorbar(value, y + shift, xerr=[[value - lo], [hi - value]], fmt=mark, ms=4.25,
                       color=color, capsize=2, lw=1.05, capthick=.85, zorder=3)
            b.text(1.30, y + shift, f"{value:+.2f}".replace("-", "−"), transform=b.get_yaxis_transform(),
                   ha="right", va="center", color=color)
    handles = [Line2D([], [], ls="", marker=mark, color=c, ms=4.5, label=f"K = {k}")
               for k, _, mark, c in styles]
    b.legend(handles=handles, ncols=2, loc="lower left", bbox_to_anchor=(-.05, 1.045),
             borderaxespad=0, handlelength=.9, handletextpad=.35, columnspacing=1.2)
    text(fig, 175.5, 57, "ΔRMSE", ha="right", weight="bold")
    text(fig, 15, 4.7, "Target-only reference measured at K = 5 and 10.", color=MUTED)
    text(fig, 98, 4.7, "Negative favors the first method · 95% paired CI", color=MUTED)
    save(fig, "fig5_active_learning_2x2")


def trajectory():
    historic = pd.read_csv(D / "d3_trajectory_diagnostics.csv")
    historic = historic[(historic.model == OURS) & historic.strategy.isin([IMSE, DALM, LALM])]
    new = pd.read_csv(E / "e3_active_log_alc_trajectory.csv").query("strategy == @ALC")
    rows = pd.concat([historic, new], ignore_index=True)
    methods = [IMSE, DALM, ALC, LALM]
    fields = ["mean_squared_correlation", "predicted_depth_percentile"]
    stats = rows.groupby(["strategy", "K"])[fields].agg(["mean", "sem"])
    fig = canvas(72)
    legend(fig, methods, 70.6, 4)
    panel(fig, 4, 59.1, "a", "Global leverage of selected grooves")
    panel(fig, 91, 59.1, "b", "Predicted depth rank")
    a, b = axis(fig, 15, 18, 66, 35.5), axis(fig, 105, 18, 70, 35.5)
    for ax, field in zip((a, b), fields):
        for method in methods:
            g = stats.loc[method, field]
            ax.fill_between(g.index, g["mean"] - g["sem"], g["mean"] + g["sem"],
                            color=STYLE[method][1], alpha=.13, lw=0, zorder=1)
            ax.plot(g.index, g["mean"], **style(method), zorder=layer(method))
        ax.set(xlim=(.75, 10.25), xticks=range(1, 11), xlabel=r"Selection step $k$")
    a.set(ylim=(0, 1.04), yticks=[0, .25, .50, .75, 1], ylabel=r"Mean squared correlation $\bar{R}^2$")
    b.set(ylim=(0, 1.04), ylabel="Predicted depth percentile", yticks=[0, .25, .50, .75, 1])
    b.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    b.axhline(.5, color=GRAY, lw=.8, ls="--", zorder=1)
    first = rows[(rows.strategy == IMSE) & (rows.K == 1)]
    text(fig, 90, 5, f"Shading: ±1 SE across {len(first)} selections per step ({first.split.nunique()} splits per material).",
         ha="center", color=MUTED)
    save(fig, "fig6_active_trajectory_diagnostics")


def ladder_sensitivity():
    ladder = pd.read_csv(E / "e2_ladder_summary.csv").query(STRICT)
    scores = ladder[ladder.K == 5].set_index("model")
    disjoint = pd.read_csv(F / "t2_ladder_deep_coverage.csv").query("scope == 'three_inorganic' and K == 5")
    cover = disjoint[disjoint.metric == "deep_picp_95"].set_index("model")
    widths = disjoint[disjoint.metric == "deep_rel_width_95"].set_index("model")
    design_sensitivity = pd.read_csv(D / "d2_outer_summary_by_material_K.csv").query("scope == 'ZrO2' and K == 5")
    ladder_sensitivity = pd.read_csv(D / "d1_ladder_summary.csv").query(
        "scope == 'ZrO2' and K == 5 and view == 'ladder_strict_disjoint'")
    n_grooves = 191
    fig = canvas(116)
    legend(fig, LADDER_METHODS, 114.4, 5)
    panel(fig, 4, 103.8, "a", "Disjoint ladder macro RMSE")
    panel(fig, 93, 103.8, "b", r"Deep-groove errors at $K=5$")
    panel(fig, 4, 52.8, "c", r"Deep-groove coverage at $K=5$")
    panel(fig, 93, 52.8, "d", r"ZrO$_2$ thermal lengthscale at $K=5$")

    a = axis(fig, 15.5, 66.5, 65, 29.5)
    for method in LADDER_METHODS:
        curve(a, ladder, method)
    budget(a)
    a.set_ylabel("Macro RMSE (μm)")
    a.text(.97, .96, f"{n_grooves} disjoint grooves", transform=a.transAxes, color=MUTED, ha="right", va="top")

    b1 = axis(fig, 119, 66.5, 25.2, 27.5, "x")
    b2 = axis(fig, 151, 66.5, 25, 27.5, "x")
    for ax, field, title, bounds, ticks in [
        (b1, "deep_rmse_um", "Deep RMSE", (0, 23), [0, 10, 20]),
        (b2, "deep_bias_um", "Deep signed bias", (-15, 2), [-15, -10, -5, 0]),
    ]:
        ax.set(xlim=bounds, ylim=(-.6, 4.6), xticks=ticks, yticks=[], xlabel="μm")
        ax.spines["left"].set_visible(False)
        if field == "deep_bias_um":
            ax.axvline(0, color=GRAY, lw=.85, ls="--", zorder=1)
        ax.set_title(title, fontsize=9, pad=4, weight="bold")
        for j, method in enumerate(LADDER_METHODS):
            y, value = 4 - j, scores.loc[method, field]
            color = STYLE[method][1]
            ax.hlines(y, min(0, value), max(0, value), lw=2.2 if method == OURS else 1.35, color=color, zorder=layer(method))
            ax.plot(value, y, color=color, marker=STYLE[method][3], ms=4.4, ls="none", zorder=6)
            if ax is b1:
                ax.text(-.15, y, STYLE[method][0], transform=ax.get_yaxis_transform(), ha="right", va="center")

    c = axis(fig, 24.5, 15.5, 41, 26.8, "x")
    c.set(xlim=(.77, 1.01), ylim=(-.55, 3.55), yticks=[], xlabel="Deep PICP95")
    c.spines["left"].set_visible(False)
    c.set_xticks([.80, .85, .90, .95, 1.], ["80%", "85%", "90%", "95%", "100%"])
    nominal(c, vertical=True, band=False)
    text(fig, 77, 44.5, "PICP / width", ha="center", weight="bold")
    for j, method in enumerate([OURS, LV, AT, MF]):
        y = 3 - j
        v = cover.loc[method]
        whisker(c, v.estimate, y, v.ci_low, v.ci_high, method)
        c.text(-.08, y, STYLE[method][0], transform=c.get_yaxis_transform(), ha="right", va="center")
        c.text(1.10, y, f"{v.estimate:.1%} / {widths.loc[method, 'estimate']:.2f}", transform=c.get_yaxis_transform(),
               va="center", weight="bold" if method == OURS else "normal")
    text(fig, 24.5, 4.3, "95% bootstrap CI · nominal 95% dashed", color=MUTED)

    d = axis(fig, 107, 15.5, 67, 25.8)
    scale = ["upshgp_lth_half", OURS, "upshgp_lth_double"]
    for frame, color, ls, marker, title in [
        (design_sensitivity, NAVY, "-", "o", "In-window (design)"),
        (ladder_sensitivity, ROSE, "--", "s", "Cross-regime (ladder)"),
    ]:
        y = frame.set_index("model").loc[scale, "rmse_um"]
        d.plot([.5, 1, 2], y, color=color, ls=ls, marker=marker, lw=2.2 if color == NAVY else 1.5,
               ms=4.4, zorder=5 if color == NAVY else 3, label=title)
    d.axvline(1, color=GRAY, lw=.85, ls="--", zorder=1)
    d.set(xlim=(.38, 2.12), ylabel=r"ZrO$_2$ RMSE (μm)")
    d.set_xticks([.5, 1, 2], [r"$0.5\ln 10$", r"$\ln 10$ (default)", r"$2\ln 10$"])
    d.set_xlabel(r"Thermal lengthscale $\ell_{\mathrm{th}}$", labelpad=2)
    d.legend(ncols=2, loc="lower center", bbox_to_anchor=(.5, 1.055), borderaxespad=0,
             handlelength=1.6, handletextpad=.4, columnspacing=.9)
    save(fig, "fig7_ladder_extrapolation_and_sensitivity")


def calibration():
    cover = pd.read_csv(F / "t2_per_material_calibration_design.csv")
    diagnostic = pd.read_csv(F / "t2_sic_undercoverage_diagnostics.csv").query("K == 5")
    sic = diagnostic[diagnostic.material == "SiC"]
    fig = canvas(78)
    panel(fig, 4, 73.4, "a", "95% coverage by material")
    panel(fig, 91, 73.4, "b", r"SiC coverage by regime at $K=5$")
    a = axis(fig, 15, 18.5, 66, 44)
    b = axis(fig, 105, 18.5, 69, 44)
    mat_style = [
        ("AlSiC", TEAL, "o", "-"), ("CFRP", GRAY, "s", "--"),
        ("ZrO2", GOLD, "D", "-."), ("SiC", NAVY, "^", "-"),
    ]
    for material, color, marker, ls in mat_style:
        g = cover[cover.scope == material].sort_values("K")
        a.errorbar(g.K, g.picp_95, yerr=[g.picp_95 - g.picp_95_ci_low, g.picp_95_ci_high - g.picp_95],
                   label=MAT[material], color=color, marker=marker, ls=ls, ms=4.35, capsize=2.2,
                   lw=2.2 if material == "SiC" else 1.3, elinewidth=1, zorder=5 if material == "SiC" else 3)
    a.legend(ncols=4, loc="lower center", bbox_to_anchor=(.5, 1.04), borderaxespad=0,
             handlelength=1.3, handletextpad=.32, columnspacing=.8)
    nominal(a)
    budget(a)
    a.set(ylim=(.82, 1.005), yticks=[.85, .90, .95, 1], ylabel="PICP95")

    for grouping, color, marker, ls, label in [
        ("truth_depth", NAVY, "o", "-", r"True depth $D$"),
        ("Q_N", TEAL, "s", "--", r"Cumulative fluence $Q_N$"),
    ]:
        g = sic[sic.grouping == grouping].sort_values("quartile")
        q = range(1, 5)
        b.plot(q, g.picp_95, color=color, marker=marker, label=label, ls=ls, ms=4.6,
               lw=2.2 if grouping == "truth_depth" else 1.65, zorder=5 if grouping == "truth_depth" else 3)
        for x in (1, 4):
            value = g.picp_95.iloc[x - 1]
            dy = -10 if grouping == "truth_depth" else 8
            b.annotate(f"{value:.1%}", (x, value), xytext=(0, dy), textcoords="offset points",
                       ha="center", va="center", color=color, weight="bold")
    b.legend(ncols=2, loc="lower center", bbox_to_anchor=(.5, 1.04), borderaxespad=0,
             handlelength=1.6, handletextpad=.45, columnspacing=1.05)
    nominal(b, band=False)
    b.set(xlim=(.60, 4.40), ylim=(.68, 1.005), yticks=[.70, .80, .90, .95], ylabel="PICP95")
    b.set_xticks(range(1, 5), ["Q1\n(lowest)", "Q2", "Q3", "Q4\n(highest)"])
    for ax in (a, b):
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    noise = diagnostic[diagnostic.grouping == "all"].set_index("material").source_noise_sd
    others = noise.drop("SiC")
    text(fig, 90, 4.6, f"95% bootstrap CI in (a). Frozen source noise SD: {noise['SiC']:.3f} for SiC target, "
         f"{others.min():.3f}–{others.max():.3f} with SiC in the source set.", color=MUTED, ha="center")
    save(fig, "figS1_calibration_diagnostics")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refitted", action="store_true", help="Read locally regenerated tables instead of published tables.")
    configure(OUTPUTS if parser.parse_args().refitted else PUBLISHED)
    PDF.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    for draw in (framework, design_benchmark, material_comparison, active_factorial, trajectory,
                 ladder_sensitivity, calibration):
        draw()
