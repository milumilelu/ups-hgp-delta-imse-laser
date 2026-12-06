"""Draw the EAAI Figure 1 from the recorded model timings."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as DrawPath
import numpy as np


if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .paths import OUTPUTS, PUBLISHED

TIMINGS = PUBLISHED / "pack_d_20261125/runtime_benchmarks.csv"
FIGURE = "fig1_framework_overview.pdf"
PREVIEW = "fig1_framework_overview_v5_preview.png"

BLUE, BLUE_BG, BLUE_EDGE = "#1E6BA8", "#F2F7FC", "#7AAED6"
TEAL, TEAL_BG, TEAL_EDGE = "#14828C", "#EFF8F8", "#72BCC2"
GREEN, GREEN_BG, GREEN_EDGE = "#4E8D37", "#F2F8EE", "#8EBF79"
RED, INK, SECONDARY, FUTURE = "#C03946", "#1E293B", "#475569", "#64748B"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
})


def label(ax, x, y, words, size=8, **kwargs):
    kwargs.setdefault("ha", "center")
    kwargs.setdefault("color", INK)
    ax.text(x, y, words, va="center", fontsize=size, **kwargs)


def box(ax, x, y, w, h, face, edge="none", radius=1.45, lw=.72, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                fc=face, ec=edge, lw=lw, ls=ls))


def arrow(ax, start, end, color=BLUE, size=7, lw=.9, solid=False):
    style = "simple,head_length=.65,head_width=.82,tail_width=.31" if solid else "-|>"
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, color=color, mutation_scale=size,
                                 lw=0 if solid else lw, shrinkA=0, shrinkB=0, zorder=6))


def route(ax, points, codes, color=BLUE, lw=1.12, ls="-"):
    ax.add_patch(PathPatch(DrawPath(points, codes), facecolor="none", edgecolor=color, lw=lw, ls=ls,
                           capstyle="round", joinstyle="round", zorder=3))


def badge(ax, x, y, width, title, face, color="white"):
    box(ax, x, y-1.92, width, 3.84, face, radius=1.68)
    label(ax, x+width/2, y, title, 7.6, color=color, weight="bold")


def section(ax, x, y, width, height, edge, band=None):
    box(ax, x, y, width, height, "white", edge)
    if band:
        box(ax, x+.17, y+height-4.95, width-.34, 4.78, band, radius=1.28)
        ax.add_patch(Rectangle((x+.17, y+height-4.95), width-.34, 1.26, fc=band, ec="none"))


def slab(ax, x, y):
    """Isometric vector icon of a shallow machined surface with adjacent passes."""
    def project(u, v, dz=0):
        return (x+14.2*u+3.85*v, y+4.8*v+dz)

    def face(vertices, color, edge="none"):
        ax.add_patch(Polygon(vertices, fc=color, ec=edge, lw=.55, closed=True))

    face([project(0, 0), project(1, 0), project(1, 0, -1.65), project(0, 0, -1.65)],
         "#9CB0C1", "#6C8296")
    face([project(1, 0), project(1, 1), project(1, 1, -1.65), project(1, 0, -1.65)],
         "#8097AB", "#6C8296")
    face([project(0, 0), project(1, 0), project(1, 1), project(0, 1)], "#E1EBF2", "#6C8296")
    u0, u1, v0, v1 = .48, .94, .11, .90
    face([project(u0, v0), project(u1, v0), project(u1, v1), project(u0, v1)], "#849AAD")
    face([project(u0, v0), project(u1, v0), project(u1, v1, -.30), project(u0, v1, -.30)], "#B4C7D7")
    for v in np.linspace(.17, .85, 10):
        ax.plot(*zip(project(u0, v, -.18), project(u1, v, -.18)), color="#6E8DA7", lw=.35, zorder=1)
    ray_x, ray_y = project(.62, .44)
    face([(ray_x-1.85, y+9.1), (ray_x+1.85, y+9.1), (ray_x, ray_y)], "#ED9CA4")
    face([(ray_x-.86, y+8.95), (ray_x+.86, y+8.95), (ray_x, ray_y)], "#D45E6E")
    ax.add_patch(Ellipse((ray_x, y+9), 4.55, 1.30, fc="#718A9F", ec="#546F86", lw=.52))
    ax.add_patch(Rectangle((ray_x-2.75, y+9.05), 5.5, 2.65, fc="#91A9BC", ec="#546F86", lw=.52))
    ax.add_patch(Rectangle((ray_x-1.90, y+9.12), 1.55, 2.46, fc="#B1C2CF", ec="none"))
    ax.add_patch(Ellipse((ray_x, y+11.68), 5.5, 1.62, fc="#D4E0E9", ec="#546F86", lw=.61))


def panel_a(ax):
    section(ax, 3.7, 57.65, 52.8, 25.55, BLUE_EDGE, "#DEEDF9")
    label(ax, 30.1, 80.82, "Input Alignment", 8.7, weight="bold")
    slab(ax, 6.2, 65.1)
    label(ax, 40.75, 76.84, "CNC inputs", 8.25, weight="bold")
    label(ax, 40.75, 73.60, r"$\mathbf{u}=(v,f,h,N,\tau)$", 8.5)
    arrow(ax, (40.75, 72.16), (40.75, 69.74), solid=True, size=6)
    label(ax, 40.75, 68.16, "5D physical loads", 8.25, weight="bold")
    label(ax, 40.75, 64.90, r"$\mathbf{x}(\mathbf{u})\in\mathbb{R}^{5}$", 8.5)
    label(ax, 30.1, 60.15, "Early trials: 2–3 sources, 5–10 target cuts", 7.65, color=SECONDARY)

    section(ax, 3.7, 13.0, 52.8, 42.80, BLUE_EDGE, "#DEEDF9")
    label(ax, 30.1, 53.44, "Cross-Material Thermal Kernel", 8.75, weight="bold")
    label(ax, 17.8, 48.40, r"Known $\mathbf{z}_t$", 8.45, weight="bold", color=BLUE)
    label(ax, 43.05, 48.40, r"Missing $\mathbf{z}_t$", 8.45, weight="bold", color=GREEN)
    label(ax, 17.8, 44.65, r"AlSiC · SiC · ZrO$_2$", 7.9)
    label(ax, 43.05, 44.65, "CFRP", 7.9)

    inorganic = np.array([(10.55, 36.10), (22.8, 40.06), (22.8, 33.52)])
    target = np.array([43.05, 36.1])
    positions = [*inorganic, target]
    for start, stop in zip(inorganic, np.roll(inorganic, -1, axis=0)):
        ax.plot(*zip(start, stop), lw=1.25, color=BLUE, zorder=2)
    for source in inorganic[1:]:
        ax.plot(*zip(source, target), lw=1.17, color=GREEN, ls=(0, (2.5, 1.45)), zorder=2)
    route(ax, [(10.30, 37.48), (10.07, 40.85), (14.68, 42.27), (20.1, 42.27),
               (36.2, 42.27), (40.8, 42.27), (43.35, 40.22), (43.34, 37.75)],
          [DrawPath.MOVETO, DrawPath.CURVE4, DrawPath.CURVE4, DrawPath.CURVE4,
           DrawPath.LINETO, DrawPath.CURVE4, DrawPath.CURVE4, DrawPath.CURVE4],
          GREEN, 1.15, (0, (2.5, 1.45)))
    for i, xy in enumerate(positions):
        ax.add_patch(Circle(xy, 1.68 if i == 3 else 1.5, fc="#DDEDD8" if i == 3 else "#D8EBFA",
                            ec=GREEN if i == 3 else BLUE, lw=.84, zorder=4))
    label(ax, 11.5, 32.85, r"$k_{\mathrm{th}}(d_{\mathrm{th}})$", 8.55, color=BLUE)
    arrow(ax, (43.05, 34.20), (43.05, 31.77), color=GREEN, size=7.1)

    box(ax, 4.95, 13.65, 50.3, 17.90, "#EBF5E6", GREEN_EDGE)
    label(ax, 30.1, 28.48, "Proposition 1 ·\nZero added similarity parameters", 7.5,
          weight="bold", color="#386530", linespacing=1.0)
    label(ax, 30.1, 23.66, r"$\bar{\mathbf{k}}_{tS}=\mathbf{K}_S\mathbf{w}$", 8.65)
    label(ax, 30.1, 20.13, r"$S(\mathbf{w})=1-\mathbf{w}^{\top}\mathbf{K}_S\mathbf{w}>0$", 8.45)
    label(ax, 30.1, 16.14, "Positive-definite\nRedundancy-aware variance", 7.5,
          linespacing=1.02, color=SECONDARY)


def panel_b(ax, update):
    section(ax, 65.5, 62.0, 50.95, 21.2, TEAL_EDGE, "#D9EEF0")
    badge(ax, 67.02, 80.8, 10.55, "Offline", BLUE)
    label(ax, 79.45, 80.8, "Source Freezing", 9.25, weight="bold", ha="left")
    cards = [(66.68, 13.94, "#E8F2FA", BLUE_EDGE), (83.74, 15.88, "#E7F4F3", TEAL_EDGE),
             (102.68, 12.54, "#E8F2FA", BLUE_EDGE)]
    for x, width, face, edge in cards:
        box(ax, x, 65.84, width, 11.75, face, edge, radius=1.23)
    label(ax, 73.65, 74.5, "Source\nlibrary", 8.55, weight="bold", linespacing=1.0)
    label(ax, 73.65, 68.35, r"$\mathcal{D}_S$", 9.45)
    label(ax, 91.68, 74.7, "Freeze GP", 8.8, weight="bold")
    label(ax, 91.68, 69.78, r"$\hat{\boldsymbol{\theta}}_S$", 9.9)
    label(ax, 108.95, 74.4, "Base\nprior", 8.45, weight="bold", linespacing=1.0)
    label(ax, 108.95, 68.35, r"$(m_S,K_S)$", 8.95)
    arrow(ax, (80.77, 71.83), (83.56, 71.83), solid=True, size=6.8)
    arrow(ax, (99.77, 71.83), (102.5, 71.83), solid=True, size=6.8)
    label(ax, 73.65, 63.66, r"$M=2$–$3$", 8.4, color=SECONDARY)
    label(ax, 95.15, 63.66, "7 hyperparameters", 8.4, color=SECONDARY)
    arrow(ax, (108.95, 61.80), (108.95, 59.97), size=5.25, solid=True)

    section(ax, 65.5, 13.0, 50.95, 46.8, TEAL_EDGE, "#D9EEF0")
    badge(ax, 67.02, 57.36, 10.55, "Online", TEAL)
    label(ax, 79.45, 57.36, "Target Calibration", 9.25, weight="bold", ha="left")
    box(ax, 84.21, 49.36, 31.02, 4.39, "#DBEEF0", radius=1.75)
    label(ax, 99.72, 51.56, f"Update · {update:.2f} ms", 8.35, color="#17616C")

    box(ax, 66.30, 41.30, 16.59, 12.28, "#E7F4F3", TEAL_EDGE, radius=1.22)
    label(ax, 74.64, 51.13, "Target cuts", 8.35, weight="bold")
    label(ax, 74.64, 47.18, r"$\mathcal{D}_t$", 9.8)
    label(ax, 74.64, 43.22, r"$K=5$–$10$", 8.55, color=SECONDARY)
    box(ax, 66.30, 31.20, 16.59, 8.10, "#E7F4F3", TEAL_EDGE, radius=1.22)
    label(ax, 74.64, 37.36, "PC prior on", 8.3, weight="bold")
    label(ax, 74.64, 33.64, r"$\sigma_{\eta,t}$", 9.35)
    box(ax, 66.30, 19.51, 16.78, 10.30, "#DFEFEF", TEAL_EDGE, radius=1.22)
    label(ax, 74.74, 24.66, "121-node\n1D\nquadrature", 8.55, weight="bold", linespacing=.96)
    arrow(ax, (74.64, 31.03), (74.64, 29.96), color=TEAL, solid=True, size=4.0)
    route(ax, [(82.89, 46.9), (84.10, 46.9), (84.10, 26.55)],
          [DrawPath.MOVETO, DrawPath.LINETO, DrawPath.LINETO], TEAL, .92)
    arrow(ax, (84.10, 26.55), (83.08, 26.55), color=TEAL, size=4.55, lw=.87)
    arrow(ax, (83.0, 22.53), (86.45, 26.03), color=TEAL, size=6.3, solid=True)

    label(ax, 93.25, 46.1, r"$p(\sigma_{\eta,t}\mid\mathcal{D}_t)$", 8.95, color=TEAL)
    label(ax, 108.32, 46.1, "Mixture", 9.05, weight="bold")
    t = np.linspace(0, 1, 150)
    y0 = 26.25
    x = 86.5 + 11.55*t
    w = t**3 * np.exp(-9.3*t)
    y = y0 + 12.42*w/w.max()
    ax.fill_between(x, y0, y, color="#D4E9F9", lw=0)
    ax.plot(x, y, color=BLUE, lw=1.4)
    arrow(ax, (86.5, y0), (98.80, y0), color=INK, size=4.3, lw=.65)
    arrow(ax, (86.5, y0), (86.5, 41.10), color=INK, size=4.3, lw=.65)
    label(ax, 92.23, 23.47, r"$\sigma_{\eta,t}$", 8.85)

    x = 102.00 + 12.03*t
    mean = y0 + 1.49 + 10.85*(.2*t+.8/(1+np.exp(-9.5*(t-.52))))
    band = 1.27 + .57*np.cos(2*np.pi*t)**2
    ax.fill_between(x, mean-band, mean+band, color="#D4E9F9", lw=0)
    ax.plot(x, mean, color=BLUE, lw=1.45)
    cut = [14, 43, 70, 104, 132]
    ax.plot(x[cut], mean[cut]+[.4, -.27, .47, -.30, .48], marker="o", ls="none",
            ms=3.3, mfc="white", mec=RED, mew=.84, zorder=5)
    arrow(ax, (102.0, y0), (114.78, y0), color=INK, size=4.3, lw=.65)
    arrow(ax, (102.0, y0), (102.0, 41.10), color=INK, size=4.3, lw=.65)
    label(ax, 100.1, 40.65, r"$\mu_t$", 8.65)
    label(ax, 108.01, 23.47, r"$x$", 8.85)

    box(ax, 66.78, 14.20, 48.39, 4.95, "#F4F9FC", "#C2DAE7", radius=1.3)
    ax.plot([68.95, 71.75], [16.68, 16.68], lw=1.44, color=BLUE)
    label(ax, 72.45, 16.68, "Mean", 8.6, ha="left")
    ax.add_patch(Rectangle((82.65, 15.94), 1.86, 1.48, fc="#D4E9F9", lw=0))
    label(ax, 85.16, 16.68, "95% CI", 8.6, ha="left")
    ax.plot(97.10, 16.68, marker="o", ls="none", mfc="white", mec=RED, mew=.87, ms=2.95)
    label(ax, 98.28, 16.68, "Target cuts", 8.6, ha="left")


def panel_c(ax, query, total):
    section(ax, 123.7, 42.55, 52.5, 40.65, GREEN_EDGE, "#E4F0DE")
    label(ax, 149.95, 80.80, "Delta-IMSE Criterion (Prop. 2)", 9.85, weight="bold")
    badge(ax, 152.7, 75.12, 21.8, f"{query:.2f} ms query", GREEN)
    label(ax, 137.8, 70.00, r"Physical risk $e^{2\mu_t}$", 8.85, weight="bold")
    label(ax, 163.72, 70.00, "Global leverage", 8.95, weight="bold")
    label(ax, 149.47, 61.4, r"$\times$", 13, color=GREEN)

    y0, y1 = 56.55, 67.15
    u = np.linspace(0, 1, 140)
    x = 126.05 + 18.79*u
    ax.add_patch(Rectangle((126.05, y0), 9.395, y1-y0, fc="#E9F3FA", lw=0))
    ax.add_patch(Rectangle((135.445, y0), 9.395, y1-y0, fc="#EBF5E6", lw=0))
    ax.plot([135.445, 135.445], [y0, y1], ls="--", lw=.55, color=FUTURE)
    risk = y0 + 9.35*np.expm1(2.9*u)/np.expm1(2.9)
    ax.fill_between(x, y0, risk, color="#C5E0C2", lw=0)
    ax.plot(x, risk, lw=1.43, color=GREEN)
    arrow(ax, (126.05, y0), (145.16, y0), color=INK, size=4.25, lw=.67)
    arrow(ax, (126.05, y0), (126.05, 67.55), color=INK, size=4.25, lw=.67)
    label(ax, 130.0, 54.48, "Shallow", 8.35, color=SECONDARY)
    label(ax, 141.0, 54.48, "Deep", 8.35, color=SECONDARY)

    pool = np.array([(155.2, 65.15), (160.15, 66.57), (167.21, 66.40), (172.25, 64.30),
                     (172.16, 58.63), (166.59, 56.3), (159.8, 56.75), (154.91, 59.52)])
    c = (163.53, 61.48)
    for point in pool:
        ax.plot(*zip(c, point), color="#7DA1BD", lw=.89, zorder=2)
        ax.add_patch(Circle(point, .77, fc="#CDE3F4", ec=BLUE, lw=.67, zorder=3))
    ax.add_patch(Circle(c, 1.03, fc=RED, ec="white", lw=.78, zorder=5))
    label(ax, 165.32, 62.97, r"$x_c$", 8.35, ha="left",
          color=RED, bbox=dict(fc="white", ec="none", pad=.7), zorder=5)
    label(ax, 162.65, 54.40, r"Pool-wide $V_t(x,x_c)^2$", 8.3, color=SECONDARY)

    box(ax, 124.11, 42.99, 51.68, 9.70, "#ECF5E7", GREEN_EDGE, radius=1.18, lw=.62)
    label(ax, 149.95, 48.88,
          r"$\alpha_{\mathrm{IMSE}}(x_c)=\sum_{x\in\mathcal{X}_{\mathrm{pool}}}e^{2\mu_t(x)}"
          r"\frac{V_t(x,x_c)^2}{V_t(x_c,x_c)+\hat{\sigma}_{\varepsilon}^{\,2}}$", 8.95)
    label(ax, 149.95, 44.47, "Shift-invariant, tail-robust surrogate", 8.55, color=SECONDARY)

    section(ax, 123.7, 21.6, 52.5, 19.55, GREEN_EDGE, "#E4F0DE")
    label(ax, 149.95, 38.80, "Sequential Replay Loop", 9.4, weight="bold")
    box(ax, 124.62, 26.49, 25.25, 10.18, "#F9E8E9", "#CF8A93", radius=1.30)
    label(ax, 137.245, 33.55, r"Select $x_c^*$", 8.7, weight="bold", color=RED)
    label(ax, 137.245, 29.63, r"$\arg\max\alpha_{\mathrm{IMSE}}$", 8.45)
    arrow(ax, (150.08, 31.44), (152.60, 31.44), size=6.5, solid=True)
    box(ax, 152.82, 26.49, 21.10, 10.18, "#E8F4EE", GREEN_EDGE, radius=1.30)
    label(ax, 163.37, 31.58, "Reveal\npre-measured\ndepth", 8.5, linespacing=.96)
    label(ax, 149.56, 24.02, f"Retrospective · ~{total:.1f} ms/step", 8.65, color="#366F43", weight="bold")

    box(ax, 124.95, 12.85, 48.3, 7.40, "#F7F9FB", FUTURE, lw=.83, ls=(0, (3, 2)))
    label(ax, 149.1, 18.02, "Future deployment", 8.55, color=SECONDARY, weight="bold")
    label(ax, 149.1, 14.95, "live CNC + in-situ OCT", 8.5, color=SECONDARY)


def draw(update, query):
    fig = plt.figure(figsize=(180/25.4, 96/25.4))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 180), ylim=(0, 96))
    ax.set_aspect("equal")
    ax.set_axis_off()

    for x, w, title, accent, face, edge in [
        (2.2, 55.8, "A. Physics-Structured Prior", BLUE, BLUE_BG, BLUE_EDGE),
        (61.9, 56.1, "B. Two-Stage Bayesian Transfer", TEAL, TEAL_BG, TEAL_EDGE),
        (122.1, 55.7, "C. Physical-Risk Active Learning", GREEN, GREEN_BG, GREEN_EDGE),
    ]:
        box(ax, x, 10.75, w, 83.03, face, edge, radius=2.36, lw=.88)
        box(ax, x, 85.10, w, 8.68, accent, radius=2.36)
        label(ax, x+w/2, 89.45, title, 9.05, color="white", weight="bold")

    panel_a(ax)
    panel_b(ax, update)
    panel_c(ax, query, update+query)
    arrow(ax, (58.06, 67.75), (61.82, 67.75), solid=True, size=10.2)
    arrow(ax, (118.06, 46.55), (122.02, 46.55), solid=True, size=10.2)

    route(ax, [(173.92, 31.44), (175.5, 31.44), (175.5, 8.95),
               (175.5, 6.0), (174.35, 5.19), (171.45, 5.19), (151.0, 5.19),
               (89.0, 5.19), (68.2, 5.19),
               (65.17, 5.19), (63.85, 6.03), (63.85, 9.17), (63.85, 47.18)],
          [DrawPath.MOVETO, DrawPath.LINETO, DrawPath.LINETO,
           DrawPath.CURVE4, DrawPath.CURVE4, DrawPath.CURVE4, DrawPath.LINETO,
           DrawPath.MOVETO, DrawPath.LINETO,
           DrawPath.CURVE4, DrawPath.CURVE4, DrawPath.CURVE4, DrawPath.LINETO],
          BLUE, 1.74)
    arrow(ax, (63.85, 47.18), (66.30, 47.18), size=7.0, solid=True)
    box(ax, 89.0, 2.29, 62.0, 5.80, "#E7F1F9", BLUE_EDGE, radius=2.4, lw=.67)
    label(ax, 120.0, 5.19,
          r"$\mathcal{D}_t^{(k)}\leftarrow\mathcal{D}_t^{(k-1)}\cup\{(x_c^*,y_k)\}$",
          8.55, color="#234E76")
    return fig


def main():
    with TIMINGS.open(newline="", encoding="utf-8") as file:
        runtime = {row["operation"]: float(row["mean_ms"]) for row in csv.DictReader(file)
                   if row["model"] == "upshgp_fullbayes"}
    fig = draw(runtime["target_update"], runtime["acquisition_step"])
    figure_dir = OUTPUTS / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_dir / FIGURE)
    fig.savefig(figure_dir / PREVIEW, dpi=300)
    plt.close(fig)
    print(f"Wrote {figure_dir / FIGURE} and {figure_dir / PREVIEW}")


if __name__ == "__main__":
    main()
