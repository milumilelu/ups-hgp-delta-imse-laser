# Physics-structured hierarchical Gaussian processes for few-shot transfer and active calibration in ultrafast laser micro-grooving

Ziwei Ren, Shijin Zhang, Ming Chen\*, and Chuangrui Zheng. Submitted to *Engineering Applications of Artificial Intelligence*.

This repository provides the processed groove-depth measurements, thermal reference data, frozen evaluation splits, and Python implementation for UPS-HGP and the Delta-IMSE acquisition rule.

## Repository layout

```text
data/
  e0_canonical_slots.csv       Measured process settings and groove depths
  material_references.csv      Public thermal references for the inorganic materials
  replay/                      Frozen splits, replay inputs, and earlier baseline scores
  published_results/           Frozen tables for regenerating figures without model fitting
src/                           Models, evaluation, supplemental diagnostics, and figure code
outputs/                       Generated forecasts, tables, and figures (created on demand)
```

See [the data dictionary](DATA_DICTIONARY.md) for units, material provenance, and grouping rules.

## Installation

Use Python 3.10 or newer from the repository root.

```sh
python -m pip install -r requirements.txt
```

## Reproduction

### Protocols 1–3

```sh
python -m src.pack_d_runner fit
python -m src.pack_d_runner evaluate
python -m src.pack_e_runner fit
python -m src.pack_e_runner evaluate
```

Run these commands in order. The first pair fits and evaluates UPS-HGP, its sensitivity settings, and its active calibration policies. The second pair fits and evaluates the additional transfer baselines and runs the log-scale acquisition comparison.

| Protocol | Evaluation | Result tables |
| --- | --- | --- |
| 1. Within-window prediction | 20 grouped outer splits and five nested draws per split on the four-material design set, with 5, 10, 15, or 20 target measurements | `outputs/pack_d_20261125/d2_outer_*.csv` and `outputs/pack_e_20261125/e1_design_*.csv` |
| 2. Active calibration replay | Up to 10 sequential selections from 40 measured candidates per split, with scoring on disjoint held-out conditions | `outputs/pack_d_20261125/d3_*.csv` and `outputs/pack_e_20261125/e3_active_*.csv` |
| 3. Cross-regime extrapolation and sensitivity | 50 design draws to predict 191 disjoint ladder grooves, with thermal kernel length-scale sensitivity | `outputs/pack_d_20261125/d1_ladder_*.csv` and `outputs/pack_e_20261125/e2_ladder_*.csv` |

The forecast caches can occupy several gigabytes. Measured runtimes depend on the local machine.

### Reproducibility Scope (Fresh Refit vs. Frozen Historical Scores)

**Fresh refit.** The commands above refit UPS-HGP from the measurements in `data/e0_canonical_slots.csv` and the inorganic thermal references. They rerun Protocol 1 (in-window prediction), Protocol 2 (active replay with Delta-IMSE and the acquisition comparisons), and Protocol 3 (disjoint ladder extrapolation and thermal length-scale sensitivity). They also refit MFGP-TL, LVGP, AT-GP, and TrAdaBoost.R2 for the in-window and ladder comparisons. The supplement runner recomputes the S1–S6 diagnostics, including the raw-log versus physical-load ablation, calibration, point prediction rules, acquisition sensitivity, and thermal and prior perturbations. S1 also runs on its own before model fitting.

**Frozen historical scores.** The per-draw records in `data/replay/historical_scores.csv.gz` cover the earlier target-only GP (raw-log and physical features), raw-log SVR, Naive Pooled GP, MTGP (raw-log and physical features), earlier rigid and adaptive transfer variants, and PS-HGP with its ablations and thermal length-scale settings. These entries are reused as scored comparisons. Where a historical method appears in a paired comparison, its score is matched to the refitted method on the same recorded candidate and held-out conditions, split or draw, and calibration budget. Both sets of scores therefore use the same experimental partitions across protocols.

### Supplementary diagnostics (S1–S6)

After running both fit and evaluation pairs, run:

```sh
python -m src.run_supplement_experiments
```

The script writes diagnostic tables and `SUMMARY_SUPPLEMENT.md` under `outputs/supplement/`.

To print only the S1 survival-function bound for a set of phase grids:

```sh
python -m src.run_supplement_experiments --s1-phase-grid 8192 16384 32768
```

| Section | Diagnostic |
| --- | --- |
| S1 | Static-closure capacity bounds for the equal-fluence pair |
| S2 | Physical-load coordinate ablation |
| S3 | Per-material calibration, SiC diagnostics, and deep-groove coverage |
| S4 | Physical-scale point prediction decision rules |
| S5 | Delta-IMSE Monte Carlo diagnostics and integration-domain sensitivity |
| S6 | Extended sensitivity, quadrature convergence, and paired confidence intervals |

### Figures

```sh
python -m src.plot_paper_figures
```

This reads the published tables and renders Figure 1, Figures 3–7, and Figure S1 as vector PDF and 300 DPI PNG files under `outputs/figures/`. Figure 2 is the experimental setup photograph. To render from tables generated locally by the preceding commands:

```sh
python -m src.plot_paper_figures --refitted
```

## Licensing

Python source code is available under the MIT License. Repository data are available under Creative Commons Attribution 4.0 International (CC BY 4.0). Cite the study and credit the original sources when reusing the thermal reference values. See [LICENSE](LICENSE).

## Citation

```bibtex
@unpublished{ren2026ups,
  author = {Ren, Ziwei and Zhang, Shijin and Chen, Ming and Zheng, Chuangrui},
  title  = {Physics-structured hierarchical Gaussian processes for few-shot transfer and active calibration in ultrafast laser micro-grooving},
  year   = {2026},
  note   = {Submitted to Engineering Applications of Artificial Intelligence}
}
```
