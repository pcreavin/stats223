# Catching Broken Risk Models Faster: E-Detectors for Systemic-Risk Surveillance

STATS 223 final project (Stanford, Fall 2026) by Paul Creavin and Sahil Koita. The report is
[`report/main.pdf`](report/main.pdf).

We replicate Dimitriadis & Hoga (2026), *Systemic Risk Surveillance* (arXiv:2601.08598; "DH"), in Python. We then
replace their window-based VaR/CoVaR monitors with betting detectors (e-detectors). Their R code (CC0) is included as
a read-only submodule in `external/dh_replication`.

## Setup

```bash
git clone --recurse-submodules https://github.com/pcreavin/stats223.git && cd stats223
python3.13 -m venv .venv                         # numba/arch wheels; 3.14 not yet supported
.venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
cd r && Rscript -e 'renv::restore()' && cd ..    # R 4.3.1; only for the real-data fit and the R cross-checks
.venv/bin/pytest -q                              # R cross-checks are skipped if Rscript is missing
```

`test_covar_true_t_vs_R` also needs the R package `mvtnorm`, which is not in `r/renv.lock`.

## Build the report

```bash
cd report && latexmk -pdf main.tex
```

This needs TeX Live with `placeins` (in `collection-latexextra`). The table bodies (`report/tables/`) and figures
(`docs/img/report/`) are committed, so the PDF builds without rerunning any experiment.

## Reproduce the results

Run every command from the repository root, with `python` meaning `.venv/bin/python`. Steps run in order, because
later steps read earlier outputs. Outputs go to `data/derived/` and `figures/`, which are git-ignored. Every script
prints a table of PASS/FAIL checks. All simulations use fixed seeds. Times are approximate, on a laptop; the full
pipeline takes about 3 hours.

**A. Replication of DH (Appendix D), about 30 min**

| step | command | what it produces |
|---|---|---|
| 1 | `python experiments/01_moments_and_thresholds.py --B 5000` | DH's critical values |
| (optional) | `01b_threshold_seeds.py`, `01c_reduced_table.py`, `01d_bootstrap_se_check.py` (about 35 min) | Monte Carlo error of the critical values |
| 2 | `python experiments/02_table1_size.py --M 5000` | their Table 1 (size); also saves the no-break path sets used below |
| 3 | `python experiments/03_table2_size_reverse.py --M 5000` | their Table 2 (size, reverse CoVaR) |
| 4 | `python experiments/04_fig2_power.py --M 2000 --jobs 3` | their Figures 2–3 (power, delays); saves DH's break path sets |
| 5 | `python -c "from src import power_sims; [power_sims.get(t, 0.85, 2000, 2026) for t in (850, 950)]"` | DH's break at t\* = 850 and 950 (used in the report) |
| 6 | `Rscript r/fit_forecasts_application.R`, then `python experiments/05_application_fig5_fig6.py` | their Figures 5–6 (real data) |
| (optional) | `08_targets_sims.py`, `09_targets_application.py`, `10_data_alignment.py` | regenerates `data/targets/` from their stored results |

**B. Break scenarios (path sets), about 1.5 h**

| step | command | what it produces |
|---|---|---|
| 7 | `python experiments/12a_calibrate.py` | e-detector thresholds (a reference for the checks in step 16) |
| 8 | `python experiments/14_clustering_break.py --stage m1`, then `--stage m2` | "sharper reactions" break; thresholds for DH's single-statistic variants |
| 9 | `python experiments/15_clustering_screen.py`, then `15b_regime_followup.py`, then `15c_regime_one_market.py` | calm/turbulent regime markets |
| 10 | `python experiments/16_contagion_break.py --stage m1` | correlation-only break (§5.2.1) |
| 11 | `python experiments/16b_spillover_break.py`, then `--stage m2a` | spillover break |
| 12 | `python experiments/17_forecaster_breaks.py` | forecaster failures (understated risk, ignored link, Gaussian model, …) |
| 13 | `python experiments/18_scenario_paths.py --family all` | the remaining path sets for every failure type |
| 14 | `python experiments/23_estimated_params.py` | path sets with estimated models (§5.6) |

**C. Benchmark, about 1 h**

| step | command | what it produces |
|---|---|---|
| 15 | `python experiments/20_pooling_ablation.py --calibrate-only` | separate-bettor thresholds (needed by step 16) |
| 16 | `python experiments/19_benchmark.py --families all --jobs 3` | every detector on every path set |
| 17 | `python experiments/20_pooling_ablation.py` | ablation (Table 3) |
| 18 | `python experiments/19b_scenario_map.py` | scenario counts and comparisons (§5.4) |
| 19 | `python experiments/21_several_banks.py` | five banks (Table 4) |
| 20 | `python experiments/24_new_seed.py`, then `25_threshold_se.py` | new-seed rerun and threshold error (§5.4) |

**D. Tables, figures and PDF**

| step | command | what it produces |
|---|---|---|
| 21 | `python experiments/22_report_figures.py --fig 12` | Figures 1–2 in `docs/img/report/` |
| 22 | `python experiments/26_report_tables.py` | Tables 2–6 in `report/tables/` |
| 23 | `cd report && latexmk -pdf main.tex` | `report/main.pdf` |

Known diagnostic FAILs in 15b (one check) and 16b `--stage m2a` (check P7, mild clustering of joint misses) do not
feed the report.

## Where each result comes from

| report | script |
|---|---|
| Table 2 (DH's break), Figures 1–2, Tables 5–6 | `19_benchmark.py` (Table 5's path sets from `23_estimated_params.py`) |
| Table 3 (ablation) | `20_pooling_ablation.py` |
| Table 4 (five banks) | `21_several_banks.py` |
| Table 7 (replication of DH) | `01`–`05`, `08`–`10`, and the R cross-checks in `pytest` |
| §5.2.1 CoVaR threshold and 0.41% bound | `16_contagion_break.py --stage ceiling` |
| §5.4 scenario counts, DH's best variant, guaranteed threshold, cost of combining | `19b_scenario_map.py` |
| §5.4 new random numbers; threshold error | `24_new_seed.py`; `25_threshold_se.py` |

## Layout

| path | content |
|---|---|
| `src/` | Python port of DH (detectors, Algorithm 1, DCC-GARCH DGP, monitoring) and the e-detectors (`edetectors`, `ecalibrate`, `oracle`, `evaluation`, `zbreaks`) |
| `experiments/` | numbered scripts, run in the order above |
| `tests/` | unit tests and exact cross-checks against DH's R code |
| `r/` | renv project: the real-data GARCH fit and `xcheck_*.R` cross-checks (run from the repository root) |
| `data/targets/` | numbers extracted from DH's stored results |
| `report/` | LaTeX source, table bodies and PDF |
| `docs/img/report/` | the report's figures |
| `external/dh_replication` | DH's code (submodule, read-only) |
