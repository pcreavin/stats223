# Onboarding (start here)

STATS 223 project: a Python replication of Dimitriadis & Hoga (2026), *Systemic Risk Surveillance* (arXiv:2601.08598), plus extensions with e-detectors and a catalogue of break scenarios. Read in this order: `README.md` (setup, layout), `REPLICATION.md`, `EXTENSION.md`, `SCENARIOS.md`.

## Status
| part | state | where |
|---|---|---|
| Replication (critical values, Tables 1–2, Figures 2–3, 5–6) | done, all checks PASS | `REPLICATION.md` |
| Ext 1: state oracle (exp 11) | done | `EXTENSION.md` § 1 |
| Ext 2: learned e-detectors (exp 12, 12a) | done | `EXTENSION.md` § 2 |
| Ext 3: model oracle (exp 12b), band mixture (exp 13) | model oracle done; band mixture one scenario only | `EXTENSION.md` § 3 |
| Ext 4: break scenarios (exp 14–17) | every scenario screened with a verdict; path sets cached for the paper's break, exp 14, contagion and spillover | `SCENARIOS.md` |
| Sahil: self-exciting bet on a clustering-only break; monitoring with no end date (ARL), checked on the full GARCH model | done, written up (Sahil calls these Extensions 3–4) | `EXTENSION.md` § 5, `EXTENSION3_RESULTS.md` |
| Final report draft (LaTeX) | draft | `report/main.tex`, `report/main.pdf` |

**Numbering clash.** Sahil's scripts reuse experiment numbers 12b–15 for different experiments: `12b_oracle_threshold.py`, `13_cluster_break.py`, `14_no_end_date.py`, `15_garch_no_end_date.py` (vs `12b_model_oracle_k1.py`, `13_band_mixture_k1.py`, `14_clustering_break.py`, `15_clustering_screen.py`). Cite experiments by file name until they are renumbered.

## Next steps
1. **Tidy the scenarios.** One registry (`src/scenarios.py`): scenario name → DGP and forecaster settings → a cached path set at t\* ∈ {0, 400, 700, 850, 950}, both levels, M = 2000, seed 2026. Move the regime simulator (in `experiments/15_clustering_screen.py`) into `src/dgp.py`. Pick the benchmark set from the `SCENARIOS.md` status table.
2. **Evaluation harness.** Run any detector on any scenario's cached paths and report size, power and delay next to the scenario's evidence budget.
3. **Detectors.** First the existing ones on every scenario (theirs with a = 0.5 / 1 / 0, the learned e-detectors, the oracles). Then new detectors where the table shows gaps: a learning version of the regime filter (timing failures) and a combined rate + timing detector.
4. Smaller open items: exp 13 grid; the spillover path-set check P7 (mild joint-miss clustering, see `SCENARIOS.md` § Exp 16).

## Conventions that keep results replicable
- **Same paths for every detector.** Paths come from `dgp.simulate_and_filter` with chunked `SeedSequence(seed)` (seed 2026) and `draw_dim = 11`, as in `power_sims`, so K = 1 runs share shocks with the paper-break caches and pre-break days are identical across scenarios.
- **Caches are local.** `data/derived/` is git-ignored. Every cache name encodes its settings, and every scenario in `SCENARIOS.md` lists the command that regenerates it.
- **Detectors work on bands.** `edetectors.categories(I_VaR, I_CoVaR)` gives Z ∈ {0, 1, 2}. A detector returns an SR path M_t; use `edetectors.alarms` and `edetectors.window_max` (windows `day1` = 1–1000, `matched` = 250–1000). Thresholds are calibrated on i.i.d. null bands (`src/ecalibrate.py`).
- **New DGP options keep the defaults bit-identical** (golden-hash test in `tests/test_dgp.py`).

## Setup
```bash
git clone --recurse-submodules https://github.com/pcreavin/stats223.git && cd stats223
python3.13 -m venv .venv          # 3.14 not supported by numba/arch wheels
.venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
.venv/bin/pytest -q
```
In a new git worktree also run `git submodule update --init`, and `cd r && Rscript -e 'renv::restore()'` for the R cross-checks. R (4.3.1) is otherwise only needed for the application GARCH fit. Run R scripts from the repo root.

**Known test failure:** `test_covar_true_t_vs_R` needs the R package `mvtnorm`, which is not in `r/renv.lock`. Adding it needs approval.

## Ground rules
- `external/dh_replication` is the authors' code as a git submodule. **Read-only**: never edit it; call their functions from `r/xcheck_*.R` instead.
- All paths go through `src/paths.py`. Outputs go to `data/derived/` and `figures/` (git-ignored). Figures meant for docs are copied to `docs/img/`.
- Reuse cached simulations (`src/power_sims`, `src/null_sims`, `data/derived/sims/`) rather than re-simulating.
- Experiments print PASS/FAIL check tables. Keep that pattern, and smoke-test (`--smoke`, or small `--M`/`--B`) before a full run.
- Work in milestones of about 1 hour and stop for review between them, with a runtime estimate up front. No unrequested refactors or edits to unrelated experiments.
- Commit messages: short imperative subject. No `Co-Authored-By` or AI attribution lines. Don't push unless asked.
- Docs: keep to the five files above. Write-ups use tables plus terse findings bullets.

## Key modules
| file | what |
|---|---|
| `src/detectors.py`, `src/critical_values.py`, `src/monitoring.py` | the paper's UC and Gini detectors (numba), Algorithm 1 thresholds, monitoring / Joint detector |
| `src/dgp.py` | DCC-GARCH-t DGP and forecast filter. Optional breaks: `beta_post`, `alpha_post`, `omega_post`, `dcc_break`, `rho_post` (contagion), `spill_kappa` (spillover); `return_true` gives the true sd and correlation; `alt_filters` runs extra forecast filters |
| `src/power_sims.py`, `src/null_sims.py`, `src/sims_io.py` | cached path sets |
| `src/oracle.py` | true band probabilities q_t (state oracle, spillover-aware) and the model oracle |
| `src/edetectors.py` | e-SR detector, mixtures (`e_sr_mix`, `e_sr_mixture`), learned bets (rate, plug-in, cluster, combined), band grid, self-exciting plug-in (`selfexcite_q`, `selfmix`, `allmix`), alarm helpers |
| `src/ecalibrate.py`, `src/evaluation.py` | threshold calibration on null bands; paired comparison statistics; `common_delays` (delays on paths every detector catches) |
| `src/zbreaks.py` | breaks simulated directly on Z_t: clustering-only (hidden calm/turbulent chain) and rate breaks |
| `src/forever.py` | monitoring with no end date: block-wise runs, first-passage over a threshold grid, ARL calibration |
| `src/their_*.py` | loaders for their stored `.rds` results |
