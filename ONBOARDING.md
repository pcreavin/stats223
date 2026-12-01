# Onboarding (for a coding agent)

STATS 223 project: a Python replication of Dimitriadis & Hoga (2026), *Systemic Risk Surveillance* (arXiv:2601.08598), covering VaR, CoVaR and reverse CoVaR monitoring, plus an extension with e-detectors. Read `README.md` (setup, layout) and `REPLICATION.md` (results, deviations, commands) first.

## Status
| part | state | where |
|---|---|---|
| Replication (critical values, Tables 1–2, Figures 2–3, 5–6) | done, all checks PASS | `REPLICATION.md` |
| Extension 1: time-varying oracle e-SR detector (K = 1) | done, written up | `EXTENSION.md` |
| Extension 2: learned e-detectors (rate mixture, plug-in, cluster) vs their detector | done, written up | `EXTENSION2_RESULTS.md` (branch `sahil`) |
| Extension 3: self-exciting plug-in bet; clustering-only break | done, written up | `EXTENSION3_RESULTS.md` §§ 1–3 (branch `sahil-ext3`) |
| Extension 4: monitoring with no end date (average run length), checked on the full GARCH model | done, written up | `EXTENSION3_RESULTS.md` § 4 (branch `sahil-ext3`) |

Replication and Extension 1 are merged into `main` (and `paul`); Extensions 2–4 live on `sahil` / `sahil-ext3`. `FINDINGS.md` is the running summary of everything. Extension 1 code: `src/oracle.py`, `experiments/11_oracle_k1.py`. Extensions 2–4: `src/edetectors.py`, `src/ecalibrate.py`, `src/evaluation.py`, `src/zbreaks.py`, `src/forever.py`, `experiments/12*_*.py`, `13_cluster_break.py`, `14_no_end_date.py`, `15_garch_no_end_date.py`.

## Setup
```bash
git clone --recurse-submodules https://github.com/pcreavin/stats223.git && cd stats223
python3.13 -m venv .venv          # 3.14 not supported by numba/arch wheels
.venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
.venv/bin/pytest -q               # R cross-checks skip if Rscript is missing
```
R (4.3.1, `cd r && Rscript -e 'renv::restore()'`) is only needed for the application GARCH fit and the R cross-checks. Run R scripts from the repo root.

## Ground rules
- `external/dh_replication` is the authors' code as a git submodule. **Read-only**: never edit it; call their functions from `r/xcheck_*.R` instead.
- All paths go through `src/paths.py`. Outputs go to `data/derived/` and `figures/` (git-ignored). Figures meant for docs are copied to `docs/img/`.
- Simulations are cached: `src/power_sims.get(t_star, beta_post, M, seed)` and `src/null_sims` persist to `data/derived/sims/`. Reuse them rather than re-simulating. The default seed is 2026 (NumPy PCG64).
- Experiments print *ours vs theirs* tables with PASS/FAIL. Keep that pattern, and smoke-test with small `--M`/`--B` before a full run.
- Work in milestones and stop for review between them. Keep scope tight, with no unrequested refactors.
- Commit messages: short imperative subject. No `Co-Authored-By` or AI attribution lines.

## Key modules
| file | what |
|---|---|
| `src/detectors.py` | UC and Gini detectors (numba) |
| `src/critical_values.py` | Algorithm 1 threshold selection |
| `src/dgp.py` | DCC-GARCH-t DGP; can return true conditional sd/correlation (used by the oracle) |
| `src/monitoring.py` | monitoring loop / Joint detector |
| `src/their_*.py` | loaders for their stored `.rds` results |
| `src/oracle.py` | true band probabilities q_t (Gauss–Legendre quadrature) |
| `src/edetectors.py` | joint three-band e-Shiryaev–Roberts detector; learned bets (rate mixture, plug-in, cluster, self-exciting) and `learned_path`; block-wise state for long runs |
| `src/ecalibrate.py` | calibrated γ̂ (90th percentile of max M_t over iid null paths), cached |
| `src/evaluation.py` | paired statistics; `common_delays` (delays on paths every detector catches, so differences add up) |
| `src/zbreaks.py` | breaks simulated directly on Z_t: clustering-only (hidden calm/turbulent chain) and rate breaks |
| `src/forever.py` | monitoring with no end date: block-wise runs, first-passage over a threshold grid, ARL calibration |

## Open questions (see `EXTENSION3_RESULTS.md` § 6 and `FINDINGS.md` § 9)
- **A historical-simulation forecaster on GARCH data,** for clustered misses from a real model. The no-end-date rate
  breaks are already checked on the full GARCH model (`experiments/15_garch_no_end_date.py`, `EXTENSION3_RESULTS.md`
  § 4.5).
- **Several banks (K = 5):** the power sims already contain 5 banks.
- **A correlation-only break.**
- **The real-data application** with the e-detectors.
- **Notes for running the code:**
  - the venv is tied to the repo path, so after moving the repo, rerun `.venv/bin/python -m pip install -e .`;
  - `data/derived/` caches can be rebuilt with the commands in each results file.
