# Onboarding (for a coding agent)

STATS 223 project: a Python replication of Dimitriadis & Hoga (2026), *Systemic Risk Surveillance* (arXiv:2601.08598), covering VaR, CoVaR and reverse CoVaR monitoring, plus an extension with e-detectors. Read `README.md` (setup, layout) and `REPLICATION.md` (results, deviations, commands) first, then `EXTENSION.md`.

## Status
| part | state | branch | where |
|---|---|---|---|
| Replication (critical values, Tables 1–2, Figures 2–3, 5–6) | done, all checks PASS | `main`, `paul` | `REPLICATION.md` |
| Extension 1: state oracle e-SR detector (exp 11, K = 1) | done, written up | `main`, `paul` | `EXTENSION.md` § 1 |
| Extension 2: model oracle, knows β_post but not t* (exp 12) | done, written up | `edet-oracle` (local, not pushed) | `EXTENSION.md` § 2 on that branch |
| Extension 3: band mixture, the first realistic e-detector (exp 13) | single scenario done, **awaiting review** | `edet-mixture` (local, not pushed) | `experiments/13_band_mixture_k1.py` |

`edet-mixture` is branched from `edet-oracle`. Neither branch is merged into `main`/`paul` yet. The local worktrees are `~/stats223-w1` (`edet-oracle`) and `~/stats223-power` (`edet-mixture`), each with its own `.venv`. Check that `import src` resolves to the worktree you are in.

### Extension 2: model oracle (exp 12)
Each day it runs a second GARCH/DCC filter with the post-break parameters and bets that model's band probabilities. One predictable rule applies in every world, so it is a genuine e-detector. γ is calibrated by simulation (0.9-quantile of the window max, B = 5000, seed 2027).
- It gets no head start: the pre-break bet costs KL ≈ 0.022 nats/day, so M_t* ≈ 1/KL ≈ 50 whatever t* is. The state oracle's late-break edge is therefore mostly the head start.
- At 10% size it beats theirs everywhere. Paired delays are 45–50 days shorter for t* ≤ 700. Doob's γ = n/ι is 1.9–2.9× too high, giving size 1–6%.

### Extension 3: band mixture (exp 13)
It uses only the 0/1 misses, the same information as theirs: an average of G = 23 constant-bet SR detectors on a grid of miss-rate multipliers, r_v ∈ {0.7, 1, 1.25, 1.5, 2, 3} × r_c ∈ {1, 1.5, 2, 3} without (1, 1) (`src/edetectors.py`: `band_q`, `band_grid`, `e_sr_mixture`). The thresholds come from i.i.d. null bands (B = 20,000, seed 2027).

Results for t* = 400, β_post = 0.85, α = β = 0.95 (`data/derived/exp13_t400_b085_a0.95_*.csv`). Checks Cov, H, J and Bound all PASS. The calibrated γ is ≈ 3850, and the default γ = 10⁴ gives size ≈ 3%.

| detector | median delay | rejection |
|---|---|---|
| theirs | 174 | 0.995 |
| mixture, γ = 10⁴ | 156 | 0.998 |
| mixture, calibrated | 126 | 1.000 |
| grid oracle g* = (2, 2), calibrated | 120 | 1.000 |
| model oracle (exp 12), calibrated | 110 | 1.000 |
| state oracle (exp 11) | 94 | 1.000 |

Learning cost: the median gap log M^(g*) − log M_mix at the alarm is 0.66, against the bound log G = 3.14.

## Next (only after approval)
1. Run exp 13 `--grid`: β_post = 0.85 × t* ∈ {0, 400, 700, 800, 850, 900, 950, 1000}, plus t* = 0 × β_post ∈ {0.75, 0.80}, at both levels, with one threshold set per level. Produce `docs/img/exp13_power.png` and `figures/exp13_delays.png`, and write `EXTENSION.md` § 3 "Band mixture".
2. Optional: a parameter mixture over β_post ∈ {0.75, …, 0.95}.
3. Merge `edet-oracle` and `edet-mixture` into `main`/`paul` and push, only when asked.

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
- Simulations are cached: `src/power_sims.get(t_star, beta_post, M, seed)` and `src/null_sims` persist to `data/derived/sims/`, and the exp 11 per-path alarms are in `data/derived/exp11/`. Reuse them rather than re-simulating. The default seed is 2026 (NumPy PCG64).
- Experiments print *ours vs theirs* tables with PASS/FAIL. Keep that pattern, and smoke-test (`--smoke`, or small `--M`/`--B`) before a full run.
- Work in milestones and stop for review between them. Scope each to about 1 hour of wall-clock time, with a runtime estimate up front. No unrequested refactors, polish or edits to unrelated experiments.
- Commit messages: short imperative subject. No `Co-Authored-By` or AI attribution lines. Don't push unless asked.
- Write-ups follow the style of `REPLICATION.md`/`EXTENSION.md`: tables plus terse findings bullets.

## Key modules
| file | what |
|---|---|
| `src/detectors.py` | UC and Gini detectors (numba) |
| `src/critical_values.py` | Algorithm 1 threshold selection |
| `src/dgp.py` | DCC-GARCH-t DGP; can return true conditional sd/correlation and, on `edet-oracle`, extra filters with other parameters |
| `src/monitoring.py` | monitoring loop / Joint detector |
| `src/their_*.py` | loaders for their stored `.rds` results |
| `src/oracle.py` | band probabilities q_t (Gauss–Legendre quadrature): state oracle; model oracle on `edet-oracle` |
| `src/edetectors.py` | joint three-band e-SR detector; window max/alarm helpers; band mixture on `edet-mixture` |
