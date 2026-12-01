# Break scenarios for detector evaluation

A catalogue of the ways we break the forecasting model, so that any detector (theirs, or a UC-, IID- or combined e-detector) can be evaluated on the same cached, replicable paths. Every screened setup is listed and now has cached path sets and measured detection rates (Status, below), including the ones that remain **not detectable**: that is a result in itself.

**Setup common to all scenarios.** K = 1 (sector X plus one bank), DCC-GARCH-t (ν = 5), before the break (ω, α, β) = (0.1, 0.1, 0.7) and DCC (0.1, 0.7). The forecaster issues VaR and CoVaR from a filter with the true pre-break parameters (no estimation step). Days are numbered 1–1000 and the break hits days j > t\*. Bands: Z_t = 0 (no miss), 1 (sector VaR miss only), 2 (joint miss).

**Two kinds of failure** (the paper's detector tests both):
- **UC, "how often":** the miss rate is wrong.
- **IID, "when":** the miss rate is right on average but misses bunch. In the experiments the rate is held at nominal by tuning. The real-world story is a bank that has recalibrated its model to pass a miss-count backtest (the Basel traffic light) while its dynamics are still wrong.

**How to read the evidence columns.** "Evidence" is the expected log-growth of a betting detector, in nats per 1,000 days with the break at day 0. An e-detector alarms when its log-wealth passes log γ; for the calibrated rate mixture γ̂ ≈ 6,046, so log γ ≈ 8.7.
- **Oracle:** a bettor that knows the true daily band probabilities, i.e. the true volatility, correlation and break. It is a ceiling for any detector.
- **Misses-only:** the best of several simple bettors that see only the bands, conditioning on the last 1–3 bands, the days since the last miss, or the misses in the last 20 or 60 days. It is a rough guide to what a realistic clustering detector could reach; the truly optimal misses-only bettor lies between this and the oracle.
- **UC part:** the evidence from the band frequencies alone. It should be about 0 for IID scenarios.

**Verdict** (the screening heuristic used when the scenarios were built; **superseded**, see below):
- **too difficult:** oracle < 8.7
- **hard:** misses-only < 8.7 ≤ oracle
- **feasible:** misses-only ≥ 8.7
- **comfortable:** misses-only ≥ 20

> **Correction (exp 19, 2026-12-01): the 8.7-nat cut-off was far too strict, and many scenarios marked "too
> difficult" are detectable.** The cut-off asks a *single* bettor started at the break to grow its wealth from 1 to
> γ. The SR detectors (theirs is calibrated the same way) sum one bettor per start day, so under no break their
> log-wealth already sits near log t ≈ 6.9, and crossing log γ ≈ 8.7 takes only about 2 extra nats. Example:
> understated risk × 0.9 has 2.2 nats per 1,000 days ("too difficult") and is caught on 41% of paths after a break
> at day 400. The evidence columns themselves are correct and still rank the scenarios; only the cut-offs were
> wrong. **Every scenario now has cached path sets (exp 18) and measured detection rates for every detector (exp
> 19), which replace the verdicts.** The screen sections below are kept as the record of how each scenario was
> built and tuned.

## Status (measured, exp 19)
Detection after the break (%) at level 0.95, break at t\* = 400 (600 post-break days), every detector at a 10%
false-alarm rate, 2,000 paths. Columns: their Joint detector / rate + self-exciting (23-bet rate grid, the robust
e-detector) / the best e-detector. **Measured** class (best of all detectors): *not detectable* ≤ 15% (within about
5 points of the false-alarm rate), *weak* 15–35%, *detectable* 35–75%, *reliable* > 75%. All break days (0, 400,
700, 850, 950), both levels and every detector: `data/derived/exp19/scenario_map_a{0.9,0.95}_t{400,850}.md` and
`by_tstar_{allmix23,rate23,selfmix}_a{0.9,0.95}.md` (regenerate: `experiments/19_benchmark.py --families all`, then
`experiments/19b_scenario_map.py`).

| scenario | type | strength | screen (superseded) | theirs | rate + self-exc. | best e-detector | measured |
|---|---|---|---|---|---|---|---|
| no break | – | – | – | 10.4 | 8.8 | – | – |
| Persistence (paper, Section 3.4) | mostly UC | β_post 0.85 | easy | 96.5 | 98.2 | 98.5 plug-in | reliable (t\* 850: 35 vs 55) |
| Sharper reactions (exp 14) | IID, 1–3 day bursts | α_post 0.4 | too difficult | 15.0 | 20.8 | 24.2 self-exc. | weak |
| | | α_post 0.15–0.3 | – | 8–13 | 9–17 | 10–19 | not detectable / weak |
| Longer spells (exp 15) | IID | α + β 0.98 | too difficult | 40.0 | 51.4 | 52.8 self-exc. | **detectable** |
| | | α + β 0.95 | too difficult | 24.3 | 32.0 | 32.0 | weak |
| Sharp and lasting shocks (exp 15) | IID | α 0.25, α + β 0.98 | hard | 40.8 | 51.5 | 53.1 self-exc. | **detectable** |
| | | α 0.35, α + β 0.98 | hard | 39.7 | 49.5 | 52.3 self-exc. | **detectable** |
| Slow risk model (exp 15) | IID | static VaR | too difficult | 20.6 | 25.0 | 26.9 self-exc. | weak |
| | | EWMA 0.99 / 0.97 | too difficult | 11.5 / 6.9 | 14.3 / 7.3 | 16.8 / 9.6 | not detectable |
| Regimes, both rates nominal, 100-day spells (exp 15c) | IID | ×5 / ×10 / ×20 | hard / feasible / feasible | 43 / 58 / 66 | 63 / 82 / 90 | 63 / 84 / 92 self-exc. | detectable / reliable / reliable |
| Regimes, 50-day spells (exp 15b) | IID | ×3 / ×5 / ×10 / ×15 / ×20 | hard / hard / feasible / feasible / feasible | 26 / 38 / 56 / 61 / 66 | 37 / 54 / 77 / 85 / 88 | 37 / 56 / 80 / 86 / 91 | detectable from ×3, reliable from ×10 |
| Regimes, 20-day spells (exp 15) | IID | ×5 | hard | 28.4 | 38.6 | 40.3 self-exc. | **detectable** |
| Regimes + rate shortfall (exp 15c) | IID + UC | ×5, u 0.85 | feasible | 56.0 | 61.9 | 61.9 | detectable |
| | | ×10, u 0.95 / 0.9 / 0.85 | feasible | 56 / 56 / 59 | 76 / 71 / 69 | 78 / 73 / 70 self-exc. | reliable / detectable / detectable |
| Regimes, CoVaR not recalibrated, 100-day spells (exp 15c, "raw") | IID + joint UC | ×5 / ×10 / ×20 (joint ×1.6 / 2.1 / 2.6 nominal) | – | 45 / 62 / 69 | 65 / 84 / 92 | 65 / 85 / 92 self-exc. | detectable / reliable / reliable |
| Clustering only, misses simulated directly (Sahil, `zbreaks.clustered_Z`) | IID | turbulent-spell miss rate 15% / 25% / 40% | – | 21 / 48 / 84 | 31 / 72 / 98 | 32 / 76 / 98 self-exc. | weak / reliable / reliable |
| Rate break, misses simulated directly (Sahil, `zbreaks.rate_Z`) | UC | sector ×1.15 / 1.27 / 1.65 / 2.22 | – | 14 / 25 / 72 / 97 | 17 / 32 / 84 / 98 | 22 / 38 / 86 / 99 plug-in, rate | weak / detectable / reliable / reliable |
| Correlation contagion (exp 16) | UC, joint band only | ρ_post 0.9 | too difficult | 11.2 | 9.7 | 11.7 | not detectable (proven ceiling holds) |
| Spillover (exp 16b) | UC, joint band only | κ 1.25 / 1.5 | too difficult | 23 / 51 | 16 / 40 | 21 / 48 rate | weak / **detectable** |
| | | κ 1.75 / 2 / 2.5 | feasible / feasible / comfortable | 74 / 88 / 95 | 67 / 86 / 97 | 75 / 90 / 97 rate | reliable from κ 1.75 |
| Understated risk, VaR and CoVaR × u (exp 17) | UC, both bands | u 0.95 / 0.9 / 0.85 | too difficult | 14 / 28 / 52 | 16 / 35 / 63 | 21 / 41 / 68 | weak / **detectable** / **detectable** |
| | | u 0.8 / 0.75 / 0.7 | feasible / feasible / comfortable | 77 / 91 / 96 | 86 / 96 / 98 | 89 / 97 / 98 | reliable |
| Understated VaR only × u (exp 17) | UC, mainly sector | u 0.95 / 0.9 / 0.85 | too difficult | 12 / 24 / 47 | 15 / 31 / 59 | 20 / 40 / 69 plug-in | weak / **detectable** / **detectable** |
| | | u 0.8 / 0.75 / 0.7 | feasible / feasible / comfortable | 73 / 90 / 96 | 83 / 95 / 98 | 89 / 97 / 98 | reliable |
| Ignores the systemic link (exp 17) | UC, joint only | ρ̂ 0.4 / 0.25 | too difficult | 10 / 15 | 8 / 11 | 10 / 14 | not detectable |
| | | ρ̂ 0 | too difficult | 45.9 | 34.3 | 42.2 rate | **detectable** (theirs best) |
| Thin tails, bank assumes t_ν / Gaussian (exp 17) | UC, mixed directions | t7 / t10 | too difficult | 10 / 13 | 9 / 11 | 9 / 12 | not detectable |
| | | Gaussian | too difficult | 28.3 | 23.3 | 26.2 rate | weak (theirs best: two-sided) |

![Exp 19: detection after the break vs break strength, level 0.95](docs/img/exp19_dose.png)

**Takeaways (measured):**
- **Most rate failures are detectable well below the old "feasible" line.** Understating risk by 10–15% (sector
  misses 1.3–1.5× nominal) is caught on 41–68% of paths after a break at day 400; by 20% it is reliable. Bank
  losses 1.5× worse on stress days (spillover κ 1.5) is caught on about half the paths.
- **Timing failures at a nominal miss rate are detectable when clustering persists for weeks**: longer GARCH
  spells (α + β 0.98), sharp-and-lasting shocks, and every calm/turbulent regime setup from ×3 variance with 50-day
  spells. Short 1–3 day bursts (sharper reactions), smoothed (EWMA) risk models and the static VaR stay at or near
  the false-alarm floor. The self-exciting bet is the best detector on every timing scenario.
- **Still not detectable:** correlation-only contagion (the K = 1 ceiling of exp 16 holds), partial shrinkage of the
  systemic link (ρ̂ 0.25–0.4), thin-tailed t7 / t10 models, EWMA models.
- **Where their detector still wins:** joint-only breaks where the bank ignores the link entirely (46 vs 42) and the
  Gaussian model (28 vs 26), whose sector misses fall below nominal and are flagged only by their two-sided UC
  part. The 12-bet rate grid lost every joint-only break (spillover κ 1.75: 47 vs 74) because all 12 bets raise
  the sector rate; the 23-bet band grid fixes this (75 vs 74).
- **Over all 638 break path sets** (all families, break days and both levels), rate + self-exciting is
  significantly better than theirs in 482, no different in 111 and worse in 45; the rate mixture alone is worse
  in only 32 (McNemar, p < 0.05; `data/derived/exp19/wins.md`).
- **Sahil's directly simulated breaks reproduce his published tables exactly** in the benchmark (e.g. 25% bursts at
  t\* = 400: theirs 48.1, self-exciting 75.9; `EXTENSION3_RESULTS.md` § 2).

## Summary for slides
| break | real-world story | failure type | measured (best detector, t\* = 400, level 0.95) |
|---|---|---|---|
| Volatility persistence (paper's break) | entering a crisis: more risk, lasting longer | mostly rate | reliable |
| Sharper reactions | headline-driven markets: short, sharp shocks | timing | weak at most (≤ 24%) |
| Longer memory | stress lingers for weeks | timing | detectable at α + β 0.98 (53%) |
| Sharp and lasting shocks | both together | timing | detectable (53%) |
| Slow risk model | the bank switches to a smoothed or static VaR | timing | weak (static, 27%) or not detectable (EWMA) |
| Calm/turbulent regimes | risk-on/off, COVID, tariff shocks | timing | detectable from ×3 variance, reliable from ×10 |
| Correlation contagion | bank and sector move together in a crisis | rate (joint crashes) | not detectable (proven ceiling) |
| Spillover | the bank loses far more on sector-stress days | rate (joint crashes) | detectable from 1.5× losses, reliable from 1.75× |
| Understated risk | the bank's model understates risk across the board | rate | detectable from 10% too low, reliable from 20% |
| Ignores the systemic link | the bank models its own risk, not how it moves with the system | rate (joint crashes) | detectable only if it assumes no link at all |
| Gaussian (thin-tailed) model | normal-distribution models in a fat-tailed market | mixed: own misses too few, joint crashes too many | weak (28%, their two-sided test) |
| Regimes + understatement | turbulent markets and a bank whose recalibration falls short | rate + timing | detectable (×5 regimes, 15% too low: 62%) |

## Path sets (exp 18)
`experiments/18_scenario_paths.py` caches every scenario above as band path sets (K = 1, M = 2,000, n = 1,000, both
levels, t\* ∈ {0, 400, 700, 850, 950}), in the same format as the paper-break caches. Families: forecaster breaks
(exp 17, full strength grid, `exp18_fc_*`), regimes with a rate shortfall (exp 15c markets, u ∈ {1, 0.95, 0.9,
0.85}, `exp18_reg_*`), GARCH timing breaks (exp 15, tuned ω, `exp18_garch_*`), the slow forecaster (exp 15,
`exp18_slow_*`), more regime markets (exp 15 / 15b calm multipliers, both rates recalibrated to nominal on fresh
tuning paths, `exp18_reg2_*`), spillover κ 1.25 / 2 through exp 16b's own stage, Sahil's directly simulated clustering-only and rate breaks
(`exp18_zclust_*`, `exp18_zrate_*`, also at t\* = 800 to match his tables) and the exp 15c regime markets without the
CoVaR recalibration (`exp18_regraw_*`, same draws as `exp18_reg_*`). The forecaster, GARCH and slow
families use the paper-break draws, so days ≤ t\* equal the paper-break paths exactly (checks F2, G1). Checks:
0 FAIL (148 PASS in the first run, 300 in the extended run, 36 for the last two families; `data/derived/exp18_checks*.csv`). Regenerate: `.venv/bin/python experiments/18_scenario_paths.py`
(about 25 min).

## Exp 15: clustering screen (rate held at nominal)
*Screen results: the verdicts in this section use the superseded 8.7-nat cut-off; measured detection is in the Status table above.*

`experiments/15_clustering_screen.py` (`data/derived/exp15_screen.csv`, `figures/exp15_screen.png`, `figures/exp15_gallery.png`). Long paths: 400 × 5,000 days, first 100 dropped; oracle on 200 × 1,000 days. Columns:
- **joint ×nom:** the joint miss rate ÷ nominal. It is not targeted, except for the slow forecaster.
- **lag k:** P(miss | miss k days ago) ÷ P(miss).
- **Fano:** variance of 250-day miss counts ÷ binomial variance.

**Level 0.95**
| setup | story | tuned | joint ×nom | lag 1 | lag 20 | Fano | UC | misses-only | oracle | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| sharper reaction α 0.40 (α+β 0.8) | headline-driven markets | ω 0.138 | 1.07 | 2.04 | 0.98 | 1.2 | 0.0 | 1.7 | 5.7 | too difficult |
| longer spells α+β 0.95 (α 0.15) | stress lasts weeks | ω 0.032 | 1.07 | 1.28 | 1.17 | 1.8 | 0.0 | 1.5 | 3.9 | too difficult |
| longer spells α+β 0.98 | – | ω 0.018 | 1.13 | 1.43 | 1.34 | 2.9 | 0.0 | 3.8 | 8.5 | too difficult |
| reaction+memory α 0.25, α+β 0.98 | sharp and lasting shocks | ω 0.029 | 1.14 | 1.77 | 1.31 | 2.6 | 0.0 | 4.2 | 10.3 | hard |
| reaction+memory α 0.35, α+β 0.98 | – | ω 0.043 | 1.17 | 2.07 | 1.17 | 2.1 | 0.0 | 4.4 | 11.2 | hard |
| regimes ×3 variance, 50-day turbulent spells | risk-on/off, COVID, tariffs | calm ×0.70 | 1.30 | 1.29 | 1.20 | 2.2 | 0.1 | 1.6 | 9.1 | hard |
| regimes ×5, 20-day spells | – | calm ×0.59 | 1.76 | 1.63 | 1.15 | 1.9 | 0.6 | 3.0 | 20.4 | hard |
| regimes ×5, 50-day spells | – | calm ×0.62 | 1.61 | 1.54 | 1.39 | 3.2 | 0.4 | 4.3 | 16.5 | hard |
| regimes ×5, 100-day spells | – | calm ×0.62 | 1.58 | 1.54 | 1.49 | 4.5 | 0.4 | 6.5 | 15.4 | hard |
| **regimes ×10, 50-day spells** | – | calm ×0.49 | 2.20 | 2.02 | 1.66 | 4.7 | 1.4 | **11.0** | 29.5 | **feasible** |
| **regimes ×10, 100-day spells** | – | calm ×0.51 | 2.11 | 1.96 | 1.81 | 6.9 | 1.2 | **12.5** | 28.5 | **feasible** |
| slow forecaster EWMA λ 0.97 | the bank switches to a RiskMetrics-style smoothed model | c_v 1.036, c_c 1.078 | 1.00 | 1.43 | 0.93 | 0.8 | 0.0 | 0.5 | 4.0 | too difficult |
| slow forecaster EWMA λ 0.99 | – | c_v 1.012, c_c 1.049 | 1.00 | 1.53 | 0.98 | 1.0 | 0.0 | 0.9 | 4.0 | too difficult |
| slow forecaster, static | the bank switches to a static (historical-simulation-like) VaR | c_v 0.990, c_c 1.032 | 1.00 | 1.65 | 1.03 | 1.3 | 0.0 | 1.2 | 4.3 | too difficult |

**Level 0.90** (same order). Misses-only / oracle evidence and verdict:
| setup | misses-only | oracle | verdict |
|---|---|---|---|
| sharper reaction α 0.40 | 2.1 | 6.5 | too difficult |
| longer spells 0.95 | 1.4 | 4.7 | too difficult |
| longer spells 0.98 | 3.8 | 9.8 | hard |
| reaction+memory α 0.25 | 4.2 | 12.0 | hard |
| reaction+memory α 0.35 | 4.3 | 13.0 | hard |
| regimes ×3, 50 days | 1.2 | 8.2 | too difficult |
| regimes ×5, 20 days | 2.2 | 17.5 | hard |
| regimes ×5, 50 days | 3.3 | 15.3 | hard |
| regimes ×5, 100 days | 5.2 | 14.1 | hard |
| regimes ×10, 50 days | 8.1 | 23.9 | hard |
| **regimes ×10, 100 days** | **9.7** | 23.2 | **feasible** |
| slow EWMA 0.97 / 0.99 / static | 0.6 / 0.9 / 1.2 | 5.7 / 5.1 / 5.0 | too difficult |

![Exp 15: evidence per clustering setup and lag profiles](docs/img/exp15_screen.png)

**Findings**
- **GARCH-parameter breaks at a nominal rate are too difficult or hard.** Making shocks sharper gives short bursts; making memory longer gives long but faint clusters. Combining both reaches an oracle ceiling of 10–13 nats, but a misses-only detector gets only about 4.
- **A slow forecaster is too difficult in this market.** Even a static VaR gets only about 4–6 oracle nats. The pre-break GARCH(0.1, 0.7) has little volatility-of-volatility (persistence 0.8), so ignoring volatility dynamics costs little information once the rate is calibrated. This would change in a more persistent market, but this market is fixed by the paper's design.
- **Calm/turbulent regimes are the only feasible family,** with turbulent spells of ×10 variance making up 20% of the time. Evidence grows with the variance contrast much more than with spell length. Even so, no setup is comfortable: misses-only evidence is at most 12.5 nats per 1,000 days, so breaks later than about t\* = 300 will be hard for any realistic detector.
- **Caveat: the joint rate is not targeted.** In the regime family the joint rate is 1.3–2.2× nominal, because both series scale together in a turbulent spell. The evidence this adds through the rate (the UC part, 0.1–1.5 nats) is small next to the timing evidence, but a rate-based detector can pick it up. For a clean IID scenario, the next step is to also recalibrate the CoVaR forecast so the joint rate is exactly nominal (as is done for the slow forecaster).

## Exp 15b: regime follow-up (VaR and joint rate both nominal)
`experiments/15b_regime_followup.py` (`data/derived/exp15b_regime.csv`, `exp15b_checks.csv`, `figures/exp15b_regime.png`). Same long paths and seeds as exp 15, so the "raw" rows reproduce exp 15 exactly. Three additions:
1. **Joint rate held at nominal.** The CoVaR forecast is multiplied by a constant c_c (1.1–1.6), so that P(bank > CoVaR | sector miss) is nominal. With the VaR rate already nominal, every band frequency is nominal and the UC part is 0. Story: the bank recalibrates both its VaR and its CoVaR to pass count-based backtests.
2. **Stronger contrasts:** turbulent variance ×15 and ×20.
   - The multiplier is on the base GARCH variance. The calm multiplier (0.4–0.7) is tuned to keep the VaR rate nominal.
   - "contrast" is the turbulent ÷ calm variance ratio. For scale, ×10 is a contrast of about 16–20, i.e. 4–4.5× the volatility, roughly VIX 12 → 50, near the 2008 and 2020 peaks. ×20 is a contrast of 33–48 (6–7× the volatility), which is extreme.
3. **Regime filter:** a misses-only bettor that knows the regime model.
   - It runs a hidden-Markov forward filter over (regime, days in the regime capped at 21), with the true switching probabilities. The band probabilities in each state are estimated on the tuning paths and evaluated out of sample.
   - **Regime-known** is the same bettor told the true state. It shows what is lost by having to infer the regime from rare misses.

Evidence per 1,000 days (break at day 0), joint-tuned:
| setup | contrast (0.90 / 0.95) | simple misses-only (0.90 / 0.95) | regime filter (0.90 / 0.95) | regime-known (0.90 / 0.95) | oracle (0.90 / 0.95) | verdict (0.90 / 0.95) |
|---|---|---|---|---|---|---|
| ×5, 50 days | 7 / 8 | 2.8 / 3.8 | 4.0 / 4.8 | 13.2 / 15.2 | 14.8 / 16.0 | hard / hard |
| ×5, 100 days | 7 / 8 | 4.8 / 6.1 | 6.1 / 6.8 | 13.5 / 14.1 | 13.6 / 14.9 | hard / hard |
| ×10, 50 days | 16 / 20 | 6.6 / 9.5 | 8.1 / 10.2 | 21.6 / 24.6 | 22.8 / 27.6 | hard / feasible |
| **×10, 100 days** | 16 / 19 | 8.5 / 11.2 | **11.9 / 13.5** | 21.3 / 24.3 | 22.0 / 26.8 | **feasible / feasible** |
| ×15, 50 days | 24 / 32 | 7.8 / 11.5 | 10.3 / 14.0 | 24.9 / 30.9 | 26.9 / 32.9 | feasible / feasible |
| ×15, 100 days | 24 / 32 | 10.3 / 14.4 | 12.4 / 17.0 | 23.0 / 27.9 | 25.3 / 31.2 | feasible / feasible |
| ×20, 50 days | 33 / 48 | 8.3 / 14.7 | 11.2 / 17.1 | 28.0 / 34.6 | 30.3 / 36.5 | feasible / feasible |
| **×20, 100 days** | 33 / 44 | 11.1 / 15.8 | **13.4 / 19.8** | 23.5 / 32.0 | 26.1 / 34.2 | **feasible / feasible** |

![Exp 15b: evidence per regime setup (simple misses-only, regime filter, oracle) and dose-response](docs/img/exp15b_regime.png)

Findings:
- **Holding the joint rate at nominal costs little.** It removes the 0.4–2.8 nats of UC evidence, and the timing evidence falls by about 1–2.5 nats for every bettor. The regime break is now a clean timing-only (IID) scenario.
- **Knowing the model helps, but only modestly.** The regime filter beats the best simple bettor by 1–4 nats (most at 0.95 with 100-day spells).
- **The bottleneck is inferring the regime from rare misses, not the detector's design.** Being told the regime is worth another 10–15 nats on top of the filter, and the regime-known bettor is close to the oracle. A misses-only detector can't recover that gap, so even ×20 stays just short of comfortable (19.8 at 0.95).
- **Diminishing returns in the contrast.** The forecaster's GARCH adapts within a turbulent spell, so misses concentrate early in a spell. Beyond ×10–15 the oracle grows slowly, especially at 0.90.
- **Break timing:** evidence scales with the days left after the break. With 1,000 days, ×10 / 100 days gives a misses-only detector about 13.5 × (1 − t\*/1000) nats at 0.95, so it is borderline by t\* = 400 and out of reach for t\* ≥ 700.

Checks: 169 PASS, 1 FAIL of 170.
- The fail is R3: the joint rate for ×15 / 100 days at 0.95 on the 200 fresh paths is z = −3.04 (one of 16 tests at 3 SE).
- Rechecked on two new sets of 400 × 2,000 days: z = −1.67 and −0.25, so it was chance.
- Also passing: H4, the filter with no regime effect, gives about 0 growth (−0.05 ± 0.04 and −0.00 ± 0.02). H1–H2: filter ≤ regime-known ≤ oracle in every row. H3: the filter is calibrated.

## Exp 15c: regimes as one market, and the combined (rate + timing) scenario
`experiments/15c_regime_one_market.py` (`data/derived/exp15c_screen.csv`, `exp15c_checks.csv`, `figures/exp15c_combined.png`).

**One market for both levels.** Each regime market is fixed once: the calm multiplier is the exp 15b value tuned at 0.95, with the same seed. The same simulated paths serve both levels. At each level the bank rescales its forecasts (VaR × c_v, CoVaR × c_c) so that both rates are exactly nominal. Story: the bank recalibrates to pass count-based backtests; the market doesn't adapt to the bank.
- c_v = 1 at 0.95 (by construction) and 0.91–0.96 at 0.90. c_c = 1.09–1.48.
- At 0.95 the results equal exp 15b. At 0.90 the contrast is now that of the 0.95 market (larger than in 15b), so the evidence is a little higher.

| market (100-day spells) | contrast | simple misses-only (0.90 / 0.95) | regime filter (0.90 / 0.95) | oracle (0.90 / 0.95) | verdict (0.90 / 0.95) |
|---|---|---|---|---|---|
| regimes ×5 | 8 | 6.2 / 6.1 | 7.1 / 6.8 | 15.7 / 14.9 | hard / hard |
| regimes ×10 | 19 | 11.0 / 11.2 | 14.4 / 13.5 | 27.7 / 26.8 | feasible / feasible |
| regimes ×20 | 44 | 15.0 / 15.8 | 20.1 / 19.8 | 35.1 / 34.2 | comfortable / feasible |

**Combined scenario.** The bank's recalibration falls short by a factor u: its forecasts are u·c_v·VaR and u·c_c·CoVaR, with u ∈ {1, 0.95, 0.9, 0.85}. The same u in an unbroken market (no regimes) is a pure rate break, for reference. Evidence in nats per 1,000 days:

| market | u = 0.95 | u = 0.9 | u = 0.85 |
|---|---|---|---|
| sector miss rate (0.90 / 0.95 level) | ≈ 1.09× / 1.12× | ≈ 1.19× / 1.25× | ≈ 1.29× / 1.40× |
| no regimes: oracle = rate only (0.90 / 0.95) | 0.6 / 0.5 | 2.5 / 2.2 | 6.0 / 5.4 (too difficult) |
| regimes ×5: best misses-only (0.90 / 0.95) | 7.4 / 7.1 | 8.8 / 8.4 | 11.4 / 10.9 (feasible) |
| regimes ×10: best misses-only | 14.8 / 14.2 | 16.1 / 15.7 | 18.5 / 18.2 |
| regimes ×20: best misses-only | 20.3 / 20.5 | 21.3 / 21.9 | 23.4 / 23.9 |

(Exact sector miss rates differ slightly between markets.)

![Exp 15c: evidence vs the rate shortfall, with and without regimes](docs/img/exp15c_combined.png)

Findings:
- **The rate and timing evidence roughly add.** The oracle with a shortfall ≈ timing-only oracle + rate-only evidence + about 1 nat. Even at u = 0.85, 77–91% of the oracle evidence is still timing.
- **Modest understatement alone is too difficult.** A 15% understatement (sector miss rate 5% → 7.4%, or 10% → 13.2%) gives only about 5.5–6 nats per 1,000 days. For comparison, the paper's break roughly doubles the miss rate.
- **The showcase case is ×5 regimes + u = 0.85.** Neither failure is detectable alone:
  - timing alone: misses-only 6.8–7.1, hard
  - rate alone: 5.4–6.0, too difficult
  - together: misses-only 10.9–11.4, feasible

  This is where a combined (rate + clustering) detector should beat both specialists.

Checks: 154 PASS, 0 FAIL. They cover:
- same paths at both levels
- calm multiplier = exp 15b's
- c_v ≈ 1 at 0.95
- both rates nominal at u = 1, on the tuning paths and within 3 SE on fresh paths
- an unbroken market at u = 1 has oracle ≈ 0
- an unbroken market with a shortfall has no timing structure (oracle = rate-only)
- oracle ≥ rate-only
- filter ≤ regime-known ≤ oracle
- the filter is calibrated
- the miss rate rises as u falls

## Exp 16: contagion and spillover
*Screen results: the verdicts in this section use the superseded 8.7-nat cut-off; measured detection is in the Status table above.*

*Run in the `exp16-contagion` worktree (code: `experiments/16_contagion_break.py`, `16b_spillover_break.py`).*

All scenarios: K = 1 (sector X + one bank), DCC-GARCH-t (ν = 5), forecasts = filter with the true pre-break parameters (no estimation). Draws as `power_sims` (draw_dim 11, chunk 500, seed 2026), so pre-break days equal the paper-break and Milestone B null paths bit for bit. Evidence = nats per 1000 post-break days (break at day 0). An alarm needs about log γ ≈ 8.7.

### Correlation-only contagion: **too difficult**
**Story.** In a crisis, correlations rise. The sector's own risk is unchanged, so its VaR stays correct, but the bank's loss given sector distress (CoVaR) is underestimated.

**Parameters.** After t*, the true DCC target Q̄ off-diagonal goes 0.5 → ρ_post. DCC (0.1, 0.7) and GARCH are unbroken: `DGPParams(beta_post=0.7, dcc_break=False, break_in_X=True, rho_post=ρ_post)`.

| level | ρ_post | joint × nominal (oracle mean q) | true ρ / forecast ρ̂ | UC evidence | oracle evidence | ceiling |
|---|---|---|---|---|---|---|
| 0.90 | 0.65 / 0.8 / 0.9 | 1.16 / 1.30 / 1.36 | 0.64/0.54, 0.80/0.58, 0.90/0.62 | 0.14 / 0.47 / 0.66 | 0.15 / 0.51 / 0.73 | 2.26 |
| 0.95 | 0.65 / 0.8 / 0.9 | 1.17 / 1.29 / 1.33 | same | 0.03 / 0.10 / 0.13 | 0.04 / 0.11 / 0.15 | 0.45 |

Realised joint rate on the cached ρ_post 0.9 paths, t* = 0: 1.37× at both levels; per t* within 1.35–1.44×. ρ_post 0.65 / 0.8 use 500 paths, ρ_post 0.9 uses 2000.

- **Ceiling.** With unchanged marginals, P(joint) ≤ P(bank > c) = t₅.sf(c·√(5/3)), with c from ρ̂ = 0.5. At 0.95: c = 3.283, 0.409%, 1.64×, 0.45 nats. At 0.90: c = 2.245, 1.693%, 1.69×, 2.26 nats. Reproduced numerically (check C10), and `band_probs` at ρ = 0.9995 reaches it. No dependence-only break (copula, tail dependence, frozen ρ̂) can clear log γ for K = 1.
- **Signature.** Sector VaR misses are identical to the null path by path (0 differing cells), and their rate is nominal. Joint misses rise only to about 1.37×. The forecaster's DCC filter closes a third of the correlation gap (ρ̂ ≈ ⅔·0.5 + ⅓·ρ_post).
- **Joint misses anti-cluster** at 0.90: lag-1 ratio 0.75 ± 0.05, lag-2 0.84 ± 0.05 (t* = 0). VaR lag ratios are 1 within SE.
- **Checks:** 75 PASS, 0 FAIL, 10 INFO (`data/derived/exp16_checks.csv`).
- **Cached paths:** `exp16_K1_a{0.9,0.95}_rp0.9_t{0,400,700,850,950}_M2000_n1000_E5001_s2026`.
- **Regenerate:** `.venv/bin/python experiments/16_contagion_break.py --stage m1` (about 5 min).

### Bank-exposure spillover
**Story.** The bank's exposure to the sector grows (fire sales, funding runs, as in 2008), so on days the sector is hit, the bank's losses are much worse than its model says. The sector is untouched, so sector misses stay nominal and all the evidence is in the joint band.

**Parameters.** After t*, on stress days the bank's return is multiplied by κ. A stress day is one where the sector's true standardised shock is above its 90% quantile (worst 10% of days), for both monitoring levels, so one market serves both (commit `eb5080c`; the first screen used each level's own VaR quantile): `DGPParams(beta_post=0.7, dcc_break=False, break_in_X=True, spill_kappa=κ, spill_level=0.9)`. The scaled return feeds the bank's GARCH, so the forecaster's σ̂_bank equals the true σ_bank. The true DCC keeps the unscaled shocks. The oracle is `oracle.oracle_q(..., spill=(κ, level))`.

**Screen.** Break at day 0, 200 paths × 5000 days (first 100 dropped), common random numbers across κ.

| level | κ | joint × nominal | P(bank miss \| sector miss) (static) | UC evidence | oracle evidence | verdict |
|---|---|---|---|---|---|---|
| 0.90 | 1.25 | 1.74 | 0.174 (0.175) | 2.5 | 2.6 | too difficult |
| 0.90 | 1.5 | 2.52 | 0.251 (0.252) | 9.4 | 9.5 | feasible |
| 0.90 | 1.75 | 3.21 | 0.320 (0.321) | 18.3 | 18.6 | feasible |
| 0.90 | 2 | 3.83 | 0.382 (0.381) | 28.0 | 28.3 | comfortable |
| 0.90 | 2.5 | 4.75 | 0.474 (0.473) | 45.6 | 46.3 | comfortable |
| 0.90 | 3 | 5.39 | 0.538 (0.537) | 59.9 | 60.8 | comfortable |
| 0.95 | 1.25 | 2.05 | 0.103 (0.102) | 1.1 | 1.1 | too difficult |
| 0.95 | 1.5 | 3.32 | 0.166 (0.166) | 4.6 | 4.6 | too difficult |
| 0.95 | 1.75 | 4.68 | 0.234 (0.233) | 9.8 | 9.8 | feasible |
| 0.95 | 2 | 6.01 | 0.301 (0.297) | 16.3 | 16.1 | feasible |
| 0.95 | 2.5 | 8.20 | 0.411 (0.405) | 29.1 | 29.1 | comfortable |
| 0.95 | 3 | 9.84 | 0.493 (0.485) | 40.4 | 40.3 | comfortable |

- **The sector is untouched.** Its VaR rate is nominal (z = +0.9 / −0.3). At 0.90, stress days equal sector-miss days exactly; at 0.95 they are a superset of them. κ = 1 is bit-identical to the unbroken DGP.
- **No catch-up.** The forecaster's ρ̂ moves only 0.494 → 0.500, so the realised P(bank | sector) equals the static closed form (ρ̂ = 0.5) to within 1–2%. σ̂_bank can't catch up, because the true variance runs the same recursion on the same scaled returns.
- **No "hard" region.** The oracle evidence is within about 1–2% of the UC evidence: q_t barely varies, since σ cancels and ρ̂ ≈ ρ. The verdict therefore jumps from "too difficult" to "feasible" between neighbouring κ.
- **Evidence agrees with the analytic band KL** at the realised joint rate (S5), and with your table: 20% → 7.0 / 4.4, 30% → 16.2 / 15.4.
- **Checks:** 72 PASS, 1 FAIL. The failure was S4 at κ = 1 (oracle ≥ UC with a 1e-9 tolerance on values that are zero to rounding, 1e-13 vs 1e-8). With the tolerance set to 1e-6, all 14 points pass (`data/derived/exp16_spill_screen_checks.csv`).
- **Level-free rerun:** the table above is from the first screen. After the switch to the level-free stress day, 0.90 is unchanged by construction and the 0.95 evidence moves by at most 0.1 nats (oracle: 1.1, 4.5, 9.8, 16.1, 29.1, 40.4 for κ = 1.25–3).
- **Cached paths:** `exp16_spill_K1_a{0.9,0.95}_kap{1.5,1.75,2.5}_sl0.9_t{0,400,700,850,950}_M2000_n1000_E5001_s2026`.
- **Path-set diagnostics** (`exp16_spill_checks.csv`): 187 PASS, 17 FAIL, 6 INFO. All 17 failures are P7, the "no timing structure" check (joint lag ratios within 3 SE of 1). Joint misses cluster mildly (lag 1 about 1.1–1.3), plausibly because the scaled bank return also raises the bank's GARCH variance on the following days. The spillover-aware oracle reproduces the lag ratios (P9) and adds only about 1% over UC. Under review in that session.
- **Regenerate:** screen `.venv/bin/python experiments/16b_spillover_break.py` (about 9 min); paths and diagnostics `--stage m2a`.

## Exp 17: forecaster (model-side) breaks, market unchanged
*Screen results: the verdicts in this section use the superseded 8.7-nat cut-off; measured detection is in the Status table above.*

*Run in the `exp17-forecaster-breaks` worktree (code: `experiments/17_forecaster_breaks.py`).*
`experiments/17_forecaster_breaks.py` (`data/derived/exp17_screen.csv`, `exp17_checks.csv`, `figures/exp17_screen.png`,
`figures/exp17_gallery.png`).

**Setup:**
- The DCC-GARCH-t5 market keeps the pre-break parameters throughout. Up to day 0 the bank's forecasts come from
  the true-parameter filter. After the 5,001-day burn-in that filter reproduces the true σ and ρ exactly (check C4).
- At day 0 the bank switches to a flawed model. Only the VaR and CoVaR formulas change:

| scenario | strengths (first = correct) | VaR | CoVaR |
|---|---|---|---|
| 1 understated risk | u = 1, 0.95, …, 0.70 | u × correct | u × correct |
| 2 understated VaR only | u = 1, 0.95, …, 0.70 | u × correct | correct |
| 3 ignores the systemic link | mean ρ̂ = 0.5, 0.4, 0.25, 0 | correct | computed from k·ρ̂_t, k = mean ρ̂ / 0.5 |
| 4 thin tails | bank's ν = 5, 7, 10, ∞ | unit-variance t_ν quantile × σ̂ (normal quantile at ∞) | t_ν CoVaR (bivariate-normal CoVaR at ∞) with the same σ̂, ρ̂ |

- In scenario 3, ρ̂_t is shrunk proportionally, so its DCC dynamics are kept and the break is only about the
  level of the link. At ρ̂ = 0 the bank assumes independence.
- One market simulation, 400 × 5,000 days, is shared by all rows and both levels (common random numbers).
- UC and misses-only evidence use all 2M days. The oracle uses the first 200 paths × 1,000 days.
- Lag 1 is P(miss | miss yesterday) ÷ P(miss). Joint misses are rare, so the joint lag 1 is noisy (±0.1–0.3).

**Why oracle ≈ UC here:**
- Since σ̂ = σ, the bank's sector threshold is a fixed multiple of the true conditional quantile. Sector misses
  are therefore exactly iid at a constant rate.
- The true joint-band probability moves only with the true correlation ρ_t.
- So the only possible timing evidence is in the joint band, and it is non-negligible only when the CoVaR ignores
  ρ (scenario 3).

#### Level 0.90
| scenario | strength | sector ×nom | joint ×nom | lag 1 (sector / joint) | UC | misses-only | oracle | verdict |
|---|---|---|---|---|---|---|---|---|
| any | correct model | 1.00 | 1.00 | 0.99 / 1.02 | 0.0 | 0.0 | 0.0 | – |
| 1 understated risk | u 0.95 | 1.10 | 1.19 | 0.99 / 1.03 | 0.6 | 0.6 | 0.6 | too difficult |
| | u 0.9 | 1.21 | 1.42 | 0.99 / 1.00 | 2.5 | 2.5 | 2.4 | too difficult |
| | u 0.85 | 1.33 | 1.69 | 1.00 / 1.01 | 6.0 | 6.0 | 5.9 | too difficult |
| | **u 0.8** | 1.46 | 2.04 | 1.00 / 1.03 | 11.4 | **11.5** | 11.3 | **feasible** |
| | u 0.75 | 1.60 | 2.45 | 1.00 / 1.02 | 19.2 | 19.3 | 19.1 | feasible |
| | **u 0.7** | 1.75 | 2.95 | 1.00 / 1.04 | 29.8 | **29.9** | 29.7 | **comfortable** |
| 2 understated VaR only | u 0.95 | 1.10 | 1.03 | 0.99 / 1.02 | 0.6 | 0.6 | 0.6 | too difficult |
| | u 0.9 | 1.21 | 1.05 | 0.99 / 1.01 | 2.4 | 2.5 | 2.4 | too difficult |
| | u 0.85 | 1.33 | 1.08 | 1.00 / 0.98 | 5.7 | 5.7 | 5.7 | too difficult |
| | **u 0.8** | 1.46 | 1.11 | 1.00 / 0.94 | 10.8 | **10.8** | 10.7 | **feasible** |
| | u 0.75 | 1.60 | 1.14 | 1.00 / 0.92 | 17.8 | 17.8 | 17.7 | feasible |
| | **u 0.7** | 1.75 | 1.17 | 1.00 / 0.92 | 27.1 | **27.1** | 27.0 | **comfortable** |
| 3 ignores the systemic link | ρ̂ 0.4 | 1.00 | 1.18 | 0.99 / 1.03 | 0.2 | 0.2 | 0.2 | too difficult |
| | ρ̂ 0.25 | 1.00 | 1.55 | 0.99 / 1.10 | 1.5 | 1.5 | 1.5 | too difficult |
| | **ρ̂ 0** | 1.00 | 2.63 | 0.99 / 1.27 | 10.7 | **10.8** | 11.3 | **feasible** |
| 4 thin tails | ν 7 | 0.92 | 1.04 | 0.99 / 1.06 | 0.5 | 0.5 | 0.5 | too difficult |
| | ν 10 | 0.87 | 1.09 | 0.99 / 1.09 | 1.3 | 1.3 | 1.3 | too difficult |
| | Gaussian | 0.80 | 1.22 | 0.99 / 1.08 | 3.6 | 3.6 | 3.6 | too difficult |

#### Level 0.95
| scenario | strength | sector ×nom | joint ×nom | lag 1 (sector / joint) | UC | misses-only | oracle | verdict |
|---|---|---|---|---|---|---|---|---|
| any | correct model | 1.00 | 1.00 | 0.99 / 1.04 | 0.0 | 0.0 | 0.0 | – |
| 1 understated risk | u 0.95 | 1.14 | 1.23 | 0.98 / 0.90 | 0.5 | 0.5 | 0.5 | too difficult |
| | u 0.9 | 1.29 | 1.52 | 0.98 / 1.01 | 2.2 | 2.2 | 2.2 | too difficult |
| | u 0.85 | 1.47 | 1.89 | 0.98 / 0.98 | 5.4 | 5.4 | 5.3 | too difficult |
| | **u 0.8** | 1.68 | 2.37 | 0.99 / 1.03 | 10.5 | **10.6** | 10.5 | **feasible** |
| | u 0.75 | 1.91 | 2.99 | 0.99 / 0.96 | 18.3 | 18.3 | 18.2 | feasible |
| | **u 0.7** | 2.18 | 3.83 | 0.99 / 1.04 | 29.1 | **29.1** | 29.0 | **comfortable** |
| 2 understated VaR only | u 0.95 | 1.14 | 1.03 | 0.98 / 0.97 | 0.5 | 0.5 | 0.5 | too difficult |
| | u 0.9 | 1.29 | 1.07 | 0.98 / 0.91 | 2.2 | 2.2 | 2.2 | too difficult |
| | u 0.85 | 1.47 | 1.10 | 0.98 / 0.87 | 5.3 | 5.4 | 5.3 | too difficult |
| | **u 0.8** | 1.68 | 1.13 | 0.99 / 0.82 | 10.5 | **10.5** | 10.4 | **feasible** |
| | u 0.75 | 1.91 | 1.15 | 0.99 / 0.78 | 18.0 | 18.0 | 17.9 | feasible |
| | **u 0.7** | 2.18 | 1.18 | 0.99 / 0.75 | 28.4 | **28.4** | 28.3 | **comfortable** |
| 3 ignores the systemic link | ρ̂ 0.4 | 1.00 | 1.18 | 0.99 / 0.98 | 0.0 | 0.1 | 0.0 | too difficult |
| | ρ̂ 0.25 | 1.00 | 1.60 | 0.99 / 1.03 | 0.4 | 0.4 | 0.4 | too difficult |
| | ρ̂ 0 | 1.00 | 3.00 | 0.99 / 1.52 | 3.5 | 3.6 | 3.8 | too difficult |
| 4 thin tails | ν 7 | 0.93 | 1.28 | 0.99 / 1.12 | 0.3 | 0.3 | 0.3 | too difficult |
| | ν 10 | 0.90 | 1.54 | 0.99 / 1.17 | 0.7 | 0.8 | 0.7 | too difficult |
| | Gaussian | 0.87 | 2.25 | 0.98 / 1.04 | 2.5 | 2.5 | 2.5 | too difficult |

![Exp 17: evidence vs strength for each forecaster break](docs/img/exp17_screen.png)

**Findings**
- **These are pure rate (UC) breaks: oracle ≈ UC ≈ misses-only in every scenario except "ignores the link".**
  - Sector misses stay iid (lag 1 ≈ 0.98–1.00).
  - The oracle exceeds the model-implied UC by at most 0.02 nats for scenarios 1, 2 and 4.
  - Misses-only exceeds UC by about 0.03 nats, which is the estimation bias of the conditional bettors (0.03
    already at the correct model).
  - A plain UC detector is the right tool here; a clustering detector has nothing extra to find.
- **Understated risk is the first comfortable UC scenario in the catalogue.**
  - Evidence crosses the alarm threshold (8.7) at u ≈ 0.82 and reaches 20 at u ≈ 0.75, at both levels.
  - At u = 0.8 (VaR 20% too low, sector misses 1.5× / 1.7× nominal) there are 10.5–11.5 nats per 1,000 days.
    That is feasible, but a detector needs about 800 post-break days on average, so only early breaks are
    detectable in a 1,000-day window.
  - At u = 0.7 (sector misses 1.75× / 2.2×) there are about 29 nats, enough for breaks up to about
    t\* ≈ 700.
- **The sector band carries almost all the evidence.**
  - Scaling the CoVaR as well (scenario 1) adds only 0–2.7 nats over scaling the VaR alone (scenario 2),
    although the joint rate is then 2–3.8× nominal instead of 1.1–1.2×. Joint misses are rare, so even large
    relative errors carry little information.
  - Scenario 2 is the clean sector-only UC case the catalogue was missing. It is not perfectly sector-only: the
    joint band rises 1.03–1.18× (more sector misses, each with the correct CoVaR test). Conditional on a sector
    miss, however, the joint share falls below β, because the bank's sector misses are now less extreme.
- **Ignoring the systemic link:**
  - **The exp-16 ceiling does not apply, as expected.** The dependence-only ceiling assumes the CoVaR threshold
    is fixed at ρ̂ = 0.5 (1.69× / 1.64× nominal, 2.26 / 0.45 nats). Here the threshold itself falls (unit
    CoVaR 2.245 → 1.467 at 0.90, 3.283 → 2.282 at 0.95). At ρ̂ = 0 the joint rate reaches 2.63× / 3.00×
    nominal, well above the ceiling (check C5), with evidence of 11.3 / 3.8 oracle nats.
  - **It is still only feasible at 0.90, and only at the extreme ρ̂ = 0.** At 0.95 the joint band is too rare.
    Partial shrinkage (ρ̂ = 0.4 or 0.25) is too difficult at both levels.
  - **It is the one scenario with some timing structure.** The true joint probability swings from well below 1× to about 5×
    nominal with the true correlation (gallery, row 2), and the joint lag 1 is 1.27 / 1.52. The oracle
    gains 0.73 / 0.22 nats over UC, but the best misses-only bettor (Markov-3 at 0.90) recovers only about 0.1 of
    that.
- **Thin tails is the mixed case, and it is too difficult.**
  - Analytic check (confirmed by the simulation): at these levels a unit-variance t5 quantile lies below the
    normal one (1.143 vs 1.282 at 0.90; 1.561 vs 1.645 at 0.95). So a Gaussian sector VaR is conservative, with
    sector misses at 0.80× / 0.87× nominal.
  - The Gaussian CoVaR has no tail dependence, so it is too low. Joint misses run at 1.22× / 2.25× nominal
    (check C6).
  - Evidence is only 3.6 / 2.5 nats, and 1.3 / 0.7 for ν = 10 and 0.5 / 0.3 for ν = 7. The source differs by
    level:
    - At 0.90 about 2.5 of the 3.6 nats come from the sector band being *too quiet*, so a one-sided "too many
      misses" test would see nothing.
    - At 0.95 about 2.1 of the 2.5 nats come from the joint band (conditional joint share 13% vs 5%).
  - A Gaussian bank in a t5 market therefore looks fine on its own VaR and is caught, if at all, only through the
    joint band.
- **Analytic band probabilities at a constant ρ = 0.5 predict the evidence to within 0.1 nats** in every row except
  ρ̂ = 0, where the variation in ρ_t adds 0.3–0.9 nats.

**Checks:** 167 PASS, 30 FLAG, 0 FAIL of 197.
- **C1:** at the correct model, VaR, CoVaR and the indicators equal `oracle.forecasts` and
  `dgp.violation_sequences` exactly (max |diff| = 0). Oracle evidence is 3e-14 nats.
- **C2:** simulated sector and joint rates match the model-implied mean q on the same days in all 88 tests
  (max |z| = 2.83).
- **C3:** oracle ≥ model-implied UC KL(q̄ ‖ p) − 1e-6 in all 44 rows. This is Jensen, on the same days.
- **C4:** the true-parameter filter equals the truth (max |σ̂/σ − 1| = 0, max |ρ̂ − ρ| = 6e-16).
- **C5 and C6:** the ceiling verification and the Gaussian direction, as above.
- **The 30 FLAGs** are the flag-only comparison of the oracle (on 200 × 1,000 days) with the empirical UC (on 2M
  days). The gaps are 0–0.16 nats, within the empirical UC's sampling error (about 0.17 nats at u = 0.7). They all
  lean the same way because every row shares the same paths, where the sector rate happens to sit slightly above
  its expectation.
- **pytest:** in the worktree, 6 fail and 59 pass. Five of the failures come from the uninitialised
  `external/dh_replication` submodule (missing `.rds` files and R inputs). On ~/stats223-exp14, which has the
  submodule and identical `src/` and `tests/`, only the known `test_covar_true_t_vs_R` (mvtnorm) fails.
