# Break scenarios for detector evaluation

A catalogue of the ways we break the forecasting model, so that any detector (theirs, or a UC-, IID- or combined e-detector) can be evaluated on the same cached, replicable paths. Every screened setup is listed, including the ones that turn out **too difficult**: that is a result in itself.

**Setup common to all scenarios.** K = 1 (sector X plus one bank), DCC-GARCH-t (ν = 5), before the break (ω, α, β) = (0.1, 0.1, 0.7) and DCC (0.1, 0.7). The forecaster issues VaR and CoVaR from a filter with the true pre-break parameters (no estimation step). Days are numbered 1–1000 and the break hits days j > t\*. Bands: Z_t = 0 (no miss), 1 (sector VaR miss only), 2 (joint miss).

**Two kinds of failure** (the paper's detector tests both):
- **UC, "how often":** the miss rate is wrong.
- **IID, "when":** the miss rate is right on average but misses bunch. In the experiments the rate is held at nominal by tuning. The real-world story is a bank that has recalibrated its model to pass a miss-count backtest (the Basel traffic light) while its dynamics are still wrong.

**How to read the evidence columns.** "Evidence" is the expected log-growth of a betting detector, in nats per 1,000 days with the break at day 0. An e-detector alarms when its log-wealth passes log γ; for the calibrated rate mixture γ̂ ≈ 6,046, so log γ ≈ 8.7.
- **Oracle:** a bettor that knows the true daily band probabilities, i.e. the true volatility, correlation and break. It is a ceiling for any detector.
- **Misses-only:** the best of several simple bettors that see only the bands, conditioning on the last 1–3 bands, the days since the last miss, or the misses in the last 20 or 60 days. It is a rough guide to what a realistic clustering detector could reach; the truly optimal misses-only bettor lies between this and the oracle.
- **UC part:** the evidence from the band frequencies alone. It should be about 0 for IID scenarios.

**Verdict** (a screening heuristic):
- **too difficult:** oracle < 8.7
- **hard:** misses-only < 8.7 ≤ oracle
- **feasible:** misses-only ≥ 8.7
- **comfortable:** misses-only ≥ 20

## Status
| scenario | type | story | path sets | verdict |
|---|---|---|---|---|
| Persistence (paper, Section 3.4) | mostly UC | entering a crisis: more risk, for longer | `power_sims` (exp 04 / 11–13), t\* ∈ {0, 400, 700, 800, 900, 1000}, β_post 0.70–0.85 | easy (oracle ≈ 34 nats, ~all from the miss rate) |
| Sharper reaction (exp 14) | IID, 1–3 day bursts | headline-driven markets | `exp14_clustering_break.py`: α_post 0.15–0.40, t\* ∈ {0, 400, 700, 850, 950}, both levels | **too difficult** |
| Clustering screen (exp 15, below) | IID | see table | screen only (long paths, not cached) | 2 setups feasible, none comfortable |
| Calm/turbulent regimes, both rates nominal (exp 15b, below) | IID | risk-on/off, COVID, tariffs | screen only; path sets pending | ×10+ variance feasible; none comfortable |
| Calm/turbulent regimes, one market (exp 15c, below) | IID | as above; the bank (not the market) recalibrates per level | screen only | see exp 15c |
| Regimes + rate shortfall (exp 15c, below) | IID + UC | turbulent markets and a bank whose recalibration falls short | screen only | see exp 15c |
| Correlation contagion (exp 16) | UC, joint band only | correlations rise in a crisis | cached on `exp16-contagion` (ρ_post 0.9, t\* ∈ {0, 400, 700, 850, 950}, both levels) | **too difficult** (proven ceiling) |
| Spillover (exp 16) | UC, joint band only | the bank loses far more on sector-stress days (fire sales, funding runs) | screen done on `exp16-contagion`; path sets next | κ 1.25 too difficult → κ ≥ 2–2.5 comfortable |
| Understated risk, VaR-only understatement, ignoring the systemic link, Gaussian tails (exp 17) | UC (some mixed) | flaws in the bank's own model | in progress (`exp17-forecaster-breaks`) | – |

## Summary for slides
| break | real-world story | failure type | verdict |
|---|---|---|---|
| Volatility persistence (paper's break) | entering a crisis: more risk, lasting longer | mostly rate | easy |
| Sharper reactions | headline-driven markets: short, sharp shocks | timing | too difficult (clusters last 1–3 days) |
| Longer memory | stress lingers for weeks | timing | too difficult (clusters too faint) |
| Sharp and lasting shocks | both together | timing | hard |
| Slow risk model | the bank switches to a smoothed or static VaR | timing | too difficult (market too calm for it to matter) |
| Calm/turbulent regimes | risk-on/off, COVID, tariff shocks | timing | feasible, only for big swings (turbulent volatility about 4× calm) |
| Correlation contagion | bank and sector move together in a crisis | rate (joint crashes) | too difficult: correlation alone cannot raise joint crashes enough |
| Spillover | the bank loses far more on sector-stress days | rate (joint crashes) | easy once strong (feasible from about 1.75× losses on stress days) |
| Model-side flaws | understated risk, ignored systemic link, Gaussian tails | rate (some mixed) | in progress |

Takeaways:
- Rate failures are easy to detect. Timing failures are mostly too difficult when the miss rate is held at nominal.
- Clustering is only detectable when it is extreme and long-lasting (distinct calm and crisis regimes).
- A bank that recalibrates to pass a miss-count backtest can hide most dynamic failures.
- Systemic risk is detectable only when the bank's own losses get worse under sector stress, not when correlation rises alone.

## Exp 15: clustering screen (rate held at nominal)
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

## Exp 16: contagion and spillover (from the `exp16-contagion` session; not re-run here)
**Correlation contagion** (ρ 0.5 → 0.9 after t\*, sector untouched).
- **The evidence is tiny for three compounding reasons:**
  - the forecaster's correlation filter catches up from 0.5 to about 0.62
  - correlation alone can only raise the joint rate so far
  - all of the evidence lands in the rare joint band
- **A hard ceiling.** If the sector's and the bank's own distributions are unchanged, P(joint) ≤ P(bank > CoVaR threshold):
  - 0.95: 0.409%, 1.64× nominal, at most 0.45 nats per 1,000 days
  - 0.90: 1.693%, 1.69×, at most 2.26 nats
  - This holds for any dependence-only break: any ρ, copula or forecaster. The session reproduced the ceiling exactly.
- **Realised budgets:** at most 0.73 nats (0.90) and 0.15 (0.95), so **too difficult**. More banks would raise the ceiling at most K-fold.

**Spillover.** On sector-stress days the bank's return is multiplied by κ. The sector is untouched; the scaled return also feeds the bank's GARCH, so the forecaster tracks the bank's volatility but cannot anticipate κ.
- Evidence (oracle ≈ rate-only; the true joint probability barely varies day to day, so this is a pure rate break in the joint band). 200 × 5,000 days, break at day 0. "P" = P(bank miss | sector miss); evidence is UC / oracle in nats per 1,000 days:

| κ | 0.90: P, evidence | 0.95: P, evidence |
|---|---|---|
| 1.25 | 17%, 2.5 / 2.6 | 10%, 1.1 / 1.1 |
| 1.5 | 25%, 9.4 / 9.5 | 17%, 4.6 / 4.6 |
| 1.75 | 32%, 18.3 / 18.6 | 23%, 9.8 / 9.8 |
| 2 | 38%, 28.0 / 28.3 | 30%, 16.3 / 16.1 |
| 2.5 | 47%, 45.6 / 46.3 | 41%, 29.1 / 29.1 |
| 3 | 54%, 59.9 / 60.8 | 49%, 40.4 / 40.3 |

- **Pending in that session:** make the stress trigger level-free (the sector shock in its worst 10%, for both levels, so one market serves both). Then path sets for κ ∈ {1.75, 2.5}, optionally 1.5.
- **Pairing:** spillover is the pure-rate counterpart to the regime break, which is pure timing.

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
