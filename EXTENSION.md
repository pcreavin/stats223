# Extensions: e-detectors for systemic risk surveillance

All extensions use K = 1 (sector X plus one bank), the paper's DCC-GARCH-t DGP, and the three bands Z_t = 0 (no sector VaR miss), 1 (sector miss only), 2 (joint miss). Detectors are compared on the same simulated paths (common random numbers).

| § | extension | experiments |
|---|---|---|
| 1 | state oracle: knows the true band probabilities (upper benchmark) | 11 |
| 2 | learned e-detectors that see only the misses: rate mixture, plug-in, cluster, combined | 12, 12a |
| 3 | model oracle (knows β_post, not t*) and band mixture | 12b, 13 |
| 4 | break scenarios: which failures are detectable at all | 14–17 (`SCENARIOS.md`) |
| 5 | self-exciting bet on a clustering-only break; monitoring with no end date (Sahil) | `12b_oracle_threshold`, `13_cluster_break`, `14_no_end_date`, `15_garch_no_end_date` (`EXTENSION3_RESULTS.md`) |

## Background: the paper's detector vs an e-detector

### What the oracle knows that the paper's detector doesn't
| | paper's detector | oracle |
|---|---|---|
| sees daily outcomes (calm / market miss / joint miss) | yes | yes |
| knows the null miss rates | yes | yes |
| knows the **true** daily volatility and correlation | no | **yes** (from the simulation) |

The oracle is told the true chance of a miss each day. In real data nobody knows this, so the oracle is an **upper
bound on performance** and not a usable method.

### Window statistic vs running bet
| | paper's detector | e-detector |
|---|---|---|
| computes | how unusual the last 250 days look | accumulated betting wealth against H₀ |
| memory | fixed 250-day window | all history; SR restarts the bet at every past day |
| earliest alarm | day 250 | day 1 |
| needs an alternative | **no explicit one**: it measures distance from the null (implicit choices are a, m, UC + Gini) | **yes**: the e-value q_t(Z_t)/p(Z_t) needs a bet q_t |
| threshold | simulated for a fixed n | formula γ = n/ι (valid for any horizon), or simulated |
| size | ≈ 10% (calibrated) | ≤ 10% guaranteed, often far below |

- **Validity doesn't depend on the bet:** under H₀ any predictable q gives E[L_t] = 1.
- **Power depends entirely on the bet.** If q = p, the detector never alarms. A wrong-direction bet makes wealth
  shrink.
- **Whether an e-detector picks up clustering depends on the bet.** A constant bet only responds to how often misses
  happen; the SR sum over start days does catch bursts, but it can't tell clustering apart from a higher rate.
  Because H₀ is iid, **any bet built from past data is valid, including bets on "misses follow misses."** That lets an
  e-detector target clustering directly, the same job the Gini does.

## 1. State oracle: bets the true band probabilities (exp 11)
An upper benchmark: a joint e-Shiryaev–Roberts detector that bets the *true* conditional band probabilities, run on the same Section 3.4 break paths as their Joint detector (common random numbers; K = 1, M = 2000, break_in_X = TRUE).

| item | value |
|---|---|
| null | VaR and CoVaR forecasts correct every day (as theirs) |
| bands | Z_t = 0: no sector VaR miss; 1: sector miss, bank within CoVaR; 2: joint miss; p = (β, (1−β)α, (1−β)(1−α)) |
| oracle bet | q_t(j) = P_true(Z_t = j \| F_{t−1}) from the DGP's true σ_X,t, σ_Y,t, ρ_t and the pre-break forecasts |
| joint SR | M_t = (1 + M_{t−1}) q_t(Z_t)/p(Z_t), M_0 = 0; alarm when M_t ≥ γ = n/ι = 10,000 |
| windows | matched (accumulate from day 1, alarm in days 250..1000, as theirs) and from day 1 |
| theirs | saved Joint run lengths (alarm day = 249 + run length) |

q_t uses a 64-node Gauss–Legendre rule in u = F_ν(x), with 1 − u = sf(a)·w^ν to remove the (1 − u)^{2/ν} endpoint singularity (rel. error ~1e-15). Checks: the recomputed indicators equal the saved ones exactly; q_t = p before the break to 6e-13; post-break band frequencies match mean q_t (|z| < 3); the oracle never alarms before t*.

**Size.** Under the null the oracle bets p, so E_t = 1 and M_t = t < γ: its false-alarm rate is 0 by construction. It is not calibrated.

### Rejection rate by day 1000, α = β = 0.95
"Theirs" includes false alarms before t*, shown in brackets.

| t* | β_post | theirs (pre-break) | oracle, matched | oracle, day 1 | McNemar p |
|---|---|---|---|---|---|
| 0 | 0.85 | 1.000 (0.000) | 1.000 | 1.000 | 1 |
| 400 | 0.85 | 0.995 (0.029) | 1.000 | 1.000 | 0.001 |
| 700 | 0.85 | 0.893 (0.073) | 0.973 | 0.973 | 8e-40 |
| 800 | 0.85 | 0.632 (0.083) | 0.921 | 0.921 | 3e-152 |
| 850 | 0.85 | 0.441 (0.088) | 0.840 | 0.840 | 7e-191 |
| 900 | 0.85 | 0.266 (0.095) | 0.707 | 0.707 | 3e-198 |
| 950 | 0.85 | 0.141 (0.102) | 0.351 | 0.351 | 3e-60 |
| 1000 (no break) | 0.85 | 0.104 (0.104) | 0 | 0 | |
| 0 | 0.70 (no break) | 0.104 | 0 | 0 | |
| 0 | 0.75 | 0.380 | 0.329 | 0.329 | 4e-06 |
| 0 | 0.80 | 0.898 | 0.977 | 0.977 | 5e-36 |

![Rejection rates: theirs vs oracle](docs/img/exp11_power.png)

### Delay (alarm day − t*, alarms after t*), α = β = 0.95
Delays are median [IQR]. The paired difference is oracle (matched) − theirs on the paths where both detect, with a bootstrap 95% CI. KL is the median post-break cumulative KL(q‖p) at the alarm (day-1 window). Realised log LR is the median Σ log(q_s/p) over the same days.

| t* | β_post | theirs | oracle, matched | oracle, day 1 | paired diff | KL / log LR | log(γ/(1+t*)) |
|---|---|---|---|---|---|---|---|
| 0 | 0.85 | 250 [250, 258] | 250 [250, 251] | 149 [109, 210] | 0 (0, 0) | 4.51 / 5.39 | 9.21 |
| 400 | 0.85 | 174 [119, 240] | 94 [59, 146] | 94 [59, 146] | −61 (−64, −58) | 2.67 / 3.32 | 3.22 |
| 700 | 0.85 | 160 [113, 209] | 75 [47, 121] | 75 [47, 121] | −69 (−71, −65) | 2.04 / 2.84 | 2.66 |
| 800 | 0.85 | 132 [93, 164] | 69 [44, 106] | 69 [44, 106] | −57 (−61, −54) | 1.83 / 2.71 | 2.52 |
| 850 | 0.85 | 107 [76, 129] | 63 [41, 94] | 63 [41, 94] | −43 (−47, −40) | 1.65 / 2.67 | 2.46 |
| 900 | 0.85 | 73 [54, 89] | 53 [37, 71] | 53 [37, 71] | −27 (−31, −24) | 1.32 / 2.64 | 2.41 |
| 950 | 0.85 | 39 [28, 45] | 34 [26, 42] | 34 [26, 42] | −5 (−10, −2) | 0.73 / 2.60 | 2.35 |
| 0 | 0.75 | 519 [338, 762] | 792 [645, 906] | 792 [645, 906] | +104 (79, 147) | 1.40 / 3.45 | 9.21 |
| 0 | 0.80 | 362 [255, 568] | 367 [273, 513] | 365 [265, 511] | −3 (−5, −1) | 3.54 / 4.38 | 9.21 |

α = β = 0.90 gives the same picture (`data/derived/exp11_grid_M2000_s2026_*.csv`; delays in `figures/exp11_delays.png`).

### Findings
- **Head start.** Before the break the oracle bets p, so M_t = t exactly, and it enters the break at M_{t*} = t*. It then needs only about log(γ/(1+t*)) of post-break evidence, not log γ. The realised post-break log LR at the alarm matches this (e.g. 3.32 vs 3.22 at t* = 400, 2.60 vs 2.35 at t* = 950).
- **The head start makes the advantage partly structural, especially for late breaks.** A realistic detector does not know q_t = p before the break, so it gets no free M_t = t, and the oracle's gains are largest exactly where the head start is largest. At t* = 850–950 the oracle's power is 2–3× theirs (0.84 vs 0.44 at t* = 850). Their rejection rate there is also mostly false alarms before t*: 0.10 of their 0.14 at t* = 950.
- **The bound doesn't hold at t* = 0 either.** There is no head start there, so cumulative KL near log γ would be expected, but it isn't reached. In the matched window the median KL at the alarm is 8.1, because alarms can't come before day 250. From day 1 it is 4.5, with a realised log LR of 5.4. SR sums over all start dates: any stretch where the bet barely pays (q_s ≈ p) adds about 1 per day, just as before a break. The day-1 oracle detects the β_post = 0.85 break about 100 days earlier than theirs, whose alarms can't come before day 250.
- **Small breaks: the uncalibrated threshold costs power.** At β_post = 0.75 the daily KL is about 0.002, about 1.8 nats over the whole sample, far below log γ. The oracle (power 0.33, size 0) loses to their detector (0.38), which is calibrated to an exact 10% size, and it is about 100 days slower on paths both detect. Since M_t = t under the null, any γ > n would still give size 0, so γ = 10n gives up about log 10 of evidence. We did not recalibrate.
- **Delays shrink with t*.** This is censoring at day 1000: only fast detections are counted. At t* = 950 both medians are under 50 days, but the oracle detects 35% of paths against their 4% after the break.

### How to reproduce
| result | command |
|---|---|
| tests (quadrature, detector) | `.venv/bin/pytest -q tests/test_oracle.py tests/test_edetectors.py` |
| one scenario, checks A–F | `experiments/11_oracle_k1.py --scenario t400_b085 --level 0.95` |
| t* ∈ {850, 950} sims | `python -c "from src import power_sims; [power_sims.get(t, 0.85, 2000, 2026) for t in (850, 950)]"` |
| full grid, tables, figures | `experiments/11_oracle_k1.py --grid --jobs 3` (about 10 min) |

## 2. Learned e-detectors vs the paper's Joint detector (exp 12, 12a; Sahil)
Question: can an e-detector that **only sees the violation indicators**, the same information as Dimitriadis &
Hoga's detector, catch **their** break faster or more often than their Joint detector? The detector gets no true
volatility (unlike the Extension 1 oracle) and has a threshold calibrated to the same 10% false-alarm rate.

Setup: K = 1 (market + one bank), α = β ∈ {0.90, 0.95}, n = 1000 monitoring days, ι = 10%, M = 2000 paths per
scenario. Every detector runs on **exactly the same paths** (common random numbers), so all comparisons are paired.
Headline numbers are at α = β = 0.95. α = β = 0.90 gives the same picture (§ 2.4.7), and all tables are in
`data/derived/exp12_grid_M2000_s2026_summary.csv`.

**Alarm windows.** The headline lets the e-detectors **alarm from day 1**. Their Joint detector **can only alarm from
day 250**, because its statistics need a full 250-day window; that is a limitation of their method, so we don't impose
it on ours. For a like-for-like check, § 2.4.6 also reports a **matched** version where the e-detectors may only alarm
on days 250–1000 too. The conclusions are the same.

---

### 2.1 The break being detected (the paper's Section 3.4 break)

- **Data:** each path is a DCC-GARCH-t₅ process, with a market X and a bank Y. GARCH (ω, α_G, β_G) = (0.1, 0.1, 0.7),
  DCC (a, b) = (0.1, 0.7), and correlation 0.5. The first 5001 days are burn-in. **Monitoring covers days 1–1000.**
- **The break happens at monitoring day t*:** from day t* + 1 onward, the GARCH persistence β_G (for X and Y) and the
  DCC persistence b jump from **0.7 to β_post**. The long-run variance ω/(1 − α_G − β_G) rises from 0.5 to 2.0 at
  β_post = 0.85, which doubles the long-run volatility, and volatility becomes more persistent.
- **The forecaster never notices.** VaR and CoVaR forecasts keep using the pre-break parameters, so after t* they
  understate risk. The result is more market VaR misses, more joint misses and more clustering.
- **Two families of scenarios:**
  - *Break date:* t* ∈ {0, 400, 700, 800, 850, 900, 950} with β_post = 0.85. Late breaks leave little time to detect
    before day 1000.
  - *Break size:* β_post ∈ {0.75, 0.80, 0.85} with t* = 0.
  - *Nulls:* t* = 1000 (no break) and β_post = 0.70 (no change). These measure false alarms.
- **Any alarm on or before t\*** is a false alarm, and it is counted in the rejection rate, as in the paper.

---

### 2.2 The detectors

Every e-detector sees the band Z_t ∈ {0 calm, 1 market miss with the bank within its CoVaR, 2 joint miss}. Under
correct forecasts the band probabilities are p = (β, (1−β)α, (1−β)(1−α)) = (0.95, 0.0475, 0.0025). Each detector bets
q_t, built from Z_1..Z_{t−1} only, and runs the Shiryaev–Roberts recursion
M_t = (1 + M_{t−1})·q_t(Z_t)/p(Z_t). It alarms when M_t ≥ γ.

| detector | bet q_t | paper analogue |
|---|---|---|
| **theirs (Joint)** | none: rolling 250-day UC + Gini, thresholds from Algorithm 1; alarms from day 250 | |
| **oracle** | the *true* band probabilities from the simulation (Extension 1); γ = 10,000 | benchmark (cheats, § 2.3) |
| **rate mixture** | average of 12 SR processes, each betting on a fixed inflated miss rate (market ×1.5/2/3, joint ×1.5/2/3/5) | UC part |
| **plug-in** | recent band frequencies (EWMA, λ = 0.99) shrunk toward p (κ = 50); never bets fewer misses than p | UC + some clustering |
| **cluster** | separate frequencies for "missed yesterday" vs not (h = 1, λ = 0.99, κ = 50) | Gini part |
| **combined** | ½ rate mixture + ½ cluster | 0.5·UC + 0.5·Gini |

The plug-in and cluster settings were **tuned on separate paths** (seed 7, 500 paths, t* = 400, β_post = 0.85) and
then frozen. All candidates scored within about 7% of each other (`data/derived/exp12_tuning.csv`).

---

### 2.3 How the threshold is set

The threshold is calibrated the same way the paper calibrates its own (Algorithm 1). For K = 1, Proposition 1 makes
the null law of Z_t **exactly** iid categorical(p), so it can be simulated without any model.

1. Simulate **20,000 null paths** of 1000 days (seed 11, separate from the evaluation paths).
2. Run each detector and record each path's **largest** M_t over the days it may alarm (days 1–1000 for the
   headline; days 250–1000 for the matched version).
3. Set **γ̂ = the 90th percentile** of those maxima, so exactly 10% of null paths ever alarm. The standard error comes
   from a bootstrap over the maxima.

| detector | γ̂, day 1 (headline) | γ̂, matched | false alarms if γ = 10,000 (the guaranteed Ville/Doob bound) |
|---|---|---|---|
| rate mixture | 6,046 ± 119 | 5,543 ± 111 | 5.7% |
| plug-in | 2,831 ± 46 | 2,794 ± 45 | 1.8% |
| cluster | 2,845 ± 43 | 2,808 ± 46 | 1.9% |
| combined | 4,375 ± 87 | 4,143 ± 78 | 3.9% |

- **γ = n/ι = 10,000 is guaranteed but conservative.** M_t is a nonnegative submartingale with E[M_n] = n, so Doob's
  inequality gives P(max M_t ≥ γ) ≤ n/γ. Actual false-alarm rates are only 2–6%, so calibrating lowers the threshold
  by 1.7–3.5× and buys power.
- **Day-1 thresholds are slightly higher than matched ones,** because the same 10% budget has to cover 250 more days.
- **Out-of-sample check passed: 96/96.** On *independent* GARCH null paths (the Table 1 null with M = 5000, and the
  no-break power scenario), the calibrated detectors' false-alarm rates are 9.5–10.9%, all within 3 SE of 10%, in both
  windows.
- **The oracle can't be calibrated this way.** Under the null it bets exactly p, so M_t = t with no randomness: any
  γ > 1000 gives 0% false alarms and any γ ≤ 1000 gives 100%. Extension 1 used γ = 10,000, which is stricter than
  needed, so at that threshold the oracle is **not a strict upper bound**. For a like-for-like comparison,
  `experiments/12b_oracle_threshold.py` reruns it on the same paths at **the rate mixture's γ̂ ≈ 6,046**. Its alarm
  days at γ = 10,000 reproduce experiment 11 exactly (9/9 PASS). The tables in §§ 2.4.1b and 2.4.2b use this
  same-threshold oracle.

---

### 2.4 Results (headline: e-detectors alarm from day 1)

#### 2.4.1 Detection rate (share of paths with an alarm by day 1000)

![Rejection rates](docs/img/exp12_power.png)

α = β = 0.95. Learned detectors use γ̂.

| t* | β_post | theirs | oracle | rate | plug-in | cluster | combined |
|---|---|---|---|---|---|---|---|
| 0 | 0.85 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 400 | 0.85 | 0.994 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 700 | 0.85 | 0.893 | 0.972 | 0.964 | 0.963 | 0.956 | 0.966 |
| 800 | 0.85 | 0.632 | 0.922 | 0.829 | 0.840 | 0.826 | 0.839 |
| 850 | 0.85 | 0.441 | 0.840 | 0.678 | 0.697 | 0.668 | 0.690 |
| 900 | 0.85 | 0.266 | 0.707 | 0.447 | 0.465 | 0.432 | 0.458 |
| 950 | 0.85 | 0.141 | 0.351 | 0.189 | 0.198 | 0.186 | 0.196 |
| 0 | 0.80 | 0.898 | 0.976 | 0.978 | 0.958 | 0.958 | 0.977 |
| 0 | 0.75 | 0.380 | 0.328 | **0.522** | 0.474 | 0.474 | **0.524** |
| null: t* = 1000 | | 0.104 | 0 | 0.096 | 0.104 | 0.109 | 0.096 |
| null: β_post = 0.70 | | 0.104 | 0 | 0.096 | 0.104 | 0.109 | 0.096 |

(The two null rows are identical because they are the same no-break paths: same seed, same DGP.)

- **Significance:** wherever the detectors differ, every learned-vs-theirs difference is significant on a paired
  McNemar test (p < 10⁻⁵; p ≈ 10⁻³ at t* = 400, where nearly every path is detected). At t* = 0 with β_post = 0.85,
  every detector catches every path. At the nulls the differences are not significant (p > 0.25).
- **False alarms before the break stay lower than theirs,** even though the e-detectors may now alarm from day 1. At
  t* = 800 the share of paths with a false alarm before the break is 6.2–6.8% for the learned detectors and 8.3% for
  theirs. All of them spend the same 10% budget over the whole period, but the e-detectors spend less of it early.

#### 2.4.1b Power counting only alarms after the break

The table above uses the paper's definition: **any** alarm by day 1000 counts, even one before the break. An alarm
before t* only saw pre-break data, which looks exactly like the null, so it is luck rather than detection. Counting
only alarms after the break (α = β = 0.95):

| t* | β_post | theirs | oracle, γ = 10,000 | **oracle, same γ as rate** | rate | plug-in | cluster | combined |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.85 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 400 | 0.85 | 0.966 | 1.000 | 1.000 | 0.974 | 0.984 | 0.986 | 0.978 |
| 700 | 0.85 | 0.820 | 0.973 | 0.983 | 0.903 | 0.912 | 0.905 | 0.912 |
| 800 | 0.85 | 0.549 | 0.921 | 0.943 | 0.762 | 0.776 | 0.764 | 0.776 |
| 850 | 0.85 | 0.352 | 0.840 | 0.885 | 0.604 | 0.626 | 0.598 | 0.620 |
| 900 | 0.85 | 0.170 | 0.707 | 0.781 | 0.368 | 0.384 | 0.351 | 0.382 |
| 950 | 0.85 | 0.040 | 0.351 | 0.478 | 0.102 | 0.106 | 0.090 | 0.110 |
| 0 | 0.80 | 0.898 | 0.977 | 0.989 | 0.978 | 0.958 | 0.958 | 0.977 |
| 0 | 0.75 | 0.380 | 0.329 | 0.470 | 0.522 | 0.474 | 0.474 | 0.524 |

- **The learned detectors' lead grows under this definition** (e.g. 0.60–0.63 vs 0.35 at t* = 850; 0.10 vs 0.04 at
  t* = 950). They spend less of the false-alarm budget before the break, so they lose less when pre-break alarms are
  removed.
- **At the same threshold, the oracle beats every learned detector** for every break date. The learned detectors get
  roughly halfway from their method to the oracle.
- **The one exception is the small break from day 0** (0.47 vs 0.52). With a break at day 0 every alarm counts as
  "after the break", and part of the learned detectors' 0.52 is their 10% false-alarm budget, which the oracle never
  spends. The oracle's own threshold could be as low as γ = 1001 with no false alarms; it then catches 96% of small
  breaks.


#### 2.4.2 Detection time after the break

![Delays](docs/img/exp12_delays.png)

Delay = alarm day − t*, over paths detected after the break: median [IQR], α = β = 0.95.

| t* | β_post | theirs | oracle | rate | plug-in | cluster | combined |
|---|---|---|---|---|---|---|---|
| 0 | 0.85 | 250 [250, 258] | 149 [109, 210] | **149 [105, 215]** | 181 [131, 251] | 190 [138, 261] | 154 [110, 220] |
| 400 | 0.85 | 174 [119, 240] | 94 [59, 146] | 127 [81, 187] | 140 [93, 200] | 145 [101, 204] | 129 [84, 188] |
| 700 | 0.85 | 160 [113, 209] | 75 [47, 121] | 116 [77, 170] | 120 [80, 170] | 125 [83, 177] | 116 [77, 168] |
| 800 | 0.85 | 132 [93, 164] | 69 [44, 106] | 105 [71, 143] | 104 [71, 144] | 108 [74, 146] | 104 [69, 144] |
| 850 | 0.85 | 107 [76, 129] | 63 [41, 94] | 91 [64, 118] | 92 [64, 119] | 92 [64, 121] | 91 [64, 118] |
| 900 | 0.85 | 73 [54, 89] | 53 [37, 71] | 68 [47, 83] | 69 [50, 85] | 70 [50, 86] | 69 [49, 84] |
| 950 | 0.85 | 39 [28, 45] | 34 [26, 42] | 39 [29, 45] | 38 [28, 44] | 37 [28, 44] | 39 [29, 45] |
| 0 | 0.80 | 362 [255, 568] | 365 [265, 511] | 328 [202, 487] | 396 [259, 569] | 396 [265, 576] | 337 [214, 502] |
| 0 | 0.75 | 519 [338, 762] | 792 [645, 906] | 575 [353, 776] | 634 [432, 823] | 628 [428, 817] | 579 [372, 782] |

**Same-path comparison.** Each cell is the median of (detector − theirs) on paths both detect, in days, with a
bootstrap 95% CI. Negative means earlier.

| t* | β_post | rate | plug-in | cluster | combined | oracle |
|---|---|---|---|---|---|---|
| 0 | 0.85 | **−110 (−114, −107)** | −76 (−80, −72) | −70 (−74, −65) | −106 (−110, −102) | −111 |
| 400 | 0.85 | −35 (−38, −32) | −21 (−23, −19) | −16 (−18, −13) | −33 (−36, −30) | −61 |
| 700 | 0.85 | −33 (−36, −30) | −31 (−34, −28) | −26 (−28, −24) | −34 (−37, −31) | −69 |
| 800 | 0.85 | −30 (−33, −28) | −31 (−33, −28) | −24 (−27, −21) | −32 (−34, −29) | −57 |
| 850 | 0.85 | −23 (−26, −22) | −22 (−25, −20) | −19 (−22, −17) | −23 (−25, −20) | −43 |
| 900 | 0.85 | −15 (−18, −13) | −15 (−18, −13) | −12 (−14, −9) | −15 (−18, −13) | −27 |
| 950 | 0.85 | −2 (−6, 0) | −2 (−6, 0) | 0 (−3, 0) | −2 (−6, 0) | −5 |
| 0 | 0.80 | **−67 (−73, −61)** | −21 (−26, −18) | −19 (−24, −14) | −57 (−62, −51) | −26 |
| 0 | 0.75 | −28 (−35, −21) | −10 (−15, −7) | −9 (−14, −3) | −24 (−33, −18) | +104 |

#### 2.4.2b Delays on the same paths, so the differences add up

The two tables above use different statistics, so they don't add up:
- the first gives each detector's median over the paths *it* catches;
- the second gives the median of per-path *differences*.

Here every column is the median delay on the paths **all six detectors catch after the break** (oracle at the same
threshold as rate). "Rate sooner" is a plain subtraction: their median minus rate's median.

| t* | β_post | paths | theirs | rate | plug-in | cluster | combined | oracle | rate sooner | rate fires first |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.85 | 2000 | 250 | 149 | 181 | 190 | 154 | 136 | 101 | 94% |
| 400 | 0.85 | 1893 | 175 | 127 | 141 | 146 | 129 | 77 | 48 | 88% |
| 700 | 0.85 | 1539 | 162 | 112 | 115 | 121 | 111 | 60 | 50 | 89% |
| 800 | 0.85 | 995 | 133 | 91 | 90 | 96 | 89 | 48 | 42 | 88% |
| 850 | 0.85 | 616 | 110 | 73 | 74 | 78 | 72 | 42 | 37 | 84% |
| 900 | 0.85 | 272 | 77 | 54 | 55 | 57 | 53 | 34 | 23 | 82% |
| 950 | 0.85 | 34 | 40 | 32 | 30 | 32 | 30 | 22 | 9 | 59% |
| 0 | 0.80 | 1764 | 360 | 312 | 374 | 383 | 321 | 313 | 48 | 85% |
| 0 | 0.75 | 512 | 559 | 522 | 573 | 573 | 522 | 672 | 37 | 75% |

"Rate fires first" is the share of these paths where the rate mixture alarms strictly before their detector. The
t* = 950 row rests on only 34 paths.

**Why β_post = 0.75 looks slower in the first table but faster in the second.** The learned detectors catch many
*more* paths than theirs (0.52 vs 0.38). The extra paths are the hard, slow ones, and they pull the median up. On the
paths that both detect, the rate mixture is 28 days *earlier*.

#### 2.4.3 When each detector fires

![Detection CDF, 0.95](docs/img/exp12_detection_cdf_a0.95.png)

Each curve is the share of the 2000 paths that have alarmed by each day. The **red line is the break day t\***. The
grey dotted line is day 250, the first day **their** detector can alarm.
- **t\* = 0:** the e-detectors start firing around day 50 and have caught about 80% of paths by day 250. Their
  detector can't fire at all until day 250, then jumps. The rate mixture tracks the oracle almost exactly here.
- **Before a later break,** every calibrated detector creeps up slowly; that is the 10% false-alarm budget. The oracle
  sits at 0.
- **After the break,** the learned curves rise sooner and steeper than theirs, and the oracle is steepest.
- **At β_post = 0.75,** the oracle is the slowest because its γ = 10,000 is too strict for a small break.

(At α = β = 0.90: `docs/img/exp12_detection_cdf_a0.9.png`.)

#### 2.4.4 One path, step by step

![Example path](docs/img/exp12_example_path.png)

This is path 1728 at t* = 400 and β_post = 0.85, chosen as the path where theirs has its median detection time.
- **Top panel:** the misses. Market misses and joint misses become much more frequent after day 400.
- **Middle panel:** their two detectors divided by their thresholds. The VaR detector crosses 1 on day 575.
- **Bottom panel:** each e-detector's log10(M_t/γ̂).
  - *Before the break,* the e-detectors climb at first and then level off: M_t ≈ t is the no-evidence baseline.
  - *After the break,* every miss multiplies M_t (the jumps) and calm days shrink it (the decay).
  - *All four cross on day 505,* on a burst of misses that includes a joint miss. That is **70 days before theirs**.

#### 2.4.5 With the guaranteed threshold γ = 10,000 instead of γ̂

| t* | β_post | theirs (size 10.4%) | rate (size 5.6%) | combined (3.8%) | plug-in (1.8%) | cluster (1.8%) |
|---|---|---|---|---|---|---|
| 700 | 0.85 | 0.893 | **0.937** | 0.920 | 0.859 | 0.850 |
| 850 | 0.85 | 0.441 | **0.584** | 0.542 | 0.432 | 0.405 |
| 950 | 0.85 | 0.141 | 0.131 | 0.096 | 0.053 | 0.050 |
| 0 | 0.80 | 0.898 | **0.959** | 0.938 | 0.842 | 0.854 |
| 0 | 0.75 | 0.380 | **0.424** | 0.346 | 0.212 | 0.215 |

Even with the uncalibrated threshold and **half the false-alarm rate**, the rate mixture beats their detector except
at the latest break. That version also needs no simulation and is valid for any monitoring horizon.

#### 2.4.6 Like-for-like check: e-detectors also limited to days 250–1000

Same detectors and paths at α = β = 0.95, but alarms are only allowed from day 250 (γ̂ calibrated for that window).

| t* | β_post | theirs | rate | plug-in | cluster | combined | rate, same-path delay vs theirs |
|---|---|---|---|---|---|---|---|
| 400 | 0.85 | 0.995 | 1.000 | 1.000 | 1.000 | 1.000 | −37 days |
| 800 | 0.85 | 0.632 | 0.843 | 0.842 | 0.827 | 0.845 | −32 days |
| 850 | 0.85 | 0.441 | 0.691 | 0.699 | 0.671 | 0.696 | −25 days |
| 900 | 0.85 | 0.266 | 0.462 | 0.467 | 0.432 | 0.469 | −16 days |
| 0 | 0.80 | 0.898 | 0.979 | 0.958 | 0.958 | 0.979 | −12 days |
| 0 | 0.75 | 0.380 | 0.531 | 0.474 | 0.478 | 0.526 | −17 days |

The e-detectors still win clearly without the early start. Relative to the day-1 headline:
- **Early breaks:** detection is about 100 days slower at t* = 0 and about 55 days slower at β_post = 0.80 on the
  same paths, because of the wait until day 250.
- **Late breaks:** power is ~1pp *higher*, because the 10% budget covers fewer days.

Figures: `docs/img/exp12_power_matched.png`, `exp12_delays_matched.png`, `exp12_detection_cdf_a0.95_matched.png`,
`exp12_example_path_matched.png`.

#### 2.4.7 α = β = 0.90

The same pattern holds; detection rates by day 1000:

| t* | β_post | theirs | oracle | rate | plug-in | cluster | combined |
|---|---|---|---|---|---|---|---|
| 700 | 0.85 | 0.874 | 0.976 | 0.944 | 0.958 | 0.941 | 0.948 |
| 800 | 0.85 | 0.598 | 0.919 | 0.788 | 0.816 | 0.780 | 0.800 |
| 850 | 0.85 | 0.402 | 0.844 | 0.638 | 0.666 | 0.624 | 0.648 |
| 900 | 0.85 | 0.240 | 0.706 | 0.424 | 0.440 | 0.394 | 0.425 |
| 0 | 0.80 | 0.884 | 0.986 | 0.967 | 0.961 | 0.962 | 0.974 |
| 0 | 0.75 | 0.376 | 0.406 | 0.500 | 0.514 | 0.511 | 0.522 |
| null | | 0.094 | 0 | 0.100 | 0.104 | 0.104 | 0.099 |

#### 2.4.8 Checks

| check | result |
|---|---|
| unit tests: bets are valid distributions, use only the past, E[M_t] = t under the null | 20/20 e-detector and oracle tests PASS |
| calibrated size on independent GARCH null paths, within 3 SE of 10% (both windows) | 96/96 PASS |
| calibrated size at the two null scenarios of the power grid | PASS (max \|z\| = 1.34) |
| oracle and theirs rejection rates equal experiment 11's | PASS |
| experiment 11 reproduced (`EXTENSION.md` numbers) | PASS; its 6 "F" expectation failures are the documented small-break results |

---

### 2.5 Findings

1. **Realistic e-detectors beat the paper's detector on the paper's own break.** With no knowledge of the true
   volatility and the same 10% false-alarm rate, they detect more often:
   - 0.67–0.70 vs 0.44 at t* = 850, and 0.83–0.84 vs 0.63 at t* = 800;
   - 0.52 vs 0.38 on the small break (β_post = 0.75).

   They also detect sooner on the same paths: **~110 days sooner** for a break at day 0, **~67 days** at
   β_post = 0.80, and **23–35 days** for breaks at days 400–850.
2. **Being able to alarm from day 1 is a real advantage.** Their window statistic can't say anything until it has 250
   days of data. An e-detector accumulates evidence from the first day, and at t* = 0 the rate mixture matches the
   oracle's timing (median delay 149 days for both). Even when held to the same day-250 start (§ 2.4.6), the
   e-detectors still win clearly.
3. **They get about halfway to the oracle, once the oracle uses the same threshold** (§ 2.4.1b). After-break power at
   t* = 850 is theirs 0.35, learned 0.60–0.63, oracle 0.885. Median delays at t* = 400, on the same paths, are 175,
   127 and 77 days (§ 2.4.2b). The oracle's remaining edge includes its head start (M_t = t before the break).

   At Extension 1's γ = 10,000 the oracle scored *below* the learned detectors on the small break (0.33 vs 0.52).
   That was the threshold, not the knowledge: γ = 10,000 is stricter than needed and demands about 9.2 nats of
   evidence. At the same threshold as rate it reaches 0.47. The remaining gap to 0.52 is the learned detectors'
   false-alarm budget, which counts as "detection" when the break is at day 0.
4. **The simple rate bet is best; betting on clustering doesn't help on this break.** The ranking is rate ≈ combined
   ≈ plug-in > cluster. Plug-in is marginally best on late breaks, and rate and combined are clearly best for early
   and small breaks. Two likely reasons the cluster bet lags:
   - The paper's break mainly *raises the miss rate*, and SR already reacts to bursts because it restarts at every
     day.
   - The "missed yesterday" state happens on only about 5% of days, so its estimate is noisy and stays shrunk toward
     p.

   A fair test of clustering detection needs a break that leaves the rate unchanged, such as a static forecaster.
5. **A guaranteed version already works.** The rate mixture at the guaranteed γ = 10,000, with no simulation and
   about half the false alarms, still beats their detector at most break dates (§ 2.4.5).
6. **Likely reasons the e-detectors win:**
   - **memory beyond 250 days:** SR keeps the evidence and restarts the bet at every day, instead of looking through
     a fixed window;
   - **joint use of market and bank misses:** one three-outcome bet instead of separate tests with a Bonferroni-style
     split;
   - **no forced wait until day 250.**

### 2.6 Caveats

- **K = 1 only.** For several banks the cross-bank null isn't known exactly. Averaging per-bank e-processes keeps
  validity, but calibration would need the paper's Bonferroni-style step.
- **The tuning used the same *type* of break**, on separate paths. The mixture grid (×1.5–5) was fixed in advance.
  Results on other break types may differ.
- **Our bets are one-sided:** they only look for *too many* misses. Their UC part is two-sided and would also flag
  overly conservative forecasts.
- **One DGP and one break family.** Other break types are now in `SCENARIOS.md` (§ 4 below); a clustering-only break with a self-exciting bet, and monitoring with no end date, are in § 5 below
  ([`EXTENSION3_RESULTS.md`](EXTENSION3_RESULTS.md)).

### 2.7 Reproduce

| step | command |
|---|---|
| tests | `.venv/bin/pytest -q tests/test_edetectors.py tests/test_oracle.py` |
| inputs (cached sims, oracle) | `experiments/02_table1_size.py --M 5000`; `experiments/04_fig2_power.py --M 2000`; `power_sims.get(t, 0.85, 2000, 2026)` for t ∈ {850, 950}; `experiments/11_oracle_k1.py --grid` |
| tuning | `experiments/12a_calibrate.py --tune` (then freeze `HP` in `src/edetectors.py`) |
| calibration and size checks | `experiments/12a_calibrate.py` (about 2 min) |
| results, tables, figures for both windows | `experiments/12_learned_k1.py --jobs 3` (about 4 min) |
| oracle at the same threshold as rate (§§ 2.4.1b, 2.4.2b) | `experiments/12b_oracle_threshold.py` (about 10 min) |

Code: `src/edetectors.py` (bets, `e_sr_mix`, `learned_path`), `src/ecalibrate.py` (γ̂), `src/evaluation.py` (paired
statistics), `experiments/12a_calibrate.py`, `experiments/12_learned_k1.py`.

## 3. Model oracle and band mixture (exp 12b, 13; Paul)
Two steps from the state oracle towards a realistic detector: a model oracle that knows the post-break parameters but not the break date, and a band mixture that sees only the misses.

### 3.1 Model oracle: knows β_post, not t* (exp 12b)
A detector between theirs and the state oracle of § 1. Each day it runs a second GARCH(1,1)/DCC filter on the observed returns with the post-break parameters (β_G = β_Q = β_post; otherwise as before, started like the forecaster's filter). It bets that model's band probabilities against the issued forecasts: q_t = band_probs(VaR_t/(σ̃_X,t s), CoVaR_t/(σ̃_Y,t s), ρ̃_t), in the same joint SR recursion. Same paths as § 1 (K = 1, M = 2000).

**Why it is a genuine e-detector.** The state oracle switches from p to the true q_t at t*, so it needs the break date. The model oracle applies **one predictable rule in every world**, so E[E_t | F_{t−1}] = 1 under the null whatever β_post is assumed. Its null behaviour is random, so its threshold can be calibrated by simulation like theirs: γ_cal is the 0.9-quantile of max M_t over the window on fresh null paths (B = 5000, seed 2027).

Checks: the recomputed indicators equal the saved ones. After the break the model filter equals the true σ, ρ (median difference 0 over days t*+100..n). With β_post = 0.70 the filter is the forecaster's and |q_t − p| ≤ 2e-11, so that case is trivial and left out. Under the null the mean of E_t is 1 (|z| < 1.6), and the daily log-bet equals −KL(p‖q_t) to 3 digits. The mean of M_t matches t up to t = 50 but falls below it later (|z| up to 18): M_t is very heavy-tailed under the null, since each start date's wealth drifts down by KL ≈ 0.02 nats/day, so its sample mean is unreliable. Size, checked directly below, is fine.

#### Thresholds and size, α = β = 0.95
Size is measured on an independent null set: the saved t* = 1000 paths. α = β = 0.90 is similar.

| β_post | γ_cal matched (SE) | 10,000 / γ_cal | size, γ = 10,000 | size, calibrated matched | size, calibrated day 1 |
|---|---|---|---|---|---|
| 0.75 | 3436 (90) | 2.9 | 0.014 | 0.102 | 0.102 |
| 0.80 | 5370 (180) | 1.9 | 0.056 | 0.108 | 0.107 |
| 0.85 | 5248 (206) | 1.9 | 0.061 | 0.113 | 0.110 |

#### Power and delay, α = β = 0.95
Rejection is by day 1000, with the share detected after t* in brackets. Delay is the median over alarms after t*. "Model" is the calibrated matched version.

| t* | β_post | theirs | state oracle | model, γ = 10⁴ | model | delay: theirs | delay: state | delay: model | paired diff vs theirs (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.85 | 1.000 (1.000) | 1.000 | 1.000 | 1.000 | 250 | 250 | 250 | 0 |
| 400 | 0.85 | 0.995 (0.966) | 1.000 | 1.000 (0.987) | 1.000 (0.971) | 174 | 94 | 110 | −50 (−54, −46) |
| 700 | 0.85 | 0.893 (0.820) | 0.973 | 0.951 (0.913) | 0.969 (0.898) | 160 | 75 | 105 | −45 (−47, −41) |
| 800 | 0.85 | 0.632 (0.549) | 0.921 | 0.811 (0.771) | 0.868 (0.789) | 132 | 69 | 97 | −37 (−40, −34) |
| 850 | 0.85 | 0.441 (0.352) | 0.840 | 0.644 (0.598) | 0.742 (0.656) | 107 | 63 | 87 | −27 (−30, −24) |
| 900 | 0.85 | 0.266 (0.171) | 0.707 | 0.398 (0.346) | 0.518 (0.425) | 73 | 53 | 69 | −17 (−19, −16) |
| 950 | 0.85 | 0.141 (0.040) | 0.351 | 0.142 (0.086) | 0.225 (0.122) | 39 | 34 | 39 | −3 (−7, −1) |
| 1000 (no break) | 0.85 | 0.104 | 0 | 0.061 | 0.113 | | | | |
| 0 | 0.75 | 0.380 | 0.329 | 0.329 | 0.664 | 519 | 792 | 688 | 0 (−2, 0) |
| 0 | 0.80 | 0.898 | 0.977 | 0.977 | 0.991 | 362 | 367 | 328 | −20 (−23, −16) |

McNemar p < 0.001 against theirs in every break scenario except t* = 0, β_post = 0.85, where all detectors reject. Full tables, including the day-1 window, are in `data/derived/exp12b_grid_M2000_s2026_*.csv`, and delays are plotted in `figures/exp12b_delays.png`.

![Rejection rates: theirs vs state oracle vs model oracle](docs/img/exp12b_power.png)

#### What it pays before the break, α = β = 0.95
| t* | mean Σ_{s≤t*} log E_s (SE) | −Σ KL(p‖q_s) | median M_t* | state oracle M_t* |
|---|---|---|---|---|
| 400 | −8.8 (0.08) | −9.0 | 54 | 400 |
| 700 | −15.6 (0.11) | −15.7 | 53 | 700 |
| 850 | −19.0 (0.12) | −19.1 | 52 | 850 |
| 950 | −21.2 (0.12) | −21.4 | 55 | 950 |

#### Findings
- **No head start.** Betting as if broken costs KL(p‖q_t) ≈ 0.022 nats/day before the break. Each start date's wealth decays, and M_t* settles at about Σ_k e^{−0.022k} ≈ 1/KL ≈ 50 whatever t* is. The state oracle enters the break at M_t* = t*, i.e. log 400 to log 950 against log 50 ≈ 3.9.
- **So the state oracle's late-break advantage is mostly the head start.** The gap from the model oracle to the state oracle widens with t*: detected after the break, 0.97 vs 1.00 at t* = 400, 0.66 vs 0.84 at t* = 850, 0.43 vs 0.71 at t* = 900. Early breaks are different: at t* = 400 the model oracle (110 days) closes about 80% of the delay gap between theirs (174) and the state oracle (94).
- **At the same 10% size it still beats theirs everywhere.** Post-break detection is about doubled for late breaks (0.66 vs 0.35 at t* = 850). Paired delays are 45–50 days shorter for t* ≤ 700, shrinking to 3 days at t* = 950, where censoring dominates.
- **Doob's γ = n/ι is 1.9–2.9× too high,** giving size 1–6%. Calibration matters most for small breaks. At β_post = 0.75 the calibrated model oracle rejects 0.66, against 0.38 for theirs and 0.33 for the state oracle at γ = 10⁴. The state oracle's small-break loss in § 1 was the threshold, not the bet. At t* = 0 the two oracles coincide at γ = 10⁴, because the model filter converges to the truth in the pre-sample.
- **Calibrated size is slightly above 10% at α = β = 0.95** (0.107–0.113 on the independent set, within 3 combined SE). This is the same closest-quantile effect as their thresholds.

#### How to reproduce
| result | command |
|---|---|
| tests (alt filter, model oracle q, window max) | `.venv/bin/pytest -q tests/test_dgp.py tests/test_oracle.py tests/test_edetectors.py` |
| one scenario, checks A, G–K | `experiments/12b_model_oracle_k1.py --scenario t400_b085 --level 0.95` (about 5 min) |
| full grid, thresholds, tables, figures | `experiments/12b_model_oracle_k1.py --grid --jobs 3` (about 20 min; needs exp 11's grid caches) |

### 3.2 Band mixture over miss-rate multipliers (exp 13)
It uses only the 0/1 misses, the same information as theirs: an average of G = 23 constant-bet SR detectors on a grid of miss-rate multipliers, r_v ∈ {0.7, 1, 1.25, 1.5, 2, 3} × r_c ∈ {1, 1.5, 2, 3} without (1, 1) (`src/edetectors.py`: `band_q`, `band_grid`, `e_sr_mixture`). The thresholds come from i.i.d. null bands (B = 20,000, seed 2027).

Results for t* = 400, β_post = 0.85, α = β = 0.95 (`data/derived/exp13_t400_b085_a0.95_*.csv`). Checks Cov, H, J and Bound all PASS. The calibrated γ is ≈ 3850, and the default γ = 10⁴ gives size ≈ 3%.

| detector | median delay | rejection |
|---|---|---|
| theirs | 174 | 0.995 |
| mixture, γ = 10⁴ | 156 | 0.998 |
| mixture, calibrated | 126 | 1.000 |
| grid oracle g* = (2, 2), calibrated | 120 | 1.000 |
| model oracle (exp 12b), calibrated | 110 | 1.000 |
| state oracle (exp 11) | 94 | 1.000 |

Learning cost: the median gap log M^(g*) − log M_mix at the alarm is 0.66, against the bound log G = 3.14.

Only this one scenario has been run; the grid (`--grid`) and a write-up of the full results are open. `e_sr_mixture` is the same detector as `e_sr_mix` with uniform weights (test `test_e_sr_mixture_equals_e_sr_mix_uniform`); it also returns the per-bet paths.

| step | command |
|---|---|
| one scenario, checks Cov, H, J, Bound | `experiments/13_band_mixture_k1.py --scenario t400_b085 --level 0.95` (needs exp 11's cache and exp 12b's summary) |


## 4. Break scenarios (exp 14–17)
Which failures can any detector see? A catalogue of breaks, each calibrated and given an evidence budget (expected log-growth of a betting detector, nats per 1,000 days; an alarm needs about 8.7) with a verdict from *too difficult* to *comfortable*. Full tables, stories and commands are in [SCENARIOS.md](SCENARIOS.md).

![The paper's break (rate failure) vs the exp 14 timing break on the same shocks](docs/img/exp14_vs_original.png)

- Rate (UC) failures become detectable once moderate: sector misses about 1.5× nominal (understated risk) or bank losses on stress days about 1.75× larger (spillover).
- Timing (IID) failures with the miss rate held at nominal are mostly too difficult; only strong, long calm/turbulent regimes are feasible.
- Dependence-only breaks (correlation contagion) are provably too difficult for K = 1: the joint-miss rate can rise at most about 1.65×.
- A Gaussian risk model in a fat-tailed market looks conservative on its own VaR while joint crashes are underestimated, and is too difficult to detect.

## 5. Self-exciting bet and monitoring with no end date (Sahil)

Full write-up: [`EXTENSION3_RESULTS.md`](EXTENSION3_RESULTS.md), where these are called Extensions 3 and 4. The scripts reuse
experiment numbers 12b–15, so cite them by file name: `experiments/13_cluster_break.py`, `14_no_end_date.py`,
`15_garch_no_end_date.py`. Code: `src/edetectors.py` (`selfexcite_q`, `selfmix`, `allmix`), `src/zbreaks.py`,
`src/forever.py`.

### 5.1 A clustering bet that learns from the past (`13_cluster_break.py`)
- **Self-exciting plug-in (`selfexcite_q`).** P(miss today) = logistic(a + b × recent miss share). (a, b) are
  refitted each day by recursive logistic regression on past days only, starting at the null.
- **No tuning.** Six settings of memory δ and forgetting λ are averaged (`selfmix`). The robust detector `allmix` puts
  ½ on the 12 fixed rate bets and ½ on the 6 plug-ins.
- **Clustering-only break** (average miss rate stays 5%): the self-exciting mix wins clearly. It reaches 67% vs 35%
  for theirs with 40% bursts at t* = 800, and fires first on 89–97% of paths. The old `cluster` bet is the worst
  detector there.
- **Paper's GARCH break:** the self-exciting mix is weaker than the rate bets (44% vs 60% at t* = 850) because chasing
  clusters forces a higher threshold. `allmix` stays within 1–5 points of the best.
- **`allmix` beats their method in all 18 fixed-horizon scenarios** of the two experiments.

### 5.2 Monitoring with no end date (`14_no_end_date.py`, `15_garch_no_end_date.py`)
- **Yardstick:** the average run length to a false alarm, ARL₀ = 10,000 days for every detector.
  - **Ours:** e-detectors are guaranteed ARL₀ ≥ γ by optional stopping. The calibrated γ is ≈ 6,900–7,600.
  - **Theirs:** their method needs its thresholds rescaled by simulation (s = 1.031). Their 1,000-day thresholds kept
    as they are give ARL₀ ≈ 7,750.
- **The edge grows for small breaks:** the rate mixture is 28% faster at the paper's size and 33–41% faster for
  small and tiny breaks. Their 250-day window caps the evidence; SR does not.
- **`allmix` beats their method in all 10 scenarios** (11–40% faster).
- **Break timing:** delays are the same for breaks at day 500 and day 5,000.
- **Checked on the full GARCH model** (`15_garch_no_end_date.py`; `EXTENSION3_RESULTS.md` § 4.5): GARCH breaks keep
  their size for 30,000 days, their misses are slightly *less* clustered than iid, and the iid calibration gives
  ARL₀ ≈ 10,000 on no-break GARCH paths (all within 1 SE).

## 6. Benchmark, ablation and several banks (exp 18–22; detector set frozen 2026-12-01)

- **Scenarios** (exp 18): every screened break has cached path sets; measured detection for every detector is in
  `SCENARIOS.md` (Status). The screen's 8.7-nat "too difficult" cut-off was wrong for SR detectors (see the
  correction there).
- **Benchmark** (exp 19, `experiments/19_benchmark.py`, report tables `experiments/19b_scenario_map.py`): theirs (and
  their UC-only / Gini-only variants) vs every e-detector on 642 path sets, at the calibrated γ̂ and the guaranteed
  γ = n/ι; reproduces the Extension 2 / 3 tables exactly.
- **Ablation** (exp 20): betting statistic, restarts, memory, start day and pooling, one at a time.
- **Several banks** (exp 21): K = 5; per-bank max / average rules and their structure (one sector bettor + one joint
  bettor per bank) with their Algorithm 1 threshold rule.
- **Report figures** (exp 22): `docs/img/report/`.

**Frozen detector set (2026-12-01).** Rate mixture = the 23-bet band grid (`rate23`, fixed in exp 13, never tuned);
self-exciting (`selfmix`); rate + self-exciting (`allmix23`); separate bettors (sector ×1.5/2/3 and joint
×1.5/2/3/5, alarm when either crosses; `19_benchmark.sep_days`); combined (`all3`): ⅓ rate23 + ⅓ separate bets + ⅓
self-exciting, as one mixture. The combined detector's equal weights were fixed when it was defined and never
tuned; its three ingredients were chosen after seeing which specialist wins where (exp 19). Tests run after the
freeze, with these definitions unchanged: estimated parameters (exp 23), a new-seed check, and no end date.

