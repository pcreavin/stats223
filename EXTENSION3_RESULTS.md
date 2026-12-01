# Extensions 3 and 4: betting on clustering, and monitoring with no end date

This file continues [`EXTENSION2_RESULTS.md`](EXTENSION2_RESULTS.md). Extension 2 showed that e-detectors that only see
the daily miss record beat Dimitriadis & Hoga's Joint detector on the paper's own break. Two questions were left open:

1. **Clustering (Extension 3).** Our earlier clustering bet never helped. Can a bet that *learns from the past* exploit
   misses that bunch together, and does it matter which break we face?
2. **No end date (Extension 4).** The comparison so far stopped at day 1,000. A supervisor monitors forever. Do
   e-detectors keep their edge when there is no horizon, which is the setting their theory is built for?

Setup throughout: K = 1 (market + one bank), α = β = 0.95, so under correct forecasts the daily band Z_t (0 normal,
1 sector miss, 2 joint miss) is iid with p = (95%, 4.75%, 0.25%).

## Summary

- **A new learned bet, the self-exciting plug-in,** bets more on a miss right after recent misses. It is a logistic
  regression of "miss today" on "share of misses in the last week", refitted every day on past days only. Its settings
  are not tuned: six versions are averaged (`selfmix`).
- **On a clustering-only break,** where misses stay at exactly 5% on average but come in bursts, it is by far the best
  detector. With strong bursts it catches 67% of late breaks vs 35% for their method, and fires first on ~95% of paths.
  The old cluster bet is the *worst* detector there.
- **On the paper's GARCH break,** where the miss rate goes up, it is weaker than the rate bets (44% vs 60% at
  t* = 850), because chasing clusters needs a higher threshold.
- **Mixing the two, "rate + self-exciting" (`allmix`),** is the robust choice. It beats their method in **all 18
  fixed-horizon scenarios** (catching at least as many breaks, and catching them sooner) and in **all 10 no-end-date
  scenarios**. It costs only 1–5 points vs the best specialist on rate breaks, and gains 15–20 points over the rate
  mixture on clustering.
- **With no end date,** all detectors are matched on the average time to a false alarm (ARL₀ = 10,000 days, about one
  per 40 years). The e-detectors' advantage grows for **small** breaks: the rate mixture is 28% faster than their method
  at the paper's break size and 33–41% faster for small and tiny breaks, because a 250-day window caps the evidence and SR does
  not. For e-detectors, γ = 10,000 *guarantees* ARL₀ ≥ 10,000 with no simulation; their method needs re-simulation for
  every horizon.
- **On the paper's full GARCH model** (experiment 15, § 4.5), the no-end-date results hold. The breaks keep their
  size, the iid calibration gives ARL₀ ≈ 10,000, and the rate mixture is 25–45% faster than their method.

---

## 1. A bet that learns from the past: the self-exciting plug-in

### 1.1 Why the old cluster bet failed
`duration_q` (Extension 2) keeps two separate tallies, "the day after a miss" and "other days". Days after a miss are
only about 5% of days, so that tally barely gets data. With shrinkage κ = 50 its bet stays close to p, and it never
helped.

### 1.2 The method (`selfexcite_q` in `src/edetectors.py`)
Each day t, using only Z₁..Z_{t−1}:

1. **Recent-miss score.** x_t is the share of recent days with a miss (an EWMA with decay δ, started at 5%). Its
   relative excess is f_t = (x_t − 5%)/5%.
2. **Miss probability.** π_t = logistic(a_t + b_t f_t).
   - a is the baseline level; b is the clustering strength (b ≥ 0).
   - (a, b) are fitted by recursive logistic regression: one Newton step per day, forgetting factor λ.
   - A prior worth κ = 50 days sits at the null (a = logit 5%, b = 0), so day 1 bets exactly p.
   - π is clipped to [1.25%, 50%].
3. **Joint share.** r_t is a shrunk EWMA of "joint" among past misses, starting at 5%.
4. **The bet.** q_t = (1 − π_t, π_t(1 − r_t), π_t r_t), used in the usual Shiryaev–Roberts wealth
   M_t = (1 + M_{t−1}) q_t(Z_t)/p(Z_t).

**Why this works where `duration_q` didn't.** There are only two parameters, and *every* day updates both. On
clustered data it learns to bet a miss 22–32% of the time right after a miss and about 4–5% otherwise (truth ≈ 24% and
3%). On iid data b stays near 0.

**It is two-sided.** On calm days it may bet *fewer* misses than p, which is where it gains when the average rate is
unchanged.

**Validity.** q_t is predictable, so under correct forecasts each daily bet is fair and E[M_t] = t (tested).

### 1.3 Hyperparameters: a mixture of plug-ins, not tuning
We do not pick one setting. Six plug-ins run side by side, each with its own SR wealth, and the wealth is averaged.
This is the same construction as the rate mixture, with learners in place of fixed guesses. An average of SR
processes still has mean t under the null.

| setting | meaning | values (fixed in advance) |
|---|---|---|
| δ | how long "recently" is | 0.7 (~2-day half-life), 0.9 (~1 week), 0.97 (~3 weeks) |
| λ | how fast old evidence is forgotten (adaptation after a break) | 0.99 (~3 months), 0.995 (~6 months) |
| κ | prior weight at "the model is fine" | 50 days |

**Detectors:**
- **`selfmix`:** the 6 plug-ins, averaged equally;
- **`allmix` = rate + self-exciting:** ½ on the 12 fixed rate bets of the rate mixture + ½ on the 6 plug-ins.

Neither half is tuned. The 6 single plug-ins are reported only as a sensitivity check.

### 1.4 Calibration (same method as Extension 2)
γ̂ is the 90th percentile of max_t M_t over 20,000 iid null paths of 1,000 days (seed 11), alarming from day 1:

| detector | γ̂ | false alarms if γ = 10,000 |
|---|---|---|
| rate mixture (Extension 2) | 6,046 ± 119 | 5.7% |
| plug-in (Extension 2) | 2,831 ± 46 | 1.8% |
| **self-exciting mix** | 4,185 ± 69 | 3.6% |
| **rate + self-exciting** | 4,953 ± 99 | 4.6% |
| single plug-ins (δ, λ) | 3,587 – 4,864 | 2.9 – 4.4% |

**Checks:**
- The four Extension 2 thresholds are reproduced exactly (PASS).
- 144/144 out-of-sample size checks pass on independent GARCH null paths: every calibrated detector is within 3 SE of
  10% false alarms.

---

## 2. Experiment 13: a clustering-only break

### 2.1 How the break is made (no GARCH here)
Every detector, theirs included, only ever sees Z_t. Under correct forecasts, Proposition 1 makes Z_t iid p *whatever
the GARCH returns do*. So **we simulate Z_t directly** (`src/zbreaks.clustered_Z`):
- **Before t\*:** iid p. This is exactly what GARCH + correct forecasts produce, so all thresholds are valid.
- **After t\*:** a hidden calm/turbulent "mood" that the detectors never see. Misses are likelier in turbulent spells.

| | calm | turbulent |
|---|---|---|
| share of days | 90% | 10% |
| typical spell | ~180 days | 20 days |
| chance of a miss | set so the average is 5% (2.8% when turbulent = 25%) | **15%, 25% or 40%** |
| joint share of misses | 5% | 5% |

**What the break does and doesn't change.**
- Over a year the forecaster misses exactly 5% of days (0.25% joint), as it claims. Only the **timing** is wrong.
- This is the classic failure of historical-simulation VaR: right on average, too slow in turbulent weeks.
- **Check:** P(miss | miss yesterday) is 13.2% in simulation vs 13.3% from theory, against 5% normally. The
  post-break miss rate is 4.9–5.0% in all 9 scenarios (PASS).
- **Why not GARCH here?** Every GARCH break we tried also raises the miss rate, so it cannot isolate clustering.
- **Realism caveat:** the GARCH version of this break (historical-simulation forecaster on GARCH data) is future
  work.

**Grid:** t* ∈ {0, 400, 800} × burst strength ∈ {15%, 25%, 40%}, plus a no-break row. M = 2,000 paths. Every
scenario uses the same seed, so pre-break days are identical (common random numbers).

### 2.2 Results

![Clustering-only break](docs/img/exp13_power.png)

**Power, counting only alarms after the break.** The paper's "any alarm by day 1,000" version is in
`data/derived/exp13_M2000_s2026_summary.csv`; it adds the same ~2–8% of pre-break false alarms to every detector.

| bursts | t* | theirs | rate mixture | plug-in | old cluster | **self-exciting** | **rate + self-exc.** |
|---|---|---|---|---|---|---|---|
| 15% | 0 | 31% | 39% | 33% | 30% | **45%** | 43% |
| 15% | 400 | 21% | 27% | 25% | 23% | **32%** | 29% |
| 15% | 800 | 6.5% | 9.9% | 10.4% | 9.2% | **10.7%** | 10.4% |
| 25% | 0 | 67% | 72% | 62% | 60% | **92%** | 88% |
| 25% | 400 | 48% | 53% | 47% | 43% | **76%** | 69% |
| 25% | 800 | 16% | 21% | 20% | 16% | **30%** | 27% |
| 40% | 0 | 96% | 89% | 80% | 85% | **100%** | **100%** |
| 40% | 400 | 84% | 72% | 64% | 67% | **98%** | 97% |
| 40% | 800 | 35% | 35% | 30% | 28% | **67%** | 55% |
| no break (false alarms) | | 10.2% | 9.9% | 9.9% | 10.4% | 9.6% | 9.5% |

**Median days from break to alarm**, on paths every detector catches after the break, so the differences add up:

| bursts | t* | theirs | rate | **self-exc.** | **rate + self-exc.** | self-exc. fires before theirs |
|---|---|---|---|---|---|---|
| 25% | 0 | 407 | 340 | **303** | 311 | 93% |
| 25% | 400 | 254 | 220 | **195** | 210 | 89% |
| 40% | 0 | 298 | 258 | **175** | 195 | 97% |
| 40% | 400 | 193 | 176 | **126** | 144 | 95% |
| 40% | 800 | 94 | 80 | **68** | 73 | 97% |

**Findings:**
- **The self-exciting bet does what it was built for.** With bursts of 25% or more it fires first on 89–97% of paths
  and roughly doubles their power for late breaks.
- **The old cluster bet is the worst detector here.** This confirms the diagnosis in § 1.1.
- **The rate mixture is not useless on clustering.** SR starts a fresh bettor every day, so bettors that start at a
  burst profit while it lasts. With strong bursts, though, their Gini statistic overtakes it (84% vs 72%), while the
  self-exciting bet beats both.
- **No tuning was needed.** The six single plug-ins are within ~4 points of each other, and the mixture sits at or
  near the best one:
  - 25% bursts, t* = 0: singles 89–93%, mixture 92%;
  - 40% bursts, t* = 800: singles 62–67%, mixture 67%.
- **Weak bursts (15%) are hard for everyone,** at 31–45% power.

---

## 3. The same detectors on the paper's GARCH break

This is Exp 12 rerun with the new detectors, on the same 2,000 saved GARCH paths per scenario. Power counts alarms after
the break. The paper's any-alarm version adds the pre-break false alarms (2–10%) to every column alike; see
`EXTENSION2_RESULTS.md` § 4.1b for both.

| t* | β_post | theirs | rate | plug-in | self-exc. | **rate + self-exc.** |
|---|---|---|---|---|---|---|
| 0 | 0.85 | 100% | 100% | 100% | 100% | 100% |
| 400 | 0.85 | 96.6% | 97.4% | 98.4% | 97.4% | 97.8% |
| 700 | 0.85 | 82% | 90% | 91% | 84% | 90% |
| 800 | 0.85 | 55% | 76% | 78% | 62% | 74% |
| 850 | 0.85 | 35% | 60% | 63% | 44% | 57% |
| 900 | 0.85 | 17% | 37% | 38% | 25% | 34% |
| 950 | 0.85 | 4.0% | 10.2% | 10.6% | 7.2% | 9.2% |
| 0 | 0.80 | 90% | 98% | 96% | 92% | 97% |
| 0 | 0.75 | 38% | 52% | 47% | 31% | 47% |
| no break | | 10.4% | 9.6% | 10.4% | 9.2% | 8.9% |

**Median delay on paths all seven Exp 12 detectors catch after the break:**

| t* | β_post | theirs | rate | plug-in | self-exc. | rate + self-exc. |
|---|---|---|---|---|---|---|
| 0 | 0.85 | 250 | 149 | 181 | 196 | 158 |
| 400 | 0.85 | 175 | 127 | 141 | 174 | 137 |
| 850 | 0.85 | 107 | 71 | 73 | 95 | 76 |
| 0 | 0.80 | 358 | 311 | 372 | 416 | 332 |
| 0 | 0.75 | 542 | 493 | 543 | 604 | 530 |

**The trade-off.** On a pure rate increase the self-exciting bet is clearly weaker, and on the small break it is
even below their method (31% vs 38%).
- **Why:** under a correct model misses still clump by chance, and a bettor that bets big after any miss profits from
  those chance clumps. Its no-break wealth is therefore jumpier, so its threshold must be higher (4,185 vs 2,831 for
  the plug-in).
- On a rate break there is no real clustering to pay that back. **Rate + self-exciting** keeps most of the rate bet's
  power (within 1–5 points) because half its money is on the rate bets.

---

## 4. Experiment 14: monitoring with no end date

### 4.1 The yardstick: average run length
With no horizon, any detector eventually false-alarms, so "≤ 10% false alarms by day 1,000" no longer makes sense. The
classical criterion (Lorden, Pollak) is **ARL₀**: the expected number of days to a false alarm when nothing is wrong.

- **Matched target.** All detectors are set to **ARL₀ = 10,000 days**, about one false alarm per 40 years. This matches
  the earlier 10% per 1,000 days.
- **Guarantee for e-detectors.** For e-Shiryaev–Roberts, M_t − t is a martingale under the null, so optional stopping
  gives **ARL₀ ≥ γ**. Setting γ = 10,000 is guaranteed with **no simulation**, for any horizon.
- **Their method** has no such guarantee. Its thresholds are simulated for exactly 1,000 days, so we rescale both of
  them by one factor s, found by simulation.
- **Breaks happen late as well as early,** at day 500 or day 5,000. Each path runs until its first alarm, up to 30,000
  days after the break.

**Implementation.** Long paths are run in time blocks, with each detector's state carried between blocks
(`src/forever.py`). Tests confirm the block-wise runs equal the full runs exactly, including their method's alarm days.

### 4.2 Calibration (2,000 null paths of up to 80,000 days, seed 21)

| detector | threshold for ARL₀ = 10,000 | ARL₀ on 2,000 fresh null paths (seed 22) |
|---|---|---|
| theirs (rescaled) | s = 1.031 ± 0.002 | 9,677 ± 208 |
| rate mixture | γ = 7,611 ± 159 | 9,692 ± 213 |
| self-exciting mix | γ = 6,859 ± 146 | 9,408 ± 197 |
| rate + self-exciting | γ = 7,304 ± 146 | 9,850 ± 206 |

**Checks:**
- All four fresh-path ARL₀ values are within 3 SE of 10,000, using the SE of a difference of two independent
  estimates (PASS).
- Censoring is 0% at the calibrated thresholds.

**At the guaranteed γ = 10,000, with no simulation,** the e-detectors' ARL₀ is 12,958 (rate), 14,357 (self-exc.) and
13,743 (rate + self-exc.), all ≥ 10,000 (PASS).

**Their 1,000-day thresholds kept as they are (s = 1)** give ARL₀ ≈ 7,750. Their method survives long monitoring
reasonably well: it needed only a 3% rescale. The difference is that it needs a fresh simulation every time the setup
changes.

![False alarms over 20 years](docs/img/exp14_false_alarms.png)

At the same ARL₀ every detector false-alarms at the same pace, about 85–90% of no-break paths by day 20,000. That is
what "one per 40 years" means in practice.

### 4.3 Breaks
These are simulated on Z_t, as in § 2. Before t* every day is an iid null draw. After t*:

| break | sector / joint miss rate after t* | origin |
|---|---|---|
| paper's size | ×2.22 / ×4.07 | measured post-break rates of the β_post = 0.85 GARCH break |
| medium | ×1.65 / ×2.31 | measured for β_post = 0.80 |
| small | ×1.27 / ×1.47 | measured for β_post = 0.75 |
| tiny | ×1.15 / ×1.25 | below anything in the paper |
| clustering | 25% bursts, average still 5% | § 2 (long-horizon version) |

t* ∈ {500, 5,000}; M = 1,000 paths. The same seed is used everywhere, so pre-break days are identical.

### 4.4 Results

![Delay vs break size](docs/img/exp14_delay.png)

**Median days from break to alarm, all at ARL₀ = 10,000.** Paths with a false alarm before t* are excluded; undetected
paths count as never.

| break | t* | theirs | rate | self-exc. | **rate + self-exc.** |
|---|---|---|---|---|---|
| paper's size | 500 | 168 | **121** | 174 | 132 |
| paper's size | 5,000 | 171 | **121** | 161 | 129 |
| medium | 500 | 358 | **279** | 433 | 319 |
| medium | 5,000 | 382 | **284** | 413 | 313 |
| small | 500 | 1,502 | **923** | 1,779 | 1,154 |
| small | 5,000 | 1,645 | **963** | 1,657 | 1,094 |
| tiny | 500 | 2,934 | **1,875** | 3,984 | 2,324 |
| tiny | 5,000 | 3,101 | **2,077** | 3,511 | 2,237 |
| clustering | 500 | 623 | 538 | **367** | 411 |
| clustering | 5,000 | 623 | 529 | **348** | 371 |

**Share of paths (caught by all) where the detector fires before theirs:**

| break | rate | self-exc. | rate + self-exc. |
|---|---|---|---|
| paper's size | 86–88% | 43–51% | 79–83% |
| small | 82% | 43–50% | 74–76% |
| tiny | 74–75% | 37–39% | 64–65% |
| clustering | 76–78% | 91% | 89–90% |

**With the guarantee only** (e-detectors at γ = 10,000, no simulation, ARL₀ ≈ 13,000–14,400), compared with their
method at its own 1,000-day thresholds (ARL₀ ≈ 7,750, i.e. *more* false alarms), t* = 500:

| break | theirs (s = 1) | rate | rate + self-exc. |
|---|---|---|---|
| paper's size | 160 | **129** | 141 |
| small | 1,271 | **1,088** | 1,328 |
| tiny | 2,457 | 2,285 | 2,832 |
| clustering | 576 | 557 | **444** |

**Findings:**
- **The e-detectors' edge grows as the break gets smaller.** Rate mixture vs theirs: −28% to −29% at the paper's size, −22% to
  −26% for medium, **−33% to −41% for small and tiny**. Their window only ever sees 250 days. SR keeps every day of
  evidence, which matters most when each day carries little signal.
- **Rate + self-exciting beats their method in all 10 scenarios** (11–40% faster). The specialists behave as before:
  rate is best on rate breaks, self-exciting on clustering.
- **When the break happens doesn't matter.** Delays at t* = 5,000 match t* = 500 for every detector. All four are
  stationary procedures, so this is not a differentiator, but it confirms the setup.
- **Nothing is missed forever:** at most 0.3% of paths are undetected 30,000 days after the break.
- **The guarantee is cheap.** With only γ = 10,000 and no simulation, and fewer false alarms than their uncalibrated
  method, the rate mixture is still faster on every rate break except the tiny break at t* = 5,000 (2,426 vs 2,397
  days). Rate + self-exciting is faster at the paper's size and on clustering, but similar or slower on the medium,
  small and tiny breaks.

### 4.5 Check on the full GARCH model (experiment 15)

Experiment 14 simulated the miss record Z_t directly. Here Z_t comes from the paper's full pipeline instead:
- DCC-GARCH-t returns;
- VaR/CoVaR forecasts from the pre-break parameters;
- the break `break_in_X = True` with β_post = 0.85, 0.80 and 0.75, the three GARCH breaks whose measured miss rates
  defined experiment 14's paper, medium and small rate breaks;
- t* ∈ {500, 5000}, M = 1,000 paths, each run up to t* + 30,000 days.

The thresholds are experiment 14's, calibrated on iid null paths. Nothing is re-tuned.

**The miss record after a GARCH break looks like the shortcut.**

| break | sector rate after (shortcut) | joint rate after (shortcut) | P(miss \| miss yesterday) / P(miss) |
|---|---|---|---|
| paper's size (β = 0.85) | ×2.19–2.24 (×2.22) | ×4.03–4.09 (×4.07) | 0.86–0.88 |
| medium (β = 0.80) | ×1.63–1.65 (×1.65) | ×2.28–2.37 (×2.31) | 0.88–0.93 |
| small (β = 0.75) | ×1.26–1.28 (×1.27) | ×1.43–1.54 (×1.47) | 0.93–0.95 |

- **The break keeps its size.** Rates in the windows 1–250, 251–1,000, 1,001–5,000 and 5,001–30,000 days after
  the break agree to within noise. The paper's forecaster keeps the pre-break parameters and never re-estimates, so it
  never adapts to the break.
- **Misses are slightly *less* clustered than iid after a break.** A large loss raises the next day's forecast, which
  makes a second miss less likely. Before the break, and on no-break paths, the ratio is 1.00.

**Median days from break to alarm, all at ARL₀ = 10,000: GARCH (shortcut from § 4.4 in brackets).**

| break | t* | theirs | rate | self-exc. | rate + self-exc. |
|---|---|---|---|---|---|
| paper's size | 500 | 174 (168) | **128** (121) | 184 (174) | 139 (132) |
| paper's size | 5,000 | 179 (171) | **134** (121) | 170 (161) | 140 (129) |
| medium | 500 | 397 (358) | **288** (279) | 449 (433) | 336 (319) |
| medium | 5,000 | 396 (382) | **287** (284) | 419 (413) | 324 (313) |
| small | 500 | 1,613 (1,502) | **882** (923) | 1,873 (1,779) | 1,111 (1,154) |
| small | 5,000 | 1,483 (1,645) | **877** (963) | 1,861 (1,657) | 1,153 (1,094) |

- **The conclusions carry over.**
  - The rate mixture is 25–26% faster than their method at the paper's size, 27–28% for medium breaks and 41–45% for
    small breaks; the shortcut gave 28–29%, 22–26% and 39–41%.
  - On paths every detector catches, it fires before theirs on 80–90% of them.
  - Rate + self-exciting beats their method in all 6 scenarios.
- **Absolute delays are a few percent longer** on GARCH for every detector at the paper's size. The comparison between
  detectors is unchanged.
- **The self-exciting bet alone is roughly level with theirs.** That is expected, since GARCH-break misses do not
  cluster.
- **Checks (all PASS):**
  - Pre-break miss rates equal the null (|z| ≤ 1.6).
  - On 2,000 no-break GARCH paths of 80,000 days, misses are unclustered (ratio 1.002).
  - The ARL₀ of every detector is within 1 SE of 10,000 (theirs 9,979, rate 9,786, self-exciting 9,687, rate +
    self-exciting 9,906; SE ≈ 215). The iid calibration therefore carries over to the full model.
- **Correlation clipping:** over these long paths the filtered correlation exceeded the CoVaR table's range
  (|ρ| ≤ 0.9995) on 1 day out of about 360 million. That day is clipped to the table's edge.

---

## 5. Final result (Extensions 2–4)

Using **the same information as the paper's method** (only the daily miss record) and the **same false-alarm
budget**:

| setting | best specialist | robust choice: rate + self-exciting vs theirs |
|---|---|---|
| paper's GARCH break, 1,000 days | rate bets: 60% vs 35% power at t* = 850 | 57% vs 35%; 76 vs 107 days |
| clustering-only break, 1,000 days | self-exciting: 67% vs 35% (40% bursts, t* = 800) | 55% vs 35%; fires first on 89–97% of paths (bursts ≥ 25%) |
| no end date, rate breaks | rate: 22–41% faster | 11–33% faster |
| no end date, clustering | self-exciting: 41–44% faster | 34–40% faster |

**In one sentence:** a betting detector that mixes "misses became more common" with "misses follow misses" catches
more breaks, and catches them sooner, than the paper's method. That holds whether the model fails by under-forecasting
risk or by reacting too slowly to turbulence, over a fixed horizon or with no end date. On top of that, its false-alarm
control can be guaranteed without simulation.

## 6. Caveats

- **Simulation only, K = 1.** Real-data monitoring (the paper's application) and several banks (K = 5) are not done
  yet.
- **Simulated misses, not GARCH, for the clustering break.** The no-end-date rate breaks were checked on the full GARCH
  model (§ 4.5), and they agree. The clustering break has no GARCH counterpart yet. A historical-simulation forecaster
  on GARCH data would be the realistic source of clustered misses.
- **The paper's forecaster never re-estimates.** A forecaster that refits on a rolling window would partly adapt to a
  break, so the miss rate would drift back toward 5%. That would shrink the advantage of keeping all evidence.
- **Our bets are one-sided on the rate** (the rate mixture only bets on *more* misses). A forecaster that becomes too
  conservative would not be flagged.
- **The oracle uses the old threshold.** The Extension 2 oracle comparison now also runs at the rate mixture's
  threshold (`experiments/12b_oracle_threshold.py`, `EXTENSION2_RESULTS.md` § 3). There is no oracle for Extensions 3–4.

## 7. Reproduce

| step | command | time |
|---|---|---|
| tests (82) | `.venv/bin/pytest -q` | ~2 min |
| calibration (all learned detectors + single plug-ins), size and regression checks | `.venv/bin/python experiments/12a_calibrate.py` | ~2 min |
| paper's break with the new detectors (only missing detectors are computed) | `.venv/bin/python experiments/12_learned_k1.py --jobs 3` | ~5 min |
| oracle at the same threshold | `.venv/bin/python experiments/12b_oracle_threshold.py` | ~10 min |
| clustering-only break | `.venv/bin/python experiments/13_cluster_break.py` (`--M 200` smoke test) | ~1 min |
| no end date | `.venv/bin/python experiments/14_no_end_date.py` (`--M 100 --B 200` smoke test) | ~15 min |
| no end date on the full GARCH model (needs experiment 14's outputs) | `.venv/bin/python experiments/15_garch_no_end_date.py` (`--M 100 --B 200` smoke test) | ~7 min |

**Code:**
- `src/edetectors.py`: `selfexcite_q`, `SELF_GRID`, `selfmix`/`allmix` in `learned_path`, and block-wise state;
- `src/zbreaks.py`: clustering and rate breaks on Z_t;
- `src/forever.py`: block-wise runs and ARL calibration;
- `src/evaluation.py`: `common_delays`;
- `src/ecalibrate.py`: the cache key now includes detector names and the plug-in grid.

**Outputs:**
- `data/derived/exp13_*`, `data/derived/exp14_*`, `data/derived/forever/`, `data/derived/exp15/`;
- figures in `docs/img/exp13_power.png`, `exp14_delay.png`, `exp14_false_alarms.png`.
