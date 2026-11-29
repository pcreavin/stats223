# Exp 17: forecaster (model-side) breaks — catalogue note for SCENARIOS.md

*To merge into SCENARIOS.md: the Status rows below replace the "understated forecasts, Gaussian tails" part of the
"New normal, understated forecasts, Gaussian tails" row (the "new normal" is a market change and is not covered
here), and the section goes after Exp 15b.*

## Status rows
| scenario | type | story | path sets | verdict |
|---|---|---|---|---|
| Understated risk, VaR and CoVaR × u (exp 17) | UC, both bands | the bank's model understates risk (short estimation window, optimistic calibration) | screen only | feasible at u ≤ 0.8, comfortable at u = 0.7 (both levels) |
| Understated VaR only, × u (exp 17) | UC, mainly sector | the sector VaR model understates risk; the CoVaR model is right | screen only | same as above, within 0.7 nats |
| Ignores the systemic link, ρ̂ shrunk to 0 (exp 17) | UC, joint only | the bank models its own risk, not how it moves with the system | screen only | feasible at 0.90 (ρ̂ = 0 only), too difficult at 0.95 |
| Thin tails, bank assumes t₇ / t₁₀ / Gaussian (exp 17) | UC, mixed directions | Gaussian / RiskMetrics models in a fat-tailed market | screen only | **too difficult** (≤ 3.6 nats) |

## Exp 17: forecaster breaks (market unchanged)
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

**Level 0.90**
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

**Level 0.95**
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
