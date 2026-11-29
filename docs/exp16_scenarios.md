# Experiment 16 scenarios (for SCENARIOS.md)

All scenarios: K = 1 (sector X + one bank), DCC-GARCH-t (ν = 5), forecasts = filter with the true pre-break parameters (no estimation). Draws as `power_sims` (draw_dim 11, chunk 500, seed 2026), so pre-break days equal the paper-break and Milestone B null paths bit for bit. Evidence = nats per 1000 post-break days (break at day 0). An alarm needs about log γ ≈ 8.7.

## Correlation-only contagion: **too difficult**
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

## Bank-exposure spillover: screen (draft entry; paths after review)
**Story.** The bank's exposure to the sector grows (fire sales, funding runs, as in 2008), so on days the sector is hit, the bank's losses are much worse than its model says. The sector is untouched, so sector misses stay nominal and all the evidence is in the joint band.

**Parameters.** After t*, on days when the sector's true standardised shock exceeds its VaR quantile, the bank's return is multiplied by κ: `DGPParams(beta_post=0.7, dcc_break=False, break_in_X=True, spill_kappa=κ, spill_level=level)`. The scaled return feeds the bank's GARCH, so the forecaster's σ̂_bank equals the true σ_bank. The true DCC keeps the unscaled shocks. The oracle is `oracle.oracle_q(..., spill=(κ, level))`.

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

- **The sector is untouched.** Its VaR rate is nominal (z = +0.9 / −0.3), and stress days equal sector-miss days exactly. κ = 1 is bit-identical to the unbroken DGP.
- **No catch-up.** The forecaster's ρ̂ moves only 0.494 → 0.500, so the realised P(bank | sector) equals the static closed form (ρ̂ = 0.5) to within 1–2%. σ̂_bank can't catch up, because the true variance runs the same recursion on the same scaled returns.
- **No "hard" region.** The oracle evidence is within about 1–2% of the UC evidence: q_t barely varies, since σ cancels and ρ̂ ≈ ρ. The verdict therefore jumps from "too difficult" to "feasible" between neighbouring κ.
- **Evidence agrees with the analytic band KL** at the realised joint rate (S5), and with your table: 20% → 7.0 / 4.4, 30% → 16.2 / 15.4.
- **Checks:** 72 PASS, 1 FAIL. The failure was S4 at κ = 1 (oracle ≥ UC with a 1e-9 tolerance on values that are zero to rounding, 1e-13 vs 1e-8). With the tolerance set to 1e-6, all 14 points pass (`data/derived/exp16_spill_screen_checks.csv`).
- **Regenerate the screen:** `.venv/bin/python experiments/16b_spillover_break.py` (about 9 min).
