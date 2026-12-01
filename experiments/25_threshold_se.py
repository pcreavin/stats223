"""Experiment 25: sensitivity of detection to the Monte Carlo error of the calibrated threshold gamma_hat.

gamma_hat is the 90th percentile of max M_t over 20,000 iid null paths, with a bootstrap SE (exp 19 calibration file).
For the headline rows we recompute every e-detector's after-break detection at gamma_hat - 2 SE, gamma_hat and
gamma_hat + 2 SE, and the no-break false-alarm rate at the same three thresholds.

Usage: python experiments/25_threshold_se.py
"""
from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd

from src import edetectors as ed, oracle, paths, power_sims, sims_io

_spec = importlib.util.spec_from_file_location("exp19", paths.ROOT / "experiments" / "19_benchmark.py")
b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b)

DETS = ("rate23", "selfmix", "allmix23", "all3")
LV = 0.95
ROWS = [("no break", power_sims.name(1, LV, 1000, 0.85, 2000, 2026), 1000),
        ("paper's break, t* 850", power_sims.name(1, LV, 850, 0.85, 2000, 2026), 850),
        ("understated x0.85, t* 400", "exp18_fc_understated0.85_K1_a0.95_t400_M2000_n1000_E5001_s2026", 400),
        ("spillover x1.75, t* 400", "exp16_spill_K1_a0.95_kap1.75_sl0.9_t400_M2000_n1000_E5001_s2026", 400),
        ("regimes x10, t* 400", "exp18_reg_regime_k10_d100_u1_K1_a0.95_t400_M2000_n1000_E5001_s18000", 400),
        ("bursts 25%, t* 400", "exp18_zclust_pt0.25_K1_a0.95_t400_M2000_n1000_s2026", 400)]


def main():
    cal = pd.read_csv(paths.DERIVED / "exp19" / "gamma_B20000_s11.csv")
    p = oracle.p_null(LV)
    out = []
    for label, name, t in ROWS:
        a, _ = sims_io.load_sim(name)
        Z = ed.categories(a["I_VaR"], a["I_CoVaR"][:, 0])
        for d in DETS:
            r = cal[(cal.detector == d) & np.isclose(cal.level, LV)].iloc[0]
            path = ed.learned_path(d, Z, p)
            res = {}
            for k, g in (("-2 SE", r.gamma_hat - 2 * r.se), ("at gamma_hat", r.gamma_hat), ("+2 SE", r.gamma_hat + 2 * r.se)):
                day = ed.alarms(path, g, {"w": (1, 1000)})["w"]
                res[k] = 100 * float(np.mean(np.isfinite(day) & (day > t))) if t < 1000 else 100 * float(np.mean(np.isfinite(day)))
            out.append(dict(row=label, detector=d, gamma_hat=r.gamma_hat, se_pct=100 * r.se / r.gamma_hat, **res,
                            spread=res["-2 SE"] - res["+2 SE"]))
    df = pd.DataFrame(out)
    (paths.DERIVED / "exp25").mkdir(parents=True, exist_ok=True)
    df.to_csv(paths.DERIVED / "exp25" / "threshold_se.csv", index=False)
    with pd.option_context("display.width", 200):
        print(df.round(2).to_string(index=False))
    print(f"\nmax spread (detection at -2 SE minus at +2 SE): {df.spread.max():.2f} points")


if __name__ == "__main__":
    main()
