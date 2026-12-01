"""Extension 2 follow-up: the oracle at the SAME threshold as the rate mixture (alpha = beta = 0.95, day-1 window).

Experiment 11's oracle uses gamma = n / iota = 10,000. Under the null it bets exactly p, so M_t = t <= 1000 and it never
false-alarms at any gamma > 1000: it cannot be calibrated by simulation. For a like-for-like comparison it is rerun on
the same saved paths at gamma_hat of the rate mixture (~6,046) and, as a true ceiling, at gamma = 1001 (the lowest
threshold with no false alarms). Check: at gamma = 10,000 the alarm days equal experiment 11's cache exactly.

Usage: python experiments/12b_oracle_threshold.py [--jobs 4] [--force]
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src import ecalibrate as ec, edetectors as ed, oracle, paths

LV, NU, M, SEED = 0.95, 5.0, 2000, 2026
SCEN = [(t, 0.85) for t in (0, 400, 700, 800, 850, 900, 950)] + [(0, 0.80), (0, 0.75)]
OUT = paths.DERIVED / "exp12b"


def tag(t, bp):
    return f"t{t}_b{round(bp * 100):03d}"


def gammas():
    return {"g10000": 10_000.0, "gmix": ec.lookup(ec.calibrate(), "rate", LV, "day1"), "g1001": 1001.0}


def run(args):
    (t, bp), force = args
    f = OUT / f"oracle_{tag(t, bp)}.npz"
    if f.exists() and not force:
        return f"{tag(t, bp)}: cached"
    t0, G, p = time.time(), gammas(), oracle.p_null(LV)
    days = {k: [] for k in G}
    for _, tr in oracle.truth_chunks(t, bp, M, SEED):
        var, covar = oracle.forecasts(tr, LV, NU)
        iv, ic = oracle.indicators(tr, var, covar)
        Z = ed.categories(iv, ic[:, 0])
        Mp = ed.e_sr(Z, oracle.oracle_q(tr, var, covar, NU), p, gamma=np.inf, return_path=True)["M"]
        for k, g in G.items():
            days[k].append(ed.alarms(Mp, g, {"day1": ed.WINDOWS["day1"]})["day1"])
    np.savez_compressed(f, **{k: np.concatenate(v) for k, v in days.items()}, **{f"gamma_{k}": v for k, v in G.items()})
    return f"{tag(t, bp)}: {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ec.calibrate()
    with ProcessPoolExecutor(a.jobs) as ex:
        for msg in ex.map(run, [(s, a.force) for s in SCEN]):
            print(" ", msg, flush=True)
    print(f"\n{'scenario':10s} {'match exp 11':>12s} | power after the break (γ = 10,000 / rate γ̂ / 1001) | median delay")
    for t, bp in SCEN:
        with np.load(OUT / f"oracle_{tag(t, bp)}.npz") as o, \
                np.load(paths.DERIVED / "exp11" / f"oracle_{tag(t, bp)}_a{LV:g}_M{M}_s{SEED}.npz") as c:
            ok = np.array_equal(o["g10000"], c["alarm_day1"])
            row = []
            for k in ("g10000", "gmix", "g1001"):
                d = o[k]
                post = np.isfinite(d) & (d > t)
                row.append(f"{post.mean():.3f} ({np.median(d[post] - t):.0f}d)")
        print(f"{tag(t, bp):10s} {'PASS' if ok else 'FAIL':>12s} | " + " / ".join(row))


if __name__ == "__main__":
    main()
