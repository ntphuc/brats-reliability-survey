"""Revision (M2, M3): robustness of the family trend model and CIs for the gap percentages.

python trend_robustness.py family_year.csv > trend_robustness.csv
For every family with >= 5 studies in the trend years (n_year >= 10, i.e. 2018-2026):
  - base quasi-Poisson IRR (offset log N_y), Wald 95% CI and two-sided p-value (as in code_corpus.py)
  - Holm-adjusted p-value over all estimable families
  - profile-likelihood 95% CI (deviance scaled by the dispersion)
  - IRR when the partial year 2026 is excluded
Also prints Wilson 95% CIs for the full-text gap proportions quoted in Section 4.
"""
import csv
import math
import sys

import numpy as np


def fit(c, n, x):
    X = np.column_stack([np.ones_like(x), x]); off = np.log(n)
    b = np.array([math.log(c.sum() / n.sum()), 0.0])
    for _ in range(100):
        mu = np.exp(X @ b + off)
        z = X @ b + (c - mu) / mu
        bn = np.linalg.solve(X.T @ (mu[:, None] * X), X.T @ (mu * z))
        if np.max(np.abs(bn - b)) < 1e-10:
            b = bn; break
        b = bn
    mu = np.exp(X @ b + off)
    se = math.sqrt(np.linalg.inv(X.T @ (mu[:, None] * X))[1, 1])
    disp = max(1.0, float(np.sum((c - mu) ** 2 / mu) / max(1, len(c) - 2)))
    return b, se * math.sqrt(disp), disp


def loglik(c, n, x, b1):
    """Poisson log-likelihood profiled over the intercept (closed form)."""
    w = n * np.exp(b1 * x)
    b0 = math.log(c.sum() / w.sum())
    mu = np.exp(b0) * w
    return float(np.sum(c * np.log(np.where(mu > 0, mu, 1e-300)) - mu))


def profile_ci(c, n, x, b1hat, disp):
    lmax = loglik(c, n, x, b1hat)
    grid = np.linspace(b1hat - 3, b1hat + 3, 6001)
    ok = [g for g in grid if 2 * (lmax - loglik(c, n, x, g)) / disp <= 3.8415]
    return math.exp(min(ok)), math.exp(max(ok))


def norm_p(z):
    return math.erfc(abs(z) / math.sqrt(2))


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    rows = list(csv.DictReader(open(sys.argv[1])))
    years = [k for k in rows[0] if k.isdigit()]
    tot = {y: float(next(r for r in rows if r["family"] == "ALL")[y]) for y in years}
    ty = [y for y in years if tot[y] >= 10]
    res = []
    for r in rows:
        if r["family"] == "ALL":
            continue
        for label, ys in (("base", ty), ("no2026", [y for y in ty if y != "2026"])):
            c = np.array([float(r[y]) for y in ys]); n = np.array([tot[y] for y in ys])
            x = np.array([float(y) for y in ys]); x = x - x.mean()
            if c.sum() < 5:
                continue
            b, se, disp = fit(c, n, x)
            d = {"family": r["family"], "fit": label, "n": int(c.sum()), "irr": math.exp(b[1]),
                 "lo": math.exp(b[1] - 1.96 * se), "hi": math.exp(b[1] + 1.96 * se),
                 "p": norm_p(b[1] / se), "disp": disp}
            if label == "base":
                d["plo"], d["phi"] = profile_ci(c, n, x, b[1], disp)
            res.append(d)
    base = sorted([d for d in res if d["fit"] == "base"], key=lambda d: d["p"])
    m = len(base); run = 0.0
    for i, d in enumerate(base):                      # Holm step-down
        run = max(run, min(1.0, (m - i) * d["p"]))
        d["p_holm"] = run
    w = csv.writer(sys.stdout)
    w.writerow(["family", "fit", "n", "irr", "lo", "hi", "p", "p_holm", "prof_lo", "prof_hi", "dispersion"])
    for d in sorted(res, key=lambda d: (d["family"], d["fit"])):
        w.writerow([d["family"], d["fit"], d["n"], round(d["irr"], 3), round(d["lo"], 3), round(d["hi"], 3),
                    round(d["p"], 5), round(d.get("p_holm", float("nan")), 5),
                    round(d.get("plo", float("nan")), 3), round(d.get("phi", float("nan")), 3), round(d["disp"], 2)])
    print(f"# estimable families (base): {m}", file=sys.stderr)
    for lab, k, n in (("calibration metric", 25, 176), ("calibration under shift", 13, 176), ("any shift", 107, 176),
                      ("G7 label uncertainty", 15, 176), ("AURC", 5, 176), ("coverage", 7, 176), ("QU-BraTS", 10, 176),
                      ("missing-seq studies with calibration", 5, 58)):
        lo, hi = wilson(k, n)
        print(f"# Wilson {lab}: {k}/{n} = {100*k/n:.1f}% [{100*lo:.1f}, {100*hi:.1f}]", file=sys.stderr)


if __name__ == "__main__":
    main()
