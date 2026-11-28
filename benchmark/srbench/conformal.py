"""Phase 4 -- conformal prediction (I4) from the per-case histograms written by evaluate.py --conf-stats.

python -m srbench.conformal [--root results/phase4/eval] [--alpha 0.1] [--out results/phase4]

Layout: <root>/<condition>/<method>/<split>/conf_stats.npz, condition = none | miss-t1c | noise-0.5 | ...
Calibration always uses <root>/none/<method>/val (clean validation data); every condition is then tested on
<root>/<condition>/<method>/test. Under a shift, exchangeability is broken on purpose: this measures how far the
guarantee degrades.

(A) Voxel-wise split conformal prediction, per region, on ROI voxels (brain within 5 voxels of GT or prediction).
    Score s = 1 - p(true label); q = ceil((n+1)(1-alpha))/n quantile of the pooled calibration scores.
    Prediction set = {1 if p >= 1-q} U {0 if p <= q}. Reported: voxel coverage (pooled and mean per case),
    coverage of tumour voxels, fraction of empty / two-label sets.
(B) Conformal risk control of the per-case false-negative rate (Angelopoulos et al., 2022), per region.
    Loss L_i(t) = fraction of tumour voxels of case i with p < t (0 for cases without that region). t* = largest
    threshold with n/(n+1) * mean_i L_i(t) + 1/(n+1) <= alpha. Reported: mean FNR at t* (target <= alpha),
    fraction of cases with FNR > alpha, Dice and predicted volume at t* relative to the 0.5 threshold.
Histograms have NC bins on [0, 1]; thresholds are bin edges, so results are exact up to 1/NC.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

REG = ("WT", "TC", "ET")


def load(p):
    d = np.load(p)
    return d["h1"].astype(np.int64), d["h0"].astype(np.int64), d["h0roi"].astype(np.int64)


def voxel_quantile(h1, h0r, r, alpha):
    """bin index b such that q = (b+1)/NC; scores: y=1 -> bin NC-1-k (s = 1-p), y=0 -> bin k (s = p)."""
    sh = h0r[:, r].sum(0) + h1[:, r].sum(0)[::-1]
    n = sh.sum()
    k = math.ceil((n + 1) * (1 - alpha))
    return int(np.searchsorted(np.cumsum(sh), min(k, n)))


def voxel_eval(h1, h0r, r, b, nc):
    """coverage etc. for q = (b+1)/nc. y=1 covered iff bin >= nc-1-b; y=0 covered iff bin <= b."""
    c1 = h1[:, r, nc - 1 - b:].sum(1); n1 = h1[:, r].sum(1)
    c0 = h0r[:, r, : b + 1].sum(1); n0 = h0r[:, r].sum(1)
    tot = n1 + n0
    cov_case = np.where(tot > 0, (c1 + c0) / np.maximum(tot, 1), np.nan)
    # set sizes: label 1 in set iff k >= nc-1-b, label 0 iff k <= b
    k = np.arange(nc)
    in1, in0 = k >= nc - 1 - b, k <= b
    hall = h1[:, r] + h0r[:, r]
    both = (hall[:, in1 & in0].sum()) / max(hall.sum(), 1)
    empty = (hall[:, ~in1 & ~in0].sum()) / max(hall.sum(), 1)
    return {"q": (b + 1) / nc, "vox_cov_pooled": float((c1.sum() + c0.sum()) / max(tot.sum(), 1)),
            "vox_cov_case": float(np.nanmean(cov_case)),
            "vox_cov_case_below": float(np.nanmean(cov_case < 0.9)),
            "vox_cov_tumour": float(c1.sum() / max(n1.sum(), 1)),
            "vox_set_both": float(both), "vox_set_empty": float(empty)}


def fnr_curves(h1, r):
    """L[i, j] = FNR of case i at threshold j/NC (predict 1 iff bin >= j), j = 0..NC."""
    h = h1[:, r]
    n1 = h.sum(1, keepdims=True)
    cum = np.concatenate([np.zeros((h.shape[0], 1)), np.cumsum(h, 1)], 1)     # voxels with bin < j
    return np.where(n1 > 0, cum / np.maximum(n1, 1), 0.0), n1[:, 0]


def crc_threshold(h1, r, alpha):
    L, _ = fnr_curves(h1, r)
    n = L.shape[0]
    risk = n / (n + 1) * L.mean(0) + 1 / (n + 1)
    ok = np.where(risk <= alpha)[0]
    return int(ok.max()) if len(ok) else 0


def dice_at(h1, h0, r, j):
    tp = h1[:, r, j:].sum(1); fn = h1[:, r, :j].sum(1); fp = h0[:, r, j:].sum(1)
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 1.0), tp + fp


def crc_eval(h1, h0, r, j, alpha, nc):
    L, n1 = fnr_curves(h1, r)
    f = L[:, j]
    has = n1 > 0
    d_t, v_t = dice_at(h1, h0, r, j)
    d_5, v_5 = dice_at(h1, h0, r, nc // 2)
    return {"t": j / nc, "fnr_mean": float(f.mean()), "fnr_mean_pos": float(f[has].mean()) if has.any() else np.nan,
            "fnr_case_above": float(np.mean(f[has] > alpha)) if has.any() else np.nan,
            "fnr_at_05": float(L[has, nc // 2].mean()) if has.any() else np.nan,
            "dice_t": float(d_t.mean()), "dice_05": float(d_5.mean()),
            "vol_ratio": float(v_t.sum() / max(v_5.sum(), 1))}


def boot_ci(h1, h0r, r, b, j, nc, rng, B=1000):
    """Case-bootstrap 95% CIs of pooled voxel coverage (ROI) and mean per-case FNR (all cases) at fixed q, t."""
    n = h1.shape[0]
    c1 = h1[:, r, nc - 1 - b:].sum(1); n1 = h1[:, r].sum(1)
    c0 = h0r[:, r, : b + 1].sum(1); n0 = h0r[:, r].sum(1)
    L, _ = fnr_curves(h1, r)
    f = L[:, j]
    cov, fnr = [], []
    for _ in range(B):
        i = rng.integers(0, n, n)
        cov.append((c1[i].sum() + c0[i].sum()) / max(n1[i].sum() + n0[i].sum(), 1))
        fnr.append(f[i].mean())
    return np.percentile(cov, [2.5, 97.5]), np.percentile(fnr, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/phase4/eval")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--out", default="results/phase4")
    a = ap.parse_args()
    root = Path(a.root)
    rows = []
    for cal in sorted(root.glob("none/*/val/conf_stats.npz")):
        method = cal.parent.parent.name
        c1, c0, c0r = load(cal)
        nc = c1.shape[2]
        qb = [voxel_quantile(c1, c0r, r, a.alpha) for r in range(3)]
        qbb = [voxel_quantile(c1, c0, r, a.alpha) for r in range(3)]       # deployable voxel set: whole brain
        tj = [crc_threshold(c1, r, a.alpha) for r in range(3)]
        rng = np.random.default_rng(0)
        for test in sorted(root.glob(f"*/{method}/test/conf_stats.npz")):
            cond = test.parent.parent.parent.name
            t1, t0, t0r = load(test)
            for r, reg in enumerate(REG):
                row = {"method": method, "condition": cond, "region": reg, "n_cal": c1.shape[0], "n_test": t1.shape[0]}
                row.update(voxel_eval(t1, t0r, r, qb[r], nc))
                vb = voxel_eval(t1, t0, r, qbb[r], nc)                       # brain-voxel variant
                row.update({"brain_q": vb["q"], "brain_cov_pooled": vb["vox_cov_pooled"],
                            "brain_cov_tumour": vb["vox_cov_tumour"]})
                row.update(crc_eval(t1, t0, r, tj[r], a.alpha, nc))
                (clo, chi), (flo, fhi) = boot_ci(t1, t0r, r, qb[r], tj[r], nc, rng)
                row.update({"cov_ci_lo": clo, "cov_ci_hi": chi, "fnr_ci_lo": flo, "fnr_ci_hi": fhi})
                rows.append(row)
            m = rows[-3:]
            print(f"{method:16s} {cond:14s} vox_cov {np.mean([x['vox_cov_pooled'] for x in m]):.3f} "
                  f"tumour_cov {np.mean([x['vox_cov_tumour'] for x in m]):.3f} "
                  f"FNR {np.mean([x['fnr_mean_pos'] for x in m]):.3f} (alpha {a.alpha}) "
                  f"Dice_t {np.mean([x['dice_t'] for x in m]):.3f} vs {np.mean([x['dice_05'] for x in m]):.3f}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / f"conformal_alpha{a.alpha}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"[conformal] {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
