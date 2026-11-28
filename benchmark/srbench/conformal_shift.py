"""Can the conformal coverage lost under shift be recovered? (reviewer request; CPU only, reuses --conf-stats output)

python -m srbench.conformal_shift [--root results/phase4/eval] [--alpha 0.1] [--out results/revision2]

For every method calibrated on clean VAL (<root>/none/<m>/val) and every shifted test condition, three procedures:
  standard  split conformal (voxel sets on the ROI) and conformal risk control of the per-case FNR, calibrated on
            clean VAL -- as in conformal.py.
  weighted  weighted conformal prediction under covariate shift (Tibshirani et al., 2019) with case-level weights
            w(x) = P(test|x)/P(cal|x) * n_cal/n_test from a logistic domain classifier (L2, IRLS) on LABEL-FREE case
            features computed from the predicted-probability histogram over brain voxels (per region: log predicted
            volume, log volume of uncertain voxels 0.1<p<0.9, mean p over p>0.05). Per test case j the threshold
            uses the calibration cases weighted by w_i plus the test point (mass w_j at the worst score / loss 1).
            Reported with the Kish effective calibration sample size (ESS); a small ESS means the shifted cases lie
            outside the support of the clean calibration data, where weighting cannot help.
  oracle    calibration on labelled SHIFTED cases: random half of the shifted test set calibrates, the other half
            is evaluated (R=50 random splits). Upper bound on what any re-weighting of clean data can achieve.
Outputs conformal_shift_alpha<alpha>.csv: per method x condition x region x procedure -> voxel coverage (pooled over
ROI voxels and over tumour voxels) and CRC mean FNR (cases containing the region) / fraction of cases with FNR > alpha.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

from srbench.conformal import REG, crc_threshold, fnr_curves, load, voxel_quantile

R_SPLITS = 50
METHODS = ("seg_s42", "seg_de5", "seg_moddrop_s42", "seg_edl_s42")


def features(h1, h0):
    """label-free case features from the histogram of p over all brain voxels (h1 + h0 = all brain voxels)."""
    h = (h1 + h0).astype(float)                       # (n, 3, NC)
    nc = h.shape[2]
    centres = (np.arange(nc) + 0.5) / nc
    f = []
    for r in range(3):
        hr = h[:, r]
        f.append(np.log1p(hr[:, nc // 2:].sum(1)))
        f.append(np.log1p(hr[:, int(0.1 * nc):int(0.9 * nc)].sum(1)))
        hi = hr[:, int(0.05 * nc):]
        f.append((hi * centres[int(0.05 * nc):]).sum(1) / np.maximum(hi.sum(1), 1))
    return np.stack(f, 1)


def logistic(X, y, lam=1.0, it=50):
    X = np.c_[np.ones(len(X)), X]
    w = np.zeros(X.shape[1]); P = lam * np.eye(X.shape[1]); P[0, 0] = 0
    for _ in range(it):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + P @ w
        H = (X * (p * (1 - p))[:, None]).T @ X + P
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return lambda Z: 1 / (1 + np.exp(-np.c_[np.ones(len(Z)), Z] @ w))


def domain_weights(fc, ft):
    mu, sd = np.r_[fc, ft].mean(0), np.r_[fc, ft].std(0) + 1e-8
    zc, zt = (fc - mu) / sd, (ft - mu) / sd
    clf = logistic(np.r_[zc, zt], np.r_[np.zeros(len(zc)), np.ones(len(zt))])
    odds = lambda z: np.clip(clf(z), 0.01, 0.99) / (1 - np.clip(clf(z), 0.01, 0.99)) * len(zc) / len(zt)
    return odds(zc), odds(zt)


def cov_at(t1, t0r, r, b, nc):
    """pooled ROI coverage and tumour-voxel coverage at voxel-quantile bin b."""
    c1 = t1[:, r, nc - 1 - b:].sum(); n1 = t1[:, r].sum()
    c0 = t0r[:, r, : b + 1].sum(); n0 = t0r[:, r].sum()
    return (c1 + c0) / max(n1 + n0, 1), c1 / max(n1, 1)


def weighted_voxel_bin(c1, c0r, r, wc, wj, alpha):
    """weighted quantile of voxel scores: calibration case i's voxels weighted by w_i / (its voxel count), so every
    case carries its weight w_i; the test point adds mass w_j at +inf."""
    nvox = c1[:, r].sum(1) + c0r[:, r].sum(1)
    per = np.where(nvox > 0, wc / np.maximum(nvox, 1), 0.0)
    sh = (c0r[:, r] * per[:, None]).sum(0) + (c1[:, r] * per[:, None]).sum(0)[::-1]
    tot = sh.sum() + wj
    cum = np.cumsum(sh) / tot
    idx = np.searchsorted(cum, 1 - alpha)
    return int(min(idx, sh.shape[0] - 1)), idx >= sh.shape[0]          # (bin, infinite quantile -> trivial set)


def vol_ratio(t1, t0, r, js, nc):
    """predicted volume at the CRC thresholds js (one per case) relative to the 0.5 threshold."""
    h = t1[:, r] + t0[:, r]
    v = sum(h[k, js[k]:].sum() for k in range(h.shape[0]))
    return v / max(h[:, nc // 2:].sum(), 1)


def weighted_crc(Lc, wc, wj, alpha):
    """largest threshold j with (sum_i w_i L_i(j) + w_j * 1) / (sum w + w_j) <= alpha."""
    risk = (wc[:, None] * Lc).sum(0) / (wc.sum() + wj) + wj / (wc.sum() + wj)
    ok = np.where(risk <= alpha)[0]
    return int(ok.max()) if len(ok) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/phase4/eval")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--out", default="results/revision2")
    a = ap.parse_args()
    root, alpha = Path(a.root), a.alpha
    rng = np.random.default_rng(0)
    rows = []
    for m in METHODS:
        cal = root / "none" / m / "val" / "conf_stats.npz"
        if not cal.exists():
            continue
        c1, c0, c0r = load(cal)
        nc = c1.shape[2]
        fc = features(c1, c0)
        for test in sorted(root.glob(f"*/{m}/test/conf_stats.npz")):
            cond = test.parent.parent.parent.name
            if cond in ("none", "tune"):
                continue
            t1, t0, t0r = load(test)
            n = t1.shape[0]
            wc, wt = domain_weights(fc, features(t1, t0))
            ess = float(wc.sum() ** 2 / (wc ** 2).sum())
            for r, reg in enumerate(REG):
                Lt, n1t = fnr_curves(t1, r)
                has = n1t > 0
                base = {"method": m, "condition": cond, "region": reg, "n_test": n}
                # standard
                b = voxel_quantile(c1, c0r, r, alpha); j = crc_threshold(c1, r, alpha)
                cv, ct = cov_at(t1, t0r, r, b, nc); f = Lt[:, j]
                rows.append({**base, "procedure": "standard", "ess": c1.shape[0], "cov_roi": cv, "cov_tumour": ct,
                             "fnr_mean": f[has].mean(), "fnr_above": np.mean(f[has] > alpha), "trivial": 0.0,
                             "crc_t": j / nc, "crc_zero": float(j == 0), "vol_ratio": vol_ratio(t1, t0, r, [j] * n, nc)})
                # weighted: per test case threshold
                Lc, _ = fnr_curves(c1, r)
                c1s = c0s = c1n = c0n = 0.0; fw = np.zeros(n); triv = 0; jw = np.zeros(n, int)
                for k in range(n):
                    bk, inf = weighted_voxel_bin(c1, c0r, r, wc, wt[k], alpha)
                    if inf:                                    # trivial set {0,1}: everything covered
                        triv += 1; bk = nc - 1
                    c1s += t1[k, r, nc - 1 - bk:].sum(); c1n += t1[k, r].sum()
                    c0s += t0r[k, r, : bk + 1].sum(); c0n += t0r[k, r].sum()
                    jw[k] = weighted_crc(Lc, wc, wt[k], alpha); fw[k] = Lt[k, jw[k]]
                rows.append({**base, "procedure": "weighted", "ess": ess, "cov_roi": (c1s + c0s) / max(c1n + c0n, 1),
                             "cov_tumour": c1s / max(c1n, 1), "fnr_mean": fw[has].mean(),
                             "fnr_above": np.mean(fw[has] > alpha), "trivial": triv / n,
                             "crc_t": jw.mean() / nc, "crc_zero": float(np.mean(jw == 0)),
                             "vol_ratio": vol_ratio(t1, t0, r, jw, nc)})
                # oracle: calibrate on half of the shifted cases
                cvs, cts, fms, fas, jos, vrs = [], [], [], [], [], []
                for _ in range(R_SPLITS):
                    p = rng.permutation(n); ca, te = p[: n // 2], p[n // 2:]
                    bo = voxel_quantile(t1[ca], t0r[ca], r, alpha); jo = crc_threshold(t1[ca], r, alpha)
                    cv, ct = cov_at(t1[te], t0r[te], r, bo, nc)
                    fo = Lt[te, jo]; h = has[te]
                    cvs.append(cv); cts.append(ct); fms.append(fo[h].mean()); fas.append(np.mean(fo[h] > alpha))
                    jos.append(jo); vrs.append(vol_ratio(t1[te], t0[te], r, [jo] * len(te), nc))
                rows.append({**base, "procedure": "oracle", "ess": n // 2, "cov_roi": np.mean(cvs),
                             "cov_tumour": np.mean(cts), "fnr_mean": np.mean(fms), "fnr_above": np.mean(fas),
                             "trivial": 0.0, "crc_t": np.mean(jos) / nc, "crc_zero": float(np.mean(np.array(jos) == 0)),
                             "vol_ratio": np.mean(vrs)})
            s = [x for x in rows[-9:]]
            msg = " | ".join(f"{pr}: cov {np.mean([x['cov_roi'] for x in s if x['procedure'] == pr]):.3f} "
                             f"FNR {np.mean([x['fnr_mean'] for x in s if x['procedure'] == pr]):.3f} "
                             f"vol {np.mean([x['vol_ratio'] for x in s if x['procedure'] == pr]):.1f} "
                             f"triv {np.mean([x['trivial'] for x in s if x['procedure'] == pr]):.2f}"
                             for pr in ("standard", "weighted", "oracle"))
            print(f"{m:16s} {cond:13s} ESS {ess:6.1f}  {msg}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / f"conformal_shift_alpha{alpha}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for x in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()})
    print(f"[conformal_shift] {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
