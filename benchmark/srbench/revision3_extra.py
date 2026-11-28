"""Revision round 3 (paperreview.ai) -- extra analyses on existing outputs.

python -m srbench.revision3_extra {ecebins,reldiag,regionfd} [--out results/revision2]
  ecebins   ECE sensitivity to the binning: subject-level ROI ECE recomputed from the stored 8-bit probability maps
            (clean test, seed-42 models with --save-probs) with 10/15/20/30 uniform bins and 15 equal-mass bins;
            Kendall tau of the method ranking against the 15-bin ranking used in the paper.          -> ece_bins.csv
  reldiag   per-region (WT/TC/ET) pooled reliability diagrams, clean vs T1Gd missing.  -> figs/S_reldiag_t1c.pdf
  regionfd  per-region failure AUROC (Dice<0.8) and AURC with 95% case-bootstrap CIs for MEN, PED and T1Gd missing,
            and per-region risk-coverage curves on MEN.             -> region_fd.csv, figs/S_rc_men.pdf
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from srbench.fig_bench import M, case_file, rc_curve
from srbench.revision_stats import auroc, aurc

REG = ("WT", "TC", "ET")
B = 2000


def kendall(a, b):
    n = len(a); s = 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return s / (n * (n - 1) / 2)


def ece_uniform(p, y, nb):
    idx = np.minimum((p * nb).astype(int), nb - 1)
    cnt = np.bincount(idx, minlength=nb); sc = np.bincount(idx, p, nb); sa = np.bincount(idx, y, nb)
    return float(np.abs(sa - sc).sum() / max(cnt.sum(), 1))


def ece_mass(p, y, nb):
    o = np.argsort(p, kind="stable"); ps, ys = p[o], y[o]
    edges = np.linspace(0, len(p), nb + 1).astype(int)
    return float(sum(abs(ys[a:b].sum() - ps[a:b].sum()) for a, b in zip(edges[:-1], edges[1:])) / max(len(p), 1))


def ecebins(out, cache, split_file):
    import torch
    import torch.nn.functional as F
    from srbench.data import seg_to_regions
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))

    def dilate(mask, r):
        # cube dilation, separable: identical to srbench.evaluate.dilate (max_pool3d, kernel 2r+1) but ~40x faster on CPU
        m = mask.float()[None, None]; k = 2 * r + 1
        for ks, pad in (((k, 1, 1), (r, 0, 0)), ((1, k, 1), (0, r, 0)), ((1, 1, k), (0, 0, r))):
            m = F.max_pool3d(m, ks, stride=1, padding=pad)
        return m[0, 0] > 0
    ids = json.load(open(split_file))["test"]
    methods = [m for m in ("seg_s42", "seg_ts_s42", "seg_mcd_s42", "seg_tta_s42", "seg_de5", "seg_edl_s42",
                           "seg_focal_s42", "seg_ls_s42", "seg_mbls_s42", "seg_moddrop_s42", "swin_s42")
               if Path(f"results/phase2/eval/{m}/test/probs").exists()]
    variants = [("u10", 10), ("u15", 15), ("u20", 20), ("u30", 30), ("m15", 15)]
    res = {m: {v: [] for v, _ in variants} for m in methods}
    for k, cid in enumerate(ids):
        x = np.load(Path(cache) / f"{cid}_img.npy")
        brain = torch.from_numpy((x != 0).any(0))
        y = seg_to_regions(np.load(Path(cache) / f"{cid}_seg.npy")).astype(bool)
        for m in methods:
            p = np.load(f"results/phase2/eval/{m}/test/probs/{cid}.npz")["p"].astype(np.float32) / 255.0
            pvs = []
            for r in range(3):
                pred = torch.from_numpy(p[r] > 0.5)
                roi = (brain & dilate(pred | torch.from_numpy(y[r]), 5)).numpy()
                pvs.append((p[r][roi], y[r][roi].astype(np.float64)))
            for v, nb in variants:
                e = [ece_uniform(pv, yv, nb) if v[0] == "u" else ece_mass(pv, yv, nb) for pv, yv in pvs]
                res[m][v].append(np.mean(e))
        if k % 25 == 0:
            print(f"[ecebins] {k + 1}/{len(ids)}", flush=True)
    rows = []
    ref = [np.mean(res[m]["u15"]) for m in methods]
    for v, _ in variants:
        vals = [np.mean(res[m][v]) for m in methods]
        tau = kendall(ref, vals)
        for m, val in zip(methods, vals):
            rows.append({"variant": v, "method": m, "ECE_subject_x100": round(100 * val, 3), "kendall_vs_u15": round(tau, 3)})
    with open(out / "ece_bins.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for v, _ in variants:
        print(v, " ".join(f"{r['method']}={r['ECE_subject_x100']}" for r in rows if r["variant"] == v),
              "tau", [r["kendall_vs_u15"] for r in rows if r["variant"] == v][0])


def reldiag(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 3, figsize=(9, 5.6), constrained_layout=True, sharex=True, sharey=True)
    for row, (cond, title) in enumerate((("clean", "Clean"), ("miss-t1c", "T1Gd missing"))):
        for c, reg in enumerate(REG):
            ax = axs[row, c]
            ax.plot([0, 1], [0, 1], color="#999999", lw=0.8)
            for m in ("seg_s42", "seg_ts_s42", "seg_edl_s42", "seg_de5", "seg_moddrop_s42"):
                d = case_file(cond, m)
                if d is None or not (d / "bins.json").exists():
                    continue
                cnt, sc, sa = (np.array(v) for v in json.load(open(d / "bins.json"))[f"roi_{reg}"])
                nz = cnt > 0
                ece = np.abs(sa[nz] - sc[nz]).sum() / cnt.sum()
                lab, col, ls, mk = M[m]
                ax.plot(sc[nz] / cnt[nz], sa[nz] / cnt[nz], ls=ls, marker=mk, ms=3, color=col, lw=1.2,
                        label=f"{lab} ({100 * ece:.1f})")
            ax.set_title(f"{title} - {reg}")
            ax.legend(frameon=False, fontsize=6.5, loc="upper left", title="pooled ECE x100", title_fontsize=6.5)
            if row == 1:
                ax.set_xlabel("mean predicted probability")
            if c == 0:
                ax.set_ylabel("observed frequency")
    (out / "figs").mkdir(exist_ok=True)
    fig.savefig(out / "figs" / "S_reldiag_t1c.pdf"); fig.savefig(out / "figs" / "S_reldiag_t1c.png", dpi=200)


def regionfd(out):
    rng = np.random.default_rng(0)
    rows = []
    curves = {}
    for cond in ("men", "ped", "miss-t1c"):
        for m in ("seg_s42", "seg_ts_s42", "seg_edl_s42", "seg_focal_s42", "seg_moddrop_s42", "seg_tta_s42",
                  "seg_mcd_s42", "seg_de5", "swin_s42"):
            d = case_file(cond, m)
            if d is None:
                continue
            cs = list(csv.DictReader(open(d / "cases.csv")))
            for reg in REG:
                dice = np.array([float(r[f"Dice_{reg}"]) for r in cs]); u = np.array([float(r[f"u_mean_roi_{reg}"]) for r in cs])
                lab = dice < 0.8; n = len(dice)
                a0, r0 = auroc(u, lab), aurc(-u, 1 - dice)
                ba, br = [], []
                for _ in range(B):
                    k = rng.integers(0, n, n)
                    ba.append(auroc(u[k], lab[k])); br.append(aurc(-u[k], 1 - dice[k]))
                alo, ahi = np.nanpercentile(ba, [2.5, 97.5]); rlo, rhi = np.percentile(br, [2.5, 97.5])
                rows.append({"condition": cond, "method": m, "region": reg, "n_fail": int(lab.sum()), "n_ok": int((~lab).sum()),
                             "AUROC": round(a0, 3), "AUROC_lo": round(alo, 3), "AUROC_hi": round(ahi, 3),
                             "AURC": round(r0, 3), "AURC_lo": round(rlo, 3), "AURC_hi": round(rhi, 3)})
                if cond == "men":
                    curves[(m, reg)] = (rc_curve(-u, 1 - dice), rc_curve(dice, 1 - dice))
    with open(out / "region_fd.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        if r["method"] in ("seg_s42", "seg_edl_s42", "seg_de5", "seg_moddrop_s42"):
            print(r)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 3, figsize=(9, 2.9), constrained_layout=True, sharey=True)
    for c, reg in enumerate(REG):
        ax = axs[c]
        for i, m in enumerate(("seg_s42", "seg_edl_s42", "seg_de5", "seg_moddrop_s42")):
            if (m, reg) not in curves:
                continue
            (cov, risk), (ocov, orisk) = curves[(m, reg)]
            lab, col, ls, mk = M[m]
            ax.plot(cov, risk, ls=ls, color=col, lw=1.2, label=f"{lab} (AURC {risk.mean():.2f})")
            if i == 0:
                ax.plot(ocov, orisk, color="#999999", lw=0.8, ls=":", label=f"oracle ({orisk.mean():.2f})")
                ax.axhline(risk[-1], color="#bbbbbb", lw=0.6)
        ax.set_title(f"MEN - {reg}"); ax.set_xlabel("coverage")
        if c == 0:
            ax.set_ylabel("selective risk (1 - Dice)")
        ax.legend(frameon=False, fontsize=6.5)
    (out / "figs").mkdir(exist_ok=True)
    fig.savefig(out / "figs" / "S_rc_men.pdf"); fig.savefig(out / "figs" / "S_rc_men.png", dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["ecebins", "reldiag", "regionfd"])
    ap.add_argument("--out", default="results/revision2")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--split-file", default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.what == "ecebins":
        ecebins(out, a.cache, a.split_file)
    elif a.what == "reldiag":
        reldiag(out)
    else:
        regionfd(out)


if __name__ == "__main__":
    main()
