"""Revision round 1 -- offline analyses on existing per-case results (no GPU).

python -m srbench.revision_stats [--out results/revision1]
Reads cases.csv of: results/phase2/eval/<m>/test (clean), results/phase3/eval/<shift>/<m>/test,
results/phase4/eval/<cond>/<m>/test. Writes CSVs to --out:
  ece_brain.csv      subject-level ECE on ALL brain voxels (fixed voxel set, independent of the prediction)
                     next to the ROI version used in the paper (M10)
  auroc_counts.csv   AUROC of the case uncertainty for failure (Dice<0.8) with the number of failures/successes (M10)
  shift_ood.csv      does the case uncertainty RISE under shift? AUROC(shifted vs clean copies of the same cases),
                     mean case uncertainty clean vs shifted, and mean Dice drop (M10)
  paired_diff.csv    paired case-bootstrap 95% CIs (B=2000) of method - baseline (same seed, same cases) for
                     Dice, subject ECE (ROI) and AURC, per condition (M11)
"""
import argparse
import csv
from pathlib import Path

import numpy as np

REG = ("WT", "TC", "ET")
B = 2000


def read(p):
    with open(p) as f:
        rows = list(csv.DictReader(f))
    ids = [r["case"] for r in rows]
    cols = {k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows]) for k in rows[0] if k != "case"}
    return ids, cols


def auroc(score, label):
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def aurc(conf, risk):
    o = np.argsort(-conf)
    r = risk[o]
    return float((np.cumsum(r) / np.arange(1, len(r) + 1)).mean())


def case_tab(c):
    dice = np.mean([c[f"Dice_{r}"] for r in REG], 0)
    return {"dice": dice,
            "ece_roi": np.nanmean([c[f"ECE_roi_{r}"] for r in REG], 0),
            "ece_brain": np.nanmean([c[f"ECE_brain_{r}"] for r in REG], 0),
            "u": np.mean([c[f"u_mean_roi_{r}"] for r in REG], 0),
            "dice_r": {r: c[f"Dice_{r}"] for r in REG}, "u_r": {r: c[f"u_mean_roi_{r}"] for r in REG}}


def aurc_mean(t, idx=None):
    v = []
    for r in REG:
        u, d = t["u_r"][r], t["dice_r"][r]
        if idx is not None:
            u, d = u[idx], d[idx]
        v.append(aurc(-u, 1 - d))
    return float(np.mean(v))


def collect():
    """{condition: {method: (ids, table)}}"""
    out = {}
    for p in sorted(Path("results/phase2/eval").glob("*/test/cases.csv")):
        out.setdefault("clean", {})[p.parent.parent.name] = p
    for root in ("results/phase3/eval", "results/phase4/eval"):
        for p in sorted(Path(root).glob("*/*/test/cases.csv")):
            cond = p.parent.parent.parent.name
            cond = "clean" if cond == "none" else cond
            out.setdefault(cond, {}).setdefault(p.parent.parent.name, p)
    tabs = {}
    for cond, ms in out.items():
        for m, p in ms.items():
            ids, c = read(p)
            if "ECE_brain_WT" not in c:
                continue
            tabs.setdefault(cond, {})[m] = (ids, case_tab(c))
    return tabs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/revision1")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    T = collect()
    # ECE brain vs ROI, AUROC with counts
    with open(out / "ece_brain.csv", "w", newline="") as f1, open(out / "auroc_counts.csv", "w", newline="") as f2:
        w1, w2 = csv.writer(f1), csv.writer(f2)
        w1.writerow(["condition", "method", "n", "ECE_roi_x100", "ECE_brain_x100"])
        w2.writerow(["condition", "method", "region", "n_fail", "n_ok", "AUROC"])
        for cond in sorted(T):
            for m, (ids, t) in sorted(T[cond].items()):
                w1.writerow([cond, m, len(ids), round(100 * np.nanmean(t["ece_roi"]), 3), round(100 * np.nanmean(t["ece_brain"]), 3)])
                for r in REG:
                    lab = t["dice_r"][r] < 0.8
                    w2.writerow([cond, m, r, int(lab.sum()), int((~lab).sum()), round(auroc(t["u_r"][r], lab), 4)])
    # does uncertainty rise under shift? (same cases, clean vs shifted)
    with open(out / "shift_ood.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "method", "n", "u_clean", "u_shift", "AUROC_shift_vs_clean", "dice_clean", "dice_shift"])
        for cond in sorted(T):
            if cond in ("clean", "ped", "men"):
                continue
            for m, (ids, t) in sorted(T[cond].items()):
                if m not in T.get("clean", {}):
                    continue
                cid, ct = T["clean"][m]
                pos = {c: i for i, c in enumerate(cid)}
                j = np.array([pos[c] for c in ids if c in pos]); i = np.array([k for k, c in enumerate(ids) if c in pos])
                if len(j) < 10:
                    continue
                s = np.concatenate([t["u"][i], ct["u"][j]]); lab = np.r_[np.ones(len(i), bool), np.zeros(len(j), bool)]
                w.writerow([cond, m, len(i), round(float(ct["u"][j].mean()), 3), round(float(t["u"][i].mean()), 3),
                            round(auroc(s, lab), 4), round(float(ct["dice"][j].mean()), 4), round(float(t["dice"][i].mean()), 4)])
    # paired bootstrap differences vs the baseline of the same seed
    with open(out / "paired_diff.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "method", "baseline", "n", "dDice", "dDice_lo", "dDice_hi", "dECE_x100", "dECE_lo", "dECE_hi",
                    "dAURC", "dAURC_lo", "dAURC_hi"])
        for cond in sorted(T):
            for m, (ids, t) in sorted(T[cond].items()):
                seed = m.rsplit("_s", 1)[-1] if "_s" in m and m.rsplit("_s", 1)[-1].isdigit() else "42"
                base = f"seg_s{seed}"
                if m == base or base not in T[cond]:
                    continue
                bid, bt = T[cond][base]
                pos = {c: k for k, c in enumerate(bid)}
                i = np.array([k for k, c in enumerate(ids) if c in pos]); j = np.array([pos[ids[k]] for k in i])
                n = len(i)
                if n < 10:
                    continue
                def stat(ii, jj):
                    return (t["dice"][ii].mean() - bt["dice"][jj].mean(),
                            100 * (np.nanmean(t["ece_roi"][ii]) - np.nanmean(bt["ece_roi"][jj])),
                            aurc_mean(t, ii) - aurc_mean(bt, jj))
                est = stat(i, j)
                bs = np.array([stat(i[k], j[k]) for k in (rng.integers(0, n, n) for _ in range(B))])
                lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
                w.writerow([cond, m, base, n] + [v for q in range(3) for v in (round(est[q], 4), round(lo[q], 4), round(hi[q], 4))])
    print("[revision_stats] written to", out)


if __name__ == "__main__":
    main()
