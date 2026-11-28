"""Revision round 3 -- analyses of results/revision2/eval (no GPU).

python -m srbench.revision2_stats [--out results/revision2]
  pdice.csv  R1: case-level failure detection with the pairwise Dice between sample predictions (score 1 - pDice)
             versus the mean ROI entropy used in the paper, for DE5 / MC dropout / TTA / Swin MC dropout.
             AURC and AUROC (failure = Dice < 0.8) averaged over WT/TC/ET; paired case-bootstrap 95% CI of
             dAURC = AURC(pDice) - AURC(entropy) (negative favours pDice); shift-vs-clean AUROC of both scores.
  seeds.csv  R2: mean and SD over seeds (42 from the original runs, 2026/3407 from revision1/revision2) of Dice,
             subject ECE (ROI, x100), AURC, AUROC and the shift-vs-clean AUROC of the uncertainty.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from srbench.revision_stats import REG, auroc, aurc, read

B = 2000
R2 = Path("results/revision2/eval")
SEED42_ROOT = {"miss-t1c": "results/phase3/eval/miss-t1c", "miss-t2f": "results/phase3/eval/miss-t2f",
               "bias-0.6": "results/phase3/eval/bias-0.6", "raw-rbias-0.5": "results/phase3/eval/raw-rbias-0.5",
               "raw-motion-4": "results/phase3/eval/raw-motion-4", "ped": "results/phase4/eval/ped",
               "men": "results/phase4/eval/men"}
FAMS = {"baseline": "seg_s{}", "TS": "seg_ts_s{}", "ModDrop": "seg_moddrop_s{}", "EDL": "seg_edl_s{}",
        "focal": "seg_focal_s{}"}


def tab(p):
    ids, c = read(p)
    t = {"ids": ids, "dice_r": {r: c[f"Dice_{r}"] for r in REG}, "u_r": {r: c[f"u_mean_roi_{r}"] for r in REG},
         "ece": np.nanmean([c[f"ECE_roi_{r}"] for r in REG], 0)}
    if f"pdice_{REG[0]}" in c:
        t["pd_r"] = {r: 1.0 - c[f"pdice_{r}"] for r in REG}
    return t


def fd(t, key, idx=None):
    """(AURC, AUROC) averaged over regions for case score t[key] (higher = more uncertain)."""
    a, b = [], []
    for r in REG:
        s, d = t[key][r], t["dice_r"][r]
        if idx is not None:
            s, d = s[idx], d[idx]
        a.append(aurc(-s, 1 - d)); b.append(auroc(s, d < 0.8))
    return float(np.mean(a)), float(np.nanmean(b))


def shift_auc(t, ct, key):
    """AUROC of the case score for shifted vs clean copies of the same cases (0.5 = score does not move)."""
    pos = {c: i for i, c in enumerate(ct["ids"])}
    i = np.array([k for k, c in enumerate(t["ids"]) if c in pos]); j = np.array([pos[t["ids"][k]] for k in i])
    if len(i) < 10:
        return np.nan
    s = lambda x, ix: np.mean([x[key][r][ix] for r in REG], 0)
    return auroc(np.r_[s(t, i), s(ct, j)], np.r_[np.ones(len(i), bool), np.zeros(len(j), bool)])


def find(cond, m):
    for root in ([R2 / cond] + ([Path(SEED42_ROOT[cond])] if cond in SEED42_ROOT else [])
                 + ([Path("results/phase2/eval")] if cond == "clean" else [])):
        p = root / m / "test" / "cases.csv"
        if p.exists():
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/revision2")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    # ---- R1: pairwise Dice vs entropy ----
    clean = {m: tab(p) for m in ("seg_de5", "seg_mcd_s42", "seg_tta_s42", "swin_mcd_s42")
             if (p := R2 / "clean" / m / "test" / "cases.csv").exists()}
    with open(out / "pdice.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "method", "n", "AURC_entropy", "AURC_pdice", "dAURC", "dAURC_lo", "dAURC_hi",
                    "AUROC_entropy", "AUROC_pdice", "shiftAUC_entropy", "shiftAUC_pdice"])
        for cdir in sorted(p for p in R2.iterdir() if p.is_dir()):
            for mdir in sorted(cdir.iterdir()):
                p = mdir / "test" / "cases.csv"
                if not p.exists():
                    continue
                t = tab(p)
                if "pd_r" not in t:
                    continue
                n = len(t["ids"])
                ae, ue = fd(t, "u_r"); ap_, up = fd(t, "pd_r")
                bs = []
                for _ in range(B):
                    k = rng.integers(0, n, n)
                    bs.append(fd(t, "pd_r", k)[0] - fd(t, "u_r", k)[0])
                lo, hi = np.percentile(bs, [2.5, 97.5])
                se = sp = np.nan
                if cdir.name not in ("clean", "ped", "men") and mdir.name in clean:
                    se, sp = shift_auc(t, clean[mdir.name], "u_r"), shift_auc(t, clean[mdir.name], "pd_r")
                w.writerow([cdir.name, mdir.name, n] + [round(v, 4) for v in (ae, ap_, ap_ - ae, lo, hi, ue, up, se, sp)])

    # ---- R2: seed variation ----
    with open(out / "seeds.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "family", "seeds", "Dice_mean", "Dice_sd", "ECE_x100_mean", "ECE_x100_sd",
                    "AURC_mean", "AURC_sd", "AUROC_mean", "AUROC_sd", "shiftAUC_mean", "shiftAUC_sd"])
        for cond in SEED42_ROOT:
            for fam, pat in FAMS.items():
                vals, seeds = [], []
                for s in (42, 2026, 3407):
                    p = find(cond, pat.format(s))
                    if p is None:
                        continue
                    t = tab(p)
                    dice = float(np.mean([t["dice_r"][r].mean() for r in REG]))
                    aurc_, auroc_ = fd(t, "u_r")
                    sh = np.nan
                    cp = Path("results/phase2/eval") / pat.format(s) / "test" / "cases.csv"
                    if cond not in ("ped", "men") and cp.exists():
                        sh = shift_auc(t, tab(cp), "u_r")
                    vals.append((dice, 100 * float(np.nanmean(t["ece"])), aurc_, auroc_, sh)); seeds.append(str(s))
                if not vals:
                    continue
                v = np.array(vals)
                row = [cond, fam, "/".join(seeds)]
                for q in range(5):
                    col = v[:, q]
                    row += [round(float(np.nanmean(col)), 4),
                            round(float(np.nanstd(col, ddof=1)), 4) if np.isfinite(col).sum() > 1 else ""]
                w.writerow(row)
    print("[revision2_stats] written to", out)


if __name__ == "__main__":
    main()
