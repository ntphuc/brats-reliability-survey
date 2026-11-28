"""Phase 2 summary table from results/phase2/eval/<name>/<split>/cases.csv.

python -m srbench.analyze [--eval results/phase2/eval] [--split test] [--out results/phase2]

Per evaluation (and per region WT/TC/ET):
  Dice, HD95                     segmentation quality
  ECE_roi (subject mean), ECEds_roi (pooled), Brier_roi, NLL_roi    calibration (ROI = dilated GT ∪ pred)
  QU    QU-BraTS score = (AUC_Dice + (1-AUC_FTP) + (1-AUC_FTN)) / 3 over tau in {100,75,50,25,0}
  AURC  area under risk-coverage, risk = 1-Dice, confidence = -u_mean_roi (lower = better)
  AUROC failure detection, failure = Dice < FAIL_THR, score = u_mean_roi
95% CIs: case bootstrap (B=2000) for Dice_mean, ECE_roi_mean, AURC_mean. Seeds of the same method (<name>_s<seed>)
are also aggregated as mean ± sd over seeds.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

REG = ("WT", "TC", "ET")
TAUS = (100, 75, 50, 25, 0)
FAIL_THR = 0.8
B = 2000


def read_cases(p):
    with open(p) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows])
            for k in rows[0] if k != "case"}, [r["case"] for r in rows]


def qu_score(c, r):
    x = np.array(TAUS[::-1], float) / 100.0                    # 0 .. 1
    d = np.stack([c[f"qu_dice_{t}_{r}"] for t in TAUS[::-1]], 1)
    tp = np.stack([c[f"qu_ftp_{t}_{r}"] for t in TAUS[::-1]], 1)
    tn = np.stack([c[f"qu_ftn_{t}_{r}"] for t in TAUS[::-1]], 1)
    auc = lambda y: np.trapezoid(y, x, axis=1) if hasattr(np, "trapezoid") else np.trapz(y, x, axis=1)
    return (auc(d) + (1 - auc(tp)) + (1 - auc(tn))) / 3.0       # per case


def aurc(conf, risk):
    o = np.argsort(-conf)                                       # most confident first
    r = risk[o]
    cum = np.cumsum(r) / np.arange(1, len(r) + 1)
    return float(cum.mean())


def auroc(score, label):
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    # average ranks for ties
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def per_case_table(c):
    t = {"Dice_mean": np.mean([c[f"Dice_{r}"] for r in REG], 0)}
    for r in REG:
        t[f"QU_{r}"] = qu_score(c, r)
    t["ECE_roi_mean"] = np.nanmean([c[f"ECE_roi_{r}"] for r in REG], 0)
    return t


def summarize(c):
    s = {}
    for r in REG:
        s[f"Dice_{r}"] = np.nanmean(c[f"Dice_{r}"])
        s[f"HD95_{r}"] = np.nanmean(c[f"HD95_{r}"])
        s[f"ECE_roi_{r}"] = np.nanmean(c[f"ECE_roi_{r}"])
        s[f"Brier_roi_{r}"] = np.nanmean(c[f"Brier_roi_{r}"])
        s[f"NLL_roi_{r}"] = np.nanmean(c[f"NLL_roi_{r}"])
        s[f"QU_{r}"] = float(np.mean(qu_score(c, r)))
        u, risk = c[f"u_mean_roi_{r}"], 1 - c[f"Dice_{r}"]
        s[f"AURC_{r}"] = aurc(-u, risk)
        s[f"AUROC_{r}"] = auroc(u, c[f"Dice_{r}"] < FAIL_THR)
        s[f"fail_rate_{r}"] = float(np.mean(c[f"Dice_{r}"] < FAIL_THR))
    s["Dice_mean"] = float(np.mean([s[f"Dice_{r}"] for r in REG]))
    s["ECE_roi_mean"] = float(np.mean([s[f"ECE_roi_{r}"] for r in REG]))
    s["QU_mean"] = float(np.mean([s[f"QU_{r}"] for r in REG]))
    s["AURC_mean"] = float(np.mean([s[f"AURC_{r}"] for r in REG]))
    s["AUROC_mean"] = float(np.nanmean([s[f"AUROC_{r}"] for r in REG]))
    return s


def boot_ci(c, n, rng):
    keys = ("Dice_mean", "ECE_roi_mean", "AURC_mean")
    acc = {k: [] for k in keys}
    for _ in range(B):
        i = rng.integers(0, n, n)
        cb = {k: v[i] for k, v in c.items()}
        s = summarize(cb)
        for k in keys:
            acc[k].append(s[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="results/phase2/eval")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/phase2")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    for d in sorted(Path(a.eval).glob(f"*/{a.split}/cases.csv")):
        name = d.parent.parent.name
        c, cases = read_cases(d)
        meta = json.loads((d.parent / "summary.json").read_text())
        s = summarize(c)
        s["ci"] = boot_ci(c, len(cases), rng)
        s["n"] = len(cases)
        s["ECEds_roi_mean"] = float(np.mean([meta[f"ECEds_roi_{r}"] for r in REG]))
        s["n_forward"] = meta["n_forward"]
        s["sec_per_case"] = meta["sec_per_case"]
        res[name] = s
        print(f"{name:18s} Dice {s['Dice_mean']:.4f} ECE_roi {s['ECE_roi_mean']:.4f} QU {s['QU_mean']:.4f} "
              f"AURC {s['AURC_mean']:.4f} AUROC {s['AUROC_mean']:.3f} fwd {s['n_forward']}", flush=True)
    # aggregate seeds
    groups = {}
    for name in res:
        m = re.match(r"(.+)_s(\d+)$", name)
        if m:
            groups.setdefault(m.group(1), []).append(name)
    agg = {}
    for g, names in groups.items():
        if len(names) < 2:
            continue
        keys = [k for k in res[names[0]] if isinstance(res[names[0]][k], float)]
        agg[g] = {"seeds": len(names), **{k: (float(np.mean([res[n][k] for n in names])),
                                             float(np.std([res[n][k] for n in names], ddof=1))) for k in keys}}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"phase2_{a.split}_summary.json").write_text(json.dumps({"runs": res, "seed_agg": agg}, indent=1))
    cols = ["Dice_mean", "Dice_WT", "Dice_TC", "Dice_ET", "HD95_ET", "ECE_roi_mean", "ECEds_roi_mean",
            "Brier_roi_ET", "NLL_roi_ET", "QU_mean", "AURC_mean", "AUROC_mean", "n_forward", "sec_per_case"]
    with open(out / f"phase2_{a.split}_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method"] + cols + ["Dice_mean_CI", "ECE_roi_CI", "AURC_CI"])
        for name, s in res.items():
            w.writerow([name] + [round(s[k], 5) if isinstance(s[k], float) else s[k] for k in cols] +
                       ["%.4f-%.4f" % s["ci"]["Dice_mean"], "%.4f-%.4f" % s["ci"]["ECE_roi_mean"],
                        "%.4f-%.4f" % s["ci"]["AURC_mean"]])
    with open(out / f"phase2_{a.split}_seedagg.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seeds"] + [f"{k}_mean" for k in cols[:-2]] + [f"{k}_sd" for k in cols[:-2]])
        for g, s in agg.items():
            w.writerow([g, s["seeds"]] + [round(s[k][0], 5) for k in cols[:-2]] + [round(s[k][1], 5) for k in cols[:-2]])
    print(f"[analyze] {len(res)} evaluations, {len(agg)} seed groups -> {out}")


if __name__ == "__main__":
    main()
