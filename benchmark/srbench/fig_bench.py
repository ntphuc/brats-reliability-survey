"""Benchmark figures (F10, F11) from per-case results and pooled calibration bins (CPU only).

python -m srbench.fig_bench --out results/figures
F10_reliability_rc: (a) reliability diagrams (ET, tumour ROI, pooled bins) for baseline / TS / EDL / DE5,
                    clean vs T1Gd missing; (b) risk-coverage curves (risk = 1 - mean Dice, confidence = -mean
                    case uncertainty) clean and under the bias field.
F11_shift_profile:  mean Dice and subject-level ECE of selected methods across all test conditions.
Colours: Okabe-Ito (colour-blind safe), fixed per method; methods are also distinguished by marker/line style.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

M = {  # name -> (label, colour, linestyle, marker)
    "seg_s42": ("Baseline", "#000000", "-", "o"),
    "seg_ts_s42": ("TS", "#E69F00", "--", "s"),
    "seg_edl_s42": ("EDL", "#009E73", "-.", "^"),
    "seg_de5": ("DE5", "#0072B2", ":", "D"),
    "seg_moddrop_s42": ("ModDrop", "#D55E00", "-", "v"),
    "swin_mcd_s42": ("Swin MCD", "#CC79A7", "--", "P"),
}
REG = ("WT", "TC", "ET")
COND = [("clean", "Clean"), ("noise-0.5", "Noise"), ("bias-0.6", "Bias"), ("lowres-5", "Thick 5"),
        ("raw-rbias-0.5", "Raw bias"), ("raw-rnoise-0.08", "Rician"), ("raw-motion-4", "Motion"),
        ("raw-ghost-0.6", "Ghosting"), ("miss-t2f", "−FLAIR"), ("miss-t1c", "−T1Gd"), ("ped", "PED"), ("men", "MEN")]


def case_file(cond, m):
    if cond == "clean":
        return Path(f"results/phase2/eval/{m}/test")
    for root in ("results/phase3/eval", "results/phase4/eval"):
        p = Path(root) / cond / m / "test"
        if (p / "cases.csv").exists():
            return p
    return None


def read_cases(d):
    rows = list(csv.DictReader(open(d / "cases.csv")))
    f = lambda k: np.array([float(r[k]) for r in rows])
    dice = np.mean([f(f"Dice_{r}") for r in REG], 0)
    u = np.mean([f(f"u_mean_roi_{r}") for r in REG], 0)
    ece = np.array([np.nanmean(f(f"ECE_roi_{r}")) for r in REG])     # region means, as in srbench.analyze
    return dice, u, ece


def rc_curve(conf, risk):
    o = np.argsort(-conf)
    r = risk[o]
    cov = np.arange(1, len(r) + 1) / len(r)
    return cov, np.cumsum(r) / np.arange(1, len(r) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    # ---------------- F10 ----------------
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.9), constrained_layout=True)
    for k, (cond, ttl) in enumerate((("clean", "Clean"), ("miss-t1c", "T1Gd missing"))):
        ax = axs[k]
        ax.plot([0, 1], [0, 1], color="#999999", lw=0.8)
        for m in ("seg_s42", "seg_ts_s42", "seg_edl_s42", "seg_de5"):
            d = case_file(cond, m)
            if d is None or not (d / "bins.json").exists():
                continue
            cnt, sc, sa = (np.array(v) for v in json.loads((d / "bins.json").read_text())["roi_ET"])
            nz = cnt > 0
            lab, col, ls, mk = M[m]
            ax.plot(sc[nz] / cnt[nz], sa[nz] / cnt[nz], ls=ls, marker=mk, ms=3, color=col, lw=1.2, label=lab)
        ax.set_title(f"Reliability, ET — {ttl}"); ax.set_xlabel("predicted probability"); ax.set_ylabel("observed frequency")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    axs[0].legend(frameon=False, fontsize=7, loc="upper left")
    for k, (cond, ttl) in enumerate((("clean", "Clean"), ("bias-0.6", "Bias field"))):
        ax = axs[2 + k]
        for m in ("seg_s42", "seg_edl_s42", "seg_de5", "swin_mcd_s42", "seg_moddrop_s42"):
            d = case_file(cond, m)
            if d is None:
                continue
            dice, u, _ = read_cases(d)
            cov, risk = rc_curve(-u, 1 - dice)
            lab, col, ls, mk = M[m]
            ax.plot(cov, risk, ls=ls, color=col, lw=1.2, label=f"{lab} (AURC {risk.mean():.3f})")
        ax.set_title(f"Risk–coverage — {ttl}"); ax.set_xlabel("coverage (cases kept)"); ax.set_ylabel("risk (1 − mean Dice)"); ax.set_ylim(0, 0.4)
        ax.legend(frameon=False, fontsize=6.5)
    fig.savefig(out / "F10_reliability_rc.pdf"); fig.savefig(out / "F10_reliability_rc.png", dpi=200)

    # ---------------- F11 ----------------
    fig, axs = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True, constrained_layout=True)
    x = np.arange(len(COND))
    width = 0.13
    for j, m in enumerate(M):
        lab, col, ls, mk = M[m]
        dv, ev = [], []
        for cond, _ in COND:
            d = case_file(cond, m)
            if d is None:
                dv.append(np.nan); ev.append(np.nan); continue
            dice, _, ece = read_cases(d)
            dv.append(dice.mean()); ev.append(100 * ece.mean())
        xs = x + (j - len(M) / 2 + 0.5) * width
        axs[0].plot(xs, dv, ls="none", marker=mk, ms=4.5, color=col, label=lab)
        axs[1].plot(xs, ev, ls="none", marker=mk, ms=4.5, color=col)
    axs[0].set_ylabel("mean Dice"); axs[1].set_ylabel("subject ECE (×100)")
    for ax in axs:
        ax.grid(axis="y", color="#dddddd", lw=0.6)
        for b in (3.5, 7.5, 9.5):
            ax.axvline(b, color="#bbbbbb", lw=0.6)
    axs[1].set_xticks(x); axs[1].set_xticklabels([c[1] for c in COND])
    axs[0].legend(ncol=6, frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(out / "F11_shift_profile.pdf"); fig.savefig(out / "F11_shift_profile.png", dpi=200)
    print("[fig_bench] saved to", out)


if __name__ == "__main__":
    main()
