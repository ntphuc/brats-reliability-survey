#!/usr/bin/env python3
"""Survey landscape figures from the coded corpus (outputs of code_corpus.py).

F6_trends      (a) included primary studies per year; (b) % of each year's papers using >=1 method of each tier
F7_maturity    maturity map: popularity (n papers) x trend (Poisson IRR of share per year, 95% CI)
F8_gaps        gap matrix: family x {reliability goal, shift evaluated, reliability metric} (full-text coded)
Vector PDF + 600 dpi PNG, 8 pt, Okabe-Ito colours, one fixed colour + marker per tier.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TIERS = {"D": "Data", "A": "Architecture", "T": "Training", "I": "Inference / post-hoc", "E": "Emerging"}
COL = {"D": "#E69F00", "A": "#0072B2", "T": "#009E73", "I": "#D55E00", "E": "#CC79A7"}  # Okabe-Ito
MRK = {"D": "s", "A": "o", "T": "^", "I": "D", "E": "P"}
LS = {"D": (0, (4, 1.5)), "A": "-", "T": (0, (1.5, 1.2)), "I": (0, (6, 1.5, 1.5, 1.5)), "E": "-"}
GOAL_NAME = {"G1": "Uncertainty", "G2": "Calibration", "G3": "Artefacts", "G4": "Missing modality",
             "G5": "Domain / population shift", "G6": "Failure detection / QC", "G7": "Label uncertainty"}
SHIFT_NAME = {"artefact": "Artefacts", "missing_mod": "Missing modality", "population": "Population",
              "scanner_site": "Scanner / site", "synthetic_ood": "OOD"}
INK, MUTED, GRID = "#1a1a1a", "#555555", "#d9d9d9"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
    "text.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
    "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False,
})
MM = 1 / 25.4


def save(fig, out, name):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 600})):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)


def load(d):
    stats = json.loads((d / "stats.json").read_text())
    rows = list(csv.DictReader(open(d / "extraction_auto.csv", encoding="utf-8")))
    return stats, rows


def fig_trends(stats, rows, out, y0, y1):
    prim = [r for r in rows if r["paper_type"] == "primary"]
    years = list(range(y0, y1 + 1))
    n = Counter(int(r["year"]) for r in prim)
    tier_year = defaultdict(Counter)
    for r in prim:
        tiers = {f[0] for f in r["families_ta"].split(";") if f}
        for t in tiers:
            tier_year[t][int(r["year"])] += 1
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(190 * MM, 62 * MM), gridspec_kw={"width_ratios": [1, 1.6], "wspace": 0.28})
    ys = np.array(years)
    a1.bar(ys, [n[y] for y in years], width=0.7, color="#7f7f7f", edgecolor="white", linewidth=0.4)
    for y in years:
        a1.text(y, n[y] + 2, str(n[y]), ha="center", va="bottom", fontsize=6, color=MUTED)
    a1.set_xticks(ys[::2] if len(ys) > 8 else ys)
    a1.set_ylabel("Included primary studies")
    a1.set_title("(a) Included studies per year", loc="left")
    a1.grid(axis="y", color=GRID, linewidth=0.4)
    a1.set_axisbelow(True)
    a1.text(0.02, 0.97, f"N = {sum(n[y] for y in years)}\n(2026: to 15 Nov)", transform=a1.transAxes,
            va="top", fontsize=6.5, color=MUTED)

    ok = [y for y in years if n[y] >= 10]
    for t in TIERS:
        sh = [100 * tier_year[t][y] / n[y] for y in ok]
        a2.plot(ok, sh, color=COL[t], linestyle=LS[t], linewidth=1.4, marker=MRK[t], markersize=3.6,
                markeredgecolor="white", markeredgewidth=0.5, label=TIERS[t])
        a2.annotate(TIERS[t], (ok[-1], sh[-1]), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=6.5, color=INK)
    a2.set_xlim(ok[0] - 0.3, ok[-1] + 2.6)
    a2.set_xticks(ok)
    a2.set_ylabel("Papers using ≥1 method of the tier (%)")
    a2.set_title(f"(b) Share of each intervention tier per year (years with ≥10 papers)", loc="left")
    a2.grid(axis="y", color=GRID, linewidth=0.4)
    a2.set_axisbelow(True)
    a2.legend(frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.14), handlelength=2.4, columnspacing=1.2)
    save(fig, out, "F6_trends")


def fig_maturity(stats, out):
    fam = {k: v for k, v in stats["families"].items() if v["poisson"] and v["n_ta"] >= 8}
    fig, ax = plt.subplots(figsize=(190 * MM, 105 * MM))
    xs = np.array([v["n_ta"] for v in fam.values()])
    xmed = float(np.median(xs))
    ax.axhline(1.0, color=MUTED, linewidth=0.6, linestyle=(0, (3, 2)))
    ax.axvline(xmed, color=MUTED, linewidth=0.6, linestyle=(0, (3, 2)))
    for k, v in fam.items():
        p, t = v["poisson"], v["tier"]
        ax.errorbar(v["n_ta"], p["irr"], yerr=[[p["irr"] - p["lo"]], [p["hi"] - p["irr"]]], fmt="none",
                    ecolor=COL[t], elinewidth=0.5, alpha=0.30, capsize=0, zorder=1)
        ax.scatter(v["n_ta"], p["irr"], s=34, marker=MRK[t], color=COL[t], edgecolors="white", linewidths=0.6, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(6, 260)
    ax.set_ylim(0.5, 3.4)
    from adjustText import adjust_text
    texts = [ax.text(v["n_ta"], v["poisson"]["irr"], f"{k} {v['name']}", fontsize=6, color=INK, zorder=4)
             for k, v in fam.items()]
    adjust_text(texts, x=[v["n_ta"] for v in fam.values()], y=[v["poisson"]["irr"] for v in fam.values()], ax=ax,
                expand=(1.15, 1.4), force_text=(0.4, 0.8), force_static=(0.3, 0.6), only_move={"text": "xy"},
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.4, shrinkA=0, shrinkB=3))
    ax.set_xlabel("Popularity: included studies using the family (log scale)")
    ax.set_ylabel("Trend: change in share per year (Poisson IRR, 95% CI, log scale)")
    xl = ax.get_xlim()
    kw = dict(fontsize=7, color=MUTED, fontweight="bold")
    ax.text(xl[1] * 0.97, ax.get_ylim()[1] * 0.93, "MAINSTREAM & GROWING", ha="right", va="top", **kw)
    ax.text(xl[0] * 1.05, ax.get_ylim()[1] * 0.93, "EMERGING", ha="left", va="top", **kw)
    ax.text(xl[1] * 0.97, ax.get_ylim()[0] * 1.08, "ESTABLISHED / SATURATING", ha="right", va="bottom", **kw)
    ax.text(xl[0] * 1.05, ax.get_ylim()[0] * 1.08, "NICHE / DECLINING", ha="left", va="bottom", **kw)
    ax.set_xticks([5, 10, 20, 50, 100, 200])
    ax.set_xticklabels(["5", "10", "20", "50", "100", "200"])
    ax.set_yticks([0.5, 0.75, 1, 1.5, 2, 3])
    ax.set_yticklabels(["0.5", "0.75", "1", "1.5", "2", "3"])
    ax.minorticks_off()
    hs = [plt.Line2D([], [], marker=MRK[t], color=COL[t], linestyle="none", markersize=5, markeredgecolor="white",
                     label=TIERS[t]) for t in TIERS]
    ax.legend(handles=hs, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.11))
    save(fig, out, "F7_maturity")


def fig_gaps(stats, rows, out):
    ft = [r for r in rows if r.get("ft_included") == "True" and r["paper_type"] == "primary"]
    fams = [k for k, v in stats["families"].items() if v["n_ft"] >= 5]
    cols = ([("G", g, GOAL_NAME[g]) for g in GOAL_NAME] + [("S", s, SHIFT_NAME[s]) for s in SHIFT_NAME] +
            [("M", m, m) for m in ["ECE", "Brier", "NLL", "QU-BraTS score", "AUROC/AUC", "AURC/risk-coverage",
                                   "Coverage", "Correlation unc-Dice"]])
    M = np.zeros((len(fams), len(cols)))
    N = []
    for i, f in enumerate(fams):
        sub = [r for r in ft if f in r["families_ft"].split(";")]
        N.append(len(sub))
        for j, (kind, key, _) in enumerate(cols):
            field = {"G": "goals", "S": "shift_eval", "M": "metrics_rel"}[kind]
            M[i, j] = 100 * sum(key in r[field].split(";") for r in sub) / max(1, len(sub))
    fig, ax = plt.subplots(figsize=(190 * MM, (28 + 5.2 * len(fams)) * MM))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(len(fams)):
        for j in range(len(cols)):
            v = M[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5.5, color="white" if v > 55 else INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c[2] for c in cols], rotation=45, ha="right")
    ax.set_yticks(range(len(fams)))
    ax.set_yticklabels([f"{f} {stats['families'][f]['name']} (n={N[i]})" for i, f in enumerate(fams)])
    for x in (len(GOAL_NAME) - 0.5, len(GOAL_NAME) + len(SHIFT_NAME) - 0.5):
        ax.axvline(x, color="white", linewidth=2)
    prev = None
    for i, f in enumerate(fams):
        if prev and f[0] != prev:
            ax.axhline(i - 0.5, color="white", linewidth=2)
        prev = f[0]
    for lbl, x in (("Reliability goal addressed", (len(GOAL_NAME) - 1) / 2),
                   ("Shift evaluated", len(GOAL_NAME) + (len(SHIFT_NAME) - 1) / 2),
                   ("Reliability metric reported", len(GOAL_NAME) + len(SHIFT_NAME) + 3.5)):
        ax.text(x, -0.9, lbl, ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("% of full-text studies of the family", fontsize=7)
    cb.outline.set_visible(False)
    save(fig, out, "F8_gaps")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="analysis/out")
    ap.add_argument("--out", default="analysis/figures")
    ap.add_argument("--y0", type=int, default=2015)
    ap.add_argument("--y1", type=int, default=2026)
    a = ap.parse_args()
    d, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stats, rows = load(d)
    fig_trends(stats, rows, out, a.y0, a.y1)
    fig_maturity(stats, out)
    fig_gaps(stats, rows, out)
    print("figures ->", out)


if __name__ == "__main__":
    main()
