"""Figure F4 -- one representative BraTS 2023-GLI test case: inputs, reference, and the missing-T1Gd failure.

python -m srbench.fig_case --cache C --split-file S --base B.pt --moddrop M.pt --p2 results/phase2/eval \
       --p3 results/phase3/eval --out results/figures/F4_case
Case selection is automatic and NOT cherry-picked: among test cases with a non-empty ET, the case whose
(baseline ET Dice, baseline ET Dice without T1Gd, ModDrop ET Dice without T1Gd) is closest (L2) to the
per-column medians. Slice = axial slice with the largest reference ET area.
Row 1: T1, T1Gd, T2, FLAIR, reference.  Row 2: baseline (all sequences), baseline (T1Gd missing),
ModDrop (T1Gd missing), ET uncertainty (binary entropy) of baseline and ModDrop without T1Gd.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .data import VolumeDataset, seg_to_regions
from .evaluate import apply_shift, bin_entropy, forward, load_member
from .losses import to_prob

COL = {"NCR": (0.0, 0.447, 0.698), "ED": (0.941, 0.894, 0.259), "ET": (0.835, 0.369, 0.0)}   # Okabe-Ito


def read(p):
    with open(p) as f:
        return {r["case"]: r for r in csv.DictReader(f)}


def labels_from_regions(reg):
    """reg: (3, X, Y) bool WT, TC, ET -> int map 0 bg, 1 NCR, 2 ED, 3 ET."""
    wt, tc, et = reg
    lab = np.zeros(wt.shape, np.uint8)
    lab[wt & ~tc] = 2; lab[tc & ~et] = 1; lab[et] = 3
    return lab


def overlay(ax, img, lab, title):
    ax.imshow(img.T, cmap="gray", origin="lower", vmin=0, vmax=1)
    rgba = np.zeros(lab.T.shape + (4,))
    for v, k in ((1, "NCR"), (2, "ED"), (3, "ET")):
        rgba[lab.T == v] = (*COL[k], 0.55)
    ax.imshow(rgba, origin="lower")
    ax.set_title(title, fontsize=8); ax.axis("off")


def norm(v, brain):
    lo, hi = np.percentile(v[brain], [0.5, 99.5])
    return np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1) * brain


def main():
    ap = argparse.ArgumentParser()
    for k in ("cache", "split-file", "base", "moddrop", "p2", "p3", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    full = read(Path(a.p2) / "seg_s42/test/cases.csv")
    miss = read(Path(a.p3) / "miss-t1c/seg_s42/test/cases.csv")
    md = read(Path(a.p3) / "miss-t1c/seg_moddrop_s42/test/cases.csv")
    ids = [c for c in full if c in miss and c in md]
    M = np.array([[float(full[c]["Dice_ET"]), float(miss[c]["Dice_ET"]), float(md[c]["Dice_ET"])] for c in ids])
    hd = np.array([float(full[c]["HD95_ET"]) for c in ids])
    ok = np.isfinite(M).all(1) & (hd > 0)                     # non-empty ET (empty ET scores HD95 0 by convention)
    med = np.median(M[ok], 0)
    d = np.where(ok, np.linalg.norm(M - med, axis=1), np.inf)
    cid = ids[int(np.argmin(d))]
    print(f"[fig] medians {np.round(med, 3).tolist()} -> {cid} {np.round(M[int(np.argmin(d))], 3).tolist()}")

    dev = torch.device("cuda")
    ds = VolumeDataset(a.cache, [cid])
    _, x, yseg = ds[0]
    x = x[None].to(dev)
    y = seg_to_regions(yseg.numpy()).astype(bool)
    brain_t = (x[0] != 0).any(0)
    xm = apply_shift(x, "miss:t1c", brain_t, cid)
    out = {}
    for tag, ck, inp in (("base_full", a.base, x), ("base_miss", a.base, xm), ("md_miss", a.moddrop, xm)):
        model, loss, _ = load_member(ck, dev)
        out[tag] = to_prob(forward(model, inp, (128,) * 3), loss)[0].cpu().numpy()
        del model
    brain = brain_t.cpu().numpy()
    z = int(np.argmax(y[2].sum((0, 1))))
    xs = x[0, :, :, :, z].cpu().numpy()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 5, figsize=(10, 4.4), constrained_layout=True)
    for j, nm in enumerate(("T1", "T1Gd", "T2", "FLAIR")):
        axs[0, j].imshow(norm(xs[j], brain[:, :, z]).T, cmap="gray", origin="lower"); axs[0, j].axis("off")
        axs[0, j].set_title(nm, fontsize=8)
    flair = norm(xs[3], brain[:, :, z])
    overlay(axs[0, 4], flair, labels_from_regions(y[:, :, :, z]), "Reference")

    def dsc(p, r):
        a_, b_ = p > 0.5, y[r]
        s = a_.sum() + b_.sum()
        return 1.0 if s == 0 else 2 * (a_ & b_).sum() / s

    for j, (tag, ttl) in enumerate((("base_full", "Baseline, all sequences"), ("base_miss", "Baseline, T1Gd missing"),
                                    ("md_miss", "ModDrop, T1Gd missing"))):
        p = out[tag]
        overlay(axs[1, j], flair, labels_from_regions(p[:, :, :, z] > 0.5), f"{ttl}\nET Dice {dsc(p[2], 2):.2f}")
    for j, (tag, ttl) in enumerate((("base_miss", "Baseline, T1Gd missing"), ("md_miss", "ModDrop, T1Gd missing"))):
        h = bin_entropy(torch.from_numpy(out[tag][2, :, :, z])).numpy() / np.log(2)
        axs[1, 3 + j].imshow(flair.T, cmap="gray", origin="lower", vmin=0, vmax=1)
        im = axs[1, 3 + j].imshow(np.ma.masked_less(h, 0.02).T, cmap="magma", origin="lower", vmin=0, vmax=1, alpha=0.9)
        axs[1, 3 + j].set_title(f"ET uncertainty\n{ttl}", fontsize=8); axs[1, 3 + j].axis("off")
    fig.colorbar(im, ax=axs[1, 4], shrink=0.7, label="entropy (bits)")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=COL[k], label=k) for k in ("NCR", "ED", "ET")], loc="lower center",
               ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.05))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out + ".pdf", bbox_inches="tight"); fig.savefig(a.out + ".png", dpi=200, bbox_inches="tight")
    Path(a.out + ".json").write_text(json.dumps({"case": cid, "slice_z": z, "medians": med.tolist(),
                                                 "dice_et": M[int(np.argmin(d))].tolist()}))
    print("[fig] saved", a.out)


if __name__ == "__main__":
    main()
