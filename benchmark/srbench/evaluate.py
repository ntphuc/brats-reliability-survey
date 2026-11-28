"""Phase 2 reliability evaluation of MONAI checkpoints.

python -m srbench.evaluate --name seg_de5 --split test --ckpts r1/best.pt,r2/best.pt,... [--mode plain|mcd|tta]
       [--T 10] [--temps temps.json] [--fit-temps out.json] [--save-probs] [--max-cases N]

Methods (survey code in brackets):
  plain + 1 ckpt      single deterministic model                         (baseline)
  plain + M ckpts     deep ensemble, probability average                 [A3]
  mcd                 MC dropout, T stochastic passes per ckpt           [A2]
  tta                 8 flip combinations per ckpt                       [I1]
  --temps             per-region temperature scaling fitted on VAL       [I2]
  (edl checkpoints)   evidential Beta head, vacuity = 2/(alpha+beta)     [A4]
  tent                episodic TENT: per case, --tent-steps Adam steps on norm affine params
                      minimising the voxel entropy of random crops; weights restored per case [I3]
  medsam              MedSAM ViT-B, 2D slice-wise, oracle box prompts, K perturbed prompts (srbench.medsam) [E1]
  --conf-stats        write conf_stats.npz (per-case p histograms) for srbench.conformal         [I4]
Outputs  <out>/<name>/<split>/: cases.csv, summary.json, bins.json (reliability diagrams),
         probs/<case>.npz (uint8 mean prob + uint8 MI/vacuity) with --save-probs.
Calibration is computed per region on (a) all brain voxels and (b) an ROI = brain ∩ dilate(GT ∪ pred, 5 vox),
dataset-level (pooled bins) and subject-level (mean of per-case ECE). Uncertainty u = binary entropy of the mean
probability normalised to [0, 100] (QU-BraTS convention); MI (epistemic) when >1 sample.

Phase 3 test-time shifts (--shift, applied to the z-scored input; brain mask and labels are unchanged):
  miss:<m>[+<m>]  missing sequence(s) set to 0 (= the training-time modality-dropout convention), m in MODS
  noise:<s>       additive Gaussian noise, std s (z-score units) on brain voxels
  bias:<a>        smooth multiplicative bias field exp(a*f), f in [-1, 1] from a random 4^3 grid (trilinear),
                  applied to intensities offset by +3 sd so that they are positive
  lowres:<k>      thick axial slices: average k slices along z, then trilinear upsampling back to 1 mm
Noise and bias fields are seeded per case (crc32 of the case id), so every method sees the same corruption.
"""
import argparse
import csv
import json
import math
import os
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import MODS, REGIONS
from .data import VolumeDataset, seg_to_regions
from .losses import edl_params, n_outputs, to_prob
from .metrics import region_metrics
from .models import build_model

NB = 15                                   # ECE bins
QU_TAUS = (100, 75, 50, 25, 0)            # QU-BraTS uncertainty thresholds (keep voxels with u <= tau)
T_GRID = torch.exp(torch.linspace(math.log(0.25), math.log(8.0), 61))
LN2 = math.log(2.0)
FLIPS = [tuple(d for d, b in zip((2, 3, 4), bits) if b) for bits in np.ndindex(2, 2, 2)]


def load_member(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    args = ck["args"]
    loss = args.get("loss", "dicece")
    m = build_model(args["model"], args.get("dropout", 0.1), out_channels=n_outputs(loss))
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), loss, args


def enable_dropout(model):
    n = 0
    for mod in model.modules():
        if isinstance(mod, (torch.nn.Dropout, torch.nn.Dropout2d, torch.nn.Dropout3d)) and mod.p > 0:
            mod.train(); n += 1
    return n


def bin_entropy(p):
    p = p.clamp(1e-6, 1 - 1e-6)
    return -(p * p.log() + (1 - p) * (1 - p).log())


@torch.no_grad()
def forward(model, x, patch, sw_batch=4, overlap=0.5):
    from monai.inferers import sliding_window_inference
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return sliding_window_inference(x, patch, sw_batch, model, overlap=overlap, mode="gaussian").float()


def dilate(mask, r):
    m = mask.float()[None, None]
    return (F.max_pool3d(m, 2 * r + 1, stride=1, padding=r)[0, 0] > 0)


def ece_bins(p, y):
    """p, y: 1-D tensors. Returns (count, sum_conf, sum_acc) per bin as float64 numpy arrays."""
    idx = torch.clamp((p * NB).long(), max=NB - 1)
    cnt = torch.bincount(idx, minlength=NB).double()
    sc = torch.bincount(idx, weights=p.double(), minlength=NB)
    sa = torch.bincount(idx, weights=y.double(), minlength=NB)
    return cnt.cpu().numpy(), sc.cpu().numpy(), sa.cpu().numpy()


def apply_shift(x, spec, brain, cid):
    """x: (1, C, X, Y, Z) z-scored input on the GPU; brain: (X, Y, Z) bool. Returns a shifted copy."""
    if not spec or spec == "none":
        return x
    kind, _, val = spec.partition(":")
    g = torch.Generator(device=x.device)
    g.manual_seed(zlib.crc32(cid.encode()))
    bm = brain.float()
    x = x.clone()
    if kind == "miss":
        for mname in val.split("+"):
            x[:, MODS.index(mname)] = 0.0
    elif kind == "noise":
        x = x + float(val) * torch.randn(x.shape, generator=g, device=x.device) * bm
    elif kind == "bias":
        coarse = torch.rand((1, 1, 4, 4, 4), generator=g, device=x.device) * 2 - 1
        f = F.interpolate(coarse, size=tuple(x.shape[2:]), mode="trilinear", align_corners=True)
        f = f / f.abs().amax().clamp(min=1e-6)
        x = ((x + 3.0) * torch.exp(float(val) * f) - 3.0) * bm
    elif kind == "lowres":
        k = int(val)
        xp = F.avg_pool3d(x, (1, 1, k), stride=(1, 1, k), ceil_mode=True)
        x = F.interpolate(xp, size=tuple(x.shape[2:]), mode="trilinear", align_corners=False) * bm
    else:
        raise ValueError(f"unknown shift {spec}")
    return x


RAW_SHIFTS = ("rbias", "rnoise", "motion", "ghost")


def raw_shift(spec, cid, raw_dir, cache, brain_shape):
    """Physically motivated artefacts applied to the RAW intensities (cropped exactly like the cache), then
    re-normalised as in srbench.data.preprocess_case (z-score on the original brain mask, background 0).
      rbias:<c>   multiplicative polynomial bias field (TorchIO BiasField, order 3, coefficients U(-c, c)),
                  one field shared by the four sequences (same receive coil)
      rnoise:<s>  Rician noise, sigma = s * mean brain intensity of each sequence
      motion:<d>  rigid motion in k-space (TorchIO RandomMotion, degrees = translation(mm) = d, 2 movements),
                  independent per sequence (sequences are acquired separately)
      ghost:<i>   k-space ghosting (TorchIO RandomGhosting, 4-6 ghosts, intensity i), per sequence
    Seeded per case (crc32), so every method sees the same corruption."""
    import nibabel as nib
    import torchio as tio
    kind, _, val = spec.partition(":")
    v = float(val)
    meta = json.loads((Path(cache) / f"{cid}_meta.json").read_text())
    sl = tuple(slice(a, b) for a, b in zip(meta["bbox_lo"], meta["bbox_hi"]))
    img = np.stack([np.asarray(nib.load(str(Path(raw_dir) / cid / f"{cid}-{m}.nii.gz")).dataobj,
                               dtype=np.float32)[sl] for m in MODS])
    assert img.shape[1:] == tuple(brain_shape), f"{cid}: raw crop {img.shape} != cache {brain_shape}"
    brain = (img != 0).any(0)
    seed = zlib.crc32(cid.encode())
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if kind == "rbias":
        img = tio.RandomBiasField(coefficients=v, order=3)(tio.ScalarImage(tensor=torch.from_numpy(img))).data.numpy()
    elif kind == "rnoise":
        for c in range(4):
            s = v * img[c][brain].mean()
            n1, n2 = rng.normal(0, s, img[c].shape), rng.normal(0, s, img[c].shape)
            img[c] = np.sqrt((img[c] + n1) ** 2 + n2 ** 2).astype(np.float32)
    elif kind in ("motion", "ghost"):
        tr = (tio.RandomMotion(degrees=v, translation=v, num_transforms=2) if kind == "motion"
              else tio.RandomGhosting(num_ghosts=(4, 6), intensity=(v, v)))
        for c in range(4):
            torch.manual_seed(seed + c)
            img[c] = tr(tio.ScalarImage(tensor=torch.from_numpy(img[c:c + 1].copy()))).data.numpy()[0]
    else:
        raise ValueError(spec)
    for c in range(4):
        b = img[c][brain]
        img[c] = (img[c] - b.mean()) / (b.std() + 1e-8)
        img[c][~brain] = 0.0
    return torch.from_numpy(img.astype(np.float16).astype(np.float32))[None]


NORM_TYPES = (torch.nn.GroupNorm, torch.nn.BatchNorm3d, torch.nn.InstanceNorm3d, torch.nn.LayerNorm)
NC = 1000                                 # Phase 4: probability-histogram bins for conformal analysis


def tent_setup(model):
    """TENT [Wang et al. 2021]: only the affine parameters of normalisation layers are adapted."""
    for q in model.parameters():
        q.requires_grad_(False)
    params = []
    for mod in model.modules():
        if isinstance(mod, NORM_TYPES):
            for q in mod.parameters():
                q.requires_grad_(True); params.append(q)
    assert params, "TENT: no normalisation layer with affine parameters"
    return params, {k: v.detach().clone() for k, v in model.state_dict().items()}


def tent_adapt(model, params, x, brain, steps, lr, patch, cid):
    """Episodic TENT on one volume: minimise the mean binary entropy of the sigmoid outputs on brain voxels
    of random crops (<= patch, multiple of 16 voxels). The caller restores the original weights per case."""
    g = torch.Generator()
    g.manual_seed(zlib.crc32(cid.encode()))
    opt = torch.optim.Adam(params, lr=lr)
    shape = x.shape[2:]
    losses = []
    for _ in range(steps):
        sl = []
        for d in shape:
            c = min(patch, d - d % 16)
            s0 = int(torch.randint(0, d - c + 1, (1,), generator=g))
            sl.append(slice(s0, s0 + c))
        xc = x[:, :, sl[0], sl[1], sl[2]]
        bc = brain[sl[0], sl[1], sl[2]].float()
        with torch.enable_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(xc)
            h = bin_entropy(torch.sigmoid(z.float()))[0]
            loss = (h * bc).sum() / (3.0 * bc.sum() + 1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        losses.append(float(loss))
    return losses


def ece_from_bins(cnt, sc, sa):
    n = cnt.sum()
    if n == 0:
        return float("nan")
    nz = cnt > 0
    return float(np.sum(np.abs(sa[nz] - sc[nz])) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--ckpts", required=True, help="comma-separated best.pt paths (M>1 = ensemble)")
    ap.add_argument("--mode", default="plain", choices=["plain", "mcd", "tta", "tent", "medsam"])
    ap.add_argument("--T", type=int, default=10, help="MC-dropout passes per member")
    ap.add_argument("--temps", default=None, help="json {WT: T, TC: T, ET: T} -> temperature scaling")
    ap.add_argument("--fit-temps", default=None, help="write per-region NLL-optimal temperatures (single plain ckpt)")
    ap.add_argument("--save-probs", action="store_true")
    ap.add_argument("--max-cases", type=int, default=0)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--out", default="results/phase2/eval")
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--roi", type=int, default=5)
    ap.add_argument("--shift", default="none", help="test-time shift, see module docstring")
    ap.add_argument("--tent-steps", type=int, default=10, help="TENT: entropy-minimisation steps per case (episodic)")
    ap.add_argument("--tent-lr", type=float, default=1e-4, help="TENT: Adam learning rate for the norm-layer affine params")
    ap.add_argument("--conf-stats", action="store_true", help="Phase 4: save per-case probability histograms for conformal analysis")
    ap.add_argument("--medsam-id", default="wanglab/medsam-vit-base", help="E1: HF model id (oracle-box prompts)")
    ap.add_argument("--medsam-k", type=int, default=5, help="E1: number of (perturbed) box prompts")
    ap.add_argument("--medsam-auto", default=None,
                    help="E1: checkpoint whose predicted regions give the box prompts (non-oracle MedSAM)")
    ap.add_argument("--raw-dir", default=os.environ.get("GLI_RAW", ""),
                    help="raw BraTS case folders, needed for rbias/rnoise/motion/ghost shifts")
    a = ap.parse_args()

    out = Path(a.out) / a.name / a.split
    if (out / "summary.json").exists():
        print(f"[skip] {out} done"); return
    out.mkdir(parents=True, exist_ok=True)
    if a.save_probs:
        (out / "probs").mkdir(exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    patch = (a.patch,) * 3
    ids = json.loads(Path(a.split_file).read_text())[a.split]
    if a.max_cases:
        ids = ids[: a.max_cases]

    msam = None
    if a.mode == "medsam":                  # E1 foundation-model baseline, no checkpoint (srbench.medsam)
        from .medsam import MedSAM
        msam = MedSAM(a.medsam_id, device, K=a.medsam_k)
        members, loss = [], "medsam"
        prompter = load_member(a.medsam_auto, device) if a.medsam_auto else None
    else:
        members = [load_member(p, device) for p in a.ckpts.split(",")]
        losses = {m[1] for m in members}
        assert len(losses) == 1, f"mixed losses in ensemble: {losses}"
        loss = losses.pop()
    is_edl = loss == "edl"
    n_drop = [enable_dropout(m[0]) for m in members] if a.mode == "mcd" else [0]
    if a.mode == "mcd":
        assert min(n_drop) > 0, "MC dropout requested but model has no active dropout layer"
    tent = a.mode == "tent"
    if tent:
        assert len(members) == 1 and not is_edl, "TENT: single sigmoid checkpoint only"
        tent_params, tent_orig = tent_setup(members[0][0])
    CS = {"h1": [], "h0": [], "h0roi": [], "case": []}   # Phase 4 conformal statistics
    temp = None
    if a.temps:
        tj = json.loads(Path(a.temps).read_text())
        temp = torch.tensor([tj[r] for r in REGIONS], device=device)
    fit = a.fit_temps is not None
    if fit:
        assert len(members) == 1 and a.mode == "plain" and not is_edl and temp is None
        nll_grid = torch.zeros(len(T_GRID), 3, dtype=torch.float64, device=device)
        n_vox = torch.zeros(3, dtype=torch.float64, device=device)
        tg = T_GRID.to(device)

    info = {"args": vars(a), "loss": loss, "n_members": len(members), "dropout_layers": n_drop,
            "model": members[0][2]["model"] if members else "medsam", "started": time.strftime("%F %T")}
    G = {k: [np.zeros(NB), np.zeros(NB), np.zeros(NB)] for k in [f"{s}_{r}" for s in ("brain", "roi") for r in REGIONS]}
    rows = []
    t_all = time.time()
    for ci, (cid, x, yseg) in enumerate(DataLoader(VolumeDataset(a.cache, ids), batch_size=None, num_workers=int(os.environ.get("SR_EVAL_WORKERS", "0")))):
        t0 = time.time()
        x = x[None].to(device)
        y = torch.from_numpy(seg_to_regions(yseg.numpy())).to(device).float()     # (3, X, Y, Z)
        brain = (x[0] != 0).any(0)
        if a.shift.split(":")[0] in RAW_SHIFTS:
            x = raw_shift(a.shift, cid, a.raw_dir, a.cache, brain.shape).to(device)
        else:
            x = apply_shift(x, a.shift, brain, cid)
        s_p = torch.zeros_like(y); s_h = torch.zeros_like(y); s_vac = torch.zeros_like(y); S = 0
        tent_loss = None
        samp = []                         # binary prediction of every sample (member / MC pass / flip)
        for model, _, _ in members:
            if tent:
                model.load_state_dict(tent_orig)
                tent_loss = tent_adapt(model, tent_params, x, brain, a.tent_steps, a.tent_lr, a.patch, cid)
            if a.mode == "tta":
                variants = FLIPS
            elif a.mode == "mcd":
                variants = [()] * a.T
            else:
                variants = [()]
            for fl in variants:
                xi = torch.flip(x, fl) if fl else x
                z = forward(model, xi, patch)
                if fl:
                    z = torch.flip(z, fl)
                if fit:
                    zz = z[0]
                    for ti, tv in enumerate(tg):
                        bce = F.binary_cross_entropy_with_logits(zz / tv, y, reduction="none")
                        nll_grid[ti] += (bce * brain).flatten(1).sum(1).double()
                    n_vox += brain.sum().double()
                p = to_prob(z, loss, temp)[0]
                if is_edl:
                    al, be = edl_params(z)
                    s_vac += (2.0 / (al + be))[0]
                s_p += p; s_h += bin_entropy(p); S += 1
                samp.append(p > 0.5)
        if msam is not None:
            if prompter is not None:          # non-oracle: boxes from the baseline's predicted regions
                pm, pl, _ = prompter
                ymask = (to_prob(forward(pm, x, patch), pl)[0] > 0.5).float()
            else:                             # oracle: boxes from the reference regions
                ymask = y
            for pk in msam.predict(x, ymask, brain, cid):
                s_p += pk; s_h += bin_entropy(pk); S += 1
        p = s_p / S
        H = bin_entropy(p)
        MI = (H - s_h / S).clamp(min=0) if S > 1 else None
        u = 100.0 * H / LN2                                            # QU-BraTS-style uncertainty in [0, 100]
        pred = p > 0.5
        row = {"case": cid}
        row.update(region_metrics(pred.cpu().numpy(), y.bool().cpu().numpy()))
        for i, r in enumerate(REGIONS):
            pi, yi = p[i], y[i]
            roi = brain & dilate(pred[i] | y[i].bool(), a.roi)
            for sname, msk in (("brain", brain), ("roi", roi)):
                pv, yv = pi[msk], yi[msk]
                if pv.numel() == 0:
                    row[f"ECE_{sname}_{r}"] = row[f"Brier_{sname}_{r}"] = row[f"NLL_{sname}_{r}"] = float("nan")
                    continue
                cnt, sc, sa = ece_bins(pv, yv)
                for k, v in zip(G[f"{sname}_{r}"], (cnt, sc, sa)):
                    k += v
                row[f"ECE_{sname}_{r}"] = ece_from_bins(cnt, sc, sa)
                row[f"Brier_{sname}_{r}"] = float(((pv - yv) ** 2).mean())
                row[f"NLL_{sname}_{r}"] = float(F.binary_cross_entropy(pv.clamp(1e-6, 1 - 1e-6), yv))
            # case-level uncertainty scores (for failure detection / risk-coverage in analysis)
            pr_roi = brain & dilate(pred[i], a.roi)
            row[f"u_mean_roi_{r}"] = float(u[i][pr_roi].mean()) if pr_roi.any() else 0.0
            row[f"u_sum_norm_{r}"] = float(H[i][brain].sum() / (pred[i].sum() + 1.0))
            if MI is not None:
                row[f"mi_mean_roi_{r}"] = float(MI[i][pr_roi].mean()) if pr_roi.any() else 0.0
            if is_edl:
                vac = s_vac[i] / S
                row[f"vac_mean_roi_{r}"] = float(vac[pr_roi].mean()) if pr_roi.any() else 0.0
            if len(samp) > 1:
                # pairwise Dice between sample predictions (Roy et al. 2019; Zenk et al. 2025): agreement in [0,1],
                # empty-vs-empty counts as 1
                ds = []
                for j in range(len(samp)):
                    for k in range(j + 1, len(samp)):
                        a_, b_ = samp[j][i], samp[k][i]
                        den = (a_.sum() + b_.sum()).item()
                        ds.append(1.0 if den == 0 else 2.0 * (a_ & b_).sum().item() / den)
                row[f"pdice_{r}"] = float(np.mean(ds))
            # QU-BraTS filtering curves: keep voxels with u <= tau
            tp0 = (pred[i] & y[i].bool()).sum().item(); tn0 = (~pred[i] & ~y[i].bool() & brain).sum().item()
            for tau in QU_TAUS:
                keep = (u[i] <= tau) if tau < 100 else torch.ones_like(pred[i])
                pk, gk = pred[i] & keep, y[i].bool() & keep
                den = pk.sum().item() + gk.sum().item()
                row[f"qu_dice_{tau}_{r}"] = 1.0 if den == 0 else 2.0 * (pk & gk).sum().item() / den
                row[f"qu_ftp_{tau}_{r}"] = 0.0 if tp0 == 0 else (tp0 - (pk & y[i].bool()).sum().item()) / tp0
                tnk = (~pred[i] & ~y[i].bool() & brain & keep).sum().item()
                row[f"qu_ftn_{tau}_{r}"] = 0.0 if tn0 == 0 else (tn0 - tnk) / tn0
        if a.conf_stats:
            # histograms of p (NC bins on [0,1]) for y=1 / y=0 brain voxels and y=0 ROI voxels, per region
            hb = lambda v: torch.histc(v.float(), bins=NC, min=0.0, max=1.0).to(torch.int64).cpu().numpy()
            h1, h0, h0r = [], [], []
            for i in range(3):
                yb = y[i].bool()
                roi = brain & dilate(pred[i] | yb, a.roi)
                h1.append(hb(p[i][brain & yb])); h0.append(hb(p[i][brain & ~yb])); h0r.append(hb(p[i][roi & ~yb]))
            CS["h1"].append(np.stack(h1)); CS["h0"].append(np.stack(h0)); CS["h0roi"].append(np.stack(h0r))
            CS["case"].append(cid)
        if tent_loss is not None:
            row["tent_loss_first"] = tent_loss[0]; row["tent_loss_last"] = tent_loss[-1]
        row["sec"] = round(time.time() - t0, 2)
        row["n_forward"] = S
        rows.append(row)
        if a.save_probs:
            d = {"p": (p * 255).round().to(torch.uint8).cpu().numpy()}
            if MI is not None:
                d["mi"] = (MI / LN2 * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            if is_edl:
                d["vac"] = ((s_vac / S) * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            np.savez_compressed(out / "probs" / f"{cid}.npz", **d)
        if ci % 25 == 0:
            print(f"[{a.name}/{a.split}] {ci + 1}/{len(ids)} {cid} Dice={[round(row[f'Dice_{r}'], 3) for r in REGIONS]} "
                  f"ECE_roi={[round(row[f'ECE_roi_{r}'], 4) for r in REGIONS]} {row['sec']}s", flush=True)

    with open(out / "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    summ = {"name": a.name, "split": a.split, "n": len(rows), "loss": loss, "mode": a.mode,
            "n_members": len(members), "n_forward": rows[0]["n_forward"],
            "sec_per_case": float(np.mean([r["sec"] for r in rows])), "wall_min": round((time.time() - t_all) / 60, 1)}
    num = [k for k in rows[0] if k not in ("case",) and isinstance(rows[0][k], (int, float))]
    for k in num:
        v = np.array([r[k] for r in rows], dtype=float)
        summ[f"mean_{k}"] = float(np.nanmean(v))
    for k, (cnt, sc, sa) in G.items():
        summ[f"ECEds_{k}"] = ece_from_bins(cnt, sc, sa)      # dataset-level (pooled) ECE
    summ["Dice_mean"] = float(np.mean([summ[f"mean_Dice_{r}"] for r in REGIONS]))
    (out / "bins.json").write_text(json.dumps({k: [v.tolist() for v in b] for k, b in G.items()}))
    if a.conf_stats:
        np.savez_compressed(out / "conf_stats.npz", h1=np.stack(CS["h1"]).astype(np.int32),
                            h0=np.stack(CS["h0"]).astype(np.int64), h0roi=np.stack(CS["h0roi"]).astype(np.int32),
                            case=np.array(CS["case"]))
    (out / "summary.json").write_text(json.dumps({**info, **summ}, indent=1))
    if fit:
        best = {r: float(T_GRID[int(torch.argmin(nll_grid[:, i] / n_vox[i]))]) for i, r in enumerate(REGIONS)}
        Path(a.fit_temps).write_text(json.dumps(best))
        print("[fit-temps]", best, flush=True)
    print("[done]", json.dumps({k: summ[k] for k in summ if k.startswith(("Dice_mean", "ECEds_roi", "wall"))}), flush=True)


if __name__ == "__main__":
    main()
