"""Case discovery, patient-level split, preprocessing cache and patch datasets."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import MODS


# ----------------------------------------------------------------------------- discovery / split
def discover(root):
    """Case folders that contain all 4 modalities and a seg file."""
    root = Path(root)
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        files = [d / f"{d.name}-{m}.nii.gz" for m in MODS] + [d / f"{d.name}-seg.nii.gz"]
        if all(f.exists() for f in files):
            out.append(d.name)
    return out


def patient_id(case):
    """BraTS-GLI-00045-001 -> BraTS-GLI-00045 (last block = timepoint)."""
    return case.rsplit("-", 1)[0]


def make_split(cases, seed=42, n_val=125, n_test=251):
    """Patient-level split: all timepoints of a patient land in the same subset."""
    groups = {}
    for c in cases:
        groups.setdefault(patient_id(c), []).append(c)
    pids = sorted(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(pids)
    test, val, train = [], [], []
    for p in pids:
        if len(test) < n_test:
            test += groups[p]
        elif len(val) < n_val:
            val += groups[p]
        else:
            train += groups[p]
    split = {"train": sorted(train), "val": sorted(val), "test": sorted(test)}
    # leakage guard
    sets = {k: {patient_id(c) for c in v} for k, v in split.items()}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    return split


# ----------------------------------------------------------------------------- preprocessing
def preprocess_case(case_dir, out_dir, n_fg=3000, seed=0):
    """Crop to brain bbox, z-score each channel on brain voxels, cache as .npy (+ fg coords)."""
    import nibabel as nib

    case_dir, out_dir = Path(case_dir), Path(out_dir)
    case = case_dir.name
    ref = nib.load(str(case_dir / f"{case}-{MODS[0]}.nii.gz"))
    img = np.stack([np.asarray(nib.load(str(case_dir / f"{case}-{m}.nii.gz")).dataobj, dtype=np.float32) for m in MODS])
    seg = np.asarray(nib.load(str(case_dir / f"{case}-seg.nii.gz")).dataobj).astype(np.uint8)
    labels = sorted(int(v) for v in np.unique(seg))
    if not set(labels) <= {0, 1, 2, 3}:
        raise ValueError(f"{case}: unexpected labels {labels}")
    brain = (img != 0).any(0)
    idx = np.where(brain)
    lo = [int(i.min()) for i in idx]
    hi = [int(i.max()) + 1 for i in idx]
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    lost = int((seg > 0).sum() - (seg[sl] > 0).sum())
    img, seg, brain = img[(slice(None),) + sl], np.ascontiguousarray(seg[sl]), brain[sl]
    for c in range(img.shape[0]):
        v = img[c][brain]
        img[c] = (img[c] - v.mean()) / (v.std() + 1e-8)
        img[c][~brain] = 0.0
    np.save(out_dir / f"{case}_img.npy", img.astype(np.float16))
    np.save(out_dir / f"{case}_seg.npy", seg)
    rng = np.random.default_rng(seed)
    fg = {}
    for lab in (1, 2, 3):
        co = np.argwhere(seg == lab)
        if len(co) > n_fg:
            co = co[rng.choice(len(co), n_fg, replace=False)]
        fg[f"l{lab}"] = co.astype(np.int16)
    np.savez(out_dir / f"{case}_fg.npz", **fg)
    meta = {
        "case": case, "orig_shape": [int(s) for s in ref.shape[:3]], "bbox_lo": lo, "bbox_hi": hi,
        "crop_shape": list(seg.shape), "spacing": [float(z) for z in ref.header.get_zooms()[:3]],
        "affine": ref.affine.tolist(), "labels": labels,
        "voxels": {f"l{k}": int((seg == k).sum()) for k in (1, 2, 3)}, "tumour_voxels_outside_bbox": lost,
    }
    (out_dir / f"{case}_meta.json").write_text(json.dumps(meta))
    return meta


def seg_to_regions(seg):
    """uint8 labels -> (3, ...) bool regions WT, TC, ET."""
    return np.stack([seg > 0, (seg == 1) | (seg == 3), seg == 3])


# ----------------------------------------------------------------------------- datasets
class PatchDataset(Dataset):
    """Random patches with foreground oversampling + light augmentation (train only)."""

    def __init__(self, cache, ids, patch=(128, 128, 128), length=500, fg_prob=0.67, augment=True, moddrop=0.0):
        self.cache, self.ids, self.patch = Path(cache), list(ids), np.array(patch)
        self.length, self.fg_prob, self.augment = length, fg_prob, augment
        self.moddrop = moddrop  # T5: P(drop a random non-empty proper subset of the 4 sequences)
        self.rng = None

    def __len__(self):
        return self.length

    def _crop(self, arr, start):
        p = self.patch
        sl = tuple(slice(int(s), int(s) + int(q)) for s, q in zip(start, p))
        out = np.asarray(arr[(Ellipsis,) + sl])
        pad = [(0, 0)] * (out.ndim - 3) + [(0, int(q) - n) for q, n in zip(p, out.shape[-3:])]
        if any(b for _, b in pad):
            out = np.pad(out, pad)
        return out

    def __getitem__(self, _):
        if self.rng is None:
            self.rng = np.random.default_rng(torch.initial_seed() % 2**32)
        rng = self.rng
        cid = self.ids[rng.integers(len(self.ids))]
        img = np.load(self.cache / f"{cid}_img.npy", mmap_mode="r")
        seg = np.load(self.cache / f"{cid}_seg.npy", mmap_mode="r")
        shape = np.array(seg.shape)
        center = None
        if rng.random() < self.fg_prob:
            fg = np.load(self.cache / f"{cid}_fg.npz")
            avail = [k for k in fg.files if len(fg[k])]
            if avail:
                co = fg[avail[rng.integers(len(avail))]]
                center = co[rng.integers(len(co))].astype(int)
        if center is None:
            center = np.array([rng.integers(n) for n in shape])
        start = np.clip(center - self.patch // 2, 0, np.maximum(shape - self.patch, 0))
        x = self._crop(img, start).astype(np.float32)
        y = self._crop(seg, start)
        if self.augment:
            for ax in range(3):
                if rng.random() < 0.5:
                    x = np.flip(x, ax + 1)
                    y = np.flip(y, ax)
            for c in range(x.shape[0]):
                if rng.random() < 0.5:
                    x[c] = x[c] * rng.uniform(0.9, 1.1) + rng.uniform(-0.1, 0.1)
            if rng.random() < 0.15:
                x = x + rng.normal(0, rng.uniform(0, 0.1), x.shape).astype(np.float32)
        if self.moddrop > 0 and rng.random() < self.moddrop:
            n_drop = int(rng.integers(1, x.shape[0]))            # 1..3 of 4 sequences, >=1 kept
            x = np.array(x)
            x[rng.choice(x.shape[0], n_drop, replace=False)] = 0.0  # missing sequence = zeros (as at test time)
        x = np.ascontiguousarray(x)
        y = np.ascontiguousarray(seg_to_regions(np.ascontiguousarray(y))).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


class VolumeDataset(Dataset):
    """Whole cropped volumes for sliding-window evaluation."""

    def __init__(self, cache, ids):
        self.cache, self.ids = Path(cache), list(ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        cid = self.ids[i]
        x = np.load(self.cache / f"{cid}_img.npy").astype(np.float32)
        y = np.load(self.cache / f"{cid}_seg.npy")
        return cid, torch.from_numpy(x), torch.from_numpy(y)
