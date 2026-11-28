#!/usr/bin/env python3
"""Convert BraTS2023-GLI to an nnU-Net v2 raw dataset that follows OUR patient-level split.

  imagesTr / labelsTr : train + val cases only (symlinks to the original NIfTIs)
  imagesTs            : test cases (never seen by nnU-Net planning/training)
  dataset.json        : region-based training (WT / TC / ET), BraTS 2023 labels 1 NCR, 2 ED, 3 ET
  splits_final.json   : written by --write-splits after nnUNetv2_plan_and_preprocess (fold 0 = our train/val)
"""
import argparse
import json
import os
from pathlib import Path

MODS = ("t1n", "t1c", "t2w", "t2f")


def link(src, dst):
    dst = Path(dst)
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and os.readlink(dst) == str(src):
            return
        dst.unlink()
    os.symlink(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="BraTS GLI training dir")
    ap.add_argument("--split", required=True)
    ap.add_argument("--nnunet-raw", required=True)
    ap.add_argument("--nnunet-preprocessed", required=True)
    ap.add_argument("--dataset", default="Dataset501_BraTS23GLI")
    ap.add_argument("--write-splits", action="store_true")
    a = ap.parse_args()

    split = json.loads(Path(a.split).read_text())
    if a.write_splits:
        p = Path(a.nnunet_preprocessed) / a.dataset
        p.mkdir(parents=True, exist_ok=True)
        (p / "splits_final.json").write_text(json.dumps([{"train": split["train"], "val": split["val"]}], indent=1))
        print(f"[nnunet] wrote {p / 'splits_final.json'} (fold 0: {len(split['train'])} train / {len(split['val'])} val)")
        return

    root = Path(a.nnunet_raw) / a.dataset
    for sub in ("imagesTr", "labelsTr", "imagesTs"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    raw = Path(a.raw)
    trval = split["train"] + split["val"]
    for c in trval:
        for i, m in enumerate(MODS):
            link(raw / c / f"{c}-{m}.nii.gz", root / "imagesTr" / f"{c}_{i:04d}.nii.gz")
        link(raw / c / f"{c}-seg.nii.gz", root / "labelsTr" / f"{c}.nii.gz")
    for c in split["test"]:
        for i, m in enumerate(MODS):
            link(raw / c / f"{c}-{m}.nii.gz", root / "imagesTs" / f"{c}_{i:04d}.nii.gz")
    ds = {
        "channel_names": {"0": "T1", "1": "T1Gd", "2": "T2", "3": "FLAIR"},
        "labels": {"background": 0, "whole_tumor": [1, 2, 3], "tumor_core": [1, 3], "enhancing_tumor": [3]},
        "regions_class_order": [2, 1, 3],
        "numTraining": len(trval),
        "file_ending": ".nii.gz",
        "name": "BraTS2023-GLI (survey_reliability patient-level split)",
    }
    (root / "dataset.json").write_text(json.dumps(ds, indent=1))
    print(f"[nnunet] {root}: {len(trval)} train+val, {len(split['test'])} test")


if __name__ == "__main__":
    main()
