"""Revision (M12) -- build a cache of test volumes corrupted on RAW intensities, then re-normalised.

python -m srbench.make_shift_cache --shift rbias:0.5 --cache C --split-file S --raw-dir R --out OUTCACHE
For every case of the test split: srbench.evaluate.raw_shift (TorchIO bias field / Rician noise / k-space motion /
ghosting on the cropped raw volumes, same z-scoring as preprocessing) -> <out>/<case>_img.npy (float16); the
reference segmentation, fg samples and meta are linked from the clean cache. Evaluating with --cache <out> and no
--shift then gives the shifted condition for every method without recomputing the corruption.
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .evaluate import raw_shift


def _work(args):
    spec, cid, raw, cache, out = args
    o = Path(out) / f"{cid}_img.npy"
    if o.exists():
        return cid
    shape = np.load(Path(cache) / f"{cid}_seg.npy", mmap_mode="r").shape
    x = raw_shift(spec, cid, raw, cache, shape)[0].numpy().astype(np.float16)
    np.save(o, x)
    for suf in ("_seg.npy", "_fg.npz", "_meta.json"):
        d = Path(out) / f"{cid}{suf}"
        if not d.exists():
            os.symlink(Path(cache) / f"{cid}{suf}", d)
    return cid


def main():
    ap = argparse.ArgumentParser()
    for k in ("shift", "cache", "split-file", "raw-dir", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--max-cases", type=int, default=0)
    a = ap.parse_args()
    ids = json.loads(Path(a.split_file).read_text())[a.split]
    if a.max_cases:
        ids = ids[: a.max_cases]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as p:
        done = p.map(_work, [(a.shift, c, a.raw_dir, a.cache, a.out) for c in ids])
    print(f"[shift-cache] {a.shift}: {len(done)} cases -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
