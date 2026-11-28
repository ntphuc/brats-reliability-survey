"""Phase 3b -- population shift: preprocess external BraTS 2023 cohorts (PED, MEN) exactly like GLI.

python -m srbench.prepare_ext --raw <cohort dir> --cache <dir> --split-out <json> [--n 0] [--seed 42]
Writes <cache>/<case>_{img,seg,fg,meta} (srbench.data.preprocess_case) and a split json {"test": [...]}.
--n > 0 draws a random subset of n cases (numpy default_rng(seed)); 0 = all complete cases.
All three cohorts use the BraTS 2023 label convention 1/2/3 (GLI: NCR/ED/ET, MEN: NETC/SNFH/ET,
PED: NCR/ED/ET), so the evaluation regions WT = 1+2+3, TC = 1+3, ET = 3 are defined identically.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .data import discover, preprocess_case


def _work(args):
    raw, cache, case = args
    m = Path(cache) / f"{case}_meta.json"
    if m.exists():
        return json.loads(m.read_text())
    return preprocess_case(Path(raw) / case, Path(cache))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split-out", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    cases = sorted(discover(a.raw))
    if a.n and a.n < len(cases):
        rng = np.random.default_rng(a.seed)
        cases = sorted(rng.choice(cases, a.n, replace=False).tolist())
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as pool:
        metas = pool.map(_work, [(a.raw, a.cache, c) for c in cases])
    Path(a.split_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.split_out).write_text(json.dumps({"test": cases, "source": a.raw, "n": len(cases), "seed": a.seed}))
    vox = np.array([[m["voxels"][f"l{k}"] for k in (1, 2, 3)] for m in metas], float)
    print(f"[prepare_ext] {len(cases)} cases -> {a.cache}; median voxels l1/l2/l3 = {np.median(vox, 0).tolist()}; "
          f"cases with l3 = {int((vox[:, 2] > 0).sum())}", flush=True)


if __name__ == "__main__":
    main()
