"""python -m srbench.prepare --raw <GLI dir> --cache <dir> --split-out <json>

Builds the patient-level split (once; reused if it exists) and the preprocessed cache.
"""
import argparse
import hashlib
import json
import time
from multiprocessing import Pool
from pathlib import Path

from .data import discover, make_split, preprocess_case


def _work(args):
    raw, cache, case = args
    out = Path(cache)
    if (out / f"{case}_meta.json").exists():
        return json.loads((out / f"{case}_meta.json").read_text())
    return preprocess_case(Path(raw) / case, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split-out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-val", type=int, default=125)
    ap.add_argument("--n-test", type=int, default=251)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    cases = discover(a.raw)
    print(f"[prepare] {len(cases)} complete cases in {a.raw}", flush=True)
    sp = Path(a.split_out)
    if sp.exists():
        split = json.loads(sp.read_text())
        print(f"[prepare] reusing existing split {sp}")
    else:
        split = make_split(cases, a.seed, a.n_val, a.n_test)
        split["_info"] = {"seed": a.seed, "unit": "patient (case id minus timepoint suffix)",
                          "source": str(a.raw), "n_cases": len(cases), "created": time.strftime("%F %T")}
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(split, indent=1))
    print("[prepare] split sizes:", {k: len(v) for k, v in split.items() if not k.startswith("_")})
    print("[prepare] split sha256:", hashlib.sha256(sp.read_bytes()).hexdigest())

    Path(a.cache).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    metas = []
    with Pool(a.workers) as pool:
        for i, m in enumerate(pool.imap_unordered(_work, [(a.raw, a.cache, c) for c in cases], chunksize=4), 1):
            metas.append(m)
            if i % 100 == 0:
                print(f"[prepare] cached {i}/{len(cases)}  {time.time() - t0:.0f}s", flush=True)
    lost = [m["case"] for m in metas if m["tumour_voxels_outside_bbox"] > 0]
    no_et = [m["case"] for m in metas if m["voxels"]["l3"] == 0]
    summary = {"n_cached": len(metas), "seconds": round(time.time() - t0),
               "cases_with_tumour_outside_brain_bbox": lost, "n_cases_without_ET": len(no_et),
               "crop_shape_max": [max(m["crop_shape"][d] for m in metas) for d in range(3)],
               "crop_shape_min": [min(m["crop_shape"][d] for m in metas) for d in range(3)]}
    (Path(a.cache) / "_summary.json").write_text(json.dumps(summary, indent=1))
    print("[prepare] summary:", json.dumps(summary))


if __name__ == "__main__":
    main()
