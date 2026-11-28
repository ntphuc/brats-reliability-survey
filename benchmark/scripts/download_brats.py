#!/usr/bin/env python3
"""Download BraTS data from Synapse onto the HPC and verify it.

Auth: token in ~/.synapseConfig ([authentication] authtoken = ...) or $SYNAPSE_AUTH_TOKEN.
The token is never printed or written anywhere by this script.

For every Synapse ID (optionally "synNNN.version"):
  1. read metadata (name, type, size) without downloading
  2. check free disk space
  3. download (files: syn.get; folders: synapseutils.syncFromSynapse); md5 is verified by synapseclient
  4. extract archives (.zip / .tar / .tar.gz) into <data_root>/extracted/<name>/
  5. count cases (directories containing .nii/.nii.gz) and write a JSON report

Resumable: finished entities have <data_root>/.done/<synid>.json and are skipped.
"""
import argparse
import json
import os
import shutil
import sys
import tarfile
import time
import zipfile
from pathlib import Path


def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def human(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}PB"


def parse_id(s):
    s = s.strip()
    if "." in s:
        sid, ver = s.split(".", 1)
        return sid, int(ver)
    return s, None


def entity_size(syn, ent):
    """Best-effort size of a file entity (bytes) or None."""
    fh = getattr(ent, "_file_handle", None) or {}
    if fh.get("contentSize"):
        return int(fh["contentSize"])
    try:
        fhs = syn.restGET(f"/entity/{ent.id}/version/{ent.versionNumber}/filehandles")
        for h in fhs.get("list", []):
            if h.get("contentSize"):
                return int(h["contentSize"])
    except Exception:
        pass
    return None


def extract(archive: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            bad = z.testzip()
            if bad:
                raise RuntimeError(f"corrupt member in zip: {bad}")
            for m in z.infolist():  # guard against path traversal
                p = (dest / m.filename).resolve()
                if not str(p).startswith(str(dest.resolve())):
                    raise RuntimeError(f"unsafe path in zip: {m.filename}")
            z.extractall(dest)
        return True
    if name.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                p = (dest / m.name).resolve()
                if not str(p).startswith(str(dest.resolve())) or m.issym() or m.islnk():
                    raise RuntimeError(f"unsafe member in tar: {m.name}")
            t.extractall(dest)
        return True
    return False


def summarize(root: Path):
    cases = {}
    n_nii = 0
    for p in root.rglob("*"):
        if p.is_file() and (p.name.endswith(".nii.gz") or p.name.endswith(".nii")):
            n_nii += 1
            cases.setdefault(str(p.parent.relative_to(root)), []).append(p.name)
    suffixes = {}
    for files in cases.values():
        for f in files:
            stem = f.replace(".nii.gz", "").replace(".nii", "")
            suf = stem.rsplit("-", 1)[-1] if "-" in stem else stem.rsplit("_", 1)[-1]
            suffixes[suf] = suffixes.get(suf, 0) + 1
    n_with_seg = sum(1 for files in cases.values() if any("seg" in f.lower() for f in files))
    example = next(iter(sorted(cases.items())), None)
    return {
        "n_case_dirs": len(cases),
        "n_nifti": n_nii,
        "n_cases_with_seg": n_with_seg,
        "file_suffix_counts": dict(sorted(suffixes.items(), key=lambda kv: -kv[1])[:12]),
        "example_case": example,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--report-dir", required=True)
    ap.add_argument("--metadata-only", action="store_true")
    ap.add_argument("--delete-archive", action="store_true", help="remove archive after verified extraction")
    ap.add_argument("--min-free-gb", type=float, default=5.0)
    a = ap.parse_args()

    import synapseclient
    import synapseutils

    data_root = Path(a.data_root)
    raw = data_root / "raw"
    ext_root = data_root / "extracted"
    done_dir = data_root / ".done"
    rep = Path(a.report_dir)
    for d in (raw, ext_root, done_dir, rep):
        d.mkdir(parents=True, exist_ok=True)

    syn = synapseclient.Synapse(skip_checks=True)
    syn.login(silent=True)  # reads ~/.synapseConfig or SYNAPSE_AUTH_TOKEN
    log(f"logged in to Synapse as user id {syn.getUserProfile().get('ownerId')}")

    reports = []
    failed = []
    for s in a.ids:
        sid, ver = parse_id(s)
        tag = f"{sid}" + (f".{ver}" if ver else "")
        if (done_dir / f"{tag}.json").exists():
            log(f"[skip] {tag} already done")
            reports.append(json.loads((done_dir / f"{tag}.json").read_text()))
            continue
        try:
            ent = syn.get(sid, version=ver, downloadFile=False)
            etype = ent.concreteType.rsplit(".", 1)[-1]
            size = entity_size(syn, ent) if etype == "FileEntity" else None
            info = {"id": tag, "name": ent.name, "type": etype, "version": getattr(ent, "versionNumber", None),
                    "size_bytes": size, "size_human": human(size) if size else None,
                    "parent": getattr(ent, "parentId", None)}
            log(f"[meta] {tag}: {info['name']}  type={etype}  size={info['size_human']}")
            if a.metadata_only:
                reports.append(info)
                continue

            free = shutil.disk_usage(data_root).free
            need = (size or 0) * 2.1 + a.min_free_gb * 1024**3
            log(f"       free={human(free)} need~{human(need)}")
            if free < need:
                raise RuntimeError(f"not enough disk space: free {human(free)} < need {human(need)}")

            t0 = time.time()
            if etype == "FileEntity":
                f = syn.get(sid, version=ver, downloadLocation=str(raw), ifcollision="overwrite.local")
                paths = [Path(f.path)]
            elif etype in ("Folder", "Project"):
                files = synapseutils.syncFromSynapse(syn, sid, path=str(raw / ent.name), ifcollision="overwrite.local")
                paths = [Path(x.path) for x in files]
            else:
                raise RuntimeError(f"unsupported entity type {etype}")
            info["download_seconds"] = round(time.time() - t0)
            log(f"       downloaded {len(paths)} file(s) in {info['download_seconds']}s")

            dest = ext_root / Path(ent.name).name.replace(".zip", "").replace(".tar.gz", "").replace(".tgz", "").replace(".tar", "")
            extracted_any = False
            for p in paths:
                if extract(p, dest):
                    extracted_any = True
                    log(f"       extracted {p.name} -> {dest}")
                    if a.delete_archive:
                        p.unlink()
                        log(f"       deleted archive {p.name}")
            if not extracted_any:  # plain files: summarise where they landed
                dest = paths[0].parent if paths else dest
            info["extracted_to"] = str(dest)
            info["summary"] = summarize(dest)
            log(f"       summary: {json.dumps(info['summary'])[:600]}")
            (done_dir / f"{tag}.json").write_text(json.dumps(info, indent=2))
            reports.append(info)
        except Exception as e:  # keep going with the other IDs
            log(f"[FAIL] {tag}: {type(e).__name__}: {e}")
            failed.append({"id": tag, "error": f"{type(e).__name__}: {e}"})

    usage = shutil.disk_usage(data_root)
    out = {"data_root": str(data_root), "entities": reports, "failed": failed,
           "disk_free": human(usage.free), "disk_total": human(usage.total)}
    (rep / "download_report.json").write_text(json.dumps(out, indent=2))
    log(f"report -> {rep / 'download_report.json'}  failed={len(failed)}  free={human(usage.free)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
