"""Abstract (Layer 1) vs full-text (Layer 2) family counts on the full-text-coded primary studies.

python literature/analysis/layer_compare.py  -> literature/analysis/out/layer_compare.csv
Quantifies how often a family is used as a component without being named in the abstract (manuscript Section 2.4).
"""
import collections
import csv
from pathlib import Path

OUT = Path(__file__).parent / "out"
rows = [r for r in csv.DictReader(open(OUT / "extraction_auto.csv", encoding="utf-8"))
        if r["paper_type"] == "primary" and r["ft_included"] == "True"]
ta, ft = collections.Counter(), collections.Counter()
for r in rows:
    ta.update(filter(None, r["families_ta"].split(";")))
    ft.update(filter(None, r["families_ft"].split(";")))
with open(OUT / "layer_compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["family", "n_abstract", "n_fulltext", "ratio"])
    for k in sorted(ft, key=lambda k: -ft[k] / max(ta[k], 1)):
        w.writerow([k, ta[k], ft[k], round(ft[k] / max(ta[k], 1), 2)])
    w.writerow(["ALL", sum(ta.values()), sum(ft.values()), round(sum(ft.values()) / sum(ta.values()), 2)])
print(f"n={len(rows)} codes abstract={sum(ta.values())} full text={sum(ft.values())}")
