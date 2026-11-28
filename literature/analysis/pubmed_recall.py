"""Revision (M1): PubMed search as a recall check of the primary Semantic Scholar search.

python pubmed_recall.py --catalog ../catalog.csv --out out/pubmed      (needs network; NCBI E-utilities, no key)
1. esearch PubMed with the SAME domain block x (OR of the nine topic blocks) on [tiab], 2015-2026.
2. efetch title, abstract, year, DOI, journal, first author, publication types.
3. Deduplicate against catalog.csv by DOI, then by normalised title.
4. Screen the PubMed-only records with the SAME rules as code_corpus.py (imported), using the PubMed abstract.
Writes pubmed_records.csv (all), pubmed_new_included.csv (PubMed-only records that pass screening) and a summary.
"""
import argparse
import csv
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import code_corpus as cc

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
TOOL = "survey-reliability-recall-check"
DOMAIN = ['"brain tumor"', '"brain tumour"', '"brain tumors"', 'glioma', 'glioblastoma', 'BraTS']
TOPICS = ['uncertainty', 'Bayesian', '"Monte Carlo dropout"', 'ensemble', 'evidential', 'calibration', 'calibrated',
          'miscalibration', 'overconfidence', 'robustness', '"domain shift"', '"distribution shift"', '"dataset shift"',
          '"domain generalization"', '"domain generalisation"', '"scanner variability"', '"image corruption"',
          '"motion artifact"', '"motion artefact"', '"missing modality"', '"missing modalities"',
          '"incomplete modalities"', '"incomplete multimodal"', '"absent modalities"', '"quality control"',
          '"failure detection"', '"quality assessment"', '"out-of-distribution"', '"error detection"',
          '"segmentation quality"', 'conformal', '"inter-rater"', 'interrater', '"inter-observer"', '"label noise"',
          '"noisy labels"', '"multiple annotators"', '"annotation variability"', 'adversarial', 'trustworthy',
          'trustworthiness', 'reliability', '"uncertainty-aware"', '"safe deployment"']


def get(url, data=None):
    for k in range(5):
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": TOOL})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            time.sleep(2 + 3 * k)
            err = e
    raise err


def norm(t):
    return re.sub(r"\W+", "", (t or "").lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    term = ("(" + " OR ".join(f"{d}[tiab]" for d in DOMAIN) + ") AND (" + " OR ".join(f"{t}[tiab]" for t in TOPICS)
            + ") AND 2015:2026[dp]")
    q = urllib.parse.urlencode({"db": "pubmed", "term": term, "retmax": 20000, "retmode": "json", "tool": TOOL})
    ids = json.loads(get(EUTILS + "esearch.fcgi?" + q))["esearchresult"]["idlist"]
    print(f"[pubmed] {len(ids)} PMIDs", flush=True)
    recs = []
    for i in range(0, len(ids), 200):
        body = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(ids[i:i + 200]), "retmode": "xml",
                                       "tool": TOOL}).encode()
        for k in range(6):                       # NCBI sometimes returns an HTML error page: back off and retry
            try:
                root = ET.fromstring(get(EUTILS + "efetch.fcgi", body))
                break
            except ET.ParseError:
                time.sleep(5 + 10 * k)
        else:
            raise RuntimeError(f"efetch failed for batch {i}")
        for art in root.iter("PubmedArticle"):
            g = lambda p: art.find(p)
            title = "".join(g(".//ArticleTitle").itertext()) if g(".//ArticleTitle") is not None else ""
            abst = " ".join("".join(x.itertext()) for x in art.findall(".//Abstract/AbstractText"))
            yr = (art.findtext(".//JournalIssue/PubDate/Year") or art.findtext(".//ArticleDate/Year")
                  or (art.findtext(".//JournalIssue/PubDate/MedlineDate") or "")[:4])
            doi = next((x.text for x in art.findall(".//ArticleIdList/ArticleId") if x.get("IdType") == "doi"), "")
            au = art.find(".//AuthorList/Author")
            first = "" if au is None else f"{au.findtext('ForeName') or ''} {au.findtext('LastName') or ''}".strip()
            types = ";".join(x.text or "" for x in art.findall(".//PublicationTypeList/PublicationType"))
            recs.append({"pmid": art.findtext(".//PMID"), "title": title, "abstract": abst, "year": yr,
                         "doi": (doi or "").lower(), "venue": art.findtext(".//Journal/Title") or "",
                         "first_author": first, "type": types})
        time.sleep(1.0)
    print(f"[pubmed] fetched {len(recs)} records", flush=True)
    cat = list(csv.DictReader(open(a.catalog, encoding="utf-8-sig")))
    dois = {(r.get("doi") or "").lower().strip() for r in cat if r.get("doi")}
    titles = {norm(r["title"]) for r in cat}
    new = [r for r in recs if not ((r["doi"] and r["doi"] in dois) or norm(r["title"]) in titles)]
    inc, reasons = [], {}
    for r in new:
        ta = cc.JARGON.sub(" ", f"{r['title']} {r['abstract']}")
        title = cc.JARGON.sub(" ", r["title"])
        fam = sorted(k for k, p in cc.FAM.items() if p.search(ta))
        n_c = sum(1 for p in cc.CONCEPTS if p.search(ta))
        focus = bool(set(fam) - cc.NON_RELIAB_FAMS) or any(p.search(title) for p in cc.CONCEPTS) or n_c >= 2
        seg = bool(cc.TASK.search(r["title"])) or len(cc.TASK.findall(r["abstract"])) >= 2
        try:
            yr = int(r["year"])
        except ValueError:
            yr = None
        reason = None
        if yr is None or not (2015 <= yr <= 2026):
            reason = "out_of_period"
        elif not cc.DOMAIN.search(ta):
            reason = "not_brain_tumour"
        elif not seg:
            reason = "not_segmentation"
        elif len(r["abstract"]) >= 50 and not cc.MRI.search(ta):
            reason = "not_mri"
        elif not focus:
            reason = "no_reliability_focus"
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
            continue
        r["families_ta"] = ";".join(fam)
        r["paper_type"] = "survey" if (cc.SURVEY.search(r["title"]) or "Review" in r["type"]) else "primary"
        inc.append(r)
    keys = ["pmid", "year", "first_author", "title", "venue", "doi", "type"]
    with open(out / "pubmed_records.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys + ["abstract"]); w.writeheader()
        for r in recs:
            w.writerow({k: r[k] for k in keys + ["abstract"]})
    with open(out / "pubmed_new_included.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys + ["paper_type", "families_ta"]); w.writeheader()
        for r in inc:
            w.writerow({k: r[k] for k in keys + ["paper_type", "families_ta"]})
    summ = {"query": term, "date": time.strftime("%Y-%m-%d"), "pubmed_records": len(recs),
            "already_in_primary_search": len(recs) - len(new), "pubmed_only": len(new),
            "pubmed_only_excluded": reasons, "pubmed_only_included": len(inc),
            "pubmed_only_included_primary": sum(r["paper_type"] == "primary" for r in inc)}
    (out / "pubmed_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
