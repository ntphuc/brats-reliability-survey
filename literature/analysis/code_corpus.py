#!/usr/bin/env python3
"""Semi-automatic screening + coding of the literature corpus (see docs/02_codebook.md).

Layer 1 (all catalog records): title+abstract screening and family coding -> popularity / trend statistics.
Layer 2 (records with full-text PDF): body-text coding (references stripped) of families, goals, shift types,
reliability metrics and datasets -> gap matrix.

Outputs (in --out):
  extraction_auto.csv   one row per screened record, all codes (AUTO draft; verify by hand, see codebook)
  stats.json            PRISMA counts, per-family counts, growth, Poisson trend
  prisma_counts.json
  family_year.csv       counts per family x year (layer 1)
Usage: python code_corpus.py --catalog catalog.csv --text text --out analysis/out
"""
import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

I = re.I


def rx(p):
    return re.compile(p, I)


# ---------------------------------------------------------------- screening rules (title + abstract)
DOMAIN = rx(r"brain tumou?r|glioma|glioblastoma|\bbrats\b|meningioma|brain metasta|intracranial tumou?r|\bgbm\b|brain lesion")
TASK = rx(r"segment")
MRI = rx(r"\bmri\b|\bmr\b|magnetic resonance|\bbrats\b|flair|t1ce|t1-?gd|multi-?(modal|parametric|sequence)")
RELIAB = rx(r"uncertain|calibrat|reliab|trustworth|failure|quality (control|assessment|estimation)|"
            r"out-of-distribution|\bood\b|conformal|missing modalit|incomplete modalit|absent modalit|"
            r"domain (generali|adapt|shift)|test-time|label noise|noisy label|inter-?rater|annotator|harmoni[sz]|"
            r"bayesian|evidential|fairness|adversarial|artefact|artifact|corrupt|calibrat|"
            r"(missing|incomplete|absent|arbitrary) (mr )?(modalit|sequence)|"
            r"robust\w* (to|against|under|towards) [\w\- ]{0,30}(noise|artefact|artifact|missing|shift|domain|scanner|site|perturb|corrupt|variation)|"
            r"(generali[sz]\w*|transfer\w*) (to|across) (unseen|new|external|other|different) (domain|site|center|centre|institution|scanner|dataset|population)|"
            r"ensembl\w* (uncertain|variance|disagree)|dropout (at|during) (test|inference)|monte[- ]carlo|confidence (map|estimat|calibrat|score)|"
            r"federated|harmoni[sz]")
# generic "robust"/"generalisation"/"ensemble" alone are NOT enough (they appear in most segmentation abstracts)
# Distinct reliability concepts; a record is reliability-focused if it names a specific method family, or has a
# concept in its title, or >=2 distinct concepts in its abstract.
CONCEPTS = [rx(p) for p in [
    r"uncertain", r"calibrat", r"trustworth", r"failure (detect|predict)|quality (control|assessment|estimation)|segmentation quality",
    r"out-of-distribution|\bood\b|anomal\w* detect", r"conformal", r"(missing|incomplete|absent|arbitrary) (mr )?(modalit|sequence)",
    r"domain (generali|adapt|shift)|distribution shift|dataset shift", r"test-time (augment|adapt|training)",
    r"label noise|noisy label|inter-?rater (variab|disagree|uncertain)|multi-?rater|annotator (variab|disagree|bias)",
    r"harmoni[sz]", r"bayesian (neural|deep|network|cnn|u-?net|segmentation|inference|uncertain)", r"evidential",
    r"fairness", r"adversarial (attack|robust|example|perturbation)",
    r"artefact|artifact|corrupt\w*|bias field",
    r"robust\w* (to|against|under|towards) [\w\- ]{0,30}(noise|artefact|artifact|missing|shift|domain|scanner|site|perturb|corrupt|variation)",
    r"(generali[sz]\w*|transfer\w*) (to|across) (unseen|new|external|other|different) (domain|site|center|centre|institution|scanner|dataset|population)",
    r"confidence (map|estimat|calibrat|score)",
]]
# appear in reliability papers but are not reliability methods on their own (architecture / privacy / post-proc):
# they are coded, but cannot by themselves make a record "reliability-focused"
NON_RELIAB_FAMS = {"I6", "E1", "E2", "E3", "T6"}
# architecture jargon that is not about probability calibration / GANs
JARGON = rx(r"self-calibrat\w*|(channel|feature)[- ]?(wise )?re-?calibrat\w*|re-?calibrat\w* (of )?(the )?(channel|feature)\w*|"
            r"squeeze[- ]and[- ]excitation|generative adversarial|adversarial (network|learning|loss)|\bgans?\b")
SURVEY = rx(r"\b(survey|review|overview|state of the art|tutorial|perspective|systematic|comprehensive (study|analysis) of|advances in)\b")
CLASSIF_ONLY = rx(r"classif|grading|survival|genotyp|idh|mgmt|radiogenom")

# ---------------------------------------------------------------- method families (L2)
W = r"[\s\S]{0,80}?"  # short window
FAM = {
    "D1": (r"(artefact|artifact|corrupt\w*|bias[- ]field|motion|ghosting|degrad\w*)" + W + r"augment|augment\w*" + W +
           r"(artefact|artifact|corrupt\w*|bias[- ]field|motion|ghosting|degrad\w*)"),
    "D2": r"harmoni[sz]\w*|\bcombat\b|histogram matching|intensity normali[sz]ation across (scanner|site|center|centre)|style transfer",
    "D3": (r"(synthes\w*|imput\w*|hallucinat\w*|generat\w*|complet\w*)" + W + r"(missing|absent|unavailable) (mr )?(modalit|sequence)|"
           r"modality (synthesis|completion|imputation)|cross-modality synthesis"),
    "D4": (r"label noise|noisy (label|annotation)|multi-?(rater|annotator)|multiple (annotat\w*|raters|experts)|"
           r"annotator (bias|disagree\w*|variab\w*)|inter-?(rater|observer) (uncertain\w*|disagree\w*)|label uncertaint|ambiguous (label|annotation)"),
    "A1": r"bayesian (neural|deep|network|cnn|u-?net|segmentation|inference)|variational (inference|bayes)|bayes by backprop|laplace approximation",
    "A2": r"monte[- ]carlo dropout|\bmc[- ]?dropout|\bmcd\b|dropout (at|during) (test|inference)|test[- ]time dropout|bayesian dropout",
    "A3": (r"deep ensemble|snapshot ensemble|batchensemble|multi-?head ensemble|ensembl\w*" + W +
           r"(uncertain\w*|calibrat\w*|variance|disagree\w*|reliab\w*|confidence)|(uncertain\w*|calibrat\w*)" + W + r"ensembl"),
    "A4": r"evidential|dirichlet|subjective logic|prior network",
    "A5": r"probabilistic u-?net|phiseg|conditional variational|\bcvae\b|stochastic segmentation|multiple plausible segment",
    "A6": (r"\bhemis\b|robustseg|mmformer|\brfnet\b|\bm3ae\b|modality[- ](agnostic|invariant)|"
           r"(missing|incomplete|absent|arbitrary) (mr )?(modalit|sequence)"),
    "A7": r"shape prior|topolog\w*|anatomical(ly)? (prior|constrain\w*|plausib\w*)|hierarchical (label|region) (consisten|constraint)\w*",
    "T1": (r"focal loss" + W + r"calibrat|calibrat\w*" + W + r"focal loss|label smoothing|\bmbls\b|margin[- ]based label|spatially varying label|\bsvls\b|calibration loss|"
           r"\bdca\b loss|train(ing)?[- ]time calibration"),
    "T2": (r"aleatoric|heteroscedastic|uncertainty[- ](aware|guided|weighted|driven|rectified|based|regulari[sz]ed) "
           r"(loss|training|learning|network|fusion|pseudo|consistency|mean teacher|module|attention|refine\w*|framework|model|segmentation)"),
    "T3": r"domain generali[sz]|domain adapt|unsupervised domain adapt|source[- ]free",
    "T4": r"adversarial (training|attack|robust|perturbation|example)",
    "T5": (r"modality dropout|random(ly)? (drop|dropping|mask\w*) (input )?(modalit|sequence)|"
           r"(knowledge )?distill\w*" + W + r"modalit|modalit\w*" + W + r"distill"),
    "T6": r"federated",
    "I1": r"test[- ]time augment|\btta\b|test augmentation|inference[- ]time augment",
    "I2": r"temperature scaling|platt scaling|isotonic regression|post-?hoc calibration|recalibrat\w* (of )?(the )?(probabilit|confidence|model|softmax|output)",
    "I3": r"test[- ]time (adapt|training)|\btent\b|batch ?norm\w* (statistics )?adapt",
    "I4": r"conformal",
    "I5": (r"quality control|failure (detection|prediction)|segmentation quality (estimation|prediction|assessment)|"
           r"quality (estimation|prediction)|out-of-distribution|\bood\b (detect|sample)|selective prediction|risk-coverage|"
           r"predict\w* (the )?dice"),
    "I6": r"post-?process\w*|connected component|small (et|enhancing) (region|component)s? (removal|are removed)",
    "I7": r"human-in-the-loop|interactive (segment|correct|refine)|refer\w* (to|for) (a )?(clinician|radiologist|expert)|active learning",
    "E1": r"segment anything|\bsam\b|medsam|sam-?med|foundation model",
    "E2": r"diffusion (model|probabilistic|-based|segment)|\bddpm\b|denoising diffusion",
    "E3": r"vision[- ]language|large language model|\bllms?\b|\bclip\b|text[- ]prompt",
    "E4": r"fairness|subgroup (analys|performance)|sub-?saharan|under-?represent|low-?resource (setting|countr)|demographic (bias|subgroup|group|fairness)",
}
FAM = {k: rx(v) for k, v in FAM.items()}
TIER = {k: k[0] for k in FAM}
FAM_NAME = {
    "D1": "Robustness augmentation", "D2": "Harmonisation", "D3": "Missing-modality synthesis", "D4": "Label noise / multi-rater",
    "A1": "Bayesian NN", "A2": "MC Dropout", "A3": "Ensembles", "A4": "Evidential", "A5": "Generative multi-hypothesis",
    "A6": "Missing-modality architectures", "A7": "Shape / topology priors",
    "T1": "Calibration losses", "T2": "Uncertainty-guided learning", "T3": "Domain generalisation / adaptation",
    "T4": "Adversarial training", "T5": "Modality dropout / distillation", "T6": "Federated learning",
    "I1": "Test-time augmentation", "I2": "Post-hoc calibration", "I3": "Test-time adaptation", "I4": "Conformal prediction",
    "I5": "Failure detection / QC / OOD", "I6": "Post-processing", "I7": "Human-in-the-loop",
    "E1": "Foundation models (SAM)", "E2": "Diffusion segmentation", "E3": "Vision-language", "E4": "Fairness / subgroups",
}

GOALS = {
    "G1": r"uncertain",
    "G2": r"calibrat|expected calibration error|\bece\b|reliability diagram",
    "G3": r"artefact|artifact|corrupt\w*|bias[- ]field|motion|ghosting|image quality degrad",
    "G4": r"(missing|incomplete|absent|arbitrary) (mr )?(modalit|sequence)",
    "G5": r"domain shift|distribution shift|domain generali|scanner|cross-?(site|institution|center|centre)|unseen (site|domain|center)|population shift|pediatric|paediatric|sub-?saharan|out-of-distribution",
    "G6": r"failure|quality control|segmentation quality|\bqc\b|out-of-distribution|\bood\b",
    "G7": r"label noise|noisy label|inter-?(rater|observer)|annotator|multi-?rater",
}
GOALS = {k: rx(v) for k, v in GOALS.items()}
SHIFT = {
    "artefact": GOALS["G3"],
    "missing_mod": GOALS["G4"],
    "population": rx(r"pediatric|paediatric|sub-?saharan|brats[- ]?(ssa|ped|africa)|population shift|meningioma"),
    "scanner_site": rx(r"scanner|cross-?(site|institution|center|centre)|unseen (site|domain|center)|multi-?site"),
    "synthetic_ood": rx(r"out-of-distribution|\bood\b"),
}
AFFIL = re.compile(r"electrical\s+(and|&)\s+computer\s+engineering|\bece\s+(department|dept)|@ece\.|\bece\.\w+\.(edu|ac)",
                   re.I)
METRICS = {
    "ECE": rx(r"expected calibration error|\bece\b"),
    "Brier": rx(r"brier"),
    "NLL": rx(r"negative log[- ]likelihood|\bnll\b"),
    "QU-BraTS score": rx(r"qu-?brats|filtered true positive|\bftp\b ratio|uncertainty score"),
    "UEO": rx(r"uncertainty[- ]error overlap|\bueo\b"),
    "AUROC/AUC": rx(r"auroc|au-?roc|area under the (receiver|roc)"),
    "AURC/risk-coverage": rx(r"\baurc\b|risk[- ]coverage|area under the risk"),
    "Coverage": rx(r"(empirical|marginal) coverage|coverage guarantee"),
    "Correlation unc-Dice": rx(r"(spearman|pearson|correlat\w*)" + W + r"(dice|uncertain)"),
    "HD95": rx(r"hd95|hausdorff"),
}
DATASETS = {
    "BraTS": rx(r"\bbrats\b"),
    "BraTS-SSA": rx(r"brats[- ]?(ssa|africa)|sub-?saharan"),
    "BraTS-PED": rx(r"brats[- ]?ped|pediatric brain tumou?r"),
    "BraTS-MEN": rx(r"brats[- ]?men|meningioma"),
    "QUBIQ": rx(r"qubiq"),
    "MSD": rx(r"medical segmentation decathlon|\bmsd\b"),
    "TCGA/TCIA": rx(r"tcga|tcia"),
    "UCSF-PDGM": rx(r"ucsf-?pdgm"),
}
REF_HDR = re.compile(r"\n\s*(references|bibliography|reference list|literature cited)\s*\n", I)


def body_text(txt):
    """Drop the reference list so cited-only methods are not counted."""
    ms = list(REF_HDR.finditer(txt))
    if ms and ms[-1].start() > 0.4 * len(txt):
        txt = txt[: ms[-1].start()]
    return re.sub(r"\s+", " ", txt.replace("-\n", ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-body", type=int, default=3, help="body mentions needed to code a family from full text")
    ap.add_argument("--y0", type=int, default=2015)
    ap.add_argument("--y1", type=int, default=2026)
    ap.add_argument("--trend-y1", type=int, default=2026, help="last year used for growth/trend")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tdir = Path(a.text)

    rows = list(csv.DictReader(open(a.catalog, encoding="utf-8-sig")))
    prisma = Counter(identified=len(rows))
    seen, recs = set(), []
    for r in rows:  # dedup on DOI / normalised title
        key = (r.get("doi") or "").lower().strip() or re.sub(r"\W+", "", r["title"].lower())
        if key in seen:
            prisma["duplicates"] += 1
            continue
        seen.add(key)
        recs.append(r)
    prisma["screened_ta"] = len(recs)

    coded = []
    for r in recs:
        abstract = r.get("abstract", "") or ""
        tf0 = tdir / (Path(r["file"]).stem + ".txt")
        screen_src = "abstract"
        if len(abstract) < 50:
            if tf0.exists() and tf0.stat().st_size > 5000:  # no abstract in catalog: use the PDF's first page
                abstract = re.sub(r"\s+", " ", tf0.read_text(encoding="utf-8", errors="ignore")[:4000])
                screen_src = "pdf_first_page"
            else:
                screen_src = "title_only"
        ta = JARGON.sub(" ", f"{r['title']} {abstract}")
        title = JARGON.sub(" ", r["title"])
        fam_ta = sorted(k for k, p in FAM.items() if p.search(ta))
        n_concepts = sum(1 for p in CONCEPTS if p.search(ta))
        title_concept = any(p.search(title) for p in CONCEPTS)
        reliab_focus = bool(set(fam_ta) - NON_RELIAB_FAMS) or title_concept or n_concepts >= 2
        seg_central = bool(TASK.search(r["title"])) or len(TASK.findall(abstract)) >= 2
        try:
            yr = int(r["year"])
        except ValueError:
            yr = None
        reason = None
        if r.get("foundational") == "yes" and not DOMAIN.search(ta):
            reason = "foundational_background"
        elif yr is None or not (a.y0 <= yr <= a.y1):
            reason = "out_of_period"
        elif not DOMAIN.search(ta):
            reason = "not_brain_tumour"
        elif not seg_central:
            reason = "not_segmentation"
        elif screen_src != "title_only" and not MRI.search(ta):
            reason = "not_mri"
        elif not reliab_focus:
            reason = "no_reliability_focus"
        if reason:
            if screen_src == "title_only":
                reason += "(title_only)"
            prisma["excluded_ta:" + reason] += 1
            continue
        prisma["screen_src:" + screen_src] += 1
        ptype = "survey" if (SURVEY.search(r["title"]) or "Review" in (r.get("type") or "")) else "primary"
        rec = {"id": r.get("source_id", ""), "file": r["file"], "year": yr, "title": r["title"],
               "first_author": r.get("first_author", ""), "venue": r.get("venue", ""), "doi": r.get("doi", ""),
               "cited_by": r.get("cited_by", ""), "paper_type": ptype, "families_ta": ";".join(fam_ta),
               "screen_src": screen_src}
        tf = tdir / (Path(r["file"]).stem + ".txt")
        rec["fulltext"] = tf.exists() and tf.stat().st_size > 5000
        if rec["fulltext"]:
            body = body_text(tf.read_text(encoding="utf-8", errors="ignore"))
            cnt = {k: len(p.findall(body)) for k, p in FAM.items()}
            fam_ft = sorted(k for k in FAM if k in fam_ta or cnt[k] >= a.min_body)
            rec["families_ft"] = ";".join(fam_ft)
            rec["family_counts"] = json.dumps({k: v for k, v in cnt.items() if v})
            rec["goals"] = ";".join(k for k, p in GOALS.items() if len(p.findall(body)) >= a.min_body)
            rec["shift_eval"] = ";".join(k for k, p in SHIFT.items() if len(p.findall(body)) >= a.min_body) or "none"
            # strip affiliation noise ("Electrical and Computer Engineering" -> false "ECE") and require >= 2
            # mentions, so that a metric named once in related work does not count as reported (fix 2026-11-18)
            mbody = AFFIL.sub(" ", body)
            rec["metrics_rel"] = ";".join(k for k, p in METRICS.items() if len(p.findall(mbody)) >= 2)
            rec["datasets"] = ";".join(k for k, p in DATASETS.items() if p.search(body))
            rec["dims"] = "3D" if re.search(r"\b3d\b|three-dimensional|volumetric", body, I) else "2D/unk"
            # full-text domain check: brain-tumour segmentation must be central, not a passing mention
            dom = len(DOMAIN.findall(body))
            rec["ft_domain_hits"] = dom
            rec["ft_included"] = dom >= 5 and len(TASK.findall(body)) >= 5
        coded.append(rec)
    prisma["included_ta"] = len(coded)
    prisma["included_ta_primary"] = sum(c["paper_type"] == "primary" for c in coded)
    prisma["surveys"] = sum(c["paper_type"] == "survey" for c in coded)
    ft = [c for c in coded if c["fulltext"]]
    prisma["fulltext_available"] = len(ft)
    prisma["fulltext_not_available"] = len(coded) - len(ft)
    prisma["excluded_ft:domain_not_central"] = sum(not c["ft_included"] for c in ft)
    prisma["included_ft"] = sum(c["ft_included"] for c in ft)

    # ------------------------------------------------ write extraction sheet
    cols = ["id", "file", "year", "first_author", "title", "venue", "doi", "cited_by", "paper_type", "screen_src", "fulltext",
            "ft_included", "families_ta", "families_ft", "goals", "shift_eval", "metrics_rel", "datasets", "dims",
            "family_counts", "ft_domain_hits"]
    with open(out / "extraction_auto.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for c in sorted(coded, key=lambda c: (c["year"], c["title"])):
            w.writerow(c)

    # ------------------------------------------------ popularity & trends (layer 1, primary studies)
    prim = [c for c in coded if c["paper_type"] == "primary"]
    years = list(range(a.y0, a.y1 + 1))
    n_year = Counter(c["year"] for c in prim)
    fy = defaultdict(Counter)
    for c in prim:
        for k in filter(None, c["families_ta"].split(";")):
            fy[k][c["year"]] += 1
    with open(out / "family_year.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["family", "name"] + years)
        w.writerow(["ALL", "all included primary"] + [n_year[y] for y in years])
        for k in FAM:
            w.writerow([k, FAM_NAME[k]] + [fy[k][y] for y in years])

    def share(k, ys):
        n = sum(n_year[y] for y in ys)
        return sum(fy[k][y] for y in ys) / n if n else 0.0

    # trends are on SHARES (offset = papers that year), so a partial current year is unbiased; years with <10
    # included papers are too noisy and are left out of the trend fit
    tys = [y for y in years if y <= a.trend_y1 and n_year[y] >= 10]
    early, late = range(2018, 2023), range(2023, a.trend_y1 + 1)
    fam_stats = {}
    for k in FAM:
        tot = sum(fy[k].values())
        s_e, s_l = share(k, early), share(k, late)
        fam_stats[k] = {"name": FAM_NAME[k], "tier": TIER[k], "n_ta": tot,
                        "share_all": tot / max(1, len(prim)),
                        "share_2018_2022": s_e, "share_2023_2026": s_l,
                        "growth_ratio": (s_l + 1e-3) / (s_e + 1e-3) if tot else None,
                        "first_year": min(fy[k]) if fy[k] else None,
                        "poisson": poisson_trend([fy[k][y] for y in tys], [n_year[y] for y in tys], tys),
                        "n_ft": sum(k in (c.get("families_ft") or "").split(";") for c in ft if c["ft_included"])}
    stats = {"prisma": dict(prisma), "n_primary": len(prim), "n_per_year": {y: n_year[y] for y in years},
             "families": fam_stats,
             "note": "AUTO-coded draft (regex on title/abstract and on full text without references). "
                     "Verify a >=20% sample by hand and report Cohen's kappa before using in the paper."}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    (out / "prisma_counts.json").write_text(json.dumps(dict(prisma), indent=2))
    print(json.dumps(dict(prisma), indent=2))
    print(f"primary={len(prim)}")
    for k, v in sorted(fam_stats.items(), key=lambda kv: -kv[1]["n_ta"]):
        p = v["poisson"]
        print(f"{k} {v['name']:<34} n_ta={v['n_ta']:>4} n_ft={v['n_ft']:>4} share={v['share_all']:.3f} "
              f"growth={v['growth_ratio'] if v['growth_ratio'] is None else round(v['growth_ratio'], 2)} "
              f"irr={p and round(p['irr'], 3)} [{p and round(p['lo'], 3)},{p and round(p['hi'], 3)}] first={v['first_year']}")


def poisson_trend(counts, totals, years):
    """Poisson GLM log E[c_y] = log(N_y) + b0 + b1*(y - ybar): b1 = change of the family's SHARE per year.
    Returns incidence-rate ratio per year exp(b1) with Wald 95% CI (IRLS, no external deps)."""
    c = np.asarray(counts, float)
    n = np.asarray(totals, float)
    keep = n > 0
    c, n, x = c[keep], n[keep], np.asarray(years, float)[keep]
    if c.sum() < 5:
        return None
    x = x - x.mean()
    X = np.column_stack([np.ones_like(x), x])
    off = np.log(n)
    b = np.array([math.log(c.sum() / n.sum()), 0.0])
    for _ in range(50):
        mu = np.exp(X @ b + off)
        z = X @ b + (c - mu) / mu
        Wt = mu
        H = X.T @ (Wt[:, None] * X)
        bn = np.linalg.solve(H, X.T @ (Wt * z))
        if np.max(np.abs(bn - b)) < 1e-9:
            b = bn
            break
        b = bn
    mu = np.exp(X @ b + off)
    cov = np.linalg.inv(X.T @ (mu[:, None] * X))
    se = math.sqrt(cov[1, 1])
    # quasi-Poisson dispersion
    disp = max(1.0, float(np.sum((c - mu) ** 2 / mu) / max(1, len(c) - 2)))
    se *= math.sqrt(disp)
    return {"irr": math.exp(b[1]), "lo": math.exp(b[1] - 1.96 * se), "hi": math.exp(b[1] + 1.96 * se), "dispersion": disp}


if __name__ == "__main__":
    main()
