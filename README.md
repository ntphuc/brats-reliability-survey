# Reliability of brain tumour segmentation in MRI: survey corpus and benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24622428.svg)](https://doi.org/10.5281/zenodo.24622428)

Code and data for the paper:

> Nguyen Thien Phuc, Phan Nguyen Vu, Nguyen Van Vinh, Nguyen Quang Duy, Kiet Van Nguyen, Ha Minh Tan.
> *Enhancing the reliability of brain tumour segmentation in MRI: a systematic survey of methods, trends, and an empirical benchmark on BraTS.*
> Submitted to Artificial Intelligence Review.

## Contents

| Folder | What it holds |
|---|---|
| `literature/` | Search and harvest scripts (`harvest.ps1`, `rescue.ps1`, `fetch_arxiv_included.ps1`) and the catalogue of all 3,078 screened records with screening decisions (`catalog_records.csv`). |
| `literature/analysis/` | Coding of the corpus (`code_corpus.py`), trend models (`make_trend_figures.py`, `trend_robustness.py`), comparison of the abstract and full-text coding layers (`layer_compare.py`), and the PubMed recall check (`pubmed_recall.py`). `out/` holds their outputs (PRISMA counts, family-by-year table, extraction table); `validation/` holds the coding sample and the second-coder codes. |
| `benchmark/srbench/` | The benchmark: data preparation and test-time shifts (`prepare*.py`, `make_shift_cache.py`), models and losses, training (`train.py`), evaluation and metrics (`evaluate.py`, `metrics.py`), conformal and weighted conformal analysis (`conformal.py`, `conformal_shift.py`), MedSAM (`medsam.py`), statistics for the revisions, and figures. |
| `benchmark/slurm/` | The Slurm jobs that ran every experiment (one quarter of an NVIDIA RTX PRO 6000 per job). `env.sh` holds the shared paths. |
| `benchmark/scripts/` | BraTS download from Synapse (needs your own Synapse access; no token is stored here). |
| `results/` | Per-case and summary results of every phase of the benchmark (CSV/JSON), used for all tables and figures. |

## Data

- **Imaging data.** This repository contains **no images**. BraTS 2023 data (adult glioma, paediatric and meningioma training cohorts) must be obtained from the challenge organisers through Synapse, under their data-use terms.
- **Literature.** Abstracts and full texts are **not redistributed**, because their copyright belongs to the publishers. Every record carries a DOI or arXiv/Semantic Scholar identifier, and `harvest.ps1` re-fetches the metadata.
- **Model weights.** Trained weights for all 23 benchmarked models (`best.pt`, 2.1 GB) and the final-epoch checkpoints used for the conformal analyses (`last.pt`, 1.2 GB) are on Zenodo: https://doi.org/10.5281/zenodo.24688145

## Reproducing

1. Python 3.10+, PyTorch 2.x, MONAI 1.3+, NumPy, SciPy, pandas, nibabel.
2. Download BraTS 2023 (`benchmark/scripts/download_brats.py`), then run `benchmark/srbench/prepare.py` and `prepare_ext.py`.
3. Train with the jobs in `benchmark/slurm/` (seeds 42, 2026 and 3407), then evaluate and run the analysis scripts. The phase names match the folders in `results/`.
4. Literature analysis: `python literature/analysis/code_corpus.py --catalog <catalog> --text <full texts> --out literature/analysis/out`. This step needs the abstracts and full texts, which you must retrieve yourself.

## Licence

- Code: MIT (`LICENSE`).
- Data and results (CSV/JSON in `literature/` and `results/`): CC BY 4.0 (`LICENSE-data`).

## Citation

See `CITATION.cff`. Please cite the paper and the Zenodo DOI of the release you used.
