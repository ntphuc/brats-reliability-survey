#!/bin/bash
#SBATCH --job-name=sr_prep
#SBATCH --output=logs/sr_prep_%j.out
#SBATCH --error=logs/sr_prep_%j.err
#SBATCH --account=lab
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00

# PHASE 1 / step 0 — preparation (CPU only). Idempotent: every step skips work already done.
#   1) venv "survey": torch (same build as venvs/gputest) + MONAI
#   2) patient-level split of BraTS2023-GLI (875/125/251 target) + preprocessed cache
#   3) nnU-Net v2 raw dataset (Dataset501) + plan_and_preprocess 3d_fullres + splits_final.json
# Small outputs -> results/prep/ (fetched by download_outputs.sh).
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"
mkdir -p logs results/prep results/splits
source slurm/env.sh
echo "[env] host=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date '+%F %T')"

# ---- 1) venv ---------------------------------------------------------------
if [[ ! -x "$SR_VENV/bin/python" ]]; then /usr/bin/python3 -m venv "$SR_VENV"; fi
if ! "$SR_VENV/bin/python" -c "import torch, monai, nibabel, scipy" 2>/dev/null; then
  TV="$("$U/venvs/gputest/bin/python" -c 'import torch; print(torch.__version__)')"   # e.g. 2.15.0+cu132
  echo "[venv] installing torch ${TV} + monai into $SR_VENV"
  "$SR_VENV/bin/python" -m pip install -q --upgrade pip
  "$SR_VENV/bin/python" -m pip install -q "torch==${TV%%+*}" --index-url "https://download.pytorch.org/whl/${TV##*+}"
  "$SR_VENV/bin/python" -m pip install -q monai einops nibabel scipy pandas matplotlib
fi
"$SR_VENV/bin/python" -c "import einops" 2>/dev/null || "$SR_VENV/bin/python" -m pip install -q einops
"$SR_VENV/bin/python" -c "import torch, monai, numpy; print('[venv] torch', torch.__version__, 'monai', monai.__version__, 'numpy', numpy.__version__)"
"$SR_VENV/bin/python" -m pip freeze > results/prep/pip_freeze_survey.txt

# ---- 2) split + cache ----------------------------------------------------------
mkdir -p "$(dirname "$SR_SPLIT")"
"$SR_VENV/bin/python" -m srbench.prepare --raw "$GLI_RAW" --cache "$SR_CACHE" --split-out "$SR_SPLIT" \
  --seed 42 --n-val 125 --n-test 251 --workers 14
cp -f "$SR_SPLIT" results/splits/
cp -f "$SR_CACHE/_summary.json" results/prep/cache_summary.json
sha256sum "$SR_SPLIT" | tee results/prep/split_sha256.txt

# ---- 3) nnU-Net ------------------------------------------------------------------
"$NN_VENV/bin/python" scripts/nnunet_prepare.py --raw "$GLI_RAW" --split "$SR_SPLIT" \
  --nnunet-raw "$nnUNet_raw" --nnunet-preprocessed "$nnUNet_preprocessed"
if [[ ! -f "$nnUNet_preprocessed/Dataset501_BraTS23GLI/nnUNetPlans.json" || \
      ! -d "$nnUNet_preprocessed/Dataset501_BraTS23GLI/nnUNetPlans_3d_fullres" ]]; then
  "$NN_VENV/bin/nnUNetv2_plan_and_preprocess" -d 501 -c 3d_fullres -np 12 --verify_dataset_integrity
fi
"$NN_VENV/bin/python" scripts/nnunet_prepare.py --raw "$GLI_RAW" --split "$SR_SPLIT" \
  --nnunet-raw "$nnUNet_raw" --nnunet-preprocessed "$nnUNet_preprocessed" --write-splits
cp -f "$nnUNet_preprocessed/Dataset501_BraTS23GLI/nnUNetPlans.json" results/prep/
ls "$nnUNet_preprocessed/Dataset501_BraTS23GLI/nnUNetPlans_3d_fullres" | wc -l | sed 's/^/[nnunet] preprocessed files: /'

df -h /data | tail -1
echo "[end] $(date '+%F %T') PREP OK"
