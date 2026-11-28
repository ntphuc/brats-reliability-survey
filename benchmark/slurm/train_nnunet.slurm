#!/bin/bash
#SBATCH --job-name=sr_nnunet
#SBATCH --output=logs/sr_nnunet_%x_%j.out
#SBATCH --error=logs/sr_nnunet_%x_%j.err
#SBATCH --account=lab
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=14G
#SBATCH --gres=shard:1
#SBATCH --time=3-00:00:00

# PHASE 1 — nnU-Net v2 3d_fullres, fold 0 = our train/val split, 250 epochs (same budget as MONAI runs:
# 250 epochs x 250 iterations). nnU-Net has no seed flag: independent replicates live in separate
# nnUNet_results dirs (r<SEED>). Submit with:
#   sbatch -J nn_r42 --export=ALL,SEED=42 slurm/train_nnunet.slurm
# Resubmitting continues from the latest checkpoint (--c).
set -uo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"
mkdir -p logs
source slurm/env.sh
: "${SEED:?set SEED}"
TR="${TRAINER:-nnUNetTrainer_250epochs}"
export nnUNet_results="$NN_RESULTS_BASE/r$SEED"
export nnUNet_n_proc_DA=5
F="$nnUNet_results/Dataset501_BraTS23GLI/${TR}__nnUNetPlans__3d_fullres/fold_0"
echo "[env] host=$(hostname) job=${SLURM_JOB_ID:-none} replicate=r$SEED trainer=$TR start=$(date '+%F %T')"

CONT=()
[[ -f "$F/checkpoint_latest.pth" || -f "$F/checkpoint_final.pth" ]] && CONT=(--c)
"$NN_VENV/bin/nnUNetv2_train" 501 3d_fullres 0 -tr "$TR" "${CONT[@]}"
RC=$?
D="results/phase1/nnunet_r$SEED"; mkdir -p "$D"
cp -f "$F"/training_log_*.txt "$F"/progress.png "$F"/validation/summary.json "$D"/ 2>/dev/null || true
echo "[end] $(date '+%F %T') rc=$RC"
exit $RC
