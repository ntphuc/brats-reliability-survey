#!/bin/bash
#SBATCH --job-name=sr_smoke
#SBATCH --output=logs/sr_smoke_%j.out
#SBATCH --error=logs/sr_smoke_%j.err
#SBATCH --account=lab
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=14G
#SBATCH --gres=shard:1
#SBATCH --time=03:00:00

# PHASE 1 / step 1 — smoke test of the three baselines (tiny budgets) + timing for the real runs.
# Results -> results/smoke/ . Test split is not touched.
set -uo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"
mkdir -p logs results/smoke
source slurm/env.sh
echo "[env] host=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date '+%F %T')"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
RC=0

for M in segresnet swinunetr; do
  OUT="$SR_RUNS/smoke/$M"; rm -rf "$OUT"
  echo "[smoke] $M $(date '+%T')"
  if "$SR_VENV/bin/python" -m srbench.train --model "$M" --seed 0 --cache "$SR_CACHE" --split "$SR_SPLIT" \
       --out "$OUT" --epochs 2 --iters 25 --batch 2 --val-every 1 --val-max 3 --warmup-epochs 1 --workers 5; then
    echo "[smoke] $M OK"
  else
    echo "[smoke] $M FAILED"; RC=1
  fi
  sr_export_run "$OUT" "results/smoke/$M"
done

# nnU-Net: 1-epoch trainer (250 iters + validation on the 125 val cases)
export nnUNet_results="$NN_RESULTS_BASE/smoke"; rm -rf "$nnUNet_results"
export nnUNet_n_proc_DA=5
echo "[smoke] nnunet $(date '+%T')"
if "$NN_VENV/bin/nnUNetv2_train" 501 3d_fullres 0 -tr nnUNetTrainer_1epoch; then
  echo "[smoke] nnunet OK"
else
  echo "[smoke] nnunet FAILED"; RC=1
fi
F="$nnUNet_results/Dataset501_BraTS23GLI/nnUNetTrainer_1epoch__nnUNetPlans__3d_fullres/fold_0"
mkdir -p results/smoke/nnunet
cp -f "$F"/training_log_*.txt "$F"/validation/summary.json results/smoke/nnunet/ 2>/dev/null || true

echo "[end] $(date '+%F %T') rc=$RC"
exit $RC
