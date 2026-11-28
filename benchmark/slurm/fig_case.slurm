#!/bin/bash
#SBATCH --job-name=sr_fig
#SBATCH --output=logs/sr_fig_%j.out
#SBATCH --error=logs/sr_fig_%j.err
#SBATCH --account=lab
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=shard:1
#SBATCH --time=00:30:00
# Figure F4 (srbench.fig_case): 3 forward passes on one test case.
set -uo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"; cd "$ROOT"
source slurm/env.sh
"$SR_VENV/bin/python" -m srbench.fig_case --cache "$SR_CACHE" --split-file "$SR_SPLIT" \
  --base "$SR_RUNS/phase1/segresnet_s42/best.pt" --moddrop "$SR_RUNS/phase2/segresnet_moddrop_s42/best.pt" \
  --p2 results/phase2/eval --p3 results/phase3/eval --out results/figures/F4_case
