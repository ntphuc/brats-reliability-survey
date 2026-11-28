#!/bin/bash
#SBATCH --job-name=sr_ecebins
#SBATCH --output=logs/sr_ecebins_%j.out
#SBATCH --error=logs/sr_ecebins_%j.err
#SBATCH --account=lab
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=14G
#SBATCH --time=0-06:00:00
# Revision 3: ECE sensitivity to binning (CPU only; stored 8-bit probability maps, clean test, seed-42 models)
set -uo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"; cd "$ROOT"
source slurm/env.sh
"$SR_VENV/bin/python" -m srbench.revision3_extra ecebins --cache "$SR_CACHE" --split-file "$SR_SPLIT"
