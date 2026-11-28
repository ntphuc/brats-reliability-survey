#!/bin/bash
#SBATCH --job-name=sr_pop
#SBATCH --output=logs/sr_pop_%j.out
#SBATCH --error=logs/sr_pop_%j.err
#SBATCH --account=lab
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=14G
#SBATCH --gres=shard:1
#SBATCH --time=1-00:00:00
# PHASE 3b — population shift. GLI-trained models evaluated on BraTS 2023 PED (all 99) and MEN (200 random,
# seed 42), preprocessed exactly like GLI. Same methods as Phase 3 + TENT, with --conf-stats so that
# srbench.conformal (calibrated on clean GLI VAL) measures coverage under population shift.
# Output: results/phase4/eval/{ped,men}/<method>/test (same layout as Phase 4). Resumable.
set -uo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"; cd "$ROOT"
source slurm/env.sh
U="/data/users/$USER"; X="$U/datasets/brats2023_synapse/extracted"
declare -A RAW=( [ped]="$X/ASNR-MICCAI-BraTS2023-PED-Challenge-TrainingData/ASNR-MICCAI-BraTS2023-PED-Challenge-TrainingData"
                 [men]="$X/ASNR-MICCAI-BraTS2023-MEN-Challenge-TrainingData/BraTS-MEN-Train" )
declare -A NSUB=( [ped]=0 [men]=200 )
P1="$SR_RUNS/phase1"; P2="$SR_RUNS/phase2"; TD="results/phase2/temps"; FAIL=0
join() { local IFS=,; echo "$*"; }
DE5=$(join $(for s in 42 2026 3407 1234 777; do echo "$P1/segresnet_s$s/best.pt"; done))
B="$P1/segresnet_s42/best.pt"
LR=$(cat results/phase4/eval/tent_lr.txt 2>/dev/null || echo 1e-4)
for c in ped men; do
  CACHE="$U/cache/survey_${c}_v1"; SPLIT="$U/survey_data/${c}_split_v1.json"
  "$SR_VENV/bin/python" -m srbench.prepare_ext --raw "${RAW[$c]}" --cache "$CACHE" --split-out "$SPLIT" \
      --n "${NSUB[$c]}" --workers 5 || { echo "[pop] prepare $c FAILED"; FAIL=1; continue; }
  ev() {  # name ckpts [extra]
    local name=$1 ck=$2; shift 2
    echo "[pop] $(date '+%F %T') $c/$name"
    "$SR_VENV/bin/python" -m srbench.evaluate --name "$name" --split test --ckpts "$ck" --cache "$CACHE" \
        --split-file "$SPLIT" --conf-stats --out "results/phase4/eval/$c" "$@" || { echo "[pop] FAILED $c/$name"; FAIL=1; }
  }
  ev seg_s42         "$B"
  ev seg_ts_s42      "$B" --temps "$TD/seg_s42.json"
  for v in moddrop edl focal mbls ls; do ev seg_${v}_s42 "$P2/segresnet_${v}_s42/best.pt"; done
  ev swin_s42        "$P1/swinunetr_s42/best.pt"
  ev seg_tta_s42     "$B" --mode tta
  ev seg_mcd_s42     "$B" --mode mcd --T 10
  ev seg_de5         "$DE5"
  ev seg_tent_s42    "$B" --mode tent --tent-lr "$LR"
  "$SR_VENV/bin/python" -m srbench.analyze --eval "results/phase4/eval/$c" --split test --out "results/phase4/$c" > /dev/null || FAIL=1
done
"$SR_VENV/bin/python" -m srbench.conformal --root results/phase4/eval --out results/phase4 || FAIL=1
echo "[pop] end $(date '+%F %T') fail=$FAIL"
exit $FAIL
