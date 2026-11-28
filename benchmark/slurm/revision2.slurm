#!/bin/bash
#SBATCH --job-name=sr_rev2
#SBATCH --output=logs/sr_rev2_%j.out
#SBATCH --error=logs/sr_rev2_%j.err
#SBATCH --account=lab
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=14G
#SBATCH --gres=shard:1
#SBATCH --time=1-00:00:00
# REVISION round 3 (comparison with similar MedIA papers). Resumable; writes only to results/revision2/eval.
#  R1  pairwise Dice between sample predictions (Roy 2019; recommended by Zenk et al. 2025, MedIA) as a case-level
#      failure score for the sampling methods (DE5, MC dropout, TTA, Swin MC dropout), clean + key shifts + PED/MEN
#  R2  seeds 2026/3407 for the conditions whose conclusions rested on seed 42 only: FLAIR missing, raw bias field,
#      raw motion, PED (baseline, TS, ModDrop, EDL, focal)
set -uo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"; cd "$ROOT"
source slurm/env.sh
U="/data/users/$USER"; P1="$SR_RUNS/phase1"; P2="$SR_RUNS/phase2"; TD="results/phase2/temps"; FAIL=0
R=results/revision2/eval
join() { local IFS=,; echo "$*"; }
DE5=$(join $(for s in 42 2026 3407 1234 777; do echo "$P1/segresnet_s$s/best.pt"; done))
B="$P1/segresnet_s42/best.pt"; SW="$P1/swinunetr_s42/best.pt"
ev() {  # out name ckpts cache splitfile [extra]
  local out=$1 name=$2 ck=$3 cache=$4 sf=$5; shift 5
  echo "[rev2] $(date '+%F %T') $out/$name $*"
  "$SR_VENV/bin/python" -m srbench.evaluate --name "$name" --split test --ckpts "$ck" --cache "$cache" \
      --split-file "$sf" --out "$out" "$@" || { echo "[rev2] FAILED $out/$name"; FAIL=1; }
}
# condition -> "cache splitfile shiftarg"
declare -A C=(
  [clean]="$SR_CACHE $SR_SPLIT none"
  [miss-t1c]="$SR_CACHE $SR_SPLIT miss:t1c"
  [miss-t2f]="$SR_CACHE $SR_SPLIT miss:t2f"
  [noise-0.5]="$SR_CACHE $SR_SPLIT noise:0.5"
  [bias-0.6]="$SR_CACHE $SR_SPLIT bias:0.6"
  [lowres-5]="$SR_CACHE $SR_SPLIT lowres:5"
  [raw-rbias-0.5]="$U/cache/survey_gli_shift/raw-rbias-0.5 $SR_SPLIT none"
  [raw-rnoise-0.08]="$U/cache/survey_gli_shift/raw-rnoise-0.08 $SR_SPLIT none"
  [raw-motion-4]="$U/cache/survey_gli_shift/raw-motion-4 $SR_SPLIT none"
  [raw-ghost-0.6]="$U/cache/survey_gli_shift/raw-ghost-0.6 $SR_SPLIT none"
  [ped]="$U/cache/survey_ped_v1 $U/survey_data/ped_split_v1.json none"
  [men]="$U/cache/survey_men_v1 $U/survey_data/men_split_v1.json none"
)
run() {  # cond name ckpts [extra]
  local cond=$1 name=$2 ck=$3; shift 3
  read -r cache sf sh <<< "${C[$cond]}"
  ev "$R/$cond" "$name" "$ck" "$cache" "$sf" --shift "$sh" "$@"
}

# ---- smoke (2 cases): pairwise Dice code path; stop on failure ----
ev results/revision2/smoke s_de2 "$(join $B $P1/segresnet_s2026/best.pt)" "$SR_CACHE" "$SR_SPLIT" --max-cases 2
ev results/revision2/smoke s_mcd "$B" "$SR_CACHE" "$SR_SPLIT" --max-cases 2 --mode mcd --T 3
grep -q pdice_ET results/revision2/smoke/s_de2/test/cases.csv || { echo "[rev2] smoke: no pdice column"; FAIL=1; }
(( FAIL == 0 )) || { echo "[rev2] smoke failed -> stop"; exit 1; }

# ---- R1: pairwise Dice for the sampling methods ----
for cond in clean miss-t1c miss-t2f noise-0.5 bias-0.6 lowres-5 raw-rbias-0.5 raw-rnoise-0.08 raw-motion-4 raw-ghost-0.6 ped men; do
  run $cond seg_de5     "$DE5"
  run $cond seg_mcd_s42 "$B" --mode mcd --T 10
  run $cond seg_tta_s42 "$B" --mode tta
done
for cond in clean miss-t1c miss-t2f raw-rbias-0.5 men; do
  run $cond swin_mcd_s42 "$SW" --mode mcd --T 10
done

# ---- R2: extra seeds where a conclusion rested on seed 42 only ----
for s in 2026 3407; do
  for cond in miss-t2f raw-rbias-0.5 raw-motion-4 ped; do
    run $cond seg_s$s    "$P1/segresnet_s$s/best.pt"
    run $cond seg_ts_s$s "$P1/segresnet_s$s/best.pt" --temps "$TD/seg_s$s.json"
    for v in moddrop edl focal; do run $cond seg_${v}_s$s "$P2/segresnet_${v}_s$s/best.pt"; done
  done
done
echo "[rev2] end $(date '+%F %T') fail=$FAIL"
exit $FAIL
