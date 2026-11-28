#!/bin/bash
#SBATCH --job-name=sr_rev1
#SBATCH --output=logs/sr_rev1_%j.out
#SBATCH --error=logs/sr_rev1_%j.err
#SBATCH --account=lab
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=14G
#SBATCH --gres=shard:1
#SBATCH --time=1-00:00:00
# REVISION round 1 (internal referee): extra experiments. Resumable (finished evaluations are skipped).
#  M6  proper MC dropout: Swin-UNETR (17 dropout layers) MCD, in distribution x3 seeds + key shifts (seed 42)
#  M11 seeds 2026/3407 for key shifts (T1Gd missing, bias field, MEN) of baseline / ModDrop / EDL / focal
#  M12 artefacts on RAW intensities (TorchIO bias field, Rician noise, k-space motion, ghosting), cached once
#  M8  MedSAM with automatic (non-oracle) box prompts from the baseline prediction, + conformal stats
set -uo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"; cd "$ROOT"
source slurm/env.sh
U="/data/users/$USER"; P1="$SR_RUNS/phase1"; P2="$SR_RUNS/phase2"; TD="results/phase2/temps"; FAIL=0
export HF_HOME="$U/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
join() { local IFS=,; echo "$*"; }
DE5=$(join $(for s in 42 2026 3407 1234 777; do echo "$P1/segresnet_s$s/best.pt"; done))
B="$P1/segresnet_s42/best.pt"
ev() {  # out name split ckpts cache splitfile [extra]
  local out=$1 name=$2 split=$3 ck=$4 cache=$5 sf=$6; shift 6
  echo "[rev1] $(date '+%F %T') $out/$name/$split $*"
  "$SR_VENV/bin/python" -m srbench.evaluate --name "$name" --split "$split" --ckpts "$ck" --cache "$cache" \
      --split-file "$sf" --out "$out" "$@" || { echo "[rev1] FAILED $out/$name"; FAIL=1; }
}
G() { ev "$1" "$2" test "$3" "$SR_CACHE" "$SR_SPLIT" "${@:4}"; }   # GLI test

# ---- smoke (2 cases) of every new code path; stop on failure ----
SM=results/revision1/smoke
"$SR_VENV/bin/python" -m srbench.make_shift_cache --shift motion:4 --cache "$SR_CACHE" --split-file "$SR_SPLIT" \
   --raw-dir "$GLI_RAW" --out "$SM/cache_motion" --max-cases 2 --workers 2 || FAIL=1
ev $SM s_motion test "$B" "$SM/cache_motion" "$SR_SPLIT" --max-cases 2
ev $SM s_rbias  test "$B" "$SR_CACHE" "$SR_SPLIT" --max-cases 2 --shift rbias:0.5
ev $SM s_auto   test none "$SR_CACHE" "$SR_SPLIT" --max-cases 2 --mode medsam --medsam-auto "$B" --conf-stats
ev $SM s_swmcd  test "$P1/swinunetr_s42/best.pt" "$SR_CACHE" "$SR_SPLIT" --max-cases 2 --mode mcd --T 2
(( FAIL == 0 )) || { echo "[rev1] smoke failed -> stop"; exit 1; }

# ---- M6: Swin-UNETR MC dropout ----
for s in 42 2026 3407; do G results/phase2/eval swin_mcd_s$s "$P1/swinunetr_s$s/best.pt" --mode mcd --T 10; done
for sh in miss:t1c bias:0.6 lowres:5; do
  tag=${sh//:/-}; G results/phase3/eval/$tag swin_mcd_s42 "$P1/swinunetr_s42/best.pt" --mode mcd --T 10 --shift $sh
done

# ---- M11: more seeds on key shifts ----
for s in 2026 3407; do
  for sh in miss:t1c bias:0.6; do
    tag=${sh//:/-}; O=results/phase3/eval/$tag
    G $O seg_s$s "$P1/segresnet_s$s/best.pt" --shift $sh
    for v in moddrop edl focal; do G $O seg_${v}_s$s "$P2/segresnet_${v}_s$s/best.pt" --shift $sh; done
  done
  MC="$U/cache/survey_men_v1"; MS="$U/survey_data/men_split_v1.json"; O=results/phase4/eval/men
  ev $O seg_s$s test "$P1/segresnet_s$s/best.pt" "$MC" "$MS" --conf-stats
  for v in moddrop edl focal; do ev $O seg_${v}_s$s test "$P2/segresnet_${v}_s$s/best.pt" "$MC" "$MS" --conf-stats; done
done

# ---- M12: realistic artefacts on raw intensities ----
for sh in rbias:0.5 rnoise:0.08 motion:4 ghost:0.6; do
  tag=raw-${sh//:/-}; C="$U/cache/survey_gli_shift/$tag"
  "$SR_VENV/bin/python" -m srbench.make_shift_cache --shift $sh --cache "$SR_CACHE" --split-file "$SR_SPLIT" \
      --raw-dir "$GLI_RAW" --out "$C" --workers 5 || { FAIL=1; continue; }
  O=results/phase3/eval/$tag
  ev $O seg_s42      test "$B" "$C" "$SR_SPLIT"
  ev $O seg_ts_s42   test "$B" "$C" "$SR_SPLIT" --temps "$TD/seg_s42.json"
  for v in moddrop edl focal; do ev $O seg_${v}_s42 test "$P2/segresnet_${v}_s42/best.pt" "$C" "$SR_SPLIT"; done
  ev $O swin_s42     test "$P1/swinunetr_s42/best.pt" "$C" "$SR_SPLIT"
  ev $O seg_tta_s42  test "$B" "$C" "$SR_SPLIT" --mode tta
  ev $O seg_de5      test "$DE5" "$C" "$SR_SPLIT"
  ev $O swin_mcd_s42 test "$P1/swinunetr_s42/best.pt" "$C" "$SR_SPLIT" --mode mcd --T 10
done

# ---- M8: MedSAM with automatic prompts (conformal calibrated on clean VAL) ----
O4=results/phase4/eval
ev $O4/none medsam_auto val none "$SR_CACHE" "$SR_SPLIT" --mode medsam --medsam-auto "$B" --conf-stats
for sh in none miss:t1c miss:t2f noise:0.5 bias:0.6 lowres:5; do
  tag=${sh//:/-}
  G $O4/$tag medsam_auto none --mode medsam --medsam-auto "$B" --conf-stats --shift $sh
done

# ---- analyses ----
for d in results/phase3/eval/*/; do t=$(basename $d); "$SR_VENV/bin/python" -m srbench.analyze --eval $d --split test --out results/phase3/$t > /dev/null || FAIL=1; done
for d in results/phase4/eval/*/; do t=$(basename $d); [[ $t == tune ]] && continue; "$SR_VENV/bin/python" -m srbench.analyze --eval $d --split test --out results/phase4/$t > /dev/null || FAIL=1; done
"$SR_VENV/bin/python" -m srbench.analyze --eval results/phase2/eval --split test --out results/phase2 > /dev/null || FAIL=1
"$SR_VENV/bin/python" -m srbench.conformal --root results/phase4/eval --out results/phase4 || FAIL=1
echo "[rev1] end $(date '+%F %T') fail=$FAIL"
exit $FAIL
