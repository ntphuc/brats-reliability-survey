#!/bin/bash
#SBATCH --job-name=sr_fm
#SBATCH --output=logs/sr_fm_%j.out
#SBATCH --error=logs/sr_fm_%j.err
#SBATCH --account=lab
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=14G
#SBATCH --gres=shard:1
#SBATCH --time=1-00:00:00
# PHASE 2b (E1) — MedSAM with oracle box prompts, clean VAL (conformal calibration) + TEST clean and 5 shifts.
# Writes into results/phase4/eval/<condition>/medsam/<split> (same layout as eval_group.sh p4), then reruns
# srbench.conformal. Resumable: finished evaluations are skipped. Submit after the p4 queue job:
#   sbatch --dependency=afterany:<p4 job> slurm/medsam.slurm
set -uo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"; cd "$ROOT"
source slurm/env.sh
export HF_HOME="/data/users/$USER/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
E4B="results/phase4/eval"; FAIL=0
ev() {  # name split [extra args...]
  local name=$1 split=$2; shift 2
  echo "[medsam] $(date '+%F %T') $name/$split $*"
  "$SR_VENV/bin/python" -m srbench.evaluate --name "$name" --split "$split" --ckpts none --mode medsam \
      --cache "$SR_CACHE" --split-file "$SR_SPLIT" --conf-stats "$@" || { echo "[medsam] FAILED $name/$split"; FAIL=1; }
}
# smoke: 2 cases, throw-away folder; stop if it fails
ev medsam val --max-cases 2 --out results/phase4/smoke_eval/medsam_smoke
(( FAIL == 0 )) || { echo "[medsam] smoke failed -> stop"; exit 1; }
ev medsam val --out "$E4B/none"
for sh in none miss:t1c miss:t2f noise:0.5 bias:0.6 lowres:5; do
  tag=${sh//:/-}; tag=${tag//+/_}
  ev medsam test --shift "$sh" --out "$E4B/$tag"
done
"$SR_VENV/bin/python" -m srbench.conformal --root "$E4B" --out results/phase4 || FAIL=1
for d in "$E4B"/*/; do   # standard metrics per condition (incl. TENT and MedSAM)
  t=$(basename "$d"); [[ $t == tune ]] && continue
  "$SR_VENV/bin/python" -m srbench.analyze --eval "$d" --split test --out "results/phase4/$t" > /dev/null || FAIL=1
done
echo "[medsam] end $(date '+%F %T') fail=$FAIL"
exit $FAIL
