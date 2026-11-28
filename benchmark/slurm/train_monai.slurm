#!/bin/bash
#SBATCH --job-name=sr_train
#SBATCH --output=logs/sr_train_%x_%j.out
#SBATCH --error=logs/sr_train_%x_%j.err
#SBATCH --account=lab
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=14G
#SBATCH --gres=shard:1
#SBATCH --time=3-00:00:00
#SBATCH --signal=B:USR1@600

# PHASE 1 — one MONAI baseline run.  Submit with:
#   sbatch -J seg_s42 --export=ALL,MODEL=segresnet,SEED=42 slurm/train_monai.slurm
# Resumable (last.pt); resubmitting the same MODEL/SEED continues training. BATCH (1–4) default 2.
set -uo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"
mkdir -p logs
source slurm/env.sh
: "${MODEL:?set MODEL}" "${SEED:?set SEED}"
BATCH="${BATCH:-2}"
EPOCHS="${EPOCHS:-250}"
PHASE="${PHASE:-phase1}"
VARIANT="${VARIANT:-}"     # Phase 2: focal | ls | mbls | edl | moddrop  (empty = Phase-1 baseline)
case "$VARIANT" in
  "")      EXTRA=() ;;
  focal)   EXTRA=(--loss dicefocal) ;;
  ls)      EXTRA=(--loss ls) ;;
  mbls)    EXTRA=(--loss mbls) ;;
  edl)     EXTRA=(--loss edl) ;;
  moddrop) EXTRA=(--moddrop 0.5) ;;
  *) echo "unknown VARIANT=$VARIANT"; exit 2 ;;
esac
RUN="${MODEL}${VARIANT:+_$VARIANT}_s${SEED}"
OUT="$SR_RUNS/$PHASE/$RUN"
echo "[env] host=$(hostname) job=${SLURM_JOB_ID:-none} run=$RUN batch=$BATCH start=$(date '+%F %T')"

# Auto-restart: systemd-logind RemoveIPC on this server wipes the user's /dev/shm whenever the user's last SSH
# session closes, which kills DataLoader workers ("could not unlink the shared memory file"). last.pt is written
# every epoch, so a restart loses < 1 epoch. Stops on success (DONE), on a USR1/TERM stop request, or after MAX_RESTARTS.
MAX_RESTARTS="${MAX_RESTARTS:-40}"
STOP=0; PID=""
trap 'echo "[signal] forwarding USR1 to $PID"; STOP=1; [[ -n "$PID" ]] && kill -USR1 $PID' USR1
for (( attempt=0; attempt<=MAX_RESTARTS; attempt++ )); do
  "$SR_VENV/bin/python" -m srbench.train --model "$MODEL" --seed "$SEED" --cache "$SR_CACHE" --split "$SR_SPLIT" \
    --out "$OUT" --epochs "$EPOCHS" --iters 250 --batch "$BATCH" --workers 5 "${EXTRA[@]}" &
  PID=$!
  while true; do wait $PID; RC=$?; kill -0 $PID 2>/dev/null || break; done   # wait may be interrupted by the trap
  [[ -f "$OUT/DONE" || $RC -eq 0 || $STOP -eq 1 ]] && break
  echo "[restart] $(date '+%F %T') rc=$RC attempt=$((attempt+1))/$MAX_RESTARTS -> resuming from last.pt in 30 s"
  sleep 30
done
sr_export_run "$OUT" "results/$PHASE/$RUN"
echo "[end] $(date '+%F %T') rc=$RC"
exit $RC
