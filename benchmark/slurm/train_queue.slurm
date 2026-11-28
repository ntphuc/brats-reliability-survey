#!/bin/bash
#SBATCH --job-name=sr_q
#SBATCH --output=logs/sr_q_%j.out
#SBATCH --error=logs/sr_q_%j.err
#SBATCH --account=lab
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=14G
#SBATCH --gres=shard:1
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:USR1@900

# SHARED-SERVER MODE (2026-11-16): the server is ONE node (24 CPU, 58 GB RAM, 1 GPU = 4 shards) used by the whole lab.
# Instead of one big pack job (22 CPU / 54 GB / 4 shards = the whole machine), this runs ONE training run per job with
# a small footprint (6 CPU / 14 GB / 1 shard) and then submits itself for the next run in QUEUE.
# Only one job of ours is ever queued/running at a time, so ~3/4 of the machine stays free for others.
#   sbatch --export=ALL,QUEUE="nnunet:2026 segresnet:3407 swinunetr:42" slurm/train_queue.slurm
# Each entry is model:seed (nnunet | segresnet | swinunetr). Every run is resumable: a run that is not finished when the
# job ends (time limit, preemption, crash) is put back at the head of the queue (max QMAX_TRIES consecutive tries).
set -uo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"
mkdir -p logs
source slurm/env.sh
: "${QUEUE:?set QUEUE}"
TRIES="${TRIES:-1}"
QMAX_TRIES="${QMAX_TRIES:-4}"
read -r -a Q <<< "$QUEUE"
r="${Q[0]}"; REST="${Q[*]:1}"
m="${r%%:*}"; s="${r##*:}"
v=""; [[ "$m" == *+* ]] && { v="${m#*+}"; m="${m%%+*}"; }   # Phase 2: model+variant:seed, e.g. segresnet+focal:42
PH="phase1"; [[ -n "$v" ]] && PH="phase2"
name="${m}${v:+_$v}_s${s}"; [[ "$m" == "eval" ]] && name="eval_${s}"
JOB="${SLURM_JOB_ID:-local}"
log="logs/q_${JOB}_${name}.log"
echo "[queue] host=$(hostname) job=$JOB run=$r try=$TRIES rest=[$REST] start=$(date '+%F %T') log=$log"

STOP=0; CHILD=""
if [[ "$m" == "eval" ]]; then
  # Phase 2 evaluation group (slurm/eval_group.sh). Resumable: finished evaluations are skipped.
  bash slurm/eval_group.sh "$s" > "$log" 2>&1 &
  CHILD=$!
  trap 'echo "[queue] USR1 (eval group resumes on requeue)"; STOP=1' USR1
  done_flag="results/phase2/eval/.group_${s}.done"
  [[ "$s" == "smoke" ]] && done_flag="results/phase2/smoke_eval/.group_smoke.done"
  [[ "$s" == "p3" ]] && done_flag="results/phase3/eval/.group_p3.done"
  [[ "$s" == "p3smoke" ]] && done_flag="results/phase3/smoke_eval/.group_p3smoke.done"
  [[ "$s" == "p4" ]] && done_flag="results/phase4/eval/.group_p4.done"
  [[ "$s" == "p4smoke" ]] && done_flag="results/phase4/smoke_eval/.group_p4smoke.done"
elif [[ "$m" == "nnunet" ]]; then
  SEED="$s" bash slurm/train_nnunet.slurm > "$log" 2>&1 &
  CHILD=$!
  # nnU-Net has no USR1 handler (it checkpoints every 50 epochs itself), so do not forward the signal.
  trap 'echo "[queue] USR1 (nnU-Net keeps running until the limit)"; STOP=1' USR1
  done_flag="$NN_RESULTS_BASE/r$s/Dataset501_BraTS23GLI/${TRAINER:-nnUNetTrainer_250epochs}__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth"
else
  MODEL="$m" SEED="$s" VARIANT="$v" PHASE="$PH" bash slurm/train_monai.slurm > "$log" 2>&1 &
  CHILD=$!
  trap 'echo "[queue] USR1 -> $CHILD"; STOP=1; kill -USR1 "$CHILD" 2>/dev/null' USR1
  done_flag="$SR_RUNS/$PH/$name/DONE"
fi
while true; do wait "$CHILD"; RC=$?; kill -0 "$CHILD" 2>/dev/null || break; done
echo "[queue] $name finished rc=$RC $(date '+%F %T')"

if [[ -f "$done_flag" ]]; then
  NEXT="$REST"; NTRIES=1
elif (( TRIES < QMAX_TRIES )); then
  echo "[queue] $name not finished -> back to head of queue"
  NEXT="$r${REST:+ $REST}"; NTRIES=$((TRIES+1))
else
  echo "[queue] $name failed $TRIES times -> dropped (check $log)"
  NEXT="$REST"; NTRIES=1
fi

if [[ -n "${NEXT// }" ]]; then
  nid=$(sbatch --parsable --dependency=afterany:"$JOB" \
        --export=ALL,QUEUE="$NEXT",TRIES="$NTRIES" slurm/train_queue.slurm)
  echo "[queue] next job $nid queue=[$NEXT]"
else
  echo "[queue] queue empty -> all done"
fi
exit $RC
