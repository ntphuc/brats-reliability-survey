#!/bin/bash
#SBATCH --job-name=sr_pack
#SBATCH --output=logs/sr_pack_%j.out
#SBATCH --error=logs/sr_pack_%j.err
#SBATCH --account=lab
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=22
#SBATCH --mem=54G
#SBATCH --gres=shard:4
#SBATCH --time=3-00:00:00
#SBATCH --signal=B:USR1@900

# PHASE 1 — several baseline runs packed into ONE job (QOS on this server: 1 running job per user).
# All runs share the single GPU (4 shards = whole card) and run concurrently.
#   sbatch --export=ALL,RUNS="nnunet:42 segresnet:42 swinunetr:42 segresnet:2026" slurm/train_pack.slurm
# Each entry is model:seed (model = nnunet | segresnet | swinunetr). Every run is resumable, so a pack
# that hits the time limit can simply be resubmitted with the same RUNS.
# GROUPING RULE (measured 2026-11-16): do NOT mix swinunetr with CNN runs. Under GPU time-slicing Swin starves the
# others (SegResNet 77 -> 340 s/epoch, nnU-Net 92 -> 290 s/epoch, board at 154 W instead of ~550 W).
# Pack CNNs (nnunet/segresnet) together and Swin runs together.
set -uo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"
mkdir -p logs
: "${RUNS:?set RUNS}"
JOB="${SLURM_JOB_ID:-local}"
echo "[pack] host=$(hostname) job=$JOB runs=[$RUNS] start=$(date '+%F %T')"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

declare -A PIDS
SIGPIDS=()   # only MONAI runs trap USR1 (they checkpoint + exit); nnU-Net checkpoints on its own
for r in $RUNS; do
  m="${r%%:*}"; s="${r##*:}"; name="${m}_s${s}"
  log="logs/pack_${JOB}_${name}.log"
  if [[ "$m" == "nnunet" ]]; then
    SEED="$s" bash slurm/train_nnunet.slurm > "$log" 2>&1 &
  else
    MODEL="$m" SEED="$s" bash slurm/train_monai.slurm > "$log" 2>&1 &
    SIGPIDS+=($!)
  fi
  PIDS[$name]=$!
  echo "[pack] started $name pid=${PIDS[$name]} log=$log"
  sleep 20   # stagger start-up (cudnn benchmark, dataloader spawn)
done

trap 'echo "[pack] USR1 -> MONAI children"; for p in "${SIGPIDS[@]}"; do kill -USR1 "$p" 2>/dev/null; done' USR1

FAIL=0
for name in "${!PIDS[@]}"; do
  pid=${PIDS[$name]}
  while true; do            # wait can be interrupted by the USR1 trap -> loop until the child is gone
    wait "$pid"; rc=$?
    kill -0 "$pid" 2>/dev/null || break
  done
  echo "[pack] $name finished rc=$rc $(date '+%F %T')"
  (( rc != 0 )) && FAIL=1
done
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo "[pack] end $(date '+%F %T') fail=$FAIL"
exit $FAIL
