#!/bin/bash
#SBATCH --job-name=brats_dl
#SBATCH --output=logs/brats_dl_%j.out
#SBATCH --error=logs/brats_dl_%j.err
#SBATCH --account=lab
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00

# Job 0 — download BraTS 2023 data from Synapse (CPU only, no GPU requested).
#   Data  -> $DATA_ROOT (outside the project; never synced back)
#   Report-> results/data_download/download_report.json (small; fetched by download_outputs.sh)
# Token: ~/.synapseConfig on the HPC (never copied into this project).
# Resumable: finished IDs have $DATA_ROOT/.done/<id>.json.
# Options (env): META_ONLY=1 (only list names/sizes), DELETE_ARCHIVE=1 (remove zips after verified extraction)
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"
mkdir -p logs results/data_download

# syn51514055.3 = BraTS2023 MEN training (18.8GB) | syn51615054.1 = PED training (1.9GB)
# syn51514132.1 = GLI training (12.3GB) -> already on disk (datasets/BraTS2023_GLI_v001), not re-downloaded.
SYN_IDS="${SYN_IDS:-syn51615054.1 syn51514055.3}"
# Server the lab GPU server: user space /data/users/$USER. BraTS 2023 GLI (1251 cases) already at
# /data/users/$USER/datasets/BraTS2023_GLI_v001 -> this job fetches the remaining subsets.
DATA_ROOT="${DATA_ROOT:-/data/users/$USER/datasets/brats2023_synapse}"
VENV="${SYN_VENV:-/data/users/$USER/venvs/synapse}"
BASE_PY="${BASE_PY:-/usr/bin/python3}"

echo "[env] host=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date '+%F %T')"
echo "[env] DATA_ROOT=$DATA_ROOT  IDS=$SYN_IDS"
if [[ ! -f "$HOME/.synapseConfig" && -z "${SYNAPSE_AUTH_TOKEN:-}" ]]; then
  echo "FATAL: no ~/.synapseConfig and no SYNAPSE_AUTH_TOKEN" >&2; exit 2
fi
chmod 600 "$HOME/.synapseConfig" 2>/dev/null || true
mkdir -p "$DATA_ROOT"
df -h "$DATA_ROOT" | tee results/data_download/df_before.txt

# Dedicated small venv for synapseclient (kept apart from the training venv).
if [[ ! -x "$VENV/bin/python" ]]; then
  if [[ -x "$BASE_PY" ]]; then PY0="$BASE_PY"; else PY0="$(command -v python3)"; fi
  echo "[venv] creating $VENV from $PY0"
  "$PY0" -m venv "$VENV" || /data/users/$USER/venvs/gputest/bin/python -m venv "$VENV"
fi
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
"$VENV/bin/python" -c "import synapseclient" 2>/dev/null || \
  "$VENV/bin/python" -m pip install --quiet --upgrade pip "synapseclient>=4,<5"
"$VENV/bin/python" -c "import synapseclient; print('[env] synapseclient', synapseclient.__version__)"

EXTRA=()
[[ "${META_ONLY:-0}" == "1" ]] && EXTRA+=(--metadata-only)
[[ "${DELETE_ARCHIVE:-0}" == "1" ]] && EXTRA+=(--delete-archive)

set +e
# shellcheck disable=SC2086
"$VENV/bin/python" -u scripts/download_brats.py --ids $SYN_IDS \
  --data-root "$DATA_ROOT" --report-dir results/data_download "${EXTRA[@]}"
RC=$?
set -e

df -h "$DATA_ROOT" | tee results/data_download/df_after.txt
du -sh "$DATA_ROOT"/* 2>/dev/null | tee results/data_download/du.txt || true
echo "[end] $(date '+%F %T') rc=$RC"
exit $RC
