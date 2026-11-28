# Shared paths for all survey_reliability jobs on the lab GPU server (sourced by every slurm script).
U="/data/users/$USER"
export SR_VENV="$U/venvs/survey"                    # torch + MONAI (created by run_uit.slurm)
export NN_VENV="$U/venvs/brats_nnunet_262"          # nnunetv2 2.6.2 (pre-existing)
export GLI_RAW="$U/datasets/BraTS2023_GLI_v001/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
export SR_CACHE="$U/cache/survey_gli_v1"            # preprocessed .npy cache
export SR_SPLIT="$U/survey_data/gli_split_v1.json"  # canonical patient-level split (never regenerate)
export SR_RUNS="$U/survey_runs"                     # checkpoints (large, NOT under results/)
export nnUNet_raw="$U/nnunet_survey/raw"
export nnUNet_preprocessed="$U/nnunet_survey/preprocessed"
export NN_RESULTS_BASE="$U/nnunet_survey/results"   # nnUNet_results = $NN_RESULTS_BASE/r<seed>
export nnUNet_results="${nnUNet_results:-$NN_RESULTS_BASE/r42}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="${SLURM_SUBMIT_DIR:-$PWD}${PYTHONPATH:+:$PYTHONPATH}"

# copy the small, paper-relevant files of a run into results/ (fetched by download_outputs.sh)
sr_export_run() {  # src_dir dst_dir
  mkdir -p "$2"
  for f in RUN.json log.jsonl val_metrics.csv val_summary.json DONE; do
    [[ -f "$1/$f" ]] && cp -f "$1/$f" "$2/"
  done
  return 0
}
