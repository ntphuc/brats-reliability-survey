#!/bin/bash
# PHASE 2 — reliability evaluations, run inside a train_queue.slurm job (queue entry "eval:<group>").
#   group p1: Phase-1 checkpoints  -> single / TS / MC dropout / TTA / deep ensemble (SegResNet) + Swin single / DE
#   group p2: Phase-2 variants     -> focal / LS / MbLS / EDL / modality dropout (3 seeds each)
# Temperatures are fitted on VAL, everything is reported on TEST. Each evaluation is skipped if its summary exists,
# so the group is resumable. Writes results/phase2/eval/.group_<g>.done when every evaluation succeeded.
set -uo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"; cd "$ROOT"
source slurm/env.sh
G="${1:?group}"
E="results/phase2/eval"; TD="results/phase2/temps"; mkdir -p "$E" "$TD"
P1="$SR_RUNS/phase1"; P2="$SR_RUNS/phase2"
FAIL=0
ev() {  # name split ckpts [extra args...]
  local name=$1 split=$2 ck=$3; shift 3
  echo "[eval] $(date '+%F %T') $name/$split"
  "$SR_VENV/bin/python" -m srbench.evaluate --name "$name" --split "$split" --ckpts "$ck" \
      --cache "$SR_CACHE" --split-file "$SR_SPLIT" --out "$E" "$@" || { echo "[eval] FAILED $name/$split"; FAIL=1; }
}
join() { local IFS=,; echo "$*"; }

case "$G" in
smoke)   # 2 cases, every code path, writes to a throw-away dir
  E="results/phase2/smoke_eval"; TD="$E/temps"; mkdir -p "$TD"
  ev s_plain val  "$P1/segresnet_s42/best.pt" --max-cases 2 --fit-temps "$TD/t.json" --save-probs
  ev s_ts    test "$P1/segresnet_s42/best.pt" --max-cases 2 --temps "$TD/t.json"
  ev s_mcd   test "$P1/segresnet_s42/best.pt" --max-cases 2 --mode mcd --T 3 --save-probs
  ev s_tta   test "$P1/segresnet_s42/best.pt" --max-cases 2 --mode tta
  ev s_de2   test "$(join $P1/segresnet_s42/best.pt $P1/segresnet_s2026/best.pt)" --max-cases 2
  ev s_swin  test "$P1/swinunetr_s42/best.pt" --max-cases 2 --mode mcd --T 2
  for v in dicefocal ls mbls edl moddrop; do   # 1-epoch training smoke for every Phase-2 objective
    ex=(--loss "$v"); [[ $v == moddrop ]] && ex=(--moddrop 0.5)
    "$SR_VENV/bin/python" -m srbench.train --model segresnet --seed 1 --cache "$SR_CACHE" --split "$SR_SPLIT" \
      --out "$E/train_$v" --epochs 1 --iters 3 --batch 2 --workers 2 --val-every 1 --val-max 1 "${ex[@]}" \
      || { echo "[smoke] train $v FAILED"; FAIL=1; }
  done
  ev s_edl test "$E/train_edl/best.pt" --max-cases 2 --save-probs
  ;;
p1)
  SEEDS=(42 2026 3407 1234 777)
  for s in "${SEEDS[@]}"; do
    sp=(); [[ $s == 42 ]] && sp=(--save-probs)
    ev seg_s$s     val  "$P1/segresnet_s$s/best.pt" --fit-temps "$TD/seg_s$s.json" "${sp[@]}"
    ev seg_s$s     test "$P1/segresnet_s$s/best.pt" "${sp[@]}"
    ev seg_ts_s$s  test "$P1/segresnet_s$s/best.pt" --temps "$TD/seg_s$s.json" "${sp[@]}"
  done
  ev seg_ts_s42 val "$P1/segresnet_s42/best.pt" --temps "$TD/seg_s42.json" --save-probs
  for s in 42 2026 3407; do
    sp=(); [[ $s == 42 ]] && sp=(--save-probs)
    ev seg_mcd_s$s test "$P1/segresnet_s$s/best.pt" --mode mcd --T 10 "${sp[@]}"
    ev seg_tta_s$s test "$P1/segresnet_s$s/best.pt" --mode tta "${sp[@]}"
  done
  ev seg_mcd_s42 val "$P1/segresnet_s42/best.pt" --mode mcd --T 10 --save-probs
  ev seg_tta_s42 val "$P1/segresnet_s42/best.pt" --mode tta --save-probs
  DE5=$(join $(for s in "${SEEDS[@]}"; do echo "$P1/segresnet_s$s/best.pt"; done))
  DE3=$(join $P1/segresnet_s42/best.pt $P1/segresnet_s2026/best.pt $P1/segresnet_s3407/best.pt)
  ev seg_de5 test "$DE5" --save-probs
  ev seg_de5 val  "$DE5" --save-probs
  ev seg_de3 test "$DE3"
  for s in 42 2026 3407; do
    sp=(); [[ $s == 42 ]] && sp=(--save-probs)
    ev swin_s$s test "$P1/swinunetr_s$s/best.pt" "${sp[@]}"
  done
  ev swin_de3 test "$(join $P1/swinunetr_s42/best.pt $P1/swinunetr_s2026/best.pt $P1/swinunetr_s3407/best.pt)"
  ;;
p2)
  for v in focal ls mbls edl moddrop; do
    for s in 42 2026 3407; do
      sp=(); [[ $s == 42 ]] && sp=(--save-probs)
      ev seg_${v}_s$s test "$P2/segresnet_${v}_s$s/best.pt" "${sp[@]}"
    done
    ev seg_${v}_s42 val "$P2/segresnet_${v}_s42/best.pt" --save-probs
  done
  ;;
p3|p3smoke)   # PHASE 3 — test-time shifts (evaluate.py --shift), seed-42 models + DE5; one folder per shift
  SH=(miss:t1c miss:t2f miss:t1n miss:t2w miss:t1n+t1c noise:0.25 noise:0.5 bias:0.3 bias:0.6 lowres:3 lowres:5)
  MX=(); E3B="results/phase3/eval"
  if [[ $G == p3smoke ]]; then SH=(miss:t1c+t2f noise:0.5 bias:0.6 lowres:5); MX=(--max-cases 2); E3B="results/phase3/smoke_eval"; fi
  DE5=$(join $(for s in 42 2026 3407 1234 777; do echo "$P1/segresnet_s$s/best.pt"; done))
  for sh in "${SH[@]}"; do
    tag=${sh//:/-}; tag=${tag//+/_}; E3="$E3B/$tag"; mkdir -p "$E3"
    x=(--shift "$sh" --out "$E3" "${MX[@]}")
    ev seg_s42         test "$P1/segresnet_s42/best.pt" "${x[@]}"
    ev seg_ts_s42      test "$P1/segresnet_s42/best.pt" --temps "$TD/seg_s42.json" "${x[@]}"
    for v in moddrop edl focal mbls ls; do
      ev seg_${v}_s42  test "$P2/segresnet_${v}_s42/best.pt" "${x[@]}"
    done
    ev swin_s42        test "$P1/swinunetr_s42/best.pt" "${x[@]}"
    ev seg_tta_s42     test "$P1/segresnet_s42/best.pt" --mode tta "${x[@]}"
    ev seg_mcd_s42     test "$P1/segresnet_s42/best.pt" --mode mcd --T 10 "${x[@]}"
    ev seg_de5         test "$DE5" "${x[@]}"
  done
  E="$E3B"
  ;;
p4|p4smoke)   # PHASE 2b/4 — TENT (I3) + conformal statistics (I4), clean VAL for calibration, TEST clean + shifts
  SH=(none miss:t1c miss:t2f miss:t1n miss:t2w miss:t1n+t1c noise:0.25 noise:0.5 bias:0.3 bias:0.6 lowres:3 lowres:5)
  MX=(); E4B="results/phase4/eval"; NT=40
  if [[ $G == p4smoke ]]; then SH=(none bias:0.6); MX=(--max-cases 2); E4B="results/phase4/smoke_eval"; NT=2; fi
  DE5=$(join $(for s in 42 2026 3407 1234 777; do echo "$P1/segresnet_s$s/best.pt"; done))
  B="$P1/segresnet_s42/best.pt"
  # (1) TENT learning rate chosen on VAL (first NT cases), clean + bias field, 10 steps
  for lr in 1e-4 1e-3; do
    for sh in none bias:0.6; do
      tag=${sh//:/-}
      ev tent_lr$lr val "$B" --mode tent --tent-lr $lr --shift "$sh" --max-cases $NT --out "$E4B/tune/$tag"
    done
  done
  LR=$("$SR_VENV/bin/python" - "$E4B/tune" <<'PY'
import json, sys, pathlib
root = pathlib.Path(sys.argv[1]); best = None
for lr in ("1e-4", "1e-3"):
    ds = [json.loads(p.read_text())["Dice_mean"] for p in root.glob(f"*/tent_lr{lr}/val/summary.json")]
    if len(ds) == 2 and (best is None or sum(ds) > best[1]): best = (lr, sum(ds))
print(best[0] if best else "1e-4")
PY
)
  echo "[p4] TENT lr selected on VAL: $LR"; echo "$LR" > "$E4B/tent_lr.txt"
  # (2) calibration split for conformal: clean VAL
  C=(--conf-stats --out "$E4B/none" "${MX[@]}")
  ev seg_s42         val "$B" "${C[@]}"
  ev seg_de5         val "$DE5" "${C[@]}"
  ev seg_edl_s42     val "$P2/segresnet_edl_s42/best.pt" "${C[@]}"
  ev seg_moddrop_s42 val "$P2/segresnet_moddrop_s42/best.pt" "${C[@]}"
  ev seg_tent_s42    val "$B" --mode tent --tent-lr $LR "${C[@]}"
  # (3) TEST, clean and every shift
  for sh in "${SH[@]}"; do
    tag=${sh//:/-}; tag=${tag//+/_}
    x=(--shift "$sh" --conf-stats --out "$E4B/$tag" "${MX[@]}")
    ev seg_s42         test "$B" "${x[@]}"
    ev seg_edl_s42     test "$P2/segresnet_edl_s42/best.pt" "${x[@]}"
    ev seg_moddrop_s42 test "$P2/segresnet_moddrop_s42/best.pt" "${x[@]}"
    ev seg_tent_s42    test "$B" --mode tent --tent-lr $LR "${x[@]}"
    ev seg_de5         test "$DE5" "${x[@]}"
  done
  "$SR_VENV/bin/python" -m srbench.conformal --root "$E4B" --out "${E4B%/eval}" || FAIL=1
  E="$E4B"
  ;;
*) echo "unknown group $G"; exit 2 ;;
esac
(( FAIL == 0 )) && date '+%F %T' > "$E/.group_$G.done"
echo "[eval-group] $G end $(date '+%F %T') fail=$FAIL"
exit $FAIL
