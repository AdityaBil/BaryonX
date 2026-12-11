#!/usr/bin/env bash
# End-to-end reproduction script for neutron-star-eos-pinn.
#
# Usage:
#   bash scripts/reproduce_all.sh                  # full Stage 1 + T6 + T7 training, evaluation, tables, pytest
#   bash scripts/reproduce_all.sh --eval-only      # re-evaluate existing checkpoints, print tables, run pytest
#   bash scripts/reproduce_all.sh --include-apr4   # also run the optional APR4 K=5 ensemble
#   bash scripts/reproduce_all.sh --jobs 3         # parallel single-thread CPU workers (default: 3)
set -euo pipefail

cd "$(dirname "$0")/.."

EVAL_ONLY=0
INCLUDE_APR4=0
JOBS=3

while [[ $# -gt 0 ]]; do
  case "$1" in
    --eval-only)
      EVAL_ONLY=1
      shift
      ;;
    --include-apr4)
      INCLUDE_APR4=1
      shift
      ;;
    --jobs)
      JOBS="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

PY="python -u -W ignore::UserWarning"

if [[ "$EVAL_ONLY" -eq 0 ]]; then
  echo "[reproduce] Generating datasets..."
  $PY scripts/generate_data.py --config configs/synthetic_polytrope.yaml
  $PY scripts/generate_data.py --config configs/synthetic_piecewise.yaml
  $PY scripts/generate_data.py --config configs/nicer_inference.yaml
  if [[ "$INCLUDE_APR4" -eq 1 ]]; then
    $PY scripts/generate_data.py --config configs/synthetic_piecewise_apr4.yaml
  fi

  echo "[reproduce] Stage 1: Polytrope K=5 causal ensemble (seeds 0..4)..."
  $PY scripts/train_ensemble.py --config configs/synthetic_polytrope.yaml \
    --k 5 --jobs "$JOBS" --out results/synthetic_polytrope/ensemble --set threads=1

  echo "[reproduce] T6 causal3 arm (seeds 0..2, matching ensemble members 0..2)..."
  for s in 0 1 2; do
    mkdir -p "results/synthetic_polytrope_causal3/seed$s"
    cp "results/synthetic_polytrope/ensemble/member_$s/best.pt" "results/synthetic_polytrope_causal3/seed$s/best.pt"
    cp "results/synthetic_polytrope/ensemble/member_$s/final.pt" "results/synthetic_polytrope_causal3/seed$s/final.pt"
    cp "results/synthetic_polytrope/ensemble/member_$s/history.json" "results/synthetic_polytrope_causal3/seed$s/history.json"
  done

  echo "[reproduce] T6 direct arm (n=3, seeds 0..2, --set model.eos.mode=direct threads=1)..."
  for s in 0 1 2; do
    $PY scripts/train.py --config configs/synthetic_polytrope.yaml \
      --seed "$s" --out "results/synthetic_polytrope_direct/seed$s" \
      --set model.eos.mode=direct threads=1
  done

  echo "[reproduce] T7 piecewise SLy K=5 ensemble (seeds 0..4)..."
  $PY scripts/train_ensemble.py --config configs/synthetic_piecewise.yaml \
    --k 5 --jobs "$JOBS" --out results/synthetic_piecewise/ensemble --set threads=1

  echo "[reproduce] T7 mock NICER K=5 ensemble (seeds 0..4)..."
  $PY scripts/train_ensemble.py --config configs/nicer_inference.yaml \
    --k 5 --jobs "$JOBS" --out results/nicer/ensemble --set threads=1

  if [[ "$INCLUDE_APR4" -eq 1 ]]; then
    echo "[reproduce] Optional APR4 K=5 ensemble (seeds 0..4)..."
    $PY scripts/train_ensemble.py --config configs/synthetic_piecewise_apr4.yaml \
      --k 5 --jobs "$JOBS" --out results/synthetic_piecewise_apr4/ensemble --set threads=1
  fi
fi

echo "[reproduce] Running evaluations..."
$PY scripts/evaluate.py --config configs/synthetic_polytrope.yaml \
  --run results/synthetic_polytrope/ensemble --ckpt-name best.pt \
  --out results/synthetic_polytrope/eval_ensemble_best
$PY scripts/evaluate.py --config configs/synthetic_polytrope.yaml \
  --run results/synthetic_polytrope/ensemble --ckpt-name final.pt \
  --out results/synthetic_polytrope/eval_ensemble_final

$PY scripts/evaluate.py --config configs/synthetic_polytrope.yaml \
  --run results/synthetic_polytrope_causal3 --ckpt-name best.pt \
  --out results/synthetic_polytrope_causal3/eval_best
$PY scripts/evaluate.py --config configs/synthetic_polytrope.yaml \
  --run results/synthetic_polytrope_causal3 --ckpt-name final.pt \
  --out results/synthetic_polytrope_causal3/eval_final

$PY scripts/evaluate.py --config configs/synthetic_polytrope.yaml \
  --run results/synthetic_polytrope_direct --ckpt-name best.pt \
  --out results/synthetic_polytrope_direct/eval_best
$PY scripts/evaluate.py --config configs/synthetic_polytrope.yaml \
  --run results/synthetic_polytrope_direct --ckpt-name final.pt \
  --out results/synthetic_polytrope_direct/eval_final

$PY scripts/evaluate.py --config configs/synthetic_piecewise.yaml \
  --run results/synthetic_piecewise/ensemble --ckpt-name best.pt \
  --out results/synthetic_piecewise/eval_best
$PY scripts/evaluate.py --config configs/synthetic_piecewise.yaml \
  --run results/synthetic_piecewise/ensemble --ckpt-name final.pt \
  --out results/synthetic_piecewise/eval_final

$PY scripts/evaluate.py --config configs/nicer_inference.yaml \
  --run results/nicer/ensemble --ckpt-name best.pt \
  --out results/nicer/eval_best
$PY scripts/evaluate.py --config configs/nicer_inference.yaml \
  --run results/nicer/ensemble --ckpt-name final.pt \
  --out results/nicer/eval_final

if [[ "$INCLUDE_APR4" -eq 1 && -d results/synthetic_piecewise_apr4/ensemble ]]; then
  $PY scripts/evaluate.py --config configs/synthetic_piecewise_apr4.yaml \
    --run results/synthetic_piecewise_apr4/ensemble --ckpt-name best.pt \
    --out results/synthetic_piecewise_apr4/eval_best
  $PY scripts/evaluate.py --config configs/synthetic_piecewise_apr4.yaml \
    --run results/synthetic_piecewise_apr4/ensemble --ckpt-name final.pt \
    --out results/synthetic_piecewise_apr4/eval_final
fi

echo "[reproduce] Summarising tables..."
python results/_scripts/t6_table.py
python results/_scripts/t7_table.py
python scripts/summarize_results.py

echo "[reproduce] Running test suite..."
python -W "error:::ns_pinn" -m pytest -q
echo "[reproduce] Done."
