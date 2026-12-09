#!/usr/bin/env bash
# Finish T6 causal baseline evals, then run T7 piecewise and NICER ensembles + evals.
set -e
cd "$(dirname "$0")/../.."
PY="python -u -W ignore::UserWarning"
C="results/synthetic_polytrope_causal3"
P="results/synthetic_piecewise"
N="results/nicer"

echo "[remainder] $(date +%T) causal3 eval best"
$PY scripts/evaluate.py --config configs/synthetic_polytrope.yaml --run $C --ckpt-name best.pt  --out $C/eval_best  > $C/eval_best.log  2>&1
echo "[remainder] $(date +%T) causal3 eval final"
$PY scripts/evaluate.py --config configs/synthetic_polytrope.yaml --run $C --ckpt-name final.pt --out $C/eval_final > $C/eval_final.log 2>&1
echo "[remainder] $(date +%T) causal3 evaluated"

echo "[remainder] $(date +%T) piecewise ensemble K=5 jobs=3"
$PY scripts/train_ensemble.py --config configs/synthetic_piecewise.yaml --k 5 --jobs 3 --out $P/ensemble > $P/train_ensemble.log 2>&1
echo "[remainder] $(date +%T) piecewise ensemble trained"
$PY scripts/evaluate.py --config configs/synthetic_piecewise.yaml --run $P/ensemble --ckpt-name best.pt  --out $P/eval_best  > $P/eval_best.log  2>&1
$PY scripts/evaluate.py --config configs/synthetic_piecewise.yaml --run $P/ensemble --ckpt-name final.pt --out $P/eval_final > $P/eval_final.log 2>&1
echo "[remainder] $(date +%T) piecewise evaluated"

mkdir -p $N
echo "[remainder] $(date +%T) nicer ensemble K=5 jobs=3"
$PY scripts/train_ensemble.py --config configs/nicer_inference.yaml --k 5 --jobs 3 --out $N/ensemble > $N/train_ensemble.log 2>&1
echo "[remainder] $(date +%T) nicer ensemble trained"
$PY scripts/evaluate.py --config configs/nicer_inference.yaml --run $N/ensemble --ckpt-name best.pt  --out $N/eval_best  > $N/eval_best.log  2>&1
$PY scripts/evaluate.py --config configs/nicer_inference.yaml --run $N/ensemble --ckpt-name final.pt --out $N/eval_final > $N/eval_final.log 2>&1
echo "[remainder] $(date +%T) nicer evaluated"
echo "[remainder] ALL DONE"
