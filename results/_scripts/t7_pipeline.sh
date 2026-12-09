#!/usr/bin/env bash
# T6 evaluation -> T7 (piecewise SLy, then NICER) production runs and evaluations.
set -e
cd "$(dirname "$0")/../.." 2>/dev/null || cd "C:/Users/adity/Downloads/neutron-star-eos-pinn/neutron-star-eos-pinn"
PY="python -u -W ignore::UserWarning"
D="results/synthetic_polytrope_direct"

echo "[pipeline] $(date +%T) waiting for T6 direct seeds 0,1,2"
for i in $(seq 1 240); do
  if [ -f "$D/seed0/final.pt" ] && [ -f "$D/seed1/final.pt" ] && [ -f "$D/seed2/final.pt" ]; then break; fi
  sleep 20
done
for s in 0 1 2; do [ -f "$D/seed$s/final.pt" ] || { echo "[pipeline] seed$s missing final.pt"; exit 1; }; done
echo "[pipeline] $(date +%T) T6 direct done; evaluating"

$PY scripts/evaluate.py --config configs/synthetic_polytrope.yaml --run $D --ckpt-name best.pt  --out $D/eval_best  > $D/eval_best.log  2>&1
$PY scripts/evaluate.py --config configs/synthetic_polytrope.yaml --run $D --ckpt-name final.pt --out $D/eval_final > $D/eval_final.log 2>&1
echo "[pipeline] $(date +%T) T6 direct evaluated"

# matched 3-seed causal baseline (copies of the winning ensemble members seeds 0-2)
$PY scripts/evaluate.py --config configs/synthetic_polytrope.yaml --run results/synthetic_polytrope_causal3 --ckpt-name best.pt  --out results/synthetic_polytrope_causal3/eval_best  > results/synthetic_polytrope_causal3/eval_best.log  2>&1
$PY scripts/evaluate.py --config configs/synthetic_polytrope.yaml --run results/synthetic_polytrope_causal3 --ckpt-name final.pt --out results/synthetic_polytrope_causal3/eval_final > results/synthetic_polytrope_causal3/eval_final.log 2>&1
echo "[pipeline] $(date +%T) causal3 baseline evaluated"

# ---- T7 datasets must exist before any worker starts
[ -f results/synthetic_piecewise/data.npz ] || $PY scripts/generate_data.py --config configs/synthetic_piecewise.yaml
[ -f data/nicer_mock_posteriors.npz ] || $PY scripts/generate_data.py --config configs/nicer_inference.yaml

# ---- T7 piecewise (SLy) ensemble
echo "[pipeline] $(date +%T) training piecewise ensemble K=5"
$PY scripts/train_ensemble.py --config configs/synthetic_piecewise.yaml --k 5 --jobs 3 --out results/synthetic_piecewise/ensemble > results/synthetic_piecewise/train_ensemble.log 2>&1
$PY scripts/evaluate.py --config configs/synthetic_piecewise.yaml --run results/synthetic_piecewise/ensemble --ckpt-name best.pt  --out results/synthetic_piecewise/eval_best  > results/synthetic_piecewise/eval_best.log  2>&1
$PY scripts/evaluate.py --config configs/synthetic_piecewise.yaml --run results/synthetic_piecewise/ensemble --ckpt-name final.pt --out results/synthetic_piecewise/eval_final > results/synthetic_piecewise/eval_final.log 2>&1
echo "[pipeline] $(date +%T) piecewise done and evaluated"

# ---- T7 NICER inference ensemble
echo "[pipeline] $(date +%T) training nicer ensemble K=5"
$PY scripts/train_ensemble.py --config configs/nicer_inference.yaml --k 5 --jobs 3 --out results/nicer/ensemble > results/nicer/train_ensemble.log 2>&1
$PY scripts/evaluate.py --config configs/nicer_inference.yaml --run results/nicer/ensemble --ckpt-name best.pt  --out results/nicer/eval_best  > results/nicer/eval_best.log  2>&1
$PY scripts/evaluate.py --config configs/nicer_inference.yaml --run results/nicer/ensemble --ckpt-name final.pt --out results/nicer/eval_final > results/nicer/eval_final.log 2>&1
echo "[pipeline] $(date +%T) NICER done and evaluated"
echo "[pipeline] ALL DONE"
