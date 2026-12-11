# Handoff prompt — neutron-star EoS PINN (tasks T6, T7, T8)

Continue the work in this repository:

- Working folder: `C:\Users\adity\Downloads\neutron-star-eos-pinn\neutron-star-eos-pinn`
- Shell: Git Bash on Windows. Use POSIX commands and forward slashes.
- Python 3.12, PyTorch CPU, `float64`. This is not a git repo — do not commit.
- Never use sudo. Never run more than 4 single-thread training workers at the same time.

## Project rules that must not change

1. Keep the hard boundary conditions in `TOVStructureNet`.
2. Keep the hard causal sound-speed head: `c_s^2 = sigmoid(MLP)`.
3. Keep all four YAML configs with the same key set: `configs/synthetic_polytrope.yaml`,
   `configs/synthetic_piecewise.yaml`, `configs/synthetic_piecewise_apr4.yaml`,
   `configs/nicer_inference.yaml`. They must all stay at `model.eos.mode: causal`.
   Change mode only on the command line: `--set model.eos.mode=direct threads=1`.
4. Never weaken, skip or delete a test.
5. Verification command is `python -W "error:::ns_pinn" -m pytest -q`. It must pass with
   zero `ns_pinn` warnings.
6. Do not present `_t4/`, `_smoke/` or `*_quick_*` output as final results.
7. Report only numbers you measured. Always give the exact `--config`, `--ckpt-name` and seeds.

## Status at 14:05 local time

### Done — T6 causal vs direct ablation

- Direct arm trained: `results/synthetic_polytrope_direct/seed{0,1,2}` with
  `configs/synthetic_polytrope.yaml`, `--set model.eos.mode=direct threads=1`, seeds 0/1/2.
  Each seed has `final.pt`, `history.json`, `train_seed*.log`. No `[warn]` lines.
- Causal baseline: `results/synthetic_polytrope_causal3/seed{0,1,2}` are copies of the
  winning ensemble members (best.pt, final.pt, history.json).
- All four evaluations are finished:
  `results/synthetic_polytrope_direct/eval_{best,final}` and
  `results/synthetic_polytrope_causal3/eval_{best,final}`. Each has `metrics.json` and
  `fig1_eos` … `fig5_training` in PNG and PDF.
- Table built with `python results/_scripts/t6_table.py` (n=3 members each):

```
mode    ckpt       n r_of_m_rel_l delta_r_1.4_  delta_m_max p_rel_l2_dat cs2_rel_l2_d m_grid_cover  gap_rep  cov95 acausal unstable  mono  cs2_min  cs2_max
causal  best.pt    3       0.0072       0.0808       0.0559       0.0451       0.1010       0.9583    0.129  0.064   0.000    0.000  True    0.009    0.859
causal  final.pt   3       0.0052       0.0242       0.0583       0.0439       0.1070       0.9528    0.160  0.064   0.000    0.000  True    0.010    0.859
direct  best.pt    3       0.0104       0.1227       0.0332       0.0368       0.0559       0.9750    0.121  0.128   0.054    0.000  True    0.011    1.285
direct  final.pt   3       0.0034       0.0122       0.0340       0.0228       0.0647       0.9750    0.147  0.213   0.000    0.000  True    0.010    0.888
```

- PINN vs truth: causal best M_max 2.031 / R_1.4 12.51, causal final 1.991 / 12.92,
  direct best 2.022 / 12.67, direct final 2.032 / 13.02. Truth: M_max 2.046, R_1.4 12.44.
- Only the direct `best.pt` arm is acausal (mean `frac_acausal` 0.054; seed 0 reaches
  `cs2_max` 1.285). All other arms stay causal.

### Done — T7 piecewise SLy ensemble (K=5)

- `results/synthetic_piecewise/ensemble/member_{0..4}` trained with
  `configs/synthetic_piecewise.yaml`, `--k 5 --jobs 3` (13:08 → 13:44).
- Evaluations: `results/synthetic_piecewise/eval_{best,final}` with `metrics.json` and
  figures. Table built with `python results/_scripts/t7_table.py`:

```
run        ckpt        n   M_max   R_1.4    gap  gap_M  gap_R  gap_P cs2_min cs2_max acausal unstable  mono  speedup
piecewise  eval_best   5   1.967   12.10  0.073  0.031  0.041  0.045  0.0099   0.914   0.000    0.000  True     1880x
piecewise  eval_final  5   1.959   12.10  0.103  0.061  0.051  0.051  0.0099   0.914   0.000    0.000  True     1691x
```

- best.pt: M_max 1.967 [1.957, 1.970], R_1.4 12.10 [12.00, 12.16] km.
  final.pt: M_max 1.959 [1.956, 1.985], R_1.4 12.10 [12.05, 12.16] km.
- Truth: M_max 2.048, R_1.4 11.705 km. Errors (best): rel_l2_R_of_M 0.0377,
  abs_err_M_max 0.0811, abs_err_R_1.4 0.394 km, cov95 0.000,
  full-core P 0.1835 / cs2 0.2129, data-constrained P 0.0941 / cs2 0.1224.
- All 5 members causal, monotone, stable. Benchmark 100 stars, 1880x (best).

### Done — T8 Streamlit dashboard

- `app/dashboard.py`: three tabs (`EoS`, `Star`, `M-R`), sidebar inputs, log `eps_c`
  slider 150–2200 MeV/fm³, `float64` loading, cached RK45 profiles and M-R curves.
- `tests/test_dashboard.py`: 3 tests with `streamlit.testing.v1.AppTest`; they pass.
- Live check: `streamlit run app/dashboard.py` on port 8509 gave HTTP 200 on `/` and
  `/_stcore/health`, no traceback, clean stop.

### Done — other change

- `src/ns_pinn/evaluation/plotting.py`: `plot_cs2` widens its y-limit only when the band
  or truth leaves `[0, 1.25]`. Causal plots look the same as before.

### Figure QA done so far

- `results/synthetic_piecewise/eval_best/fig2_cs2.png`: PINN median and band stay below
  `c_s^2 = 1`; truth rises to 1.21 and is inside the axis.
- `results/synthetic_piecewise/eval_best/fig3_mass_radius.png`: labels
  `M_max = 1.97 M_sun` and `R_1.4 = 12.10 km` are readable; no clipping.
- `results/synthetic_polytrope_direct/eval_best/fig2_cs2.png`: the PINN median crosses
  `c_s^2 = 1` near `eps/eps_sat ≈ 11` and the 95% band is cut at the top axis (1.25).
  This is the expected acausal behaviour of the direct arm, but note the clipping.

## Running now

`bash results/_scripts/t7_remainder.sh` is still active (background, log at
`%TEMP%/ns_pinn_work/t7_remainder.log`). It started the NICER ensemble at 13:52:40 with
`configs/nicer_inference.yaml`, `--k 5 --jobs 3`, output `results/nicer/ensemble`.
Three worker processes are alive. `results/nicer/ensemble` holds only `config.yaml` so far
and `results/nicer/train_ensemble.log` is empty. Expect members 0–2 near 14:13 and all
five near 14:30, then the two evaluations.

Do not start a second NICER run. Check the log and the member folders first.

## What is left

### 1. Wait for the NICER ensemble and its evaluations

The script runs these steps after training:

```bash
python -u -W ignore::UserWarning scripts/evaluate.py \
  --config configs/nicer_inference.yaml --run results/nicer/ensemble \
  --ckpt-name best.pt  --out results/nicer/eval_best
python -u -W ignore::UserWarning scripts/evaluate.py \
  --config configs/nicer_inference.yaml --run results/nicer/ensemble \
  --ckpt-name final.pt --out results/nicer/eval_final
```

If the script died, run the missing steps by hand. Do not retrain a member that already
has `final.pt`.

### 2. Build the NICER table

Run `python results/_scripts/t7_table.py` again. It prints both T7 tables and skips a
missing file with `MISSING <path>`.

### 3. NICER checks

- `metrics.json` must have `pinn`, `causality`, `consistency_gap`, `profiles`,
  `benchmark` and `figures`, and must have no `truth` or `errors` block.
- The M-R figure title must be exactly `Pipeline demo (mock NICER posteriors)`, and the
  text must say this is a mock-data demo.
- If `M_max` is not printed, compute it from `tabulated_from_system`.
- Open `fig1` … `fig5` for `results/nicer/eval_{best,final}` and check titles, axes and
  clipping.

### 4. Full test suite

```bash
python -W "error:::ns_pinn" -m pytest -q
```

Expect 80 passed: the 77 tests from before plus the 3 dashboard tests. Check that no
`ns_pinn` warning appears and that no python or streamlit process is left behind.

### 5. Final report

Give the T6 table, the T7 SLy table, the T7 NICER table, the figure QA notes, the T8
summary and the live-check result, with exact file paths for every artifact.

## Runtime notes

- One ensemble member at `threads=1` takes about 20–25 min. `--jobs 3` runs two waves.
- `SYNC` terminal calls time out near 295 s. Use `sleep` ≤ 280 s polls or BACKGROUND.
- Progress is fragile across client disconnects. Check the files on disk before each retry.
- Helper scripts: `results/_scripts/t6_table.py`, `results/_scripts/t7_table.py`,
  `results/_scripts/t7_remainder.sh`.
