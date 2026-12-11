# neutron-star-eos-pinn

Inverse inference of the neutron-star equation of state (EoS) $P(\epsilon)$ from mass–radius $(M, R)$ observations via the Tolman–Oppenheimer–Volkoff (TOV) equations using physics-informed neural networks (PINNs).

The codebase covers two stages:

1. **Stage 1 (Synthetic Benchmark):** Recover hidden polytropic (`Gamma = 2.75`) and piecewise-polytrope (Read et al. 2009 `SLy`) equations of state from noisy synthetic $(M, R)$ star catalogs with correlated measurement covariances.
2. **Stage 2 (Mock NICER Pipeline Demo):** Demonstrate end-to-end marginal-likelihood inference over $(M, R)$ posterior densities for pulsars `J0030+0451`, `J0740+6620`, and `J0437-4715` with a $M_{\max} \ge 2.0\,M_\odot$ lower bound.

> [!IMPORTANT]
> **Headline Accuracy & Mock-Data Notice:**
> - **Forward-validated metrics are authoritative:** Headline physical accuracy is evaluated by exporting each inferred neural EoS to a monotone PCHIP `TabulatedEoS` (`n = 800` points) and integrating the TOV equations forward with SciPy `RK45` (`forward_validated` in `metrics.json`), rather than relying on the `TOVStructureNet` surrogate alone.
> - **NICER results are a pipeline demo only:** With `nicer.samples: null` in `configs/nicer_inference.yaml`, the NICER run uses synthetic two-piece-normal mock posteriors (`data/nicer_mock_posteriors.npz`) reconstructed from approximate published 68% intervals, not real Zenodo posterior files.

---

## Installation & Environment

- **Python:** `>= 3.10` (tested on Python 3.12 on CPU).
- **Precision:** `float64` is required (`dtype: float64` via `set_precision(cfg)` / `torch.set_default_dtype(torch.float64)`), because neutron-star pressure spans roughly 14 orders of magnitude from the outer crust ($\rho = 10^5\text{ g/cm}^3$) to the stellar core.

Editable install with development and dashboard dependencies:

```bash
pip install -e ".[dev]"
```

Dashboard-only extras or offline/proxy-isolated environments:

```bash
# core + Streamlit dashboard only
pip install -e ".[app]"

# offline / already-populated environment
pip install -e . --no-deps --no-build-isolation
```

Verify the test suite (must pass with zero `ns_pinn` warnings):

```bash
python -W "error:::ns_pinn" -m pytest -q
```

---

## Quickstart & Reproduction Commands

On a 4-core CPU, cap intra-op threads to `1` per worker (`threads=1`) and use at most `--jobs 3` parallel workers so total active threads stay within 4.

### Single-Command Reproduction

```bash
# Re-evaluate all finalized checkpoints, print tables, and run pytest (fast)
bash scripts/reproduce_all.sh --eval-only

# Full end-to-end training + evaluation + tables + pytest
bash scripts/reproduce_all.sh --jobs 3
```

### Step-by-Step Commands

1. **Generate datasets** (deterministic seeds in YAML):

   ```bash
   python scripts/generate_data.py --config configs/synthetic_polytrope.yaml
   python scripts/generate_data.py --config configs/synthetic_piecewise.yaml
   python scripts/generate_data.py --config configs/nicer_inference.yaml
   ```

2. **Train ensembles (`K = 5`, `causal` mode):**

   ```bash
   python scripts/train_ensemble.py --config configs/synthetic_polytrope.yaml --k 5 --jobs 3 --set threads=1
   python scripts/train_ensemble.py --config configs/synthetic_piecewise.yaml --k 5 --jobs 3 --set threads=1
   python scripts/train_ensemble.py --config configs/nicer_inference.yaml --k 5 --jobs 3 --set threads=1
   ```

3. **T6 Causal vs. Direct ablation (`n = 3`, seeds `0..2`):**

   Keep all YAML files at `model.eos.mode: causal` and toggle `direct` mode only via CLI override:

   ```bash
   for s in 0 1 2; do
     python scripts/train.py --config configs/synthetic_polytrope.yaml --seed "$s" \
       --out "results/synthetic_polytrope_direct/seed$s" --set model.eos.mode=direct threads=1
   done
   ```

4. **Evaluate checkpoints (`best.pt` and `final.pt`):**

   ```bash
   python scripts/evaluate.py --config configs/synthetic_polytrope.yaml \
     --run results/synthetic_polytrope/ensemble --ckpt-name best.pt --out results/synthetic_polytrope/eval_ensemble_best
   python scripts/evaluate.py --config configs/synthetic_polytrope.yaml \
     --run results/synthetic_polytrope/ensemble --ckpt-name final.pt --out results/synthetic_polytrope/eval_ensemble_final

   python scripts/evaluate.py --config configs/synthetic_piecewise.yaml \
     --run results/synthetic_piecewise/ensemble --ckpt-name best.pt --out results/synthetic_piecewise/eval_best
   python scripts/evaluate.py --config configs/synthetic_piecewise.yaml \
     --run results/synthetic_piecewise/ensemble --ckpt-name final.pt --out results/synthetic_piecewise/eval_final

   python scripts/evaluate.py --config configs/nicer_inference.yaml \
     --run results/nicer/ensemble --ckpt-name best.pt --out results/nicer/eval_best
   python scripts/evaluate.py --config configs/nicer_inference.yaml \
     --run results/nicer/ensemble --ckpt-name final.pt --out results/nicer/eval_final
   ```

5. **Print summary tables & verify numbers against `README.md`:**

   ```bash
   python results/_scripts/t6_table.py
   python results/_scripts/t7_table.py
   python scripts/summarize_results.py --verify-readme
   ```

6. **Launch the web application (BaryonX frontend + FastAPI backend):**

   The repository ships a Next.js 14 frontend (`frontend/`) and a FastAPI adapter
   (`backend/`) around the same `src/ns_pinn` engine, `results/` checkpoints, and `configs/`
   used by the Streamlit dashboard. All paths are relative to this directory, so start the
   backend from the repository root.

   **Live API mode (local PyTorch `float64` + SciPy `RK45` inference):**

   Backend (port 8000):

   ```bash
   pip install --extra-index-url https://download.pytorch.org/whl/cpu -r backend/requirements.txt
   uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```

   Frontend (port 3000, in a second terminal):

   ```bash
   cd frontend
   npm ci
   npm run dev
   ```

   Open `http://localhost:3000` and go to **Laboratory**.

   For live local inference, copy `frontend/.env.example` to `frontend/.env.local`, set
   `NEXT_PUBLIC_DATA_MODE=api`, and keep `NEXT_PUBLIC_API_URL=http://127.0.0.1:8000`. The
   browser then calls FastAPI directly, avoiding a rewrite-proxy timeout on the first load
   of a 5-member ensemble (~30 s while PyTorch loads checkpoints). If `NEXT_PUBLIC_API_URL`
   is unset with `NEXT_PUBLIC_DATA_MODE=api`, the app uses the same-origin `/api/*` rewrite
   proxy instead. You can also start both containers together via `docker compose up --build`
   (`docker-compose.yml`).

   **Static portfolio mode (default Vercel / serverless-free deploy):**
   When `NEXT_PUBLIC_API_URL` and `NEXT_PUBLIC_DATA_MODE` are unset (or `NEXT_PUBLIC_DATA_MODE=static`),
   the frontend reads pre-exported JSON bundles under `frontend/public/data/` (regenerable via
   `python scripts/export_frontend_data.py`), so `frontend/` deploys standalone on Vercel without
   hosting PyTorch.

   Notes:

   - The frontend needs no internet access at run time (fonts are local system stacks).
   - `best.pt` and `final.pt` can share the same EoS curve: training stage 3 freezes `EoSNet`
     and polishes only the structure network, so `P(ε)` and `c_s²(ε)` agree while the PINN
     `m(r)`, `M`, `R` values differ.
   - The mock NICER preset always shows a mock-data banner. Those posteriors are synthetic.

   See [DEPLOYMENT.md](DEPLOYMENT.md) for the endpoint list, static Vercel setup, and hosting notes.

7. **Legacy Streamlit dashboard (deprecated, optional):**

   The Next.js frontend above is the primary interface. The Streamlit dashboard still runs
   unchanged and stays in the repository as a fallback.

   ```bash
   streamlit run streamlit_app.py
   # or with explicit CLI arguments:
   streamlit run app/dashboard.py -- --run results/synthetic_polytrope/ensemble --config configs/synthetic_polytrope.yaml --ckpt-name best.pt
   ```

   **Public hosting (Streamlit Community Cloud):**
   1. On [share.streamlit.io](https://share.streamlit.io/), click **Create app** -> **Yup, I have an app**.
   2. Select repository **`AdityaBil/BaryonX`**, branch **`main`**, and main file path **`streamlit_app.py`**.
   3. Root [requirements.txt](requirements.txt) automatically installs CPU-only PyTorch wheels (`--extra-index-url https://download.pytorch.org/whl/cpu`) alongside Streamlit, SciPy, NumPy, Matplotlib, and PyYAML, while [`.streamlit/config.toml`](.streamlit/config.toml) enables headless mode. All pre-trained ensembles (`results/`) are bundled in the repository and selectable from the sidebar **Pre-trained runs** presets.

8. **Using real NICER posterior samples:**
   Set `nicer.samples` in `configs/nicer_inference.yaml` (or pass `--set nicer.samples=...`) to either:
   - a single `.npz` archive containing one `(N, 2)` array of `[M / M_sun, R / km]` per pulsar key (`J0030+0451`, `J0740+6620`, `J0437-4715`), or
   - a mapping `{pulsar: path/to/samples.txt|.csv}` of two-column text/CSV files (`[M, R_km]`).

---

## Repository Layout

```text
neutron-star-eos-pinn/
├── pyproject.toml                       # Package metadata, dependencies, pytest config
├── requirements.txt                     # CPU-only PyTorch + Streamlit cloud dependencies
├── streamlit_app.py                     # Root Streamlit Community Cloud entrypoint (legacy UI)
├── README.md                            # This document
├── DEPLOYMENT.md                        # Web frontend/backend reference (static + API hosting)
├── docker-compose.yml                   # Two-tier FastAPI + Next.js container setup
├── .streamlit/
│   └── config.toml                      # Headless server & telemetry settings
├── app/
│   └── dashboard.py                     # 3-tab Streamlit dashboard (EoS, Star, M-R), optional
├── backend/                             # FastAPI adapter over src/ns_pinn + results/
│   ├── main.py                          # /api/health, /experiments, /eos, /star/profile, /mass-radius, /metrics
│   ├── service.py                       # Checkpoint loading, ensemble bands, RK45 validation
│   ├── schemas.py                       # Pydantic v2 response models
│   ├── requirements.txt                 # Backend runtime dependencies
│   └── Dockerfile                       # Reference backend container
├── frontend/                            # Next.js 14 + TypeScript + Tailwind UI
│   ├── public/data/                     # Pre-exported static best.pt JSON bundles (Vercel/offline)
│   ├── src/app/                         # /, /lab, /methodology routes
│   ├── src/components/lab/              # EoS, star profile, mass-radius, model explorers
│   ├── src/lib/                         # Typed API + static JSON client
│   ├── next.config.mjs                  # Conditional /api/* proxy when NEXT_PUBLIC_DATA_MODE=api
│   └── vercel.json                      # Vercel frontend deployment configuration
├── configs/
│   ├── synthetic_polytrope.yaml         # Stage 1 causal polytrope (Gamma=2.75, 25 stars)
│   ├── synthetic_piecewise.yaml         # Read et al. SLy piecewise polytrope (30 stars)
│   ├── synthetic_piecewise_apr4.yaml    # Optional Read et al. APR4 config (30 stars)
│   └── nicer_inference.yaml             # Stage 2 NICER inference demo (mock fallback)
├── data/
│   └── nicer_mock_posteriors.npz        # 4,000 mock [M, R] samples per pulsar (3 pulsars)
├── scripts/
│   ├── generate_data.py                 # Generate synthetic (M, R) or mock NICER files
│   ├── train.py                         # Single-seed training with --set overrides
│   ├── train_ensemble.py                # Spawn-based K-member parallel training
│   ├── evaluate.py                      # RK45 forward validation, UQ bands, 5 figures
│   ├── export_frontend_data.py          # Export best.pt runs to frontend/public/data/
│   ├── summarize_results.py             # Summary tables + NICER RK45 + README check
│   └── reproduce_all.sh                 # Full & --eval-only reproduction script
├── src/ns_pinn/
│   ├── __init__.py
│   ├── units.py                         # Natural units G=c=1, R0, EPS_UNIT, K_GEO, EPS_SAT
│   ├── data/
│   │   ├── generator.py                 # SyntheticDataset + Gaussian M-R covariance NLL
│   │   └── nicer_loader.py              # PosteriorDensity (kde/gaussian/gmm) + mock fallback
│   ├── models/
│   │   ├── eos_net.py                   # EoSNet ('causal' GL quadrature vs 'direct') + EoSTable
│   │   ├── structure_net.py             # TOVStructureNet (hard BCs + B-spline residual head)
│   │   └── pinn_system.py               # Coupled EoSNet + TOVStructureNet container & I/O
│   ├── physics/
│   │   ├── eos_analytical.py            # SLy crust, Read et al. piecewise polytropes, TabulatedEoS
│   │   ├── tov_solver.py                # Classical SciPy DOP853 / RK45 reference solver
│   │   ├── tov_torch.py                 # Differentiable fixed-step RK4 solver in u = sqrt(ln(P_c/P))
│   │   └── residuals.py                 # Division-free autograd TOV residuals & causality report
│   ├── training/
│   │   ├── sampling.py                  # Surface-clustered Sobol/LHS + RAR buffer
│   │   ├── losses.py                    # CompositeLoss + inverse-gradient balancer
│   │   ├── trainer.py                   # 3-stage warm-up -> joint AdamW -> L-BFGS + gap ckpt
│   │   └── ensemble.py                  # Spawned ProcessPoolExecutor + quantile bands
│   └── evaluation/
│       ├── metrics.py                   # Forward RK45 validation, consistency_gap, speedups
│       └── plotting.py                  # Diagnostic figures fig1_eos .. fig5_training (PNG/PDF)
├── tests/                               # 13 test files, 88 unit/smoke/dashboard/API tests
│   ├── test_api.py                      # 7 FastAPI endpoint & causality/boundary checks
│   ├── test_dashboard.py                # 4 Streamlit AppTest checks (incl. streamlit_app.py)
│   ├── test_ensemble_spawn.py           # 2 float64 spawn-pool checks
│   ├── test_eos_constraints.py          # 11 causal vs direct & quadrature checks
│   ├── test_metrics.py                  # 3 forward_validate & consistency_gap checks
│   ├── test_pipeline_smoke.py           # 10 synthetic + NICER end-to-end smoke checks
│   ├── test_residuals.py                # 14 autograd residual & hard-BC checks
│   ├── test_t2_lbfgs.py                 # 1 L-BFGS closure-mask & balancer check
│   ├── test_t3_features.py              # 8 causal binning, B-spline, smoothness, SIREN checks
│   ├── test_t4_configs.py               # 7 piecewise SLy/APR4 & NICER config/smoke checks
│   ├── test_tov_solver.py               # 11 SciPy TOV & Read et al. literature checks
│   ├── test_tov_torch.py                # 4 differentiable RK4 gradient & accuracy checks
│   └── test_units.py                    # 6 unit-conversion & constant checks
└── results/
    ├── _scripts/                        # t6_table.py, t7_table.py, t7_*.sh
    ├── synthetic_polytrope/             # data.npz, pre-T3 seed0..2, ensemble (K=5) + evals
    ├── synthetic_polytrope_causal3/     # T6 causal arm (n=3, seeds 0..2) + eval_best/final
    ├── synthetic_polytrope_direct/      # T6 direct arm (n=3, seeds 0..2) + eval_best/final
    ├── synthetic_piecewise/             # data.npz, SLy ensemble (K=5) + eval_best/final
    ├── synthetic_piecewise_apr4/        # data.npz (APR4 K=5 training left optional)
    └── nicer/                           # Mock NICER ensemble (K=5) + eval_best/final
```

---

## Method

### Dimensionless Units & TOV Equations

With $G = c = 1$, $M_0 = M_\odot$, length scale $R_0 = G M_\odot / c^2 = 1.4766\text{ km}$, and energy-density/pressure scale $\epsilon_{\text{unit}} = 100\text{ MeV/fm}^3 = 1.6022 \times 10^{35}\text{ erg/cm}^3$, the single dimensionless coupling is $k = G \epsilon_{\text{unit}} R_0^2 / c^4 \approx 2.887 \times 10^{-4}$, and nuclear saturation density ($\rho_{\text{sat}} = 2.7 \times 10^{14}\text{ g/cm}^3$) corresponds to $\epsilon_{\text{sat}} \approx 1.515$ ($151.5\text{ MeV/fm}^3$). The TOV system is:

$$\frac{dm}{dr} = 4\pi k r^2 \epsilon(P), \qquad \frac{dP}{dr} = -\frac{(\epsilon + P)(m + 4\pi k r^3 P)}{r(r - 2m)}.$$

### Hard-BC Structure Network (`TOVStructureNet`) & Division-Free Residuals

Introducing the free-boundary radial coordinate $\tilde{r} = r / R_\star \in [0, 1]$ and log central density $s = \ln \epsilon_c$, `TOVStructureNet` enforces the centre and surface boundary conditions identically:

$$m(\tilde{r}) = (R_\star \tilde{r})^3 \mu(\tilde{r}), \qquad \mu(\tilde{r}) = \frac{4\pi k}{3}\epsilon_c \exp\!\big(-\tilde{r}^2\,\mathrm{softplus}(z_m(\tilde{r}, s))\big),$$

$$\ln P(\tilde{r}) = \ln P_c + L\,\tilde{r}^2 \exp\!\big(h(\tilde{r}, s) - h(1, s)\big), \qquad L = \ln(P_{\text{surf}} / P_c) < 0,$$

$$R_\star(s) = R_{\min} + (R_{\max} - R_{\min})\,\sigma(z_R(s)),$$

where $P_{\text{surf}} = P(\epsilon_{\text{surf}})$ is evaluated at $\rho_{\text{surf}} = 10^5\text{ g/cm}^3$ ($\epsilon_{\text{surf}} = 5.610 \times 10^{-10}$, $P_{\text{surf}} = 3.182 \times 10^{-15}$), $R_{\min} = 4.0\,R_0$, and $R_{\max} = 16.0\,R_0$. In all four configs, `residual_learning: true` adds a precomputed 1D/2D cubic B-spline reference solution ($\Gamma_{\text{ref}} = 2.5$) to $(z_m, h, z_R)$ so training starts near a physical star.

Factoring $m = r^3 \mu$ cancels the $0/0$ singularity at $r = 0$, yielding normalized residuals:

$$r_m = \frac{3\mu + \tilde{r}\,\partial_{\tilde{r}}\mu - 4\pi k \epsilon(P)}{3\mu + 4\pi k \epsilon(P)}, \qquad r_P = \frac{\partial_{\tilde{r}}\ln P - f}{1 + |f|}, \qquad f = -\frac{R_\star (\epsilon + P)(R_\star \tilde{r})(\mu + 4\pi k P)}{P\,(1 - 2\mu R_\star^2 \tilde{r}^2)}.$$

### Equation-of-State Parameterisation (`EoSNet`)

Below the crust-core anchor $\rho_{\text{anchor}} = 10^{14}\text{ g/cm}^3$ ($\epsilon_a = 0.5715 \approx 57.15\text{ MeV/fm}^3$, $P_a = 2.227 \times 10^{-3}$, $c_{s,a}^2 = 5.268 \times 10^{-3}$), the EoS follows the fixed 4-piece Read et al. (2009) SLy crust. Above $x_a = \ln \epsilon_a$ (`width=48`, `depth=3`, `SiLU`):

- **`causal` mode (default):** $c_s^2(x) = \sigma(\mathrm{MLP}(x))$ with $x = \ln \epsilon$, and pressure is integrated by 12-point Gauss–Legendre quadrature:
  $$P(\epsilon) = P_a + \int_{x_a}^{\ln \epsilon} c_s^2(t)\,e^t\,dt,$$
  guaranteeing $0 < c_s^2 < 1$ and $dP/d\epsilon > 0$ by construction.
- **`direct` mode (T6 ablation):** $\ln P(x) = \ln P_a + \gamma_0 (x - x_a) + \mathrm{MLP}(x) - \mathrm{MLP}(x_a)$, obtaining $c_s^2 = (P/\epsilon)\,d\ln P/dx$ via autograd with a soft penalty $\mathrm{mean}(\mathrm{relu}(-c_s^2)^2 + \mathrm{relu}(c_s^2 - 1)^2)$.

Both modes populate a differentiable `EoSTable` (`n_table = 256` core cells + `n_crust = 600` crust points) for piecewise-linear $\epsilon(P)$ lookups in the residuals and differentiable solver.

### Differentiable RK4 Solver & Three-Stage Training

`tov_mr_torch` / `tov_solve_torch` integrates the TOV system directly from `EoSNet` in the transformed variable $u = \sqrt{\ln(P_c / P)} \in [u_0, u_s]$ (`u0 = 0.02`, `u_s = sqrt(ln(P_c / P_surf))`, `150` RK4 steps), removing the center square-root singularity and allowing marginal $(M, R)$ likelihood gradients to flow directly into `EoSNet`:

1. **Physics warm-up (`500` AdamW + `150` L-BFGS):** Train `TOVStructureNet` alone (`EoSNet` frozen, no data) against `tov + bc + 20 * distill`.
2. **Joint AdamW (`600` steps):** Train both networks on surface-clustered Sobol collocation points (`n_collocation = 4096`, `kappa = 1.8`) plus RAR (`start = 500`, `every = 250`, `max_extra = 2048`), inverse-gradient balancing (`balance.terms = [tov, data, phys]`, `alpha = 0.9`, `max_weight = 10.0`; Wang, Teng & Perdikaris 2021), `tov_torch` data NLL (`n_curve = 80`), and stop-gradient RK4 profile distillation (`distill_n_prof = 8`, weight `20.0`).
3. **Structure L-BFGS (`200` iters, `lbfgs_mode: structure`):** Freeze `EoSNet` and polish `TOVStructureNet` (`lbfgs_tov_scale = 2.0`), saving `final.pt`. Throughout Stage 2–3, `best.pt` is saved whenever the label-free `consistency_gap` score (PINN vs. SciPy `RK45` on the PINN's own EoS across `8` stars) reaches a new minimum.

---

## Measured Results

All values below are read directly from the corresponding `metrics.json` files (and `scripts/summarize_results.py` for NICER RK45 observables).

### 1. Stage 1 Polytrope (`configs/synthetic_polytrope.yaml`): Pre-T3 Baseline vs. Post-T3 `K = 5`

Ground truth (`kind: polytrope`, $\Gamma = 2.75$): $M_{\max} = 2.046\,M_\odot$, $R_{1.4} = 12.436\text{ km}$. Data-constrained density range across the 25 synthetic stars: $381.6\text{–}913.9\text{ MeV/fm}^3$.

#### Forward-Validated (`RK45` on inferred EoS) & UQ / Consistency Summary

| Run (`--config synthetic_polytrope.yaml`) | `--ckpt-name` | `n` (seeds) | `fv` Mean $R(M)$ L2 | `fv` Mean $|\Delta R_{1.4}|$ (km) | `fv` Mean $|\Delta M_{\max}|$ ($M_\odot$) | `fv` Mean $P(\epsilon)$ L2 | `fv` Mean $c_s^2$ L2 | `fv` Mean $M$-cov | PINN $M_{\max}$ ($M_\odot$) | PINN $R_{1.4}$ (km) | Gap (`rep`) | `cov95` | `acausal` | Speedup (100 stars) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `results/synthetic_polytrope/eval_baseline_3seeds` (pre-T3) | `final.pt` | 3 (`0–2`) | 0.0997 | 1.2176 | 0.6457 | 0.4501 | 0.5451 | 0.4694 | 1.907 | 12.36 | 0.465 | 0.298 | 0.000 | 5932x |
| `results/synthetic_polytrope/eval_ensemble_best` (post-T3) | `best.pt` | 5 (`0–4`) | 0.0076 | 0.0916 | 0.0618 | 0.0510 | 0.1093 | 0.9533 | 2.030 | 12.52 | 0.112 | 0.106 | 0.000 | 1535x |
| `results/synthetic_polytrope/eval_ensemble_final` (post-T3) | `final.pt` | 5 (`0–4`) | 0.0051 | 0.0189 | 0.0548 | 0.0406 | 0.1010 | 0.9567 | 2.012 | 12.95 | 0.166 | 0.149 | 0.000 | 2127x |

* **Pre-T3 baseline failure:** Seed 1 collapsed in `RK45` forward validation (`M_max = 0.793 M_sun`, `m_grid_coverage = 0.000`, `r_of_m_rel_l2 = NaN`), leaving the 3-member mean $R(M)$ error at `0.0997` (over seeds 0 and 2) and the ensemble-median EoS `RK45` errors at $R(M) = 0.0545$, $|\Delta M_{\max}| = 0.4892\,M_\odot$ ($1.557\,M_\odot$), $|\Delta R_{1.4}| = 0.5000\text{ km}$ ($11.936\text{ km}$), $P(\epsilon) = 0.3926$, and $c_s^2 = 0.4774$.
* **Post-T3 `K = 5` ensemble-median EoS (`RK45`):**
  - `best.pt`: $R(M) = 0.0079$, $M_{\max} = 1.979\,M_\odot$ ($|\Delta M_{\max}| = 0.0673$), $R_{1.4} = 12.533\text{ km}$ ($|\Delta R_{1.4}| = 0.0975$), $P(\epsilon) = 0.0555$, $c_s^2 = 0.1159$, $M$-cov $= 0.9500$.
  - `final.pt`: $R(M) = 0.0050$, $M_{\max} = 1.977\,M_\odot$ ($|\Delta M_{\max}| = 0.0693$), $R_{1.4} = 12.446\text{ km}$ ($|\Delta R_{1.4}| = 0.0103$), $P(\epsilon) = 0.0514$, $c_s^2 = 0.1275$, $M$-cov $= 0.9417$.
* All post-T3 `K = 5` polytrope runs pass all Stage-1 accuracy gates ($R(M) \le 3\%$, $|\Delta R_{1.4}| \le 0.3\text{ km}$, $|\Delta M_{\max}| \le 0.1\,M_\odot$, $P(\epsilon) \le 10\%$, $c_s^2 \le 20\%$).

---

### 2. T6 Causal vs. Direct Ablation (`configs/synthetic_polytrope.yaml`, `n = 3`, seeds `0–2`)

Comparing `results/synthetic_polytrope_causal3` (`model.eos.mode: causal`) against `results/synthetic_polytrope_direct` (`--set model.eos.mode=direct threads=1`):

| Arm (`--config synthetic_polytrope.yaml`) | `--ckpt-name` | `n` | `fv` Mean $R(M)$ L2 | `fv` Mean $|\Delta R_{1.4}|$ (km) | `fv` Mean $|\Delta M_{\max}|$ ($M_\odot$) | `fv` Mean $P(\epsilon)$ L2 | `fv` Mean $c_s^2$ L2 | `fv` Mean $M$-cov | Gap (`rep`) | `cov95` | `acausal` | `unstable` | `mono` | $c_s^2$ min | $c_s^2$ max | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `causal` (`synthetic_polytrope_causal3/eval_best`) | `best.pt` | 3 | 0.0072 | 0.0808 | 0.0559 | 0.0451 | 0.1010 | 0.9583 | 0.129 | 0.064 | 0.000 | 0.000 | `True` | 0.009 | 0.859 | 1438x |
| `causal` (`synthetic_polytrope_causal3/eval_final`) | `final.pt` | 3 | 0.0052 | 0.0242 | 0.0583 | 0.0439 | 0.1070 | 0.9528 | 0.160 | 0.064 | 0.000 | 0.000 | `True` | 0.010 | 0.859 | 1641x |
| `direct` (`synthetic_polytrope_direct/eval_best`) | `best.pt` | 3 | 0.0104 | 0.1227 | 0.0332 | 0.0368 | 0.0559 | 0.9750 | 0.121 | 0.128 | 0.054 | 0.000 | `True` | 0.011 | 1.285 | 2207x |
| `direct` (`synthetic_polytrope_direct/eval_final`) | `final.pt` | 3 | 0.0034 | 0.0122 | 0.0340 | 0.0228 | 0.0647 | 0.9750 | 0.147 | 0.213 | 0.000 | 0.000 | `True` | 0.010 | 0.888 | 2918x |

* **Key ablation finding:** Because the ground-truth polytrope becomes slightly superluminal at the highest densities ($\epsilon/\epsilon_{\text{sat}} \gtrsim 11$), `direct` fits the unconstrained slope slightly closer when allowed to violate causality, reaching `frac_acausal = 0.054` mean on `best.pt` (`0.0965` and `cs2_max = 1.285` on seed 0; `0.0645` and `cs2_max = 1.127` on seed 2). The `causal` head (`c_s^2 = sigmoid(MLP)`) enforces `0.000` acausal/unstable fraction across every seed and checkpoint by construction.

---

### 3. T7 Piecewise SLy (`configs/synthetic_piecewise.yaml`, `K = 5`, seeds `0–4`)

Ground truth (`Read et al. 2009 SLy`, 30 synthetic stars over $419.6\text{–}967.5\text{ MeV/fm}^3$): $M_{\max} = 2.048\,M_\odot$, $R_{1.4} = 11.705\text{ km}$.

| Run (`--config synthetic_piecewise.yaml`) | `--ckpt-name` | `n` | `fv` Mean $R(M)$ L2 | `fv` Mean $|\Delta R_{1.4}|$ (km) | `fv` Mean $|\Delta M_{\max}|$ ($M_\odot$) | `fv` Mean $P(\epsilon)$ L2 | `fv` Mean $c_s^2$ L2 | `fv` Mean $M$-cov | PINN $M_{\max}$ [68%] ($M_\odot$) | PINN $R_{1.4}$ [68%] (km) | Gap (`rep`) | `cov95` | `acausal` | `mono` | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---|---:|
| `results/synthetic_piecewise/eval_best` | `best.pt` | 5 | 0.0201 | 0.1391 | 0.0932 | 0.0937 | 0.1204 | 0.9233 | 1.967 [1.957, 1.970] | 12.10 [12.00, 12.16] | 0.073 | 0.000 | 0.000 | `True` | 1866x |
| `results/synthetic_piecewise/eval_final` | `final.pt` | 5 | 0.0197 | 0.1356 | 0.0930 | 0.0926 | 0.1197 | 0.9233 | 1.959 [1.956, 1.985] | 12.10 [12.05, 12.16] | 0.103 | 0.000 | 0.000 | `True` | 3210x |

* **Median-EoS `RK45` (`SLy`):**
  - `best.pt`: $M_{\max} = 1.954\,M_\odot$ ($|\Delta M_{\max}| = 0.0940$), $R_{1.4} = 11.844\text{ km}$ ($|\Delta R_{1.4}| = 0.1384\text{ km}$), $R(M) = 0.0201$, $P(\epsilon) = 0.0937$, $c_s^2 = 0.1206$.
  - `final.pt`: $M_{\max} = 1.959\,M_\odot$ ($|\Delta M_{\max}| = 0.0895$), $R_{1.4} = 11.839\text{ km}$ ($|\Delta R_{1.4}| = 0.1336\text{ km}$), $R(M) = 0.0193$, $P(\epsilon) = 0.0915$, $c_s^2 = 0.1145$.
* **Optional `APR4` config (`configs/synthetic_piecewise_apr4.yaml`):** The configuration and synthetic dataset (`results/synthetic_piecewise_apr4/data.npz`, 30 stars) are included and validated in the T4 config/smoke tests (`tests/test_t4_configs.py`). Full `K = 5` training for APR4 was left optional per Spec 6.3 and has not been run.

---

### 4. T7 Mock NICER Pipeline Demo (`configs/nicer_inference.yaml`, `K = 5`, seeds `0–4`)

> [!NOTE]
> **Pipeline Demo (Mock NICER Posteriors):** Figures are titled `"Pipeline demo (mock NICER posteriors)"` and `metrics.json` omits `truth` and `errors`. Forward `RK45` values below are computed from `tabulated_from_system(..., n=800)` via `scripts/summarize_results.py`.

| Run (`--config nicer_inference.yaml`) | `--ckpt-name` | `n` | PINN $M_{\max}$ [68%] ($M_\odot$) | PINN $R_{1.4}$ [68%] (km) | `RK45` Med-EoS $M_{\max}$ ($M_\odot$) | `RK45` Med-EoS $R_{1.4}$ (km) | `RK45` Member $M_{\max}$ [68%] ($M_\odot$) | Gap (`rep`) | `acausal` | `unstable` | `mono` | $c_s^2$ [min, max] | Speedup |
|---|---|---:|---|---|---:|---:|---|---:|---:|---:|---|---|---:|
| `results/nicer/eval_best` | `best.pt` | 5 | 2.117 [2.110, 2.128] | 13.14 [13.00, 13.20] | 2.130 | 12.516 | 2.125 [2.109, 2.133] | 0.142 | 0.000 | 0.000 | `True` | [0.0074, 0.892] | 3445x |
| `results/nicer/eval_final` | `final.pt` | 5 | 2.119 [2.116, 2.127] | 13.18 [13.05, 13.23] | 2.130 | 12.516 | 2.125 [2.109, 2.133] | 0.155 | 0.000 | 0.000 | `True` | [0.0074, 0.892] | 5127x |

* Because `lbfgs_mode: structure` freezes `EoSNet` after the joint AdamW phase, `best.pt` and `final.pt` share the same inferred EoS weights on the NICER run and both satisfy `mmax_bound: 2.0 M_sun` under forward `RK45` integration ($2.130\,M_\odot$).

---

## Honest Limitations & Future Work

1. **Mock NICER posteriors (`nicer.samples: null`):** `data/nicer_mock_posteriors.npz` is synthesized from approximate published 68% summaries of Riley et al. (2019, 2021) and Choudhury et al. (2024) assuming split-normal marginals and fixed correlations (`0.1` for J0030, `0.0` otherwise). Results verify pipeline mechanics only and must not be interpreted as astrophysical EoS constraints.
2. **Deep-ensemble 95% coverage under-calibration (missed $\ge 0.90$ target):** Across all post-T3 ensembles, `coverage95_P_data_range` is `0.106` / `0.149` (`synthetic_polytrope` `K=5` `best`/`final`), `0.064` (`causal3`), and `0.000` (`synthetic_piecewise` `K=5`), falling well below a calibrated `0.90` target. A single-architecture (`SiLU` MLP) deep ensemble trained on one fixed synthetic catalog collapses into a narrow basin in EoS space and severely underestimates epistemic uncertainty. Addressing this requires explicit Bayesian posterior sampling (e.g., HMC/NUTS over low-dimensional $c_s^2$ knots) and repeated-catalog calibration checks.
3. **Piecewise-polytrope kink smoothing & low-density offset (`SLy`):** Smooth `SiLU` $c_s^2$ MLPs smooth across Read et al.'s discontinuous $\Gamma_i$ transitions and slightly overestimate $P(\epsilon)$ right above the $\rho_{\text{anchor}} = 10^{14}\text{ g/cm}^3$ crust boundary ($85\text{–}150\text{ MeV/fm}^3$). This accounts for the positive $R_{1.4}$ offset ($+0.13\text{–}0.14\text{ km}$ in `RK45`; $+0.39\text{ km}$ in the PINN surrogate) and slight $M_{\max}$ shortfall ($1.95\text{–}1.97\,M_\odot$ vs. $2.048\,M_\odot$) on SLy, where the causal head also prevents matching SLy's superluminal asymptotic segment ($c_s^2$ reaching `1.21` at high density).
4. **PINN-vs-RK45 consistency gap (~7%–17%):** Representative `consistency_gap` scores remain `0.073–0.166` (`0.112` / `0.166` polytrope `K=5`, `0.073` / `0.103` SLy, `0.142` / `0.155` NICER), with interior profile discrepancies largest for low-mass stars ($\epsilon_c = 3\text{–}4\,\epsilon_{\text{sat}}$) where outer crust pressure gradients are steepest. Forward `RK45` validation should therefore always accompany `TOVStructureNet` predictions.
5. **CPU training cost vs. inference speedup:** Single-thread CPU training takes `11.4–17.2 min` per member on `synthetic_polytrope`, `17.5–18.5 min` on `synthetic_piecewise`, and `17.8–26.8 min` on `nicer` (~36–45 min wall time for `K = 5` at `--jobs 3`), because each joint step runs a 150-step `tov_torch` RK4 solve. Once trained, evaluating a 100-star $M$–$R$ curve with `TOVStructureNet` takes `1.9–3.9 ms` vs. `4.0–13.4 s` for SciPy `RK45` (`~1,438x–5,127x` speedup).
6. **Planned future directions:**
   - Replace $\tilde{r} = r/R_\star$ in `TOVStructureNet` with enthalpy or $u = \sqrt{\ln(P_c/P)}$ coordinates to remove steep crust gradients near $\tilde{r} \to 1$.
   - Add gravitational-wave tidal deformability ($\Lambda$, via the $y(r)$ Love-number ODE) and real Zenodo NICER posterior samples.
   - Anchor the low-density EoS to chiral effective field theory ($\chi\text{EFT}$) bands up to $\sim 1.1\text{–}1.5\,\rho_{\text{sat}}$.
   - Replace deep-ensemble UQ with calibrated Bayesian sampling (HMC/NUTS) over smooth basis/spline $c_s^2(\epsilon)$ knots.

---

## References

- Read, J. S., Lackey, B. D., Owen, B. J., & Friedman, J. L. (2009). *Constraints on a phenomenologically parameterized neutron-star equation of state.* Physical Review D, 79(12), 124032.
- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.* Journal of Computational Physics, 378, 686–707.
- Wang, S., Teng, Y., & Perdikaris, P. (2021). *Understanding and mitigating gradient flow pathologies in physics-informed neural networks.* SIAM Journal on Scientific Computing, 43(5), A3055–A3081.
- Wang, S., Sankaran, S., & Perdikaris, P. (2022). *Respecting causality for training physics-informed neural networks.* Computer Methods in Applied Mechanics and Engineering, 421, 116813 (2024; arXiv:2203.07404).
- Riley, T. E., et al. (2019). *A NICER View of PSR J0030+0451: Millisecond Pulsar Parameter Estimation.* The Astrophysical Journal Letters, 887(1), L21.
- Miller, M. C., et al. (2019). *PSR J0030+0451 Mass and Radius from NICER Data and Implications for the Properties of Neutron Star Matter.* The Astrophysical Journal Letters, 887(1), L24.
- Riley, T. E., et al. (2021). *A NICER View of the Massive Pulsar PSR J0740+6620 Informed by Radio Timing and XMM-Newton Spectroscopy.* The Astrophysical Journal Letters, 918(2), L27.
- Miller, M. C., et al. (2021). *The Radius of PSR J0740+6620 from NICER and XMM-Newton Data.* The Astrophysical Journal Letters, 918(2), L28.
- Choudhury, D., et al. (2024). *A NICER View of the Nearest and Brightest Millisecond Pulsar: PSR J0437-4715.* The Astrophysical Journal Letters, 971(1), L20.
