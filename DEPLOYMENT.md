# BaryonX — Deployment & Architecture Guide

BaryonX runs as a decoupled two-tier scientific web application:

1. **Frontend (`frontend/`)**: Next.js 14 (App Router), React 18, TypeScript, Tailwind CSS, Framer Motion, Three.js / React Three Fiber, Plotly.js, and KaTeX.
2. **Scientific Backend (`backend/`)**: FastAPI + Uvicorn wrapping the existing `src/ns_pinn` PyTorch (`float64`) + SciPy (`RK45`) scientific implementation and pretrained checkpoints in `results/`.

---

## 1. Local Development

### Backend (FastAPI + PyTorch float64)

```bash
# From the repository root
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r backend/requirements.txt
pip install -e . --no-deps --no-build-isolation

uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Verify health: `curl http://127.0.0.1:8000/api/health`

The backend resolves `results/`, `configs/` and `data/` relative to the repository root, so
start it from the repository root (not from `backend/`).

### Frontend (Next.js)

```bash
cd frontend
npm ci
npm run dev
```

Open `http://localhost:3000` and use the **Laboratory** page.

By default (when `NEXT_PUBLIC_API_URL` and `NEXT_PUBLIC_DATA_MODE` are unset), the frontend
reads static JSON bundles exported into `frontend/public/data/`. For live PyTorch/RK45
inference locally, copy `frontend/.env.example` to `frontend/.env.local`, set
`NEXT_PUBLIC_DATA_MODE=api`, and keep `NEXT_PUBLIC_API_URL=http://127.0.0.1:8000` so the
browser calls FastAPI directly (avoiding a rewrite-proxy timeout on the first load of a
5-member ensemble, ~30 s of cold PyTorch loading). Alternatively, run both tiers via
`docker compose up --build` using `docker-compose.yml`.

---

## 2. Production Hosting Architecture

### Free static portfolio deployment

The frontend can run without hosting PyTorch or the FastAPI service. Export the
existing `best.pt` benchmark outputs into static JSON assets:

```bash
python scripts/export_frontend_data.py
cd frontend
npm run typecheck
npm run build
```

The default frontend mode is now `static`, so it reads from
`frontend/public/data/`. Deploy `frontend/` as the Vercel project root without
setting `NEXT_PUBLIC_API_URL`. PINN training, checkpoint generation, and the
scientific source code remain local and unchanged. Static profile controls use
the nearest exported central-density sample; live RK45/profile recalculation is
available in API mode.

For local live inference instead, set `NEXT_PUBLIC_DATA_MODE=api` and run the
FastAPI service on port 8000.

Because the scientific backend requires PyTorch (`float64`), SciPy (`RK45`), and ~23 MB of `.pt` checkpoints, **do not attempt to run the Python backend inside Vercel serverless functions**. Host the two tiers separately:

| Tier | Recommended Host | Sizing & Notes |
|---|---|---|
| **Frontend** (`frontend/`) | **Vercel** | Set Root Directory to `frontend`. Set `NEXT_PUBLIC_API_URL` to your deployed backend URL (e.g., `https://baryonx-api.onrender.com`). |
| **Backend** (`backend/Dockerfile`) | **Render** (Free 512 MB or Starter), **Railway**, **Fly.io**, or **Google Cloud Run** | Tested RSS with 3 cached ensembles is ~259 MB (fits Render's 512 MB Free tier); keep `--workers 1` so `lru_cache` shares checkpoints without duplicating PyTorch memory. |

### Deploying Backend on Render (Free Tier)

Root `render.yaml` defines a Docker Blueprint (`plan: free`, `dockerfilePath: ./backend/Dockerfile`, `dockerContext: .`, `healthCheckPath: /api/health`), and `backend/Dockerfile` automatically binds Render's injected `$PORT`:

1. Go to [render.com](https://render.com) → **New +** → **Blueprint** (or **Web Service**) → select `AdityaBil/BaryonX` (`main` branch).
2. If creating a Web Service manually instead of Blueprint:
   - **Language / Runtime:** `Docker`
   - **Root Directory:** leave empty (repository root `.`, **not** `backend`)
   - **Dockerfile Path:** `backend/Dockerfile` (auto-detected via `render.yaml` in Blueprint mode)
   - **Instance Type:** `Free` (512 MB RAM, 0.1 CPU)
   - **Health Check Path:** `/api/health`
3. Environment variables (`render.yaml` sets `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`):
   - Set `BARYONX_CORS_ORIGINS=https://<your-vercel-app>.vercel.app` (plus `*.vercel.app` previews already match by regex).
4. Verify `https://<your-render-service>.onrender.com/api/health` returns `{"status":"ok","dtype":"torch.float64",...}`, then connect Vercel (`NEXT_PUBLIC_DATA_MODE=api` and `NEXT_PUBLIC_API_URL=https://<your-render-service>.onrender.com`).
5. **Free-tier caveats:** Render Free services spin down after 15 min idle (~30–60 s cold wake-up; the Lab UI includes a **Retry** button) and share 0.1 vCPU, so the first RK45 curve calculation per experiment takes longer before being cached in memory.

### Deploying Backend on Railway

Root `railway.toml` configures Railway to build `backend/Dockerfile` from the repository root
with healthcheck `/api/health`, and `backend/Dockerfile` automatically binds `$PORT`:

1. Create a **New Project** → **Deploy from GitHub repo** → select `AdityaBil/BaryonX`.
2. Keep **Root Directory** empty (`/`) — do **not** set it to `backend`, because the Docker build also copies `src/`, `configs/`, `data/`, `results/`, `pyproject.toml`, and `README.md`.
3. Under **Settings → Networking**, click **Generate Domain** (default target port `8000` matches `EXPOSE 8000`, or Railway's `$PORT` is bound automatically).
4. Set **Variables** in Railway:
   - `OMP_NUM_THREADS=2`
   - `BARYONX_CORS_ORIGINS=https://<your-vercel-app>.vercel.app` (plus `*.vercel.app` previews are already matched by regex)
5. Allocate at least **1 GB RAM** (PyTorch `float64` + 5-member ensemble caches), verify `https://<your-railway-domain>/api/health` returns `{"status":"ok",...}`, then connect Vercel by setting `NEXT_PUBLIC_DATA_MODE=api` and `NEXT_PUBLIC_API_URL=https://<your-railway-domain>`.

### Environment Variables

#### Backend
| Variable | Default | Purpose |
|---|---|---|
| `BARYONX_CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Comma-separated allowed frontend origins (e.g., `https://baryonx.vercel.app`). `https://*.vercel.app` is also allowed by regex. |
| `OMP_NUM_THREADS` | `2` | Caps PyTorch CPU thread contention on shared containers. |

#### Frontend
| Variable | Default | Purpose |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | `http://127.0.0.1:8000` | Base URL of the deployed FastAPI backend (no trailing slash). |

---

## 3. API Endpoints

- `GET /api/health` — Backend status, active dtype (`torch.float64`), PyTorch version, cache count
- `GET /api/experiments` — Registry of all pretrained runs (`polytrope-k5`, `piecewise-sly-k5`, `t6-direct-ablation`, `t6-causal-ablation`, `nicer-mock-k5`)
- `GET /api/experiments/{id}?checkpoint=best.pt|final.pt` — Config, density domain, crust–core anchor, precomputed `metrics.json`
- `GET /api/eos?experiment=...&checkpoint=...&member=...&eps_c_mev=...` — $P(\epsilon)$ and $c_s^2(\epsilon/\epsilon_{\mathrm{sat}})$ with 68%/95% ensemble bands and ground truth
- `GET /api/star/profile?experiment=...&checkpoint=...&member=...&eps_c_mev=...` — PINN vs RK45 internal profiles $m(r)$, $P(r)$, $\epsilon(r)$ and relative differences
- `GET /api/mass-radius?experiment=...&checkpoint=...&member=...` — PINN M–R bands, RK45 forward-validated curve, truth curve, synthetic covariance ellipses or NICER mock KDE contours, $R_{1.4}$ & $M_{\max}$
- `GET /api/metrics?experiment=...&checkpoint=...` — Precomputed evaluation artifact (`metrics.json`)

---

## 4. Verification & Test Suite

```bash
# Run all existing ns_pinn unit/smoke/dashboard tests + FastAPI integration tests
python -W "error:::ns_pinn" -m pytest -q

# Typecheck & build frontend
cd frontend && npm run typecheck && npm run build
```
