"""Interactive inspection dashboard for trained neutron-star EoS PINNs (Spec 6.4).

Launch::

    streamlit run app/dashboard.py -- --run results/synthetic_polytrope/ensemble --config configs/synthetic_polytrope.yaml --ckpt-name best.pt

Every control is also available in the sidebar (initialised from the CLI arguments), so the page works both
from the command line and headless (``streamlit.testing.v1.AppTest``) without arguments.

Three tabs:

* ``EoS``  -- ``P(eps)`` (log-log) and ``c_s^2`` vs ``eps/eps_sat`` with 68% / 95% ensemble bands, truth
  overlay, conformal / causal reference lines and a marker at the selected central density;
* ``Star`` -- internal ``m(r)``, ``P(r)``, ``eps(r)`` profiles: PINN (solid) vs an on-demand RK45 integration of
  the *inferred* EoS (dashed), plus relative-difference curves and ``M`` / ``R`` metric cards;
* ``M-R``  -- PINN ``M(R)`` band, RK45-on-inferred-EoS curve, truth curve, the observed data and ``R_1.4`` /
  ``M_max`` cards.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
try:  # the package is normally importable after `pip install -e .` or via pytest's pythonpath
    import ns_pinn  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - convenient when running straight from the repo
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from ns_pinn import units as U  # noqa: E402
from ns_pinn.data.generator import SyntheticDataset  # noqa: E402
from ns_pinn.data.nicer_loader import load_nicer_likelihood  # noqa: E402
from ns_pinn.evaluation.metrics import (  # noqa: E402
    curve_summary,
    radius_vs_mass,
    tabulated_from_system,
)
from ns_pinn.models.pinn_system import PINNSystem  # noqa: E402
from ns_pinn.physics.eos_analytical import TabulatedEoS, build_truth  # noqa: E402
from ns_pinn.physics.tov_solver import mass_radius_curve, solve_tov  # noqa: E402
from ns_pinn.training.ensemble import band  # noqa: E402
from ns_pinn.training.trainer import set_precision  # noqa: E402

C_PINN, C_TRUTH, C_DATA, C_RK = "#0072B2", "#D55E00", "#222222", "#009E73"
MOCK_NOTICE = "Pipeline demo (mock NICER posteriors) -- not real Zenodo samples."
EPS_MIN_MEV, EPS_MAX_MEV = 150.0, 2200.0


# --------------------------------------------------------------------------------------------------
# CLI (Streamlit forwards everything after `--`)
# --------------------------------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> tuple[str | None, str | None, str]:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--run", default=None, help="run folder, seed folder or a single .pt checkpoint")
    ap.add_argument("--config", default=None, help="config YAML used to build the networks")
    ap.add_argument("--ckpt-name", default="best.pt")
    args, _ = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    return args.run, args.config, args.ckpt_name


def _resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.exists() or p.is_absolute():
        return p
    alt = ROOT / p
    return alt if alt.exists() else p


def discover_checkpoints(run_dir: str | Path, ckpt_name: str) -> list[Path]:
    """``run_dir`` may be a checkpoint file, a single seed folder or an ensemble folder."""
    run = Path(run_dir)
    if run.is_file() and run.suffix == ".pt":
        return [run]
    found = sorted(p for p in run.rglob(ckpt_name) if p.is_file()) if run.is_dir() else []
    if not found:  # fall back to the other checkpoint of the same run
        other = "best.pt" if ckpt_name != "best.pt" else "final.pt"
        found = sorted(p for p in run.rglob(other) if p.is_file()) if run.is_dir() else []
    return found


# --------------------------------------------------------------------------------------------------
# Heavy loading (cached once per run/config/checkpoint combo)
# --------------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading checkpoints and building EoS tables ...")
def load_run(run_dir: str, config_path: str, ckpt_name: str) -> dict | None:
    """Load every member of ``run_dir``, the truth / data of ``config_path`` and the common grids."""
    torch.set_default_dtype(torch.float64)  # before any checkpoint is built or loaded
    cfg = yaml.safe_load(Path(config_path).read_text())
    set_precision(cfg)
    ckpts = discover_checkpoints(run_dir, ckpt_name)
    if not ckpts:
        return None
    systems = [PINNSystem.load(c) for c in ckpts]
    tables = [tabulated_from_system(s) for s in systems]

    a = systems[0].anchor
    eps_hi = float(np.exp(float(systems[0].eos.x_max)))
    eps = np.exp(np.linspace(np.log(a.eps_a), np.log(eps_hi), 240))
    grids = [s.eos_on_grid(eps) for s in systems]
    p_all = np.stack([g["p"] for g in grids])
    cs2_all = np.stack([g["cs2"] for g in grids])

    # PINN M-R curves on a common central-density grid, then R(M) on a common mass grid for the bands
    s1 = float(systems[0].s_range[1])
    eps_c = np.exp(np.linspace(np.log(a.eps_a * 1.2), s1, 220))
    curves = [s.mass_radius(eps_c) for s in systems]
    summaries = [curve_summary(c["mass"], c["radius_km"], c["eps_c"]) for c in curves]
    m_max_med = float(np.nanmedian([s["m_max"] for s in summaries]))
    m_grid = np.linspace(0.9, m_max_med * 0.995, 120) if np.isfinite(m_max_med) else np.linspace(0.9, 2.0, 120)
    r_all = np.stack([radius_vs_mass(c["mass"], c["radius_km"], m_grid) for c in curves])
    rep = int(np.argmin([abs(s["m_max"] - m_max_med) for s in summaries])) if np.isfinite(m_max_med) else 0

    # ensemble median EoS -> one TabulatedEoS shared by the RK45 comparisons
    med_p = np.median(p_all, axis=0)
    cx = systems[0].eos.crust_x.detach().cpu().numpy().astype(float)
    cl = systems[0].eos.crust_ln_p.detach().cpu().numpy().astype(float)
    med_tab = TabulatedEoS(np.concatenate([cx, np.log(eps)]), np.concatenate([cl, np.log(med_p)]))

    truth = build_truth(**cfg["truth"]) if "truth" in cfg else None
    data = None
    used_mock = False
    if cfg["data"]["kind"] == "synthetic":
        path = _resolve_path(cfg["data"]["path"])
        if path.exists():
            ds = SyntheticDataset.load(path)
            data = {"kind": "synthetic", "mass": ds.mass_obs, "radius": ds.radius_obs_km,
                    "cov": ds.covariances()}
    else:
        ncfg = cfg.get("nicer", {})
        raw_samples = ncfg.get("samples")
        if isinstance(raw_samples, str):
            raw_samples = str(_resolve_path(raw_samples))
        elif isinstance(raw_samples, dict):
            raw_samples = {k: str(_resolve_path(v)) for k, v in raw_samples.items()}
        mock_p = _resolve_path(ncfg.get("mock_path", "data/nicer_mock_posteriors.npz"))
        _, samples, used_mock = load_nicer_likelihood(
            ncfg.get("pulsars"), raw_samples, ncfg.get("density", "kde"), str(mock_p))
        data = {"kind": "nicer", "samples": {k: v[:: max(1, len(v) // 700)] for k, v in samples.items()}}

    return {
        "cfg": cfg,
        "ckpts": ckpts,
        "names": [c.parent.name for c in ckpts],
        "systems": systems,
        "tables": tables,
        "anchor": a,
        "eps": eps,
        "p_all": p_all,
        "cs2_all": cs2_all,
        "p_band": band(p_all),
        "cs2_band": band(cs2_all),
        "eps_c": eps_c,
        "curves": curves,
        "summaries": summaries,
        "m_grid": m_grid,
        "mr_band": band(r_all),
        "rep": rep,
        "med_tab": med_tab,
        "med_p": med_p,
        "eps_hi": eps_hi,
        "truth": truth,
        "data": data,
        "used_mock": used_mock,
        "is_ensemble": len(systems) > 1,
    }


# --------------------------------------------------------------------------------------------------
# On-demand (cached) solves -- unhashable objects are prefixed with `_`
# --------------------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def rk45_profile(cache_key: str, eps_c_mev: float, _eos) -> dict:
    sol = solve_tov(_eos, U.mevfm3_to_eps(eps_c_mev), rtol=1e-10, n_out=300)
    return {"r_km": sol.r * U.R0_KM, "r_tilde": sol.r / sol.radius, "m": sol.m, "p": sol.p,
            "eps": sol.eps, "R_km": sol.radius_km, "M": sol.mass}


@st.cache_data(show_spinner=False)
def pinn_profile(cache_key: str, eps_c_mev: float, _system) -> dict:
    return _system.profiles(U.mevfm3_to_eps(eps_c_mev), n=300)


@st.cache_data(show_spinner=False)
def rk45_mr(cache_key: str, _eos, lo: float, hi: float, n: int = 80) -> dict:
    eps = np.exp(np.linspace(np.log(lo), np.log(hi), int(n)))
    c = mass_radius_curve(_eos, eps, method="RK45", rtol=1e-8)
    return {"mass": c["mass"], "radius_km": c["radius_km"], "eps_c": c["eps_c"]}


def _summ(curve: dict) -> dict:
    return curve_summary(curve["mass"], curve["radius_km"], curve["eps_c"])


# --------------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------------
def fig_eos(state: dict, eps_c_mev: float) -> plt.Figure:
    eps = state["eps"]
    x = U.eps_to_mevfm3(eps)
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.0))
    ax = axs[0]
    if state["is_ensemble"]:
        b = {k: U.eps_to_mevfm3(v) for k, v in state["p_band"].items()}
        ax.fill_between(x, b["lo95"], b["hi95"], color=C_PINN, alpha=0.15, lw=0, label="PINN 95%")
        ax.fill_between(x, b["lo68"], b["hi68"], color=C_PINN, alpha=0.30, lw=0, label="PINN 68%")
        ax.plot(x, b["med"], color=C_PINN, label="PINN median")
    else:
        ax.plot(x, U.eps_to_mevfm3(state["p_all"][0]), color=C_PINN, label="PINN")
    if state["truth"] is not None:
        ax.plot(x, U.eps_to_mevfm3(state["truth"].pressure(eps)), "--", color=C_TRUTH, label="ground truth")
    ax.axvline(eps_c_mev, color="0.35", ls=":", lw=1.2)
    ax.set(xscale="log", yscale="log", xlabel=r"$\epsilon$ [MeV fm$^{-3}$]", ylabel=r"$P$ [MeV fm$^{-3}$]")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Equation of state")

    ax = axs[1]
    xc = U.eps_over_sat(eps)
    if state["is_ensemble"]:
        b = state["cs2_band"]
        ax.fill_between(xc, b["lo95"], b["hi95"], color=C_PINN, alpha=0.15, lw=0, label="PINN 95%")
        ax.fill_between(xc, b["lo68"], b["hi68"], color=C_PINN, alpha=0.30, lw=0, label="PINN 68%")
        ax.plot(xc, b["med"], color=C_PINN, label="PINN median")
    else:
        ax.plot(xc, state["cs2_all"][0], color=C_PINN, label="PINN")
    if state["truth"] is not None:
        ax.plot(xc, state["truth"].cs2(eps), "--", color=C_TRUTH, label="ground truth")
    ax.axhline(1.0 / 3.0, color="0.4", ls=":", lw=1.2)
    ax.axhline(1.0, color="crimson", ls="-.", lw=1.2)
    ax.axvline(U.eps_over_sat(U.mevfm3_to_eps(eps_c_mev)), color="0.35", ls=":", lw=1.2)
    ax.set(xscale="log", xlabel=r"$\epsilon/\epsilon_{\rm sat}$", ylabel=r"$c_s^2$")
    ax.set_title(r"$c_s^2$  (dotted: conformal 1/3, dash-dot: causal 1)")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    return fig


def fig_star(pin: dict, rk: dict, label: str) -> tuple[plt.Figure, plt.Figure]:
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.5))
    axs[0].plot(pin["r_km"], pin["m"], color=C_PINN, label=f"PINN ({label})")
    axs[0].plot(rk["r_km"], rk["m"], "--", color=C_RK, label="RK45 on inferred EoS")
    axs[0].set(xlabel="r [km]", ylabel=r"$m(r)$ [$M_\odot$]")
    axs[0].legend(loc="upper left", fontsize=8)
    axs[1].plot(pin["r_km"], U.eps_to_mevfm3(pin["p"]), color=C_PINN)
    axs[1].plot(rk["r_km"], U.eps_to_mevfm3(rk["p"]), "--", color=C_RK)
    axs[1].set(xlabel="r [km]", ylabel=r"$P(r)$ [MeV fm$^{-3}$]", yscale="log")
    axs[2].plot(pin["r_km"], U.eps_to_mevfm3(pin["eps"]), color=C_PINN)
    axs[2].plot(rk["r_km"], U.eps_to_mevfm3(rk["eps"]), "--", color=C_RK)
    axs[2].set(xlabel="r [km]", ylabel=r"$\epsilon(r)$ [MeV fm$^{-3}$]", yscale="log")
    fig.tight_layout()

    rt = pin["r_tilde"]
    fig2, ax2 = plt.subplots(figsize=(5.6, 3.4))
    for key, lab in (("m", r"$m$"), ("p", r"$P$"), ("eps", r"$\epsilon$")):
        ref = np.interp(rt, rk["r_tilde"], rk[key])
        scale = float(np.nanmax(np.abs(ref))) or 1.0
        ax2.semilogy(rt, np.abs(pin[key] - ref) / scale, label=lab, lw=1.4)
    ax2.set(xlabel=r"$\tilde r = r/R_\star$", ylabel="relative difference")
    ax2.legend(fontsize=8)
    ax2.set_title("PINN vs RK45 (same inferred EoS)")
    fig2.tight_layout()
    return fig, fig2


def fig_mr(state: dict, rk_curve: dict | None, truth_curve: dict | None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    m = state["m_grid"]
    b = state["mr_band"]
    m_floor = max(0.5, float(np.nanmin(m)) - 0.35)
    if state["is_ensemble"]:
        ax.fill_betweenx(m, b["lo95"], b["hi95"], color=C_PINN, alpha=0.15, lw=0, label="PINN 95%")
        ax.fill_betweenx(m, b["lo68"], b["hi68"], color=C_PINN, alpha=0.30, lw=0, label="PINN 68%")
    ax.plot(b["med"], m, color=C_PINN, label="PINN median" if state["is_ensemble"] else "PINN")
    r_vals = [b["lo95"][np.isfinite(b["lo95"])], b["hi95"][np.isfinite(b["hi95"])]]
    m_vals = [m]
    if rk_curve is not None:
        ok = np.isfinite(rk_curve["mass"]) & (rk_curve["mass"] >= m_floor)
        if ok.any():
            ax.plot(rk_curve["radius_km"][ok], rk_curve["mass"][ok], "-.", color=C_RK, label="inferred EoS (RK45)")
            r_vals.append(rk_curve["radius_km"][ok])
            m_vals.append(rk_curve["mass"][ok])
    if truth_curve is not None:
        ok = np.isfinite(truth_curve["mass"]) & (truth_curve["mass"] >= m_floor)
        if ok.any():
            ax.plot(truth_curve["radius_km"][ok], truth_curve["mass"][ok], "--", color=C_TRUTH, label="ground truth")
            r_vals.append(truth_curve["radius_km"][ok])
            m_vals.append(truth_curve["mass"][ok])
    data = state["data"]
    if data is not None and data["kind"] == "synthetic":
        ax.errorbar(data["radius"], data["mass"], color=C_DATA, fmt="o", ms=2.5, lw=0, label="synthetic data")
        r_vals.append(data["radius"])
        m_vals.append(data["mass"])
        for i in range(len(data["mass"])):
            cov = data["cov"][i][::-1, ::-1]
            vals, vecs = np.linalg.eigh(cov)
            ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
            for ns in (1.0, 2.0):
                w, h = 2 * ns * np.sqrt(np.maximum(vals[::-1], 0))
                ax.add_patch(Ellipse((data["radius"][i], data["mass"][i]), w, h, angle=ang, fill=False,
                                     ec="0.35", lw=0.7, alpha=0.6))
    elif data is not None:
        from scipy.stats import gaussian_kde

        for j, (name, smp) in enumerate(data["samples"].items()):
            kde = gaussian_kde(smp[:, ::-1].T)
            xs = np.linspace(smp[:, 1].min() - 1, smp[:, 1].max() + 1, 90)
            ys = np.linspace(smp[:, 0].min() - 0.15, smp[:, 0].max() + 0.15, 90)
            gx, gy = np.meshgrid(xs, ys)
            z = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
            zs = np.sort(z.ravel())[::-1]
            cum = np.cumsum(zs) / zs.sum()
            lv = [zs[np.searchsorted(cum, q)] for q in (0.95, 0.68)]
            ax.contour(gx, gy, z, levels=lv, colors=[plt.cm.tab10(j)], linewidths=[0.8, 1.4])
            ax.plot([], [], color=plt.cm.tab10(j), label=f"PSR {name}")
            r_vals.append(np.percentile(smp[:, 1], [2.5, 97.5]))
            m_vals.append(np.percentile(smp[:, 0], [2.5, 97.5]))
    r_cat = np.concatenate([np.atleast_1d(v) for v in r_vals if len(np.atleast_1d(v)) > 0])
    m_cat = np.concatenate([np.atleast_1d(v) for v in m_vals if len(np.atleast_1d(v)) > 0])
    r_fin = r_cat[np.isfinite(r_cat)]
    m_fin = m_cat[np.isfinite(m_cat)]
    if r_fin.size:
        r_lo = max(5.0, float(np.min(r_fin)) - 1.2)
        r_hi = min(25.0, float(np.max(r_fin)) + 1.5)
        if r_lo < r_hi:
            ax.set_xlim(r_lo, r_hi)
    if m_fin.size:
        m_lo = max(0.0, float(np.min(m_fin)) - 0.25)
        m_hi = float(np.max(m_fin)) + 0.25
        if m_lo < m_hi:
            ax.set_ylim(m_lo, m_hi)
    ax.set(xlabel="R [km]", ylabel=r"M [$M_\odot$]")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Mass-radius relation")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------------------------------
PRESETS = (
    ("Polytrope K=5 (Causal)", "results/synthetic_polytrope/ensemble", "configs/synthetic_polytrope.yaml", "best.pt"),
    ("Piecewise SLy K=5", "results/synthetic_piecewise/ensemble", "configs/synthetic_piecewise.yaml", "best.pt"),
    ("T6 Direct Ablation (n=3)", "results/synthetic_polytrope_direct", "configs/synthetic_polytrope.yaml", "best.pt"),
    ("Mock NICER Demo K=5", "results/nicer/ensemble", "configs/nicer_inference.yaml", "best.pt"),
)


def _apply_preset(run: str, cfg: str, ckpt: str) -> None:
    st.session_state["run_dir"] = run
    st.session_state["config_path"] = cfg
    st.session_state["ckpt_name"] = ckpt


def main() -> None:
    st.set_page_config(page_title="Neutron-star EoS PINN", layout="wide")
    cli_run, cli_cfg, cli_ckpt = parse_args()

    st.session_state.setdefault("run_dir", cli_run or "results/synthetic_polytrope/ensemble")
    st.session_state.setdefault("config_path", cli_cfg or "configs/synthetic_polytrope.yaml")
    st.session_state.setdefault("ckpt_name", cli_ckpt if cli_ckpt in ("final.pt", "best.pt") else "best.pt")

    st.sidebar.header("Run")
    run_dir = st.sidebar.text_input("Run folder (or .pt file)", key="run_dir")
    config_path = st.sidebar.text_input("Config YAML", key="config_path")
    ckpt_name = st.sidebar.selectbox("Checkpoint", ["final.pt", "best.pt"], key="ckpt_name")

    resolved_cfg = _resolve_path(config_path)
    resolved_run = _resolve_path(run_dir)
    if not resolved_cfg.exists():
        st.error(f"Config not found: {config_path}")
        st.stop()
        return
    if not resolved_run.exists():
        st.info(f"Run folder does not exist yet: {run_dir}")
        st.stop()
        return
    try:
        state = load_run(str(resolved_run), str(resolved_cfg), ckpt_name)
    except Exception as exc:  # noqa: BLE001 - surface any loading problem instead of a traceback
        st.error(f"Could not load run: {exc}")
        st.stop()
        return
    if state is None:
        st.info(f"No checkpoints named {ckpt_name} (or best.pt / final.pt) under {run_dir}.")
        st.stop()
        return

    if state["used_mock"]:
        st.warning(MOCK_NOTICE)

    n_members = len(state["systems"])
    st.title("Neutron-star EoS inference dashboard")
    st.caption(
        f"{n_members} checkpoint(s) from `{run_dir}` · config `{config_path}` · "
        + ("ensemble median + 68%/95% bands" if n_members > 1 else "single model")
    )

    # member selector
    options = state["names"] + (["ensemble median"] if n_members > 1 else [])
    member = st.sidebar.selectbox("Member", options, index=0)
    is_median = member == "ensemble median"
    if is_median:
        idx = state["rep"]
        label = f"ensemble median (PINN profile from representative {state['names'][idx]})"
        tab_eos = state["med_tab"]
    else:
        idx = state["names"].index(member)
        label = state["names"][idx]
        tab_eos = state["tables"][idx]

    # log-scale central density (clamped to the EoS domain)
    lo = max(EPS_MIN_MEV, float(U.eps_to_mevfm3(state["anchor"].eps_a)))
    hi = min(EPS_MAX_MEV, float(U.eps_to_mevfm3(state["eps_hi"])))
    default = float(np.clip(10 ** (0.5 * (np.log10(lo) + np.log10(hi))), lo, hi))
    log_ec = st.sidebar.slider(
        r"$\log_{10}\epsilon_c$ [MeV fm$^{-3}$]", float(np.log10(lo)), float(np.log10(hi)),
        float(np.log10(default)), 0.01, format="%.2f",
    )
    eps_c_mev = float(round(10.0**log_ec, 1))
    st.sidebar.caption(f"central density = {eps_c_mev:.1f} MeV/fm³ (domain {lo:.0f}-{hi:.0f})")

    system = state["systems"][idx]
    cache_key = f"{state['ckpts'][idx]}|{ckpt_name}|{eps_c_mev}"

    tabs = st.tabs(["EoS", "Star", "M-R"])

    # ---------------------------------------------------------------- EoS
    with tabs[0]:
        fig = fig_eos(state, eps_c_mev)
        st.pyplot(fig)
        plt.close(fig)
        p_here = float(np.interp(np.log(U.mevfm3_to_eps(eps_c_mev)), np.log(state["eps"]), state["med_p"]))
        c1, c2, c3 = st.columns(3)
        c1.metric("selected eps_c", f"{eps_c_mev:.0f} MeV/fm³")
        c2.metric("P(eps_c)", f"{U.eps_to_mevfm3(p_here):.1f} MeV/fm³")
        c3.metric("c_s^2(eps_c)", f"{float(np.interp(np.log(U.mevfm3_to_eps(eps_c_mev)), np.log(state['eps']), state['cs2_band']['med'])):.3f}")

    # ---------------------------------------------------------------- Star
    with tabs[1]:
        pin = pinn_profile(cache_key, eps_c_mev, system)
        rk = rk45_profile(cache_key, eps_c_mev, tab_eos)
        fig, fig2 = fig_star(pin, rk, label)
        st.pyplot(fig)
        plt.close(fig)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("M PINN [M☉]", f"{float(pin['m'][-1]):.3f}")
        c2.metric("M RK45 [M☉]", f"{rk['M']:.3f}", delta=f"{float(pin['m'][-1]) - rk['M']:+.3f}")
        c3.metric("R PINN [km]", f"{float(pin['R_km']):.2f}")
        c4.metric("R RK45 [km]", f"{rk['R_km']:.2f}", delta=f"{float(pin['R_km']) - rk['R_km']:+.2f}")
        st.pyplot(fig2)
        plt.close(fig2)
        st.caption(f"profiles at eps_c = {eps_c_mev:.1f} MeV/fm³ · PINN = {label}")

    # ---------------------------------------------------------------- M-R
    with tabs[2]:
        eps_lo = float(state["eps_c"][0])
        eps_hi = float(state["eps_c"][-1])
        rk_curve = rk45_mr(f"{run_dir}|{ckpt_name}", state["med_tab"], eps_lo, eps_hi)
        truth_curve = None
        if state["truth"] is not None:
            truth_curve = rk45_mr("truth|" + str(config_path), state["truth"], eps_lo, eps_hi)
        fig = fig_mr(state, rk_curve, truth_curve)
        st.pyplot(fig)
        plt.close(fig)
        rk_s = _summ(rk_curve)
        pin_s = _summ(state["curves"][idx])
        cols = st.columns(2 if state["truth"] is None else 3)
        cols[0].metric("R_1.4 PINN [km]", f"{pin_s['r_1.4']:.2f}" if np.isfinite(pin_s["r_1.4"]) else "n/a")
        cols[0].metric("M_max PINN [M☉]", f"{pin_s['m_max']:.3f}" if np.isfinite(pin_s["m_max"]) else "n/a")
        cols[1].metric("R_1.4 RK45 [km]", f"{rk_s['r_1.4']:.2f}" if np.isfinite(rk_s["r_1.4"]) else "n/a")
        cols[1].metric("M_max RK45 [M☉]", f"{rk_s['m_max']:.3f}" if np.isfinite(rk_s["m_max"]) else "n/a")
        if state["truth"] is not None:
            ts = _summ(truth_curve)
            cols[2].metric("R_1.4 truth [km]", f"{ts['r_1.4']:.2f}")
            cols[2].metric("M_max truth [M☉]", f"{ts['m_max']:.3f}")
            cols[2].caption(
                f"RK45 - truth: dR_1.4 = {rk_s['r_1.4'] - ts['r_1.4']:+.2f} km, "
                f"dM_max = {rk_s['m_max'] - ts['m_max']:+.3f} M_sun"
            )
        st.caption("RK45 curve integrates the ensemble-median EoS; PINN is the PINN surrogate of the selected member.")

    with st.sidebar.expander("Pre-trained runs", expanded=False):
        for title, p_run, p_cfg, p_ckpt in PRESETS:
            if _resolve_path(p_run).exists() and _resolve_path(p_cfg).exists():
                st.button(
                    title,
                    key=f"preset_{p_run}",
                    use_container_width=True,
                    on_click=_apply_preset,
                    args=(p_run, p_cfg, p_ckpt),
                )


if __name__ == "__main__":
    main()
