#!/usr/bin/env python
"""Evaluate trained PINN member(s): UQ bands, error metrics, runtime benchmark and the five diagnostic figures.

    python scripts/evaluate.py --config configs/synthetic_polytrope.yaml --run results/synthetic_polytrope/ensemble

``--run`` is a directory searched recursively for ``final.pt`` checkpoints (one = single model, several = ensemble).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from ns_pinn import units as U
from ns_pinn.data.generator import SyntheticDataset
from ns_pinn.data.nicer_loader import load_nicer_likelihood
from ns_pinn.evaluation import metrics as M
from ns_pinn.evaluation import plotting as P
from ns_pinn.models.pinn_system import PINNSystem
from ns_pinn.physics.eos_analytical import TabulatedEoS, build_truth
from ns_pinn.physics.residuals import causality_report
from ns_pinn.physics.tov_solver import mass_radius_curve, solve_tov
from ns_pinn.training.ensemble import band
from ns_pinn.training.trainer import set_precision


MOCK_TITLE = "Pipeline demo (mock NICER posteriors)"


def pct(a, q):
    return float(np.nanpercentile(a, q))


def figure_title(used_mock: bool) -> str | None:
    """Figure title for the NICER branch: label mock posteriors so results are never mistaken for physics."""
    return MOCK_TITLE if used_mock else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None, help="figure/metrics directory (default: <run>/eval)")
    ap.add_argument("--ckpt-name", default="final.pt", help="checkpoint filename to search under --run")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    set_precision(cfg)
    run = Path(args.run)
    out = Path(args.out or run / "eval")
    out.mkdir(parents=True, exist_ok=True)
    ckpts = sorted(run.rglob(args.ckpt_name)) if run.is_dir() else [run]
    if not ckpts:
        raise SystemExit(f"no {args.ckpt_name} found under {run}")
    systems = [PINNSystem.load(c) for c in ckpts]
    print(f"loaded {len(systems)} member(s)")
    ecfg = cfg.get("eval", {})
    truth = build_truth(**cfg["truth"]) if "truth" in cfg else None
    synthetic = cfg["data"]["kind"] == "synthetic"

    ds = None
    if synthetic:
        ds = SyntheticDataset.load(cfg["data"]["path"])
        data_range = (float(ds.eps_c.min()), float(ds.eps_c.max()))
    else:
        data_range = None

    a = systems[0].anchor
    eps_hi = float(np.exp(float(systems[0].eos.x_max)))
    eps = np.exp(np.linspace(np.log(a.eps_a), np.log(eps_hi), int(ecfg.get("n_eps", 200))))

    # ---- EoS bands --------------------------------------------------------------------------------
    grids = [s.eos_on_grid(eps) for s in systems]
    p_all = np.stack([g["p"] for g in grids])
    cs2_all = np.stack([g["cs2"] for g in grids])
    bp, bc = band(p_all), band(cs2_all)

    # ---- M-R bands (as R(M)) --------------------------------------------------------------------
    eps_c_grid = np.exp(np.linspace(np.log(a.eps_a * 1.2), np.log(float(np.exp(systems[0].s_range[1]))), 300))
    curves = [M.mr_curve_pinn(s, eps_c_grid) for s in systems]
    summaries = [M.curve_summary(c["mass"], c["radius_km"], c["eps_c"]) for c in curves]
    m_hi = np.nanmedian([s["m_max"] for s in summaries]) * 0.995
    m_grid = np.linspace(0.9, m_hi, 120)
    r_all = np.stack([M.radius_vs_mass(c["mass"], c["radius_km"], m_grid) for c in curves])
    br = band(r_all)

    result: dict = {"n_members": len(systems), "checkpoints": [str(c) for c in ckpts]}
    result["pinn"] = {
        "M_max_median": pct([s["m_max"] for s in summaries], 50),
        "M_max_68": [pct([s["m_max"] for s in summaries], 16), pct([s["m_max"] for s in summaries], 84)],
        "R_1.4_median_km": pct([s["r_1.4"] for s in summaries], 50),
        "R_1.4_68_km": [pct([s["r_1.4"] for s in summaries], 16), pct([s["r_1.4"] for s in summaries], 84)],
    }
    result["causality"] = [causality_report(s) for s in systems]

    # ---- consistency gap (label-free) & median tabulated EoS --------------------------------------
    cgaps = [M.consistency_gap(s) for s in systems]
    rep = int(np.argmin([abs(s["m_max"] - result["pinn"]["M_max_median"]) for s in summaries]))
    result["consistency_gap"] = {"members": cgaps, "representative": cgaps[rep]}

    eps_core = np.exp(np.linspace(np.log(a.eps_a), np.log(eps_hi), 600))
    med_p_core = np.median(np.stack([s.eos_on_grid(eps_core)["p"] for s in systems]), axis=0)
    cx = systems[0].eos.crust_x.detach().cpu().numpy().astype(float)
    cl = systems[0].eos.crust_ln_p.detach().cpu().numpy().astype(float)
    med_tab = TabulatedEoS(np.concatenate([cx, np.log(eps_core)]), np.concatenate([cl, np.log(med_p_core)]))
    rk_curve = mass_radius_curve(med_tab, eps_c_grid[::2], method="RK45", rtol=1e-8)

    truth_curve = None
    if truth is not None:
        truth_curve = mass_radius_curve(truth, np.exp(np.linspace(np.log(0.8), np.log(40.0), 200)), rtol=1e-9)
        ts = M.curve_summary(truth_curve["mass"], truth_curve["radius_km"], truth_curve["eps_c"])
        result["truth"] = ts
        sel_all = eps >= a.eps_a
        sel_data = (eps >= data_range[0]) & (eps <= data_range[1]) if data_range else sel_all
        t_p, t_cs2 = truth.pressure(eps), truth.cs2(eps)
        result["errors"] = {
            "full_core": {
                "rel_l2_P": M.rel_l2(bp["med"][sel_all], t_p[sel_all]),
                "rel_l2_cs2": M.rel_l2(bc["med"][sel_all], t_cs2[sel_all]),
            },
            "data_constrained": {
                "eps_range_MeV_fm3": [U.eps_to_mevfm3(eps[sel_data][0]), U.eps_to_mevfm3(eps[sel_data][-1])],
                "rel_l2_P": M.rel_l2(bp["med"][sel_data], t_p[sel_data]),
                "rel_l2_cs2": M.rel_l2(bc["med"][sel_data], t_cs2[sel_data]),
            },
        }
        r_true = M.radius_vs_mass(truth_curve["mass"], truth_curve["radius_km"], m_grid)
        result["errors"]["rel_l2_R_of_M"] = M.rel_l2(br["med"], r_true)
        result["errors"]["abs_err_M_max"] = abs(result["pinn"]["M_max_median"] - ts["m_max"])
        result["errors"]["abs_err_R_1.4_km"] = abs(result["pinn"]["R_1.4_median_km"] - ts["r_1.4"])
        # coverage of the true P(eps) inside the 95% band on the data-constrained range
        inside = (t_p >= bp["lo95"]) & (t_p <= bp["hi95"])
        result["errors"]["coverage95_P_data_range"] = float(inside[sel_data].mean())

        m_grid_fv = np.linspace(0.9, ts["m_max"] * 0.995, 120)
        eps_c_grid_fv = np.exp(np.linspace(np.log(a.eps_a * 1.2), float(systems[0].s_range[1]), 150))
        fv_data_range = data_range or (float(a.eps_a), float(eps_hi))
        fv_members = [M.forward_validate(s, truth, m_grid=m_grid_fv, eps_c_grid=eps_c_grid_fv, data_range=fv_data_range) for s in systems]
        fv_med = M.forward_validate_eos(med_tab, truth, m_grid=m_grid_fv, eps_c_grid=eps_c_grid_fv, data_range=fv_data_range)
        fv_mean = {}
        for k in ("r_of_m_rel_l2", "m_grid_coverage", "delta_m_max", "delta_r_1.4_km", "p_rel_l2_data_range", "cs2_rel_l2_data_range"):
            vals = [m[k] for m in fv_members]
            fv_mean[k] = float(np.nanmean(vals)) if np.any(np.isfinite(vals)) else float("nan")
        result["forward_validated"] = {
            "median": fv_med,
            "member_mean": fv_mean,
            "members": fv_members,
            "representative": fv_members[rep],
        }

    # ---- internal profiles: PINN vs RK45 ------------------------------------------------------
    # representative member = closest to the ensemble median M_max
    sysrep = systems[rep]
    tab_eos = M.tabulated_from_system(sysrep)  # the inferred EoS, handed to scipy
    profs, prof_err = [], []
    for ec in ecfg.get("profile_eps_c", [4.0, 8.0, 14.0]):
        pin = sysrep.profiles(ec)
        sol = solve_tov(tab_eos, ec, rtol=1e-10, n_out=300)
        profs.append({"eps_c": ec, "pinn": pin,
                      "rk45": {"r_km": sol.r * U.R0_KM, "m": sol.m, "p": sol.p, "eps": sol.eps}})
        entry = {"vs_inferred_eos_rk45": M.profile_errors(sysrep, tab_eos, ec)}
        if truth is not None:
            entry["vs_truth_eos_rk45"] = M.profile_errors(sysrep, truth, ec)
        prof_err.append(entry)
    result["profiles"] = prof_err
    result["representative_member"] = str(ckpts[rep])

    # ---- runtime benchmark ----------------------------------------------------------------------
    n_b = int(ecfg.get("benchmark_n", 100))
    bench_grid = np.exp(np.linspace(np.log(1.0), np.log(15.0), n_b))
    result["benchmark"] = M.benchmark_speedup(sysrep, truth if truth is not None else tab_eos, bench_grid)

    # ---- figures --------------------------------------------------------------------------------
    figs = {}
    if synthetic:
        data = {"kind": "synthetic", "radius_obs_km": ds.radius_obs_km, "mass_obs": ds.mass_obs, "cov": ds.covariances()}
        title = None
    else:
        ncfg = cfg.get("nicer", {})
        _, smp, used_mock = load_nicer_likelihood(ncfg.get("pulsars"), ncfg.get("samples"), ncfg.get("density", "kde"),
                                                  ncfg.get("mock_path", "data/nicer_mock_posteriors.npz"))
        data = {"kind": "nicer", "samples": smp}
        title = figure_title(used_mock)
    figs["eos"] = P.plot_eos(eps, bp, truth.pressure(eps) if truth else None, out / "fig1_eos.png", data_range=data_range, title=title)
    figs["cs2"] = P.plot_cs2(eps, bc, truth.cs2(eps) if truth else None, out / "fig2_cs2.png", data_range=data_range, title=title)
    figs["mr"] = P.plot_mass_radius(m_grid, br, truth_curve, data, out / "fig3_mass_radius.png",
                                    summary={"r_1.4": result["pinn"]["R_1.4_median_km"],
                                             "m_max": result["pinn"]["M_max_median"],
                                             "r_at_m_max": float(np.nanmedian([s["r_at_m_max"] for s in summaries]))},
                                    rk_curve=rk_curve, title=title)
    figs["profiles"] = P.plot_profiles(profs, out / "fig4_profiles.png", title=title)
    hist_path = ckpts[rep].parent / "history.json"
    if hist_path.exists():
        figs["training"] = P.plot_training(json.loads(hist_path.read_text()), sysrep, out / "fig5_training.png", title=title)
    result["figures"] = figs
    (out / "metrics.json").write_text(json.dumps(result, indent=2, default=float))

    # ---- console summary ---------------------------------------------------------------------------
    pn = result["pinn"]
    print(f"PINN   M_max = {pn['M_max_median']:.3f} {pn['M_max_68']}   R_1.4 = {pn['R_1.4_median_km']:.2f} km {pn['R_1.4_68_km']}")
    print("consistency_gap (rep):", json.dumps(result["consistency_gap"]["representative"], indent=2))
    if truth is not None:
        print(f"truth  M_max = {result['truth']['m_max']:.3f}   R_1.4 = {result['truth']['r_1.4']:.2f} km")
        print("errors (PINN):", json.dumps(result["errors"], indent=2))
        print("forward_validated (median EoS):", json.dumps(result["forward_validated"]["median"], indent=2))
    print("profile errors (PINN vs RK45 on inferred EoS):")
    for e in prof_err:
        print("  ", {k: round(v, 5) for k, v in e["vs_inferred_eos_rk45"].items()})
    print("benchmark:", result["benchmark"])
    print(f"figures + metrics.json -> {out}")


if __name__ == "__main__":
    main()
