#!/usr/bin/env python
"""Summarize all deliverable metrics.json tables + NICER RK45 observables, and optionally verify README.md."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from ns_pinn.evaluation.metrics import curve_summary, tabulated_from_system
from ns_pinn.models.pinn_system import PINNSystem
from ns_pinn.physics.eos_analytical import TabulatedEoS
from ns_pinn.physics.tov_solver import mass_radius_curve

ROOT = Path(__file__).resolve().parents[1]

SUPERVISED_RUNS = [
    ("pre_t3_baseline", "final.pt", "results/synthetic_polytrope/eval_baseline_3seeds/metrics.json"),
    ("polytrope_k5", "best.pt", "results/synthetic_polytrope/eval_ensemble_best/metrics.json"),
    ("polytrope_k5", "final.pt", "results/synthetic_polytrope/eval_ensemble_final/metrics.json"),
    ("t6_causal3", "best.pt", "results/synthetic_polytrope_causal3/eval_best/metrics.json"),
    ("t6_causal3", "final.pt", "results/synthetic_polytrope_causal3/eval_final/metrics.json"),
    ("t6_direct", "best.pt", "results/synthetic_polytrope_direct/eval_best/metrics.json"),
    ("t6_direct", "final.pt", "results/synthetic_polytrope_direct/eval_final/metrics.json"),
    ("piecewise_sly_k5", "best.pt", "results/synthetic_piecewise/eval_best/metrics.json"),
    ("piecewise_sly_k5", "final.pt", "results/synthetic_piecewise/eval_final/metrics.json"),
]


def load_metrics(rel_path: str) -> dict | None:
    p = ROOT / rel_path
    return json.loads(p.read_text()) if p.exists() else None


def nicer_rk45_summary(ckpt_name: str, ens_dir: str = "results/nicer/ensemble") -> dict | None:
    """Compute RK45 forward observables from ``tabulated_from_system(..., n=800)`` for NICER checkpoints."""
    root = ROOT / ens_dir
    ckpts = sorted(root.rglob(ckpt_name)) if root.is_dir() else []
    if not ckpts:
        return None
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        systems = [PINNSystem.load(c) for c in ckpts]
        a = systems[0].anchor
        eps_hi = float(np.exp(float(systems[0].eos.x_max)))
        eps_c = np.exp(np.linspace(np.log(a.eps_a * 1.2), float(systems[0].s_range[1]), 150))
        mem = []
        for s in systems:
            c = mass_radius_curve(tabulated_from_system(s, n=800), eps_c, method="RK45", rtol=1e-8)
            mem.append(curve_summary(c["mass"], c["radius_km"], c["eps_c"]))
        eps_core = np.exp(np.linspace(np.log(a.eps_a), np.log(eps_hi), 600))
        med_p = np.median(np.stack([s.eos_on_grid(eps_core)["p"] for s in systems]), axis=0)
        cx = systems[0].eos.crust_x.detach().cpu().numpy().astype(float)
        cl = systems[0].eos.crust_ln_p.detach().cpu().numpy().astype(float)
        med_tab = TabulatedEoS(np.concatenate([cx, np.log(eps_core)]), np.concatenate([cl, np.log(med_p)]))
        c_med = mass_radius_curve(med_tab, eps_c, method="RK45", rtol=1e-8)
        med_sum = curve_summary(c_med["mass"], c_med["radius_km"], c_med["eps_c"])
    finally:
        torch.set_default_dtype(old)
    mmaxs = [m["m_max"] for m in mem]
    r14s = [m["r_1.4"] for m in mem]
    return {
        "n": len(systems),
        "med_eos_M_max": float(med_sum["m_max"]),
        "med_eos_R_1.4": float(med_sum["r_1.4"]),
        "member_M_max_pct": [float(x) for x in np.percentile(mmaxs, [16, 50, 84])],
        "member_R_1.4_pct": [float(x) for x in np.percentile(r14s, [16, 50, 84])],
    }


def print_tables() -> None:
    hdr = (
        f"{'run':17s} {'ckpt':8s} {'n':>2s} "
        f"{'fv_R(M)':>8s} {'fv_dR1.4':>8s} {'fv_dMmax':>8s} {'fv_P_L2':>8s} {'fv_cs2':>8s} {'fv_cov':>7s} "
        f"{'pinn_M':>7s} {'pinn_R14':>8s} {'gap':>6s} {'cov95':>6s} {'acaus':>6s} {'spd':>7s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, ckpt, rel in SUPERVISED_RUNS:
        m = load_metrics(rel)
        if m is None:
            print(f"MISSING {rel}")
            continue
        fv = m["forward_validated"]["member_mean"]
        c = m["causality"]
        ac = sum(x["frac_acausal"] for x in c) / len(c)
        print(
            f"{name:17s} {ckpt:8s} {m['n_members']:2d} "
            f"{fv['r_of_m_rel_l2']:8.4f} {fv['delta_r_1.4_km']:8.4f} {fv['delta_m_max']:8.4f} "
            f"{fv['p_rel_l2_data_range']:8.4f} {fv['cs2_rel_l2_data_range']:8.4f} {fv['m_grid_coverage']:7.4f} "
            f"{m['pinn']['M_max_median']:7.3f} {m['pinn']['R_1.4_median_km']:8.2f} "
            f"{m['consistency_gap']['representative']['score']:6.3f} "
            f"{m['errors']['coverage95_P_data_range']:6.3f} {ac:6.3f} {m['benchmark']['speedup']:6.0f}x"
        )
        fvm = m["forward_validated"]["median"]
        print(
            f"  [median-EoS RK45] R(M)={fvm['r_of_m_rel_l2']:.4f} M_max={fvm['m_max']['inferred']:.3f} "
            f"(d={fvm['delta_m_max']:.4f}) R_1.4={fvm['r_1.4_km']['inferred']:.3f} "
            f"(d={fvm['delta_r_1.4_km']:.4f}) P={fvm['p_rel_l2_data_range']:.4f} "
            f"cs2={fvm['cs2_rel_l2_data_range']:.4f}"
        )

    print("\nNICER mock pipeline demo:")
    for ckpt, rel in [("best.pt", "results/nicer/eval_best/metrics.json"),
                       ("final.pt", "results/nicer/eval_final/metrics.json")]:
        m = load_metrics(rel)
        if m is None:
            print(f"MISSING {rel}")
            continue
        c = m["causality"]
        rk = nicer_rk45_summary(ckpt)
        print(
            f"  nicer {ckpt:8s} n={m['n_members']} PINN M_max={m['pinn']['M_max_median']:.3f} "
            f"[{m['pinn']['M_max_68'][0]:.3f}, {m['pinn']['M_max_68'][1]:.3f}] "
            f"R_1.4={m['pinn']['R_1.4_median_km']:.2f} "
            f"[{m['pinn']['R_1.4_68_km'][0]:.2f}, {m['pinn']['R_1.4_68_km'][1]:.2f}] "
            f"gap={m['consistency_gap']['representative']['score']:.3f} "
            f"acausal={sum(x['frac_acausal'] for x in c)/len(c):.3f} "
            f"cs2=[{min(x['cs2_min'] for x in c):.4f}, {max(x['cs2_max'] for x in c):.3f}] "
            f"speedup={m['benchmark']['speedup']:.0f}x"
        )
        if rk:
            print(
                f"    RK45 median-EoS M_max={rk['med_eos_M_max']:.4f} R_1.4={rk['med_eos_R_1.4']:.4f} | "
                f"member M_max={rk['member_M_max_pct'][1]:.4f} [{rk['member_M_max_pct'][0]:.4f}, {rk['member_M_max_pct'][2]:.4f}]"
            )


def _parse_num_tokens(cell: str) -> list[tuple[float, int]]:
    """Extract ``(value, decimal_places)`` pairs from a markdown table cell."""
    out = []
    for m in re.finditer(r"-?\d+(?:\.\d+)?", cell):
        s = m.group(0)
        dec = len(s.split(".")[1]) if "." in s else 0
        out.append((float(s), dec))
    return out


def _check_close(label: str, shown: float, dec: int, truth: float, errors: list[str]) -> None:
    tol = 0.55 * (10.0 ** (-dec)) + 1e-12
    if abs(shown - truth) > tol:
        errors.append(f"{label}: README has {shown:.{dec}f} (tol {tol:.2g}), metrics.json has {truth}")


def verify_readme(readme_path: Path = ROOT / "README.md") -> list[str]:
    """Parse every result table in ``README.md`` and cross-check every numeric cell against ``metrics.json``."""
    text = readme_path.read_text(encoding="utf-8")
    rows_by_tag: dict[str, list[str]] = {}
    for line in text.splitlines():
        if not line.startswith("|") or line.startswith("|---"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not cells:
            continue
        first = cells[0]
        for tag in (
            "eval_baseline_3seeds",
            "eval_ensemble_best",
            "eval_ensemble_final",
            "synthetic_polytrope_causal3/eval_best",
            "synthetic_polytrope_causal3/eval_final",
            "synthetic_polytrope_direct/eval_best",
            "synthetic_polytrope_direct/eval_final",
            "synthetic_piecewise/eval_best",
            "synthetic_piecewise/eval_final",
            "nicer/eval_best",
            "nicer/eval_final",
        ):
            if tag in first:
                rows_by_tag[tag] = cells

    errors: list[str] = []

    def expect_row(tag: str, json_rel: str) -> tuple[list[str], dict]:
        m = load_metrics(json_rel)
        if m is None:
            errors.append(f"Missing metrics file: {json_rel}")
            return [], {}
        if tag not in rows_by_tag:
            errors.append(f"Missing README table row for: {tag}")
            return [], m
        return rows_by_tag[tag], m

    # 1. Stage 1 polytrope table
    for tag, rel, ckpt_exp, seeds_exp in [
        ("eval_baseline_3seeds", "results/synthetic_polytrope/eval_baseline_3seeds/metrics.json", "final.pt", (3, 0, 2)),
        ("eval_ensemble_best", "results/synthetic_polytrope/eval_ensemble_best/metrics.json", "best.pt", (5, 0, 4)),
        ("eval_ensemble_final", "results/synthetic_polytrope/eval_ensemble_final/metrics.json", "final.pt", (5, 0, 4)),
    ]:
        cells, m = expect_row(tag, rel)
        if not cells:
            continue
        if ckpt_exp not in cells[1]:
            errors.append(f"{tag}: expected ckpt {ckpt_exp}, got {cells[1]}")
        fv = m["forward_validated"]["member_mean"]
        c = m["causality"]
        ac = sum(x["frac_acausal"] for x in c) / len(c)
        expected = [
            (2, [seeds_exp[0], seeds_exp[1], seeds_exp[2]]),
            (3, [fv["r_of_m_rel_l2"]]),
            (4, [fv["delta_r_1.4_km"]]),
            (5, [fv["delta_m_max"]]),
            (6, [fv["p_rel_l2_data_range"]]),
            (7, [fv["cs2_rel_l2_data_range"]]),
            (8, [fv["m_grid_coverage"]]),
            (9, [m["pinn"]["M_max_median"]]),
            (10, [m["pinn"]["R_1.4_median_km"]]),
            (11, [m["consistency_gap"]["representative"]["score"]]),
            (12, [m["errors"]["coverage95_P_data_range"]]),
            (13, [ac]),
            (14, [m["benchmark"]["speedup"]]),
        ]
        for idx, vals in expected:
            toks = _parse_num_tokens(cells[idx])
            if len(toks) != len(vals):
                errors.append(f"{tag} col {idx}: expected {len(vals)} numbers, got {cells[idx]!r}")
                continue
            for (sv, dec), tv in zip(toks, vals):
                _check_close(f"{tag}[{idx}]", sv, dec, tv, errors)

    # 2. T6 causal vs direct table
    for tag, rel, ckpt_exp in [
        ("synthetic_polytrope_causal3/eval_best", "results/synthetic_polytrope_causal3/eval_best/metrics.json", "best.pt"),
        ("synthetic_polytrope_causal3/eval_final", "results/synthetic_polytrope_causal3/eval_final/metrics.json", "final.pt"),
        ("synthetic_polytrope_direct/eval_best", "results/synthetic_polytrope_direct/eval_best/metrics.json", "best.pt"),
        ("synthetic_polytrope_direct/eval_final", "results/synthetic_polytrope_direct/eval_final/metrics.json", "final.pt"),
    ]:
        cells, m = expect_row(tag, rel)
        if not cells:
            continue
        if ckpt_exp not in cells[1]:
            errors.append(f"{tag}: expected ckpt {ckpt_exp}, got {cells[1]}")
        fv = m["forward_validated"]["member_mean"]
        c = m["causality"]
        expected = [
            (2, [m["n_members"]]),
            (3, [fv["r_of_m_rel_l2"]]),
            (4, [fv["delta_r_1.4_km"]]),
            (5, [fv["delta_m_max"]]),
            (6, [fv["p_rel_l2_data_range"]]),
            (7, [fv["cs2_rel_l2_data_range"]]),
            (8, [fv["m_grid_coverage"]]),
            (9, [m["consistency_gap"]["representative"]["score"]]),
            (10, [m["errors"]["coverage95_P_data_range"]]),
            (11, [sum(x["frac_acausal"] for x in c) / len(c)]),
            (12, [sum(x["frac_unstable"] for x in c) / len(c)]),
            (14, [min(x["cs2_min"] for x in c)]),
            (15, [max(x["cs2_max"] for x in c)]),
            (16, [m["benchmark"]["speedup"]]),
        ]
        for idx, vals in expected:
            toks = _parse_num_tokens(cells[idx])
            if len(toks) != len(vals):
                errors.append(f"{tag} col {idx}: expected {len(vals)} numbers, got {cells[idx]!r}")
                continue
            for (sv, dec), tv in zip(toks, vals):
                _check_close(f"{tag}[{idx}]", sv, dec, tv, errors)
        mono_truth = str(all(x["p_monotone"] for x in c))
        if mono_truth not in cells[13]:
            errors.append(f"{tag}[13]: expected {mono_truth}, got {cells[13]}")

    # 3. T7 Piecewise SLy table
    for tag, rel, ckpt_exp in [
        ("synthetic_piecewise/eval_best", "results/synthetic_piecewise/eval_best/metrics.json", "best.pt"),
        ("synthetic_piecewise/eval_final", "results/synthetic_piecewise/eval_final/metrics.json", "final.pt"),
    ]:
        cells, m = expect_row(tag, rel)
        if not cells:
            continue
        if ckpt_exp not in cells[1]:
            errors.append(f"{tag}: expected ckpt {ckpt_exp}, got {cells[1]}")
        fv = m["forward_validated"]["member_mean"]
        c = m["causality"]
        expected = [
            (2, [m["n_members"]]),
            (3, [fv["r_of_m_rel_l2"]]),
            (4, [fv["delta_r_1.4_km"]]),
            (5, [fv["delta_m_max"]]),
            (6, [fv["p_rel_l2_data_range"]]),
            (7, [fv["cs2_rel_l2_data_range"]]),
            (8, [fv["m_grid_coverage"]]),
            (9, [m["pinn"]["M_max_median"], m["pinn"]["M_max_68"][0], m["pinn"]["M_max_68"][1]]),
            (10, [m["pinn"]["R_1.4_median_km"], m["pinn"]["R_1.4_68_km"][0], m["pinn"]["R_1.4_68_km"][1]]),
            (11, [m["consistency_gap"]["representative"]["score"]]),
            (12, [m["errors"]["coverage95_P_data_range"]]),
            (13, [sum(x["frac_acausal"] for x in c) / len(c)]),
            (15, [m["benchmark"]["speedup"]]),
        ]
        for idx, vals in expected:
            toks = _parse_num_tokens(cells[idx])
            if len(toks) != len(vals):
                errors.append(f"{tag} col {idx}: expected {len(vals)} numbers, got {cells[idx]!r}")
                continue
            for (sv, dec), tv in zip(toks, vals):
                _check_close(f"{tag}[{idx}]", sv, dec, tv, errors)
        mono_truth = str(all(x["p_monotone"] for x in c))
        if mono_truth not in cells[14]:
            errors.append(f"{tag}[14]: expected {mono_truth}, got {cells[14]}")

    # 4. T7 Mock NICER table
    for tag, rel, ckpt_exp in [
        ("nicer/eval_best", "results/nicer/eval_best/metrics.json", "best.pt"),
        ("nicer/eval_final", "results/nicer/eval_final/metrics.json", "final.pt"),
    ]:
        cells, m = expect_row(tag, rel)
        if not cells:
            continue
        if ckpt_exp not in cells[1]:
            errors.append(f"{tag}: expected ckpt {ckpt_exp}, got {cells[1]}")
        if "truth" in m or "errors" in m:
            errors.append(f"{tag}: NICER metrics.json must not contain truth or errors")
        rk = nicer_rk45_summary(ckpt_exp)
        if rk is None:
            errors.append(f"{tag}: could not compute RK45 NICER summary")
            continue
        c = m["causality"]
        expected = [
            (2, [m["n_members"]]),
            (3, [m["pinn"]["M_max_median"], m["pinn"]["M_max_68"][0], m["pinn"]["M_max_68"][1]]),
            (4, [m["pinn"]["R_1.4_median_km"], m["pinn"]["R_1.4_68_km"][0], m["pinn"]["R_1.4_68_km"][1]]),
            (5, [rk["med_eos_M_max"]]),
            (6, [rk["med_eos_R_1.4"]]),
            (7, [rk["member_M_max_pct"][1], rk["member_M_max_pct"][0], rk["member_M_max_pct"][2]]),
            (8, [m["consistency_gap"]["representative"]["score"]]),
            (9, [sum(x["frac_acausal"] for x in c) / len(c)]),
            (10, [sum(x["frac_unstable"] for x in c) / len(c)]),
            (12, [min(x["cs2_min"] for x in c), max(x["cs2_max"] for x in c)]),
            (13, [m["benchmark"]["speedup"]]),
        ]
        for idx, vals in expected:
            toks = _parse_num_tokens(cells[idx])
            if len(toks) != len(vals):
                errors.append(f"{tag} col {idx}: expected {len(vals)} numbers, got {cells[idx]!r}")
                continue
            for (sv, dec), tv in zip(toks, vals):
                _check_close(f"{tag}[{idx}]", sv, dec, tv, errors)
        mono_truth = str(all(x["p_monotone"] for x in c))
        if mono_truth not in cells[11]:
            errors.append(f"{tag}[11]: expected {mono_truth}, got {cells[11]}")

    # 5. Prose checks for median-EoS RK45 bullets & key truth constants
    poly_best = load_metrics("results/synthetic_polytrope/eval_ensemble_best/metrics.json")
    poly_final = load_metrics("results/synthetic_polytrope/eval_ensemble_final/metrics.json")
    sly_best = load_metrics("results/synthetic_piecewise/eval_best/metrics.json")
    sly_final = load_metrics("results/synthetic_piecewise/eval_final/metrics.json")
    for label, val, dec in [
        ("polytrope truth M_max", poly_best["truth"]["m_max"], 3),
        ("polytrope truth R_1.4", poly_best["truth"]["r_1.4"], 3),
        ("polytrope best median M_max", poly_best["forward_validated"]["median"]["m_max"]["inferred"], 3),
        ("polytrope final median R_1.4", poly_final["forward_validated"]["median"]["r_1.4_km"]["inferred"], 3),
        ("SLy truth M_max", sly_best["truth"]["m_max"], 3),
        ("SLy truth R_1.4", sly_best["truth"]["r_1.4"], 3),
        ("SLy best median M_max", sly_best["forward_validated"]["median"]["m_max"]["inferred"], 3),
        ("SLy final median M_max", sly_final["forward_validated"]["median"]["m_max"]["inferred"], 3),
    ]:
        needle = f"{val:.{dec}f}"
        if needle not in text:
            errors.append(f"Prose missing {label} = {needle}")

    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-readme", action="store_true", help="verify README.md numbers against metrics.json")
    args = ap.parse_args()
    print_tables()
    if args.verify_readme:
        errs = verify_readme()
        if errs:
            print("\nREADME VERIFICATION FAILED:")
            for e in errs:
                print("  -", e)
            raise SystemExit(1)
        print("\nREADME verification PASSED: all table cells and key prose numbers match metrics.json.")


if __name__ == "__main__":
    main()
