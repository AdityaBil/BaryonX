"""Print the T6 causal-vs-direct comparison table from the evaluation metrics.json files."""
from __future__ import annotations

import json
from pathlib import Path

RUNS = {
    ("causal", "best.pt"): "results/synthetic_polytrope_causal3/eval_best/metrics.json",
    ("causal", "final.pt"): "results/synthetic_polytrope_causal3/eval_final/metrics.json",
    ("direct", "best.pt"): "results/synthetic_polytrope_direct/eval_best/metrics.json",
    ("direct", "final.pt"): "results/synthetic_polytrope_direct/eval_final/metrics.json",
}
KEYS = ("r_of_m_rel_l2", "delta_r_1.4_km", "delta_m_max", "p_rel_l2_data_range", "cs2_rel_l2_data_range",
        "m_grid_coverage")


def summarise(path: Path) -> dict:
    m = json.loads(path.read_text())
    fv = m["forward_validated"]
    c = [x for x in m["causality"]]
    row = {k: fv["member_mean"][k] for k in KEYS}
    row["gap"] = m["consistency_gap"]["representative"]["score"]
    row["cov95"] = m["errors"]["coverage95_P_data_range"]
    row["frac_acausal"] = sum(x["frac_acausal"] for x in c) / len(c)
    row["frac_unstable"] = sum(x["frac_unstable"] for x in c) / len(c)
    row["p_monotone"] = all(x["p_monotone"] for x in c)
    row["cs2_min"] = min(x["cs2_min"] for x in c)
    row["cs2_max"] = max(x["cs2_max"] for x in c)
    row["per_seed_causality"] = c
    row["fv_median"] = {k: fv["median"][k] for k in KEYS}
    row["pinn"] = m["pinn"]
    row["truth"] = m["truth"]
    row["n_members"] = m["n_members"]
    return row


def main() -> None:
    rows = {}
    for key, path in RUNS.items():
        p = Path(path)
        if not p.exists():
            print(f"MISSING {path}")
            continue
        rows[key] = summarise(p)

    hdr = f"{'mode':7s} {'ckpt':9s} {'n':>2s} " + " ".join(f"{k[:12]:>12s}" for k in KEYS) + \
        f" {'gap_rep':>8s} {'cov95':>6s} {'acausal':>7s} {'unstable':>8s} {'mono':>5s} {'cs2_min':>8s} {'cs2_max':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for (mode, ck), r in rows.items():
        print(f"{mode:7s} {ck:9s} {r['n_members']:2d} " + " ".join(f"{r[k]:12.4f}" for k in KEYS) +
              f" {r['gap']:8.3f} {r['cov95']:6.3f} {r['frac_acausal']:7.3f} {r['frac_unstable']:8.3f} "
              f"{str(r['p_monotone']):>5s} {r['cs2_min']:8.3f} {r['cs2_max']:8.3f}")
    print()
    for (mode, ck), r in rows.items():
        print(f"[{mode} {ck}] per-seed causality: " + json.dumps(
            [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()} for x in r["per_seed_causality"]]))
        print(f"[{mode} {ck}] median-EoS forward validation: " +
              json.dumps({k: round(v, 5) for k, v in r["fv_median"].items()}))
        print(f"[{mode} {ck}] PINN M_max={r['pinn']['M_max_median']:.3f} R_1.4={r['pinn']['R_1.4_median_km']:.2f} "
              f"| truth M_max={r['truth']['m_max']:.3f} R_1.4={r['truth']['r_1.4']:.2f}")


if __name__ == "__main__":
    main()
