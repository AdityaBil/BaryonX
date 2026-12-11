"""Print the T7 piecewise-SLy and NICER-mock ensemble tables from metrics.json."""
from __future__ import annotations

import json
from pathlib import Path

RUNS = [
    ("piecewise", "results/synthetic_piecewise/eval_best/metrics.json"),
    ("piecewise", "results/synthetic_piecewise/eval_final/metrics.json"),
    ("nicer", "results/nicer/eval_best/metrics.json"),
    ("nicer", "results/nicer/eval_final/metrics.json"),
]


def summarise(m: dict) -> dict:
    c = m["causality"]
    row = {
        "n": m["n_members"],
        "M_max": m["pinn"]["M_max_median"],
        "M_lo": m["pinn"]["M_max_68"][0],
        "M_hi": m["pinn"]["M_max_68"][1],
        "R14": m["pinn"]["R_1.4_median_km"],
        "R_lo": m["pinn"]["R_1.4_68_km"][0],
        "R_hi": m["pinn"]["R_1.4_68_km"][1],
        "gap": m["consistency_gap"]["representative"]["score"],
        "gap_M": m["consistency_gap"]["representative"]["max_rel_M"],
        "gap_R": m["consistency_gap"]["representative"]["max_rel_R"],
        "gap_P": m["consistency_gap"]["representative"]["max_rel_l2_P"],
        "cs2_min": min(x["cs2_min"] for x in c),
        "cs2_max": max(x["cs2_max"] for x in c),
        "acausal": sum(x["frac_acausal"] for x in c) / len(c),
        "unstable": sum(x["frac_unstable"] for x in c) / len(c),
        "mono": all(x["p_monotone"] for x in c),
        "speedup": m["benchmark"]["speedup"],
        "n_stars": m["benchmark"]["n_stars"],
        "truth": m.get("truth"),
        "errors": m.get("errors"),
        "fv": m.get("forward_validated", {}).get("member_mean"),
        "per_seed": c,
    }
    return row


def main() -> None:
    rows = {}
    for name, path in RUNS:
        p = Path(path)
        if not p.exists():
            print(f"MISSING {path}")
            continue
        rows[(name, p.parts[2])] = summarise(json.loads(p.read_text()))

    hdr = (f"{'run':10s} {'ckpt':10s} {'n':>2s} {'M_max':>7s} {'R_1.4':>7s} {'gap':>6s} "
           f"{'gap_M':>6s} {'gap_R':>6s} {'gap_P':>6s} {'cs2_min':>7s} {'cs2_max':>7s} "
           f"{'acausal':>7s} {'unstable':>8s} {'mono':>5s} {'speedup':>8s}")
    print(hdr)
    print("-" * len(hdr))
    for (name, ev), r in rows.items():
        print(f"{name:10s} {ev:10s} {r['n']:2d} {r['M_max']:7.3f} {r['R14']:7.2f} {r['gap']:6.3f} "
              f"{r['gap_M']:6.3f} {r['gap_R']:6.3f} {r['gap_P']:6.3f} {r['cs2_min']:7.4f} {r['cs2_max']:7.3f} "
              f"{r['acausal']:7.3f} {r['unstable']:8.3f} {str(r['mono']):>5s} {r['speedup']:8.0f}x")
    print()
    for (name, ev), r in rows.items():
        print(f"[{name} {ev}] M_max={r['M_max']:.3f} [{r['M_lo']:.3f},{r['M_hi']:.3f}] "
              f"R_1.4={r['R14']:.2f} [{r['R_lo']:.2f},{r['R_hi']:.2f}] km | n_stars(bench)={r['n_stars']}")
        print(f"[{name} {ev}] per-seed causality: " + json.dumps(
            [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()} for x in r["per_seed"]]))
        if r["truth"]:
            print(f"[{name} {ev}] truth: " + json.dumps({k: round(v, 3) for k, v in r["truth"].items()}))
        if r["errors"]:
            e = r["errors"]
            print(f"[{name} {ev}] errors: rel_l2_R_of_M={e['rel_l2_R_of_M']:.4f} "
                  f"abs_err_M_max={e['abs_err_M_max']:.4f} abs_err_R_1.4={e['abs_err_R_1.4_km']:.4f} km "
                  f"cov95={e['coverage95_P_data_range']:.3f} | full_core "
                  f"P={e['full_core']['rel_l2_P']:.4f} cs2={e['full_core']['rel_l2_cs2']:.4f} | data_constrained "
                  f"P={e['data_constrained']['rel_l2_P']:.4f} cs2={e['data_constrained']['rel_l2_cs2']:.4f}")
        if r["fv"]:
            print(f"[{name} {ev}] median-EoS forward validation: " +
                  json.dumps({k: round(v, 5) for k, v in r["fv"].items()}))


if __name__ == "__main__":
    main()
