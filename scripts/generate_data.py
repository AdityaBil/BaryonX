#!/usr/bin/env python
"""Generate the synthetic (M, R) dataset (and/or the NICER mock posterior file) named in a config."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from ns_pinn.data.generator import generate_dataset
from ns_pinn.data.nicer_loader import write_mock_posteriors
from ns_pinn.physics.eos_analytical import build_truth


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None, help="override output path (.npz)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    dcfg = cfg["data"]
    if dcfg["kind"] == "nicer":
        path = write_mock_posteriors(cfg.get("nicer", {}).get("mock_path", "data/nicer_mock_posteriors.npz"))
        print(f"wrote mock NICER posteriors -> {path}")
        return
    truth = build_truth(**cfg["truth"])
    ds = generate_dataset(
        truth, n_stars=dcfg.get("n_stars", 25), mass_range=tuple(dcfg.get("mass_range", (1.0, 2.0))),
        sigma_m=dcfg.get("sigma_m", (0.05, 0.12)), sigma_r_km=dcfg.get("sigma_r_km", (0.3, 0.8)),
        corr=dcfg.get("corr", (-0.3, 0.5)), seed=dcfg.get("seed", 0))
    out = Path(args.out or dcfg["path"])
    ds.save(out)
    print(f"wrote {ds.n} stars -> {out}")
    print(f"  M range  [{ds.mass_true.min():.2f}, {ds.mass_true.max():.2f}] Msun")
    print(f"  R range  [{ds.radius_true_km.min():.2f}, {ds.radius_true_km.max():.2f}] km")


if __name__ == "__main__":
    main()
