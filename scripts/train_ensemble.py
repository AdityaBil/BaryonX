#!/usr/bin/env python
"""Train a K-member deep ensemble (different seeds -> different inits and collocation draws)."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from ns_pinn.training.ensemble import train_ensemble
from ns_pinn.training.trainer import load_likelihood, set_precision

try:  # allow running as `python scripts/train_ensemble.py` without installing scripts/ as a package
    from train import apply_overrides  # type: ignore
except ImportError:  # pragma: no cover
    from scripts.train import apply_overrides  # type: ignore


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--k", type=int, default=None, help="number of members (default: ensemble.K)")
    ap.add_argument("--jobs", type=int, default=None, help="parallel workers (default: ensemble.n_jobs)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = apply_overrides(yaml.safe_load(open(args.config)), args.set)
    if args.k:
        cfg.setdefault("ensemble", {})["K"] = args.k
    out = Path(args.out or Path(cfg["train"]["out_dir"]) / "ensemble")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    set_precision(cfg)
    load_likelihood(cfg)  # materialise the dataset once, before workers start (avoids a write race)
    paths = train_ensemble(cfg, out, n_jobs=args.jobs)
    print("members:")
    for p in paths:
        print("  ", p)


if __name__ == "__main__":
    main()
