#!/usr/bin/env python
"""Train a single PINN (AdamW -> L-BFGS) from a YAML config."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from ns_pinn.training.trainer import run_training


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """``--set train.adam_steps=500 model.eos.mode=direct`` style dotted overrides (YAML-parsed values)."""
    for item in overrides or []:
        key, _, val = item.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=None, help="output directory (default: train.out_dir/seed<seed>)")
    ap.add_argument("--set", nargs="*", default=[], help="dotted config overrides, e.g. train.adam_steps=500")
    args = ap.parse_args()
    cfg = apply_overrides(yaml.safe_load(open(args.config)), args.set)
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0))
    out = Path(args.out or Path(cfg["train"]["out_dir"]) / f"seed{seed}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    run_training(cfg, seed=seed, out_dir=out)
    print(f"done -> {out / 'final.pt'}")


if __name__ == "__main__":
    main()
