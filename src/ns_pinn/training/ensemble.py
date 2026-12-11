"""Deep-ensemble UQ: ``K`` independently seeded PINNs -> median and 68% / 95% credible bands."""
from __future__ import annotations

import copy
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

QUANTILES = {"lo95": 2.5, "lo68": 16.0, "med": 50.0, "hi68": 84.0, "hi95": 97.5}


def _train_member(args):
    """Worker (top-level so it can be pickled). Each worker uses a single torch thread.

    ``set_precision`` is (re)applied in the worker: a spawned process starts with torch's default
    ``float32``, so without this the member would silently train in the wrong dtype.
    """
    cfg, seed, out_dir = args
    import torch  # noqa: WPS433

    from .trainer import run_training, set_precision

    cfg = copy.deepcopy(cfg)
    cfg["threads"] = 1
    torch.set_num_threads(1)
    set_precision(cfg)  # spawned workers do not inherit the parent's default dtype
    system, hist = run_training(cfg, seed=seed, out_dir=out_dir, log=lambda *_: None)
    final = {k: v[-1] for k, v in hist.items() if isinstance(v, list) and v and isinstance(v[-1], (int, float))}
    return seed, final


def train_ensemble(cfg: dict, out_dir: str | Path, seeds: list[int] | None = None, n_jobs: int | None = None,
                   log=print) -> list[Path]:
    """Train ``cfg['ensemble']['K']`` members (``member_<seed>/final.pt``); returns the checkpoint paths."""
    ecfg = cfg.get("ensemble", {})
    k = int(ecfg.get("K", 5))
    base = int(cfg.get("seed", 0))
    seeds = seeds if seeds is not None else [base + i for i in range(k)]
    n_jobs = int(n_jobs if n_jobs is not None else ecfg.get("n_jobs", 1))
    out_dir = Path(out_dir)
    jobs = [(cfg, s, out_dir / f"member_{s}") for s in seeds]
    summary = {}
    if n_jobs > 1:
        # "spawn" (rather than Windows' default "spawn" vs POSIX "fork") keeps behaviour identical
        # across platforms and avoids forking a live torch/CUDA runtime.
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=ctx) as pool:
            for seed, final in pool.map(_train_member, jobs):
                summary[seed] = final
                log(f"[ensemble] member seed={seed} done: tov={final.get('tov', float('nan')):.3e} data={final.get('data', float('nan')):.3f}")
    else:
        for job in jobs:
            seed, final = _train_member(job)
            summary[seed] = final
            log(f"[ensemble] member seed={seed} done: tov={final.get('tov', float('nan')):.3e} data={final.get('data', float('nan')):.3f}")
    (out_dir / "ensemble_summary.json").write_text(json.dumps(summary, indent=2))
    return [out_dir / f"member_{s}" / "final.pt" for s in seeds]


def band(samples: np.ndarray) -> dict[str, np.ndarray]:
    """Median and 68% / 95% credible band across axis 0 (NaN-aware)."""
    return {k: np.nanpercentile(samples, q, axis=0) for k, q in QUANTILES.items()}
