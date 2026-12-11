"""Two-phase trainer: AdamW (+ cosine annealing, grad clipping, loss balancing, RAR) -> L-BFGS (strong Wolfe)."""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ..data.generator import SyntheticDataset, SyntheticMRLikelihood, generate_dataset
from ..data.nicer_loader import load_nicer_likelihood
from ..evaluation.metrics import consistency_gap
from ..models.pinn_system import PINNSystem
from ..physics.eos_analytical import build_truth
from .losses import CompositeLoss, TERM_KEYS
from .sampling import CollocationSampler, RARBuffer


def set_precision(cfg: dict) -> None:
    """Set default dtype (``float64`` by default: the pressure spans ~15 decades) and thread count."""
    torch.set_default_dtype(torch.float32 if cfg.get("dtype", "float64") == "float32" else torch.float64)
    if cfg.get("threads"):
        torch.set_num_threads(int(cfg["threads"]))


def load_dataset(cfg: dict) -> SyntheticDataset:
    """Load (or generate, if missing) the synthetic dataset named by ``cfg['data']['path']``."""
    dcfg = cfg["data"]
    path = Path(dcfg["path"])
    if path.exists():
        return SyntheticDataset.load(path)
    truth = build_truth(**cfg["truth"])
    ds = generate_dataset(
        truth, n_stars=dcfg.get("n_stars", 25), mass_range=tuple(dcfg.get("mass_range", (1.0, 2.0))),
        sigma_m=dcfg.get("sigma_m", (0.05, 0.12)), sigma_r_km=dcfg.get("sigma_r_km", (0.3, 0.8)),
        corr=dcfg.get("corr", (-0.3, 0.5)), seed=dcfg.get("seed", 0))
    ds.save(path)
    return ds


def load_likelihood(cfg: dict):
    """Build the data likelihood selected by ``cfg['data']['kind']`` (``'synthetic'`` | ``'nicer'``)."""
    kind = cfg["data"]["kind"]
    if kind == "synthetic":
        return SyntheticMRLikelihood(load_dataset(cfg))
    if kind == "nicer":
        ncfg = cfg.get("nicer", {})
        lik, _, mock = load_nicer_likelihood(
            pulsars=ncfg.get("pulsars"), samples=ncfg.get("samples"), kind=ncfg.get("density", "kde"),
            mock_path=ncfg.get("mock_path", "data/nicer_mock_posteriors.npz"), seed=cfg.get("seed", 0))
        lik.used_mock = mock
        return lik
    raise ValueError(f"unknown data kind {kind!r}")


class Trainer:
    def __init__(self, system: PINNSystem, loss: CompositeLoss, cfg: dict, seed: int = 0,
                 out_dir: str | Path | None = None, log=print):
        self.system, self.loss, self.cfg, self.seed, self.log = system, loss, cfg, seed, log
        self.out_dir = Path(out_dir) if out_dir else None
        scfg, self.tcfg = cfg.get("sampling", {}), cfg.get("train", {})
        s0, s1 = system.s_range
        self.sampler = CollocationSampler(
            s0, s1, r_min=scfg.get("r_min", 1e-3), r_max=scfg.get("r_max", 0.9999), kappa=scfg.get("kappa", 1.8),
            method=scfg.get("method", "sobol"), seed=seed)
        self.n_coll = int(scfg.get("n_collocation", 4096))
        self.rcfg = scfg.get("rar", {})
        self.rar = RARBuffer(self.rcfg.get("max_extra", 2048))
        self.params = [p for p in system.parameters() if p.requires_grad]
        self.history: dict[str, list] = {}
        self.val_every = int(self.tcfg.get("val_every", 500))
        self.val_n = int(self.tcfg.get("val_n", 8))
        self.best_gap = float("inf")
        self.val_eps_range = (
            max(float(system.anchor.eps_a) * 3.0, float(math.exp(s0)) * 3.0, 2.0),
            float(math.exp(s1)) * 0.9,
        )

    # ----------------------------------------------------------------------------------------
    def _log_row(self, step: int, phase: str, terms: dict, total: float, lr: float) -> None:
        row = {"step": step, "phase": phase, "total": float(total.detach()) if isinstance(total, torch.Tensor) else float(total), "lr": float(lr)}
        for k, v in terms.items():
            row[k] = float(v.detach()) if isinstance(v, torch.Tensor) else float(v)
        for k, v in self.loss.weights().items():
            row[f"w_{k}"] = float(v)
        for k, v in row.items():
            self.history.setdefault(k, []).append(v)

    def _save(self, name: str) -> None:
        if self.out_dir:
            self.system.save(self.out_dir / name, extra={"seed": self.seed})

    def _validate_and_checkpoint(self, step: int, phase: str) -> dict[str, float]:
        self.system.eval()
        gap = consistency_gap(self.system, self.val_eps_range, n=self.val_n)
        self.system.train()
        row = {
            "val_step": step,
            "val_phase": phase,
            "val_score": gap["score"],
            "val_mean_rel_M": gap["mean_rel_M"],
            "val_max_rel_M": gap["max_rel_M"],
            "val_mean_rel_R": gap["mean_rel_R"],
            "val_max_rel_R": gap["max_rel_R"],
            "val_mean_rel_l2_P": gap["mean_rel_l2_P"],
            "val_max_rel_l2_P": gap["max_rel_l2_P"],
            "val_n_valid": gap["n_valid"],
        }
        for k, v in row.items():
            self.history.setdefault(k, []).append(v)
        if np.isfinite(gap["score"]) and gap["score"] < self.best_gap:
            self.best_gap = gap["score"]
            self._save("best.pt")
        self.log(
            f"[val {phase} step={step}] gap_M={gap['mean_rel_M']:.3e} gap_R={gap['mean_rel_R']:.3e} "
            f"gap_P={gap['mean_rel_l2_P']:.3e} score={gap['score']:.3e}"
        )
        return gap

    # ----------------------------------------------------------------------------------------
    def _draw(self, draw: int):
        r, s = self.sampler.sample(self.n_coll, draw=draw)
        return self.rar.extend(r, s)

    def fit(self) -> dict[str, list]:
        """warm-up (structure net only, frozen EoS, physics only) -> joint/block AdamW -> L-BFGS."""
        t0 = time.time()
        self.step_counter = 0
        self._warmup()
        self._adam(t0)
        tc = self.tcfg
        lbfgs_iters = int(tc.get("lbfgs_iters", 600))
        if lbfgs_iters > 0 and str(tc.get("lbfgs_mode", "joint")) == "structure":
            sp = list(self.system.structure.parameters())
            for p in self.system.eos.parameters():
                p.requires_grad_(False)
            static_targets = self.loss.make_static_targets(self.system) if self.loss.curve_solver == "tov_torch" else None
            r, s = self._draw(draw=999_999)
            self.loss.tov_scale = float(tc.get("lbfgs_tov_scale", 10.0))
            self._lbfgs(
                lbfgs_iters, label="lbfgs", params=sp, r=r, s=s,
                objective=lambda t: self.loss.weights()["tov"] * t["tov"] + self.loss.weights()["bc"] * t["bc"] + self.loss.weights()["distill"] * t["distill"],
                phase="lbfgs", need_curve=False, static_targets=static_targets,
            )
            for p in self.system.eos.parameters():
                p.requires_grad_(True)
        else:
            self._lbfgs(lbfgs_iters, label="lbfgs")
        self._save("final.pt")
        self.history["wall_time_s"] = [time.time() - t0]
        if self.out_dir:
            (self.out_dir / "history.json").write_text(json.dumps(self.history))
        return self.history

    # ----------------------------------------------------------------------------------------
    def _warmup(self) -> None:
        """Teach ``TOVStructureNet`` to solve the TOV system for the *initial* EoS (EoSNet frozen, no data).

        Without this the data term drags the structure net away from the ODE solution in the first few hundred
        steps and the TOV residual never recovers.
        """
        tc = self.tcfg
        n_adam, n_lb = int(tc.get("warmup_steps", 1500)), int(tc.get("warmup_lbfgs", 600))
        if n_adam + n_lb <= 0:
            return
        sp = list(self.system.structure.parameters())
        for p in self.system.eos.parameters():
            p.requires_grad_(False)
        static_targets = self.loss.make_static_targets(self.system) if self.loss.curve_solver == "tov_torch" else None
        w_dist = float(self.loss.base_w.get("distill", 1.0))
        opt = torch.optim.AdamW(sp, lr=float(tc.get("lr", 2e-3)), weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_adam, 1), eta_min=float(tc.get("lr_min", 1e-5)))
        self.system.train()
        r = s = None
        resample = int(self.cfg.get("sampling", {}).get("resample_every", 10))
        for step in range(1, n_adam + 1):
            if r is None or step % resample == 1:
                r, s = self._draw(draw=500_000 + step)
            terms = self.loss.terms(self.system, r, s, need_curve=False, static_targets=static_targets)
            total = terms["tov"] + terms["bc"] + w_dist * terms["distill"]
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(sp, float(tc.get("grad_clip", 1.0)))
            opt.step()
            sched.step()
            self.step_counter += 1
            if step % int(tc.get("log_every", 100)) == 0:
                self._log_row(self.step_counter, "warmup", terms, float(total.detach()), sched.get_last_lr()[0])
                self.log(f"[warmup {step:5d}/{n_adam}] tov={float(terms['tov'].detach()):.3e} distill={float(terms['distill'].detach()):.3e}")
        if n_lb > 0:
            r, s = self._draw(draw=800_000)
            self._lbfgs(n_lb, label="warmup-lbfgs", params=sp, r=r, s=s,
                        objective=lambda t: t["tov"] + t["bc"] + w_dist * t["distill"],
                        phase="warmup", need_curve=False, static_targets=static_targets)
        for p in self.system.eos.parameters():
            p.requires_grad_(True)

    # ----------------------------------------------------------------------------------------
    def _adam(self, t0: float) -> None:
        tc = self.tcfg
        steps = int(tc.get("adam_steps", 2000))
        if steps <= 0:
            return
        eos_scale = float(tc.get("eos_lr_scale", 0.3))
        lr = float(tc.get("lr", 2e-3))
        wd = float(tc.get("weight_decay", 1e-6))
        lr_min = float(tc.get("lr_min", 1e-5))
        sp = list(self.system.structure.parameters())
        ep = list(self.system.eos.parameters())
        clip = float(tc.get("grad_clip", 1.0))
        log_every = int(tc.get("log_every", 100))
        resample_every = int(self.cfg.get("sampling", {}).get("resample_every", 10))
        block_coord = bool(tc.get("block_coord", False))
        b_eos = int(tc.get("block_eos_steps", 50))
        b_str = int(tc.get("block_struct_steps", 100))
        b_cycle = max(1, b_eos + b_str)
        b_eos_tov = bool(tc.get("block_eos_tov", False))
        if block_coord:
            n_eos_tot = sum(1 for st in range(1, steps + 1) if ((st - 1) % b_cycle) < b_eos)
            n_str_tot = max(1, steps - n_eos_tot)
            opt_eos = torch.optim.AdamW(ep, lr=lr * eos_scale, weight_decay=wd)
            sched_eos = torch.optim.lr_scheduler.CosineAnnealingLR(opt_eos, T_max=max(1, n_eos_tot), eta_min=lr_min)
            opt_str = torch.optim.AdamW(sp, lr=lr, weight_decay=wd)
            sched_str = torch.optim.lr_scheduler.CosineAnnealingLR(opt_str, T_max=n_str_tot, eta_min=lr_min)
            opt = sched = None
        else:
            groups = [{"params": sp, "lr": lr}, {"params": ep, "lr": lr * eos_scale}]
            opt = torch.optim.AdamW(groups, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_min)
            opt_eos = sched_eos = opt_str = sched_str = None
        static_targets = None
        prev_block = None

        good = copy.deepcopy(self.system.state_dict())
        n_bad = 0
        r = s = None
        self.system.train()
        for step in range(1, steps + 1):
            if r is None or step % resample_every == 1 or resample_every == 1:
                r, s = self._draw(draw=step)
            if self.rcfg.get("enabled", False) and step % int(self.rcfg.get("every", 250)) == 0 and step > int(self.rcfg.get("start", 500)):
                self.rar.refine(self.system, self.sampler, int(self.rcfg.get("n_candidates", 16384)),
                                int(self.rcfg.get("n_add", 256)), draw=step)
            if block_coord:
                in_eos = ((step - 1) % b_cycle) < b_eos
                if in_eos:
                    if prev_block != "eos":
                        for p in ep:
                            p.requires_grad_(True)
                        for p in sp:
                            p.requires_grad_(False)
                        prev_block = "eos"
                    terms = self.loss.terms(self.system, r, s, need_curve=True, compute_tov=b_eos_tov)
                    w = self.loss.weights()
                    total = w["data"] * terms["data"] + w["crust"] * terms["crust"] + w["phys"] * terms["phys"]
                    if b_eos_tov:
                        total = total + w["tov"] * terms["tov"]
                    active_params, active_opt, active_sched = ep, opt_eos, sched_eos
                else:
                    if prev_block != "struct":
                        for p in ep:
                            p.requires_grad_(False)
                        for p in sp:
                            p.requires_grad_(True)
                        static_targets = self.loss.make_static_targets(self.system) if self.loss.curve_solver == "tov_torch" else None
                        prev_block = "struct"
                    terms = self.loss.terms(self.system, r, s, need_curve=False, compute_tov=True, static_targets=static_targets)
                    w = self.loss.weights()
                    total = w["tov"] * terms["tov"] + w["bc"] * terms["bc"] + w["distill"] * terms["distill"]
                    active_params, active_opt, active_sched = sp, opt_str, sched_str
            else:
                terms = self.loss.terms(self.system, r, s)
                self.loss.maybe_balance(step, terms, self.params)
                total = self.loss.total(terms)
                active_params, active_opt, active_sched = self.params, opt, sched

            if not torch.isfinite(total):
                n_bad += 1
                self.system.load_state_dict(good)
                for g in active_opt.param_groups:
                    g["lr"] *= 0.5
                self.log(f"[warn] non-finite loss at step {step}; restored last good state (lr halved)")
                if n_bad > 20:
                    raise FloatingPointError("training diverged repeatedly")
                continue
            active_opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(active_params, clip)
            active_opt.step()
            active_sched.step()
            self.step_counter += 1
            if step % 50 == 0:
                good = copy.deepcopy(self.system.state_dict())
            if step % log_every == 0 or step == 1:
                self._log_row(self.step_counter, "adam", terms, float(total.detach()), active_sched.get_last_lr()[0])
                self.log(f"[adam {step:5d}/{steps}] total={float(total.detach()):.3e} tov={float(terms['tov'].detach()):.3e} "
                         f"data={float(terms['data'].detach()):.3f} dist={float(terms['distill'].detach()):.3e} Mmax={float(terms['_mmax'].detach()):.3f} ({time.time()-t0:.0f}s)")
            if step % int(tc.get("ckpt_every", 1000)) == 0:
                self._save("last.pt")
            if self.val_every > 0 and (step % self.val_every == 0 or step == steps):
                if block_coord:
                    for p in self.params:
                        p.requires_grad_(True)
                    prev_block = None
                self._validate_and_checkpoint(self.step_counter, "adam")
        for p in self.params:
            p.requires_grad_(True)

    # ----------------------------------------------------------------------------------------
    def _lbfgs(
        self,
        iters,
        label="lbfgs",
        params=None,
        r=None,
        s=None,
        objective=None,
        phase="lbfgs",
        need_curve: bool = True,
        static_targets: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """L-BFGS (strong Wolfe) on a fixed collocation set; keeps the best finite state."""
        tc = self.tcfg
        iters = int(iters)
        if iters <= 0:
            return
        params = params if params is not None else self.params
        if r is None:
            self.loss.tov_scale = float(tc.get("lbfgs_tov_scale", 10.0))
            r, s = self._draw(draw=999_999)
        if objective is None:
            self.loss.freeze_curve_mask(self.system)
            self.log(f"[{label}] weights={self.loss.weights()}")
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=20, history_size=int(tc.get("lbfgs_history", 50)),
                                line_search_fn="strong_wolfe", tolerance_grad=1e-14, tolerance_change=1e-18)
        best = {"loss": float("inf"), "state": copy.deepcopy(self.system.state_dict())}
        last_terms: dict = {}

        def closure():
            opt.zero_grad()
            terms = self.loss.terms(self.system, r, s, need_curve=need_curve, static_targets=static_targets)
            total = objective(terms) if objective else self.loss.total(terms)
            if torch.isfinite(total):
                total.backward()
                last_terms.update({k: v.detach() if isinstance(v, torch.Tensor) else v for k, v in terms.items()})
                total_val = float(total.detach())
                if total_val < best["loss"]:
                    best["loss"] = total_val
                    best["state"] = copy.deepcopy(self.system.state_dict())
            return total

        self.system.train()
        n_outer = max(iters // 20, 1)
        try:
            for k in range(n_outer):
                try:
                    total = opt.step(closure)
                except (FloatingPointError, RuntimeError, IndexError) as err:  # pragma: no cover - defensive
                    self.log(f"[warn] L-BFGS aborted: {err}")
                    break
                if not last_terms:
                    break
                self.step_counter += 20
                if (k + 1) % max(n_outer // 10, 1) == 0 or k == n_outer - 1:
                    self._log_row(self.step_counter, phase, last_terms, float(total.detach()), 1.0)
                    self.log(f"[{label} {20*(k+1):4d}/{iters}] total={float(total.detach()):.3e} tov={float(last_terms['tov'].detach()):.3e} "
                             f"data={float(last_terms['data'].detach()):.3f}")
            self.system.load_state_dict(best["state"])
        finally:
            self.loss.unfreeze_curve_mask()
            self.loss.tov_scale = 1.0
        if phase == "lbfgs" and self.val_every > 0:
            self._validate_and_checkpoint(self.step_counter, phase)


def run_training(cfg: dict, seed: int = 0, out_dir: str | Path | None = None, log=print, likelihood=None):
    """Build everything from ``cfg`` and train one member. Returns ``(system, history)``."""
    set_precision(cfg)
    torch.manual_seed(seed)
    np.random.seed(seed)
    likelihood = likelihood if likelihood is not None else load_likelihood(cfg)
    system = PINNSystem.from_config(cfg, seed=seed)
    loss = CompositeLoss(likelihood, system, cfg)
    hist = Trainer(system, loss, cfg, seed=seed, out_dir=out_dir, log=log).fit()
    return system, hist
