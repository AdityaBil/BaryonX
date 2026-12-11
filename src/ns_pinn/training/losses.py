"""Composite PINN loss and inverse-gradient dynamic weight balancer.

``L = lam_tov L_tov + lam_data L_data + lam_bc L_bc + lam_crust L_crust + lam_phys L_phys + lam_distill L_distill``

Every unweighted component is returned by :meth:`CompositeLoss.terms` (and logged separately by the trainer):

* ``tov``     : mean squared normalised mass + pressure residuals at collocation points (``tov_m``, ``tov_p``)
* ``data``    : negative log marginal likelihood of the observed (M, R) data (computed directly from the EoS via
  ``tov_torch`` by default, or from the PINN structure surrogate when ``curve_solver='pinn'``)
* ``bc``      : *verification* of the hard boundary conditions (centre, Taylor behaviour) plus the compactness
  regularity bound ``2M/R < 0.95`` (``r - 2m > 0``)
* ``crust``   : c_s^2 mismatch between the analytic crust and the neural core at the anchor
* ``phys``    : causality / monotonicity penalty (direct mode; zero in causal mode), optional smoothness prior,
  and the heavy-pulsar bound ``M_max >= M_bound``
* ``distill`` : stop-gradient distillation error aligning ``TOVStructureNet`` with the differentiable RK4 solver
"""
from __future__ import annotations

import math

import torch

from .. import units as U
from ..models.eos_net import EoSTable
from ..physics.residuals import tov_residuals
from ..physics.tov_torch import tov_mr_torch, tov_solve_torch

TERM_KEYS = ("tov", "data", "bc", "crust", "phys", "distill")


class GradientBalancer:
    """Inverse-gradient weighting (Wang, Teng & Perdikaris 2021): ``w_i ~ max_k |grad L_k| / |grad L_i|``.

    Weights are smoothed with an exponential moving average and capped at ``max_weight``.
    """

    def __init__(self, terms: list[str], alpha: float = 0.9, max_weight: float = 1e4):
        self.terms = list(terms)
        self.alpha = float(alpha)
        self.max_weight = float(max_weight)
        self.w = {k: 1.0 for k in self.terms}

    def update(self, losses: dict[str, torch.Tensor], params: list[torch.nn.Parameter]) -> dict[str, float]:
        norms: dict[str, float] = {}
        for k in self.terms:
            lk = losses.get(k)
            if lk is None or not lk.requires_grad:
                continue
            grads = torch.autograd.grad(lk, params, retain_graph=True, allow_unused=True)
            sq = sum(float((g**2).sum().detach()) for g in grads if g is not None)
            norms[k] = math.sqrt(sq)
        valid = {k: v for k, v in norms.items() if v > 1e-14}
        if len(valid) >= 2:
            ref = max(valid.values())
            for k, v in valid.items():
                target = min(ref / v, self.max_weight)
                self.w[k] = self.alpha * self.w[k] + (1.0 - self.alpha) * target
        return dict(self.w)


class CompositeLoss:
    """Evaluates all loss terms and combines them with static (config) x dynamic (balancer) weights."""

    def __init__(self, likelihood, system, cfg: dict):
        lcfg = cfg.get("loss", {})
        scfg = cfg.get("sampling", {})
        self.likelihood = likelihood
        self.base_w = {k: float(v) for k, v in {**dict.fromkeys(TERM_KEYS, 1.0), **lcfg.get("weights", {})}.items()}
        self.n_curve = int(lcfg.get("n_curve", 160))
        self.mmax_bound = lcfg.get("mmax_bound", None)
        self.mmax_scale = float(lcfg.get("mmax_scale", 0.1))
        self.compact_max = float(lcfg.get("compact_max", 0.95))
        self.curve_solver = str(lcfg.get("curve_solver", "tov_torch"))
        self.tov_torch_steps = int(lcfg.get("tov_torch_steps", 150))
        self.distill_n_prof = int(lcfg.get("distill_n_prof", 8))
        self.causal_eps = float(lcfg.get("causal_eps", 0.0))
        self.causal_bins = int(lcfg.get("causal_bins", 16))
        self.smooth_cs2_weight = float(lcfg.get("smooth_cs2_weight", 0.0))
        self.eos_tov_grad = bool(lcfg.get("eos_tov_grad", True))
        self.r_min = float(scfg.get("r_min", 1e-3))
        self.r_max = float(scfg.get("r_max", 0.9999))

        bcfg = lcfg.get("balance", {})
        self.balance_enabled = bool(bcfg.get("enabled", True))
        self.balance_every = int(bcfg.get("every", 50))
        self.balancer = GradientBalancer(bcfg.get("terms", ["tov", "data", "phys"]), bcfg.get("alpha", 0.9),
                                         bcfg.get("max_weight", 1e4))
        s0, s1 = system.s_range
        dt = system.eos.x_a.dtype
        self.s_grid = torch.linspace(s0, s1, self.n_curve, dtype=dt)
        s_curve_min = max(s0, math.log(float(lcfg.get("curve_eps_c_min", 1.2))))
        self.s_curve_grid = torch.linspace(s_curve_min, s1, self.n_curve, dtype=dt)
        self.eps_c_curve = torch.exp(self.s_curve_grid)
        self.x_grid = torch.linspace(float(system.eos.x_a), float(system.eos.x_max), 200, dtype=dt)
        self.tov_scale = 1.0  # multiplicative boost used in the L-BFGS phase
        self._frozen_mask: torch.Tensor | None = None

    # -----------------------------------------------------------------------------------------
    def freeze_curve_mask(self, system) -> None:
        """Freeze the stable-branch mask so L-BFGS line search sees a closure-consistent objective."""
        with torch.no_grad():
            m, _, _ = self.curve(system)
            i_max = int(torch.argmax(m))
            self._frozen_mask = torch.arange(len(m), device=m.device) <= i_max

    def unfreeze_curve_mask(self) -> None:
        self._frozen_mask = None

    @torch.no_grad()
    def make_static_targets(self, system) -> dict[str, torch.Tensor]:
        """Precompute detached RK4 M-R and interior profile targets for a frozen EoS."""
        table = system.eos_table()
        prof = tov_solve_torch(table, self.eps_c_curve, n_steps=self.tov_torch_steps, n_prof=self.distill_n_prof)
        idx_s = slice(None, None, max(1, len(self.s_curve_grid) // 16))
        r_pr = prof["r"][:, idx_s]
        big_r = torch.clamp(prof["R"][idx_s][None, :], min=1e-6)
        rt_pr = torch.clamp(r_pr / big_r, 1e-4, 0.999)
        s_pr = self.s_curve_grid[idx_s][None, :].expand_as(rt_pr)
        ln_pc_pr = table.ln_p_of_x(s_pr)
        return {
            "m": prof["M"].detach(),
            "r_km": (prof["R"] * U.R0_KM).detach(),
            "rt_pr": rt_pr.reshape(-1).detach(),
            "s_pr": s_pr.reshape(-1).detach(),
            "ln_pc_pr": ln_pc_pr.reshape(-1).detach(),
            "m_pr": prof["m"][:, idx_s].reshape(-1).detach(),
            "lnp_pr": prof["ln_p"][:, idx_s].reshape(-1).detach(),
        }

    def _distill_from_targets(self, system, tgt: dict[str, torch.Tensor]) -> torch.Tensor:
        m_st, r_km_st = system.structure.mass_radius(self.s_curve_grid)
        d_mr = ((m_st - tgt["m"]) ** 2).mean() + (((r_km_st - tgt["r_km"]) / 10.0) ** 2).mean()
        out_pr = system.structure(tgt["rt_pr"], tgt["s_pr"], tgt["ln_pc_pr"])
        span = torch.clamp((system.structure.ln_p_surf - tgt["ln_pc_pr"]).abs(), min=1.0)
        d_prof = ((out_pr["m"] - tgt["m_pr"]) ** 2).mean() + (((out_pr["ln_p"] - tgt["lnp_pr"]) / span) ** 2).mean()
        return d_mr + d_prof

    def curve(self, system, table: EoSTable | None = None):
        """Model M-R curve on the s-grid and a mask selecting the stable branch."""
        if self.curve_solver == "tov_torch":
            table = table if table is not None else system.eos_table()
            m, r_0 = tov_mr_torch(table, self.eps_c_curve, n_steps=self.tov_torch_steps)
            r_km = r_0 * U.R0_KM
        else:
            m, r_km = system.structure.mass_radius(self.s_grid)
        if self._frozen_mask is not None:
            return m, r_km, self._frozen_mask
        i_max = int(torch.argmax(m.detach()))
        mask = torch.arange(len(m), device=m.device) <= i_max
        return m, r_km, mask

    def _tov_loss(self, res: dict[str, torch.Tensor], r: torch.Tensor) -> torch.Tensor:
        if self.causal_eps <= 0.0:
            return (res["res_m"] ** 2).mean() + (res["res_p"] ** 2).mean()
        res2 = res["res_m"] ** 2 + res["res_p"] ** 2
        nb = max(2, self.causal_bins)
        span = max(self.r_max - self.r_min, 1e-6)
        b_idx = torch.clamp(((r.detach() - self.r_min) / span * nb).long(), 0, nb - 1)
        counts = torch.bincount(b_idx, minlength=nb).to(res2.dtype)
        sums = torch.zeros(nb, dtype=res2.dtype, device=res2.device).scatter_add_(0, b_idx, res2)
        non_empty = counts > 0
        bin_loss = torch.where(non_empty, sums / torch.clamp(counts, min=1.0), res2.new_zeros(()))
        cum = torch.cumsum(torch.cat([bin_loss.new_zeros(1), bin_loss[:-1]]), dim=0).detach()
        w = torch.where(non_empty, torch.exp(-self.causal_eps * cum), res2.new_zeros(()))
        return (w * bin_loss).sum() / torch.clamp(w.sum(), min=1e-12)

    def terms(
        self,
        system,
        r: torch.Tensor,
        s: torch.Tensor,
        *,
        need_curve: bool = True,
        compute_tov: bool = True,
        static_targets: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        table = system.eos_table()
        t: dict[str, torch.Tensor] = {}
        if compute_tov:
            tov_tab = table if self.eos_tov_grad else EoSTable(table.x.detach(), table.ln_p.detach())
            res = tov_residuals(system, r, s, tov_tab)
            t["tov_m"] = (res["res_m"] ** 2).mean()
            t["tov_p"] = (res["res_p"] ** 2).mean()
            t["tov"] = self._tov_loss(res, r)
        else:
            z = table.x.new_zeros(())
            t["tov_m"] = z
            t["tov_p"] = z
            t["tov"] = z

        if need_curve and self.curve_solver == "tov_torch":
            prof = tov_solve_torch(table, self.eps_c_curve, n_steps=self.tov_torch_steps, n_prof=self.distill_n_prof)
            m, r_km = prof["M"], prof["R"] * U.R0_KM
            mask = (
                self._frozen_mask
                if self._frozen_mask is not None
                else (torch.arange(len(m), device=m.device) <= int(torch.argmax(m.detach())))
            )
            t["data"] = self.likelihood.nll(m, r_km, mask)

            idx_s = slice(None, None, max(1, len(self.s_curve_grid) // 16))
            r_pr = prof["r"][:, idx_s].detach()
            big_r = torch.clamp(prof["R"][idx_s].detach()[None, :], min=1e-6)
            rt_pr = torch.clamp(r_pr / big_r, 1e-4, 0.999)
            s_pr = self.s_curve_grid[idx_s][None, :].expand_as(rt_pr)
            ln_pc_pr = table.ln_p_of_x(s_pr).detach()
            tgt = {
                "m": m.detach(),
                "r_km": r_km.detach(),
                "rt_pr": rt_pr.reshape(-1),
                "s_pr": s_pr.reshape(-1),
                "ln_pc_pr": ln_pc_pr.reshape(-1),
                "m_pr": prof["m"][:, idx_s].detach().reshape(-1),
                "lnp_pr": prof["ln_p"][:, idx_s].detach().reshape(-1),
            }
            t["distill"] = self._distill_from_targets(system, tgt)
            m_st, r_km_st = system.structure.mass_radius(self.s_curve_grid)
        elif need_curve:
            m, r_km, mask = self.curve(system, table)
            t["data"] = self.likelihood.nll(m, r_km, mask)
            t["distill"] = m.new_zeros(())
            m_st, r_km_st = m, r_km
        else:
            m_st, r_km_st = system.structure.mass_radius(self.s_curve_grid)
            m = m_st
            t["data"] = m_st.new_zeros(())
            t["distill"] = self._distill_from_targets(system, static_targets) if static_targets is not None else m_st.new_zeros(())

        # boundary-condition verification + compactness regularity (always on structure net)
        sb = self.s_curve_grid
        eps0 = torch.zeros_like(sb)
        ln_pc = table.ln_p_of_x(sb)
        out0 = system.structure(eps0, sb, ln_pc)
        r_tiny = torch.full_like(sb, 1e-3)
        out_t = system.structure(r_tiny, sb)
        taylor = out_t["m"] / (FPK_OVER_3 * out_t["eps_c"] * (out_t["R"] * r_tiny) ** 3) - 1.0
        compact = 2.0 * m_st / (r_km_st / U.R0_KM)
        out1 = system.structure(torch.ones_like(sb), sb, ln_pc)
        surf = out1["ln_p"] - system.structure.ln_p_surf  # P(R_star) = P_surf
        t["bc"] = (out0["m"] ** 2).mean() + (out0["ln_q"] ** 2).mean() + (surf**2).mean() + (taylor**2).mean() \
            + (torch.relu(compact - self.compact_max) ** 2).mean()

        t["crust"] = (system.eos.junction_cs2_mismatch() / 0.1) ** 2

        phys = system.eos.causality_penalty(self.x_grid)
        if self.smooth_cs2_weight > 0.0:
            phys = phys + self.smooth_cs2_weight * system.eos.smoothness_penalty(self.x_grid)
        if self.mmax_bound is not None:
            phys = phys + (torch.relu(self.mmax_bound - m.max()) / self.mmax_scale) ** 2
        t["phys"] = phys

        t["_res_rms_m"] = t["tov_m"].detach().sqrt()
        t["_res_rms_p"] = t["tov_p"].detach().sqrt()
        t["_mmax"] = m.detach().max()
        return t

    def weights(self) -> dict[str, float]:
        w = {k: self.base_w[k] for k in TERM_KEYS}
        if self.balance_enabled:
            for k, v in self.balancer.w.items():
                if k in w:
                    w[k] = w[k] * v
        w["tov"] *= self.tov_scale
        return w

    def total(self, terms: dict[str, torch.Tensor]) -> torch.Tensor:
        w = self.weights()
        return sum(w[k] * terms[k] for k in TERM_KEYS)

    def maybe_balance(self, step: int, terms: dict[str, torch.Tensor], params) -> None:
        if self.balance_enabled and step % self.balance_every == 0:
            self.balancer.update({k: terms[k] for k in self.balancer.terms if k in terms}, list(params))


FPK_OVER_3 = U.FOUR_PI_K
