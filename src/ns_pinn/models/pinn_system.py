"""Coupled dual-network PINN: ``EoSNet`` (unknown physics) + ``TOVStructureNet`` (the solution)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .. import units as U
from ..physics.eos_analytical import CrustAnchor, make_crust
from .eos_net import EoSNet, EoSTable
from .structure_net import TOVStructureNet


class PINNSystem(nn.Module):
    """Container with convenience inference methods (profiles, M-R curve, EoS on a grid)."""

    def __init__(self, eos: EoSNet, structure: TOVStructureNet, anchor: CrustAnchor, build_cfg: dict | None = None):
        super().__init__()
        self.eos = eos
        self.structure = structure
        self.anchor = anchor
        self.build_cfg = build_cfg or {}

    # ------------------------------------------------------------------------------
    @classmethod
    def from_config(cls, cfg: dict, seed: int | None = None) -> "PINNSystem":
        """Build from the ``model`` (and ``sampling``) sections of a config dict."""
        mcfg = dict(cfg["model"])
        ecfg = dict(mcfg.get("eos", {}))
        scfg = dict(mcfg.get("structure", {}))
        anchor = make_crust(float(ecfg.pop("rho_anchor", 1.0e14)))
        eps_c_max = float(cfg.get("sampling", {}).get("eps_c_max", 22.0))
        eos = EoSNet(anchor, **ecfg)
        structure = TOVStructureNet(math.log(anchor.eps_a), math.log(eps_c_max), seed=seed,
                                    ln_p_surf=float(eos.crust_ln_p[0]), **scfg)
        build_cfg = {"model": cfg["model"], "sampling": cfg.get("sampling", {})}
        return cls(eos, structure, anchor, build_cfg)

    # ------------------------------------------------------------------------------
    @property
    def s_range(self) -> tuple[float, float]:
        return self.structure.s_min, self.structure.s_max

    def eos_table(self) -> EoSTable:
        return self.eos.table()

    # ------------------------------------------------------------------------------
    # inference utilities (all return numpy, torch.no_grad)
    # ------------------------------------------------------------------------------
    @torch.no_grad()
    def eos_on_grid(self, eps: np.ndarray) -> dict[str, np.ndarray]:
        """Inferred ``P(eps)`` and ``c_s^2(eps)`` (dimensionless) on ``eps >= eps_a`` (crust below)."""
        dt = self.eos.x_a.dtype
        eps_t = torch.as_tensor(np.asarray(eps), dtype=dt)
        x = torch.log(eps_t)
        core = x >= self.eos.x_a
        p = torch.empty_like(eps_t)
        cs2 = torch.empty_like(eps_t)
        if core.any():
            p[core] = torch.exp(self.eos.ln_pressure(x[core]))
        if (~core).any():
            p[~core] = torch.as_tensor(self.anchor.crust.pressure(eps_t[~core].numpy()), dtype=dt)
        # c_s^2 from autograd of the pressure (exercise the spec'd path; matches sigmoid in causal mode)
        with torch.enable_grad():
            cs2_core = self.eos.cs2_autograd(eps_t[core]).detach() if core.any() else eps_t[core]
        cs2[core] = cs2_core
        if (~core).any():
            cs2[~core] = torch.as_tensor(self.anchor.crust.cs2(eps_t[~core].numpy()), dtype=dt)
        return {"eps": eps_t.numpy(), "p": p.numpy(), "cs2": cs2.numpy()}

    @torch.no_grad()
    def mass_radius(self, eps_c: np.ndarray) -> dict[str, np.ndarray]:
        """PINN ``M(eps_c) [M_sun]`` and ``R(eps_c) [km]`` -- a single batched forward pass."""
        dt = self.eos.x_a.dtype
        s = torch.log(torch.as_tensor(np.asarray(eps_c), dtype=dt))
        m, r = self.structure.mass_radius(s)
        return {"eps_c": np.asarray(eps_c), "mass": m.numpy(), "radius_km": r.numpy()}

    @torch.no_grad()
    def profiles(self, eps_c: float, n: int = 300) -> dict[str, np.ndarray]:
        """Internal profiles at ``r~ in [0, 1)``: ``r [km]``, ``m [M_sun]``, ``P`` and ``eps`` (dimensionless)."""
        dt = self.eos.x_a.dtype
        s = torch.full((n,), math.log(eps_c), dtype=dt)
        rt = torch.linspace(0.0, 1.0, n, dtype=dt)
        ln_pc = self.eos.ln_pressure(s)
        out = self.structure(rt, s, ln_pc)
        table = self.eos_table()
        p = torch.exp(out["ln_p"])
        eps = torch.exp(table.x_of_ln_p(out["ln_p"]))
        r_phys = out["R"] * rt
        return {
            "r_tilde": rt.numpy(),
            "r_km": (r_phys * U.R0_KM).numpy(),
            "m": out["m"].numpy(),
            "p": p.numpy(),
            "eps": eps.numpy(),
            "R_km": float(out["R"][0] * U.R0_KM),
        }

    # ------------------------------------------------------------------------------
    def save(self, path: str | Path, extra: dict | None = None) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.state_dict(), "build_cfg": self.build_cfg, "extra": extra or {}}, path)

    @classmethod
    def load(cls, path: str | Path, map_location="cpu") -> "PINNSystem":
        blob = torch.load(path, map_location=map_location, weights_only=False)
        system = cls.from_config(blob["build_cfg"])
        system.load_state_dict(blob["state"])
        system.extra = blob.get("extra", {})
        return system
