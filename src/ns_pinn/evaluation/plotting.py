"""Publication-quality diagnostic plots (Matplotlib, Agg backend). Every function saves a PNG (and PDF)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from .. import units as U  # noqa: E402

C_PINN, C_TRUTH, C_DATA, C_RK = "#0072B2", "#D55E00", "#222222", "#009E73"

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 220, "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 11,
    "legend.fontsize": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "lines.linewidth": 1.8, "font.family": "DejaVu Sans",
})


def _save(fig, path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _bands(ax, x, b, color, label):
    ax.fill_between(x, b["lo95"], b["hi95"], color=color, alpha=0.15, lw=0, label=f"{label} 95%")
    ax.fill_between(x, b["lo68"], b["hi68"], color=color, alpha=0.30, lw=0, label=f"{label} 68%")
    ax.plot(x, b["med"], color=color, label=f"{label} median")


# ---------------------------------------------------------------------------------------------
def plot_eos(eps, bands_p, truth_p, path, eps_lo=None, eps_hi=None, data_range=None, title=None):
    """Fig 1: recovered ``P(eps)`` vs ground truth with 68/95% UQ bands (MeV/fm^3, log-log)."""
    x = U.eps_to_mevfm3(eps)
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    sc = lambda b: {k: U.eps_to_mevfm3(v) for k, v in b.items()}  # noqa: E731
    _bands(ax, x, sc(bands_p), C_PINN, "PINN ensemble")
    if truth_p is not None:
        ax.plot(x, U.eps_to_mevfm3(truth_p), "--", color=C_TRUTH, label="ground truth")
    if data_range is not None:
        ax.axvspan(U.eps_to_mevfm3(data_range[0]), U.eps_to_mevfm3(data_range[1]), color="0.5", alpha=0.08, lw=0)
    ax.set(xscale="log", yscale="log", xlabel=r"$\epsilon$ [MeV fm$^{-3}$]", ylabel=r"$P$ [MeV fm$^{-3}$]")
    if title:
        ax.set_title(title)
    ax.legend(loc="upper left")
    return _save(fig, path)


def plot_cs2(eps, bands_cs2, truth_cs2, path, data_range=None, title=None):
    """Fig 2: ``c_s^2`` vs ``eps/eps_sat`` with conformal (1/3) and causal (1) limits."""
    x = U.eps_over_sat(eps)
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    _bands(ax, x, bands_cs2, C_PINN, "PINN ensemble")
    if truth_cs2 is not None:
        ax.plot(x, truth_cs2, "--", color=C_TRUTH, label="ground truth")
    ax.axhline(1.0 / 3.0, color="0.4", ls=":", lw=1.2)
    ax.axhline(1.0, color="crimson", ls="-.", lw=1.2)
    ax.text(x[0], 1.0 / 3.0 + 0.015, r"conformal limit $1/3$", fontsize=8, color="0.3")
    ax.text(x[0], 1.015, r"causal limit $c_s^2=1$", fontsize=8, color="crimson")
    if data_range is not None:
        ax.axvspan(U.eps_over_sat(data_range[0]), U.eps_over_sat(data_range[1]), color="0.5", alpha=0.08, lw=0)
    # default limits 0...1.25; only widen them when a mode without hard causality (e.g. 'direct') leaves them
    lo_b, hi_b = float(np.nanmin(bands_cs2["lo95"])), float(np.nanmax(bands_cs2["hi95"]))
    if truth_cs2 is not None:
        lo_b, hi_b = min(lo_b, float(np.nanmin(truth_cs2))), max(hi_b, float(np.nanmax(truth_cs2)))
    ylim = (min(0.0, lo_b) if np.isfinite(lo_b) else 0.0, max(1.25, hi_b) if np.isfinite(hi_b) else 1.25)
    ax.set(xscale="log", xlabel=r"$\epsilon/\epsilon_{\rm sat}$", ylabel=r"$c_s^2$", ylim=ylim)
    if title:
        ax.set_title(title)
    ax.legend(loc="center left")
    return _save(fig, path)


def _ellipse(ax, mean, cov, color, n_sig=(1.0, 2.0)):
    vals, vecs = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    for k, ns in enumerate(n_sig):
        w, h = 2 * ns * np.sqrt(np.maximum(vals[::-1], 0))
        # eigh returns ascending; axis 0 of the ellipse is the *major* axis along the last eigenvector
        ax.add_patch(Ellipse(mean, w, h, angle=ang, fill=False, ec=color, lw=0.8 if k == 0 else 0.5, alpha=0.7))


def plot_mass_radius(m_grid, bands_r, truth_curve, data, path, summary=None, rk_curve=None, title=None):
    """Fig 3: M-R band (R(M)) with data / confidence contours, annotating ``R_1.4`` and ``M_max``."""
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.fill_betweenx(m_grid, bands_r["lo95"], bands_r["hi95"], color=C_PINN, alpha=0.15, lw=0, label="PINN 95%")
    ax.fill_betweenx(m_grid, bands_r["lo68"], bands_r["hi68"], color=C_PINN, alpha=0.30, lw=0, label="PINN 68%")
    ax.plot(bands_r["med"], m_grid, color=C_PINN, label="PINN median")
    if rk_curve is not None:
        ok_rk = np.isfinite(rk_curve["mass"]) & (rk_curve["mass"] >= max(0.5, float(np.nanmin(m_grid)) - 0.35))
        if ok_rk.any():
            ax.plot(rk_curve["radius_km"][ok_rk], rk_curve["mass"][ok_rk], "-.", color=C_RK, lw=1.5, label="inferred EoS (RK45)")
    if truth_curve is not None:
        ok = np.isfinite(truth_curve["mass"])
        ax.plot(truth_curve["radius_km"][ok], truth_curve["mass"][ok], "--", color=C_TRUTH, label="ground truth (RK45)")
    if data is not None:
        if data["kind"] == "synthetic":
            ax.errorbar(data["radius_obs_km"], data["mass_obs"], color=C_DATA, fmt="o", ms=2.5, lw=0, label="synthetic data")
            for i in range(len(data["mass_obs"])):
                _ellipse(ax, (data["radius_obs_km"][i], data["mass_obs"][i]), data["cov"][i][::-1, ::-1], "0.35")
        else:
            from scipy.stats import gaussian_kde

            for j, (name, smp) in enumerate(data["samples"].items()):
                kde = gaussian_kde(smp[:, ::-1].T)
                xs = np.linspace(smp[:, 1].min() - 1, smp[:, 1].max() + 1, 120)
                ys = np.linspace(smp[:, 0].min() - 0.15, smp[:, 0].max() + 0.15, 120)
                gx, gy = np.meshgrid(xs, ys)
                z = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
                zs = np.sort(z.ravel())[::-1]
                cum = np.cumsum(zs) / zs.sum()
                lv = [zs[np.searchsorted(cum, q)] for q in (0.95, 0.68)]
                ax.contour(gx, gy, z, levels=lv, colors=[plt.cm.tab10(j)], linewidths=[0.8, 1.4])
                ax.plot([], [], color=plt.cm.tab10(j), label=f"PSR {name}")
    if summary:
        if np.isfinite(summary.get("r_1.4", np.nan)):
            ax.plot([summary["r_1.4"]], [1.4], "k*", ms=9, zorder=5)
            ax.annotate(rf"$R_{{1.4}}={summary['r_1.4']:.2f}$ km", (summary["r_1.4"], 1.4), xytext=(8, -14),
                        textcoords="offset points", fontsize=8.5)
        ax.plot([summary["r_at_m_max"]], [summary["m_max"]], "k^", ms=7, zorder=5)
        ax.annotate(rf"$M_{{\max}}={summary['m_max']:.2f}\,M_\odot$", (summary["r_at_m_max"], summary["m_max"]),
                    xytext=(8, 4), textcoords="offset points", fontsize=8.5)
    r_vals = [bands_r["lo95"][np.isfinite(bands_r["lo95"])], bands_r["hi95"][np.isfinite(bands_r["hi95"])]]
    m_vals = [m_grid]
    if truth_curve is not None:
        m_tc = truth_curve["mass"]
        ok_zoom = np.isfinite(m_tc) & (m_tc >= max(0.5, float(np.nanmin(m_grid)) - 0.35))
        if ok_zoom.any():
            r_vals.append(truth_curve["radius_km"][ok_zoom])
            m_vals.append(m_tc[ok_zoom])
    if data is not None:
        if data["kind"] == "synthetic":
            r_vals.append(data["radius_obs_km"])
            m_vals.append(data["mass_obs"])
        else:
            for smp in data["samples"].values():
                r_vals.append(np.percentile(smp[:, 1], [2.5, 97.5]))
                m_vals.append(np.percentile(smp[:, 0], [2.5, 97.5]))
    r_cat = np.concatenate([np.atleast_1d(v) for v in r_vals if len(np.atleast_1d(v)) > 0])
    m_cat = np.concatenate([np.atleast_1d(v) for v in m_vals if len(np.atleast_1d(v)) > 0])
    if r_cat.size:
        ax.set_xlim(max(5.0, float(np.nanmin(r_cat)) - 1.2), min(25.0, float(np.nanmax(r_cat)) + 1.5))
    if m_cat.size:
        ax.set_ylim(max(0.0, float(np.nanmin(m_cat)) - 0.25), float(np.nanmax(m_cat)) + 0.25)
    ax.set(xlabel="R [km]", ylabel=r"M [$M_\odot$]")
    if title:
        ax.set_title(title)
    ax.legend(loc="lower left")
    return _save(fig, path)


def plot_profiles(profiles: list[dict], path, title=None):
    """Fig 4: internal ``m(r)``, ``P(r)``, ``eps(r)`` -- PINN (solid) vs RK45 (dashed), one colour per star."""
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6))
    cols = plt.cm.viridis(np.linspace(0.1, 0.85, len(profiles)))
    for c, pr in zip(cols, profiles):
        lab = rf"$\epsilon_c={U.eps_to_mevfm3(pr['eps_c']):.0f}$ MeV/fm$^3$"
        axs[0].plot(pr["pinn"]["r_km"], pr["pinn"]["m"], color=c, label=lab)
        axs[0].plot(pr["rk45"]["r_km"], pr["rk45"]["m"], "--", color="k", lw=1.0)
        axs[1].plot(pr["pinn"]["r_km"], U.eps_to_mevfm3(pr["pinn"]["p"]), color=c)
        axs[1].plot(pr["rk45"]["r_km"], U.eps_to_mevfm3(pr["rk45"]["p"]), "--", color="k", lw=1.0)
        axs[2].plot(pr["pinn"]["r_km"], U.eps_to_mevfm3(pr["pinn"]["eps"]), color=c)
        axs[2].plot(pr["rk45"]["r_km"], U.eps_to_mevfm3(pr["rk45"]["eps"]), "--", color="k", lw=1.0)
    axs[0].set(xlabel="r [km]", ylabel=r"$m(r)$ [$M_\odot$]")
    axs[1].set(xlabel="r [km]", ylabel=r"$P(r)$ [MeV fm$^{-3}$]", yscale="log", ylim=(1e-3, None))
    axs[2].set(xlabel="r [km]", ylabel=r"$\epsilon(r)$ [MeV fm$^{-3}$]", yscale="log", ylim=(1e-1, None))
    axs[0].plot([], [], "--", color="k", lw=1.0, label="RK45 (same EoS)")
    axs[0].legend(loc="upper left")
    if title:
        fig.suptitle(title, y=1.02)
    return _save(fig, path)


@torch.no_grad()
def _residual_grid(system, n_r=140, n_s=100):
    from ..physics.residuals import tov_residuals

    s0, s1 = system.s_range
    dt = system.eos.x_a.dtype
    rg = torch.linspace(1e-3, 0.9999, n_r, dtype=dt)
    sg = torch.linspace(s0, s1, n_s, dtype=dt)
    rr, ss = torch.meshgrid(rg, sg, indexing="ij")
    with torch.enable_grad():
        table = system.eos_table()
        out = tov_residuals(system, rr.reshape(-1), ss.reshape(-1), table)
    z = (out["res_m"] ** 2 + out["res_p"] ** 2).detach().sqrt().reshape(n_r, n_s)
    return rg.numpy(), sg.numpy(), z.numpy()


def plot_training(history: dict, system, path, title=None):
    """Fig 5: unweighted loss terms (log scale) + 2-D collocation residual heat-map ``log10 |res|``."""
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.0), gridspec_kw={"width_ratios": [1.15, 1]})
    step = np.asarray(history["step"])
    for k, c in zip(["tov_m", "tov_p", "data", "bc", "crust", "phys"],
                    ["#0072B2", "#56B4E9", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]):
        if k in history:
            v = np.asarray(history[k], float)
            if k == "data":
                v = v - np.nanmin(v) + 1e-3  # NLL has an arbitrary constant: show excess over its minimum
                lab = "data (NLL − min)"
            else:
                lab = k
            ax = axs[0]
            ax.plot(step, np.maximum(v, 1e-14), color=c, label=lab)
    axs[0].set(yscale="log", xlabel="optimiser step", ylabel="loss component (unweighted)")
    lb = [i for i, p in enumerate(history["phase"]) if p == "lbfgs"]
    if lb:
        axs[0].axvline(step[lb[0]], color="0.4", ls=":", lw=1)
        axs[0].text(
            step[lb[0]],
            0.12,
            "L-BFGS ",
            transform=axs[0].get_xaxis_transform(),
            ha="right",
            va="center",
            fontsize=8,
            color="0.3",
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 1.0},
        )
    axs[0].legend(ncol=2, loc="upper right")
    rg, sg, z = _residual_grid(system)
    im = axs[1].pcolormesh(rg, np.exp(sg) * U.EPS_UNIT_MEVFM3, np.log10(z + 1e-16).T, shading="auto", cmap="magma")
    axs[1].set(yscale="log", xlabel=r"$\tilde r = r/R_\star$", ylabel=r"$\epsilon_c$ [MeV fm$^{-3}$]")
    axs[1].grid(False)
    fig.colorbar(im, ax=axs[1], label=r"$\log_{10}\sqrt{r_m^2 + r_P^2}$")
    if title:
        fig.suptitle(title, y=1.02)
    return _save(fig, path)
