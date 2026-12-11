"""Tests for T4: the piecewise-polytrope and NICER configs load and run end-to-end."""
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from ns_pinn.data.generator import SyntheticDataset
from ns_pinn.physics.eos_analytical import build_truth

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def _load_script(name: str):
    """Import ``scripts/<name>.py`` as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location(f"_script_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


@pytest.mark.parametrize("fname", ["synthetic_piecewise.yaml", "synthetic_piecewise_apr4.yaml", "nicer_inference.yaml"])
def test_new_configs_load_and_share_the_winning_recipe(fname):
    cfg = yaml.safe_load((CONFIGS / fname).read_text())
    polytrope = yaml.safe_load((CONFIGS / "synthetic_polytrope.yaml").read_text())
    for key in ("model", "sampling", "loss", "train"):
        assert cfg[key].keys() == polytrope[key].keys(), f"{fname}:{key} drifted from synthetic_polytrope.yaml"
    assert cfg["loss"]["curve_solver"] == "tov_torch"
    assert cfg["loss"]["weights"]["distill"] > 0.0
    assert cfg["train"]["lbfgs_mode"] in ("joint", "structure")
    assert cfg["truth"]["kind"] in ("piecewise",) if "truth" in cfg else cfg["data"]["kind"] == "nicer"


def test_piecewise_truth_covers_the_sampling_domain():
    from ns_pinn.evaluation import metrics as M

    cfg = yaml.safe_load((CONFIGS / "synthetic_piecewise.yaml").read_text())
    truth = build_truth(**cfg["truth"])
    summ = M.curve_summary(*_mr(truth))
    assert summ["m_max"] == pytest.approx(2.048, abs=0.05)
    assert summ["r_1.4"] == pytest.approx(11.70, abs=0.6)
    # the peak-mass star must lie inside the central-density domain the PINN samples
    assert summ["eps_c_at_m_max"] < cfg["sampling"]["eps_c_max"]


def test_nicer_config_has_no_truth_and_bounds_mmax():
    cfg = yaml.safe_load((CONFIGS / "nicer_inference.yaml").read_text())
    assert "truth" not in cfg
    assert cfg["data"]["kind"] == "nicer"
    assert cfg["nicer"]["samples"] is None
    assert cfg["loss"]["mmax_bound"] == 2.0 and cfg["loss"]["mmax_scale"] == 0.1
    assert cfg["train"]["out_dir"] == "results/nicer"


def _mr(eos):
    from ns_pinn.physics.tov_solver import mass_radius_curve

    eps = np.exp(np.linspace(math.log(0.8), math.log(40.0), 200))
    c = mass_radius_curve(eos, eps, rtol=1e-9)
    return c["mass"], c["radius_km"], c["eps_c"]


# ------------------------------------------------------------------ end-to-end smoke (both configs)
def _redirect(cfg: dict, tmp_path: Path) -> dict:
    cfg = json.loads(json.dumps(cfg))  # deep copy
    if cfg["data"]["kind"] == "nicer":
        cfg["nicer"]["mock_path"] = str(tmp_path / "mock.npz")
    else:
        cfg["data"]["path"] = str(tmp_path / "data.npz")
    cfg["train"].update({"warmup_steps": 4, "warmup_lbfgs": 0, "adam_steps": 4, "lbfgs_iters": 2,
                         "lbfgs_mode": "structure", "val_every": 0, "log_every": 100,
                         "ckpt_every": 1000})
    cfg["sampling"].update({"n_collocation": 64, "resample_every": 5})
    cfg["sampling"]["rar"]["enabled"] = False
    cfg["loss"].update({"n_curve": 16, "tov_torch_steps": 24, "distill_n_prof": 4})
    cfg["threads"] = 1
    return cfg


def test_piecewise_config_smoke(tmp_path):
    cfg = _redirect(yaml.safe_load((CONFIGS / "synthetic_piecewise.yaml").read_text()), tmp_path)
    cpath = tmp_path / "cfg.yaml"
    cpath.write_text(yaml.safe_dump(cfg))
    gen = subprocess.run([sys.executable, "-W", "ignore::UserWarning", str(ROOT / "scripts" / "generate_data.py"),
                          "--config", str(cpath)], capture_output=True, text=True, cwd=ROOT)
    assert gen.returncode == 0, gen.stderr[-2000:]
    ds = SyntheticDataset.load(tmp_path / "data.npz")
    assert ds.n == 30 and 1.9 < ds.mass_true.max() < 2.05
    tr = subprocess.run([sys.executable, "-W", "ignore::UserWarning", str(ROOT / "scripts" / "train.py"),
                         "--config", str(cpath), "--out", str(tmp_path / "run")],
                        capture_output=True, text=True, cwd=ROOT)
    assert tr.returncode == 0, tr.stderr[-2000:]
    ev = subprocess.run([sys.executable, "-W", "ignore::UserWarning", str(ROOT / "scripts" / "evaluate.py"),
                         "--config", str(cpath), "--run", str(tmp_path / "run"), "--out", str(tmp_path / "eval")],
                        capture_output=True, text=True, cwd=ROOT)
    assert ev.returncode == 0, ev.stderr[-2000:]
    m = json.loads((tmp_path / "eval" / "metrics.json").read_text())
    assert m["truth"]["m_max"] == pytest.approx(2.048, abs=0.05)
    assert "forward_validated" in m and np.isfinite(m["forward_validated"]["member_mean"]["r_of_m_rel_l2"])
    for f in ("fig1_eos.png", "fig2_cs2.png", "fig3_mass_radius.png"):
        assert (tmp_path / "eval" / f).exists()


def test_nicer_config_smoke_and_mock_title(tmp_path):
    from ns_pinn.data.nicer_loader import load_nicer_likelihood

    cfg = _redirect(yaml.safe_load((CONFIGS / "nicer_inference.yaml").read_text()), tmp_path)
    cpath = tmp_path / "cfg.yaml"
    cpath.write_text(yaml.safe_dump(cfg))
    gen = subprocess.run([sys.executable, "-W", "ignore::UserWarning", str(ROOT / "scripts" / "generate_data.py"),
                          "--config", str(cpath)], capture_output=True, text=True, cwd=ROOT)
    assert gen.returncode == 0, gen.stderr[-2000:]
    assert (tmp_path / "mock.npz").exists()
    tr = subprocess.run([sys.executable, "-W", "ignore::UserWarning", str(ROOT / "scripts" / "train.py"),
                         "--config", str(cpath), "--out", str(tmp_path / "run")],
                        capture_output=True, text=True, cwd=ROOT)
    assert tr.returncode == 0, tr.stderr[-2000:]
    ev = subprocess.run([sys.executable, "-W", "ignore::UserWarning", str(ROOT / "scripts" / "evaluate.py"),
                         "--config", str(cpath), "--run", str(tmp_path / "run"), "--out", str(tmp_path / "eval")],
                        capture_output=True, text=True, cwd=ROOT)
    assert ev.returncode == 0, ev.stderr[-2000:]
    m = json.loads((tmp_path / "eval" / "metrics.json").read_text())
    assert "truth" not in m and "errors" not in m  # inference only: no ground truth to score against
    for f in ("fig1_eos.png", "fig2_cs2.png", "fig3_mass_radius.png"):
        assert (tmp_path / "eval" / f).exists()
    # the mock posteriors must be announced on the figures
    evaluate = _load_script("evaluate")
    _, _, used_mock = load_nicer_likelihood(["J0030+0451"], None, "kde", tmp_path / "mock.npz")
    assert used_mock is True
    assert evaluate.figure_title(True) == "Pipeline demo (mock NICER posteriors)"
    assert evaluate.figure_title(False) is None
