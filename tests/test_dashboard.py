"""Headless tests for the Streamlit dashboard (``app/dashboard.py``) via ``streamlit.testing.v1.AppTest``."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml
from streamlit.testing.v1 import AppTest

from ns_pinn.models.pinn_system import PINNSystem
from ns_pinn.training.trainer import set_precision

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "dashboard.py"
CONFIGS = ROOT / "configs"
TIMEOUT = 600


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _cfg(name: str, tmp_path: Path) -> dict:
    """Copy a repo config into ``tmp_path`` with the data path (and mock file) redirected there."""
    cfg = json.loads(json.dumps(yaml.safe_load((CONFIGS / name).read_text())))
    cfg["threads"] = 1
    if cfg["data"]["kind"] == "nicer":
        cfg["nicer"]["mock_path"] = str(tmp_path / "mock.npz")
    else:
        cfg["data"]["path"] = str(tmp_path / "data.npz")
    path = tmp_path / f"cfg_{Path(name).stem}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return {"cfg": cfg, "path": path}


def _checkpoint(cfg: dict, out_dir: Path, seed: int = 0) -> Path:
    """Save an untrained (but fully constructed) ``final.pt`` -- enough for the dashboard to load."""
    set_precision(cfg)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "final.pt"
    PINNSystem.from_config(cfg, seed=seed).save(path)
    return path


def _open(run_dir: Path, cfg_path: Path) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT)
    at.run()
    at.sidebar.text_input[0].set_value(str(run_dir))
    at.sidebar.text_input[1].set_value(str(cfg_path))
    at.run()
    return at


def test_dashboard_loads_synthetic_run_and_reacts_to_slider(tmp_path):
    c = _cfg("synthetic_polytrope.yaml", tmp_path)
    run = tmp_path / "run"
    _checkpoint(c["cfg"], run)

    at = _open(run, c["path"])
    assert not at.exception
    assert len(at.metric) >= 6  # EoS + Star + M-R cards
    first = at.metric[0].value  # "selected eps_c"
    assert at.sidebar.slider[0].label.startswith(r"$\log_{10}\epsilon_c$")

    at.sidebar.slider[0].set_value(3.0).run()  # 1000 MeV/fm^3
    assert not at.exception
    assert at.metric[0].value != first


def test_dashboard_ensemble_median_and_mock_nicer(tmp_path):
    c = _cfg("nicer_inference.yaml", tmp_path)
    run = tmp_path / "ensemble"
    _checkpoint(c["cfg"], run / "member_0", seed=0)
    _checkpoint(c["cfg"], run / "member_1", seed=1)

    at = _open(run, c["path"])
    assert not at.exception
    # mock posterior notice must be shown (used_mock=True for nicer.samples: null)
    assert any("mock NICER" in w.value for w in at.warning)

    # multi-member ensembles offer the median option; select it and rerun
    member_box = at.sidebar.selectbox[1]
    assert "ensemble median" in list(member_box.options)
    member_box.set_value("ensemble median").run()
    assert not at.exception
    assert len(at.metric) >= 6


def test_dashboard_missing_run_stops_without_exception(tmp_path):
    c = _cfg("synthetic_polytrope.yaml", tmp_path)
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT)
    at.run()
    at.sidebar.text_input[0].set_value(str(tmp_path / "no_such_run"))
    at.sidebar.text_input[1].set_value(str(c["path"]))
    at.run()
    assert not at.exception
    assert any("does not exist" in i.value for i in at.info)


def test_root_streamlit_app_entrypoint_loads_and_switches_preset():
    entry = ROOT / "streamlit_app.py"
    assert entry.exists()
    at = AppTest.from_file(str(entry), default_timeout=TIMEOUT)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 6
    nicer_btns = [b for b in at.sidebar.button if "NICER" in b.label]
    if nicer_btns:
        nicer_btns[0].click().run()
        assert not at.exception
        assert any("mock NICER" in w.value for w in at.warning)
