"""Export checkpoint-backed BaryonX results for an offline frontend build.

The export uses the existing FastAPI service layer and does not retrain models or
modify the PINN implementation. The resulting JSON files are safe to serve as
static assets from ``frontend/public``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "frontend" / "public" / "data"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import service  # noqa: E402


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def _static_detail(detail: dict) -> dict:
    """Expose only the checkpoint included in the static bundle."""
    result = dict(detail)
    result["default_checkpoint"] = "best.pt"
    result["available_checkpoints"] = ["best.pt"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out

    details: list[dict] = []
    written = 0

    for experiment in service.list_experiments():
        experiment_id = experiment["id"]
        detail = _static_detail(service.get_experiment_detail(experiment_id, "best.pt"))
        details.append(detail)

        members = ["ensemble_median", *detail["members"]] if detail["is_ensemble"] else detail["members"]
        default_eps = float(detail["domain"]["default_eps_c_mev"])
        eps_grid = sorted(
            {
                float(detail["domain"]["eps_min_mev"]),
                default_eps,
                float(detail["domain"]["eps_max_mev"]),
            }
        )

        eos_by_member: dict[str, dict] = {}
        mr_by_member: dict[str, dict] = {}
        profiles_by_member: dict[str, list[dict]] = {}
        for member in members:
            eos_by_member[member] = service.get_eos_data(
                experiment_id, "best.pt", member=member, eps_c_mev=default_eps
            )
            mr_by_member[member] = service.get_mass_radius_data(
                experiment_id, "best.pt", member=member
            )
            profiles_by_member[member] = [
                {
                    "eps_c_mev": eps_c,
                    "data": service.get_star_profile(
                        experiment_id, "best.pt", member=member, eps_c_mev=eps_c
                    ),
                }
                for eps_c in eps_grid
            ]

        record = {
            "detail": detail,
            "eos": eos_by_member,
            "mass_radius": mr_by_member,
            "profiles": profiles_by_member,
            "metrics": service.get_metrics_data(experiment_id, "best.pt"),
        }
        _write_json(out / "runs" / experiment_id / "best.json", record)
        written += 1

    summaries = []
    for detail in details:
        summary = dict(detail)
        for key in ("config", "domain", "anchor", "representative_member", "is_ensemble", "metrics"):
            summary.pop(key, None)
        summaries.append(summary)
    _write_json(out / "manifest.json", {"mode": "static", "experiments": summaries})

    print(f"Exported {written} static experiment bundles to {out}")
    for detail in details:
        path = out / "runs" / detail["id"] / "best.json"
        print(f"  {detail['id']}: {path.stat().st_size / 1024:.1f} KiB")


if __name__ == "__main__":
    main()
