"""Mean-field timing pilot smoke test (GitHub #185)."""

from __future__ import annotations

import csv
import importlib
import json
from pathlib import Path

import yaml


def test_smoke_pilot_writes_timing_rows_and_projection(tmp_path: Path) -> None:
    """The reduced pilot times one pilot seed per cell and projects the budget."""
    source = Path("experiments/scale_effect_coverage/pilot-timing.yaml")
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["artifacts"]["root"] = str(tmp_path)
    config_path = tmp_path / "pilot-timing.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    pilot = importlib.import_module("experiments.scale_effect_coverage.pilot_timing")

    pilot.main([str(config_path), "--smoke"])

    run = tmp_path / config["experiment"] / config["artifacts"]["run_name"]
    with (run / "metrics" / "timing.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    summary = json.loads((run / "metrics" / "timing_summary.json").read_text())

    assert [(row["cell"], row["data_seed"]) for row in rows] == [
        ("A", "18401"),
        ("B", "18401"),
    ]
    assert all(row["finite"] == "True" for row in rows)
    assert summary["fits"] == 2
    assert summary["non_finite_fits"] == 0
    assert summary["projection"]["per_cell"]["datasets_per_cell"] == 500
    assert summary["projection"]["fallback_per_cell"]["datasets_per_cell"] == 300
    assert summary["projection"]["per_cell"]["mean_field_wall_clock_hours"] > 0
