"""Six-coefficient curvature reproduction tests (ADR-0008, GitHub #186)."""

from __future__ import annotations

import csv
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

pytestmark = pytest.mark.hmc

_SOURCE = Path("experiments/scale_effect_coverage/six-coefficient.yaml")
_CANONICAL = Path("experiments/scale_effect_coverage/results/six-coefficient")
_METHODS = {
    "mean_field",
    "nuts",
    "nuts_rerun",
    "diagonal_curvature",
    "full_curvature",
}


def _module() -> Any:
    return importlib.import_module("experiments.scale_effect_coverage.six_coefficient")


def _write_config(tmp_path: Path, **mode_fit: int) -> tuple[Path, Path]:
    """Copy the canonical config into ``tmp_path`` with optional fit overrides."""
    config = yaml.safe_load(_SOURCE.read_text(encoding="utf-8"))
    config["artifacts"]["root"] = str(tmp_path)
    config["mode_fit"].update(mode_fit)
    path = tmp_path / "six-coefficient.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    run = tmp_path / config["experiment"] / config["artifacts"]["run_name"]
    return path, run


def _rows(run: Path) -> list[dict[str, str]]:
    with (run / "metrics" / "parameter_intervals.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def test_torch_hessian_matches_numpyro_potential_energy() -> None:
    """Torch curvature equals JAX's Hessian of the model NUTS samples."""
    data = {
        "x1": np.array([-1.0, -0.2, 0.4, 1.1]),
        "x2": np.array([0.7, -0.5, 0.3, -1.2]),
        "y": np.array([-0.8, 0.1, 0.9, 1.4]),
    }
    theta = np.array([0.75, -0.15, -0.35, 0.2, 0.1, -0.4])

    log_joint = _module().log_joint_parity(data, theta)
    hessian = _module().hessian_parity(data, theta)

    # Both are exact float64 autodiff of the same density; the residual is
    # last-bit rounding relative to the largest curvature entry.
    assert log_joint["max_abs_difference"] < 1e-10
    assert hessian["max_abs_difference"] <= 1e-10 * hessian["max_abs_entry"]


def test_smoke_run_writes_every_reproduction_artifact(tmp_path: Path) -> None:
    """The smoke path yields the interval table, parity, curvature, and NUTS."""
    config, run = _write_config(tmp_path)

    _module().main([str(config), "--smoke"])

    rows = _rows(run)
    assert {row["method"] for row in rows} == _METHODS
    assert len(rows) == 6 * len(_METHODS)
    reproduction = _json(run / "metrics" / "reproduction.json")
    curvature = _json(run / "metrics" / "curvature.json")
    nuts = _json(run / "metrics" / "nuts.json")
    parity = _json(run / "metrics" / "parity.json")
    assert (run / "arrays" / "curvature.npz").is_file()
    assert curvature["mode_fit"]["status"] == "converged"
    assert curvature["full_curvature"]["positive_definite"]
    assert parity["log_joint"]["mode"]["max_abs_difference"] < 1e-10
    assert nuts["archived"]["chains"] == 4
    assert nuts["rerun"]["chains"] == 2
    # The curvature fit runs at full size even in smoke, so the exploratory
    # claim is checkable here.
    assert reproduction["reproduces"]["full_curvature"]
    assert reproduction["sign_conclusion_changes"]


def test_failed_mode_fit_is_retained_in_the_artifacts(tmp_path: Path) -> None:
    """A fit stopped before convergence still writes labelled rows."""
    config, run = _write_config(tmp_path, max_lbfgs_iterations=0, max_newton_steps=0)

    _module().main([str(config), "--smoke"])

    curvature_rows = [row for row in _rows(run) if row["method"].endswith("_curvature")]
    assert len(curvature_rows) == 12
    assert {row["status"] for row in curvature_rows} == {"not_converged"}
    curvature = _json(run / "metrics" / "curvature.json")
    assert curvature["mode_fit"]["status"] == "not_converged"
    reproduction = _json(run / "metrics" / "reproduction.json")
    assert not reproduction["checks"]["mode_converged"]
    assert reproduction["verdict"] == "not_reproduced"


def test_canonical_run_reproduces_the_exploratory_sign_change() -> None:
    """The promoted run reproduces the interval and passes every check."""
    reproduction = _json(_CANONICAL / "metrics" / "reproduction.json")
    nuts = _json(_CANONICAL / "metrics" / "nuts.json")

    assert reproduction["verdict"] == "reproduced"
    assert all(reproduction["reproduces"].values())
    assert all(reproduction["checks"].values())
    assert reproduction["signs"]["mean_field"] == "positive"
    assert reproduction["signs"]["diagonal_curvature"] == "positive"
    assert reproduction["signs"]["nuts"] == "includes_zero"
    assert reproduction["signs"]["full_curvature"] == "includes_zero"
    assert nuts["rerun_passes_contract"]
