"""Six-coefficient curvature reproduction against NUTS (ADR-0008, GitHub #186).

The archived ``hmc_agreement`` study fits a Normal location–scale model with
two correlated linear features (correlation 0.85) and six coefficients by
mean-field VI and NUTS. An exploratory analysis found that mean-field VI's 90%
interval for the second feature's raw-scale slope excludes zero while NUTS and
a full Laplace approximation include it. This run reproduces that analysis
through the study's curvature module: at the archived data and priors it fits
one posterior mode, computes diagonal and full curvature there, and compares
all six coefficient intervals with the stored VI and NUTS intervals. A
same-key NUTS rerun measures how far the archived reference itself moves under
the installed JAX and NumPyro.

Protocol v1 (GitHub #185) labels this reproduction illustrative: it gates no
outcome and touches no study seed. ``--smoke`` shortens only the NUTS rerun;
the curvature fit is cheap and always runs at full size.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
_harness = importlib.import_module("experiments._harness")
_curvature = importlib.import_module("experiments.scale_effect_coverage.curvature")
# The archive's own generator, model, and sampler: identical data, priors, and
# NUTS settings by construction rather than by re-implementation.
_archive = importlib.import_module("experiments.hmc_agreement.run")
_fixed_model = importlib.import_module("experiments.hmc_agreement.model")
ArtifactPaths = _harness.ArtifactPaths
run_experiment = _harness.run_experiment

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from numpyro.infer.util import potential_energy  # noqa: E402

_GROUPS = ("x1_weight", "x2_weight", "intercept")
_LABELS = ("loc", "raw_scale")
PARAMETERS = tuple(f"{group}[{label}]" for group in _GROUPS for label in _LABELS)
CURVATURES = ("diagonal_curvature", "full_curvature")
METHODS = ("mean_field", "nuts", "nuts_rerun", *CURVATURES)

Data = Mapping[str, np.ndarray]
Interval = tuple[float, float, float]


def _unflatten(theta: Any) -> dict[str, Any]:
    """Split a flat six-vector into the archive's parameter groups."""
    return {group: theta[2 * i : 2 * i + 2] for i, group in enumerate(_GROUPS)}


def _flatten(parameters: Mapping[str, Any]) -> np.ndarray:
    """Concatenate the archive's parameter groups in table order."""
    return np.concatenate([np.asarray(parameters[group]) for group in _GROUPS])


def _negative_log_joint(data: Data) -> Any:
    """Differentiable negative log joint of the archived fixed model."""

    def objective(theta: torch.Tensor) -> torch.Tensor:
        return -_fixed_model.torch_log_joint_tensor(data, _unflatten(theta))

    return objective


def _numpyro_potential(data: Data) -> Any:
    """Negative log joint of the exact model NUTS samples, as a JAX function."""

    def potential(theta: jax.Array) -> jax.Array:
        return potential_energy(
            _fixed_model.numpyro_model, (data,), {}, _unflatten(theta)
        )

    return potential


def log_joint_parity(data: Data, theta: np.ndarray) -> dict[str, float]:
    """Evaluate the log joint through three independent routes.

    Args:
        data: Arrays ``x1``, ``x2``, and ``y``.
        theta: Flat parameter vector in :data:`PARAMETERS` order.

    Returns:
        Each route's value and the largest absolute disagreement with Torch.
    """
    parameters = _unflatten(np.asarray(theta, dtype=np.float64))
    values = {
        "torch": _fixed_model.torch_log_joint(data, parameters),
        "jax": _fixed_model.jax_log_joint(data, parameters),
        "numpyro": -float(_numpyro_potential(data)(jnp.asarray(theta))),
    }
    values["max_abs_difference"] = max(
        abs(values[route] - values["torch"]) for route in ("jax", "numpyro")
    )
    return values


def hessian_parity(data: Data, theta: np.ndarray) -> dict[str, float]:
    """Compare the Torch curvature with JAX's Hessian of the NUTS potential.

    Args:
        data: Arrays ``x1``, ``x2``, and ``y``.
        theta: Flat parameter vector in :data:`PARAMETERS` order.

    Returns:
        The largest absolute entry difference and the largest absolute entry.
    """
    point = torch.as_tensor(np.asarray(theta), dtype=torch.float64)
    torch_hessian = _curvature.precision_at(_negative_log_joint(data), point).numpy()
    jax_hessian = np.asarray(
        jax.hessian(_numpyro_potential(data))(jnp.asarray(theta, dtype=jnp.float64))
    )
    return {
        "max_abs_difference": float(np.max(np.abs(torch_hessian - jax_hessian))),
        "max_abs_entry": float(np.max(np.abs(jax_hessian))),
    }


def _sign(lower: float, upper: float) -> str:
    """Sign conclusion of an interval."""
    if math.isnan(lower) or math.isnan(upper):
        return "undetermined"
    if lower > 0.0:
        return "positive"
    if upper < 0.0:
        return "negative"
    return "includes_zero"


def _read_archive(canonical: Path) -> tuple[dict[str, dict[str, Interval]], Any]:
    """Stored mean-field VI and NUTS intervals plus NUTS diagnostics."""
    intervals: dict[str, dict[str, Interval]] = {"mean_field": {}, "nuts": {}}
    path = canonical / "metrics" / "parameter_intervals.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            for method, prefix in (("mean_field", "vi"), ("nuts", "nuts")):
                intervals[method][row["parameter"]] = (
                    float(row[f"{prefix}_lower"]),
                    float(row[f"{prefix}_center"]),
                    float(row[f"{prefix}_upper"]),
                )
    diagnostics = json.loads(
        (canonical / "metrics" / "diagnostics.json").read_text(encoding="utf-8")
    )
    return intervals, diagnostics


def _passes_contract(
    diagnostics: Mapping[str, float], contract: Mapping[str, float]
) -> bool:
    """Whether a NUTS run meets the archived convergence contract."""
    return bool(
        diagnostics["r_hat_max"] <= contract["r_hat_at_most"]
        and diagnostics["ess_bulk_min"] >= contract["ess_bulk_at_least"]
        and diagnostics["divergences"] <= contract["divergences_at_most"]
    )


def _nuts_rerun(
    reference: Mapping[str, Any], data: Data, mass: float, *, smoke: bool
) -> tuple[dict[str, Interval], dict[str, Any]]:
    """Rerun the archived NUTS configuration and reduce it to intervals."""
    samples, diagnostics = _archive._run_nuts(reference, data, smoke=smoke)
    intervals: dict[str, Interval] = {}
    for group in _GROUPS:
        lower, center, upper = _archive._interval(samples[group], mass)
        for index, label in enumerate(_LABELS):
            intervals[f"{group}[{label}]"] = (
                float(lower[index]),
                float(center[index]),
                float(upper[index]),
            )
    return intervals, diagnostics


def _row_status(fit: Any, approximation: Any) -> str:
    """One status per curvature row; a failed mode outranks its curvature."""
    return fit.status if not fit.converged else approximation.status


def _interval_rows(
    intervals: Mapping[str, Mapping[str, Interval]], statuses: Mapping[str, str]
) -> list[dict[str, Any]]:
    """Long-format comparison of every method against the archived NUTS."""
    rows: list[dict[str, Any]] = []
    for parameter in PARAMETERS:
        nuts_lower, nuts_center, nuts_upper = intervals["nuts"][parameter]
        nuts_width = nuts_upper - nuts_lower
        for method in METHODS:
            lower, center, upper = intervals[method][parameter]
            rows.append(
                {
                    "parameter": parameter,
                    "method": method,
                    "status": statuses[method],
                    "lower": lower,
                    "center": center,
                    "upper": upper,
                    "width": upper - lower,
                    "sign": _sign(lower, upper),
                    "width_ratio_to_nuts": (upper - lower) / nuts_width,
                    # Signed, in archived-NUTS widths: the agreement scale
                    # the archived study and protocol v1 both use.
                    "center_shift_nuts_widths": (center - nuts_center) / nuts_width,
                }
            )
    return rows


def _summaries(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """Per-method width-ratio and center-shift ranges across parameters."""
    summary: dict[str, dict[str, float]] = {}
    for method in METHODS:
        ratios = [row["width_ratio_to_nuts"] for row in rows if row["method"] == method]
        shifts = [
            abs(row["center_shift_nuts_widths"])
            for row in rows
            if row["method"] == method
        ]
        summary[method] = {
            "median_width_ratio_to_nuts": float(np.median(ratios)),
            "min_width_ratio_to_nuts": float(np.min(ratios)),
            "max_width_ratio_to_nuts": float(np.max(ratios)),
            "max_abs_center_shift_nuts_widths": float(np.max(shifts)),
        }
    return summary


def _jsonable(value: Any) -> Any:
    """Map non-finite floats to ``None`` so artifacts are strict JSON."""
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, float | np.floating):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def _run(config: Mapping[str, Any], paths: ArtifactPaths, smoke: bool) -> None:
    """Fit, approximate, compare, and record the reproduction."""
    reference = yaml.safe_load(
        (_ROOT / config["reference"]["config"]).read_text(encoding="utf-8")
    )
    # Always the full archived dataset: the archive's smoke path truncates n.
    data = _archive._generate_data(reference, smoke=False)
    mass = float(reference["comparison"]["credible_mass"])
    archived, archived_diagnostics = _read_archive(
        _ROOT / config["reference"]["canonical"]
    )

    fit_config = config["mode_fit"]
    objective = _negative_log_joint(data)
    fit = _curvature.fit_mode(
        objective,
        torch.zeros(len(PARAMETERS), dtype=torch.float64),
        max_lbfgs_iterations=int(fit_config["max_lbfgs_iterations"]),
        max_newton_steps=int(fit_config["max_newton_steps"]),
        decrement_tolerance=float(fit_config["decrement_tolerance"]),
    )
    precision = _curvature.precision_at(objective, fit.mode)
    tolerance = float(config["curvature"]["solve_residual_tolerance"])
    approximations = {
        "diagonal_curvature": _curvature.laplace(
            precision,
            fit.mode,
            _curvature.diagonal_blocks(len(PARAMETERS)),
            solve_residual_tolerance=tolerance,
        ),
        "full_curvature": _curvature.laplace(
            precision,
            fit.mode,
            _curvature.full_blocks(len(PARAMETERS)),
            solve_residual_tolerance=tolerance,
        ),
    }

    rerun, rerun_diagnostics = _nuts_rerun(reference, data, mass, smoke=smoke)
    intervals: dict[str, Mapping[str, Interval]] = {**archived, "nuts_rerun": rerun}
    contract = config["nuts_contract"]
    statuses = {
        "mean_field": "archived",
        "nuts": "archived",
        "nuts_rerun": (
            "ok" if _passes_contract(rerun_diagnostics, contract) else "failed_contract"
        ),
    }
    for name, approximation in approximations.items():
        unit = torch.eye(len(PARAMETERS), dtype=torch.float64)
        intervals[name] = {
            parameter: approximation.contrast_interval(unit[index], mass)
            for index, parameter in enumerate(PARAMETERS)
        }
        statuses[name] = _row_status(fit, approximation)
    rows = _interval_rows(intervals, statuses)

    with (paths.metrics / "parameter_intervals.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    mode = fit.mode.numpy()
    truth = _flatten(reference["data"]["truth"])
    parity = {
        "log_joint": {
            "truth": log_joint_parity(data, truth),
            "mode": log_joint_parity(data, mode),
        },
        "hessian_at_mode": hessian_parity(data, mode),
    }
    parity_config = config["parity"]
    log_joint_ok = all(
        parity["log_joint"][point]["max_abs_difference"]
        <= float(parity_config["log_joint_atol"])
        for point in ("truth", "mode")
    )
    hessian = parity["hessian_at_mode"]
    hessian_ok = hessian["max_abs_difference"] <= float(
        parity_config["hessian_rtol"]
    ) * max(1.0, hessian["max_abs_entry"])
    _write_json(paths.metrics / "parity.json", parity)

    _write_json(
        paths.metrics / "curvature.json",
        {
            "mode_fit": {
                "status": fit.status,
                "newton_decrement": fit.newton_decrement,
                "gradient_max_abs": fit.gradient_max_abs,
                "newton_steps": fit.newton_steps,
                "mode": dict(zip(PARAMETERS, mode.tolist(), strict=True)),
            },
            **{
                name: {
                    "status": approximation.status,
                    "positive_definite": approximation.positive_definite,
                    "min_eigenvalue": approximation.min_eigenvalue,
                    "condition_number": approximation.condition_number,
                    "solve_residual": approximation.solve_residual,
                }
                for name, approximation in approximations.items()
            },
        },
    )
    np.savez(
        paths.arrays / "curvature.npz",
        parameters=np.asarray(PARAMETERS),
        mode=mode,
        precision=precision.numpy(),
        **{
            f"{name}_covariance": approximation.covariance.numpy()
            for name, approximation in approximations.items()
        },
    )

    differences = {
        parameter: {
            bound: rerun[parameter][index] - archived["nuts"][parameter][index]
            for index, bound in enumerate(("lower", "center", "upper"))
        }
        for parameter in PARAMETERS
    }
    archived_passes = _passes_contract(archived_diagnostics, contract)
    rerun_passes = _passes_contract(rerun_diagnostics, contract)
    _write_json(
        paths.metrics / "nuts.json",
        {
            "contract": contract,
            "archived": archived_diagnostics,
            "archived_passes_contract": archived_passes,
            "rerun": rerun_diagnostics,
            "rerun_passes_contract": rerun_passes,
            "rerun_minus_archived": differences,
            "rerun_max_abs_difference": max(
                abs(value)
                for bounds in differences.values()
                for value in bounds.values()
            ),
            "versions": {
                "jax": jax.__version__,
                "numpyro": importlib.import_module("numpyro").__version__,
            },
        },
    )

    exploratory = config["exploratory"]
    focus = str(exploratory["parameter"])
    explored = {
        method: tuple(float(bound) for bound in bounds)
        for method, bounds in exploratory["intervals"].items()
    }
    reproduced = {
        method: (intervals[method][focus][0], intervals[method][focus][2])
        for method in explored
    }
    gaps = {
        method: max(
            abs(reproduced[method][0] - explored[method][0]),
            abs(reproduced[method][1] - explored[method][1]),
        )
        for method in explored
    }
    reproduces = {
        method: bool(gap <= float(exploratory["tolerance"]))
        for method, gap in gaps.items()
    }
    signs = {
        method: _sign(intervals[method][focus][0], intervals[method][focus][2])
        for method in METHODS
    }
    sign_change = bool(
        signs["mean_field"] in ("positive", "negative")
        and signs["nuts"] == "includes_zero"
        and signs["full_curvature"] == "includes_zero"
    )
    checks = {
        "mode_converged": fit.converged,
        "diagonal_curvature_ok": approximations["diagonal_curvature"].status == "ok",
        "full_curvature_ok": approximations["full_curvature"].status == "ok",
        "log_joint_parity": log_joint_ok,
        "hessian_parity": hessian_ok,
        "archived_nuts_contract": archived_passes,
    }
    _write_json(
        paths.metrics / "reproduction.json",
        {
            "parameter": focus,
            "credible_mass": mass,
            "tolerance": float(exploratory["tolerance"]),
            "exploratory": explored,
            "reproduced": reproduced,
            "max_abs_difference": gaps,
            "reproduces": reproduces,
            "signs": signs,
            "sign_conclusion_changes": sign_change,
            "summary": _summaries(rows),
            "checks": checks,
            "verdict": (
                "reproduced"
                if all(reproduces.values()) and sign_change and all(checks.values())
                else "not_reproduced"
            ),
        },
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Run the six-coefficient reproduction from its config.

    Args:
        argv: Optional CLI arguments; defaults to ``sys.argv``.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    run_experiment(args.config, smoke=args.smoke, experiment=_run)


if __name__ == "__main__":
    main()
