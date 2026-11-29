"""Mean-field CPU timing pilot on reserved pilot seeds (ADR-0008, GitHub #185).

Times the end-to-end mean-field DUNE fit and its contrast draws on every pilot
dataset in both design cells. The joint last-layer (#187) and spline/ensemble
(#188) tickets add their own timings on the same pilot seeds; the #190 freeze
then applies the protocol's mechanical replication rule to the combined cost.
Pilot seeds are development data, so no confirmation seed is touched here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
import platform
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
_harness = importlib.import_module("experiments._harness")
_dgp = importlib.import_module("experiments.scale_effect_coverage.dgp")
ArtifactPaths = _harness.ArtifactPaths
run_experiment = _harness.run_experiment

from dune_bayes.families import NormalFamily  # noqa: E402
from dune_bayes.model import BayesianNAMLSS  # noqa: E402
from dune_bayes.sampling import draw_predictive  # noqa: E402
from dune_bayes.shapes import BayesianMLP  # noqa: E402
from dune_bayes.utils import EPS, seed_everything  # noqa: E402


def _features(x: np.ndarray, names: Sequence[str]) -> dict[str, torch.Tensor]:
    """Split a covariate matrix into the model's per-feature float32 inputs."""
    return {
        name: torch.as_tensor(x[:, [column]], dtype=torch.float32)
        for column, name in enumerate(names)
    }


def _mean_field_model(
    config: Mapping[str, Any], names: Sequence[str], n_train: int
) -> BayesianNAMLSS:
    """Build the provisional end-to-end mean-field DUNE model."""
    architecture = config["architecture"]
    family = NormalFamily()
    return BayesianNAMLSS(
        formula={
            name: BayesianMLP(
                1,
                family.param_count,
                hidden_dims=[int(width) for width in architecture["hidden_dims"]],
                prior_scale=float(architecture["prior_scale"]),
                kl_divisor=n_train,
                activation=str(architecture["activation"]),
            )
            for name in names
        },
        family=family,
        n_obs=n_train,
    )


def _quantile(values: Sequence[float], level: float) -> float:
    """Empirical quantile of a small timing sample."""
    return float(np.quantile(np.asarray(values, dtype=np.float64), level))


def _run(config: Mapping[str, Any], paths: ArtifactPaths, smoke: bool) -> None:
    """Time every pilot fit and write per-fit rows plus a projection summary."""
    # Thread count is process-global; restore it so in-process callers (tests)
    # do not inherit the single-thread timing setting.
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(int(config["threads"]))
    try:
        _time_pilot(config, paths, smoke)
    finally:
        torch.set_num_threads(previous_threads)


def _time_pilot(config: Mapping[str, Any], paths: ArtifactPaths, smoke: bool) -> None:
    """Fit, draw, and record timings for every pilot dataset in both cells."""
    protocol = _dgp.load_protocol()
    names = _dgp.covariate_names(protocol)
    seeds = list(_dgp.seed_range(protocol, "pilot_data"))
    if smoke:
        seeds = seeds[:1]
    epochs = int(config["training"]["epochs"])
    draws = int(protocol["estimands"]["interval"]["draws"])
    if smoke:
        epochs, draws = min(epochs, 4), min(draws, 32)
    warmup = min(int(config["training"]["warmup_epochs"]), epochs)
    contrast_x = np.vstack(
        [
            _dgp.contrast_rows(protocol, str(feature))
            for feature in protocol["estimands"]["contrasts"]
        ]
    )
    n_train = int(protocol["data"]["rows"]["train"])

    rows: list[dict[str, Any]] = []
    for cell in protocol["cells"]:
        for data_seed in seeds:
            dataset = _dgp.simulate_dataset(protocol, str(cell), data_seed)
            fit_seed = _dgp.method_seed(protocol, data_seed, "mean_field")
            # Re-seed before build so each fit is reproducible on its own
            # (CLAUDE.md re-seed protocol: seed_everything -> build -> fit).
            seed_everything(fit_seed, deterministic=True)
            model = _mean_field_model(config, names, n_train)
            started = time.perf_counter()
            history = model.fit(
                _features(dataset.x_train, names),
                torch.as_tensor(dataset.y_train, dtype=torch.float32),
                epochs=epochs,
                lr=float(config["training"]["learning_rate"]),
                warmup_epochs=warmup,
            )
            fit_seconds = time.perf_counter() - started
            started = time.perf_counter()
            summed = draw_predictive(model, _features(contrast_x, names), T=draws)
            # Contrasts are computed in float64 per draw, as the protocol's
            # equal-tailed intervals will be; column 1 is the raw scale.
            raw_scale = summed.summed_samples[..., 1].double()
            sigma = F.softplus(raw_scale) + EPS
            draw_seconds = time.perf_counter() - started
            finite = bool(
                torch.isfinite(raw_scale).all()
                and torch.isfinite(sigma).all()
                and all(np.isfinite(values[-1]) for values in history.values())
            )
            rows.append(
                {
                    "cell": cell,
                    "data_seed": data_seed,
                    "method_seed": fit_seed,
                    "epochs": epochs,
                    "draws": draws,
                    "fit_seconds": fit_seconds,
                    "draw_seconds": draw_seconds,
                    "finite": finite,
                }
            )

    with (paths.metrics / "timing.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    totals = [row["fit_seconds"] + row["draw_seconds"] for row in rows]
    replications = protocol["replications"]
    workers = int(replications["fallback_trigger"]["workers"])
    projections = {}
    for label, per_cell in (
        ("per_cell", int(replications["per_cell"])),
        ("fallback_per_cell", int(replications["fallback_per_cell"])),
    ):
        cpu_hours = statistics.median(totals) * per_cell * len(protocol["cells"]) / 3600
        projections[label] = {
            "datasets_per_cell": per_cell,
            "mean_field_cpu_hours": cpu_hours,
            "mean_field_wall_clock_hours": cpu_hours / workers,
        }
    summary = {
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": hashlib.sha256(_dgp.PROTOCOL_PATH.read_bytes()).hexdigest(),
        "smoke": smoke,
        "threads": int(config["threads"]),
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "fits": len(rows),
        "non_finite_fits": sum(not row["finite"] for row in rows),
        "fit_seconds": {
            "median": statistics.median(row["fit_seconds"] for row in rows),
            "p90": _quantile([row["fit_seconds"] for row in rows], 0.9),
            "max": max(row["fit_seconds"] for row in rows),
        },
        "draw_seconds": {
            "median": statistics.median(row["draw_seconds"] for row in rows),
            "max": max(row["draw_seconds"] for row in rows),
        },
        "workers": workers,
        "projection": projections,
        "scope": (
            "Mean-field fit plus contrast draws only. Joint last-layer, spline "
            "BAMLSS, ensemble, and conditional NUTS timings on these pilot "
            "seeds are added by #187/#188 before the #190 freeze."
        ),
    }
    (paths.metrics / "timing_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Run the mean-field timing pilot.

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
