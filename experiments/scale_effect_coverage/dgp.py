"""Shared data-generating process and analytic truth (ADR-0008, GitHub #185).

The scale-effect coverage study (Wayfinder map #184) has exactly one
implementation of its frozen data-generating process, true contrasts, and seed
derivation. Every downstream ticket (#187, #188, #190) imports this module
instead of re-deriving the protocol, so a protocol change can only happen
through ``protocol.yaml``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.special import ndtr

from dune_bayes.utils import EPS

PROTOCOL_PATH = Path(__file__).with_name("protocol.yaml")
SCALES = ("raw_scale", "response_scale")


@dataclass(frozen=True)
class SimulatedDataset:
    """One independent draw of the frozen design, already split by role.

    Attributes:
        data_seed: Protocol data seed that generated every row.
        cell: Design cell name (``"A"`` or ``"B"``).
        rho: Gaussian-copula correlation of the correlated covariate pair.
        x_train: Training covariates, shape ``(n_train, p)``.
        y_train: Training responses, shape ``(n_train,)``.
        x_validation: Validation covariates for stopping or selection.
        y_validation: Validation responses.
        x_test: Held-out covariates for CRPS and NLL scoring.
        y_test: Held-out responses.
    """

    data_seed: int
    cell: str
    rho: float
    x_train: np.ndarray
    y_train: np.ndarray
    x_validation: np.ndarray
    y_validation: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def load_protocol(path: str | Path = PROTOCOL_PATH) -> dict[str, Any]:
    """Read the frozen study protocol.

    Args:
        path: Protocol YAML file; defaults to the versioned study protocol.

    Returns:
        The parsed protocol mapping.
    """
    protocol = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(protocol, dict):
        raise ValueError(f"protocol at {path} is not a mapping")
    return protocol


def covariate_names(protocol: Mapping[str, Any]) -> list[str]:
    """Return covariate names in column order."""
    return [str(name) for name in protocol["data"]["covariates"]["names"]]


def _effect(specification: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    """Evaluate one centered truth effect on covariate values."""
    kind = specification["kind"]
    if kind == "zero":
        return np.zeros_like(x)
    phase = float(specification["frequency"]) * np.pi * x
    if kind == "sin":
        basis = np.sin(phase)
    elif kind == "cos":
        basis = np.cos(phase)
    else:
        raise ValueError(f"unknown effect kind {kind!r}")
    return float(specification["amplitude"]) * basis


def true_effect(
    protocol: Mapping[str, Any], parameter: str, feature: str, values: np.ndarray
) -> np.ndarray:
    """One feature's centered truth effect on one distributional parameter.

    Args:
        protocol: Frozen study protocol.
        parameter: ``"location"`` or ``"raw_scale"``.
        feature: Covariate name.
        values: Covariate values at which to evaluate the effect.

    Returns:
        Effect values with the shape of ``values``.
    """
    specification = protocol["data"]["truth"][parameter]["effects"][feature]
    return _effect(specification, np.asarray(values, dtype=np.float64))


def _predictor(
    protocol: Mapping[str, Any], parameter: str, x: np.ndarray
) -> np.ndarray:
    """Sum the intercept and every truth effect for one distributional parameter."""
    truth = protocol["data"]["truth"][parameter]
    total = np.full(x.shape[0], float(truth["intercept"]), dtype=np.float64)
    for column, name in enumerate(covariate_names(protocol)):
        total = total + _effect(truth["effects"][name], x[:, column])
    return total


def true_location(protocol: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    """True conditional mean at covariate rows ``x`` of shape ``(n, p)``."""
    return _predictor(protocol, "location", x)


def true_raw_scale(protocol: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    """True pre-link scale predictor at covariate rows ``x``."""
    return _predictor(protocol, "raw_scale", x)


def scale_link(raw_scale: np.ndarray) -> np.ndarray:
    """Map a pre-link scale predictor to σ exactly as ``NormalFamily`` does.

    ``logaddexp(0, η)`` is softplus without overflow for large ``η``; the
    ``EPS`` floor matches the family's link so the truth and the fitted model
    share one parameter space (numerical rule 1).
    """
    return np.asarray(np.logaddexp(0.0, raw_scale) + EPS, dtype=np.float64)


def true_scale(protocol: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    """True conditional standard deviation σ at covariate rows ``x``."""
    return scale_link(true_raw_scale(protocol, x))


def contrast_rows(protocol: Mapping[str, Any], feature: str) -> np.ndarray:
    """Covariate rows ``[a, b]`` for one contrast at the reference profile.

    Args:
        protocol: Frozen study protocol.
        feature: Contrasted covariate name.

    Returns:
        Array of shape ``(2, p)``: row 0 sets ``feature`` to ``a`` and row 1
        to ``b``; every other covariate takes its reference-profile value.
    """
    estimands = protocol["estimands"]
    names = covariate_names(protocol)
    profile = np.array(
        [float(estimands["reference_profile"][name]) for name in names],
        dtype=np.float64,
    )
    contrast = estimands["contrasts"][feature]
    rows = np.vstack([profile, profile])
    column = names.index(feature)
    rows[0, column] = float(contrast["a"])
    rows[1, column] = float(contrast["b"])
    return rows


def true_contrasts(protocol: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Analytic raw-scale and response-scale truth for every primary contrast.

    Args:
        protocol: Frozen study protocol.

    Returns:
        ``{feature: {"raw_scale": Δη, "response_scale": Δσ}}``.
    """
    truths: dict[str, dict[str, float]] = {}
    for feature in protocol["estimands"]["contrasts"]:
        raw = true_raw_scale(protocol, contrast_rows(protocol, str(feature)))
        sigma = scale_link(raw)
        truths[str(feature)] = {
            "raw_scale": float(raw[1] - raw[0]),
            "response_scale": float(sigma[1] - sigma[0]),
        }
    return truths


def method_seed(
    protocol: Mapping[str, Any], data_seed: int, method: str, member: int = 0
) -> int:
    """Derive the seed one method uses on one dataset.

    ``SeedSequence`` hashing keeps every (dataset, method, member) stream
    independent without hand-chosen offsets that could collide.

    Args:
        protocol: Frozen study protocol supplying the method ids.
        data_seed: Protocol data seed of the dataset.
        method: Method key under ``protocol["methods"]``.
        member: Ensemble member or chain index; 0 for single fits.

    Returns:
        A 32-bit seed suitable for ``seed_everything`` or an RNG constructor.
    """
    method_id = int(protocol["methods"][method]["id"])
    state = np.random.SeedSequence([int(data_seed), method_id, int(member)])
    return int(state.generate_state(1, dtype=np.uint32)[0])


def seed_range(protocol: Mapping[str, Any], name: str) -> range:
    """Inclusive seed range ``protocol["seeds"][name]`` as a Python range."""
    bounds = protocol["seeds"][name]
    return range(int(bounds["first"]), int(bounds["last"]) + 1)


def _correlation(protocol: Mapping[str, Any], rho: float) -> np.ndarray:
    """Gaussian-copula correlation matrix for one design cell."""
    names = covariate_names(protocol)
    first, second = (
        names.index(str(name))
        for name in protocol["data"]["covariates"]["correlated_pair"]
    )
    correlation = np.eye(len(names), dtype=np.float64)
    correlation[first, second] = correlation[second, first] = rho
    return correlation


def simulate_dataset(
    protocol: Mapping[str, Any], cell: str, data_seed: int
) -> SimulatedDataset:
    """Draw one dataset of the frozen design.

    The latent standard normals and response noise depend only on
    ``data_seed``, so both cells share them (common random numbers) and differ
    only through the copula correlation.

    Args:
        protocol: Frozen study protocol.
        cell: Design cell name under ``protocol["cells"]``.
        data_seed: Protocol data seed (pilot or confirmation range).

    Returns:
        The split dataset in float64.
    """
    rho = float(protocol["cells"][cell]["rho"])
    rows = protocol["data"]["rows"]
    n_train, n_validation, n_test = (
        int(rows["train"]),
        int(rows["validation"]),
        int(rows["test"]),
    )
    total = n_train + n_validation + n_test
    p = len(covariate_names(protocol))
    rng = np.random.default_rng(method_seed(protocol, data_seed, "data"))
    latent_iid = rng.standard_normal((total, p))
    noise = rng.standard_normal(total)
    # Lower-triangular Cholesky keeps the first pair member's latent column
    # identical across cells; only its partner moves with rho.
    latent = latent_iid @ np.linalg.cholesky(_correlation(protocol, rho)).T
    # Probability-integral transform: uniform marginals on the support.
    low, high = (float(bound) for bound in protocol["data"]["covariates"]["support"])
    x = low + (high - low) * ndtr(latent)
    y = true_location(protocol, x) + true_scale(protocol, x) * noise
    validation_end = n_train + n_validation
    return SimulatedDataset(
        data_seed=int(data_seed),
        cell=cell,
        rho=rho,
        x_train=x[:n_train],
        y_train=y[:n_train],
        x_validation=x[n_train:validation_end],
        y_validation=y[n_train:validation_end],
        x_test=x[validation_end:],
        y_test=y[validation_end:],
    )
