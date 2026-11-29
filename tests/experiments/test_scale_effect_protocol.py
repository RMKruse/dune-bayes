"""Frozen scale-effect protocol and shared DGP boundary tests (GitHub #185)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, stats

from dune_bayes.utils import EPS
from experiments.scale_effect_coverage.dgp import (
    SCALES,
    contrast_rows,
    covariate_names,
    load_protocol,
    method_seed,
    seed_range,
    simulate_dataset,
    true_contrasts,
    true_effect,
    true_location,
    true_scale,
)

PROTOCOL = load_protocol()


def _hand_softplus(value: float) -> float:
    """Independent scalar softplus reference (log1p form, no numpy)."""
    return math.log1p(math.exp(value))


def test_frozen_truth_matches_hand_computed_contrasts() -> None:
    """Stored truth equals an independent scalar derivation of Δη and Δσ."""
    # x1 raw-scale effect 0.5 sin(pi x / 2) at ±0.5; x4 = 0 contributes
    # 0.3 cos(0) = 0.3 to both endpoints; the intercept is -0.43.
    raw_b = 0.5 * math.sin(math.pi / 4)
    raw_a = 0.5 * math.sin(-math.pi / 4)
    eta_b, eta_a = -0.43 + raw_b + 0.3, -0.43 + raw_a + 0.3
    expected = {
        "x1": {
            "raw_scale": raw_b - raw_a,
            "response_scale": _hand_softplus(eta_b) - _hand_softplus(eta_a),
        },
        "x2": {"raw_scale": 0.0, "response_scale": 0.0},
    }
    stored = PROTOCOL["estimands"]["truth"]
    computed = true_contrasts(PROTOCOL)

    for feature, scales in expected.items():
        for scale in SCALES:
            # 1e-12 absorbs float64 rounding between log1p/exp and logaddexp;
            # the EPS floor cancels exactly in the Δσ difference.
            assert computed[feature][scale] == pytest.approx(scales[scale], abs=1e-12)
            assert stored[feature][scale] == pytest.approx(scales[scale], abs=1e-12)


def test_truth_effects_are_population_centered() -> None:
    """Every truth effect integrates to zero under the uniform marginal."""
    low, high = PROTOCOL["data"]["covariates"]["support"]
    for parameter in ("location", "raw_scale"):
        for feature in covariate_names(PROTOCOL):
            mean, _ = integrate.quad(
                lambda value, parameter=parameter, feature=feature: float(
                    true_effect(PROTOCOL, parameter, feature, np.array([value]))[0]
                ),
                low,
                high,
            )
            # quad is accurate to ~1e-14 on these smooth integrands; 1e-10
            # still flags any real centering offset.
            assert mean / (high - low) == pytest.approx(0.0, abs=1e-10), (
                parameter,
                feature,
            )


def test_predictors_assemble_intercept_plus_effects() -> None:
    """Location and σ reconstruct from the intercept plus per-feature effects."""
    dataset = simulate_dataset(PROTOCOL, "B", 18403)
    x = dataset.x_test
    names = covariate_names(PROTOCOL)
    truth = PROTOCOL["data"]["truth"]
    location = truth["location"]["intercept"] + sum(
        true_effect(PROTOCOL, "location", name, x[:, column])
        for column, name in enumerate(names)
    )
    raw_scale = truth["raw_scale"]["intercept"] + sum(
        true_effect(PROTOCOL, "raw_scale", name, x[:, column])
        for column, name in enumerate(names)
    )

    # float64 summation-order differences only.
    np.testing.assert_allclose(true_location(PROTOCOL, x), location, atol=1e-12)
    np.testing.assert_allclose(
        true_scale(PROTOCOL, x), np.log1p(np.exp(raw_scale)) + EPS, atol=1e-12
    )


def test_seed_ranges_are_disjoint_nested_and_sized() -> None:
    """Pilot seeds never touch confirmation seeds; subsets nest as frozen."""
    pilot = set(seed_range(PROTOCOL, "pilot_data"))
    confirmation = set(seed_range(PROTOCOL, "confirmation_data"))
    fallback = set(seed_range(PROTOCOL, "confirmation_data_fallback"))
    nuts = set(seed_range(PROTOCOL, "nuts_subset"))

    assert pilot.isdisjoint(confirmation)
    assert nuts <= fallback <= confirmation
    assert len(confirmation) == PROTOCOL["replications"]["per_cell"]
    assert len(fallback) == PROTOCOL["replications"]["fallback_per_cell"]
    assert len(nuts) == 10
    assert len(pilot) == 20


def test_method_seeds_are_deterministic_and_collision_free() -> None:
    """Each (dataset, method, member) stream gets its own reproducible seed."""
    methods = list(PROTOCOL["methods"])
    data_seeds = [*seed_range(PROTOCOL, "pilot_data")][:5] + [185001, 185500]
    seeds = [
        method_seed(PROTOCOL, data_seed, method, member)
        for data_seed in data_seeds
        for method in methods
        for member in range(3)
    ]

    assert len(set(seeds)) == len(seeds)
    assert method_seed(PROTOCOL, 185001, "mean_field") == method_seed(
        PROTOCOL, 185001, "mean_field"
    )
    ids = [int(spec["id"]) for spec in PROTOCOL["methods"].values()]
    assert len(set(ids)) == len(ids)


def test_cells_share_common_random_numbers() -> None:
    """Same seed: only the correlated partner covariate moves with rho."""
    independent = simulate_dataset(PROTOCOL, "A", 18401)
    correlated = simulate_dataset(PROTOCOL, "B", 18401)

    for split in ("train", "validation", "test"):
        x_a = getattr(independent, f"x_{split}")
        x_b = getattr(correlated, f"x_{split}")
        y_a = getattr(independent, f"y_{split}")
        y_b = getattr(correlated, f"y_{split}")
        np.testing.assert_array_equal(x_a[:, [0, 2, 3]], x_b[:, [0, 2, 3]])
        assert not np.array_equal(x_a[:, 1], x_b[:, 1])
        noise_a = (y_a - true_location(PROTOCOL, x_a)) / true_scale(PROTOCOL, x_a)
        noise_b = (y_b - true_location(PROTOCOL, x_b)) / true_scale(PROTOCOL, x_b)
        # Identical noise up to float64 rounding in the location/scale algebra.
        np.testing.assert_allclose(noise_a, noise_b, rtol=0, atol=1e-12)


def test_simulated_dataset_shapes_support_and_reproducibility() -> None:
    """Split sizes, closed support, and seed determinism follow the protocol."""
    rows = PROTOCOL["data"]["rows"]
    dataset = simulate_dataset(PROTOCOL, "B", 18402)
    again = simulate_dataset(PROTOCOL, "B", 18402)

    assert dataset.x_train.shape == (rows["train"], 4)
    assert dataset.y_validation.shape == (rows["validation"],)
    assert dataset.x_test.shape == (rows["test"], 4)
    for x in (dataset.x_train, dataset.x_validation, dataset.x_test):
        assert np.all((x >= -1.0) & (x <= 1.0))
    np.testing.assert_array_equal(dataset.y_test, again.y_test)


def test_copula_rank_correlation_matches_cells() -> None:
    """Spearman correlation of the pair hits (6/pi) asin(rho/2) per cell."""
    target_b = 6.0 / math.pi * math.asin(PROTOCOL["cells"]["B"]["rho"] / 2.0)
    pooled: dict[str, list[np.ndarray]] = {"A": [], "B": []}
    for data_seed in seed_range(PROTOCOL, "pilot_data"):
        for cell in pooled:
            dataset = simulate_dataset(PROTOCOL, cell, data_seed)
            pooled[cell].append(dataset.x_test[:, :2])
    observed = {
        cell: float(stats.spearmanr(np.vstack(chunks)).statistic)
        for cell, chunks in pooled.items()
    }

    # 20 x 2048 rows: the Spearman SE is about (1 - r^2) / sqrt(n) < 0.005,
    # so 0.02 is a > 4 SE Monte Carlo band, not a float tolerance.
    assert observed["B"] == pytest.approx(target_b, abs=0.02)
    assert observed["A"] == pytest.approx(0.0, abs=0.02)


def test_standardized_residuals_are_standard_normal() -> None:
    """Responses are Normal with the frozen location and softplus scale."""
    residuals = []
    for data_seed in seed_range(PROTOCOL, "pilot_data"):
        dataset = simulate_dataset(PROTOCOL, "B", data_seed)
        mean = true_location(PROTOCOL, dataset.x_test)
        scale = true_scale(PROTOCOL, dataset.x_test)
        residuals.append((dataset.y_test - mean) / scale)
    pooled = np.concatenate(residuals)

    # n = 40960: SE(mean) ~ 0.005 and SE(var) ~ sqrt(2/n) ~ 0.007; 0.03 is a
    # > 4 SE Monte Carlo band on both moments.
    assert float(pooled.mean()) == pytest.approx(0.0, abs=0.03)
    assert float(pooled.var()) == pytest.approx(1.0, abs=0.03)


def test_contrast_endpoints_have_joint_support_in_correlated_cell() -> None:
    """Copula density at every contrast row is at least independence level."""
    rho = PROTOCOL["cells"]["B"]["rho"]
    for feature in PROTOCOL["estimands"]["contrasts"]:
        rows = contrast_rows(PROTOCOL, feature)
        latent = stats.norm.ppf((rows[:, :2] + 1.0) / 2.0)
        z1, z2 = latent[:, 0], latent[:, 1]
        log_density = -0.5 * math.log(1 - rho**2) - (
            rho**2 * (z1**2 + z2**2) - 2 * rho * z1 * z2
        ) / (2 * (1 - rho**2))
        # Density 1 is the independence level; the frozen ±0.5 endpoints sit
        # near 1.05, so falling below 1 means the design moved off support.
        assert np.all(np.exp(log_density) >= 1.0), feature


def test_protocol_thresholds_are_internally_consistent() -> None:
    """Material < calibrated floor < nominal < conservative ceiling, etc."""
    rules = PROTOCOL["decision_rules"]
    nominal = PROTOCOL["nominal_level"]
    material = rules["material_deficit"]["point_estimate_at_most"]
    floor = rules["calibrated"]["lower_bound"]["at_least"]
    ceiling = rules["calibrated"]["point_estimate_at_most"]

    assert material < floor < nominal < ceiling
    assert rules["material_deficit"]["upper_bound"]["below"] == floor
    assert PROTOCOL["estimands"]["interval"]["mass"] == nominal
    assert PROTOCOL["cells"]["A"]["rho"] == 0.0
    assert 0.0 < PROTOCOL["cells"]["B"]["rho"] < 1.0
    low, high = PROTOCOL["data"]["covariates"]["support"]
    for contrast in PROTOCOL["estimands"]["contrasts"].values():
        assert low < contrast["a"] < contrast["b"] < high
    assert PROTOCOL["outcomes"]["human_review"] == "downgrade_only"
    assert PROTOCOL["freeze"]["interim_looks"] == "none"
