"""Curvature-approximation boundary tests (ADR-0008, GitHub #186).

Each claim is checked against an independent closed form: a quadratic negative
log joint is an exact Gaussian, so its mode, full covariance, diagonal
curvature, and contrast intervals are known by hand.
"""

from __future__ import annotations

import importlib
import math

import pytest
import torch

curvature = importlib.import_module("experiments.scale_effect_coverage.curvature")

# Hand-computed bivariate Gaussian: sd (1, 2), correlation 0.85, so
# Sigma = [[1, 1.7], [1.7, 4]] and det(Sigma) = 4 - 1.7**2 = 1.11.
_MEAN = torch.tensor([0.5, -0.3], dtype=torch.float64)
_COVARIANCE = torch.tensor([[1.0, 1.7], [1.7, 4.0]], dtype=torch.float64)
_PRECISION = torch.tensor([[4.0, -1.7], [-1.7, 1.0]], dtype=torch.float64) / 1.11
# Standard-normal 95% quantile, so mean +/- Z * sd is the 90% equal-tailed
# interval of a Gaussian marginal.
_Z = 1.6448536269514722


def _quadratic(mean: torch.Tensor, precision: torch.Tensor) -> curvature.Objective:
    """Exact Gaussian negative log joint, up to its normalizing constant."""

    def negative_log_joint(theta: torch.Tensor) -> torch.Tensor:
        residual = theta - mean
        return 0.5 * residual @ precision @ residual

    return negative_log_joint


def test_full_curvature_recovers_analytic_correlated_gaussian_contrast() -> None:
    """Full curvature reproduces the exact mean, covariance, and contrast."""
    objective = _quadratic(_MEAN, _PRECISION)
    fit = curvature.fit_mode(objective, torch.tensor([3.0, 4.0]))
    approximation = curvature.laplace(
        curvature.precision_at(objective, fit.mode),
        fit.mode,
        curvature.full_blocks(2),
    )
    lower, center, upper = approximation.contrast_interval(
        torch.tensor([1.0, 1.0], dtype=torch.float64), mass=0.9
    )

    # Float64 Newton on an exact quadratic lands on the mean to rounding.
    assert fit.status == "converged"
    torch.testing.assert_close(fit.mode, _MEAN, rtol=0.0, atol=1e-12)
    torch.testing.assert_close(
        approximation.covariance, _COVARIANCE, rtol=0.0, atol=1e-12
    )
    # c = (1, 1): c'Sigma c = 1 + 4 + 2 * 1.7 = 8.4.
    assert center == pytest.approx(0.2, abs=1e-12)
    assert lower == pytest.approx(0.2 - _Z * math.sqrt(8.4), abs=1e-12)
    assert upper == pytest.approx(0.2 + _Z * math.sqrt(8.4), abs=1e-12)


def test_diagonal_curvature_ignores_cross_parameter_covariance() -> None:
    """Diagonal curvature uses 1 / P_ii, the conditional, not marginal, variance."""
    approximation = curvature.laplace(_PRECISION, _MEAN, curvature.diagonal_blocks(2))

    # 1 / P_11 = sd1^2 (1 - rho^2) = 0.2775 and 1 / P_22 = 4 * 0.2775 = 1.11.
    expected = torch.diag(torch.tensor([0.2775, 1.11], dtype=torch.float64))
    torch.testing.assert_close(approximation.covariance, expected, rtol=0.0, atol=1e-12)
    for contrast, full_variance in (((1.0, 1.0), 8.4), ((1.0, -1.0), 1.6)):
        lower, center, upper = approximation.contrast_interval(
            torch.tensor(contrast, dtype=torch.float64), mass=0.9
        )
        # Without cross terms the contrast variance is 0.2775 + 1.11 for both
        # signs: too narrow for (1, 1), too wide for (1, -1) at rho = 0.85.
        half_width = _Z * math.sqrt(1.3875)
        assert upper - lower == pytest.approx(2.0 * half_width, abs=1e-12)
        assert (upper - lower < 2.0 * _Z * math.sqrt(full_variance)) == (
            full_variance > 1.3875
        )
        assert center == pytest.approx(
            float(torch.tensor(contrast, dtype=torch.float64) @ _MEAN), abs=1e-12
        )


def test_block_curvature_inverts_each_block_of_the_precision() -> None:
    """A two-block partition yields the inverse of each precision block."""
    covariance = torch.tensor(
        [[1.0, 0.6, 0.3], [0.6, 2.0, 0.5], [0.3, 0.5, 1.5]], dtype=torch.float64
    )
    precision = torch.linalg.inv(covariance)
    approximation = curvature.laplace(
        precision, torch.zeros(3, dtype=torch.float64), ((0, 1), (2,))
    )

    expected = torch.zeros(3, 3, dtype=torch.float64)
    expected[:2, :2] = torch.linalg.inv(precision[:2, :2])
    expected[2, 2] = 1.0 / precision[2, 2]
    # Each block is the conditional covariance given the other block; the
    # reference uses a dense inverse, the implementation a Cholesky solve.
    torch.testing.assert_close(approximation.covariance, expected, rtol=0.0, atol=1e-12)


def test_positive_definiteness_and_solve_residual_are_reported() -> None:
    """A valid approximation certifies positive definiteness and a tiny residual."""
    approximation = curvature.laplace(_PRECISION, _MEAN, curvature.full_blocks(2))

    assert approximation.status == "ok"
    assert approximation.positive_definite
    eigenvalues = torch.linalg.eigvalsh(_PRECISION)
    assert approximation.min_eigenvalue == pytest.approx(float(eigenvalues[0]))
    assert approximation.condition_number == pytest.approx(
        float(eigenvalues[-1] / eigenvalues[0])
    )
    # max |H Sigma - I| for a condition number near 30 is ~1e-15 in float64.
    assert 0.0 <= approximation.solve_residual < 1e-12


def test_indefinite_precision_is_retained_as_a_failed_fit() -> None:
    """A non-positive-definite precision is labelled, not raised or dropped."""
    precision = torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=torch.float64)

    approximation = curvature.laplace(precision, _MEAN, curvature.full_blocks(2))
    lower, center, upper = approximation.contrast_interval(
        torch.tensor([0.0, 1.0], dtype=torch.float64), mass=0.9
    )

    assert approximation.status == "not_positive_definite"
    assert not approximation.positive_definite
    assert approximation.min_eigenvalue == pytest.approx(-1.0)
    assert math.isnan(lower) and math.isnan(upper)
    # The center is the retained mode, so a failed fit stays inspectable.
    assert center == pytest.approx(-0.3)


def test_unconverged_mode_is_retained_with_its_status() -> None:
    """An exhausted optimizer budget is reported, never raised."""
    objective = _quadratic(_MEAN, _PRECISION)

    fit = curvature.fit_mode(
        objective,
        torch.tensor([3.0, 4.0]),
        max_lbfgs_iterations=0,
        max_newton_steps=0,
    )

    assert fit.status == "not_converged"
    assert not fit.converged
    torch.testing.assert_close(
        fit.mode, torch.tensor([3.0, 4.0], dtype=torch.float64), rtol=0.0, atol=0.0
    )
    assert fit.newton_decrement > 1.0


def test_mode_fit_escapes_an_indefinite_start() -> None:
    """The safeguarded fit reaches a minimum where plain Newton would ascend."""

    # f''(0) = -1, so an unguarded Newton step from 0 heads toward the local
    # maximum; the minima sit near theta = -1.05 and theta = 0.95.
    def objective(theta: torch.Tensor) -> torch.Tensor:
        return (theta[0] ** 2 - 1.0) ** 2 / 4.0 + 0.1 * theta[0]

    fit = curvature.fit_mode(objective, torch.zeros(1))
    hessian = curvature.precision_at(objective, fit.mode)

    assert fit.status == "converged"
    assert float(hessian[0, 0]) > 0.0
    # theta^3 - theta + 0.1 = 0 at a stationary point; 1e-10 is far above the
    # float64 rounding of a converged Newton iterate.
    theta = float(fit.mode[0])
    assert theta**3 - theta + 0.1 == pytest.approx(0.0, abs=1e-10)


def test_blocks_must_partition_every_parameter() -> None:
    """A partition that misses or repeats a parameter is a programming error."""
    with pytest.raises(ValueError, match="partition"):
        curvature.laplace(_PRECISION, _MEAN, ((0,),))
    with pytest.raises(ValueError, match="partition"):
        curvature.laplace(_PRECISION, _MEAN, ((0, 1), (1,)))
