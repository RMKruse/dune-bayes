"""Curvature approximations at a posterior mode (ADR-0008, GitHub #186).

The scale-effect study (Wayfinder map #184) compares *diagonal*, *block*, and
*full curvature* (CONTEXT.md, "Curvature approximation"): Gaussian posteriors
centred at a mode of the log joint whose precision is the negative log-joint
Hessian there, keeping all, some, or none of its cross-parameter terms. The
six-coefficient reproduction (#186) and the joint last-layer fits (#187) both
use this module, so every structure goes through one partitioned code path:
full curvature is a single block and diagonal curvature is all singletons.

Everything here is float64 and experiments-only; the map scopes a production
Laplace backend out of ``dune_bayes``. Fit failures are returned with a status
rather than raised, so the study can retain them and count them as misses.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

Objective = Callable[[torch.Tensor], torch.Tensor]
Blocks = Sequence[Sequence[int]]

# Within this many posterior sds of the local quadratic minimum a full Newton
# step is accepted without a line search. The remaining decrease there
# (decrement**2 / 2) soon drops below the float64 resolution of a summed log
# joint, so an Armijo test would reject steps that are in fact exact. A quarter
# sd is deep inside the quadratic region of any near-Gaussian posterior.
_FULL_STEP_DECREMENT = 0.25
# Standard sufficient-decrease constant for backtracking (Nocedal & Wright).
_ARMIJO = 1e-4
_MAX_HALVINGS = 60


@dataclass(frozen=True)
class ModeFit:
    """A mode search result, retained whether or not it converged.

    Attributes:
        mode: Final float64 iterate, shape ``(p,)``.
        status: ``"converged"``, ``"not_converged"``, or ``"non_finite"``.
        newton_decrement: ``sqrt(g' H^{-1} g)`` at the final iterate: the
            distance to the local quadratic minimum in posterior-sd units. NaN
            when the Hessian there is not positive definite.
        gradient_max_abs: Largest absolute gradient entry at the final iterate.
        newton_steps: Newton polishing steps taken after L-BFGS.
    """

    mode: torch.Tensor
    status: str
    newton_decrement: float
    gradient_max_abs: float
    newton_steps: int

    @property
    def converged(self) -> bool:
        """Whether the decrement criterion was met at a finite iterate."""
        return self.status == "converged"


@dataclass(frozen=True)
class CurvatureApproximation:
    """A block-structured Gaussian approximation at a mode.

    Attributes:
        mode: Float64 centre, shape ``(p,)``.
        blocks: Partition of parameter indices; cross-block precision is
            dropped.
        precision: The block-diagonal precision actually used.
        covariance: Block-diagonal inverse of ``precision``; NaN inside any
            block that is not positive definite.
        factors: Lower Cholesky factor of each precision block, ``None`` where
            the block is not positive definite.
        status: ``"ok"``, ``"not_positive_definite"``, ``"non_finite"``, or
            ``"solve_residual_exceeded"``.
        min_eigenvalue: Smallest eigenvalue of ``precision``.
        condition_number: Largest over smallest eigenvalue; ``inf`` when the
            smallest is not positive.
        solve_residual: ``max |H_b Sigma_b - I|`` over positive-definite blocks.
    """

    mode: torch.Tensor
    blocks: tuple[tuple[int, ...], ...]
    precision: torch.Tensor
    covariance: torch.Tensor
    factors: tuple[torch.Tensor | None, ...]
    status: str
    min_eigenvalue: float
    condition_number: float
    solve_residual: float

    @property
    def positive_definite(self) -> bool:
        """Whether every precision block admitted a Cholesky factor."""
        return all(factor is not None for factor in self.factors)

    def contrast_interval(
        self, contrast: torch.Tensor, mass: float
    ) -> tuple[float, float, float]:
        """Equal-tailed interval for the linear contrast ``c' theta``.

        The Gaussian marginal of a linear contrast is exact under the
        approximation, so the interval is closed form; no draws are needed.

        Args:
            contrast: Contrast weights, shape ``(p,)``.
            mass: Central credible mass in ``(0, 1)``.

        Returns:
            ``(lower, center, upper)``. Bounds are NaN when the contrast loads
            on a block that is not positive definite; the center is the mode's
            contrast, so a failed fit stays inspectable.
        """
        weights = contrast.detach().to(torch.float64)
        center = float(weights @ self.mode)
        variance = 0.0
        for block, factor in zip(self.blocks, self.factors, strict=True):
            block_weights = weights[list(block)]
            if not bool(torch.any(block_weights != 0.0)):
                continue
            if factor is None:
                return math.nan, center, math.nan
            # c_b' (L L')^{-1} c_b = ||L^{-1} c_b||^2: nonnegative by
            # construction, so no floor is needed before the square root.
            whitened = torch.linalg.solve_triangular(
                factor, block_weights[:, None], upper=False
            )
            variance += float(whitened.square().sum())
        quantile = float(
            torch.special.ndtri(torch.tensor(0.5 + mass / 2.0, dtype=torch.float64))
        )
        half_width = quantile * math.sqrt(variance)
        return center - half_width, center, center + half_width


def precision_at(objective: Objective, theta: torch.Tensor) -> torch.Tensor:
    """Exact Hessian of a negative log joint, in float64.

    Args:
        objective: Scalar negative log joint of a ``(p,)`` parameter vector.
        theta: Evaluation point, shape ``(p,)``.

    Returns:
        Symmetric ``(p, p)`` Hessian.
    """
    point = theta.detach().to(torch.float64)
    hessian = torch.autograd.functional.hessian(objective, point)
    # Mixed partials from separate backward passes agree only to rounding;
    # symmetrize so Cholesky, eigvalsh, and the residual all see one matrix.
    return 0.5 * (hessian + hessian.T)


def fit_mode(
    objective: Objective,
    init: torch.Tensor,
    *,
    max_lbfgs_iterations: int = 1000,
    max_newton_steps: int = 50,
    decrement_tolerance: float = 1e-8,
) -> ModeFit:
    """Find a local minimum of a negative log joint.

    L-BFGS with a strong-Wolfe line search brings the iterate into the basin;
    safeguarded Newton steps then polish it. The stopping rule is the Newton
    decrement, which measures the remaining error in posterior-sd units and is
    therefore the scale that matters for interval endpoints.

    Args:
        objective: Scalar negative log joint of a ``(p,)`` parameter vector.
        init: Starting point, shape ``(p,)``.
        max_lbfgs_iterations: L-BFGS budget; ``0`` skips that stage.
        max_newton_steps: Newton polishing budget.
        decrement_tolerance: Convergence threshold on the Newton decrement.

    Returns:
        The retained fit, whatever its status.
    """
    theta = init.detach().to(torch.float64).clone()
    if max_lbfgs_iterations > 0:
        theta = _lbfgs(objective, theta, max_lbfgs_iterations)
    steps = 0
    while True:
        value, gradient = _value_and_gradient(objective, theta)
        if not (math.isfinite(value) and bool(torch.isfinite(gradient).all())):
            return ModeFit(theta, "non_finite", math.nan, math.nan, steps)
        gradient_max_abs = float(gradient.abs().max())
        decrement, direction = _newton_direction(
            gradient, precision_at(objective, theta)
        )
        if decrement <= decrement_tolerance:
            return ModeFit(theta, "converged", decrement, gradient_max_abs, steps)
        candidate = None
        if direction is not None and steps < max_newton_steps:
            candidate = _damped_step(objective, theta, value, direction, decrement)
        if candidate is None:
            return ModeFit(theta, "not_converged", decrement, gradient_max_abs, steps)
        theta = candidate
        steps += 1


def laplace(
    precision: torch.Tensor,
    mode: torch.Tensor,
    blocks: Blocks,
    *,
    solve_residual_tolerance: float = 1e-8,
) -> CurvatureApproximation:
    """Block-structured Laplace approximation from a precision matrix.

    Diagonal curvature takes ``1 / H_ii``, the conditional variance given all
    other parameters, not the diagonal of ``H^{-1}``; that is why it shares
    mean-field VI's blindness to cross-parameter posterior covariance.

    Args:
        precision: Negative log-joint Hessian at ``mode``, shape ``(p, p)``.
        mode: Approximation centre, shape ``(p,)``.
        blocks: Partition of ``0..p-1``; cross-block terms are dropped.
        solve_residual_tolerance: Largest acceptable ``max |H_b Sigma_b - I|``.
            Float64 residuals scale like condition number times ``2**-52``, so
            ``1e-8`` flags only severe ill-conditioning.

    Returns:
        The approximation, labelled with a status instead of raising.

    Raises:
        ValueError: If ``blocks`` does not partition the parameter indices.
    """
    hessian = precision.detach().to(torch.float64)
    centre = mode.detach().to(torch.float64)
    size = centre.shape[0]
    partition = tuple(tuple(int(index) for index in block) for block in blocks)
    flattened = sorted(index for block in partition for index in block)
    if flattened != list(range(size)) or any(not block for block in partition):
        raise ValueError(f"blocks {partition} must partition indices 0..{size - 1}")

    approximated = torch.zeros(size, size, dtype=torch.float64)
    covariance = torch.zeros(size, size, dtype=torch.float64)
    factors: list[torch.Tensor | None] = []
    residual = 0.0
    finite = bool(torch.isfinite(hessian).all())
    for block in partition:
        index = torch.tensor(block)
        rows, columns = index[:, None], index[None, :]
        sub = hessian[rows, columns]
        approximated[rows, columns] = sub
        factor, info = torch.linalg.cholesky_ex(sub)
        if not finite or int(info) != 0:
            covariance[rows, columns] = math.nan
            factors.append(None)
            continue
        # Cholesky inverse rather than a dense inverse: it exploits symmetry
        # and positive definiteness, and fails loudly (info != 0) otherwise.
        block_covariance = torch.cholesky_inverse(factor)
        covariance[rows, columns] = block_covariance
        identity = torch.eye(len(block), dtype=torch.float64)
        residual = max(residual, float((sub @ block_covariance - identity).abs().max()))
        factors.append(factor)

    if finite:
        eigenvalues = torch.linalg.eigvalsh(approximated)
        min_eigenvalue = float(eigenvalues[0])
        condition_number = (
            float(eigenvalues[-1] / eigenvalues[0])
            if min_eigenvalue > 0.0
            else math.inf
        )
    else:
        min_eigenvalue, condition_number = math.nan, math.nan
    if not any(factor is not None for factor in factors):
        residual = math.nan

    if not finite:
        status = "non_finite"
    elif any(factor is None for factor in factors):
        status = "not_positive_definite"
    elif residual > solve_residual_tolerance:
        status = "solve_residual_exceeded"
    else:
        status = "ok"
    return CurvatureApproximation(
        mode=centre,
        blocks=partition,
        precision=approximated,
        covariance=covariance,
        factors=tuple(factors),
        status=status,
        min_eigenvalue=min_eigenvalue,
        condition_number=condition_number,
        solve_residual=residual,
    )


def full_blocks(size: int) -> tuple[tuple[int, ...], ...]:
    """One block holding every parameter: full curvature."""
    return (tuple(range(size)),)


def diagonal_blocks(size: int) -> tuple[tuple[int, ...], ...]:
    """One singleton block per parameter: diagonal curvature."""
    return tuple((index,) for index in range(size))


def _lbfgs(objective: Objective, theta: torch.Tensor, iterations: int) -> torch.Tensor:
    """Run L-BFGS with a strong-Wolfe line search from ``theta``."""
    parameter = theta.clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS(
        [parameter], max_iter=iterations, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        value = objective(parameter)
        value.backward()
        return value

    optimizer.step(closure)
    return parameter.detach()


def _value_and_gradient(
    objective: Objective, theta: torch.Tensor
) -> tuple[float, torch.Tensor]:
    """Objective value and gradient at ``theta``."""
    parameter = theta.clone().requires_grad_(True)
    value = objective(parameter)
    (gradient,) = torch.autograd.grad(value, parameter)
    return float(value.detach()), gradient


def _newton_direction(
    gradient: torch.Tensor, hessian: torch.Tensor
) -> tuple[float, torch.Tensor | None]:
    """Newton decrement and direction, or ``(nan, None)`` off a PD Hessian."""
    factor, info = torch.linalg.cholesky_ex(hessian)
    if int(info) != 0:
        return math.nan, None
    # ||L^{-1} g|| = sqrt(g' H^{-1} g) without forming H^{-1}; nonnegative by
    # construction, so the decrement needs no floor.
    whitened = torch.linalg.solve_triangular(factor, gradient[:, None], upper=False)
    direction = torch.linalg.solve_triangular(factor.T, whitened, upper=True)
    return float(torch.linalg.vector_norm(whitened)), direction[:, 0]


def _damped_step(
    objective: Objective,
    theta: torch.Tensor,
    value: float,
    direction: torch.Tensor,
    decrement: float,
) -> torch.Tensor | None:
    """Backtracking Newton step; ``None`` when no sufficient decrease exists."""
    if decrement < _FULL_STEP_DECREMENT:
        return theta - direction
    step = 1.0
    for _ in range(_MAX_HALVINGS):
        candidate = theta - step * direction
        with torch.no_grad():
            candidate_value = float(objective(candidate))
        # The directional derivative along -direction is -decrement**2.
        if candidate_value <= value - _ARMIJO * step * decrement**2:
            return candidate
        step *= 0.5
    return None
