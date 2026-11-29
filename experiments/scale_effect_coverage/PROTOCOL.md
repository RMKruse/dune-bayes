# Scale-effect coverage study protocol (version 1)

Can DUNE's scale-effect intervals be trusted when predictors are correlated,
and does joint last-layer inference repair them? This protocol was agreed in
[Freeze the scale-effect contrast and publication decision rules](https://github.com/RMKruse/dune-bayes/issues/185)
under the Wayfinder map
[Can we trust scale-effect intervals when predictors are correlated?](https://github.com/RMKruse/dune-bayes/issues/184).

`protocol.yaml` is the machine-readable source of truth; when this prose and
the YAML disagree, the YAML wins. `dgp.py` is the only implementation of the
data-generating process, true contrasts, and seed derivation. Changing any
value requires a new `protocol_version` and a recorded decision, and nothing
may change after the first confirmation seed is used. Glossary terms
(*raw-scale contrast*, *response-scale contrast*, *reference profile*,
*contrast coverage*, *effect-band coverage*) follow `CONTEXT.md`.

## Design

- **Response:** Normal location–scale; σ = softplus(η) + `EPS`, matching
  `NormalFamily`.
- **Covariates:** x1–x4 from a Gaussian copula with uniform[−1, 1] marginals.
  Only x1 and x2 are correlated, at copula correlation ρ.
- **Truth (all population-centered):**
  - location: 0.3 + sin(πx1) + 0.6 cos(πx2) + 0.5 sin(πx3);
  - raw scale: −0.43 + 0.5 sin(πx1/2) + 0.3 cos(πx4). x2 has a location
    effect but a **null** scale effect.
- **Rows per dataset:** 256 train, 128 validation, 2048 test.
- **Cells:** A (ρ = 0, negative control) and B (ρ = 0.85, correlated). A data
  seed produces the same latent draws in both cells (common random numbers).

## Estimands

The primary estimand is the **response-scale contrast** Δσ, compared across
every method. The **raw-scale contrast** Δη is a mechanism estimand, compared
only between fits sharing DUNE's link. Both contrasts move one covariate from
a = −0.5 to b = +0.5 with every other covariate at the reference profile 0.

| Contrast | Δη (truth) | Δσ (truth) |
| --- | --- | --- |
| x1 (nonzero) | 0.7071067811865475 | 0.33083985177594616 |
| x2 (null) | 0 | 0 |

In cell B the copula density at every contrast endpoint is about 1.05 times
the independence level, so both endpoints have adequate joint support.

Every primary interval is equal-tailed at 90%, built from 4000 draws of the
contrast with σ evaluated per draw:

- mean-field: coherent variational draws;
- diagonal, block, and full curvature: Gaussian draws of the joint last-layer
  vector;
- spline BAMLSS: MCMC draws through its log link;
- additive ensemble: 5% and 95% quantiles across members, labelled
  *between-fit spread*.

## Methods and their roles

| Method | Role |
| --- | --- |
| End-to-end mean-field DUNE | Defines the deficit |
| Full-curvature joint last-layer | Candidate repair |
| Diagonal- and block-curvature (shared basis) | Mechanism controls |
| Spline BAMLSS | Non-inferiority reference |
| Additive ensemble | Context only |
| Conditional NUTS (identical basis, data, priors) | Validity gate only |

Agreement with NUTS on one dataset validates an approximation. It is never
treated as contrast coverage.

## Replications and seeds

- 500 datasets per cell. At the freeze, fall back mechanically to 300 only if
  the pilot timings of all methods project more than 24 wall-clock hours on 14
  workers. Under the one-sided rule below, a method whose true coverage is
  0.90 passes with probability 0.95 at R = 500 and 0.81 at R = 300.
- Pilot data seeds 18401–18420 are open for development and timing.
- Confirmation data seeds are 185001–185500 (fallback 185001–185300). They are
  untouched until the freeze. Conditional NUTS uses 185001–185010 in each cell.
- Every method seed is `SeedSequence([data_seed, method_id, member])`
  (`dgp.method_seed`).

## Decision rules

These are applied to contrast coverage at nominal 90%.

- **Calibrated:** the one-sided 95% Wilson lower bound is at least 0.85 and the
  point estimate is at most 0.95. Above 0.95 counts as *conservative*.
- **Material deficit:** the point estimate is at most 0.80 and the two-sided
  95% Wilson upper bound is below 0.85.
- **Failures** count as misses in the primary analysis; a complete-case
  analysis is secondary.
- **Informative width**, on the x1 Δσ contrast in each cell:
  - the median full/spline width ratio is at most 1.25;
  - sign detection is no more than 0.10 below spline's;
  - the wrong-sign rate is at most 0.02.
- **Spline non-inferiority:** on both contrasts in each cell, the one-sided
  95% Tango paired lower bound on (full − spline) coverage is at least −0.05.
- **Predictive cost:** on paired median relative held-out CRPS and NLL, full
  curvature is no more than 1% worse than mean-field in each cell. Held-out
  NLL in this design is about 0.72 nats per observation under the oracle, so
  the relative NLL margin is well defined.
- **Paired improvement:** an exact one-sided McNemar test of full curvature
  against mean-field on the deficient contrast, with p < 0.05.
- **Covariance mechanism wording:**
  - the study may claim *cross-feature posterior covariance* only if full
    curvature beats diagonal curvature (exact McNemar p < 0.05);
  - if diagonal curvature is already calibrated, the claim is limited to
    *a joint last-layer refit repairs it*.
- **NUTS validity gate:** both contrasts, on both scales, must pass in at
  least 9 of 10 datasets per cell, where passing means:
  - the full/NUTS width ratio is in [0.8, 1.25];
  - the center difference is at most 0.25 NUTS widths.

  NUTS itself must meet R-hat ≤ 1.01, bulk ESS ≥ 400, and zero divergences.
  Datasets where NUTS fails that contract are reported and excluded from the
  gate.
- **Reported only:**
  - CPU cost against splines;
  - predictive scores against splines;
  - the ensemble's spread;
  - block versus full coupling.

## Outcomes

The outcome is applied mechanically. A human may downgrade it but never
upgrade it.

- **Methods paper** requires all of the following:
  - a material mean-field deficit in cell B on at least one primary contrast;
  - full curvature calibrated on both contrasts in both cells;
  - paired improvement on the deficient contrast;
  - informative width;
  - spline non-inferiority;
  - acceptable predictive cost;
  - the NUTS validity gate.
- **Limitations paper** requires all of the following:
  - a material mean-field deficit in cell B;
  - spline BAMLSS calibrated on that contrast in B;
  - the methods route failing.

  If cell A also shows a material deficit, the paper must not attribute the
  failure to correlation.
- **Documented stop** applies otherwise. That includes no material deficit,
  mean-field coverage in the ambiguous zone, and splines failing on the same
  contrast.

The six-coefficient reproduction
([Reproduce the six-coefficient covariance result against NUTS](https://github.com/RMKruse/dune-bayes/issues/186))
illustrates the mechanism but does not gate the outcome.

## Freeze and stopping

The freeze happens at the start of
[Measure scale-effect coverage across independent nonlinear datasets](https://github.com/RMKruse/dune-bayes/issues/190),
before any confirmation seed is used. It fixes:

- R, using the fallback rule above;
- every method's training contract;
- the code commit;
- the SHA-256 of `protocol.yaml`.

The confirmation runs once, with no interim efficacy or futility looks. A
method that fails its validity gate on pilot seeds still runs, labelled
*failed validity*, and cannot support the methods route. Infrastructure reruns
reuse the same seed after the repair is recorded.

## Pilot timing

`results/pilot-timing/` holds the mean-field share of the pilot: 40 fits (20
pilot seeds × 2 cells) on one thread of an Apple M5 Pro, with these results:

- the median fit took 1.84 s (p90 1.88 s);
- 4000 contrast draws took 0.14 s;
- there were no non-finite fits;
- the mean-field share at R = 500 projects to 0.55 CPU-hours.

The joint last-layer and spline/ensemble tickets add their timings on the same
pilot seeds before the freeze applies the fallback rule.

```bash
uv run --extra experiments python experiments/scale_effect_coverage/pilot_timing.py \
  experiments/scale_effect_coverage/pilot-timing.yaml [--smoke]
uv run pytest -q -m experiment tests/experiments/test_scale_effect_protocol.py
```
