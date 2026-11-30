# Scale-effect coverage study

Can DUNE's scale-effect intervals be trusted when predictors are correlated?
`PROTOCOL.md` (with `protocol.yaml` as the source of truth) is the frozen
study protocol, including the mean-field pilot timing. This README records
observed results that sit outside the protocol itself.

| Module | Role |
| --- | --- |
| `dgp.py` | The only data-generating process, analytic truth, and seed derivation |
| `curvature.py` | Mode fit plus diagonal, block, and full curvature, with status-labelled failures |
| `pilot_timing.py` | Mean-field timing on pilot seeds (see `PROTOCOL.md`) |
| `six_coefficient.py` | Curvature reproduction of the archived six-coefficient NUTS result |

## Six-coefficient reproduction

[Reproduce the six-coefficient covariance result against NUTS](https://github.com/RMKruse/dune-bayes/issues/186)
re-fits the archived `hmc_agreement` model at its archived data and priors:
n = 96, feature correlation 0.85, and linear location and raw-scale slopes for
two features plus two intercepts. It fits one posterior mode and computes
diagonal and full curvature there. All six 90% intervals are then compared
with the stored mean-field VI and NUTS intervals and with a same-key NUTS
rerun. Protocol v1 treats this as illustrative: it gates no outcome and uses
no study seed.

```bash
uv run --extra experiments python experiments/scale_effect_coverage/six_coefficient.py \
  experiments/scale_effect_coverage/six-coefficient.yaml [--smoke]
uv run pytest -q -m "hmc or experiment" tests/experiments/test_scale_effect_curvature.py \
  tests/experiments/test_scale_effect_six_coefficient.py
```

The full run takes about 7 s on one CPU. `--smoke` shortens only the NUTS
rerun. `results/six-coefficient/` is the promoted run:

- `metrics/parameter_intervals.csv` has one row per parameter and method, with
  widths, signs, the width ratio to the archived NUTS interval, and the signed
  center shift in NUTS widths;
- `metrics/reproduction.json` holds the exploratory comparison and the checks;
- `metrics/parity.json` holds the log-joint and Hessian parity;
- `metrics/curvature.json` holds the mode fit, positive definiteness, and
  solve residuals;
- `metrics/nuts.json` holds the archived and rerun NUTS diagnostics.

### Result: reproduced

For the second feature's raw-scale slope, the 90% intervals were:

| Method | Interval | Sign |
| --- | --- | --- |
| Mean-field VI (archived) | [0.023, 0.295] | positive |
| Diagonal curvature | [0.013, 0.307] | positive |
| Full curvature | [−0.128, 0.448] | includes zero |
| NUTS (archived) | [−0.139, 0.456] | includes zero |
| NUTS (rerun) | [−0.138, 0.428] | includes zero |

The exploratory full-Laplace interval [−0.128, 0.448] reproduces to 1.3e-4.
The sign conclusion changes as claimed.

The mechanism is cross-parameter posterior covariance. Under full curvature,
the two raw-scale slopes have posterior correlation −0.853 and the two
location slopes −0.884. Diagonal curvature drops these terms and keeps only
each parameter's conditional variance, so it shrinks slope widths roughly by
√(1 − r²). Its width ratios to NUTS for the four slopes (0.42–0.51) track
mean-field VI's (0.41–0.48). For the nearly uncorrelated intercepts, both are
close to NUTS (0.88–0.91). Full curvature's width ratios are 0.92–1.00
(median 0.97).

Validity checks:

- Torch, JAX, and NumPyro log joints agree to 1.4e-14 at the truth and at the
  mode.
- The Torch Hessian matches JAX's Hessian of the NUTS potential to 1.1e-13,
  with the largest entry about 698.
- At the mode, the Newton decrement is 2.9e-11 posterior sds.
- Both precisions are positive definite, with condition numbers 5.6 (diagonal)
  and 77 (full) and solve residuals ≤ 9.2e-16.
- The archived NUTS run passes its contract (R-hat 1.0037, bulk ESS 1330,
  zero divergences), and so does the rerun (1.0036, 1404, 0).

### Discrepancies

- **Laplace centers on the mode.** The raw-scale intercept's mode, −0.587, is
  0.113 NUTS widths below the NUTS median, −0.550. Rerunning NUTS moves that
  median by only 0.012 widths, so the shift reflects posterior skew rather
  than Monte Carlo noise. Every other parameter shifts by at most 0.015 widths.
  All shifts are inside protocol v1's 0.25-width gate.
- **Full curvature is slightly narrow on the intercepts.** The width ratios
  are 0.924 for the raw-scale intercept and 0.948 for the location intercept.
  Both are inside the protocol's [0.8, 1.25] gate. For comparison, the NUTS
  rerun's own ratios to the archive span 0.95–1.01.
- **The archived NUTS draws are not bit-reproducible.** Under JAX 0.7.1 and
  NumPyro 0.21, the same PRNG key gives different draws. The rerun moves
  interval endpoints by at most 0.028 (the upper bound of the second raw-scale
  slope) and centers by at most 0.041 widths. It does not change any sign
  conclusion.
- **Plain Newton fails from the prior mean.** At all-zero coefficients the
  Hessian is indefinite (smallest eigenvalue about −35), so an unguarded
  Newton step moves uphill. `curvature.fit_mode` therefore runs L-BFGS before
  a Cholesky-guarded Newton polish. The softplus scale likelihood is not
  convex, and the joint last-layer fits will need the same safeguard.
