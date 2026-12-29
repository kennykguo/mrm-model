# calibration

Fits device parameters (the leaves of a preset) to the published calibration targets, and keeps the evidence for every proposed change. Each fit runs the simulated measurements of `mrm.validation.replicas` on a trial preset; the result is a fit record and two calibrated child presets. Look here to see how a calibrated value was obtained, or to rerun the fits with `mrm calibrate`.

Targets are named by their ID in [../validation/targets/](../validation/targets/README.md): `CAL-1` to `CAL-14` are the calibration targets.

## Files

| File | What it does |
| --- | --- |
| [\_\_init\_\_.py](__init__.py) | re-exports the fit types and entry points |
| [\_\_main\_\_.py](__main__.py) | runs `python -m mrm.calibration` with the options of `mrm calibrate` |
| [cli.py](cli.py) | options of `mrm calibrate`; runs the fits, writes the presets, prints the before/after table |
| [pipeline.py](pipeline.py) | runs the fit groups in order, hands each group's accepted leaves to the next, saves the record after every group |
| [groups.py](groups.py) | one import point for the problem builders in protocols/ |
| [fit_problem.py](fit_problem.py) | `Param` (one free parameter and its prior range) and `Problem` (one hypothesis: parameters, targets, prediction, optional constraint) |
| [likelihood.py](likelihood.py) | residuals of one target against its prediction, in units of the target's sigma |
| [core.py](core.py) | multi-start least-squares fit of one hypothesis, and the comparison of hypotheses |
| [profiles.py](profiles.py) | profile likelihood of one parameter and its 95 % interval |
| [report.py](report.py) | reruns every calibration target on the original and the calibrated preset, and formats the tables |
| [preset.py](preset.py) | turns the leaf decisions of a fit record into `lightmatter_2026_eight_ring_transmitter_calibrated` and `lightmatter_2025_single_ring_test_device_calibrated`, with notes, residuals and intervals on each changed leaf |
| [files.py](files.py) | writes a record or preset to a temporary sibling, validates it, then replaces the destination |
| [latest_fit.json](latest_fit.json) | stored record of the last full fit (schema `mrm.calibration.fit/1`) |
| [fitting/](fitting/README.md) | per group: fit the hypotheses, pick the nominal one, decide which leaves change |
| [protocols/](protocols/README.md) | per measurement: the free parameters, priors, hypotheses and replica that make up each problem |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`\theta`$ | free parameters of one hypothesis | each leaf's own unit |
| $`u`$ | parameter as a fraction of its prior range | 1 |
| $`p, y, \sigma`$ | prediction, measured value, measurement sigma of one target point | target unit |
| $`\chi^2`$ | sum of squared residuals | 1 |
| $`N`$ | number of Gaussian data (points that carry a sigma) | 1 |
| $`k`$ | number of free parameters | 1 |
| $`B`$ | Birge ratio of a fit (how much larger the misfit is than the stated errors allow), `birge2` | 1 |

## The cost every fit minimizes

Every hypothesis is fitted by bounded nonlinear least squares on the same cost: the squared residuals of its targets plus the squared residuals of its constraint (a prior or a penalty wall, when the problem has one).

```math
\chi^2(\theta) = \sum_{t} \lVert \mathbf{r}_t(\theta) \rVert^2 + \lVert \mathbf{c}(\theta) \rVert^2
```

Minimizing it is maximizing a Gaussian likelihood, $`-2 \ln L = \chi^2`$ up to a constant.

## fit_problem.py

| Function | What it computes |
| --- | --- |
| `Param.helper_fit_coordinate` | normalized coordinate, $`u = \frac{x - x_\mathrm{lo}}{x_\mathrm{hi} - x_\mathrm{lo}}`$, or $`u = \frac{\ln x - \ln x_\mathrm{lo}}{\ln x_\mathrm{hi} - \ln x_\mathrm{lo}}`$ for a log parameter |
| `Param.helper_parameter_value` | the inverse, with $`u`$ clipped to $`[0, 1]`$: $`x = x_\mathrm{lo} + u (x_\mathrm{hi} - x_\mathrm{lo})`$, or $`x = \exp(\ln x_\mathrm{lo} + u (\ln x_\mathrm{hi} - \ln x_\mathrm{lo}))`$; the result is clipped to the prior range |
| `Problem.validation_fit_residuals` | stacks $`\mathbf{r}_t`$ of every target and, unless switched off, the constraint residuals $`\mathbf{c}`$ |
| `Problem.validation_chi_squared` | $`\chi^2 = \mathbf{r} \cdot \mathbf{r}`$ over the stacked vector, constraint included |

`assembly_conditional_problem` builds the same problem with some parameters held at given values. Predictions are cached by exact parameter values.

## likelihood.py

`validation_target_residuals` picks one of two residual forms. $`s`$ is `sigma_scale` (1 by default).

An interval target with no sigma (loaded Q, CAL-1, and monitor responsivity, CAL-11) is a flat constraint, zero inside its limits $`[a, b]`$:

```math
r = \frac{p - \mathrm{clip}(p, a, b)}{0.005\,(b - a)\; s}
```

Every other target is Gaussian (`_validation_gaussian_residuals`). With independent points:

```math
r_i = \frac{p_i - y_i}{\sigma_i\, s}
```

A curve whose points share one read-off error $`\sigma_c`$ (the resonance shift against heater voltage, CAL-4) uses the full covariance, whitened by its Cholesky factor, so that $`\lVert \mathbf{r} \rVert^2`$ is the correlated chi-squared:

```math
C_{ij} = \begin{cases} \sigma_i^2 & i = j \\ \sigma_c^2 & i \ne j \end{cases}, \qquad C = L L^\top, \qquad \mathbf{r} = \frac{L^{-1} (\mathbf{p} - \mathbf{y})}{s}
```

A prediction that is not finite gets the residual $`1000 / s`$ in both forms.

| Function | What it computes |
| --- | --- |
| `helper_gaussian_point_count` | $`N`$: one per curve ordinate, one per field of a set, two for an interval with sigma, one for a scalar, none for a target without sigma |

## core.py

| Function | What it computes |
| --- | --- |
| `solver_local_fit` | one local minimum of $`\chi^2`$ with `scipy.optimize.least_squares` (trust region reflective), in the shifted coordinates $`z = u + 1 \in [1, 2]`$, relative finite-difference step $`2 \times 10^{-3}`$ |
| `solver_fit_parameters` | runs `solver_local_fit` from every listed start plus optional Latin-hypercube starts; two results are the same minimum when $`\max_j \lvert u_j - v_j \rvert < 0.02`$; then $`\mathrm{dof} = \max(N - k, 1)`$ and $`B = \max(1, \chi^2 / \mathrm{dof})`$ |
| `validation_compare_hypotheses` | per hypothesis: $`\Delta = \chi^2 - \chi^2_\mathrm{best}`$, likelihood ratio $`e^{-\Delta/2}`$, Birge-scaled ratio $`e^{-\Delta/(2 B_\mathrm{best})}`$, $`\mathrm{AIC} = 2k + \chi^2`$ and its difference to the smallest AIC |

`packing_fit_value` only converts results to JSON types (non-finite floats become null).

## profiles.py

`solver_parameter_profile` scans one parameter over its whole prior range. At each held value the other parameters are refitted:

```math
\chi^2_\mathrm{prof}(\theta_i) = \min_{\theta_{j \ne i}} \chi^2(\theta)
```

The grid is walked outwards from the best fit with warm starts, and repeated from the second and third local minima. The 95 % interval is where the profile stays below

```math
\chi^2_\mathrm{min} + 3.841\, B
```

(3.841 is the 95th percentile of chi-squared with one degree of freedom; `interval_raw` uses the same threshold without $`B`$). Each crossing is bisected in $`u`$ up to `refine` times, down to a gap of $`10^{-4}`$.

| Function | What it computes |
| --- | --- |
| `_helper_profile_crossing` | linear interpolation of a threshold $`T`$ between an outside and an inside sample: $`x = x_\mathrm{out} + (x_\mathrm{in} - x_\mathrm{out}) \frac{\chi^2_\mathrm{out} - T}{\chi^2_\mathrm{out} - \chi^2_\mathrm{in}}`$ |
| `helper_profile_regions` | the connected runs of samples with $`\chi^2 \le T`$, each closed by an interpolated crossing or by the edge of the scan |
| `helper_prior_width_fraction` | interval width over prior width, $`\frac{x_\mathrm{hi} - x_\mathrm{lo}}{b - a}`$ or $`\frac{\ln x_\mathrm{hi} - \ln x_\mathrm{lo}}{\ln b - \ln a}`$ for a log parameter; taken on the fit prior and on the declared leaf range, and the larger fraction is returned |

A profile is `half_prior_ok` when that fraction is at most 0.5, and `unique` when it is one closed interval with no second local minimum under the threshold.

## pipeline.py

| Function | What it computes |
| --- | --- |
| `solver_fit_groups` | calls `solver_fit_group` for each requested group in the order below and saves the record after each one. A group that is not requested keeps its earlier fit, and its accepted leaves enter the context only when its turn comes, so a fit never sees values from a later group |
| `solver_fit_group` | dispatches one group to its fit routine in [fitting/](fitting/README.md) with the profile grid and inner budget below, times it, and copies each accepted physical leaf into the device or bank context for the groups that follow. Variation and uncertainty leaves are not copied |

No equations of its own. Group order is heater, coupling_er, offset, junction, eo, monitor, modulation_depth, dac, laser; the heater comes first because the notch data are taken against heater voltage. A full run profiles on 9 grid points with 30 evaluations per point; `--quick` uses 7 and 25.

## preset.py

No fit math. A fitted population scale multiplies the preset's sigmas (per-ring geometry sigmas, or the die and line sigma of the laser line offset), and written values are rounded to 6 significant digits (`_helper_round_estimate`).
