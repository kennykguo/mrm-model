# heater_fit

Finds the heater power waveform that makes a ring follow a measured temperature or resonance trajectory. The heat path from the disturbing heater (the aggressor) to the ring that feels it (the victim) is a sum of exponential modes, the power is piecewise linear between knots, and the knot powers come from a bounded linear least squares fit. [../calibrate.py](../calibrate.py) calls this folder and stores the result in a scenario.

## Files

| File | What it does |
| --- | --- |
| [target.py](target.py) | `AggressorTarget`: the plotted temperature trajectory, and its conversion to the ring temperature rise the fit must reproduce. |
| [response.py](response.py) | `FosterResponse`: the heater to ring step response as a sum of exponential modes; also pulls these paths out of a `ThermalSystem` and simulates a knot power trace as an independent check. |
| [matrices.py](matrices.py) | Builds the matrix that maps knot powers to ring rise at the fit times (periodic steady state or one shot from rest), and the difference matrix for the smoothness penalty. |
| [fit.py](fit.py) | Solves the bounded least squares problem per world and collects residuals. |
| [result.py](result.py) | `CalibratedWaveform`: the fitted knot powers, residuals and provenance, with peak, mean and interpolated power. |
| [\_\_init\_\_.py](__init__.py) | Package docstring only. |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`r_k,\ \tau_k`$ | steady gain (residue) and time constant of thermal mode $`k`$ | K/W, s |
| $`g(t)`$ | step response: ring rise per watt after a power step at $`t = 0`$ | K/W |
| $`R(t)`$ | integrated step response $`\int_0^t g`$, zero for $`t \le 0`$ | K s/W |
| $`P`$ | repeat period of the target (periodic case) | s |
| $`H`$ | horizon of a one shot target | s |
| $`n`$ | number of power knots `n_knots` | 1 |
| $`m`$ | fit samples per knot `oversample` | 1 |
| $`D`$ | knot spacing, $`P/n`$ or $`H/n`$ | s |
| $`p_j`$ | heater power at knot $`j`$ | W |
| $`\mathbf{A}`$ | response matrix, $`nm`$ rows by $`n`$ columns | K/W |
| $`\mathbf{y}`$ | target ring rise at the fit times | K |
| $`T_p(t)`$ | plotted temperature of the target | K |
| $`s_0,\ \beta,\ T_\mathrm{ref}`$ | ring wavelength sensitivity, its fractional slope, and the temperature where it equals $`s_0`$ | m/K, 1/K, K |

## target.py

The target is a printed curve $`T_p(t)`$ with base temperature $`T_\mathrm{base}`$ (`t_base_k`). `units` says whether the curve is a thermometer reading (`temperature`) or a resonance shift labelled in kelvin (`resonance`). Local time is $`x = t + \phi`$ with $`\phi`$ = `phase_s`.

| Function | What it computes |
| --- | --- |
| `physics_plotted_temperature` | `rectified_sine`: $`T_p = T_\mathrm{max} - \Delta \, \lvert \sin(\pi \, (x \bmod L)/L) \rvert`$ with $`\Delta`$ = `delta_k`, $`L = P`$, or $`L = H`$ for a one shot target with $`x`$ clamped to $`[0, H]`$. `trapezoid`: $`T_p = T_\mathrm{low} + \Delta \cdot \mathrm{trap}(x)`$, where trap rises 0 to 1 over `rise_s`, holds for `high_s`, falls over `fall_s`. `table`: linear interpolation of (`table_t_s`, `table_k`); a periodic table wraps and closes back to its first value, a one shot table holds its end values. |
| `physics_plotted_excursion` | $`T_p(t) - T_\mathrm{base}`$ |
| `physics_target_resonance_shift` | $`\Delta\lambda(t) = s_\mathrm{ref} \, (T_p(t) - T_\mathrm{base})`$ with $`s_\mathrm{ref}`$ = `s_ref_m_per_k`; the default is $`15\ \mathrm{GHz/K} \cdot \lambda^2 / c`$ at $`\lambda = 1310\ \mathrm{nm}`$. |
| `solver_target_ring_rise` | Ring rise $`y`$ the fit must reproduce. `temperature`: $`y = (T_p - T_\mathrm{base}) / f`$ with $`f`$ = `thermometer_fraction`. `resonance`: invert the model's tuning law for the shift above, see below. |
| `physics_peak_temperature_rate` | Largest $`\lvert dT_p/dt \rvert`$. Rectified sine: $`\pi \lvert\Delta\rvert / L`$. Trapezoid: $`\lvert\Delta\rvert / \min(\text{rise}, \text{fall})`$, infinite for a zero length edge, zero for a constant. Table: largest segment slope, including the closing segment of a periodic table. |
| `physics_mean_temperature_rate` | Total variation over one period divided by $`P`$. Rectified sine and trapezoid: $`2 \lvert\Delta\rvert / P`$. Table: $`\left(\sum_i \lvert T_{i+1} - T_i \rvert + \lvert T_\mathrm{last} - T_\mathrm{first} \rvert\right) / P`$. |

`solver_target_ring_rise`, resonance case. The sensitivity is $`s(T) = s_0 \, (1 + \beta \, (T - T_\mathrm{ref}))`$ and the ring starts at $`T_0`$ (`ring_t0_k`, default $`T_\mathrm{base}`$; $`T_\mathrm{ref}`$ defaults to $`T_0`$). Integrating gives $`\Delta\lambda = b y + a y^2`$, and the function returns the root on the positive slope branch (`solver_ring_rise_from_shift` in `mrm/params/device_relations/tuning_curve.py`):

```math
y = \frac{2 \, \Delta\lambda}{b + \sqrt{b^2 + 4 a \, \Delta\lambda}}, \qquad a = \tfrac{1}{2} s_0 \beta, \qquad b = s_0 \, (1 + \beta \, (T_0 - T_\mathrm{ref}))
```

It raises if $`b \le 0`$ or the square root has no real value.

## response.py

| Function | What it computes |
| --- | --- |
| `FosterResponse.physics_step_response` | $`g(t) = \sum_k r_k \, (1 - e^{-t/\tau_k})`$ for $`t > 0`$, zero otherwise |
| `FosterResponse.physics_integrated_step` | $`R(t) = \sum_k r_k \, (t + \tau_k (e^{-t/\tau_k} - 1))`$ for $`t > 0`$, zero otherwise. For $`t/\tau_k < 10^{-3}`$ each term uses the series $`t \, u \, (\tfrac12 - \tfrac{u}{6} + \tfrac{u^2}{24} - \tfrac{u^3}{120} + \tfrac{u^4}{720})`$ with $`u = t/\tau_k`$. |
| `FosterResponse.physics_steady_gain` | $`g(\infty) = \sum_k r_k`$ |
| `assembly_heater_responses` | Selects the modes of a `ThermalSystem` whose source is the named aggressor site and whose observer is the victim ring, keeps those with $`\lvert r_k \rvert`$ above `min_abs_res_k_per_w`, one `FosterResponse` per world. |
| `physics_foster_power_trace` | Ring rise for power samples $`u_i`$ spaced $`h`$ apart and linear in between, by an exact first order hold per mode, see below. |

`physics_foster_power_trace`. Each mode has a state $`x_k`$ (K), and the rise at sample $`i`$ is $`\sum_k x_k`$. With $`y_k = h/\tau_k`$:

```math
\begin{aligned}
x_k &\leftarrow e^{-y_k} x_k + r_k \, (b_{0,k} \, u_i + b_{1,k} \, u_{i+1}) \\
b_{1,k} &= 1 - \frac{1 - e^{-y_k}}{y_k}, \qquad b_{0,k} = \frac{1 - e^{-y_k}}{y_k} - e^{-y_k}
\end{aligned}
```

For $`y_k < 10^{-3}`$ the two weights are computed instead by 3 point Gauss-Legendre quadrature of $`y_k e^{-y_k s}`$ against $`1 - s`$ (for $`b_1`$) and $`s`$ (for $`b_0`$) on $`s \in [0, 1]`$, which avoids the cancellation.

## matrices.py

The power is $`p(t) = \sum_j p_j \, \Lambda((t - t_j)/D)`$, where $`\Lambda`$ is the unit triangle of half width one. The ring rise is linear in the knot powers, $`\mathbf{y} = \mathbf{A} \mathbf{p}`$, and each column of $`\mathbf{A}`$ is a shifted copy of the response to one triangle. Fit times are spaced $`D/m`$.

| Function | What it computes |
| --- | --- |
| `physics_triangular_power_response` | Response $`h(x)`$ to one unit triangle centred at $`x = 0`$, for a Foster path. For $`x < D`$: $`h(x) = (R(x + D) - 2R(x) + R(x - D))/D`$. For $`x \ge D`$ the closed form tail: $`h(x) = \tfrac{1}{D} \sum_k r_k \tau_k \, q_k^2 \, e^{-(x - D)/\tau_k}`$ with $`q_k = 1 - e^{-D/\tau_k}`$. |
| `physics_sampled_triangle_response` | The same second difference $`(R_{i+m} - 2R_i + R_{i-m})/D`$ on a tabulated $`R`$ at grid spacing $`D/m`$, with $`R = 0`$ at non-positive indices. |
| `solver_integrated_step_grid` | Tabulates $`R(i \, \delta)`$ for a callable $`g`$ as a cumulative sum of 8 point Gauss-Legendre integrals over each interval. The first interval is split into 41 panels with edges $`0, \delta \, 2^{-40}, \dots, \delta/2, \delta`$. |
| `assembly_periodic_response_matrix` | Steady state matrix for a power waveform of period $`P`$, see below. |
| `assembly_transient_response_matrix` | One shot matrix from rest: knots at $`t_j = jD`$, $`j = 1..n`$ (power is zero at $`t = 0`$), fit times $`t_i = iD/m`$, $`i = 1..nm`$, and $`A_{ij} = h(t_i - t_j)`$. |
| `helper_step_settling_time` | Probes a callable $`g`$ at $`t = P \cdot 2^{0..39}`$ and returns the first probe time after the last step where $`\lvert g(2t) - g(t) \rvert > 10^{-9} \max \lvert g \rvert`$. |
| `assembly_difference_penalty` | $`\mathbf{L}`$ = the `order`-th finite difference applied to the $`n \times n`$ identity. Order 0 is the identity. A periodic target wraps the difference around the ends ($`n`$ rows); a one shot target does not ($`n -`$ order rows). |

`validation_fit_grid`, `helper_causal_ramp_sample` and `helper_unit_interval_quadrature` check the grid counts, read $`R`$ with zero before onset, and map Gauss-Legendre nodes to $`[0, 1]`$.

`assembly_periodic_response_matrix`. Knots sit at $`t_j = jD`$, $`j = 0..n-1`$, fit times at $`t_i = iD/m`$, $`i = 0..nm-1`$. The periodic triangle response at phase $`x \in [0, P)`$ sums the current triangle and every earlier period:

```math
h_P(x) = \sum_{c = 0}^{\infty} h(x + cP) \; + \; \begin{cases} R(x - P + D)/D & x > P - D \\ 0 & \text{otherwise} \end{cases}
```

The extra term is the rising edge of the next period's triangle. Then $`A_{ij} = h_P((t_i - t_j) \bmod P)`$. For a Foster path the terms $`c \ge 1`$ are a geometric series summed exactly:

```math
\sum_{c \ge 1} h(x + cP) = \frac{1}{D} \sum_k \frac{r_k \tau_k \, q_k^2 \, e^{-(x + P - D)/\tau_k}}{1 - e^{-P/\tau_k}}
```

For a callable $`g`$ the sum is truncated after $`\lceil t_\mathrm{settle}/P \rceil + 1`$ earlier periods (at most 5000, with a warning) and uses the tabulated $`R`$. The returned metadata records which was used and, for a callable, the size of the first dropped term.

## fit.py

| Function | What it computes |
| --- | --- |
| `solver_world_heater_power` | The bounded least squares fit for one world, below. |
| `solver_aggressor_power` | Runs the fit for every world: builds $`\mathbf{A}`$ (periodic or transient, cached per distinct response), $`\mathbf{y}`$ from `solver_target_ring_rise` at the fit times, $`\mathbf{L}`$, then reports residuals. |

`packing_world_coefficients` broadcasts a scalar setting to one value per world.

`solver_world_heater_power` minimizes

```math
\lVert \mathbf{A} \mathbf{p} + c \, \mathbf{1} - \mathbf{y} \rVert_2^2 + \left( \rho \, \lVert \mathbf{A} \rVert_2 \right)^2 \lVert \mathbf{L} \mathbf{p} \rVert_2^2 \qquad \text{subject to} \quad 0 \le p_j \le p_\mathrm{max}
```

where $`\rho`$ = `reg`, $`\lVert \mathbf{A} \rVert_2`$ is the largest singular value of $`\mathbf{A}`$, and $`p_\mathrm{max}`$ = `p_max_w` (no upper bound when it is `None`). The constant $`c`$ (K) is an unbounded, unpenalized base temperature shift that exists only when `fit_offset` is set; otherwise $`c = 0`$. The problem is solved by stacking $`\mathbf{A}`$ on top of $`\rho \lVert \mathbf{A} \rVert_2 \mathbf{L}`$ and calling `scipy.optimize.lsq_linear` with the bounded-variable least squares (BVLS) method. The returned powers are clipped at zero. If $`p_\mathrm{max} = 0`$ there is no solve: $`\mathbf{p} = 0`$ and $`c`$ is the mean of $`\mathbf{y}`$ (or zero).

Residuals reported by `solver_aggressor_power`, per world, with $`\mathbf{e} = \mathbf{A} \mathbf{p} + c \mathbf{1} - \mathbf{y}`$:

- `residual_rms_k` $`= \sqrt{\mathrm{mean}(e_i^2)}`$, `residual_max_k` $`= \max_i \lvert e_i \rvert`$, `target_rms_k` $`= \sqrt{\mathrm{mean}(y_i^2)}`$.
- `residual_rms_m`, `residual_max_m` (resonance targets only): the same two statistics of $`\Delta\lambda_\mathrm{fit} - \Delta\lambda`$, where the fitted rise $`x = \mathbf{A} \mathbf{p} + c`$ goes forward through the tuning law $`\Delta\lambda_\mathrm{fit} = s_0 \left( (1 + \beta (T_0 - T_\mathrm{ref})) \, x + \tfrac{1}{2} \beta x^2 \right)`$.
- `lower_bound_fraction`: the fraction of knots with $`p_j \le 10^{-12} \max_j p_j`$. A large value means the target asks the heater to cool.

## result.py

| Function | What it computes |
| --- | --- |
| `CalibratedWaveform.physics_peak_power_w` | $`\max_j p_j`$ per world |
| `CalibratedWaveform.physics_mean_power_w` | Time mean of the piecewise linear power. Periodic: $`\tfrac{1}{n} \sum_j p_j`$. One shot (starts at 0 W): $`\tfrac{1}{n} \left( p_1 + \dots + p_{n-1} + \tfrac{1}{2} p_n \right)`$. |
| `CalibratedWaveform.physics_knot_power_at_time` | Linear interpolation of the knot powers. Periodic: at $`t \bmod P`$, closing from the last knot back to $`p_0`$ at $`P`$. One shot: from 0 W at $`t = 0`$ through the knots, held after the last knot. |

`helper_knot_count` and `packing_fit_record` return the knot count and the JSON record stored with the scenario.
