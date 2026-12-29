# scenarios

A scenario describes what disturbs the ring bank during a run: base temperature, nearby heater power, laser wavelength and power, data traffic, bias and faults. It is written in seconds and physical units, compiled to arrays in plant ticks, and evaluated once per tick to give the signal values the plant reads. Look here to pick a built-in scenario or to write your own.

## Files

Files are listed in the order of the calculation: name the signals, describe the waveforms, combine them, compile, evaluate.

| File | What it does |
| --- | --- |
| [signals.py](signals.py) | The table of signals a scenario can drive (name, unit, default, clip limits, tolerance) and the column positions of the packed arrays. |
| [components.py](components.py) | `Component` (one waveform on one signal), `AggressorSpec` (a nearby heater that disturbs the rings, called the aggressor, with a target or a power waveform) and `ResetSpec` (cold or warm start). |
| [component_inputs.py](component_inputs.py) | Checks element indices, waveform parameters, tables and signal defaults when a component is defined. |
| [generators.py](generators.py) | Builders that return one `Component` each: constant, step, pulse, tables, trapezoid family, sines, smooth step, random walk, random levels, burst gate. Also re-exports the rest of the package. |
| [profiles.py](profiles.py) | NumPy reference versions of the trapezoid, rectified sine and smooth step shapes. |
| [wavelength.py](wavelength.py) | Converts a wavelength change to a laser frequency offset. |
| [published_inputs.py](published_inputs.py) | Constants used by the named scenarios, each with its unit and source. No functions. |
| [definition.py](definition.py) | `Scenario`: components, aggressors, defaults, time compression and reset. Attaches heater power waveforms and stacks scenarios. |
| [disturbances/](disturbances/README.md) | The built-in scenarios, grouped by the physical input they change. |
| [library.py](library.py) | Re-exports the built-in scenario builders and the published constants under one name. |
| [registry.py](registry.py) | Looks up a builder by name or alias and assembles the scenario selected by a config. |
| [heater_fit/](heater_fit/README.md) | Fits the heater power that reproduces a measured temperature or resonance trajectory at a victim ring. |
| [calibrate.py](calibrate.py) | Runs that fit for every aggressor that has a target but no power, and installs the fitted power in the scenario. |
| [compression.py](compression.py) | Finds the steepest ramp of each slow component and checks it against the time compression rate rule. |
| [convergence.py](convergence.py) | Compares runs at several compression factors with the real-time run and issues a certificate for the factors that agree. |
| [compilation/](compilation/README.md) | Packs the components into the tables read by the tick evaluator. |
| [compiler.py](compiler.py) | Converts a scenario to `ScenarioArrays`: signal layout, component rows in ticks, tables, random keys and caches. |
| [kernels/](kernels/README.md) | Compiled raw waveform values, random draws and the search for the next change of slope. |
| [evaluation.py](evaluation.py) | The per-tick evaluator: sums the components of each signal and clips the result. |
| [frames.py](frames.py) | `ScenarioArrays` (the compiled scenario) and `DisturbanceFrame` (signals sampled on a tick grid, which can be replayed as components). |
| [sample_clock.py](sample_clock.py) | Validates sample ticks and builds regular sample grids on the plant clock. |
| [\_\_init\_\_.py](__init__.py) | Public names of the package. |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`t`$ | time on the plant clock | ticks in the kernels, s in the builders |
| $`x`$ | local time of a component, measured from its start | same as $`t`$ |
| $`t_0, t_1`$ | start and exclusive end of a component's active window | same as $`t`$ |
| $`P`$ | period of a waveform | same as $`t`$ |
| $`A, b`$ | amplitude `amp` and `offset` of a component | signal units |
| $`r(x)`$ | raw waveform value before amplitude and offset | 1 or table units |
| $`\gamma`$ | `time_compression`, how much faster slow components run in simulated time | 1 |

## generators.py

Every builder returns a `Component`. The value it adds to its signal is $`b + A \cdot r(x)`$; the table gives $`r(x)`$. The raw values themselves are computed in [kernels/](kernels/README.md).

| Function | What it produces |
| --- | --- |
| `assembly_constant` | $`r = 1`$ for the whole run, so the contribution is the value $`A`$. |
| `assembly_step` | $`A`$ from time `t_s` onward, 0 before. |
| `assembly_pulse` | $`A`$ for $`t_0 \le t < t_1`$, 0 elsewhere. |
| `assembly_linear_table` | Linear interpolation through the knots `(t_s, values)`. If periodic, the period defaults to the last knot time minus the first. |
| `assembly_trapezoid` | Periodic rise, plateau, fall, then low for the rest of the period. See `helper_trapezoid_profile` below. |
| `assembly_square` | Trapezoid with zero rise and fall and plateau $`d \cdot P`$, where $`d`$ is the duty in $`[0, 1]`$. |
| `assembly_triangle` | Trapezoid with rise $`f P`$, no plateau and fall $`(1 - f) P`$, where $`f`$ is `rise_frac` in $`(0, 1)`$. |
| `assembly_sawtooth` | Trapezoid with rise $`P - t_\mathrm{fall}`$, no plateau and fall $`t_\mathrm{fall}`$. |
| `assembly_rectified_sine` | $`r = \lvert \sin(\pi x / P) \rvert`$ |
| `assembly_sine` | $`r = \sin(2 \pi x / P)`$ |
| `assembly_smooth_step` | Raised cosine step of size $`A`$ that starts at $`t_0`$ and takes `duration_s`. See `helper_smooth_step_profile` below. |
| `assembly_random_walk` | Brownian path with drift `drift_per_s` and standard deviation `sigma_per_rt_s` per $`\sqrt{\mathrm{s}}`$, linear between knots every `knot_s`. |
| `assembly_random_levels` | One random level per interval `interval_s`, drawn uniform on $`[a, b]`$, normal with mean $`a`$ and standard deviation $`b`$, or from a list of equally likely choices, then clipped to $`[lo, hi]`$. |
| `assembly_sampled_series` | Table on the uniform grid $`x_i = i \cdot \Delta`$ with $`\Delta`$ = `interval_s`, linear or held between samples. If periodic, the period is $`n \Delta`$ for $`n`$ samples. |
| `assembly_burst` | Gates an existing component: on for `on_s`, off for `off_s`, repeating. |

## profiles.py

NumPy versions of three raw shapes, used by the calibration, the library and the tests.

`helper_trapezoid_profile`: with rise $`t_r`$, plateau $`t_h`$, fall $`t_f`$ and $`x_m = x \bmod P`$ (or $`x_m = x`$ for a single pulse),

```math
r(x_m) = \begin{cases}
x_m / t_r & 0 \le x_m < t_r \\
1 & t_r \le x_m < t_r + t_h \\
1 - (x_m - t_r - t_h) / t_f & t_r + t_h \le x_m < t_r + t_h + t_f \\
0 & \text{otherwise}
\end{cases}
```

A rise or fall of zero length is a vertical edge.

| Function | What it computes |
| --- | --- |
| `helper_rectified_sine_profile` | $`r = \lvert \sin(\pi \, (x \bmod P) / P) \rvert`$ |
| `helper_smooth_step_profile` | $`r = 0`$ for $`x \le 0`$, $`r = 1`$ for $`x \ge D`$, otherwise $`r = \tfrac{1}{2} \left( 1 - \cos(\pi x / D) \right)`$, with $`D`$ the step duration |

## wavelength.py

| Function | What it computes |
| --- | --- |
| `physics_frequency_shift_hz` | Frequency change for a wavelength change $`\Delta\lambda`$ from $`\lambda`$, exact for $`f = c / \lambda`$: $`\Delta f = -c \, \Delta\lambda / \left( \lambda (\lambda + \Delta\lambda) \right)`$ in Hz, with $`c`$ the speed of light |

## components.py

| Function | What it computes |
| --- | --- |
| `_helper_random_slot` | Random number slot of a component: the low 20 bits of the CRC-32 of its link name, or of its signal, label and kind. |

## definition.py

`FAST_RATE_REF_K_PER_S` is the peak rate of the rectified sine fitted to the measured heater cycle, $`\pi \cdot 88.5 \, \mathrm{K} / 0.1307 \, \mathrm{s} \approx 2127 \, \mathrm{K/s}`$. `COMPRESSION_RATE_FRACTION` is 0.01.

| Function | What it computes |
| --- | --- |
| `Scenario.assembly_heater_waveform` | Stores heater power in W on a uniform knot grid that starts at 0. Power must be at least 0. A periodic table must satisfy $`n \cdot \Delta = P`$ for $`n`$ knots of spacing $`\Delta`$; otherwise the last value is held. |
| `assembly_scenario_stack` | Combines scenarios: components add per signal, the duration and slow cycle are the longest given, and the fast rate reference is the lowest given. |

## calibrate.py

`assembly_calibrated_scenario` calls `solver_aggressor_power` from [heater_fit/](heater_fit/README.md) for each aggressor that still has a target, then installs the fitted power. For a single event it prepends a zero power knot at time 0. A fitted temperature offset is reported with a warning and is not applied.

## compression.py

Slow components run $`\gamma`$ times faster in simulated time, so their ramps must stay well below the fast transients the control loop tracks.

`_helper_raw_ramp_rate` gives the steepest continuous slope of the raw value per second of real time:

| Kind | Rate |
| --- | --- |
| `pwl` | $`\max \lvert \Delta v \rvert / \Delta t`$ over knot intervals with $`\Delta t > 0`$ |
| `sampled`, linear | $`\max \lvert \Delta v \rvert / \Delta`$, including the wrap from last to first sample if periodic |
| `trapezoid` | $`\max(1 / t_r, 1 / t_f)`$ over the edges with positive duration |
| `rect_sine` | $`\pi / P`$ |
| `sine` | $`2 \pi / P`$ |
| `smooth_step` | $`\pi / (2 D)`$ |
| `random_walk` | $`\lvert \mu \rvert + 4 \sigma / \sqrt{t_k}`$, with drift $`\mu`$, standard deviation $`\sigma`$ per $`\sqrt{\mathrm{s}}`$ and knot spacing $`t_k`$ |
| `wavelength_sweep` | $`c \, \lvert \Delta\lambda \rvert / \left( \min(t_r, t_f) \cdot \lambda_\mathrm{min}^2 \right)`$, with $`\lambda_\mathrm{min}`$ the shorter end of the sweep |
| anything else | 0 |

| Function | What it computes |
| --- | --- |
| `helper_component_ramp_rate` | Rate in signal units per s: $`\max \lvert A \rvert \cdot \text{raw rate}`$. With the `bernoulli_td` map it is also multiplied by $`\max \lvert 2 - 4 p \rvert`$ taken at the two ends of the raw range. |
| `validation_compression_rates` | For each slow component with rate $`R`$ and signal conversion $`k`$ (`rate_to_k_per_s`), requires $`\gamma \, k \, R \le \phi \cdot R_\mathrm{fast}`$, with $`\phi`$ = `fraction` and $`R_\mathrm{fast}`$ = `fast_rate_ref_k_per_s` in K/s. Reports the largest allowed factor $`\phi \, R_\mathrm{fast} / (k R)`$. Signals with no conversion to K/s only get a warning. |

## convergence.py

| Function | What it computes |
| --- | --- |
| `assembly_convergence_plan` | One run per compression factor, always including 1 and the scenario's own factor. Each run lasts $`n_\mathrm{cyc} \cdot T_\mathrm{cyc} / \gamma`$ in simulated seconds, so all cover the same real interval. |
| `_validation_metric_agreement` | For reference value $`m_1`$ (factor 1) and compressed value $`m_\gamma`$, passes when $`\lvert m_\gamma - m_1 \rvert \le \max(a, \rho \lvert m_1 \rvert)`$ for every element, with absolute floor $`a`$ and relative fraction $`\rho`$. If the metric has a cap, the allowance is also limited to the cap. |
| `validation_convergence_results` | Applies that test to every metric at every factor, from slowest to fastest. The validated maximum is the largest factor reached before the first failure. |
| `validation_compression_certificate` | Allows a compressed run only if the certificate matches the scenario, plant and code, and the factor was itself tested and is at most the validated maximum. |

Default limits `(a, rho, cap)`: detuning per ring `(0.2 pm, 0.05, 0.5 pm)`, heater range `(16 codes, 0.01)`, integrated errors `(1, 0.10)`, and exact agreement for wrong line events, free spectral range (FSR) hops and order changes.

## compiler.py

`assembly_compiled_disturbance` converts every time from seconds to plant ticks of length `dt_s` and packs the arrays. Two pieces of math sit in it.

For a curved component with curvature bound $`\kappa`$ (from `helper_curvature_bound`, per s squared) it stores the longest step, in ticks, over which a straight line stays within the tolerance $`\epsilon`$:

```math
h = \frac{1}{\Delta t} \sqrt{\frac{8 \epsilon}{\kappa}}, \qquad \epsilon = \frac{\text{foh tol of the signal}}{\text{number of curved components on the signal}}
```

Straight kinds get $`h = \infty`$. It also sums the lower and upper range of every component on a signal and marks the signal as clipping when that sum can pass the signal's limits.

`packing_scenario_random_state` makes one random key per world and component from the seed (world $`b`$ uses seed + $`b`$) and the component's stream name, and marks every random cache as empty.

## evaluation.py

`helper_disturbance_value`: the contribution of one component to one element at plant tick $`t`$.

```math
\begin{aligned}
t_a &= \begin{cases} \gamma t & \text{slow component} \\ t & \text{otherwise} \end{cases} \\
x &= t_a - t_0 + \phi \\
v &= b + A \cdot m(r(x))
\end{aligned}
```

Here $`\phi`$ is the component phase and $`m`$ is the identity or the transition density map $`m(p) = 2 p (1 - p)`$. Before $`t_0`$ the contribution is 0, or the value at $`t_0`$ if the component holds before. At or after $`t_1`$ it is 0, or the value just before $`t_1`$ if it holds after. With a burst gate the contribution is 0 whenever $`(t_a - t_0 - \phi_b) \bmod (t_\mathrm{on} + t_\mathrm{off}) \ge t_\mathrm{on}`$.

`assembly_signal_values`: the value of signal element $`e`$ is the default plus all components that cover it, clipped to the signal limits.

```math
s_e = \min \left( \max \left( d_e + \sum_c v_{c,e}, \; s_\mathrm{lo} \right), \; s_\mathrm{hi} \right)
```

`assembly_world_disturbances`, `assembly_batch_disturbances` and `assembly_disturbance_history` loop that over signals, worlds and ticks.

## frames.py

| Function | What it computes |
| --- | --- |
| `DisturbanceFrame.helper_sample_times_s` | Sample times in s: $`t = k \cdot \Delta t`$ for tick $`k`$. |
| `DisturbanceFrame.assembly_replay_components` | Turns recorded samples into `sampled` components (regular grid, spacing = stride times $`\Delta t`$) or `pwl` components (irregular grid, knot times $`(k - k_0) \Delta t`$). Values are held outside the recorded interval. For a zero-order hold on an irregular grid each knot is doubled to make a vertical edge. |

## sample_clock.py

| Function | What it computes |
| --- | --- |
| `assembly_sample_grid` | Sample $`j`$ sits at tick $`k_j = k_0 + j \cdot s`$ for stride $`s`$, $`j = 0 \ldots n - 1`$. The last tick must stay within the clock horizon. |
