# plant

The physical side of the model: one bank of rings on a shared bus waveguide, with its lasers, heaters, junction bias, heat paths, sensors and data path. Look here for any device equation. `Plant` in plant.py holds the state of B simulated worlds (independent copies of the device) and hands them to the compiled engine in `mrm/sim`, which advances them in ticks.

One plant step covers the interval from tick k to k + h. The engine runs it in this order (the full list is in [../sim/tick/timeline.py](../sim/tick/timeline.py)):

1. laser: advance each line's wavelength and power.
2. phase: set the bias and the two data-level junction voltages, then turn the previous ring temperature, the bias and the laser wavelength into round-trip phase, loss and coupling.
3. heater: solve the heater power with its temperature-dependent resistance and advance the heater converter.
4. heat step with self heating: advance the thermal lags and solve each ring temperature together with the light it absorbs at that temperature.
5. bus optics: inside that solve, walk the rings in bus order so each accepted ring sets the light reaching the next one.
6. sensing: sample the monitor, temperature sensors, heater readback and data path for every tick of the step.

Commands due at k are latched before step 1, and the end state is recorded for scoring after step 6.

## Files

| File | What it does |
| --- | --- |
| [plant.py](plant.py) | `Plant`: builds the bank, resets it, finds a settled thermal start, runs ticks, queues commands, and returns sensor samples, the physical snapshot and run counters. |
| [phase.py](phase.py) | Turns ring temperature, junction bias and laser wavelength into the inputs of the ring optics: phase, loss, absorbed share, coupling and round-trip delay. |
| [selfheat.py](selfheat.py) | Solves each ring's end-of-step temperature with the absorbed light evaluated at that same temperature, ring by ring along the bus. |
| [lorentzian.py](lorentzian.py) | A single-Lorentzian absorption model with closed forms for thermal bistability. Used for studies and as a test target, not by the running plant. |
| [io.py](io.py) | Maps named controller channels to flat arrays, clips command codes to their channel range, queues each command vector to latch at edge tick plus controller latency, and routes latched codes to the heater and bias converters and the held registers. |
| [optics.py](optics.py) | Re-exports the names of [optical/](optical/README.md) under one module. No code of its own. |
| [thermal.py](thermal.py) | Re-exports the names of [heat/](heat/README.md). |
| [electrical.py](electrical.py) | Re-exports the names of [drive/](drive/README.md). |
| [sensing.py](sensing.py) | Re-exports the names of [sensors/](sensors/README.md). |
| [laser.py](laser.py) | Re-exports the names of [light_source/](light_source/README.md). |
| [datapath.py](datapath.py) | Re-exports the names of [traffic/](traffic/README.md). |
| [\_\_init\_\_.py](__init__.py) | A comment index of the modules above. |
| [bank/](bank/README.md) | Startup, reset state, physical snapshots and the typed arrays shared with the compiled engine. |
| [optical/](optical/README.md) | Settled optical fields and power transfer through the bank of rings: through, drop, absorbed and reflected light. |
| [heat/](heat/README.md) | Heat transport through the bank: heat paths, thermal model assembly and the first-order lag updates. |
| [drive/](drive/README.md) | Heater and bias converters, the voltage-dependent junction response and switching heat. |
| [sensors/](sensors/README.md) | Optical monitor, temperature sensor and heater readback samples, with their front ends, converters and faults. |
| [light_source/](light_source/README.md) | Laser line frequencies and powers, drift and repeatable source noise. |
| [traffic/](traffic/README.md) | Transmitted marks, monitored bit levels and receiver error counts. |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`T`$, $`T_\mathrm{ref}`$ | ring temperature, and the reference temperature of the cold resonance | K |
| $`T_\mathrm{h}`$ | heater resistor temperature | K |
| $`s_0`$, $`\beta`$, $`T_0`$ | thermal tuning slope at $`T_0`$, its relative curvature, and the temperature where the slope is $`s_0`$ | m/K, 1/K, K |
| $`\Delta\lambda_r`$ | resonance shift from the cold resonance | m |
| $`\lambda_\mathrm{res}`$, $`\lambda_L`$ | cold resonance wavelength, laser line wavelength | m |
| $`n_\mathrm{eff}`$, $`n_g`$, $`n_g'`$ | effective index and group index at the cold resonance, and the group index slope with wavelength | 1, 1, 1/m |
| $`L`$ | round-trip length of the ring | m |
| $`V`$, $`V_\mathrm{ref}`$ | junction reverse bias, and its reference value | V |
| $`P_\mathrm{abs}`$ | optical power absorbed in a ring | W |
| $`g`$ | temperature rise of a ring at the end of the step per watt it absorbs during the step | K/W |
| $`T_\mathrm{other}`$ | ring temperature at the end of the step without this step's own absorbed light | K |
| $`x_m`$, $`a_m`$, $`c_{0,m}`$, $`c_{1,m}`$ | state of thermal lag m, its decay factor over the step, and its gains on the source power at the start and end of the step | K, 1, K/W, K/W |

## plant.py

| Function | What it computes |
| --- | --- |
| `Plant.solver_settled_thermal_state` | A warm start. It runs the same engine with every lag set to its infinite-step limit, $`a_m = 0`$, $`c_{0,m} = 0`$, $`c_{1,m} = r_m`$ (the lag's residue, K/W), and all inputs held at the reset tick. A world stops after at least three iterations once $`\max_n \lvert T_n^{(i)} - T_n^{(i-1)} \rvert < \epsilon_T`$ (default 2 mK). At most 200 iterations. |
| `Plant.physics_run_ticks` | Advances every world by up to n ticks through the compiled engine. All worlds must advance the same count. |
| `Plant.physics_advance_with_commands` | Queues the given codes to latch at $`k + d_\mathrm{ctrl}`$ (current tick plus controller latency, ticks), then advances n ticks with no controller. |

The other methods bind controller buffers, grow the command queue, and copy out sensors, the `Truth` snapshot, recorded traces and run counters.

## phase.py

Heat and bias move the resonance. The cold phase curve moves with it, so the phase at a fixed laser wavelength changes. All resonance orders get the same shift.

| Function | What it computes |
| --- | --- |
| `physics_bus_segment_power_transmission` | Bus power transmission before each ring. 1 for the first ring in bus order, $`e^{-\alpha_\mathrm{bus} d}`$ for the others, with bus loss $`\alpha_\mathrm{bus}`$ (1/m) and ring spacing $`d`$ (m). 1 everywhere if the spacing is missing or zero. |
| `physics_thermal_resonance_shift_m` | Thermal shift, the integral of the slope $`s(T) = s_0 (1 + \beta (T - T_0))`$: $`\Delta\lambda_r = s_0 \left[ (T - T_\mathrm{ref}) + \tfrac{1}{2} \beta \left( (T - T_0)^2 - (T_\mathrm{ref} - T_0)^2 \right) \right]`$ |
| `physics_rebase_thermal_tuning_coefficients` | The same law written about a previous temperature $`T_\mathrm{prev}`$: $`s_\mathrm{local} = s_0 (1 + \beta (T_\mathrm{prev} - T_0))`$, $`\beta_\mathrm{local} = \beta / (1 + \beta (T_\mathrm{prev} - T_0))`$ |
| `physics_evaluate_ring_resonance_shifts`, `physics_evaluate_ring_resonance_shifts_with_workspace` | Thermal shift plus the junction shift: $`\Delta\lambda_r = \Delta\lambda_\mathrm{thermal} + \lambda_\mathrm{res} \, (\delta n(V) - \delta n(V_\mathrm{ref})) / n_g`$, where $`\delta n`$ is the ring-level index change from the junction table (fill fraction included). Also writes the junction loss, capacitance and series resistance at $`V`$. The first name allocates the scratch for $`\delta n`$ and calls the second, which does the work. |
| `physics_intrinsic_loss_temperature_factor` | Loss multiplier $`s_\alpha = \exp\left( c_\mathrm{ring} (T - T_\mathrm{ref}) + c_\mathrm{h} (T_\mathrm{h} - T_\mathrm{ref}) \right)`$, with the two log-loss slopes in 1/K. |
| `physics_evaluate_coupler_power_fractions` | Per-pass power coupling of the through and drop couplers at each laser line: $`K_j^2(\lambda_L) = K_{j,\mathrm{ref}}^2 \exp\left( k_j (\lambda_L - \lambda_\mathrm{res}) \right)`$, with $`k_j`$ the log slope of the coupling (1/m). Values of 1 or more are set to $`1 - 10^{-15}`$. |
| `physics_evaluate_binary_ring_optical_inputs`, `physics_evaluate_binary_ring_optical_inputs_with_workspace` | Runs the shift, the loss factor and the function below for both data levels $`V_0`$ and $`V_1`$. The loss factor is computed once and used for both levels. The round-trip delay is taken at level 0. The first name allocates the 6 by N scratch and calls the second, which the engine calls every tick. |
| `physics_evaluate_ring_optical_inputs` | The line above followed by the coupler fractions. |

`physics_write_ring_optical_inputs_for_data_level` writes phase, field transmission, absorbed share and delay for one ring and one data level. The laser is placed on the cold phase curve at $`x = \lambda_L - \Delta\lambda_r`$, with $`d = x - \lambda_\mathrm{res}`$:

```math
\begin{aligned}
n(x) &= n_\mathrm{eff} + (n_\mathrm{eff} - n_g) \frac{d}{\lambda_\mathrm{res}} - \frac{n_g' \, d^2}{2 \lambda_\mathrm{res}} \\
\phi &= \frac{2 \pi \, n(x) \, L}{x} \\
T_\mathrm{rt} &= \frac{(n_g + n_g' d) \, L}{c}
\end{aligned}
```

The loss uses the reference intrinsic loss $`\alpha_i`$, the junction loss $`\alpha_j`$ at this bias and at the reference bias, and the fixed non-absorbing loss $`\alpha_\mathrm{nh}`$ (all 1/m):

```math
\begin{aligned}
\alpha &= \max\left( 0, \; (\alpha_i + \alpha_j(V) - \alpha_j(V_\mathrm{ref})) \, s_\alpha \right) \\
a &= e^{-\alpha L / 2} \\
\eta &= \min\left( 1, \; \frac{\max(0, \; \alpha - \alpha_\mathrm{nh})}{\alpha} \right)
\end{aligned}
```

$`a`$ is the round-trip field transmission and $`\eta`$ the share of the lost power that becomes heat ($`\eta = 0`$ when $`\alpha = 0`$).

## selfheat.py

Each ring solves, at the end of the step,

```math
F(T) = T - T_\mathrm{other} - g \, P_\mathrm{abs}(T) = 0
```

`solver_ring_temperature` finds the first root of $`F`$ reached from the previous temperature, so the ring stays on its thermal branch. A start of $`-\infty`$ or $`+\infty`$ picks the cold or hot end.

- The search stays inside $`[\min(T_\mathrm{other}, T_\mathrm{other} + g P_\mathrm{max}), \; \max(T_\mathrm{other}, T_\mathrm{other} + g P_\mathrm{max})]`$, where $`P_\mathrm{max}`$ (W) bounds the absorbed power. It moves warmer if $`F < 0`$ at the start and cooler if $`F > 0`$.
- With a curvature bound $`K_2 = \lvert g \rvert \, K_{2P}`$, where $`K_{2P}`$ (W/K^2) bounds $`\lvert d^2 P_\mathrm{abs} / dT^2 \rvert`$, and $`F' = 1 - g \, dP_\mathrm{abs}/dT`$, each move is the largest one that cannot pass a root:

```math
\Delta T = \frac{2 \lvert F \rvert}{F' + \sqrt{F'^2 + 2 K_2 \lvert F \rvert}}
```

- Without a curvature bound it takes a Newton move $`\lvert F \rvert / F'`$ when $`F' > 0`$.
- If a move is rejected it falls back to a secant between the two bracket ends, then to the midpoint.
- It stops when $`\lvert F \rvert \le \epsilon_T`$ or the bracket is narrower than $`\epsilon_T`$. It returns the temperature, $`P_\mathrm{abs}`$, its slope, the iteration count and a status (converged, iteration limit, power bound violated, or $`g`$ is not a number). If $`g = 0`$ it returns $`T_\mathrm{other}`$ directly.

`solver_coupled_temperatures_for_world` advances one world by one thermal step. With source power $`u_0`$ at the start and $`u_1`$ at the end of the step (W), source scale $`s`$ (1) and the previous absorbed power $`P_\mathrm{prev}`$ of the source ring:

```math
x_m \leftarrow a_m x_m +
\begin{cases}
s \, (c_{0,m} u_0 + c_{1,m} u_1) & \text{prescribed source} \\
s \, (c_{0,m} + c_{1,m}) \, P_\mathrm{prev} & \text{light absorbed in another ring} \\
0 & \text{light absorbed in the same ring}
\end{cases}
```

For each ring's observer, with the sums taken over its lags:

```math
T_\mathrm{other} = T_\mathrm{base} + \sum_m x_m, \qquad g = \sum_{m \, \in \, \mathrm{self}} s \, (c_{0,m} + c_{1,m})
```

The rings are then solved in bus order with `solver_ring_temperature`, and after each one the commit callback updates the light reaching the rings after it. With more than one sweep, the cross-ring lags are corrected by $`s \, (c_{0,m} + c_{1,m}) (P_\mathrm{new} - P_\mathrm{used})`$ and the rings are solved again, until the largest power change is at most $`10^{-12}`$ of the largest absorbed power. At the end every lag driven by the new absorbed light gets $`x_m \leftarrow x_m + s \, (c_{0,m} + c_{1,m}) P_\mathrm{new}`$.

| Function | What it computes |
| --- | --- |
| `solver_coupled_temperatures` | The step above for every world. Returns the number of failed ring solves. |
| `solver_temperature_history_for_world` | A run of steps for one world with held inputs ($`u_0 = u_1`$), keeping the ring temperature, absorbed power and observer temperatures after each step. |
| `SelfHeatWork.solver_coupled_temperature_step` | One step from Python. It gets $`a`$, $`c_0`$, $`c_1`$ for the step length from the thermal system and carries the accepted temperature and power to the next call. |

`validation_require_converged_temperature` stops the run when a ring solve fails.

## lorentzian.py

One ring, a sum of Lorentzian absorption lines. $`\gamma`$ is a line's half width at half maximum (m), $`p`$ its absorbed power on resonance (W), $`\Delta T = T - T_\mathrm{ref}`$, and here $`s_0`$ is the slope at $`T_\mathrm{ref}`$.

`physics_lorentzian_absorption_and_temperature_slope` returns the absorbed power and its slope with temperature:

```math
\begin{aligned}
\lambda_r &= \lambda_\mathrm{ref} + s_0 \left( \Delta T + \tfrac{1}{2} \beta \Delta T^2 \right), \qquad y_l = \frac{\lambda_r - \lambda_l}{\gamma_l} \\
P_\mathrm{abs} &= \sum_l \frac{p_l}{1 + y_l^2} \\
\frac{dP_\mathrm{abs}}{dT} &= \sum_l \frac{-2 p_l y_l}{(1 + y_l^2)^2} \cdot \frac{s_0 (1 + \beta \Delta T)}{\gamma_l}
\end{aligned}
```

`physics_lorentzian_absorption_bounds` bounds the power and its first two temperature derivatives over a temperature range $`\Delta T_\mathrm{max}`$, with $`s_b = \lvert s_0 \rvert (1 + \lvert \beta \rvert \Delta T_\mathrm{max})`$:

```math
\begin{aligned}
P_\mathrm{max} &= \sum_l p_l \\
D_T &= \frac{3 \sqrt{3}}{8} \, s_b \sum_l \frac{p_l}{\gamma_l} \\
D_{TT} &= 2 s_b^2 \sum_l \frac{p_l}{\gamma_l^2} + \frac{3 \sqrt{3}}{8} \, \lvert s_0 \rvert \lvert \beta \rvert \sum_l \frac{p_l}{\gamma_l}
\end{aligned}
```

The next three use one line, with detuning $`y`$ in half widths, $`y_o`$ the detuning without optical heating, and $`A`$ the peak self-heating shift in half widths, so that $`y = y_o + A / (1 + y^2)`$.

| Function | What it computes |
| --- | --- |
| `solver_lorentzian_fold_detunings` | The two folds, the real roots of $`(1 + y^2)^2 + 2 A y = 0`$, and for each the matching $`y_o = y - A / (1 + y^2)`$. None when $`A \le 8 / (3 \sqrt{3})`$. |
| `solver_lorentzian_equilibrium_detunings` | All real equilibria, stable or not: the real roots of $`y^3 - y_o y^2 + y - (y_o + A) = 0`$. |
| `physics_lorentzian_bistability_ratio` | $`\frac{G_\mathrm{sh} \, p}{\tfrac{1}{2} \cdot \tfrac{8}{3 \sqrt{3}} \cdot \mathrm{FWHM}}`$, with $`G_\mathrm{sh}`$ the resonance shift per absorbed watt (m/W) and FWHM the full linewidth (m). Above 1, two stable temperatures exist over some range of detuning. |

`packing_lorentzian_absorption_parameters` packs the line parameters for the first function.

## io.py

| Function | What it computes |
| --- | --- |
| `helper_command_queue_capacity` | Slots needed when one command is pushed per controller edge and the queue is checked every tick: $`\lfloor d_\mathrm{ctrl} / P \rfloor + 1`$, with latency $`d_\mathrm{ctrl}`$ and edge spacing $`P`$ in ticks. |
| `validation_clip_actuator_codes` | Clamps each code to its channel range $`[c_\mathrm{min}, c_\mathrm{max}]`$ and counts every clamped element. |
