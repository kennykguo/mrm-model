# drive

The heater and bias digital-to-analog converters (DACs), the voltage-dependent response of the modulator junction, and the heat caused by data switching. Controller codes come in; heater power, bias voltage, junction index change and switching heat go out to the thermal and optical models.

## Files

| File | What it does |
| --- | --- |
| [constants.py](constants.py) | drive law codes, data level conventions, status flag bits, bias and junction grid voltage limits |
| [packing.py](packing.py) | broadcasts parameters to world and ring axes, converts delays and update rates to whole ticks, checks driver full scales |
| [registers.py](registers.py) | the shared converter path: register latch, latency FIFO, DAC transfer, slew and settle over one tick |
| [heater_step.py](heater_step.py) | heater power with temperature-dependent resistance under each drive law, the shared supply limit, and one heater tick |
| [heater.py](heater.py) | `HeaterDriverParams` and `HeaterBank`: build the parameters and hold the state around the heater tick |
| [bias_step.py](bias_step.py) | one bias converter tick, with held DAC noise and an additive offset |
| [bias.py](bias.py) | `BiasDacParams` and `BiasBank`: build the parameters and hold the state around the bias tick |
| [junction_table.py](junction_table.py) | `JunctionTable` and the analytic depletion table built from ring or plant parameters |
| [junction_response.py](junction_response.py) | data levels, table lookup scaled to the ring, swing capacitance, switching heat |
| [operating_point.py](operating_point.py) | static studies: steady heater balance, loop gain, DAC transfer curves, data heat at given operating points |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`c`$ | converter code, n bits wide | codes |
| $`u`$ | normalized drive, the fraction of full scale | 1 |
| $`dt`$ | plant tick | s |
| $`R_0, \alpha, T_0`$ | heater resistance at the reference temperature, its temperature coefficient, the reference temperature | ohm, 1/K, K |
| $`T_\mathrm{pre}`$ | heater temperature before this tick's own heating | K |
| $`g_H`$ | heater temperature rise per watt within the tick | K/W |
| $`V`$ | junction reverse voltage, forward negative | V |
| $`f, L`$ | junction fill fraction and ring length | 1, m |

## registers.py

Heater and bias share this path: latch, delay, DAC transfer, slew, settle.

`physics_normalized_dac_drive` sums the weights of the set bits, adds an integral nonlinearity (INL) bow that is zero at both ends, and divides by the all-ones weight so full scale stays 1:

```math
u(c) = \frac{\sum_{i \in \text{set bits}} (2^i + \epsilon_i) + 4\, b_\mathrm{INL}\, u_0 (1 - u_0)}{\sum_{i=0}^{n-1} (2^i + \epsilon_i)}, \qquad u_0 = \frac{c}{2^n - 1}
```

`physics_slew_and_settle_row` solves the slew limit and a first-order settle filter $`\tau\, dy/dt = s(t) - y`$ exactly over one tick. The slewed value ramps from $`s_0`$ at signed rate r for $`t_1 = \min(\lvert y_\mathrm{target} - s_0 \rvert / s_\mathrm{max},\ dt)`$, then holds at $`s_1`$:

```math
\begin{aligned}
y(t_1) &= y_0 + (s_0 - y_0)(1 - e^{-t_1/\tau}) + r \left[t_1 - \tau (1 - e^{-t_1/\tau})\right] \\
y(dt) &= s_1 + (y(t_1) - s_1)\, e^{-(dt - t_1)/\tau} \\
y_\mathrm{avg} &= \frac{1}{dt} \int_0^{dt} y(t)\, dt
\end{aligned}
```

The average is integrated in closed form. With $`\tau \le 0`$ the output follows s(t); an infinite rate means no ramp.

| Function | What it computes |
| --- | --- |
| `physics_latch_command_row` | clamps a valid command to $`[c_\mathrm{min}, c_\mathrm{max}]`$ and queues it; the register takes the queued code once $`k - k_\mathrm{write} \ge n_\mathrm{min}`$ ticks |
| `physics_delay_register_row` | $`c_\mathrm{DAC}(k) = c_\mathrm{reg}(k - d)`$ through a circular FIFO |
| `physics_heater_drive_target_row` | $`u_\mathrm{target} = u(c)`$ per ring |
| `physics_bias_drive_target`, `physics_bias_drive_target_row` | $`V = V_\mathrm{min} + (V_\mathrm{max} - V_\mathrm{min})\, u(c)`$ |
| `helper_stable_ramp_integral_factor` | $`x + e^{-x} - 1`$, by series below $`x = 10^{-3}`$ |
| `physics_settling_over_idle_ticks` | settle filter over n idle ticks at a reached target: $`y \leftarrow y_\mathrm{target} + (y - y_\mathrm{target})\, e^{-n\, dt/\tau}`$ |

`validation_actuator_at_rest` reports when no command is pending, the FIFO holds only the register value and the output has settled, so ticks can be skipped.

## heater_step.py

The heater resistance follows its own temperature, and that temperature depends on this tick's power, so power is solved implicitly:

```math
R = R_\mathrm{pre} + k P, \qquad R_\mathrm{pre} = R_0 \left(1 + \alpha (T_\mathrm{pre} - T_0)\right), \qquad k = R_0\, \alpha\, g_H
```

$`R_\mathrm{pre}`$ is floored at $`10^{-3} R_0`$ and a negative drive is treated as 0.

| Function | What it computes |
| --- | --- |
| `solver_heater_power_at_voltage` | positive root of $`P (R_\mathrm{pre} + k P) = V^2`$: $`P = 2 V^2 / \left(R_\mathrm{pre} + \sqrt{R_\mathrm{pre}^2 + 4 k V^2}\right)`$ |
| `solver_heater_power_row`, voltage law | $`V = \min(u V_\mathrm{FS},\ V_\mathrm{comp})`$, then the root above, $`I = V/R`$ |
| `solver_heater_power_row`, current law | $`I = u I_\mathrm{FS}`$, $`P = I^2 R_\mathrm{pre} / (1 - k I^2)`$, $`V = I R`$. If $`I R_\mathrm{pre} > V_\mathrm{comp} (1 - k I^2)`$ the output becomes a voltage source at $`V_\mathrm{comp}`$. $`k I^2 \ge 1`$ is runaway: it also falls back to $`V_\mathrm{comp}`$, or raises when there is no finite compliance |
| `solver_heater_power_row`, power law | $`P = u P_\mathrm{FS}`$, $`V = \sqrt{P R}`$; if $`V > V_\mathrm{comp}`$ it is solved as a voltage source at $`V_\mathrm{comp}`$ |
| `physics_apply_supply_limits` | one scale per world from the summed power and current: $`s = \min\left(1,\ \sqrt{P_\mathrm{max} / \sum P},\ I_\mathrm{max} / \sum I\right)`$, then $`P \leftarrow s^2 P`$, $`V \leftarrow s V`$, $`I \leftarrow s I`$. Resistance is not solved again |
| `physics_heater_tick_row` | one tick in order: latch, FIFO, optional glitch code added and clipped to $`[0, 2^n - 1]`$, DAC transfer, slew and settle, power solve, supply limit |
| `physics_heater_bank_tick` | the same tick looped over worlds |

## heater.py

`HeaterDriverParams` builds the realized parameters and `HeaterBank.physics_heater_tick` runs `physics_heater_bank_tick` on its stored state. The builder converts code slew to drive slew by dividing by $`2^n - 1`$, and adds the thermal transport delay, rounded to whole ticks, to the DAC latency.

## bias_step.py

| Function | What it computes |
| --- | --- |
| `physics_bias_tick_row` | latch, delay queue (FIFO) and DAC transfer as above, then held noise $`V_n = \sigma_\mathrm{codes} \cdot \mathrm{LSB} \cdot z`$ with $`\mathrm{LSB} = (V_\mathrm{max} - V_\mathrm{min})/(2^n - 1)`$ and z standard normal, redrawn when the tick is a multiple of the noise period. Slew and settle follow, and the scenario offset is added to both the tick average and the end value |
| `physics_bias_bank_tick` | the same tick looped over worlds |

## bias.py

| Function | What it computes |
| --- | --- |
| `BiasDacParams.physics_bias_voltage_per_code` | $`\mathrm{LSB} = (V_\mathrm{max} - V_\mathrm{min})/(2^n - 1)`$ |
| `BiasDacParams.physics_bias_code_for_voltage` | nearest ideal code: $`c = \mathrm{clip}\left(\mathrm{round}((V - V_\mathrm{min})/\mathrm{LSB}),\ 0,\ 2^n - 1\right)`$ |
| `BiasBank.physics_bias_tick` | runs `physics_bias_bank_tick` on the stored state |

## junction_table.py

A `JunctionTable` holds four columns on a reverse voltage grid for a junction over the full circumference: index change relative to 0 V, absorption, capacitance per length and series resistance times length.

`assembly_analytic_junction_table` fills them from the depletion law on a grid from -0.5 to 4.0 V:

```math
\begin{aligned}
\Delta\lambda(V) &= A \left[(V + V_\mathrm{bi})^m - V_\mathrm{bi}^m\right] \\
\Delta n_\mathrm{eff}(V) &= \frac{n_g}{\lambda}\, \Delta\lambda(V) \\
C'(V) &= c_0' \left(1 + V/V_\mathrm{bi}\right)^{-m_C}, \qquad m_C = 1 - m \text{ by default} \\
\alpha(V) &= \max\left(\alpha_0 - \frac{4\pi q}{\lambda}\, \Delta n_\mathrm{eff}(V),\ 0\right)
\end{aligned}
```

The series resistance column is constant. A is the shift amplitude (m), m the depletion exponent, and q the loss ratio.

| Function | What it computes |
| --- | --- |
| `physics_depletion_wavelength_shift` | $`\Delta\lambda = A \left[x^m - V_\mathrm{bi}^m\right]`$ with $`x = \max(V + V_\mathrm{bi},\ 10^{-6})`$ |
| `assembly_junction_table_from_ring` | full-circumference values from ring-level ones: $`A = \eta_0 V_\mathrm{bi}^{1-m} / (m f)`$ from the 0 V efficiency $`\eta_0`$ (m/V), $`c_0' = C(0)/(f L)`$, $`r_s' = R_s f L`$, $`\alpha_0 = \alpha_\mathrm{ring}/f`$. Without q it uses $`q = (dQ_i/Q_i\, dV)\, \alpha_i \lambda^2 / (4\pi n_g \eta_0)`$ |
| `assembly_junction_table_from_plant` | one table per world from realized parameters, with bank-mean $`\lambda`$ and $`n_g`$. The ring absorption given at the reference bias is moved to 0 V: $`\alpha_0 = \alpha_\mathrm{ref}/f + (4\pi q/\lambda)\, \Delta n_\mathrm{eff}(V_\mathrm{ref})`$ |
| `physics_junction_tuning_efficiency` | $`d\lambda/dV = (\lambda/n_g)\, f\, \left[\Delta n_\mathrm{eff}(V + \delta) - \Delta n_\mathrm{eff}(V - \delta)\right] / (2\delta)`$ |
| `physics_fractional_quality_factor_slope` | $`(1/Q_i)\, dQ_i/dV = -f \left[\alpha(V + \delta) - \alpha(V - \delta)\right] / (2\delta\, \alpha_i)`$ |
| `JunctionTable.physics_ring_junction_response` | NumPy wrapper around `physics_junction_properties` |

## junction_response.py

Table lookups are linear between grid points. Outside the grid the end value is held and a clip flag is set.

| Function | What it computes |
| --- | --- |
| `physics_binary_voltage_levels_row` | the two data levels. Centered: $`V_\mathrm{lo,hi} = V_\mathrm{bias} \mp V_\mathrm{pp}/2`$. One sided: $`V_\mathrm{lo} = V_\mathrm{bias} - V_\mathrm{pp}`$, $`V_\mathrm{hi} = V_\mathrm{bias}`$. Both are clamped to the grid floor and ceiling with a flag |
| `helper_interpolate_voltage_column` | $`y = y_j + w (y_{j+1} - y_j)`$ with $`w = (V - V_j)/(V_{j+1} - V_j)`$ |
| `physics_integrated_voltage_column` | exact integral of that interpolant between two voltages, one trapezoid per grid cell, with the sign flipped for reversed limits |
| `physics_junction_properties_row` | ring-level values: $`\Delta n_\mathrm{ring} = f\, \Delta n_\mathrm{eff}(V)`$, $`\alpha_\mathrm{ring} = f\, \alpha(V)`$, $`C_j = f L\, c'(V)`$, $`R_s = r_s'(V)/(f L)`$ |
| `physics_effective_swing_capacitance_row` | charge-equivalent capacitance over the swing: $`C_\mathrm{eff} = f L \int_{V_\mathrm{lo}}^{V_\mathrm{hi}} c'(V)\, dV / (V_\mathrm{hi} - V_\mathrm{lo})`$. For a swing under 1e-9 V it uses $`f L\, c'`$ at the midpoint |
| `physics_switching_heat_row` | charging power $`P_c = \tfrac{1}{2} C_\mathrm{eff} V_\mathrm{pp}^2\, f_b\, D`$ with bit rate $`f_b`$ and transition density D. Junction heat $`P_J = e\, P_c\, R_s/(R_s + R_\mathrm{drv})`$. Driver heat $`P_D = e \left(P_\mathrm{static} + E_\mathrm{tr} f_b D\right)`$, plus $`e\, P_c\, R_\mathrm{drv}/(R_s + R_\mathrm{drv})`$ when the load share is added. e is the enable |
| `physics_binary_voltage_levels`, `physics_junction_properties`, `physics_effective_swing_capacitance`, `physics_switching_heat` | the row functions looped over worlds |

## operating_point.py

| Function | What it computes |
| --- | --- |
| `solver_static_heater_balance` | steady heater operating point through `solver_heater_power_row`, with $`g_H = R_\mathrm{th,H}`$ and $`T_\mathrm{pre} - T_0`$ set to the base temperature offset. For voltage drive at the reference base this is $`P (1 + \alpha R_\mathrm{th,H} P) = V^2/R_0`$ |
| `physics_incremental_heater_gain` | $`dP/dc`$ by central difference of the steady balance over a few codes, clipped at both rails |
| `physics_electrothermal_loop_gain` | $`L = \alpha R_\mathrm{th,H} P / (1 + \alpha\, \Delta T_H)`$ for current drive, $`-L`$ for voltage drive, 0 for power drive. $`\Delta T_H`$ defaults to $`R_\mathrm{th,H} P`$ |
| `physics_static_feedback_gain_factor` | $`1/(1 - L)`$ |
| `physics_compliance_voltage_margin` | $`V_\mathrm{comp} - I R_0 (1 + \alpha\, \Delta T_H)`$ |
| `physics_dac_bit_weight_errors` | bit errors from standard normal draws z: $`\epsilon_i = z_i\, \sigma_\mathrm{DNL} \sqrt{2^i / (2^n - 1)}`$ |
| `physics_dac_transfer_curve` | $`u(c)`$ for every code, $`\mathrm{INL}(c) = u(c)(2^n - 1) - c`$, and the differential nonlinearity (DNL) as the step between neighbouring codes minus 1, all in least significant bits (LSB) |
| `physics_data_heat_at_operating_points` | broadcasts inputs and calls `physics_switching_heat_row` |
