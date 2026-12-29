# tick

One compiled simulation step for one world. Look here for the exact order and equations of a step. [timeline.py](timeline.py) runs the loop; the other files are the stages it calls, in the order listed below. Most stages call the device models in [../../plant](../../plant/README.md) and add the bookkeeping the engine needs around them.

## Files

| File | What it does |
| --- | --- |
| [world.py](world.py) | `_physics_advance_world_block`: takes the array views, lag tables and scratch arrays of one world once per block, then calls the step loop. No equations. |
| [timeline.py](timeline.py) | `_physics_advance_world_steps`: the step loop. Controller edge, inputs, drive, heat sources, step length, heater, heat step, sensors, endpoint. |
| [delivery.py](delivery.py) | Releases sensor delay queues (FIFOs) and packs the observation at a controller edge, feeds the fast kernel, clips and queues commands for tick k + controller latency, schedules edge j at phase + j x period + jitter (ticks). |
| [inputs.py](inputs.py) | Latches due commands, evaluates the scenario, and sets laser lines, chip input power, traffic and fault masks. |
| [drive.py](drive.py) | Bias digital-to-analog converter (DAC) path, the two junction voltages of the two-level (NRZ) data signal, ring optics inputs at the previous temperature, and switching heat. |
| [charge.py](charge.py) | Charge-equivalent junction capacitance over the NRZ swing. |
| [optical_state.py](optical_state.py) | Phase sensitivity to a resonance shift, the cold-phase inversion, exact detuning, and the cache of line wavelengths. |
| [step_length.py](step_length.py) | Picks the step length h under the auto policy. |
| [heat_paths.py](heat_paths.py) | Lag index lists, per-step gains and the heater split used by the heat step. |
| [heaters.py](heaters.py) | Heater DAC path and supply-limited heater power. |
| [heat_step.py](heat_step.py) | Advances the thermal lags and solves the ring temperatures in bus order. |
| [self_heating.py](self_heating.py) | Root solve for one ring's temperature with temperature-dependent absorption. |
| [absorption.py](absorption.py) | Absorbed power and its temperature slope at a trial temperature; commits the accepted optics and passes light to the next ring. |
| [sensors.py](sensors.py) | Forms sensor inputs and runs monitor, error counter, temperature sensors and heater readback for every tick of the step. |
| [truth.py](truth.py) | End-of-step ground truth: detuning, line the ring sits on, monitor current, relative optical modulation amplitude (relOMA), extinction, insertion loss. |
| [oracle.py](oracle.py) | The oracle: the best stable relOMA over a detuning scan, computed from the true device state, and the oracle lock reference. |
| [endpoint.py](endpoint.py) | Calls truth, the oracle on its period, the score accumulators and the trace recorder. No equations. |
| [views.py](views.py) | Row and offset helpers for the packed world arrays. No equations. |
| [layout.py](layout.py) | Row index constants, packed-table strides, mode and policy codes, and the layout checksum check. No equations. |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`k`$, $`h`$ | start tick of the step, step length | ticks |
| $`x_m`$ | state of thermal lag m, a temperature rise | K |
| $`a_m`$ | decay factor of lag m over the step, $`e^{-h/\tau}`$ | 1 |
| $`c_{0,m}`$, $`c_{1,m}`$ | gains of the source power at the start and end of the step | K/W |
| $`u_{0,s}`$, $`u_{1,s}`$ | power of heat source s at the start and end of the step | W |
| $`\sigma_s`$ | source scale `src_scale` | 1 |
| $`w_m`$ | $`\sigma_s (c_{0,m} + c_{1,m})`$, gain of a power held over the step | K/W |
| $`\lambda_l`$ | laser line wavelength | m |
| $`\delta`$ | resonance shift relative to the cold curve | m |
| $`\varphi_0`$, $`\varphi_1`$ | round-trip phase at NRZ level 0 and 1 | rad |
| $`s_0`$, $`\beta`$ | thermal tuning slope and its relative curvature at the reference temperature | m/K, 1/K |

## inputs.py

| Function | What it computes |
| --- | --- |
| `io_apply_world_inputs` | line power scale $`10^{d/10} \cdot e`$ with $`d`$ the scenario power step (dB) and $`e`$ the enable clipped to 0..1; tuning offset $`f_\mathrm{tune} = n_\mathrm{code} \cdot f_\mathrm{LSB}`$; reset ramp $`r = \min(\max((k - k_\mathrm{reset} + 1)/n_\mathrm{ramp}, 0), 1)`$; chip power $`P_\mathrm{chip} = P \, T_\mathrm{in} \, 10^{-L/10} \, r`$ with input loss $`L`$ (dB); $`\lambda_l = c/f`$; swing $`V_\mathrm{pp} \cdot g_\mathrm{swing}`$ with the scenario swing scale $`g_\mathrm{swing}`$; glitch code offset rounded to an integer. |

## drive.py

`physics_prepare_ring_drive` runs steps 7 to 10 of [the tick order](../README.md). The DAC, NRZ, phase and switching-heat laws are the plant's ([../../plant/drive](../../plant/drive/README.md), [../../plant/phase.py](../../plant/phase.py)); the function itself adds:

| Quantity | Equation |
| --- | --- |
| scenario bias to code | $`n = \mathrm{clip}(\mathrm{rint}((V - V_\mathrm{min})/\mathrm{LSB}),\, 0,\, n_\mathrm{max})`$, $`\mathrm{LSB} = (V_\mathrm{max} - V_\mathrm{min})/n_\mathrm{max}`$ |
| fast-kernel offset | effective code = register + offset, clipped to $`[0, n_\mathrm{max}]`$, before the latency FIFO |
| bias noise | $`V_\mathrm{noise} = \sigma_\mathrm{LSB} \cdot \mathrm{LSB} \cdot z`$, one normal draw $`z`$ per ring, redrawn every `bi_noise_per` ticks and held between |
| settle target | $`V_t = V_{t0}(n) + V_\mathrm{noise}`$; the scenario bias offset is added after slew and settle |
| linewidth in wavelength | $`\Delta\lambda = \lambda_l^2 \, \Delta f / c`$ |
| series resistance | $`R_s = \tfrac{1}{2}(R_{s,0} + R_{s,1})`$ |
| swing for heat | $`V_\mathrm{hi} - V_\mathrm{lo}`$ after clipping to the junction grid |

## charge.py

| Function | What it computes |
| --- | --- |
| `physics_integrated_charge_table` | trapezoid charge per length at the grid nodes, $`Q_{j+1} = Q_j + \tfrac{1}{2}(c_j + c_{j+1})(V_{j+1} - V_j)`$, $`Q_0 = 0`$ (C/m) |
| `_physics_charge_at_voltage` | $`Q(x) = Q_j + d\,(c_j + \tfrac{d}{2h}(c_{j+1} - c_j))`$ with $`d = x - V_j`$, $`h = V_{j+1} - V_j`$; outside the grid the end capacitance is held constant |
| `physics_swing_capacitance_row` | $`C_\mathrm{eff} = f L \, (Q(V_\mathrm{hi}) - Q(V_\mathrm{lo}))/(V_\mathrm{hi} - V_\mathrm{lo})`$ with fill fraction $`f`$ and ring length $`L`$; for a swing below 1e-9 V, $`f L \, c(V_\mathrm{mid})`$ |

## optical_state.py

| Function | What it computes |
| --- | --- |
| `physics_shifted_phase_sensitivity` | $`\partial\varphi/\partial\lambda_r = 2\pi c \, T_\mathrm{rt} / (\lambda_l - \delta)^2`$ with round-trip group delay $`T_\mathrm{rt}`$ (rad/m) |
| `physics_resonance_detuning` | $`\lambda_\mathrm{res} - \lambda_l = x_m - (\lambda_l - \delta)`$, where $`x_m`$ is the cold wavelength of order m from the solver below; positive when the resonance is red of the line |

`solver_cold_phase_coordinate` finds the cold wavelength $`x`$ whose round-trip phase is `target` cycles. Up to five Newton steps, stopping early at a floating-point fixed point:

```math
\begin{aligned}
n(x) &= n_e + (n_e - n_g)\frac{x - \lambda_r}{\lambda_r} - \frac{n_g'}{2}\frac{(x - \lambda_r)^2}{\lambda_r} \\
n_g(x) &= n_g + n_g'(x - \lambda_r) + \frac{n_g'}{2}\frac{(x - \lambda_r)^2}{\lambda_r} \\
x &\leftarrow x + \left(\frac{n(x) L}{x} - \mathrm{target}\right)\frac{x^2}{n_g(x) L}
\end{aligned}
```

$`\lambda_r`$ is the cold resonance wavelength, $`n_e`$ and $`n_g`$ the effective and group index there, $`n_g'`$ the group-index slope (1/m), $`L`$ the round-trip length (m).

## step_length.py

`_helper_auto_substep_a` returns the largest power of two $`h \le \mathrm{lim}`$, capped at $`2^{p_\mathrm{max}}`$. It returns 1 when a fast kernel runs, a command is due, the laser ramp is active, a DAC path is not at rest, or a held scenario signal changed. Otherwise `lim` is the smallest of: ticks to the block end, the next controller edge, the next queued command, the next oracle tick, the next bias-noise redraw, the last tick where each scenario signal stays linear or held, the end of each open record window and BER window, and

| Rule | Equation |
| --- | --- |
| growth | $`h \le 2 h_\mathrm{prev}`$ |
| detuning rate | $`h \le \lfloor \Delta\lambda_\mathrm{max} / \rho \rfloor`$ with $`\rho = \max_n \lvert \lambda_{\mathrm{res},n} - \lambda_{\mathrm{res},n}^\mathrm{prev} \rvert / h_\mathrm{prev}`$ (m per tick, set in timeline.py) |
| absorbed power | one tick if $`\lvert P - P_\mathrm{prev} \rvert > \epsilon \max(\lvert P \rvert, \lvert P_\mathrm{prev} \rvert)`$ for any ring |
| kink of a first-order-hold signal | one tick if $`\lvert s_\mathrm{now} - s_\mathrm{prev} \rvert > \tfrac{1}{2}\max(\lvert s_\mathrm{now} \rvert, \lvert s_\mathrm{prev} \rvert)`$ and above $`10^{-12} \lvert v \rvert`$, with slopes per tick |

After choosing h it is halved until every held scenario signal has the same value at k and k + h.

## heat_paths.py

| Function | What it computes |
| --- | --- |
| `_physics_thermal_gains` | $`w_m = \sigma_s (c_{0,m} + c_{1,m})`$; optical self gain of observer o, $`g_o = \sum w_m`$ over its own-ring optical lags; heater self gain $`g_n = \sum w_m`$ over the lags from heater n to its own resistor observer |
| `_physics_heater_split`, `_physics_heater_split_all` | heater-resistor rise without this step's own heater power, $`T_{\mathrm{pre},n} = \sum_m a_m x_m + \sum_{m:\, s \ne \mathrm{own}} \sigma_s (c_{0,m} u_{0,s} + c_{1,m} u_{1,s})`$ over the lags of that observer |

timeline.py then gives the heater solve $`T_H = T_\mathrm{base}(k+h) + T_\mathrm{pre} + g_n P_H`$. The remaining functions build index lists and skip sources whose lags are all exactly +0.0 with zero input.

## heaters.py

`physics_apply_heater_drive`: effective code = register + fast-kernel offset, clipped to the register range, through the latency FIFO; the glitch offset is added at the converter and clipped to $`[0, n_\mathrm{full}]`$. The plant functions then give the normalized drive, slew and settle, the heater power at $`T_H`$ above, and the shared supply scale. The resulting $`P_H`$ is held over the step: $`u_0 = u_1 = P_H`$.

## heat_step.py

`_solver_coupled_temperatures_for_tick`, in this order:

| Lags | Update |
| --- | --- |
| driven by prescribed source powers | $`x_m \leftarrow a_m x_m + \sigma_s (c_{0,m} u_{0,s} + c_{1,m} u_{1,s})`$ |
| carrying another ring's absorbed light | $`x_m \leftarrow a_m x_m + w_m P_{\mathrm{prev},j}`$, the absorbed power of ring j from the previous step |
| all others | $`x_m \leftarrow a_m x_m`$ |

Each observer then reads $`T_o = T_\mathrm{base}(k+h) + \sum_{m \in o} x_m`$.

Then each ring k in bus order solves $`T_k = T_o + g_o P_\mathrm{abs}(T_k)`$ (self_heating.py) and commits its optics so the next ring sees its through power. With more than one outer sweep, the cross-ring lags are corrected by $`x_m \leftarrow x_m + w_m (P_{\mathrm{new},j} - P_{\mathrm{cross},j})`$ and the sweep repeats until $`\max_k \lvert P_{\mathrm{new},k} - P_{\mathrm{cross},k} \rvert \le 10^{-12} \max_k \lvert P_{\mathrm{new},k} \rvert`$. Last, the remaining optical lags get the accepted power: $`x_m \leftarrow x_m + w_m P_{\mathrm{new},j}`$, added to their observer as well.

## self_heating.py

`_solver_ring_temperature_for_tick` finds the root of

```math
F(T) = T - T_\mathrm{other} - g \, P_\mathrm{abs}(T), \qquad F'(T) = 1 - g \, \frac{dP_\mathrm{abs}}{dT}
```

inside the bracket between $`T_\mathrm{other}`$ and $`T_\mathrm{other} + g P_\mathrm{max}`$, starting from the previous temperature and moving toward the first root. With a curvature bound $`K_2 = \lvert g \rvert \, \max \lvert P_\mathrm{abs}'' \rvert`$ the step is the earliest possible crossing:

```math
d = \frac{2 \lvert F \rvert}{F' + \sqrt{F'^2 + 2 K_2 \lvert F \rvert}}
```

Without a bound it takes the Newton step $`\lvert F \rvert / F'`$ when $`F' > 0`$. A step that leaves the bracket falls back to the secant through the two bracket ends, then to bisection. It stops when $`\lvert F \rvert \le`$ `tol_k` or the bracket is narrower than `tol_k`. With $`g = 0`$ the answer is $`T_\mathrm{other}`$.

## absorption.py

`physics_trial_absorption_for_tick` sets ring k to trial temperature T, evaluates the plant ring response, and sums over laser lines:

```math
\begin{aligned}
P_\mathrm{abs} &= \sum_l P_l \left( q_0 \eta_{0,l} A_{0,l} + q_1 \eta_{1,l} A_{1,l} \right) \\
\frac{dP_\mathrm{abs}}{dT} &= \frac{d\lambda_r}{dT} \sum_l P_l \left( q_0 \eta_{0,l} \frac{\partial A_{0,l}}{\partial \varphi} + q_1 \eta_{1,l} \frac{\partial A_{1,l}}{\partial \varphi} \right) \frac{\partial \varphi}{\partial \lambda_r}
\end{aligned}
```

$`P_l`$ is the power reaching the ring on line l (W), $`A`$ the intrinsic-loss power fraction, $`\eta`$ the share of that loss that becomes heat, $`q_1`$ the probability of a one and $`q_0 = 1 - q_1`$ (with a single data level, $`q_1 = 0`$).

`physics_commit_optical_power_for_tick` reuses the last trial when it was for the same ring and temperature, otherwise re-evaluates, then passes the through power to the next ring.

## sensors.py

| Function | What it computes |
| --- | --- |
| `io_sample_world_sensors` | background $`P_\mathrm{bg} = \sum_l P_{\mathrm{in},l}`$; $`\mathrm{OMA} = \lvert P_{\mathrm{out},1} - P_{\mathrm{out},0} \rvert`$ on the declared line; bit error rate (BER) from $`\mathrm{OMA} \cdot T_\mathrm{link}`$ and the receiver sensitivity (plant law); in a multi-tick step the monitor power at sub-tick j is $`P_\mathrm{PD} = P_\mathrm{prev} + \tfrac{j+1}{h}(P_\mathrm{end} - P_\mathrm{prev})`$ |

## truth.py

`_physics_evaluate_world_truth`, per ring n with declared line dl:

| Quantity | Equation |
| --- | --- |
| thermal shift since the reference temperature | $`\delta_T = s_0 (\Delta T + \tfrac{1}{2}\beta \Delta T^2)`$, $`\Delta T = T_\mathrm{ring} - T_\mathrm{ref}`$ |
| mean phase at line l | $`\varphi = \tfrac{1}{2}(\varphi_0 + \varphi_1) + \tfrac{\partial\varphi}{\partial\lambda_r} \delta_T`$ |
| nearest order | $`m = \lfloor \varphi / 2\pi + \tfrac{1}{2} \rfloor`$ |
| first-order detuning to line l | $`d_l = (\varphi - 2\pi m) / \tfrac{\partial\varphi}{\partial\lambda_r}`$ |
| line the ring sits on | the line with the smallest $`\lvert d_l \rvert`$ among those with $`\lvert d_l \rvert \le W \lambda_l^2 \Delta f / c`$, else -1 ($`W`$ = `wrong_window`) |
| exact detuning | $`x_m - x_\mathrm{end}`$, $`x_\mathrm{end} = \lambda_{dl} - (\tfrac{1}{2}(\delta_0 + \delta_1) + \delta_T)`$, $`x_m`$ by the Newton loop of optical_state.py |
| detuning in half-widths | detuning divided by $`\tfrac{1}{2}\lambda_{dl}^2 \Delta f / c`$ |
| monitor current | $`I = G \, R \, (P_\mathrm{drop} + b \, P_\mathrm{bg}) + I_\mathrm{dark}(T_\mathrm{PD})`$ |
| relOMA | $`\lvert T_1 - T_0 \rvert / P_\mathrm{in}`$ at the ring's through port, 0 when $`P_\mathrm{in} = 0`$ |
| extinction, insertion loss | $`10 \log_{10}(P_\mathrm{hi}/P_\mathrm{lo})`$, $`-10 \log_{10}(P_\mathrm{hi}/P_\mathrm{in})`$ (dB) |
| wrong line, fixed assignment | sits on a line other than the declared one |
| wrong line, cyclic assignment | offset $`(l_\mathrm{on} - l_\mathrm{decl}) \bmod L`$ differs from the most common offset over the rings that sit on a line (ties go to the smaller offset) |

`physics_record_world_truth` is the kernel entry for world b: it unpacks that world's rows of the state and calls `_physics_evaluate_world_truth` at the end-of-step base temperature, with the dB diagnostics on.

## oracle.py

`_physics_record_oracle_for_world` unpacks world b's rows and scan buffers and calls `_physics_scan_ring_modulation`, which holds the math.

`_physics_scan_ring_modulation` scans the mean resonance of each ring across its declared line while keeping the NRZ phase step $`\Delta\varphi = \varphi_1 - \varphi_0`$:

```math
\begin{aligned}
d_i &= \left(-1.5 + \frac{3 i}{n - 1}\right) \mathrm{FWHM}, \qquad \mathrm{FWHM} = \lambda^2 \Delta f / c \\
\varphi_i^{\pm} &= 2\pi m + \frac{\partial\varphi}{\partial\lambda_r} d_i \pm \tfrac{1}{2}\Delta\varphi \\
y_i &= \lvert T_1(\varphi_i^{+}) - T_0(\varphi_i^{-}) \rvert
\end{aligned}
```

A point is stable when the static self-heating loop gain is below one:

```math
z_\mathrm{opt} \, s_0 (1 + \beta \Delta T) \cdot P_\mathrm{in} \left( (1 - q_1)\eta_0 \frac{\partial A_0}{\partial\varphi} + q_1 \eta_1 \frac{\partial A_1}{\partial\varphi} \right) \frac{\partial\varphi}{\partial\lambda_r} < 1
```

`RF_ORACLE` is the largest $`y_i`$ over stable points, `RF_ORACLE_UNR` over all points. With the oracle lock reference on, the chosen point is refined by the parabola through its two neighbours, $`\mathrm{off} = \tfrac{1}{2}(y_{-} - y_{+})/(y_{-} - 2 y_0 + y_{+})`$ clipped to half a grid step, and converted to an exact detuning with `solver_cold_phase_coordinate`.
