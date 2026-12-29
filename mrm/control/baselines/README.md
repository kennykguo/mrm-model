# baselines

The shipped ring controllers: heater feedback locks, dither and extremum seeking locks, sweep acquisition, the supervisor that brings up a whole wavelength-division multiplexed (WDM) bank, and the two model-based controllers. Look here to pick a controller by its registered name or to see the law it implements. Each one reads monitor codes and writes heater (and sometimes bias) codes through the interface in `mrm/control/api.py`; none of them reads the true device state.

## Files

| File | What it does |
| --- | --- |
| [\_\_init\_\_.py](__init__.py) | Imports every module so each controller registers its name. |
| [pi_lock.py](pi_lock.py) | `pi_lock` and `pi_lock_c`: hold a fraction of the measured monitor peak with heater proportional-integral (PI) feedback. |
| [proportional_integral/](proportional_integral/README.md) | Gain design, per-ring state machine and compiled twin of the PI lock. |
| [feedforward.py](feedforward.py) | `feedforward_pi`: the PI lock plus a die temperature feedforward on the heater code. |
| [midranging.py](midranging.py) | `midranging`: fast bias loop holds the monitor, slow heater loop brings the bias back to mid-range. |
| [dither_lockin.py](dither_lockin.py) | `dither_lockin`: square-wave heater dither, demodulated slope and curvature, lock to the peak or the inflection. |
| [dither_lockin_compiled.py](dither_lockin_compiled.py) | `dither_lockin_c`: the same algorithm on flat arrays, identical arithmetic. |
| [bias_dither.py](bias_dither.py) | `bias_dither`: dither the junction bias at the monitor sample rate, correct with the heater. |
| [extremum_seeking.py](extremum_seeking.py) | `es_po` and `es_sine`: climb to the monitor peak by three-point probing or by sine dither. |
| [ramp_acquire.py](ramp_acquire.py) | `ramp_acquire` and `acquire_then_lock`: sweep to find a resonance, then lock or hand over to another controller. |
| [acquisition/](acquisition/README.md) | The sweep and lock state machine `RampFSM` and its slope fit. |
| [bitstat_lock.py](bitstat_lock.py) | `bitstat_lock`: track the two data levels with comparator counts and keep the eye centred. |
| [wdm_supervisor.py](wdm_supervisor.py) | `wdm_supervisor`: map, assign and acquire the rings of a bank one at a time inside the heater supply budget. |
| [wdm_parameters.py](wdm_parameters.py) | `WdmParams`, the supervisor settings. |
| [wdm_line_labels.py](wdm_line_labels.py) | Stores each ring's swept resonance map and labels its events with line indices. |
| [wdm_line_plan.py](wdm_line_plan.py) | Picks the target resonance of a line and plans which ring takes which line. |
| [kalman_lqg.py](kalman_lqg.py) | Entry module of `kalman_lqg` and `kalman_lqg_c`; re-exports the lqg folder (LQG: linear quadratic Gaussian control, a Kalman filter with a linear quadratic regulator). |
| [lqg/](lqg/README.md) | Kalman filter and linear quadratic regulator (LQR) design, the observer step and its one-time acquisition. |
| [mpc.py](mpc.py) | `mpc` and `mpc_c`: model predictive control (MPC), the Kalman estimator with a constrained finite-horizon heater law. |
| [model_predictive/](model_predictive/README.md) | MPC prediction and cost matrices and the solver of its box-constrained quadratic program (QP). |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`T`$ | controller period, `spec.helper_period_s` | s |
| $`u`$ | heater code (centre code for the dither locks) | codes |
| $`y`$ | monitor block mean of this step | analog-to-digital converter (ADC) codes |
| $`u_\mathrm{min}, u_\mathrm{max}`$ | code range of the heater digital-to-analog converter (DAC) | codes |
| $`A`$ | dither amplitude | codes |
| $`S_1, S_2`$ | demodulated slope and curvature of the monitor against the dithered code | ADC codes per code, per code squared |
| $`y_\mathrm{dc}`$ | monitor level at the dither centre | ADC codes |

Every controller rounds its command to a whole code and clamps it to the DAC range. A step with no new valid monitor sample holds state and output.

## Fall detection and recapture

`pi_lock`, `dither_lockin`, `bias_dither` and both extremum seekers share one recovery rule, each with its own copy of the code. With $`h_\mathrm{max}`$ the largest of the last `jump_steps` readings and $`y_\mathrm{ref}`$ the peak or DC level before the fall, a fall is

```math
h_\mathrm{max} - y > f_\mathrm{fall}\, y_\mathrm{ref} \quad \text{and} \quad y < l_\mathrm{fall}\, y_\mathrm{ref}
```

(`fall_frac` 0.35, `fall_level` 0.4; `dither_lockin` uses only the first test). The heater then ramps up by `recapture_step_codes` per step. Readings count only above the guard code $`u_\mathrm{fall} + g`$. The ring is back on the stable side once the running maximum exceeds $`l_\mathrm{rec}\, y_\mathrm{ref}`$ (`recapture_level` 0.3) and the reading has dropped below $`(1 - d_\mathrm{rec})`$ of it (`recapture_drop` 0.02). Reaching $`u_\mathrm{max}`$ or `recapture_span_codes` above the guard is a fault and the code returns to $`u_\mathrm{fall}`$.

## pi_lock.py

The control law is in [proportional_integral](proportional_integral/README.md): error $`e = (y - fM) / \lvert s \rvert \cdot \sigma(u)`$ and a velocity PI clamped to the code range. This file holds the `Params`, the Python and compiled controller classes and the telemetry.

| Function | What it computes |
| --- | --- |
| `_helper_pi_telemetry` | `error_norm` $`= y/M - f`$; `locked` after `lock_steps` readings with $`\lvert y/M - f \rvert`$ below `lock_tol`; detuning estimate by Lorentzian inversion, $`\tfrac{1}{2}\, \mathrm{FWHM} \sqrt{1 / \max(y/M, 10^{-9}) - 1}`$ in pm, NaN without linewidth knowledge |

## feedforward.py

`FeedForwardPI` runs the PI lock on its integrator $`u`$ and adds a correction $`u_\mathrm{ff}`$ from the die temperature sensor. The applied code is $`\mathrm{clip}(\mathrm{round}(u + u_\mathrm{ff}),\ u_\mathrm{min},\ u_\mathrm{max})`$. The reference temperature is latched when a ring enters LOCK, so $`\Delta T = \hat{T} - T_\mathrm{ref}`$ starts at zero.

| Function | What it computes |
| --- | --- |
| `_physics_feedforward_sensitivity` | $`K_\mathrm{ff}`$ in codes per K. Calibrated: $`k \cdot K_\mathrm{cal} \cdot u_\mathrm{ref} / \max(u, 1)`$. Nominal: $`k \cdot (d\lambda/dT) / (\mathrm{pm\ per\ code\ at\ } u)`$. $`k`$ is `ff_scale` |
| `_physics_feedforward_codes` | quadratic heater law: $`u_\mathrm{ff} = \sqrt{\max(u^2 - 2 u K_\mathrm{ff}(u) \Delta T,\ 0)} - u`$. Linear law: $`u_\mathrm{ff} = -K_\mathrm{ff} \Delta T`$. Then clipped to $`[u_\mathrm{min} - u,\ u_\mathrm{max} - u]`$. The gain is evaluated at $`u`$, not at $`u + u_\mathrm{ff}`$ |
| `_helper_integrator_limits` | range of $`u`$ that keeps $`u + u_\mathrm{ff}`$ on the DAC. Quadratic: $`\sqrt{\max(u_\mathrm{min}^2 + b, 0)}`$ to $`\sqrt{\max(u_\mathrm{max}^2 + b, 0)}`$ with $`b = 2 u K_\mathrm{ff}(u) \Delta T`$. Linear: both rails shifted by $`K_\mathrm{ff} \Delta T`$. The integrator is held there and the type-2 velocity stops pushing into the rail |
| `step` | sensor temperature $`T = T_\mathrm{offset} + \mathrm{lsb} \cdot \mathrm{code}`$. Slope filter on each new sample $`\Delta t`$ after the last: $`\dot{T} \leftarrow \dot{T} + \tfrac{\Delta t}{\tau + \Delta t} (\Delta T_\mathrm{meas} / \Delta t - \dot{T})`$ with $`\tau`$ = `slope_tau_s`. Prediction $`\hat{T}`$: hold the latest sample; or interpolate linearly from the previous to the latest sample over one delivery period (default); or extrapolate $`T + \dot{T}\,(t_\mathrm{lat} + \tfrac{1}{2} t_\mathrm{per} + t_\mathrm{since})`$ |

When a ring leaves LOCK its $`u_\mathrm{ff}`$ is added to the integrator and the recapture guard, then cleared.

## midranging.py

`MidRanging.step` lets the PI lock acquire and settle, then measures the monitor slope per bias code with a $`\pm`$ `id_bias_codes` step (second half of each `id_steps` averaged):

```math
s_b = \frac{\bar{y}_+ - \bar{y}_-}{2\, \Delta b_\mathrm{id}}
```

After that both loops run every controller step. $`b`$ is the bias code, $`b_\mathrm{mid}`$ the window centre, $`s_h`$ the heater slope from the PI map (taken as $`-1`$ if unusable), $`M`$ the peak and $`f`$ the target fraction:

```math
\begin{aligned}
b &\leftarrow \mathrm{clip}\left(b - g_\mathrm{in}\, \frac{y - fM}{s_b},\ b_\mathrm{lo},\ b_\mathrm{hi}\right) \\
u &\leftarrow \mathrm{clip}\left(u + g_\mathrm{out}\, \frac{s_b}{s_h}\,(b - b_\mathrm{mid}) + \Delta u_\mathrm{PI},\ u_\mathrm{min},\ u_\mathrm{max}\right)
\end{aligned}
```

`inner_gain` is 0.5 and `outer_gain` 0.02. The bias window is `bias_mid_v` $`\pm`$ `bias_range_v` in codes. $`\Delta u_\mathrm{PI} = k_c\,[(e - e_\mathrm{prev}) + (T/T_i)\, e]`$ is added only when the bias sits on a window rail and `saturation_fallback` is on; otherwise it is zero. The PI fall test keeps running and hands the ring back to the PI state machine.

## dither_lockin.py

`_helper_dither_ring_step` applies four phases around the centre code, $`+A,\ 0,\ -A,\ 0`$, each held for `phase_steps` controller steps. The first `blank_steps` readings of a phase are dropped and the rest averaged into the phase means $`y_0 \ldots y_3`$. One cycle lasts $`4 n_\mathrm{ph} T`$ with $`n_\mathrm{ph}`$ = `phase_steps` (default 6). With $`p_2, p_3`$ the last two phase means of the previous cycle:

```math
\begin{aligned}
S_1 &= \frac{y_0 - y_1 - y_2 + y_3}{2A} \\
S_2 &= \frac{p_2 - 2 p_3 + 2 y_0 - 2 y_1 + y_2}{2A^2} \\
y_\mathrm{dc} &= \tfrac{1}{2}(y_1 + y_3)
\end{aligned}
```

The first cycle only primes $`p_2, p_3`$. The centre moves once per cycle.

Inflection mode (default) drives the normalized curvature to zero on the stable side, where $`S_1 < 0`$:

```math
\varepsilon = \frac{S_2\, y_\mathrm{dc}}{S_1^2}, \qquad
W = \frac{\sqrt{3}}{2} \cdot \frac{y_\mathrm{dc}}{-S_1}, \qquad
\Delta u = -g\, \frac{\varepsilon\, W}{3\sqrt{3}}
```

If $`S_1 \ge 0`$ the move is $`+\Delta u_\mathrm{max}`$ to leave the blue flank.

Peak mode takes a damped Newton step when the curvature is negative, $`\Delta u = g\, S_1 / (-S_2)`$, and otherwise a full step in the direction of the slope sign. Its error for telemetry is $`\varepsilon = S_1 A / y_\mathrm{dc}`$.

In both modes $`\Delta u`$ is limited to $`\pm`$ `max_step_codes`, the centre is clipped to the code range, and the stored $`p_2, p_3`$ are shifted by $`S_1 \Delta u`$ so the move is not read as curvature. The command is the centre plus the phase offset, clipped and rounded. `locked` needs $`\lvert \varepsilon \rvert`$ below `eps_tol` for `lock_cycles` cycles.

## dither_lockin_compiled.py

`helper_dither_lockin_compiled_step` is the compiled mirror of the step above. `packing_dither_lockin_initial_arrays` builds its arrays.

## bias_dither.py

The dither is on the junction bias, so it runs at the monitor sample rate instead of the controller rate.

| Function | What it computes |
| --- | --- |
| `helper_bias_dither_fast_kernel` | once per released monitor sample: adds the sample to the current phase (dropping `blank_samples` after each change), closes the phase mean after `samples_per_phase`, and writes the bias offset $`+A,\ 0,\ -A,\ 0`$ |
| `_helper_update_cycle_estimates` | the same $`S_1`$, $`S_2`$ and $`y_\mathrm{dc}`$ as dither_lockin, per bias code, plus the ratio $`r = S_1 A / y_\mathrm{dc}`$ and $`\varepsilon = S_2\, y_\mathrm{dc} / S_1^2`$ (NaN unless $`S_1 < 0`$) |
| `helper_reference_demodulation` | plain Python version of the fast demodulator for bit-exact tests |
| `BiasDither.reset` | DC bias code $`= \mathrm{round}\left((V_\mathrm{bias} - V_\mathrm{lo}) / (V_\mathrm{hi} - V_\mathrm{lo}) \cdot c_\mathrm{max}\right)`$ |

`helper_bias_dither_compiled_step` runs at the controller rate and acts once per completed dither cycle.

HOLD averages $`r`$ over `hold_cycles` to get the set point $`r_\mathrm{set}`$ (unless `r_set` is given). Identification steps the heater by $`\pm`$ `id_codes` for `id_cycles` each and averages the second half:

```math
g_r = \frac{\bar{r}_+ - \bar{r}_-}{2\, \Delta u_\mathrm{id}}, \qquad
g_y = \frac{\bar{y}_{\mathrm{dc},+} - \bar{y}_{\mathrm{dc},-}}{2\, \Delta u_\mathrm{id}}
```

LOCK needs $`g_r \ne 0`$ and $`g_y < 0`$. Ratio mode (default) then moves the heater by

```math
\Delta u = -g\, \frac{r - r_\mathrm{set}}{g_r}
```

Inflection mode uses $`W = \tfrac{\sqrt{3}}{2}\, y_\mathrm{dc} / (-g_y)`$ and $`\Delta u = -g\, \varepsilon\, W / (3\sqrt{3})`$, or $`+\Delta u_\mathrm{max}`$ when $`S_1 \ge 0`$. The move is limited to $`\pm`$ `max_step_codes` and the code to the DAC range. After a move that changes the rounded code, one cycle is skipped (two in inflection mode).

## extremum_seeking.py

`ExtremumSeekingPO._helper_update_ring` dwells at $`u`$, $`u + \Delta`$ and $`u - \Delta`$ for `settle_steps + avg_steps` steps each and averages the last `avg_steps` readings into $`y_0, y_+, y_-`$. With the curvature $`c = y_+ + y_- - 2 y_0`$:

```math
\Delta u =
\begin{cases}
g\, \dfrac{(y_+ - y_-)\, \Delta}{2 \lvert c \rvert} & c < -\kappa \max(y_0, 1) \\[2ex]
\pm \Delta u_\mathrm{max} \ \text{toward the larger probe} & \text{otherwise}
\end{cases}
```

$`\kappa`$ is `curv_floor_frac`. The move is limited to $`\pm`$ `max_step_codes` and the centre clipped to the code range. `mode = argmax` instead moves to whichever of the three probes read highest.

`ExtremumSeekingSine` commands $`u = \hat{u} + A \sin(\omega k)`$ with $`\omega = 2 \pi f_d T`$ (`dither_hz`, default 2 kHz; at least four controller steps per period). `_helper_update_ring` runs each step with $`a = 1 - e^{-2 \pi f_\mathrm{hp} T}`$ (`hpf_hz`):

```math
\begin{aligned}
y_\mathrm{lp} &\leftarrow y_\mathrm{lp} + a\,(y - y_\mathrm{lp}) \\
\xi &= \frac{(y - y_\mathrm{lp}) \sin(\omega k - \varphi)}{\max(y_\mathrm{lp}, 1)} \\
\hat{u} &\leftarrow \mathrm{clip}\left(\hat{u} + g\, \xi,\ u_\mathrm{min},\ u_\mathrm{max}\right)
\end{aligned}
```

$`\varphi`$ is `phase_rad` (plant lag at the dither frequency) and $`g`$ is `gain_codes`. `locked` needs the low-passed $`\xi`$ below `conv_tol`.

`_EsRing` holds the shared fall test and recapture ramp.

## ramp_acquire.py

`RampAcquire` waits `start_delay_s`, starts the up sweep on every active ring and then steps the `RampFSM`; the sweep rules and the lock law $`u \leftarrow \mathrm{clip}(u + k_i (y - y_\mathrm{set}))`$ are in [acquisition](acquisition/README.md). `AcquireThenLock` runs the same acquisition and, once every active ring has been in LOCK for `handoff_steps` consecutive steps, resets a second controller (default the PI lock) and passes all later observations to it. No new math in this file.

## bitstat_lock.py

`BitStatLock.step` uses `RampFSM` as the inner monitor loop and adds two threshold trackers per ring. $`W`$ is the comparator window in bits, $`\rho`$ the ones density `tx.ones_count / tx.bits`, and $`n_\mathrm{hi}`$ the number of bits at the brighter level: $`W(1 - \rho)`$ when `one_is_red`, else $`W \rho`$; $`n_\mathrm{lo} = W - n_\mathrm{hi}`$. The trackers take turns and aim for the median of each level:

| Tracker | Target count above its threshold |
| --- | --- |
| upper, $`t_\mathrm{hi}`$ | $`\tfrac{1}{2} n_\mathrm{hi}`$ |
| lower, $`t_\mathrm{lo}`$ | $`n_\mathrm{hi} + \tfrac{1}{2} n_\mathrm{lo}`$ |

| Function | What it computes |
| --- | --- |
| `_helper_update_threshold_tracker` | $`t \leftarrow \mathrm{clip}(t + \mathrm{sign}(\mathrm{above} - \mathrm{target}) \cdot \Delta,\ 0,\ t_\mathrm{max})`$. The step $`\Delta`$ grows by 1.5 after three moves in the same direction, halves on a reversal, and stays within `step_min_codes` and `step_max_frac` of the peak height |

Eye opening $`D = t_\mathrm{hi} - t_\mathrm{lo}`$ and centre $`c = \tfrac{1}{2}(t_\mathrm{hi} + t_\mathrm{lo})`$. The trackers freeze when $`\rho`$ is outside `rho_min` to `rho_max`, and the outer loop freezes when $`D`$ is below `eye_min_frac` of the peak height.

The outer loop adjusts the target fraction $`\alpha_\mathrm{eye}`$ (start 0.75). Ratio mode captures a reference $`R_\mathrm{ref}`$ of $`R = D / \max(c - y_\mathrm{bg}, 1)`$ and then holds it:

```math
\alpha_\mathrm{eye} \leftarrow \mathrm{clip}\left(\alpha_\mathrm{eye} + 0.75\, g_R\, \frac{R - R_\mathrm{ref}}{R_\mathrm{ref}},\ \max(\alpha_\mathrm{min}, 0.55),\ \alpha_\mathrm{max}\right)
```

`mode = po` instead steps $`\alpha_\mathrm{eye}`$ by `po_step` every `po_dwell_steps` and reverses direction when the mean $`D`$ of the dwell's second half got smaller.

The inner loop set point removes the effect of the data pattern on the mean monitor level, with $`\sigma = -1`$ when `one_is_red` and $`+1`$ otherwise:

```math
y_\mathrm{set} = y_\mathrm{bg} + \alpha_\mathrm{eye}\,(y_\mathrm{pk} - y_\mathrm{bg}) + \sigma\,(\rho - \tfrac{1}{2})\, D_\mathrm{last}
```

$`D_\mathrm{last}`$ is the last eye opening measured with good data.

## wdm_supervisor.py

`WdmSupervisor.step` moves each world through WAIT, MAP, ASSIGN, ACQUIRE and TRACK. Rings are mapped and acquired one at a time in bus order; the per-ring sweeps and locks are `RampFSM`.

| Function | What it computes |
| --- | --- |
| `_physics_heater_power_w` | nominal heater power $`P_n`$ (W) of each code: wraps `physics_heater_power_w` of [../startup/](../startup/README.md); `None` when the heater law or its full-scale power is not known |
| `_physics_heater_current_a` | nominal heater current $`I_n`$ (A) of each code: wraps `physics_heater_current_a` of [../startup/](../startup/README.md); `None` when the heater law or the cold resistance is not known |
| `_validation_supply_budget` | a set of heater codes is allowed when $`\sum_n P_n \le m\, P_\mathrm{max}`$ and $`\sum_n I_n \le m\, I_\mathrm{max}`$, with nominal heater power and current per code and $`m`$ = `supply_margin` (0.95). Limits that are not known are not checked |
| `_helper_supply_drive_cap` | the highest of 41 evenly spaced drives up to `map_w_max` that this ring can reach inside the budget with the other rings at their present codes |
| `_helper_start_ring_search` | search window around the target event at drive $`w_k`$ plus the measured drift: from $`\phi`$ times the gap to the event below, to $`\phi`$ times the gap to the event above ($`\phi`$ = `window_frac`; 0.75 below and 0.35 above with a factory table) |
| `_validation_fresh_lock` | flags the lock as uncertain when the drive where it was found differs from the map (plus drift) by more than 0.3 of the smaller neighbouring gap |
| `_helper_acquire_step` | after a lock, compares the acquired peak height with the mapped one; below `verify_height_frac` (0.5) it is marked wrong and the next higher resonance of the same line is tried once. The drift is the median of found minus mapped drive over the rings acquired so far |
| `_helper_track_step` | counts steps where any locked ring is at or above `excess_code_frac` of full scale or the locked codes exceed the supply budget. After `excess_steps` in a row, the cyclic policy moves every ring to line $`(\mathrm{line} + 1) \bmod L`$, taking the nearest resonance of that line below the ring's present drive, and reacquires |

`line_confident` in telemetry is locked and map labelled and not wrong and not uncertain.

## wdm_line_plan.py

`_helper_plan_line_assignment` is the assignment rule. The cost of giving line $`m`$ to ring $`n`$ is the drive $`w_{n,m}`$ of the ring's lowest resonance labelled $`m`$ at or above `w_min_target` (`_helper_target_index`), infinite when it has none. $`\ell_n`$ is the declared line of ring $`n`$ and $`L`$ the number of lines.

| Policy | Rule |
| --- | --- |
| fixed | every ring keeps $`\ell_n`$ |
| cyclic | candidate barrel shifts $`\ell_n \to (\ell_n + k) \bmod L`$. Try $`k = 0`$ first, then the others in order of total drive $`\sum_n w_{n,(\ell_n + k) \bmod L}`$ (a missing resonance counts as 10). Take the first shift where every ring has a resonance and the codes at $`w + 2 \Delta w_\mathrm{acq}`$ pass the supply budget. If none passes, take the shift with the smallest finite total drive |
| any | minimum total drive over all one-to-one assignments (`scipy.optimize.linear_sum_assignment`; a missing resonance costs 1000) |

The policy falls back to fixed when the controller does not own `tx.assignment`.

| Function | What it computes |
| --- | --- |
| `_physics_table_drive_shift` | shift of factory table drives for the present die temperature: $`\Delta w = -(T_\mathrm{die} - T_\mathrm{cal}) \cdot (d\lambda/dT) / (d\lambda/dw)`$ |
| `_helper_ring_events` | with a factory table, floor drives are placed 40% into the gap above the previous event |

## wdm_line_labels.py

`_helper_take_ring_map` sorts the events of a finished map sweep by drive and flags a ring as captured at start when its first reading sits more than 0.3 of the median event height above the lowest floor. `_helper_label_fresh_map` and `_helper_label_bank` call the pattern fits in `mrm/control/calibration.py` (`solver_label_lines_by_pattern`, `solver_label_bank_by_pattern`); a fresh single-ring map is fitted within $`\pm 1.5\%`$ of the free spectral range (FSR) and $`\pm 0.15`$ of the curvature of an earlier fit when one exists.

## wdm_parameters.py

Settings only.

## kalman_lqg.py

Re-exports the [lqg](lqg/README.md) folder and registers `kalman_lqg_c`. In LOCK the controller runs, once per controller period,

```math
\mathbf{z} \leftarrow \mathbf{z} + \mathbf{L}\,(y - y_0 - \mathbf{C}_y \mathbf{z}), \qquad
u = \mathrm{clip}\left(\mathrm{round}(u_0 - \mathbf{K}_f \mathbf{z}),\ u_\mathrm{min},\ u_\mathrm{max}\right), \qquad
\mathbf{z} \leftarrow \boldsymbol{\Phi} \mathbf{z} + \mathbf{G}\,(u - u_0)
```

with the gains from the Riccati equations described there.

## mpc.py

`LinearMPC` inherits the estimator and acquisition of `KalmanLQG` and replaces the feedback law. Each step it solves the QP of [model_predictive](model_predictive/README.md) for the command deviations $`\mathbf{U}`$ and applies only the first one.

| Function | What it computes |
| --- | --- |
| `assembly_mpc_controller_design` | slew limit per step $`s = \max(1,\ \lfloor \min(s_\mathrm{set},\ \dot{c}_\mathrm{hw}\, T) \rfloor)`$ with $`s_\mathrm{set}`$ = `slew_codes_per_step` (500) and $`\dot{c}_\mathrm{hw}`$ the nominal hardware slew in codes per second when known |
| `_helper_qp_bounds` | code box $`u_\mathrm{min} + m - u_0 \le U_i \le u_\mathrm{max} - m - u_0`$ ($`m`$ = `code_margin`) and slew box $`\lvert U_i - U_{i-1} \rvert \le s`$, the first one measured from the previous command |
| `_helper_heater_command` | linear term $`\mathbf{q} = \mathbf{F}_q \mathbf{z} + \mathbf{g}_\mathrm{prev} U_{-1}`$; warm start from the previous solution shifted by one step (a newly locked ring starts from holding the command); then $`u = \mathrm{clip}(\mathrm{round}(u_0 + U_0),\ u_\mathrm{prev} - s,\ u_\mathrm{prev} + s)`$. The inherited step clamps $`u`$ to the DAC range before the Kalman prediction |

`helper_mpc_compiled_step` is the compiled lock path (warm start only); `_packing_mpc` and `packing_mpc_initial_arrays` lay out its arrays.
