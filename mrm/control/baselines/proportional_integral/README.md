# proportional_integral

The parts of the proportional-integral (PI) heater lock that holds a fraction of the monitor peak (`pi_lock`, `pi_lock_c`). The controller classes live one level up in [pi_lock.py](../pi_lock.py); this folder holds the gain design, the per-ring state machine and its compiled twin.

## Files

| File | What it does |
| --- | --- |
| [design.py](design.py) | Reads the nominal device the controller is allowed to know, picks the PI gains and the gain schedule, averages monitor samples into one reading per step, and names the lock states. |
| [tracking.py](tracking.py) | Advances one ring by one controller step in plain Python: sweep, peak and slope measurement, PI update with clamping, fall detection and recapture. |
| [compiled.py](compiled.py) | The same step on flat arrays for numba, with the array layout constants. Same operations in the same order, so both give the same codes. |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`T`$ | controller period, `spec.helper_period_s` | s |
| $`u`$ | heater code held by the integrator | codes |
| $`y`$ | monitor block mean of this step | analog-to-digital converter (ADC) codes |
| $`M`$ | measured (or factory) monitor peak, `peak` | ADC codes |
| $`f`$ | target fraction of the peak, `fraction`, default 0.7 | 1 |
| $`s`$ | monitor slope at the set point, `slope`, negative on the stable flank | ADC codes per code |
| $`u_\mathrm{ref}`$ | heater code where the slope was fitted | codes |
| $`u_\mathrm{min}, u_\mathrm{max}`$ | code range of the heater digital-to-analog converter (DAC) | codes |

## design.py

`NominalModel` holds only the nominal fields that the knowledge tokens grant; anything not granted stays `None`.

| Function | What it computes |
| --- | --- |
| `NominalModel.assembly_from_spec` | centre wavelength $`\lambda = c / \bar{f}_\mathrm{line}`$ (1310 nm without the line grid); heater efficiency in pm per mW $`= (\lambda^2 \cdot \mathrm{FSR} / c) / P_\mathrm{FSR}`$; linewidth $`\mathrm{FWHM} = \lambda / Q_\mathrm{loaded}`$; bias efficiency times the junction fill fraction |
| `NominalModel.physics_power_per_code_w` | heater power slope at code $`c`$, with $`c_\mathrm{fs} = 2^\mathrm{bits} - 1`$. Voltage drive: $`dP/dc = 2 V_\mathrm{fs}^2 c / (c_\mathrm{fs}^2 R_\mathrm{cold})`$. Current drive: $`dP/dc = 2 I_\mathrm{fs}^2 c R_\mathrm{cold} / c_\mathrm{fs}^2`$. Power drive: $`dP/dc = P_\mathrm{fs} / c_\mathrm{fs}`$ |
| `NominalModel.physics_tuning_pm_per_code` | open loop tuning in pm per code $`= (dP/dc) \cdot (\mathrm{pm\ per\ mW})`$, no self-heating relief and no TCR |
| `helper_gain_schedule` | gain multiplier for a quadratic driver law, $`\sigma(u) = \mathrm{clip}(u_\mathrm{ref} / \max(u, 1),\ \sigma_\mathrm{min},\ \sigma_\mathrm{max})`$; $`\sigma = 1`$ for the linear and none laws |
| `helper_monitor_block_mean` | $`y = \tfrac{1}{n} \sum_{m < n} y_m`$ over the $`n`$ samples released since the last step; a ring with no sample keeps its previous $`y`$ |
| `helper_block_inputs` | the same mean plus the update mask: new data and `monitor_valid` and active ring |
| `assembly_pi_gains` | $`k_c = 2 \pi f_c T_i`$ and the ratio $`T / T_i`$. $`f_c`$ is `crossover_hz` (default 2500 Hz); $`T_i`$ is `ti_s`, else the nominal slow thermal time constant, else 13 us |

`helper_schedule_law_code` maps the `schedule` setting to a law: `auto` uses linear for a power driver and quadratic otherwise.

## tracking.py

`_helper_pi_error` converts the monitor error into heater codes:

```math
e = \frac{y - f M}{\lvert s \rvert}\, \sigma(u)
```

The slope magnitude is taken as 1 when the slope is unknown, zero or infinite. A positive error asks for more heater.

`_helper_pi_ring_step` runs one step of one ring. In LOCK it applies a velocity form PI with an optional second integrator $`v`$ (gain `k2`, default 0):

```math
\begin{aligned}
v_k &= v_{k-1} + k_2 e_k \\
\Delta u_k &= k_c \left[ (e_k - e_{k-1}) + \frac{T}{T_i} e_k \right] + v_k \\
u_k &= \mathrm{clip}(u_{k-1} + \Delta u_k,\ u_\mathrm{min},\ u_\mathrm{max})
\end{aligned}
```

Anti-windup: the update starts from the clamped previous output, and $`v`$ is reset to zero when it pushes into the active clamp. On the first LOCK step $`e_{k-1} = e_k`$ and $`v = 0`$, so the handoff does not jump. The output is $`u`$ rounded to a whole code. A step without a new valid sample changes nothing.

The other states of the same function:

| State | Rule |
| --- | --- |
| HOLD | wait `start_delay_s / T` valid steps, then enter the start state |
| CAPTURE | ramp up by `ramp_step_codes`. A resonance is seen when $`y_\mathrm{max} > r_\mathrm{cap}\, y_\mathrm{min} + c_\mathrm{min}`$ (`capture_ratio`, `capture_min_codes`); once $`y < (1 - d_\mathrm{rec})\, y_\mathrm{max}`$ (`recapture_drop`) go to MAP. Reaching $`u_\mathrm{max}`$ is a FAULT and the code returns to the start |
| MAP | step the code down by `map_step_codes` and record $`(u, y)`$. The slope over the last `slope_window` steps is compared with its mean over the first `ref_steps` steps after settling; below `near_ratio` of that mean the step becomes `fine_step_codes` and the peak test is armed. Peak passed when $`y_\mathrm{max} - y > d_\mathrm{pk}\, y_\mathrm{max}`$ (`peak_drop_frac`): set $`M = y_\mathrm{max}`$, fit the slope, go to LOCK. A drop $`y_\mathrm{max} - y > f_\mathrm{fall}\, y_\mathrm{max}`$ (`fall_frac`) means the fold was crossed: go to RETURN. An ADC over-range sets $`M`$ to the ADC full scale |
| DECLIP | the monitor was clipped from the start: ramp up by `ramp_step_codes` until an unclipped $`y < f M`$, then fit the tail |
| RETURN, RECAPTURE | ramp up by `ramp_step_codes` or `recapture_step_codes`. Above the guard code track $`y_\mathrm{max}`$; lock again when $`y_\mathrm{max} > l_\mathrm{rec} M`$ and $`y < (1 - d_\mathrm{rec})\, y_\mathrm{max}`$. Give up at $`u_\mathrm{max}`$ or `recapture_span_codes` above the guard and return to the code at the fall |
| LOCK fall test | with $`h_\mathrm{max}`$ the largest of the last `jump_steps` readings: $`h_\mathrm{max} - y > f_\mathrm{fall} M`$ and $`y < l_\mathrm{fall} M`$ (`fall_level`) starts RECAPTURE with guard $`u + g`$ |

The guard $`g`$ is `guard_frac` times the code span from the MAP start to the peak code, or `guard_codes` when no map was run.

| Function | What it computes |
| --- | --- |
| `_helper_fit_slope` | least squares slope $`s = \sum (u_j - \bar{u})(y_j - \bar{y}) / \sum (u_j - \bar{u})^2`$ over `fit_half_width` points each side of the last record point at or below $`f M`$ before the maximum. Falls back to the chord from the first point to the maximum. When the record starts above the set point, the slope fitted at the start value $`y_0`$ is scaled by $`g(fM) / g(y_0)`$ with $`g(y) = 2 \sqrt{M / y - 1}\ y^2`$ (Lorentzian flank) |
| `_helper_fit_tail` | the same least squares slope over the last $`2K + 1`$ DECLIP points, leaving out readings at or above 0.999 of ADC full scale |

## compiled.py

`_helper_pi_error_compiled`, `_helper_fit_slope_compiled`, `_helper_fit_tail_compiled` and `helper_pi_lock_compiled_step` repeat the equations above on packed arrays. `packing_pi_lock_initial_arrays` builds the parameter and state arrays; the `_IP_*`, `_FP_*`, `_IS_*` and `_FS_*` constants are the slot indices.
