# lqg

The Kalman filter and linear quadratic regulator (together, linear quadratic Gaussian or LQG control) behind `kalman_lqg` and `kalman_lqg_c`, built from the nominal linear ring model in `mrm/control/models.py`. The entry module is [kalman_lqg.py](../kalman_lqg.py); the model predictive controller in [model_predictive](../model_predictive/README.md) reuses this estimator.

## Files

| File | What it does |
| --- | --- |
| [design.py](design.py) | Builds the augmented model per ring and solves for the Kalman gain, the regulator feedforward and the linear quadratic regulator (LQR) gain. |
| [observer.py](observer.py) | `KalmanLQG`: the controller step (measure, correct, command, predict), start-up state and telemetry. |
| [acquisition.py](acquisition.py) | The one-time ramp, peak probe and return to the stable side before the first lock, and the monitor sample unpacking. |
| [compiled.py](compiled.py) | The lock path of the same step on flat arrays (`CompiledLqg`, warm start only) and the packing of the design. |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`T_s`$ | controller period, `spec.helper_period_s` | s |
| $`\mathbf{z}`$ | estimator state: $`n_c`$ thermal and delay line states, then the disturbance $`d`$ and, with `ramp`, its rate $`r`$ | mixed, pm, pm/ms |
| $`\boldsymbol{\Phi}, \mathbf{G}`$ | state transition and heater input vector of the augmented model, `Phi`, `Gz` | |
| $`\mathbf{C}_y`$ | state to monitor deviation, `Cy` | analog-to-digital converter (ADC) codes |
| $`\mathbf{C}_\delta`$ | state to detuning error, `Cd` | pm |
| $`\mathbf{L}`$ | Kalman gain, `Lk` | |
| $`\mathbf{K}_f`$ | combined feedback row, `Kf` | codes |
| $`u_0, y_0`$ | nominal heater code and monitor code at the operating point | codes, ADC codes |
| $`y_\mathrm{zero}, y_\mathrm{pk}`$ | nominal monitor zero level and drop peak | ADC codes |

## design.py

`_assembly_augmented_model` appends the disturbance states to the delayed thermal model $`(\mathbf{P}_c, \mathbf{G}_c)`$. The disturbance $`d`$ is the open loop resonance shift in pm, so the model's temperature input column is divided by the pm per K sensitivity:

```math
\boldsymbol{\Phi} =
\begin{bmatrix}
\mathbf{P}_c & \mathbf{E}_d & 0 \\
0 & 1 & T_s\,[\mathrm{ms}] \\
0 & 0 & 1
\end{bmatrix},
\qquad
\mathbf{G} = \begin{bmatrix} \mathbf{G}_c \\ 0 \\ 0 \end{bmatrix}
```

so $`d_{k+1} = d_k + T_s r_k`$ and $`r_{k+1} = r_k`$. Without `ramp` the last row and column are dropped.

`assembly_lqg_design` solves three problems per ring.

Kalman filter. The process noise is diagonal: $`(q_x / \lvert C_{\delta,i} \rvert)^2`$ on each thermal state (`q_x_pm`), $`q_d^2`$ on $`d`$ (`q_d_pm`) and $`q_r^2`$ on $`r`$ (`q_rate_pm_per_ms`). The measurement variance is $`R = \sigma_y^2 / n_s + \sigma_\mathrm{extra}^2`$, with $`\sigma_y`$ the nominal noise of one monitor sample and $`n_s`$ the samples averaged per step. The prior covariance solves the discrete Riccati equation and gives the steady gain:

```math
\begin{aligned}
\mathbf{P} &= \boldsymbol{\Phi} \mathbf{P} \boldsymbol{\Phi}^\top - \boldsymbol{\Phi} \mathbf{P} \mathbf{C}_y^\top \left(\mathbf{C}_y \mathbf{P} \mathbf{C}_y^\top + R\right)^{-1} \mathbf{C}_y \mathbf{P} \boldsymbol{\Phi}^\top + \mathbf{Q} \\
\mathbf{L} &= \frac{\mathbf{P} \mathbf{C}_y^\top}{\mathbf{C}_y \mathbf{P} \mathbf{C}_y^\top + R}
\end{aligned}
```

Regulator equations (`_solver_regulator_equations`). With $`\mathbf{W}`$ the transition of $`\mathbf{w} = (d, r)`$, $`\mathbf{E}`$ its coupling into the thermal states and $`\mathbf{F}`$ its direct term in the detuning, solve for $`\boldsymbol{\Pi}`$ and $`\boldsymbol{\Gamma}`$:

```math
\begin{aligned}
\boldsymbol{\Pi} \mathbf{W} &= \mathbf{P}_c \boldsymbol{\Pi} + \mathbf{G}_c \boldsymbol{\Gamma} + \mathbf{E} \\
0 &= \mathbf{C}_{\delta,c} \boldsymbol{\Pi} + \mathbf{F}
\end{aligned}
```

A ring where this has no solution (no heater authority) is marked unregulated and gets zero gains.

LQR (`_solver_discrete_lqr_gain`). The weights are $`\mathbf{Q}_c = \mathbf{C}_{\delta,c}^\top \mathbf{C}_{\delta,c} / q_\mathrm{pm}^2 + 10^{-12}\, \mathbf{I}`$ and $`R_u = 1 / r_\mathrm{codes}^2`$ (`q_pm` default 1 pm, `r_codes` default 40 codes):

```math
\begin{aligned}
\mathbf{S} &= \mathbf{P}_c^\top \mathbf{S} \mathbf{P}_c - \mathbf{P}_c^\top \mathbf{S} \mathbf{G}_c \left(R_u + \mathbf{G}_c^\top \mathbf{S} \mathbf{G}_c\right)^{-1} \mathbf{G}_c^\top \mathbf{S} \mathbf{P}_c + \mathbf{Q}_c \\
\mathbf{K} &= \left(R_u + \mathbf{G}_c^\top \mathbf{S} \mathbf{G}_c\right)^{-1} \mathbf{G}_c^\top \mathbf{S} \mathbf{P}_c
\end{aligned}
```

The two pieces are packed into one row, $`\mathbf{K}_f = [\,\mathbf{K},\ -(\boldsymbol{\Gamma} + \mathbf{K} \boldsymbol{\Pi})\,]`$, which is the law $`u - u_0 = \boldsymbol{\Gamma} \mathbf{w} - \mathbf{K}(\mathbf{z}_c - \boldsymbol{\Pi} \mathbf{w})`$.

| Function | What it computes |
| --- | --- |
| `assembly_lqg_design` | also the steady states per unit command and per pm of disturbance, $`\mathbf{z}_u = (\mathbf{I} - \mathbf{P}_c)^{-1} \mathbf{G}_c`$ and $`\mathbf{z}_d = (\mathbf{I} - \mathbf{P}_c)^{-1} \mathbf{E}_d`$ with a 1 in the $`d`$ slot |
| `LqgDesign.helper_target_fraction` | $`(y_0 - y_\mathrm{zero}) / (y_\mathrm{pk} - y_\mathrm{zero})`$ |
| `physics_closed_loop_spectral_radius` | largest eigenvalue magnitude of this controller in closed loop with another linear plant; below 1 is stable |

## observer.py

`KalmanLQG.step` runs once per controller period. For a ring in LOCK with a valid, unclipped sample:

```math
\begin{aligned}
\nu_k &= y_{n,k} - y_0 - \mathbf{C}_y \mathbf{z}_k \\
\mathbf{z}_k &\leftarrow \mathbf{z}_k + \mathbf{L}\, \nu_k \\
u_k &= \mathrm{clip}\left(\mathrm{round}(u_0 - \mathbf{K}_f \mathbf{z}_k),\ u_\mathrm{min},\ u_\mathrm{max}\right) \\
\mathbf{z}_{k+1} &= \boldsymbol{\Phi} \mathbf{z}_k + \mathbf{G}\,(u_k - u_0)
\end{aligned}
```

A missing, invalid or clipped sample skips the first two lines; the command and the prediction still run. The prediction uses the rounded, clamped command, so the filter knows what was applied.

| Function | What it computes |
| --- | --- |
| `_helper_nominal_scale_measurement` | after a peak probe, rescales the reading to the nominal peak: $`y_n = y_\mathrm{zero} + (y - y_\mathrm{zero}) \cdot (y_\mathrm{pk} - y_\mathrm{zero}) / \max(y_\mathrm{pk,meas} - y_\mathrm{zero}, 1)`$; unchanged when no peak was measured |
| `_solver_initial_filter_state` | static start from the first reading: $`d = (y_n - y_0 - g_u\,\Delta u) / g_d`$ with $`g_u = \mathbf{C}_y \mathbf{z}_u`$, $`g_d = \mathbf{C}_y \mathbf{z}_d`$ and $`\Delta u = u - u_0`$; then $`\mathbf{z} = \Delta u\, \mathbf{z}_u + d\, \mathbf{z}_d`$ |
| `_helper_heater_command` | $`u_0 - \mathbf{K}_f \mathbf{z}`$ |
| `_physics_advance_estimate` | $`\boldsymbol{\Phi} \mathbf{z} + \mathbf{G}\,(u - u_0)`$ |
| `physics_hysteresis_codes` | nominal width of the self-heating hysteresis in heater codes: resonance shift at the peak (tuning slope times optical thermal impedance times peak absorbed power) divided by the closed loop detuning change per code |
| `telemetry` | estimated detuning error $`\mathbf{C}_\delta \mathbf{z}`$ in pm; `locked` when its magnitude is below `lock_pm` |

## acquisition.py

`_helper_acquisition_step` moves the heater by fixed steps per controller period, working on the net reading $`y - y_\mathrm{zero}`$.

| State | Rule |
| --- | --- |
| RAMP | cold start only: $`u \leftarrow \min(u + \Delta u_\mathrm{ramp},\ u_0 + m)`$ with `ramp_step` and `ramp_margin_codes` (default 1.5 times the largest nominal hysteresis plus 1000 codes), then PROBE |
| PROBE | lower the code by `probe_step` while the monitor still rises quickly, else by `probe_fine_step`. With $`y_\mathrm{max}`$ the running maximum (above `min_peak_frac` of the nominal peak): a reading below `fold_frac` $`\cdot\, y_\mathrm{max}`$ is a fold; a reading below $`y_\mathrm{max} - \max(5 \sigma_y,\ 2 \cdot 10^{-4}\, y_\mathrm{max})`$ is a passed peak. Either stores the measured peak and enters RELOCK |
| RELOCK | raise the code by `relock_step`. After a fold, readings count only above the fold code plus `relock_guard_codes`, and the resonance is seen after a rise of `jump_frac` of the peak above the running minimum. Hand off to LOCK on the first falling reading at or below the target fraction of the peak |
| FAIL | the probe reached the lowest code or the relock reached the highest code |

`_helper_monitor_measurement` returns the mean or the latest of the released samples and a valid mask that also excludes ADC over-range.

## compiled.py

`helper_lqg_compiled_step` repeats the four LOCK equations above on packed arrays. `_packing_design` and `packing_lqg_initial_arrays` lay out the design per ring ($`n_z^2 + 7 n_z + 5`$ floats).
