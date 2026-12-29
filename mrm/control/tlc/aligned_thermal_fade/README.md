# aligned_thermal_fade

An opt-in version of the tuned thermal lock controller that also handles optical fades (a drop in laser power shared by the rings) and monitor dark current (photodiode current with no light). It builds on the tuned core in [../arm2.py](../arm2.py) and replaces a few of its steps: the block step, the Kalman filter, the supervisor, the capture and the output stage.

## Files

| File | What it does |
| --- | --- |
| [__init__.py](__init__.py) | Registers the `aligned_thermal_fade` core and the `tlc_software_strict_aligned_thermal_fade` controller, stacks the pieces below in order, and adds the scan, capture, dark offset and fade fields to the telemetry. |
| [power_recovery.py](power_recovery.py) | The fade core. Detects a deep fade shared by most rings, predicts the detuning lost with the self-heating, and sweeps each ring's heater to find its line again. |
| [dark_current.py](dark_current.py) | Kalman filter with one extra state per ring for a monitor offset, the tests that admit a new offset, and the hooks that route the lock-in, filter and supervisor through it. |
| [strict_capture.py](strict_capture.py) | Replaces the sweep's capture: rings of the same fade agree on a fade ratio, and each ring probes the red flank before it returns to tracking. |
| [neighbor_hold.py](neighbor_hold.py) | While a ring's dark offset is active, drives its heater from a line fitted to an adjacent ring's command. |
| [moderate_fade.py](moderate_fade.py) | Finds a moderate shared fade at sample resolution and rescales the laser power in the controller's model while the rings keep tracking. |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`y`$ | block-mean monitor level of a ring | FS (fraction of full scale) |
| $`y_0, y_1, y_2`$ | lock-in DC level, own-tone fundamental and second harmonic | FS |
| $`y_{0b}`$ | DC level of the latest 100 us block | FS |
| $`D(\delta)`$ | data-averaged drop lineshape $`L_\mathrm{avg}(\delta;\, \gamma, m)`$ from [../core/](../core/README.md), with $`m = 0`$ for a squelched ring | 1 |
| $`\delta_t`$, $`D_t`$ | setpoint detuning and $`D(\delta_t)`$ | GHz, 1 |
| $`p`$ | monitor DC scale, the level at $`D = 1`$ | FS |
| $`o`$ | dark offset of the monitor | FS |
| $`u`$, $`c`$ | heater power fraction and heater DAC code | 1, codes |
| $`T_s`$, $`T_w`$ | core period and lock-in window | s |
| $`\kappa`$ | thermo-optic tuning | GHz/K |
| $`R_k, \tau_k`$ | resistance and time constant of the fast and slow self-heating paths | K/W, s |
| $`P_\mathrm{laser}`$, $`a_\mathrm{abs}`$ | laser power at the ring and the fraction absorbed at the resonance peak | mW, 1 |

## power_recovery.py

A fade is declared when more than half the rings are tracking or held, have $`u > 0.04`$, and read below `fade_ratio` of their reference for two blocks in a row. Each such ring then sweeps.

| Function | What it computes |
| --- | --- |
| `_helper_block_monitor_level` | mean of the samples with $`0 \le y < 1 - 2^{-b}`$ ($`b`$ ADC bits), NaN when fewer than $`\max(3, S / 2)`$ of the $`S`$ samples qualify |
| `_physics_target_drop_level` | $`D_t = L_\mathrm{avg}(\delta_t;\, \gamma, m)`$ |
| `_helper_heater_code` | unrounded code $`c = c_\mathrm{max} \sqrt{\mathrm{clip}(u, 0, 1)}`$ |
| `_helper_start_sweep` | starting scale $`s_0 = y_\mathrm{ref} / D_t`$, code bounds $`[\max(c - 1500, c_\mathrm{min}),\ \min(c + \text{span}, c_\mathrm{max})]`$, and the filter restarted at its current detuning with variance $`100\,\mathrm{GHz}^2`$ and $`p = s_0`$ |
| `physics_predict_with_absorption` | filter prediction with the detuning change $`\Delta_h + \Delta_\mathrm{extra}`$ |
| `helper_update_after_sweep` | drops the lock-in measurement of a ring for one lock-in window after its capture, and afterwards overwrites $`p`$ with the scale measured at capture |
| `helper_control_block_step` | reference level: the first finite level, then $`y_\mathrm{ref} \leftarrow y_\mathrm{ref} + 0.08\,(y - y_\mathrm{ref})`$ on blocks that are not low. A block is low when $`y`$ is below `fade_ratio` times $`y_\mathrm{ref}`$ and $`y_\mathrm{ref} > 0.08`$. No sweep starts in the first 4 ms |

`_physics_propagate_absorption_detuning` relaxes the two self-heating paths toward the level the faded light supports. With $`h = \mathrm{clip}(y / y_\mathrm{start}, 0, 2)`$ and the absorbed power at the setpoint $`P_\mathrm{abs} = a_\mathrm{abs} \cdot P_\mathrm{laser} \cdot 10^{-3} \cdot D_t`$ in W:

```math
\begin{aligned}
\theta_k &\leftarrow \theta_k + \left(1 - e^{-T_s / \tau_k}\right) \left( \kappa R_k P_\mathrm{abs} (h - 1) - \theta_k \right), \qquad k \in \{\text{fast}, \text{slow}\} \\
\Delta_\mathrm{extra} &= \sum_k \Delta\theta_k + g_0 \left( u - u_\mathrm{start} \right) - g_0 \left( u - u_\mathrm{start} \right)_\mathrm{previous}
\end{aligned}
```

$`\theta_k`$ is the detuning change carried by path $`k`$ (GHz), $`\Delta\theta_k`$ its change this step and $`g_0`$ the open-loop heater gain (GHz per unit $`u`$). The heater term is added only with reacquisition on, because the filter does not apply the heater model to a ring that is not tracking.

`_helper_scan_sweep` moves the heater code once per block through three stages and fails after `search_timeout_s`, returning to the start code.

| Stage | Rule |
| --- | --- |
| up | step up by `scan_step_codes`. The peak is recorded once the code is 300 above the start. Go to map when $`y_\mathrm{peak} \ge 0.30\, y_\mathrm{start}`$ and $`y < 0.975\, y_\mathrm{peak}`$ |
| map | step down by `probe_step_codes`, still recording the peak. Go to return when $`y_\mathrm{peak} \ge 0.50\, y_\mathrm{start}`$, at least 8 steps have passed, the code is 100 below the peak code and $`y < 0.94\, y_\mathrm{peak}`$ |
| return | step up (scan steps below the peak code, probe steps above) toward $`y_\mathrm{target} = D_t\, y_\mathrm{peak} / D(0)`$. Capture when the code is 80 past the peak code and $`0.94\, y_\mathrm{target} \le y \le 1.02\, y_\mathrm{target}`$ |

`_helper_capture_ring` measures the new scale at the peak and rescales the model:

```math
\begin{aligned}
s &= \frac{y_\mathrm{peak}}{D(0)}, \qquad \rho = \mathrm{clip}\!\left( \frac{s}{s_0},\, 0.15,\, 1 \right), \qquad P_\mathrm{laser} \leftarrow \rho\, P_\mathrm{laser} \\
z_\mathrm{hs} &\leftarrow z_\mathrm{hs} \frac{g_\mathrm{hs}^\mathrm{new}}{g_\mathrm{hs}^\mathrm{old}}, \qquad z_x \leftarrow z_x \frac{G_x^\mathrm{new} u}{G_x^\mathrm{old} u}
\end{aligned}
```

The stored heater-detuning history is shifted by the change of the model's heater detuning at the current command. The ring restarts at $`\delta_t`$ with variance $`4\,\mathrm{GHz}^2`$ and $`p = s`$, returns to TRACK, and ignores its lock-in for $`T_w / T_s`$ steps.

## dark_current.py

The offset is detected by comparing the measured DC level with the DC level the tone amplitude implies. A ring with an active offset is corrected by its own four-state filter.

| Function | What it computes |
| --- | --- |
| `_physics_lineshape_harmonic_moments` | moments of $`D(\delta + a\, w(\theta))`$ over 24 dither phases, with $`w = \cos\theta`$ for a sine: $`F_0 = \langle D \rangle`$, $`F_1 = 2 \langle D \cos\theta \rangle`$, $`F_2 = 2 \langle D \cos 2\theta \rangle`$ |
| `solver_predict_ring_states` | base prediction, then the offset covariance follows the drift integration, $`C_{\delta o} \leftarrow C_{\delta o} + T_s C_{r o}`$, and the offset variance grows by $`0.005^2`$ per step when active and $`0.0001^2`$ otherwise, capped at $`0.08^2`$ |
| `_helper_detect_dark_offset` | evidence, activation and release of an offset. The rules are listed below the table |
| `_solver_correct_offset_ring` | four-state unscented update of one ring. The equations are listed below the table |
| `solver_correct_ring_states` | routes the correction. Without lock-in harmonics, or with no active offset after `_helper_detect_dark_offset`, every ring takes the base update. Otherwise the base update runs with the active rings masked out, and each active ring with a valid block DC takes `_solver_correct_offset_ring` |
| `_helper_shared_dc_transition` | a shared edge is a step $`\lvert y_{0b} - y_{0b}^\mathrm{prev} \rvert > \max(0.025,\ 0.04\, y_{0b}^\mathrm{prev})`$ in the same direction on at least $`\max(2, \lceil 2N/3 \rceil)`$ rings. It blocks new offsets for $`\lceil 4 T_w / T_s \rceil`$ steps |
| `_validation_qualify_new_offset` (qualified) | the first harmonic gives the optical scale $`s = y_1 / (c_a F_1)`$, which predicts $`y_2 = s\, c_a^2 F_2`$. A new offset needs $`\lvert y_2 - s\, c_a^2 F_2 \rvert \le \max(6 \cdot 10^{-5},\ 0.04\, \lvert y_1 \rvert)`$ |
| `_validation_qualify_new_offset` (stable) | over the last lock-in window a new offset also needs the block DC to span at most 0.04, $`y_0 \ge y_0^\mathrm{old} + 1.5 \cdot 10^{-4}`$ and $`u \le u^\mathrm{old} + 0.002`$ |
| `helper_correct_with_scale_prior` | the scale stiffening and rate limit of [../arm2.py](../arm2.py), skipped for rings with an active offset |
| `helper_supervise_with_offset` | the supervisor sees $`\max(y_0 - o,\ 0)`$ |

`_helper_detect_dark_offset`. A ring is usable when its lock-in and block are valid, $`0.2\gamma < \delta < \gamma`$, $`F_1 < -5 \cdot 10^{-4}`$, $`y_1 < -5 \cdot 10^{-5}`$ and $`0.03 < y_0 < 0.97`$. The amplitude calibration $`c_a`$ is a running mean of the first 25 usable gains in $`(0.35, 2)`$:

```math
g = \frac{y_1 F_0}{F_1 y_0}, \qquad c_a \leftarrow c_a + \frac{g - c_a}{\max(n, 1)}, \qquad e = y_0 - \frac{y_1 F_0}{F_1 c_a}
```

A step is positive when the calibration is complete, $`e > \max(0.018,\ 0.08\, y_0)`$, $`y_{0b} > 0.9\, y_0`$ and the qualification tests pass. Four positive steps in a row activate the offset. The ring's states go back to their values at the first positive step, and the offset starts at $`o = \mathrm{clip}(y_{0b} - p \cdot \langle D(\delta + w_s) \rangle_s,\ 0,\ 0.9)`$ with standard deviation 0.035, where $`w_s`$ is the known dither wobble at each sample of the block. An active offset is released after one lock-in window with $`o < 0.006`$ and $`e < 0.008`$.

`_solver_correct_offset_ring`. The state is $`x = (\delta, r, p, o)`$ with its $`4 \times 4`$ covariance $`P`$. With $`n = 4`$ and $`\alpha = 0.5`$ the sigma points are the mean and the mean plus and minus each column of the Cholesky factor of $`P`$, with weights $`W^m = (-3, \tfrac{1}{2}, \dots)`$ and $`W^c = (-\tfrac{1}{4}, \tfrac{1}{2}, \dots)`$. The predicted measurements are

```math
\begin{aligned}
\hat{y}_{0b} &= p \cdot \langle D(\delta - \ell_\mathrm{dc} + w_s) \rangle_s + o \\
\hat{y}_1 &= p\, c_a F_1(\delta - \ell_\mathrm{lock}), \qquad \hat{y}_2 = p\, c_a^2 F_2(\delta - \ell_\mathrm{lock})
\end{aligned}
```

where $`\ell`$ are the measurement lags from the core. The harmonics are used only with a valid lock-in. Noise standard deviations are $`\max(\sqrt{r_0}, 10^{-3})`$ for the DC, $`\max(0.10\, \lvert y_1 \rvert,\ 4 \cdot 10^{-5})`$ for $`y_1`$ and $`\max(0.003\, \lvert y_1 \rvert,\ 1.5 \cdot 10^{-5},\ 2.5 \cdot 10^{-5}\, y_0)`$ for $`y_2`$. The update is

```math
\begin{aligned}
S &= \sum_i W^c_i\, dZ_i\, dZ_i^\top + R, \qquad S_{jj} \leftarrow S_{jj} + R_j \max\!\left(0,\ \frac{\nu_j^2}{S_{jj}\, \chi} - 1\right) \\
K &= C S^{-1}, \qquad x \leftarrow x + K \nu, \qquad P^+ = P - K C^\top
\end{aligned}
```

with innovation $`\nu`$, cross covariance $`C = \sum_i W^c_i\, dX_i\, dZ_i^\top`$ and gate $`\chi`$ = `ukf_gate`. Afterwards $`p \ge 0.01`$, $`0 \le o \le 0.95`$ and the offset variance stays in $`[10^{-8}, 0.08^2]`$. The change $`\Delta P`$ of the ring's $`3 \times 3`$ block is carried to the other states through the regression $`A = (P_{\ell\ell} + 10^{-9} I)^{-1} P_{\ell o}`$: $`P_{oo} \leftarrow P_{oo} + A^\top \Delta P\, A`$ and $`P_{\ell o} \leftarrow P_{\ell o} + \Delta P\, A`$.

## strict_capture.py

| Function | What it computes |
| --- | --- |
| `helper_peak_scale_ratio` | fade ratio seen by one ring, $`\rho = y_\mathrm{peak} / (D(0)\, s_0)`$ |
| `helper_corroborate_shared_fade` | shared ratio $`\rho_g`$ of the rings whose sweeps started on the same step. Votes are the ratios in $`[0.15, 1.05]`$ of rings in the return stage without an active dark offset, and at least two are needed. If every such ring has voted and the largest is within 12 % of the smallest, $`\rho_g`$ is the median. Otherwise, after $`2 T_w`$, it is the median of the highest group of two or more votes within $`[0.91\, \rho_\mathrm{top}, \rho_\mathrm{top}]`$ |
| `helper_track_capture_candidate` | aligns the ring to the faded setpoint level, then tests the flank. The steps are listed below the table |

`helper_track_capture_candidate` uses the ring's own ratio unless it differs from $`\rho_g`$ by more than 4.5 %, then

```math
y_\mathrm{target} = \rho\, y_\mathrm{start}, \qquad e = \frac{y}{y_\mathrm{target}} - 1, \qquad c \leftarrow \mathrm{clip}\!\left(c + \mathrm{clip}(640\, e, -80, 80),\ c_\mathrm{lo},\ c_\mathrm{hi}\right)
```

After three blocks in a row with $`\lvert e \rvert \le 0.018`$ and a shared ratio, the ring steps 64 codes hotter for two blocks, records $`y_\mathrm{probe}`$, and returns for two blocks. The relative fall is

```math
f = \frac{\tfrac{1}{2}\left(y_\mathrm{before} + y_\mathrm{after}\right) - y_\mathrm{probe}}{y_\mathrm{target}}
```

The capture is verified when $`f \ge 0.008`$ and $`\lvert e \rvert \le 0.035`$. The sweep peak is then set to $`\rho\, s_0\, D(0)`$ and the capture of `power_recovery.py` runs. A failed probe restarts the alignment. A ring without a candidate, or past the search timeout, follows the original sweep.

## neighbor_hold.py

| Function | What it computes |
| --- | --- |
| `_helper_fit_adjacent_ring_command` | least-squares line through at least 100 past blocks in which every ring tracked, with $`x`$ the neighbour's command and $`y`$ this ring's: $`a = \sum (x - \bar{x})(y - \bar{y}) / \sum (x - \bar{x})^2`$, $`b = \bar{y} - a \bar{x}`$. Both commands must span at least 0.012. A fit is accepted when $`0.25 < a < 5`$ and its rms residual is below 8 % of the span of $`y`$. Of the two neighbours the smaller residual wins |
| `helper_produce_with_guard` | for a ring with an active offset that is at least 0.02 FS or was detected before a HOLD, and that is not sweeping: $`u_i = \mathrm{clip}(b + a\, u_\mathrm{neighbour},\ 0,\ u_\mathrm{high})`$, with $`u_\mathrm{high}`$ the highest command in the fit history, which also becomes the ring's ceiling. If the neighbour is itself dark or not tracking, the ring holds its last command |

The history covers 0.04 s and is filled only while all rings track with no active offset.

## moderate_fade.py

| Function | What it computes |
| --- | --- |
| `ModerateFade.helper_recalibrate_on_shared_fade` | block-ratio test and the model correction. The equations are listed below the table |
| `SampleAlignedFade.helper_recalibrate_on_shared_fade` | finds the fade edge inside the sample stream. Each sample is divided by the mean of the six samples before it. The edge is the first sample where at least $`\lceil 2N/3 \rceil`$ settled rings read between 0.84 and 0.97 and none reads below 0.65. The reference is the mean of up to two spans before the edge, and the faded level is the first span after it, a span being $`\max(6,\ \mathrm{round}(72\,\mathrm{us} \cdot f_\mathrm{pd}))`$ samples. An edge within two samples of the block start uses the block-ratio test directly |

The block-ratio test uses $`\rho = y / y_\mathrm{prev}`$ on rings that track with no active offset, $`u > 0.06`$, $`y_\mathrm{prev} > 0.2`$ and no relock hold. A fade needs $`0.84 < \rho < 0.97`$ on at least $`\lceil 2N/3 \rceil`$ rings and no ring below 0.65. A shared rise $`\rho > 1.055`$ stores its size $`\mathrm{median}(\ln \rho)`$ and blocks corrections for four lock-in windows. A fall whose depth $`\mathrm{median}(-\ln \rho)`$ is within 55 % to 145 % of the stored rise is taken as its reversal and changes nothing.

For the faded rings, the lost absorbed power cools the ring during the half step between the two levels:

```math
\begin{aligned}
P_\mathrm{abs} &= a_\mathrm{abs} \cdot P_\mathrm{laser} \cdot 10^{-3} \cdot D(\delta_\mathrm{old}) \\
\delta_\mathrm{new} &= \delta_\mathrm{old} + \kappa\, P_\mathrm{abs}\, (\rho - 1) \sum_k R_k \left(1 - e^{-T_s / (2 \tau_k)}\right) \\
\rho_\mathrm{eff} &= \rho\, \frac{D(\delta_\mathrm{old})}{D(\delta_\mathrm{new})}, \qquad P_\mathrm{laser} \leftarrow \rho_\mathrm{eff}\, P_\mathrm{laser}
\end{aligned}
```

The correction is rejected if any $`\delta_\mathrm{new} \le 0.1 \gamma`$, if $`\rho_\mathrm{eff}`$ spreads by more than 0.04 across the rings, or if any value lies outside $`[0.60, 0.96]`$. Otherwise the model is rebuilt and its lag states and heater history are rescaled as in the capture above. Each faded ring restarts at $`\delta_\mathrm{new}`$ with variance $`4\,\mathrm{GHz}^2`$ and $`p = y / D(\delta_\mathrm{new})`$, and its lock-in is ignored for one lock-in window. Further corrections wait two lock-in windows.
