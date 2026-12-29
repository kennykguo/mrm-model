# core

The thermal lock controller (TLC) that holds each ring on its laser line by adjusting its heater. It was written for four rings and runs here on the eight-ring transmitter. Every 100 µs in the nominal run, the controller collects a block of monitor readings. It looks for the small tones it added to the heaters, estimates where each ring sits relative to its laser, and plans the next block of heater commands. Look in the [experiment guide](../../../../docs/results/LIGHT-LOSS-RECOVERY.md) to see how this behaves on eight rings.

## Files

The files are numbered `b1` to `b10` in the order a signal passes through them.

| Follow the signal | Code |
| --- | --- |
| Add a small probe to each heater. Clean the incoming monitor samples and measure the response at each probe frequency. | `b1_dither.py`, `b2_conditioner.py`, `b3_lockin.py` |
| Predict thermal motion and correct that estimate from the monitor. | `b4_thermal_model.py`, `b4_ukf.py` |
| Choose a target, decide whether to track or search, and calculate a heater command. | `b5_supervisor.py`, `b6_setpoints.py`, `b7_mpc.py`, `b7_pi.py` |
| Limit the output, record alarms and update the controller's estimates of heater gain and coupling. | `b8_output.py`, `b9_diagnostics.py`, `b10_calibration.py` |
| Follow one complete update. | `controller.py` |
| Shared pieces: the resonance lineshape functions, every plant and controller number, and the ring count and mode codes. | `optics.py`, `params.py`, `common.py` |

## Source and license

The code is a port of the [ECE496 four-ring controller at ae9556b](https://github.com/msilve160/ECE496_project/tree/ae9556b80fbc08bf1bd207d6b6dee69eabeeb0a4/thermal_control). Its Apache 2.0 [license](LICENSE) and file headers are included. The port accepts any ring count, takes device parameters through the controller interface, and gives the functions descriptive names with documented inputs, units and array shapes.

The tests run the port against the original four-ring simulator and check that it gives the same heater, mode and state traces at three operating conditions with two probe shapes. Two more tests compare steady operation and heating with published scores, using the noise settings of that publication. The eight-ring experiments use the current model of the Lightmatter 2026 eight-ring transmitter.

## Symbols

FS means a fraction of full scale.

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`N`$ | rings in the row, one dither tone each | 1 |
| $`u`$ | heater command as a fraction of full-scale heater power | 1 (FS) |
| $`\delta`$ | detuning, resonance minus laser, positive when the ring is heated past its laser | GHz |
| $`\delta_t`$ | setpoint detuning | GHz |
| $`\gamma`$ | half width at half maximum of the drop resonance | GHz |
| $`m`$ | resonance shift of one data level, 0 for a squelched ring | GHz |
| $`r`$ | drift rate of the unmeasured heat | GHz/s |
| $`p`$ | monitor DC scale | FS |
| $`a`$ | amplitude of the dither fundamental in detuning | GHz |
| $`f_j`$, $`\omega_j = 2 \pi f_j`$ | dither tone of heater $`j`$ | Hz, rad/s |
| $`H_{ij}`$ | complex detuning of ring $`i`$ per unit command of tone $`j`$ | GHz |
| $`T_s`$ | control period, 100 us | s |
| $`T_w`$ | lock-in window, 4 ms | s |
| $`y_0, y_1, y_2`$ | lock-in DC level, fundamental and second harmonic | FS |
| $`z_1, z_2, \zeta`$ | $`y_1 / y_0`$, $`y_2 / y_0`$ and $`z_2 / z_1`$ | 1 |

## Equations

Each file is listed in signal order. Only functions that carry math have a row.

### b1_dither.py

Default tones are 2.0, 3.0, 3.5 and 4.5 kHz for a sine. A sampled shape (square, three-level, triangle, five-level sine) uses 100 kHz divided by 26, 22, 16 and 14, so each period is a whole number of output samples.

| Function | What it computes |
| --- | --- |
| `physics_schedule_dither_amplitude` | target $`a_\mathrm{new} = \mathrm{clip}(0.3 + 0.5\, \sigma_\delta,\ a_\mathrm{min},\ a_\mathrm{max})`$ from the filter's detuning standard deviation, approached slowly: $`a \leftarrow a + 0.01\,(a_\mathrm{new} - a)`$. A ring in ACQUIRE or REACQUIRE uses $`a_\mathrm{max}`$. A fixed amplitude replaces all of this |
| `physics_dither_command_amplitude` | peak command $`c_i = a_i / (F_i\, \lvert H_{ii} \rvert\, \theta_i)`$, with $`F_i`$ the fundamental of the unit-peak wave (1 for a sine) and $`\theta_i`$ the dither gain relative to the model. Sampled tables are shaped for $`a_\mathrm{max} / (0.7\, \lvert H_{ii} \rvert\, \theta_i)`$ |
| `physics_dither_command_samples` | $`u_{d,i}(t) = c_i \cos(\omega_i t)`$ for a sine, or $`c_i\, x_i[\mathrm{round}(t \cdot f_\mathrm{out}) \ \mathrm{mod}\  n_i]`$ from the stored one-period pattern $`x_i`$ of $`n_i = \mathrm{round}(f_\mathrm{out} / f_i)`$ samples |

`_physics_dither_pattern_harmonics` builds the pattern and its harmonics for $`k \in \{1, 3, 5, 7, 9\}`$. The target is $`\mathrm{sign}(\cos)`$ for a square, $`1 - 4 \lvert \phi \rvert`$ for a triangle with $`\phi`$ the phase in cycles, $`+1, 0, -1`$ split at $`\cos = \pm 0.5`$ for three levels, and $`\mathrm{round}(2 \cos) / 2`$ for the five-level sine. The edges are slew limited, with two passes over the period:

```math
\begin{aligned}
x_m &= x_{m-1} + \mathrm{clip}\!\left(\mathrm{tgt}_m - x_{m-1},\ -\tfrac{s}{c},\ \tfrac{s}{c}\right), \qquad s = \frac{0.35 \cdot 0.10}{10^{-3}\, f_\mathrm{out}} \\
b_k &= \frac{2}{n} \sum_{m=0}^{n-1} x_m\, e^{-j 2 \pi k m / n} \cdot \frac{\sin(\pi k / n)}{\pi k / n} \\
\phi_1 &= \arg b_1, \qquad b_k \leftarrow b_k\, e^{-j k \phi_1}, \qquad F = \lvert b_1 \rvert
\end{aligned}
```

$`s`$ is the dither's share of the slew limit per output sample (FS) and $`c`$ the peak command. The last factor of $`b_k`$ is the zero-order hold of each sample. A table is rebuilt only when $`c`$ changes by 10 % or more.

### b2_conditioner.py

The filter is a linear-phase low-pass finite impulse response (FIR) filter from `scipy.signal.firwin` with `fir_taps` taps (31) and corner `fir_cutoff` (150 kHz) at the monitor sample rate $`f_\mathrm{pd}`$.

| Function | What it computes |
| --- | --- |
| `__init__` | filter delay $`(n_\mathrm{taps} - 1) / (2 f_\mathrm{pd})`$, white-noise gain $`\sqrt{\sum_k h_k^2}`$, and one LSB $`= 1/4096`$ |
| `physics_condition_monitor_samples` | fills missing samples with the last valid one, filters $`y = h * x`$ (the state starts settled at the first sample) and keeps every `decim`-th output. A ring is invalid if a sample is missing, more than 1 % of samples are saturated ($`x \ge 1 - 2\,\mathrm{LSB}`$ or $`x \le 1\,\mathrm{LSB}`$), or it is stuck ($`\mathrm{std}(x) < 0.5\,\mathrm{LSB}`$). Wideband noise comes from the second difference, $`\sigma = \mathrm{std}(x_{k+2} - 2 x_{k+1} + x_k) / \sqrt{6}`$, averaged as $`\sigma_\mathrm{run} \leftarrow 0.7\, \sigma_\mathrm{run} + 0.3\, \sigma`$ for valid rings |

### b3_lockin.py

`physics_demodulate_lockin_tones` works on the last $`T_w`$ of conditioned samples $`x_n`$ at times $`t_n`$, already corrected for the FIR delay. The window $`w_n`$ is a Hann window without its zero end points, scaled to sum to 1, and $`\tau_\mathrm{out}`$ is the delay of the applied dither.

```math
\begin{aligned}
y_{0,i} &= \sum_n w_n x_{n,i} \\
I_{ij} &= 2 \sum_n w_n x_{n,i} \cos\!\big(\omega_j (t_n - \tau_\mathrm{out})\big), \qquad Q_{ij} = 2 \sum_n w_n x_{n,i} \sin\!\big(\omega_j (t_n - \tau_\mathrm{out})\big) \\
Y_{1,ij} &= I_{ij} \cos\varphi_{ij} - Q_{ij} \sin\varphi_{ij}, \qquad \varphi_{ij} = \arg H_{ij} \\
y_{1,i} &= Y_{1,ii}, \qquad y_{2,i} = I^{(2)}_{ii} \cos 2\varphi_{ii} - Q^{(2)}_{ii} \sin 2\varphi_{ii}
\end{aligned}
```

$`I^{(2)}`$ and $`Q^{(2)}`$ use $`2 \omega_j`$. A ring's outputs are valid when no block in the window was flagged, at least 1.5 windows of samples have arrived and $`y_0 > 0.01`$. The own-tone phasor $`I_{ii} - j Q_{ii}`$ is kept for the phase calibration in `controller.py`.

### b4_thermal_model.py

| Function | What it computes |
| --- | --- |
| `__init__` | per-step decay of each lag, $`a_\mathrm{hs} = e^{-T_s / \tau_\mathrm{hs}}`$ and $`a_x = e^{-T_s / \tau_x}`$ |
| `physics_settle_thermal_lags` | steady state for a constant command: $`z_\mathrm{hs} = g_\mathrm{hs} u`$, $`z_x = G_x u`$ |
| `physics_advance_thermal_model` | one step with the block-mean command $`\bar{u}`$: $`z_\mathrm{hs} \leftarrow a_\mathrm{hs} z_\mathrm{hs} + (1 - a_\mathrm{hs})\, g_\mathrm{hs} \bar{u}`$ and $`z_x \leftarrow a_x z_x + (1 - a_x)\, G_x \bar{u}`$, then the detuning below with the end-of-step command |
| `physics_heater_detuning` | $`h = g_f u_\mathrm{end} + z_\mathrm{hs} + z_x`$. The fast path is treated as instantaneous |

$`g_f`$ and $`g_\mathrm{hs}`$ are the fast and heat-sink self gains (GHz per unit $`u`$) and $`G_x`$ the crosstalk gain matrix, all from `b10_calibration.py`.

### b4_ukf.py

An unscented Kalman filter (UKF). The state is $`x = [\delta, r, p]`$ for all rings, $`n = 3N`$ entries. The initial covariance is diagonal with $`25\,\mathrm{GHz}^2`$, $`10^4\,(\mathrm{GHz/s})^2`$ and $`(0.03\, p_0)^2`$.

| Function | What it computes |
| --- | --- |
| `__init__` | weights with $`\alpha = 0.5`$, $`\beta = 2`$, $`\kappa = 0`$: $`\lambda = \alpha^2 (n + \kappa) - n`$, $`c = n + \lambda`$, $`W^m_0 = \lambda / c`$, $`W^c_0 = \lambda / c + 1 - \alpha^2 + \beta`$, and $`W^m_i = W^c_i = 1 / (2c)`$ for the other $`2n`$ points. Drift-rate noise $`Q_r = q_c^2\, \mathbf{1}\mathbf{1}^\top / N + q_g^2\, (g_1 g_1^\top + g_2 g_2^\top) + q_l^2 I`$, with $`g_1`$ the unit linear gradient across the row and $`g_2`$ the unit zero-mean quadratic one |
| `solver_predict_ring_states` | $`\delta \leftarrow \delta + T_s r + \Delta h`$, with $`r`$ and $`p`$ held, and $`P \leftarrow F P F^\top + Q`$, symmetrized. $`Q`$ has blocks $`q_\delta^2 I`$, $`Q_r`$ scaled entrywise by $`\sqrt{q_{m,i}\, q_{m,j}}`$, and $`\mathrm{diag}((q_p\, p)^2)`$ |
| `_helper_sigma_points` | lower Cholesky factor $`S S^\top = c P`$. The points are $`x`$, then $`x + S_i`$ and $`x - S_i`$ for each column $`S_i`$. If the factorization fails, the eigenvalues of $`P`$ are raised to at least $`10^{-9}`$ and $`10^{-9} I`$ is added |
| `solver_correct_ring_states` | measurement update with gating and noise adaptation (NIS below is the normalized innovation squared). The equations are listed below the table |
| `helper_reset_ring_estimate` | restarts one ring: clears its covariance rows and columns, sets the detuning variance (default $`9\,\mathrm{GHz}^2`$), the rate to 0 with variance $`10^4`$, and a supplied scale with variance $`(0.03\, p)^2`$ |
| `helper_detuning_standard_deviation` | $`\sigma_{\delta,i} = \sqrt{\max(P_{ii}, 0)}`$ |

`solver_correct_ring_states` uses two measurements per ring, each evaluated at every sigma point through the lineshape functions in `optics.py`. The lock-in ratio is predicted at the window centre and the block DC level at the block centre:

```math
\begin{aligned}
\hat{\zeta}_i &= \frac{z_2}{z_1}\big(\delta_i - \ell_{\mathrm{lock},i};\ a_i, \gamma_i, m\big) \\
\hat{y}_{0b,i} &= p_i \cdot \big\langle L_\mathrm{avg}(\delta_i - \ell_{\mathrm{dc},i} + w_{s,i};\ \gamma_i, m) \big\rangle_s
\end{aligned}
```

$`\ell`$ are the estimated detuning changes since those centres and $`w_{s,i}`$ the known dither wobble at each sample of the block. With the sigma points $`X_k`$, their predictions $`Z_k`$, measurements $`z`$ and noise variances $`R_j`$:

```math
\begin{aligned}
\hat{z} &= \sum_k W^m_k Z_k, \qquad \mathrm{NIS}_j = \frac{(z_j - \hat{z}_j)^2}{\sum_k W^c_k (Z_{k,j} - \hat{z}_j)^2 + R_j} \\
R_j &\leftarrow R_j \max\!\left(1,\ \frac{\mathrm{NIS}_j}{\chi}\right) \\
P_{zz} &= \sum_k W^c_k (Z_k - \hat{z})(Z_k - \hat{z})^\top + \mathrm{diag}(R), \qquad P_{xz} = \sum_k W^c_k (X_k - x)(Z_k - \hat{z})^\top \\
K &= P_{xz} P_{zz}^{-1}, \qquad x \leftarrow x + K (z - \hat{z}) \\
P &\leftarrow P - K P_{xz}^\top - P_{xz} K^\top + K P_{zz} K^\top
\end{aligned}
```

$`\chi`$ is `ukf_gate`. A measurement beyond the gate also has its gain to the other rings' states set to zero, and each ring counts its consecutive gated DC samples. The drift-rate noise multiplier $`q_m`$ follows the smoothed DC innovation:

```math
\begin{aligned}
n_\mathrm{dc} &\leftarrow 0.7\, n_\mathrm{dc} + 0.3 \min(\mathrm{NIS}_\mathrm{dc},\ 4 \chi), \qquad n_\mathrm{lock} \leftarrow 0.9\, n_\mathrm{lock} + 0.1 \min(\mathrm{NIS}_\mathrm{lock},\ 50) \\
q^\ast &= \mathrm{clip}\!\left(\tfrac{n_\mathrm{dc}}{3},\ 1,\ q_\mathrm{adapt}\right), \qquad q_m \leftarrow \begin{cases} q^\ast & q^\ast > q_m \\ 0.98\, q_m + 0.02\, q^\ast & \text{otherwise} \end{cases}
\end{aligned}
```

### b5_supervisor.py

Each ring is in one of INIT, ACQUIRE, TRACK, HOLD, REACQUIRE or FAULT. `_helper_supervise` applies these rules once per step.

| From | Rule |
| --- | --- |
| TRACK, ACQUIRE, REACQUIRE | to HOLD when the lock-in window is not valid and the conditioner flagged this block. The estimate restarts at its value with variance $`4\,\mathrm{GHz}^2`$ |
| HOLD | after three valid steps in a row: back to TRACK (variance $`9\,\mathrm{GHz}^2`$) if it was tracking, otherwise a fresh ACQUIRE |
| ACQUIRE, REACQUIRE | the slope per GHz of dither, $`z_n = z_1 / a`$, is filtered as $`z_f \leftarrow 0.6\, z_f + 0.4\, z_n`$. To TRACK when $`z_f \le 0.85 \cdot \rho_t \cdot z_\mathrm{peak}`$, with $`\rho_t`$ the tabulated ratio at the setpoint and $`z_\mathrm{peak}`$ the modelled peak slope. To FAULT when the command sits on the channel guard after more than 20 slope samples |
| TRACK | a step is bad when $`\lvert \hat{\delta} - \delta_t \rvert`$ exceeds `lol_err`, or $`z_1 > 0.25\, a / \gamma`$ (wrong flank), or more than 20 DC samples in a row were gated. To REACQUIRE when bad steps last `lol_time`. The estimate restarts at $`\delta_t`$ with variance $`100\,\mathrm{GHz}^2`$ |

On lock, the detuning is read from the tabulated ratio on $`0 < \delta < 2\gamma`$ at $`-z_f / z_\mathrm{peak}`$, plus the lock-in lag $`\rho_a \cdot 10^3 \cdot 0.5\, T_w`$ with $`\rho_a`$ = `acquire_rate` in GHz/ms, and the scale starts at $`p = y_0 / \max(L_\mathrm{avg}(\hat{\delta}),\ 0.05)`$.

| Function | What it computes |
| --- | --- |
| `_helper_planned_command` | command of a ring that is not tracking. ACQUIRE ramps by $`\rho_a \cdot 10^3\, T_s / g_0`$ per step up to the channel guard, with $`\rho_a`$ = `acquire_rate` in GHz/ms and $`g_0`$ the open-loop gain. REACQUIRE first backs off by 0.9 of `slew_per_step` per step down to $`u_\mathrm{floor} = \max(u - \Delta_\mathrm{back} / g_0,\ 0)`$, with $`\Delta_\mathrm{back}`$ = `reacquire_backoff`, then ramps the same way at `reacquire_rate`. HOLD and INIT keep the last command |
| `_helper_update_squelch` | squelch from the conditioner's block noise against the noise floor $`\sigma_\mathrm{floor}`$: on after two blocks below $`1.25\, \sigma_\mathrm{floor}`$, off after two blocks above $`2\, \sigma_\mathrm{floor}`$, and only for tracking rings |
| `_helper_limit_flags` | a tracking ring is blocked when $`u \le 10^{-4}`$ with error above 2 GHz, or $`u \ge u_\mathrm{guard} - 10^{-4}`$ with error below $`-2`$ GHz. The flag rises after `limit_flag_time` |

`_helper_enter_fault` switches the whole controller to the PI of `b7_pi.py`, loading its integrator with the current command.

### b6_setpoints.py

| Function | What it computes |
| --- | --- |
| `__init__` | the setpoint rule, written with the extinction ratio (ER) and optical modulation amplitude (OMA) of `optics.py`. The base $`\delta_b`$ is the inflection of the data-averaged lineshape on the long-wavelength side. Candidate shifts $`s`$ are 81 points from minus to plus `oma_shift_max`. A shift is allowed when $`\min_{e \in \{-w, 0, w\}} \mathrm{ER}(\delta_b + s + e) \ge \mathrm{ER}_\mathrm{min}`$, with $`w`$ = `er_check_window` and $`\mathrm{ER}_\mathrm{min}`$ = `er_min_db`. For each of 200 common OMA levels, every ring takes its allowed shift whose OMA is nearest the level, and the level with the lowest cost $`\max_i \mathrm{OMA}_i - \min_i \mathrm{OMA}_i + 0.02 \sum_i \lvert s_i \rvert`$ wins. Then $`\delta_t = \delta_b + s`$ |

### b7_mpc.py

Model predictive control (MPC): the heater commands come from minimizing a cost over a short horizon. The decision vector $`U`$ stacks the commands $`u_1, \dots, u_H`$ of all rings over the horizon $`H`$ (20 steps).

| Function | What it computes |
| --- | --- |
| `assembly_prediction_matrices` | $`G`$, the detuning at step $`j`$ per unit command at step $`i \le j`$: $`G_{ji} = [i = j]\, \mathrm{diag}(g_f) + a_\mathrm{hs}^{\,j-i} (1 - a_\mathrm{hs})\, \mathrm{diag}(g_\mathrm{hs}) + a_x^{\,j-i} (1 - a_x)\, G_x`$. Also the difference matrix $`D`$ with $`(D U)_j = u_j - u_{j-1}`$ |
| `solver_heater_commands` | minimizes the cost below within the bounds and returns $`u_1`$ and the predicted detuning $`c + G U`$ |

The prediction with no new command is the present disturbance plus the decaying lag states and the extrapolated drift, with $`\rho`$ = `rate_decay`:

```math
c_j = \hat{\delta} - h_\mathrm{now} + a_\mathrm{hs}^{\,j} z_\mathrm{hs} + a_x^{\,j} z_x + T_s\, \hat{r} \sum_{l=1}^{j} \rho^{\,l}
```

The cost has a tracking term for tracking rings only ($`q_i`$ is `q_weight` or 0), an effort term, a move term and a penalty on moves beyond the slew limit $`d`$ = `slew_per_step`:

```math
J(U) = \sum_{j=1}^{H} \Big[ \sum_i q_i \big( c_{j,i} + (G U)_{j,i} - \delta_{t,i} \big)^2 + r \lVert u_j \rVert^2 + s \lVert u_j - u_{j-1} \rVert^2 + \sigma \big\lVert \max(\lvert u_j - u_{j-1} \rvert - d,\ 0) \big\rVert^2 \Big]
```

with $`u_0`$ the last applied command. It is solved by a fixed number (`fgm_iters`) of projected fast gradient steps from the previous plan shifted by one step. With $`M = G^\top Q G + r I + s D^\top D`$:

```math
\begin{aligned}
L &= 2 \left( \lambda_\mathrm{max}(M) + 4 \sigma \right), \qquad \mu = 2 \lambda_\mathrm{min}(M_\mathrm{free}), \qquad \beta = \frac{\sqrt{L} - \sqrt{\mu}}{\sqrt{L} + \sqrt{\mu}} \\
y_k &= \mathrm{clip}\!\left( z_k - \tfrac{1}{L} \nabla J(z_k),\ u_\mathrm{lo},\ u_\mathrm{hi} \right), \qquad z_{k+1} = y_k + \beta\, (y_k - y_{k-1})
\end{aligned}
```

$`M_\mathrm{free}`$ keeps the rows and columns of tracking rings. A ring that is not tracking has $`u_\mathrm{lo} = u_\mathrm{hi}`$ equal to the supervisor's planned command.

### b7_pi.py

The proportional-integral (PI) fallback controller.

| Function | What it computes |
| --- | --- |
| `helper_pi_step` | the PI law on the detuning error $`e`$ (GHz), with `pi_kp` and `pi_ki` divided by the ring's gain $`g`$ (GHz per unit $`u`$) to give $`k_p`$ and $`k_i`$. Output $`u = \mathrm{clip}(I - k_p e,\ 0,\ u_\mathrm{hi})`$. Integrator $`I \leftarrow I - T_s k_i e + (u - (I - k_p e))\, T_s / T_t`$, the last term being back-calculation anti-windup with $`T_t`$ = `pi_tt`. An invalid ring keeps its output and integrator |
| `helper_reset_integrator` | sets $`I = u`$ to the applied command for a bumpless transfer |

The error comes from the lock-in slope in `controller.py`: $`e = (z_1 / a - z_{1,t}) / z_1'`$.

### b8_output.py

| Function | What it computes |
| --- | --- |
| `helper_produce_output_samples` | output limiting over the $`K`$ output samples of a step. The command is clamped, $`u_c = \mathrm{clip}(u,\ 0,\ u_\mathrm{guard})`$, and ramped linearly, $`b_k = u_\mathrm{prev} + \tfrac{k}{K} (u_c - u_\mathrm{prev})`$ for $`k = 1 \dots K`$. The dither is added, each sample is clamped to $`[0, 1]`$, and its move from the previous output is limited to $`\pm 0.10 / (10^{-3} f_\mathrm{out})`$, which is 10 % of full scale per ms. It returns the samples, and the applied command without dither at the last sample and averaged over the step |

### b9_diagnostics.py

No math. It keeps a rolling status history and stores a copy of it with each alarm.

### b10_calibration.py

$`\eta_j`$ is the learned heater efficiency of ring $`j`$ and $`c_x`$ the learned coupling scale, both starting at 1. $`C_{ij}`$ is the nominal coupling matrix and $`P_\mathrm{max}`$ the full-scale heater power.

| Function | What it computes |
| --- | --- |
| `physics_self_heating_factor` | closed-loop factor of optical self-heating, $`S(\delta, \omega) = 1 / (1 - K\, L'(\delta)\, F(\omega))`$. $`L'`$ is a central difference of $`L_\mathrm{avg}`$ with step $`10^{-3}`$ GHz, $`K = \kappa\, a_\mathrm{abs}\, P_\mathrm{laser}\, 10^{-3}\, (R_\mathrm{shf} + R_\mathrm{shs})`$, and $`F = w_f / (1 + j \omega \tau_\mathrm{shf}) + (1 - w_f) / (1 + j \omega \tau_\mathrm{shs})`$ with $`w_f = R_\mathrm{shf} / (R_\mathrm{shf} + R_\mathrm{shs})`$ |
| `physics_thermal_model_gains` | with $`S_i = \mathrm{Re}\, S(\delta_{t,i}, 0)`$: $`g_{f,i} = \kappa P_\mathrm{max} \eta_i R_\mathrm{hf} S_i`$, $`g_{\mathrm{hs},i} = \kappa P_\mathrm{max} \eta_i R_\mathrm{hs} S_i`$, $`G_{x,ij} = \kappa P_\mathrm{max} (R_\mathrm{hf} + R_\mathrm{hs})\, c_x C_{ij}\, \eta_j S_i`$ |
| `physics_open_loop_dc_gain` | $`g_0 = \kappa P_\mathrm{max} (R_\mathrm{hf} + R_\mathrm{hs})\, \eta`$, the DC gain far from resonance |
| `physics_dither_response` | the tone response, listed below the table |
| `solver_refine_heater_efficiency` | scalar recursive least squares with forgetting $`\lambda`$ on the target $`\eta_i \theta_i`$: $`P \leftarrow P / \lambda`$, $`k = P / (P + 1)`$, $`\hat{\eta} \leftarrow \hat{\eta} + k\, (\eta_i \theta_i - \hat{\eta})`$, $`P \leftarrow (1 - k) P`$ |
| `solver_accumulate_coupling_scale` | weighted sums for the fit $`y \approx c\, \phi`$: $`n \leftarrow \lambda n + \sum \phi y`$, $`d \leftarrow \lambda d + \sum \phi^2`$ |
| `helper_apply_learned_calibration` | $`\eta`$ becomes $`\hat{\eta}`$ clipped to `eff_bounds`, and $`c_x`$ becomes $`c_x\, n / d`$ clipped to `coupling_bounds`. The model counts as changed when an efficiency moves by more than 0.005 or the coupling by more than 0.01, and in the second case $`n`$ is rescaled by old over new $`c_x`$ |

`physics_dither_response`, with $`\tau_d`$ the output delay:

```math
\begin{aligned}
H_{jj} &= \kappa P_\mathrm{max} \eta_j \left( \frac{R_\mathrm{hf}}{1 + j \omega_j \tau_\mathrm{hf}} + \frac{R_\mathrm{hs}}{1 + j \omega_j \tau_\mathrm{hs}} \right) S(\delta_{t,j}, \omega_j)\, e^{-j \omega_j \tau_d} \\
H_{ij} &= \frac{\kappa P_\mathrm{max} (R_\mathrm{hf} + R_\mathrm{hs})\, c_x C_{ij}\, \eta_j}{1 + j \omega_j \tau_x}\, S(\delta_{t,i}, \omega_j)\, e^{-j \omega_j \tau_d}, \qquad i \ne j
\end{aligned}
```

### optics.py

| Function | What it computes |
| --- | --- |
| `physics_lorentzian_drop` | $`L(\delta) = 1 / (1 + (\delta / \gamma)^2)`$ |
| `physics_data_averaged_drop` | $`L_\mathrm{avg}(\delta) = \rho_1 L(\delta + m) + (1 - \rho_1) L(\delta - m)`$, with $`\rho_1`$ the fraction of ones (0.5) |
| `physics_lockin_ratios` | ideal lock-in outputs for a wobble $`\delta + a\, g(\theta)`$, by a mean over 24 phases $`\theta_q = 2 \pi (q + \tfrac{1}{2}) / 24`$: $`y_0 = \langle L_\mathrm{avg} \rangle`$, $`y_1 = 2 \langle L_\mathrm{avg} \cos\theta \rangle`$, $`y_2 = 2 \langle L_\mathrm{avg} \cos 2\theta \rangle`$, returned as $`z_1 = y_1 / y_0`$ and $`z_2 = y_2 / y_0`$. $`g = \cos\theta`$ for a sine, otherwise the supplied shape |
| `physics_through_levels` | through-port levels $`1 - D\, L(\delta + m)`$ and $`1 - D\, L(\delta - m)`$ with dip depth $`D`$, returned as the larger $`T_\mathrm{hi}`$ and the smaller $`T_\mathrm{lo}`$ |
| `physics_extinction_ratio_db` | $`\mathrm{ER} = 10 \log_{10}(T_\mathrm{hi} / T_\mathrm{lo})`$ |
| `physics_oma_dbm` | $`\mathrm{OMA} = 10 \log_{10}(P\, (T_\mathrm{hi} - T_\mathrm{lo}))`$ with $`P`$ in mW |
| `solver_drop_inflection` | the detuning where the second derivative of $`L_\mathrm{avg}`$ changes sign, on a grid of 20000 points from $`0.05 \gamma`$ to $`3 \gamma`$ on the chosen side, with the first sign change interpolated linearly |

### controller.py

| Function | What it computes |
| --- | --- |
| `_assembly_controller_model` | rebuilds the model from the calibration. PI gain $`g = g_0 \cdot \mathrm{Re}\, S(\delta_t, 0)`$. Slope target per GHz of dither $`z_{1,t} = z_1(\delta_t) / a`$ and its slope $`z_1' = (z_1(\delta_t + 0.05) - z_1(\delta_t - 0.05)) / (2 \cdot 0.05\, a)`$, at $`a`$ = `dither_nominal`. For a sampled shape the own responses get the ramp phase, $`H_{ii} \leftarrow H_{ii}\, e^{j \phi_{1,i}}`$ |
| `_physics_dither_wobble_shape` | unit-fundamental wobble of a sampled dither: $`g(\theta) = \mathrm{Re} \sum_k c_k e^{j k \theta}`$ with $`c_k = b_k H^{(k)}_{ii}\, e^{-j k \arg(b_1 H_{ii})} / \lvert b_1 H_{ii} \rvert`$, where $`H^{(k)}`$ is the response at $`k f`$ and carries $`k`$ times the learned phase correction |
| `_assembly_acquisition_tables` | $`z_1(\delta)`$ at $`a_\mathrm{max}`$ on 4201 points from $`-150`$ to 60 GHz, divided by its maximum. Also $`z_\mathrm{peak} = \max z_1 / a_\mathrm{max}`$ and the ratio $`\rho_t`$ at the setpoint |
| `_physics_bound_channel_guard_command` | highest command that keeps the ring within `channel_guard` ($`\Delta_g`$) above its setpoint. Tracking: $`\mathrm{clip}(u + (\delta_t + \Delta_g - \hat{\delta}) / (g_f + g_\mathrm{hs}),\ 0,\ 1)`$. Acquiring: $`\mathrm{clip}((\delta_t + \Delta_g - \delta_\mathrm{unheated}) / g_0,\ 0,\ 1)`$. Otherwise 1 |
| `helper_control_block_step` | one full update. The quantities it computes itself are listed below the table |
| `BaselinePI.helper_control_block_step` | lock-in and PI only, with $`e = (z_1 / a_\mathrm{nom} - z_{1,t}) / z_1'`$, a fixed dither amplitude and a ceiling of 1 |

`helper_control_block_step` runs the blocks in order and adds the following.

Phase calibration of each tracking ring's own tone. The unit phasor is averaged, and once the average is longer than 0.5 the model phase follows it:

```math
q \leftarrow 0.98\, q + 0.02\, \frac{v}{\lvert v \rvert}, \quad v = (I_{ii} - j Q_{ii})\, \mathrm{sign}(z_{1,t}), \qquad H_{ii} \leftarrow H_{ii}\, e^{j (\arg q - \arg H_{ii})}
```

Measurements and their noise for the filter. $`\sigma_f`$ is the conditioner's running noise times the FIR noise gain, $`n_w`$ the samples in the lock-in window and $`n_b`$ those in the block:

```math
\begin{aligned}
z_1 &= \frac{y_1}{\max(y_0, 10^{-6})}, \qquad z_2 = \frac{y_2}{\max(y_0, 10^{-6})}, \qquad \zeta = \frac{z_2}{z_1} \\
r_\mathrm{lock} &= \left( \frac{1.5\, \sigma_f \sqrt{2 / n_w}}{\max(y_0, 10^{-3})} \right)^2 \\
R_\zeta &= \left( \frac{r_\mathrm{lock}}{z_1^2} (1 + \zeta^2) + (0.05\, \zeta)^2 + (3 \cdot 10^{-4})^2 \right) \big(1 + 4 (q_m - 1)\big)\, \frac{n_w}{n_b} \\
R_0 &= 2 \left( \frac{\sigma_f}{\sqrt{n_b}} \right)^2 + (1.5 \cdot 10^{-3}\, y_{0b})^2
\end{aligned}
```

The ratio is used only for a tracking ring with a valid window and $`\lvert z_1 \rvert > 0.4\, \lvert z_{1,t} \rvert\, \bar{a}`$, where $`\bar{a}`$ is the dither amplitude averaged over the window. The block DC level $`y_{0b}`$ is used for a tracking ring whose block is valid. The known wobble of ring $`i`$ in the block sums every tone and harmonic, $`w_i(t) = \mathrm{Re} \sum_j \sum_k e^{j k \omega_j (t - \tau_\mathrm{out})} H^{(k)}_{ij}\, b_{k,j}\, c_j`$.

Prediction input and lags. The heater change is $`\Delta h = h_\mathrm{now} - h_\mathrm{prev}`$ from the thermal model, applied to tracking and held rings. With $`\delta^-`$ the predicted detuning: $`\ell_\mathrm{lock} = \delta^- - \mathrm{mean}(\text{estimates over the last window})`$ and $`\ell_\mathrm{dc} = \tfrac{1}{2} (\delta^- - \hat{\delta}_\mathrm{last})`$. After the update the drift rate is clipped to plus or minus `rate_max`, a squelched ring keeps its scale $`p`$, and a ring that is not tracking keeps $`\delta^-`$ and takes the mean drift rate of the tracking rings.

Calibration inputs. The dither gain is $`\theta = z_1 / z_1^\mathrm{model}`$ at the estimate, averaged as $`\bar{\theta} \leftarrow 0.995\, \bar{\theta} + 0.005\, \theta`$ and passed to the efficiency update clipped to $`[0.5, 1.6]`$. It is accepted only when the ratio test above passes, $`\sigma_\delta < 1`$ GHz, $`q_m < 2`$ and the ring is not squelched. When every ring tracks with a valid window, none is squelched and $`q_m < 2`$, the coupling fit takes for each nearest-neighbour pair $`y = Y_{1,ij}`$ and

```math
\phi = y_{1,i}\, \frac{\lvert H_{ij} \rvert\, c_j}{\lvert H_{ii} \rvert\, c_i} \cdot \frac{\bar{\theta}_j}{\max(\bar{\theta}_i, 0.5)}
```

Every 500 steps the learned values are applied. If the model changed, its lag states are rescaled by the gain ratios so the heater detuning stays continuous.

### params.py

Holds every plant and controller number with its unit. The default sine tones are 2.0, 3.0, 3.5 and 4.5 kHz, and `SQUARE_TONES` are $`100\,\mathrm{kHz} / (26, 22, 16, 14)`$, which `__post_init__` selects for a sampled shape when the tones were left at their default. `validation_ring_count` checks that every per-ring tuple has $`N`$ entries.

| Function | What it computes |
| --- | --- |
| `physics_noise_sigma_fs` | rms monitor noise per sample at level $`y`$, as a fraction of full scale: $`\sigma = k \sqrt{\sigma_a^2 + 4 k_B T B / (R_f I_\mathrm{fs}^2) + 2 q_e B \max(y, 0) / I_\mathrm{fs}}`$, with bandwidth $`B = f_\mathrm{pd} / 2`$, full-scale photocurrent $`I_\mathrm{fs}`$, amplifier and ADC noise $`\sigma_a`$, feedback resistor $`R_f`$ and the scale $`k`$ = `pd_noise_scale`. The Johnson and shot terms can be switched off |
| `physics_noise_floor_fs` | $`\sigma`$ at $`y = 0.4`$, the squelch floor |
| `assembly_coupling_matrix` | $`C_{ij} = c_{\lvert i - j \rvert}`$ for neighbours within the listed distances, 0 on the diagonal and elsewhere |

### common.py

No math. It defines the ring count `N` and the `Mode` codes INIT 0, ACQUIRE 1, TRACK 2, HOLD 3, REACQUIRE 4, FAULT 5.
