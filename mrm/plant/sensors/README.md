# sensors

Everything the controller can read from the plant: the monitor photodiode and its ADC, the on-die temperature sensors, and the heater voltage and current readback. Each chain turns a physical quantity into integer codes, with noise, converter error, a sample clock and a delivery delay.

## where to find things

| file | what it does |
| --- | --- |
| [constants.py](constants.py) | column indices of the packed parameter and state arrays, fault and sample flag bits, random-stream slots, published hardware examples |
| [settings.py](settings.py) | broadcasts settings to per-world and per-ring arrays, builds random-stream keys, integrator full scale, per-converter INL bow draw |
| [conversion.py](conversion.py) | dark current, rounding to a code, and the ADC quantizer with INL and DNL |
| [flicker_spectrum.py](flicker_spectrum.py) | build-time: turns a 1/f spectrum into a set of noise poles and their exact sample-to-sample coefficients for each front end |
| [flicker_state.py](flicker_state.py) | run-time: advances the noise poles at each sample and draws their stationary start |
| [monitor_hardware.py](monitor_hardware.py) | `MonitorHw`: resolves the monitor's gains, noise, timing and mux layout, plus its noiseless transfer functions |
| [monitor_step.py](monitor_step.py) | per-tick monitor kernel: integrate photocurrent, sample, add noise, convert, apply faults, queue the code |
| [monitor_samples.py](monitor_samples.py) | releases queued monitor codes at a controller edge, and predicts the two data-level codes and their noise for the bit sampler |
| [monitor.py](monitor.py) | `MonitorBank`: holds monitor state and buffers and wraps the kernels above |
| [temperature.py](temperature.py) | `TempSensorsHw` and `TempSensorBank`: settings, state and release of the temperature sensors |
| [temperature_step.py](temperature_step.py) | per-tick temperature kernel: average, add errors and noise, quantize, queue, release |
| [readback.py](readback.py) | `ReadbackHw` and `ReadbackBank`: settings, state and release of the heater readback |
| [readback_step.py](readback_step.py) | per-tick heater readback kernel: sample or average V and I, quantize, queue, release |
| [faults.py](faults.py) | packs scenario fault signals into a bit mask and applies the DAC glitch |
| [bank.py](bank.py) | `SensingBank`: runs all installed banks once per tick and merges their channels at a controller edge |

## symbols

| symbol | meaning | unit |
| --- | --- | --- |
| $`dt`$ | plant tick | s |
| $`T`$ | time between two samples of one channel | s |
| $`W`$ | integrate-and-dump window | s |
| $`\tau`$, $`\mu = 1/\tau`$ | RC front-end time constant and rate | s, 1/s |
| $`R`$, $`g_s`$ | responsivity, lumped monitor gain factor | A/W, 1 |
| $`P_\mathrm{PD}`$, $`P_\mathrm{bg}`$, $`f_\mathrm{bg}`$ | power at the monitor diode, bus power, stray-light fraction | W, W, 1 |
| $`I_\mathrm{dark}`$, $`I_\mathrm{base}`$ | dark current, analog baseline subtracted before the PGA | A |
| $`S`$ | one-sided white current noise density | A^2/Hz |
| $`G`$, $`\mathrm{LSB}`$ | PGA gain, current per code at gain 1 | 1, A/code |
| $`\epsilon_g`$, $`c_\mathrm{off}`$ | ADC gain error, ADC offset | 1, codes |
| $`\alpha`$, $`T_\mathrm{ADC}`$, $`T_\mathrm{ref}`$ | reference tempco, reference temperature, trim temperature | 1/K, K, K |
| $`c_\mathrm{max}`$ | largest code, $`2^b - 1`$ | codes |
| $`\lambda_j`$, $`\sigma_j^2`$ | rate and variance of flicker pole $`j`$ | 1/s, channel units^2 |
| $`z`$, $`u`$ | standard normal draw, uniform draw in [0, 1) | 1 |

## settings.py

| function | what it computes |
| --- | --- |
| `physics_integrator_full_scale_current` | largest DC current before the integrator saturates, $`I_\mathrm{FS} = C_\mathrm{int} \Delta V / T_\mathrm{int}`$ |
| `physics_device_converter_bow` | INL bow per converter, uniform in the spec range, $`b = b_\mathrm{INL} (2u - 1)`$, one draw per converter (rings on a shared converter get the same value) |

## conversion.py

| function                           | what it computes                                                                                                                                                       |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `physics_integrated_noise_decay`   | area under a decay over one period, $`E(\alpha) = (1 - e^{-\alpha T}) / \alpha`$                                                                                       |
| `physics_photodiode_dark_currentÏ` | $`I_\mathrm{dark} = I_0 \exp\left[-\tfrac{E_a}{k_B}\left(\tfrac{1}{T_\mathrm{PD}} - \tfrac{1}{T_0}\right)\right]`$, zero when $`I_0`$ or a temperature is not positive |
| `helper_round_to_unsigned_code`    | $`c = \lfloor x + 0.5 \rfloor`$ clipped to $`[0, c_\mathrm{max}]`$; NaN or negative gives 0                                                                            |
| `physics_adc_transition_threshold` | lower decision threshold of code $`c`$, $`T_c = c - 0.5 + d (u_c - 0.5)`$ with DNL spread $`d`$ and a fixed per-converter draw $`u_c`$                                 |

`physics_quantize_adc_input` turns an ideal code $`v`$ into an integer code and an overrange flag. It first adds the INL bow, then finds the code whose DNL thresholds bracket the result.

```math
\begin{aligned}
v' &= v + 4 b\, x (1 - x), \quad x = \mathrm{clip}(v / c_\mathrm{max}, 0, 1) \\
c &: \quad T_c \le v' < T_{c+1}
\end{aligned}
```

The flag is set when $`v`$ or $`v'`$ is below $`-0.5`$ or at or above $`c_\mathrm{max} + 0.5`$ (or NaN); the code then clips to 0 or $`c_\mathrm{max}`$.

## flicker_spectrum.py

Flicker noise $`S_f(f) = S_\mathrm{white} f_c / f`$ is approximated by a sum of independent Ornstein-Uhlenbeck (OU) processes, $`dx = -\lambda x\, dt + \sqrt{2\lambda}\, \sigma\, dW`$. Each pole is then propagated exactly from one sample to the next through the front end.

| function | what it computes |
| --- | --- |
| `physics_flicker_pole_spectrum` | pole corners $`f_j = f_\mathrm{min} r^{j + 1/2}`$ with $`r = 10^{1/n_\mathrm{dec}}`$, $`j = 0 \ldots J-1`$, $`J = \lceil n_\mathrm{dec} \log_{10}(f_\mathrm{max}/f_\mathrm{min}) \rceil`$; rates $`\lambda_j = 2\pi f_j`$; equal variances $`\sigma^2 = S_\mathrm{white} f_c \ln r`$; default $`f_\mathrm{max} = 10 f_c`$ |
| `physics_flicker_spectral_density` | one-sided PSD of the pole sum, $`S(f) = \sum_j 4 \sigma_j^2 \lambda_j / (\lambda_j^2 + (2\pi f)^2)`$ |
| `helper_integrated_ou_variance_factor` | $`g(u) = u - 2(1 - e^{-u}) + \tfrac{1}{2}(1 - e^{-2u})`$, with a power series below $`u = 10^{-2}`$ |
| `helper_two_state_noise_factor` | Cholesky factor of a 2 by 2 covariance, $`L_{00} = \sqrt{v_x}`$, $`L_{10} = c_{xy}/L_{00}`$, $`L_{11} = \sqrt{v_y - L_{10}^2}`$, negative pivots set to 0 |
| `physics_front_end_flicker_coefficients` | picks the band and the front end: default $`f_\mathrm{max} = 10 \min(f_c, f_\mathrm{afe})`$ with $`f_\mathrm{afe} = 1/(2W)`$ (integrate-and-dump) or $`1/(2\pi\tau)`$ (RC); no poles when $`f_\mathrm{max} \le f_\mathrm{min}`$ |

`physics_integrating_flicker_coefficients` gives the update of (pole value at the sample instant, window mean) for an integrate-and-dump front end. The pole runs free for $`D = T - W`$, then the window averages it. With $`a_D = e^{-\lambda D}`$, $`a_W = e^{-\lambda W}`$, $`m = (1 - a_W)/(\lambda W)`$ and gap variance $`v_\eta = \sigma^2 (1 - a_D^2)`$:

```math
\begin{aligned}
\begin{bmatrix} x \\ y \end{bmatrix}_\mathrm{new} &= \begin{bmatrix} a_W a_D & 0 \\ m\, a_D & 0 \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} + L z \\
L L^\top &= \begin{bmatrix} a_W^2 v_\eta + \sigma^2 (1 - a_W^2) & a_W m\, v_\eta + \sigma^2 (1 - a_W)^2 / (\lambda W) \\ \cdot & m^2 v_\eta + 2 \sigma^2 g(\lambda W) / (\lambda W)^2 \end{bmatrix}
\end{aligned}
```

The stationary start draws only $`x`$, with standard deviation $`\sigma`$.

`physics_rc_flicker_coefficients` does the same for an RC front end, where the filtered state follows $`dy = \mu (x - y)\, dt`$. With $`a = e^{-\lambda T}`$, $`b = e^{-\mu T}`$, $`\kappa = \mu / (\mu - \lambda)`$ and $`E`$ from `physics_integrated_noise_decay`:

```math
\begin{aligned}
\Phi &= \begin{bmatrix} a & 0 \\ \kappa (a - b) & b \end{bmatrix} \\
Q_{xx} &= \sigma^2 (1 - a^2) \\
Q_{xy} &= 2 \lambda \sigma^2 \kappa \left[ E(2\lambda) - E(\lambda + \mu) \right] \\
Q_{yy} &= 2 \lambda \sigma^2 \kappa^2 \left[ E(2\lambda) - 2 E(\lambda + \mu) + E(2\mu) \right]
\end{aligned}
```

The stationary covariance is $`\mathrm{Var}\, x = \sigma^2`$, $`\mathrm{Cov}(x, y) = \mathrm{Var}\, y = \sigma^2 \mu / (\lambda + \mu)`$. A pole within a fraction $`10^{-4}`$ of $`\mu`$ is moved to $`\mu (1 - 10^{-4})`$ because the closed form is singular there.

## flicker_state.py

| function | what it computes |
| --- | --- |
| `physics_update_flicker_poles` | for each pole, $`(x, y) \leftarrow P (x, y) + L z`$ with two normal draws, and returns $`\sum_j y_j`$, the flicker added to the sample |
| `assembly_stationary_flicker_state` | stationary start, $`x = S_{00} z_1`$, $`y = S_{10} z_1 + S_{11} z_2`$ |

## monitor_hardware.py

`MonitorHw` stores $`\mathrm{LSB} = I_\mathrm{FS} / c_\mathrm{max}`$, $`S_\mathrm{TIA} = i_n^2`$, and for the RC front end the one-tick retention $`a = e^{-dt/\tau}`$. With round-robin muxing of $`C`$ rings per converter and a period of $`P`$ ticks, ring $`n`$ samples at phase $`\lfloor (n \bmod C) P / C \rfloor`$ ticks. `physics_converter_reference_temperature` only selects which temperature the ADC reference sees (the ring's diode or the package base).

| function | what it computes |
| --- | --- |
| `physics_current_per_code` | $`\mathrm{LSB}`$ per world |
| `physics_ideal_monitor_code` | unquantized code for a current $`i`$, $`c = (i - I_\mathrm{base}) \dfrac{G}{\mathrm{LSB}} \dfrac{1 + \epsilon_g}{1 + \alpha (T_\mathrm{ADC} - T_\mathrm{ref})} + c_\mathrm{off}`$ |
| `physics_optical_to_code_gain` | codes per watt at the diode, $`g_s R\, G (1 + \epsilon_g) / \left(\mathrm{LSB} (1 + \alpha (T_\mathrm{ADC} - T_\mathrm{ref}))\right)`$ |
| `physics_signal_and_dark_currents` | $`i_\mathrm{sig} = g_s R (P_\mathrm{PD} + f_\mathrm{bg} P_\mathrm{bg})`$ and the dark current law above |
| `physics_white_current_noise` | RMS white noise of one sample, with $`S = S_\mathrm{TIA} + 2 q \lvert i_\mathrm{sig} + I_\mathrm{dark} \rvert`$ (shot term only when enabled): $`\sqrt{S / (2W)}`$ for integrate-and-dump, $`\sqrt{S / (4\tau)}`$ for RC |

## monitor_step.py

`physics_monitor_tick_row` advances one world by one tick; `physics_monitor_bank_tick` and `physics_parallel_monitor_bank_tick` loop it over worlds (the second in parallel, with identical results). Each tick the input current and its noise densities are

```math
\begin{aligned}
I &= g_s R (P_\mathrm{PD} + f_\mathrm{bg} P_\mathrm{bg}) + I_\mathrm{dark} \\
S_\mathrm{shot} &= 2 q \left( \lvert i_\mathrm{sig} \rvert + I_\mathrm{dark} \right), \qquad S_\mathrm{TIA} = i_n^2
\end{aligned}
```

Integrate-and-dump: the $`m`$ ticks inside the window are averaged, and each white source is drawn once at the sample.

```math
y = \frac{1}{m} \sum_k I_k + \sqrt{\frac{\sum_k S_{\mathrm{shot},k}/2}{m^2\, dt}}\; z_\mathrm{shot} + \sqrt{\frac{\sum_k S_\mathrm{TIA}/2}{m^2\, dt}}\; z_\mathrm{TIA}
```

RC: the signal is filtered exactly for an input held over the tick, and each white source carries a variance $`v`$ that is decayed and refilled every tick. At a sample, the previous noise value $`n`$ is decayed by $`d = a^{k_s}`$ ($`k_s`$ ticks since the last sample) and a fresh draw is added.

```math
\begin{aligned}
y_\mathrm{sig} &\leftarrow a\, y_\mathrm{sig} + (1 - a) I \\
v &\leftarrow a^2 v + \tfrac{1}{4} S \mu (1 - a^2) \\
n &\leftarrow d\, n + \sqrt{v}\, z, \quad v \leftarrow 0 \\
y &= y_\mathrm{sig} + n_\mathrm{shot} + n_\mathrm{TIA}
\end{aligned}
```

The RC channel starts in steady state, $`y_\mathrm{sig} = I`$ and $`v = S \mu / 4`$. For both front ends the flicker sum is then added and the result is converted:

```math
c_\mathrm{ideal} = \left( y + y_\mathrm{flicker} - I_\mathrm{base} \right) \frac{G}{\mathrm{LSB}} \frac{1 + \epsilon_g}{1 + \alpha (T_\mathrm{ADC} - T_\mathrm{ref})} + c_\mathrm{off}
```

`physics_quantize_adc_input` makes the integer code. Faults then act on it: saturate forces $`c_\mathrm{max}`$ with the overrange flag, stuck repeats the last good code, drop marks the sample lost. The code is queued for release at sample tick plus ADC latency.

## monitor_samples.py

`io_release_monitor_row` and `io_release_monitor_samples` only move codes out of the delay queue.

`physics_monitor_level_statistics_row` predicts, for each data level $`x \in \{1, 0\}`$, the mean code and RMS noise seen by a bit-rate sampler with a single-pole front end of time constant $`\tau_s`$. With $`i_x = g_s R (P_x + f_\mathrm{bg} P_\mathrm{bg})`$ and codes per ampere $`k_c = \dfrac{G}{\mathrm{LSB}} \dfrac{1 + \epsilon_g}{1 + \alpha (T_\mathrm{ADC} - T_\mathrm{ref})}`$:

```math
\begin{aligned}
\mu_x &= (i_x + I_\mathrm{dark} - I_\mathrm{base})\, k_c + c_\mathrm{off} \\
\sigma_x &= \lvert k_c \rvert \sqrt{\frac{S_\mathrm{TIA} + 2 q (\lvert i_x \rvert + I_\mathrm{dark}) + (g_s R P_x)^2 S_\mathrm{RIN}}{4 \tau_s}}
\end{aligned}
```

The shot term is included only when shot noise is on, the RIN term only when $`S_\mathrm{RIN} > 0`$, and $`\sigma_x = 0`$ when $`\tau_s \le 0`$. Quantization, INL, DNL and flicker are not included.

## monitor.py

`MonitorBank.physics_sample_monitor_tick` and `physics_binary_level_statistics` broadcast their inputs and call the kernels above; they add no math. The default number of sample slots per release is $`M = \lceil d_\mathrm{pop} / P \rceil`$ (controller period over ADC period, in ticks).

## temperature_step.py

`physics_temperature_sensor_tick_row` (batched by `physics_temperature_sensor_tick`) averages the site temperature over the sensor's whole sample period, then applies gain error about a pivot $`T_g`$, offset, self-heating and noise, and quantizes with step $`\Delta`$:

```math
\begin{aligned}
T_\mathrm{meas} &= T_g + (1 + \epsilon)(T_\mathrm{avg} - T_g) + T_\mathrm{off} + T_\mathrm{sh} + \sigma_T z + y_\mathrm{flicker} \\
c &= \mathrm{clip}\left( \left\lfloor \frac{T_\mathrm{meas} - T_\mathrm{zero}}{\Delta} + 0.5 \right\rfloor, 0, c_\mathrm{max} \right)
\end{aligned}
```

## temperature.py

`TempSensorsHw.assembly_temperature_hardware` builds the flicker poles of each sensor as an integrate-and-dump channel whose window equals its sample period $`T_s`$, using the white density that gives $`\sigma_T^2`$ per sample, $`S = 2 \sigma_T^2 T_s`$. `TempSensorBank.physics_sample_temperature_tick` broadcasts the site temperatures to one row per world and calls `physics_temperature_sensor_tick` for the interval from tick k to k + 1; it adds no math. The rest is settings, state and release.

## readback_step.py

`physics_heater_readback_tick_row` (batched by `physics_heater_readback_tick`) takes the heater voltage and current of the last tick, or their mean over the readback period when averaging is on, and converts each with its own step and a normal draw:

```math
c_V = \mathrm{clip}\left( \left\lfloor \frac{V}{\delta_V} + \sigma_c z_V + 0.5 \right\rfloor, 0, c_\mathrm{max} \right), \qquad c_I = \mathrm{clip}\left( \left\lfloor \frac{I}{\delta_I} + \sigma_c z_I + 0.5 \right\rfloor, 0, c_\mathrm{max} \right)
```

with $`\delta_V = V_\mathrm{FS} / c_\mathrm{max}`$ and $`\delta_I = I_\mathrm{FS} / c_\mathrm{max}`$ set in [readback.py](readback.py).

## readback.py

`ReadbackBank.physics_sample_heater_readback_tick` broadcasts the heater voltage and current to one value per world and ring and calls `physics_heater_readback_tick` for the interval from tick k to k + 1; it adds no math. The rest is settings, state and release.

## faults.py

| function | what it computes |
| --- | --- |
| `physics_dac_glitch_row`, `physics_dac_glitch_codes` | where the glitch bit is set, $`c_\mathrm{out} = \mathrm{clip}(c + \delta c, c_\mathrm{min}, c_\mathrm{max})`$; elsewhere $`c_\mathrm{out} = c`$ |

## bank.py

`SensingBank.physics_sample_all_sensors` runs one plant interval of every installed bank, in this order: `MonitorBank.physics_sample_monitor_tick` for the monitor, the same call for the reference tap (given its own power, or 0 when none is connected, with no stray light and no faults), `TempSensorBank.physics_sample_temperature_tick` when there is at least one sensor, and `ReadbackBank.physics_sample_heater_readback_tick`. It adds no math.
