# disturbances

The built-in scenarios, grouped by the physical input they change: package and die temperature, a nearby heater, the laser and fibre, the data traffic and the modulator bias. Each builder returns a `Scenario` made of components from [../generators.py](../generators.py); the waveform values are computed later by [../kernels/](../kernels/README.md).

## Files

| File | What it does |
| --- | --- |
| [schedule.py](schedule.py) | turns a list of switch times and levels into one piecewise-constant component |
| [ambient.py](ambient.py) | package base temperature, die-wide power steps, cold and warm start |
| [heaters.py](heaters.py) | nearby heater: temperature targets to be fitted to a power waveform, or a direct power waveform |
| [laser.py](laser.py) | laser wavelength and power drift, wavelength sweep, failover, line switching, connector loss |
| [traffic.py](traffic.py) | data on and off, squelch, idle, training words and ones-density steps |
| [bias.py](bias.py) | bias ripple, bias step and the bias and temperature plane for the modulation map |
| [\_\_init\_\_.py](__init__.py) | package comment only |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`t`$ | time on the experiment clock | s |
| $`t_0, t_1`$ | start and end of a component's active window | s |
| $`x`$ | local time, $`x = t - t_0 + \varphi`$ with $`\varphi`$ the phase | s |
| $`P`$ | period of a repeating waveform | s |
| $`x_P`$ | $`x`$ wrapped into $`[0, P)`$ | s |
| $`g(x; P, r, h, f)`$ | trapezoid: rises 0 to 1 over $`r`$, stays 1 for $`h`$, falls to 0 over $`f`$, then 0 for the rest of $`P`$ | 1 |
| $`\mathrm{tri}(x; P)`$ | symmetric triangle, $`g(x; P, P/2, 0, P/2)`$ | 1 |
| $`s(x; D)`$ | smooth step: 0 for $`x \le 0`$, $`\tfrac12(1 - \cos(\pi x / D))`$ for $`0 < x < D`$, 1 after | 1 |
| $`z_j, u_j`$ | standard normal and uniform draw number $`j`$, separate for every world | 1 |

Every signal is its default plus the sum of its components, clipped to the signal limits. A component contributes `offset + amp * raw` inside $`[t_0, t_1)`$ and zero outside, unless it holds its first or last value. An absolute component replaces the default instead of adding to it. A slow component reads the clock as $`t`$ times the time compression.

## schedule.py

| Function | What it computes |
| --- | --- |
| `assembly_event_schedule` | absolute right-continuous steps: with edges $`e_1 \le \dots \le e_n`$ and states $`v_0 \dots v_n`$, the signal is $`v_0`$ for $`t < e_1`$, $`v_i`$ for $`e_i \le t < e_{i+1}`$ and $`v_n`$ for $`t \ge e_n`$ |

## ambient.py

Temperatures are given in degC and converted to K.

| Function | Waveform |
| --- | --- |
| `assembly_static` | base temperature constant at the supplied ambient, or the preset default |
| `assembly_soak` | $`T_\mathrm{base}(t) = T_\mathrm{low} + (T_\mathrm{high} - T_\mathrm{low})\,\mathrm{tri}(t + \varphi; P)`$ for $`t < nP`$, then held; $`\varphi = 0`$ for a low start and $`P/2`$ for a high start; $`n`$ cycles of period $`P`$; slow, so it can be time compressed |
| `assembly_cold_start` | $`T_\mathrm{base} = T_\mathrm{lo} + (T_\mathrm{hi} - T_\mathrm{lo})\,u_0`$, one uniform draw per world held for the whole run; optional laser turn-on, line enable $`= \min(t / T_\mathrm{on}, 1)`$; heaters start at zero with no stored calibration |
| `assembly_warm_start` | base temperature constant at the supplied ambient as a default; heaters start from factory settings |

`assembly_xpu_power_step`, a die-wide temperature rise from a power-state change of the host processor (XPU), added to the base:

```math
\Delta T(t) = A\,s(t - t_0; D) - A\,s(t - t_\mathrm{down}; D), \qquad D = 2\,t_\mathrm{peak}, \qquad A = \frac{2 D R}{\pi}
```

$`t_\mathrm{peak}`$ is the time from the start to the steepest point (s) and $`R`$ the requested peak rate (K/s), since the steepest slope of the smooth step is $`\pi A / (2D)`$. A supplied `delta_k` replaces $`A`$. The second term is present only when `t_down_s` is given, and it must start after the rise has finished.

## heaters.py

The first two builders do not produce a power waveform. They state the temperature the victim ring should follow, and [../heater_fit/](../heater_fit/README.md) later finds the nonnegative heater power that produces it. The target is read either as resonance motion, $`\Delta\lambda(t) = S_\mathrm{ref}\,(T(t) - T_\mathrm{base})`$ with $`S_\mathrm{ref}`$ the reference slope (m/K), or as a thermometer reading, ring rise $`= (T(t) - T_\mathrm{base}) / \eta`$ with $`\eta`$ the thermometer fraction.

| Function | Target temperature at the victim ring |
| --- | --- |
| `assembly_nearby_heater_cycle`, rectified sine | $`T(t) = T_\mathrm{max} - \Delta T\,\lvert \sin(\pi (t + \varphi) / P) \rvert`$ |
| `assembly_nearby_heater_cycle`, symmetric triangle | $`T(t) = (T_\mathrm{max} - \Delta T) + \Delta T\,\mathrm{tri}(t + \varphi + P/2; P)`$, so it also starts at the peak |
| `assembly_periodic_heater_ramp`, symmetric triangle | $`T(t) = T_\mathrm{low} + \Delta T\,\mathrm{tri}(t; P)`$ with $`\Delta T = R P`$ |
| `assembly_periodic_heater_ramp`, rectified sine | $`T(t) = (T_\mathrm{low} + \Delta T) - \Delta T\,\lvert \sin(\pi t / P) \rvert`$ with $`\Delta T = R P`$ |
| `assembly_periodic_heater_ramp`, one-sided sawtooth | $`T(t) = T_\mathrm{low} + \Delta T\,g(t; P, r, 0, P - r)`$ with $`\Delta T = T_\mathrm{high} - T_\mathrm{low}`$ and $`r = \Delta T / R`$ |
| `assembly_periodic_heater_ramp`, ramp per period | $`T(t) = T_\mathrm{low} + \Delta T\,g(t; 2r, r, 0, r)`$ with $`\Delta T = R P`$ and $`r = \Delta T / R`$ |
| `assembly_monitor_heater_cycle`, `assembly_monitor_heater_ramp` | the same targets with the heater fixed at the site beside ring 0's monitor photodiode |

$`R`$ is the stated ramp rate (K/s). In the ramp readings that use $`\Delta T = R P`$, a supplied `t_high_c` sets $`\Delta T = T_\mathrm{high} - T_\mathrm{low}`$ instead.

`assembly_aggressor_direct` drives the heater with a stated power, peak $`P_0`$ (W), from $`t_0`$ on:

| Waveform | Heater power |
| --- | --- |
| square | $`P_0`$ while $`x_P < \text{duty} \cdot P`$, else 0 |
| sawtooth | $`P_0\,g(x; P, P - f, 0, f)`$ with fall time $`f`$ |
| triangle | $`P_0\,\mathrm{tri}(x; P)`$ |
| rectified sine | $`P_0\,\lvert \sin(\pi x_P / P) \rvert`$ |
| const, burst | $`P_0`$ |

When `burst_on_s` is positive the waveform is gated: it passes while $`(t - t_0) \bmod (T_\mathrm{on} + T_\mathrm{off}) < T_\mathrm{on}`$ and is zero otherwise.

`assembly_aggressor_from_config` only chooses between these builders from the config.

## laser.py

Wavelength changes are applied as a frequency offset of the line, $`\Delta f = -c\,\Delta\lambda / (\lambda_0 (\lambda_0 + \Delta\lambda))`$, with $`\lambda_0`$ the reference wavelength (m) and $`c`$ the speed of light.

`assembly_laser_drift` adds a frequency offset and a power change (dB) to each line. The one-day changes are

```math
\Delta f_{24} = \frac{-c\,\Delta\lambda_{24}}{\lambda_0 (\lambda_0 + \Delta\lambda_{24})}, \qquad \Delta p_{24} = 10 \log_{10}\!\left(1 + \frac{q}{100}\right)
```

with $`\Delta\lambda_{24}`$ the signed one-day wavelength drift (m) and $`q`$ the signed one-day power drift (percent). With $`\Delta_{24}`$ standing for either one:

| Mode | Waveform |
| --- | --- |
| linear | $`\Delta_{24}\, t / 86400`$ |
| random walk | $`W_{j+1} = W_j + \sigma \sqrt{d}\, z_j`$ at knots every $`d`$ seconds, linear between knots, $`W_0 = 0`$, with $`\sigma = \lvert \Delta_{24} \rvert / (3.48 \sqrt{86400})`$; one walk per line unless `common` is set |

Both modes are slow, so they can be time compressed.

| Function | Waveform |
| --- | --- |
| `assembly_laser_sweep_emulation` | $`\lambda(t) = \lambda_0 + \Delta\lambda\,g(x; P, r, h, r)`$, converted to $`\Delta f`$ at every time; $`r = \text{span} / \text{rate}`$, $`h = (P - 2r)/2`$, and $`\Delta\lambda = -\text{span}`$ for heating, $`+\text{span}`$ for cooling |
| `assembly_laser_failover` | with $`t_\mathrm{on} = t_\mathrm{fail} + t_\mathrm{gap}`$: frequency offset and power change step to their new values at $`t_\mathrm{on}`$ and stay; with a gap, the line enable is reduced by 1 on $`[t_\mathrm{fail}, t_\mathrm{on})`$, which makes the line dark |
| `assembly_line_enable` | per line, an event schedule that starts at 1 and takes the value 1 or 0 of each event from its time on |
| `assembly_connector_remate` | loss change (dB) $`L_j = \max(\sigma z_j,\ -m)`$ for $`j = \lfloor (t - t_0) / T \rfloor`$, held after the last of $`n`$ re-mates; $`m`$ is the mean loss, $`T`$ the interval and $`\sigma = (m_{3\sigma} - m)/3`$ unless supplied; with `dark_s` the line enable is reduced by 1 while $`(t - t_0) \bmod T < t_\mathrm{dark}`$ |
| `assembly_fibre_loss_step` | loss change is 0 before $`t_s`$ and $`\delta`$ (dB) from $`t_s`$ on |

## traffic.py

For independent bits with ones fraction $`p`$ the transition density is $`2p(1-p)`$. All builders except the squelch use `assembly_event_schedule`, so the levels below switch at the stated times and return to the value before the window when an end time is given.

| Function | Levels during the window |
| --- | --- |
| `assembly_traffic_start_stop` | driver enable 1, swing factor 1, ones density $`p`$, transition density $`2p(1-p)`$; before the start and after the stop they are 0, 0, 0.5 and 0 |
| `assembly_squelch` | adds $`\rho - 1`$ to the swing factor on $`[t_\mathrm{on}, t_\mathrm{off})`$, with $`\rho`$ the residual swing fraction; the signal is clipped at zero |
| `assembly_idle` | ones density equal to the idle bit (0 or 1), transition density 0; both 0.5 outside |
| `assembly_training_pattern` | for a repeated word of $`n`$ bits $`b_i`$: ones density $`\tfrac1n \sum_i b_i`$, transition density $`\tfrac1n \sum_i [\,b_i \ne b_{(i+1) \bmod n}\,]`$; both 0.5 outside |

`assembly_ones_density_steps` changes the ones density every $`S`$ seconds from $`t_0`$, over the $`n`$ listed levels $`\ell_i`$, and holds the first value before $`t_0`$:

| Mode | Waveform |
| --- | --- |
| cycle | $`p(t) = \ell_i`$ with $`i = \lfloor ((t - t_0) \bmod nS) / S \rfloor`$, transition density $`2p(1-p)`$ |
| random | $`p(t) = \ell_i`$ with $`i = \min(\lfloor u_j n \rfloor,\ n-1)`$ and $`j = \lfloor (t - t_0)/S \rfloor`$; the transition density uses the same draw and is $`2p(1-p)`$ |

## bias.py

| Function | Waveform |
| --- | --- |
| `assembly_bias_ripple` | added bias $`\Delta V(t) = A \sin(2\pi f (t - t_0 + \varphi))`$ from $`t_0`$ on, with $`A`$ in V and $`f`$ in Hz |
| `assembly_bias_step` | added bias is 0 before $`t_s`$ and $`\delta`$ (V) from $`t_s`$ on |
| `assembly_reloma_plane` | absolute bias $`V(t) = V_i`$ for $`i\,T_\mathrm{sw} \le t < (i+1)\,T_\mathrm{sw}`$; base temperature $`T_\mathrm{low} + (T_\mathrm{high} - T_\mathrm{low})\,\mathrm{tri}(t; 2T_\mathrm{sw})`$, up on even and down on odd bias indices, held after $`n\,T_\mathrm{sw}`$; $`T_\mathrm{sw}`$ is the sweep time at one bias |
