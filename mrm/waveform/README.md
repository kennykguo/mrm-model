# waveform

Resolves one ring over a short data window with picosecond steps: bit pattern, driver and junction voltage, optical fields, eye diagram and bandwidth. The main simulator only averages the two static data levels, so this folder also builds the lookup table of corrections to that average. Look here for eye and bandwidth questions.

## Files

| File | What it does |
| --- | --- |
| [patterns.py](patterns.py) | Generates cyclic pseudo-random (PRBS) and two-state Markov bit patterns and measures their mark and transition densities. |
| [driver.py](driver.py) | Turns a bit pattern into the junction voltage through a Gaussian source edge, the driver resistance, an optional pad node and the voltage-dependent junction RC. |
| [propagation.py](propagation.py) | Compiled kernels that solve the steady fields and step the clockwise and counterclockwise fields in time. |
| [tcmt_time.py](tcmt_time.py) | `RingTCMT` (time-domain coupled-mode model): the rates and voltage tables of one ring at one laser line, port powers, and the small-signal optical response. |
| [eye.py](eye.py) | Runs the whole chain (`solver_ring_waveform`) and measures the eye and the electro-optic bandwidth. |
| [normalized.py](normalized.py) | The same ring in normalized coordinates, used to compute mean energy and optical modulation amplitude (OMA) for the lookup table. |
| [lut.py](lut.py) | Builds the correction table on its seven axes, checks it against direct runs, and holds the command line entry point. |
| [lut_interpolation.py](lut_interpolation.py) | Compiled multilinear lookup of the table, its status bits, and the conversion from plant optics to table keys. |
| [lut_artifact.py](lut_artifact.py) | `WaveformLUT`: saves and loads the table as an npz file with a JSON sidecar and verifies its hashes. |
| [\_\_init\_\_.py](__init__.py) | Re-exports the public names and loads the table module on first use. |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`a_\mathrm{cw}, a_\mathrm{ccw}`$ | clockwise and counterclockwise mode amplitudes, energy is the squared magnitude | $`\sqrt{\mathrm{J}}`$ |
| $`s_\mathrm{in}`$ | input field, $`s_\mathrm{in} = \sqrt{P_\mathrm{in}}`$ | $`\sqrt{\mathrm{W}}`$ |
| $`\Delta`$ | laser minus resonance angular frequency, positive when the laser is blue of the resonance | rad/s |
| $`\kappa_i, \kappa_e, \kappa_d`$ | energy decay rates: intrinsic, to the bus, to the drop guide | 1/s |
| $`\kappa`$ | $`\kappa_i + \kappa_e + \kappa_d`$ | 1/s |
| $`g`$ | complex backscatter rate between the two fields | rad/s |
| $`\eta`$ | fraction of the intrinsic loss that becomes heat | 1 |
| $`V_j, V_\mathrm{src}, V_\mathrm{pad}`$ | junction (reverse positive), source and pad voltages | V |
| $`C_j, R_s`$ | ring-level differential junction capacitance and series resistance, tabulated against $`V_j`$ | F, ohm |
| $`R_\mathrm{drv}, C_\mathrm{pad}`$ | driver output resistance, pad capacitance | ohm, F |
| $`T`$, $`S`$, $`h`$ | bit period, samples per bit, optical step $`h = T/S`$ | s, 1, s |
| $`x`$ | normalized detuning $`2\Delta/\kappa`$ | 1 |
| $`\tau_p`$ | photon energy lifetime $`1/\kappa`$ | s |
| $`r_e`$ | $`\kappa_e/\kappa`$ | 1 |

## patterns.py

| Function | What it computes |
| --- | --- |
| `helper_prbs_bits` | PRBS of order $`k`$ with tap $`t`$ from an all-ones seed: $`a_m = a_{m-t} \oplus a_{m-k}`$ |
| `helper_pattern_densities` | mark density $`p_1`$ (fraction of ones) and cyclic transition density $`t_d`$ (fraction of bits that differ from the previous bit, wrapping around) |
| `helper_markov_bits` | two-state Markov chain with $`P(1 \to 0) = t_d/(2 p_1)`$ and $`P(0 \to 1) = t_d/(2(1-p_1))`$, needs $`t_d \le 2\min(p_1, 1-p_1)`$. It tries `n_tries` seeds and keeps the pattern with the smallest $`\lvert \Delta p_1 \rvert + \lvert \Delta t_d \rvert`$ |

## driver.py

Bit 1 is the higher reverse voltage. Table values between grid voltages are linear interpolations with the end values held.

| Function | What it computes |
| --- | --- |
| `physics_gaussian_sigma_from_rise` | Gaussian edge width from the 10 to 90 percent rise time: $`\sigma = t_r / 2.5631`$ |
| `physics_gaussian_rise_from_sigma` | the inverse: $`t_r = 2.5631\,\sigma`$ |
| `_physics_network_rhs` | right side of the circuit equations below |
| `solver_junction_network_voltages` | classical RK4 on $`(V_\mathrm{pad}, V_j)`$ with $`n_\mathrm{sub}`$ substeps per half step $`h/2`$, started at $`V_\mathrm{pad} = V_j = V_\mathrm{src}(t_0)`$ |
| `DriverJunction.physics_junction_capacitance` | $`C_j(V)`$ from the table |
| `DriverJunction.physics_series_resistance` | $`R_s(V)`$ from the table |
| `DriverJunction.physics_edge_sigma` | $`\sigma`$ of the stored rise time |
| `DriverJunction._physics_rc_coefficients` | $`\tau = R_\mathrm{drv} C_\mathrm{pad} + (R_\mathrm{drv} + R_s) C_j`$ and $`\beta = R_\mathrm{drv} C_\mathrm{pad} \cdot R_s C_j / \tau^2`$ at the bias |
| `DriverJunction.physics_electrical_response` | $`V_j/V_\mathrm{src} = 1/(1 + s\tau + \beta (s\tau)^2)`$ with $`s = i 2\pi f`$, times $`\exp(-(2\pi f \sigma)^2/2)`$ when the driver edge is included |
| `DriverJunction.physics_rc_pole_frequency` | half-power frequency of that response without the edge: $`f_\mathrm{3dB} = \sqrt{x}/(2\pi\tau)`$, $`x = 2/(a + \sqrt{a^2 + 4\beta^2})`$, $`a = 1 - 2\beta`$ |
| `DriverJunction.physics_fastest_time_constant` | with a pad: $`\min(R_s C_j,\ \tfrac{R_\mathrm{drv} R_s}{R_\mathrm{drv} + R_s} C_\mathrm{pad})`$, without: $`(R_\mathrm{drv} + R_s) C_j`$, using the smallest tabulated $`R_s`$ (floored at 0.001 ohm) and $`C_j`$ |
| `DriverJunction.physics_nrz_levels` | the two NRZ voltages from bias and swing, delegated to `mrm.plant.electrical.physics_binary_voltage_levels_row` (centered or one-sided, clamped to the junction grid) |
| `DriverJunction.solver_junction_waveform` | runs the network on the half-step grid $`h/2 = T/(2S)`$ with $`n_\mathrm{sub} = \lceil (h/2) / \min(0.1\,\tau_\mathrm{min},\ 0.5\,\sigma) \rceil`$ |
| `DriverJunction.physics_step_rise_times` | 10 to 90 percent rise and fall times of one long bit, measured on $`V_j(t)`$ or on the charge $`Q_j(V) = \int C_j\,dV`$ (trapezoid rule) |

`physics_nrz_source_voltage` is the Gaussian-edged NRZ source. With $`j = \lfloor t/T \rfloor`$, $`n_w = \lceil 7\sigma/T \rceil + 1`$, $`k_a = j - n_w`$ and cyclic bits $`b_k`$:

```math
V_\mathrm{src}(t) = V_0 + (V_1 - V_0)\left[ b_{k_a} + \sum_{k=k_a+1}^{j+n_w} (b_k - b_{k-1})\,\Phi\!\left(\frac{t - kT}{\sigma}\right) \right],
\qquad \Phi(z) = \tfrac{1}{2}\,\mathrm{erfc}\!\left(-z/\sqrt{2}\right)
```

For $`\sigma = 0`$ it returns $`V_0 + (V_1 - V_0) b_j`$.

The circuit, with the pad node:

```math
\begin{aligned}
C_\mathrm{pad}\frac{dV_\mathrm{pad}}{dt} &= \frac{V_\mathrm{src} - V_\mathrm{pad}}{R_\mathrm{drv}} - \frac{V_\mathrm{pad} - V_j}{R_s(V_j)} \\
C_j(V_j)\frac{dV_j}{dt} &= \frac{V_\mathrm{pad} - V_j}{R_s(V_j)}
\end{aligned}
```

Without it ($`C_\mathrm{pad} \le 0`$ or $`R_\mathrm{drv} \le 0`$):

```math
C_j(V_j)\frac{dV_j}{dt} = \frac{V_\mathrm{src} - V_j}{R_\mathrm{drv} + R_s(V_j)}
```

## propagation.py

The field equations being integrated:

```math
\begin{aligned}
\frac{da_\mathrm{cw}}{dt} &= -\left(i\Delta + \tfrac{\kappa}{2}\right) a_\mathrm{cw} - i g\, a_\mathrm{ccw} - i\sqrt{\kappa_e}\, s_\mathrm{in} \\
\frac{da_\mathrm{ccw}}{dt} &= -\left(i\Delta + \tfrac{\kappa}{2}\right) a_\mathrm{ccw} - i g^{*} a_\mathrm{cw}
\end{aligned}
```

`solver_steady_ring_fields` sets the derivatives to zero. With $`D = \kappa/2 + i\Delta`$:

```math
a_\mathrm{cw} = \frac{-i\sqrt{\kappa_e}\, D\, s_\mathrm{in}}{D^2 + \lvert g \rvert^2},
\qquad
a_\mathrm{ccw} = \frac{-\sqrt{\kappa_e}\, g^{*} s_\mathrm{in}}{D^2 + \lvert g \rvert^2}
```

`_physics_mode_step` advances $`du/dt = \lambda(t) u + \beta`$ over one step $`h`$ from the rates at the start, midpoint and end. It is exact for a constant rate.

```math
\Lambda = \frac{h}{6}\left(\lambda_0 + 4\lambda_\mathrm{mid} + \lambda_1\right),
\qquad
u_\mathrm{next} = e^{\Lambda} u + \beta\left[ \frac{e^{\Lambda} - 1}{\Lambda / h} + \frac{h^2}{12}\left(\lambda_1 - \lambda_0\right) e^{\Lambda/2} \right]
```

`solver_time_dependent_ring_fields` splits the two fields into standing modes that do not couple, steps each with `_physics_mode_step`, and transforms back. With $`e^{i\theta} = g/\lvert g \rvert`$ (1 when $`g = 0`$):

```math
\begin{aligned}
u_\pm &= \frac{a_\mathrm{cw} \pm e^{i\theta} a_\mathrm{ccw}}{\sqrt{2}}, \qquad
\lambda_\pm = -\left(i\Delta + \tfrac{\kappa}{2}\right) \mp i\lvert g \rvert, \qquad
\beta = \frac{-i\sqrt{\kappa_e}\, s_\mathrm{in}}{\sqrt{2}} \\
a_\mathrm{cw} &= \frac{u_+ + u_-}{\sqrt{2}}, \qquad
a_\mathrm{ccw} = e^{-i\theta}\,\frac{u_+ - u_-}{\sqrt{2}}
\end{aligned}
```

| Function | What it computes |
| --- | --- |
| `helper_interpolate_optical_rates` | $`\Delta(V_j)`$ and $`\kappa_i(V_j)`$ by linear interpolation of the tables, end values held |
| `solver_voltage_driven_ring_fields` | interpolates the rates at every half-step voltage, starts from the steady state of the first sample, then calls `solver_time_dependent_ring_fields` |

## tcmt_time.py

`RingTCMT` holds constant $`\kappa_e`$, $`\kappa_d`$, $`g`$ and tables of $`\Delta`$, $`\kappa_i`$, $`\eta`$ against junction voltage. Only the resonance order nearest the line is represented.

| Function | What it computes |
| --- | --- |
| `physics_port_powers` | through $`\lvert s_\mathrm{in} - i\sqrt{\kappa_e}\, a_\mathrm{cw} \rvert^2`$, drop $`\kappa_d \lvert a_\mathrm{cw} \rvert^2`$, reflected $`\kappa_e \lvert a_\mathrm{ccw} \rvert^2`$, add $`\kappa_d \lvert a_\mathrm{ccw} \rvert^2`$, loss $`P_\mathrm{loss} = \kappa_i (\lvert a_\mathrm{cw} \rvert^2 + \lvert a_\mathrm{ccw} \rvert^2)`$, heat $`\eta P_\mathrm{loss}`$, and the two stored energies |
| `physics_closed_form_optical_response` | through response per unit input power and per rad/s of resonance shift, no backscatter: $`H(s) = -\tfrac{dT}{d\Delta}\left(1 + \tfrac{s}{\kappa_i + \kappa_d}\right)\tfrac{\omega_n^2}{s^2 + \kappa s + \omega_n^2}`$, $`\omega_n^2 = \kappa^2/4 + \Delta^2`$, $`\tfrac{dT}{d\Delta} = 2\Delta\kappa_e(\kappa_i + \kappa_d)/\omega_n^4`$ |
| `RingTCMT.assembly_from_rates` | linear tables $`\Delta(V) = \Delta_\mathrm{bias} + \tfrac{d\Delta}{dV}(V - V_\mathrm{bias})`$ and $`\kappa_i(V) = \max(\kappa_i + \tfrac{d\kappa_i}{dV}(V - V_\mathrm{bias}),\ 0)`$ |
| `RingTCMT.assembly_from_plant_params` | tables from the plant phase model: $`\kappa_i = -2\ln(a)/t_\mathrm{rt}`$, $`\Delta = (\phi - 2\pi m)/t_\mathrm{rt}`$, $`g = r_b[m]/t_\mathrm{rt}`$, with round-trip phase $`\phi`$, amplitude $`a`$, group delay $`t_\mathrm{rt}`$ and order $`m`$. Given `x_bias` it first solves the ring temperature with brentq inside 30 K of a first guess |
| `_physics_detuning_error` | the function the temperature solve drives to zero: $`\Delta - x_\mathrm{bias}\,\kappa/2`$ at the bias voltage |
| `_physics_ring_optics_at` | $`(\phi, a, \eta, K_\mathrm{th}^2, K_\mathrm{dr}^2, t_\mathrm{rt})`$ of one ring at one temperature and voltage, from `mrm.plant.phase` |
| `RingTCMT.physics_detuning`, `physics_intrinsic_loss_rate`, `physics_heat_fraction` | $`\Delta(V)`$, $`\kappa_i(V)`$, $`\eta(V)`$ by linear interpolation, end values held |
| `RingTCMT.physics_total_decay_rate` | $`\kappa(V) = \kappa_i(V) + \kappa_e + \kappa_d`$ |
| `RingTCMT.physics_normalized_detuning` | $`x = 2\Delta/\kappa`$ |
| `RingTCMT.physics_linewidth` | $`\kappa/(2\pi)`$ in Hz |
| `RingTCMT.physics_photon_lifetime` | $`\tau_p = 1/\kappa`$ |
| `RingTCMT.physics_bus_decay_share` | $`r_e = \kappa_e/\kappa`$ |
| `RingTCMT.physics_detuning_slope`, `physics_intrinsic_loss_slope` | $`d\Delta/dV`$ and $`d\kappa_i/dV`$ as the slope of the table segment at $`V`$ (mean of the two segments on a node, zero outside the grid) |
| `RingTCMT.physics_steady_port_powers` | `physics_port_powers` of the steady fields at constant voltages |
| `RingTCMT.solver_field_trace` | integrates a junction voltage given on the half-step grid and returns fields, rates and port powers on the full-step grid |
| `RingTCMT.physics_optical_response` | `physics_optical_response_from_rates` at the bias with $`u = V_j`$, so the result is in W/V |

`physics_optical_response_from_rates` linearizes the two fields about their steady values $`a_0`$ for a real perturbation $`u(t)`$ that changes $`\Delta`$ by $`\Delta' u`$ and $`\kappa_i`$ by $`\kappa_i' u`$. `_physics_coupled_mode_response` is the matrix solve inside it.

```math
\begin{aligned}
\lambda &= -\left(i\Delta + \tfrac{\kappa}{2}\right), \qquad
\mathbf{M} = \begin{bmatrix} \lambda & -i g \\ -i g^{*} & \lambda \end{bmatrix}, \qquad
\mathbf{f} = -\left(i\Delta' + \tfrac{\kappa_i'}{2}\right)\mathbf{a}_0 \\
\delta\mathbf{a}(s) &= \left(s\mathbf{I} - \mathbf{M}\right)^{-1}\mathbf{f}, \qquad
\det\left(s\mathbf{I} - \mathbf{M}\right) = (s - \lambda)^2 + \lvert g \rvert^2 \\
H(f) &= k\,\delta a(s) + \left[k\,\delta a(-s)\right]^{*}, \qquad s = i 2\pi f
\end{aligned}
```

Here $`\delta a`$ is the component the port observes and $`k`$ is $`(s_\mathrm{in} - i\sqrt{\kappa_e}\,a_{0,\mathrm{cw}})^{*}(-i\sqrt{\kappa_e})`$ for through, $`\kappa_d\, a_{0,\mathrm{cw}}^{*}`$ for drop and $`\kappa_e\, a_{0,\mathrm{ccw}}^{*}`$ for reflection.

## eye.py

| Function | What it computes |
| --- | --- |
| `solver_ring_waveform` | levels, junction run, field integration and port powers over one pattern period after the warm-up. It also stores the static reference $`p_1 P(V_\mathrm{hi}) + (1 - p_1) P(V_\mathrm{lo})`$ per port, with $`p_1`$ the mark density |
| `WaveformResult.physics_mean_power` | time average of a port trace |
| `WaveformResult.physics_mean_correction` | time-domain mean divided by the static two-level mean |
| `WaveformResult.physics_port_eye` | `physics_eye_metrics` of a port plus $`\mathrm{relOMA} = \mathrm{OMA}/P_\mathrm{in}`$ |
| `physics_eye_metrics` | folds the samples by bit over phases in $`[0, 2T)`$. OMA is the largest $`\lvert \bar{P}_1 - \bar{P}_0 \rvert`$ of the conditional means over phase, extinction ratio is $`10\log_{10}(P_\mathrm{hi}/P_\mathrm{lo})`$ at that phase. Eye height is the lowest bright sample minus the highest dark sample at its own best phase. Eye width is the phase span where every bit stays on its side of the midpoint, capped at one bit period |
| `_helper_best_phase` | parabola through the maximum sample and its neighbours: offset $`d = \tfrac{1}{2}(y_- - y_+)/c`$ and peak $`y_0 - \tfrac{1}{8}(y_- - y_+)^2/c`$ with $`c = y_- - 2y_0 + y_+`$, used only when $`c < 0`$ and $`\lvert d \rvert < 1/2`$ |
| `_helper_at_phase` | the same quadratic evaluated at offset $`d`$: $`y_0 + \tfrac{d}{2}(y_+ - y_-) + \tfrac{d^2}{2}(y_+ - 2y_0 + y_-)`$ |
| `physics_eo_response` | optical response in W per volt of junction voltage, times the electrical $`V_j/V_\mathrm{src}`$ when a driver is given |
| `physics_bandwidth_3db` | first frequency where $`\lvert h/h_0 \rvert^2 = 1/2`$ (linear interpolation in $`\lvert h \rvert^2`$) and the peaking $`10\log_{10}\max \lvert h/h_0 \rvert^2`$ before it, floored at 0 dB |
| `physics_eo_bandwidth` | scans the response up to eight linewidths, then refines the 3 dB point with brentq. Returns nan when the DC response is below $`10^{-9}`$ of its natural scale |
| `_physics_relative_half_power_gap` | $`\lvert h(f)/h_0 \rvert^2 - 1/2`$, the function brentq drives to zero |

## normalized.py

Time is in bit periods (unit intervals, UI). The normalized field $`b`$ has stored energy $`u = \lvert b \rvert^2`$, and the physical stored energy is $`4\kappa_e P_\mathrm{in} u/\kappa^2`$. There is no backscatter and no loss modulation here.

```math
\frac{db}{dt} = -\frac{\left(1 + i x(t)\right) b}{2\tau_p} - \frac{i}{2\tau_p},
\qquad x(t) = x_0 + (x_1 - x_0)\, e(t)
```

The edge $`e(t)`$ is a single pole that relaxes toward the current bit with time constant $`t_r/\ln 9`$, so each half step multiplies its distance to the bit by $`\exp(-\tfrac{h}{2}\ln 9 / t_r)`$. The field is stepped with `_physics_mode_step`.

| Function | What it computes |
| --- | --- |
| `helper_samples_per_bit` | samples per UI: $`\max(s_\mathrm{min},\ 8\lceil 2/(8\tau) \rceil)`$ with $`\tau = \tau_p/T`$, which keeps the step at or below $`\tau/2`$ bit periods |
| `_physics_lorentzian` | static energy $`L(x) = 1/(1 + x^2)`$, the squared magnitude of the static field $`-i/(1 + i x)`$ |
| `_physics_normalized_node_outputs` | time-average $`u`$, static mean $`p_1 L(x_1) + (1 - p_1) L(x_0)`$, drop OMA from conditional means of $`u`$, static drop OMA $`\lvert L(x_1) - L(x_0) \rvert`$, through OMA from $`P_\mathrm{thru}/P_\mathrm{in} = 1 + 4 r_e\,\mathrm{Im}(b) + 4 r_e^2 u`$, static through OMA $`4 r_e(1 - r_e)\lvert L(x_1) - L(x_0) \rvert`$ |
| `_physics_refined_oma` | largest absolute level difference over phase, refined by the parabola of `_helper_best_phase` |
| `physics_normalized_node` | runs one node on a pattern and returns those outputs plus $`c_\mathrm{mean} = \langle u \rangle_\mathrm{time} / \langle u \rangle_\mathrm{static}`$ |
| `physics_normalized_mean_correction` | $`c_\mathrm{mean}`$ only |

`_assembly_lut_group_nodes` runs every node of one pattern in parallel.

## lut.py

The table axes are $`x_c = (x_0 + x_1)/2`$, $`w = \lvert x_1 - x_0 \rvert/2`$, mark density of the higher-$`x`$ level, transition density, $`t_r/T`$, $`\tau_p/T`$ and $`r_e`$. Only $`x_c \ge 0`$ is stored. The main simulator does not apply the table yet.

| Function | What it computes |
| --- | --- |
| `assembly_waveform_lut` | one Markov pattern per (mark density, transition density), shared by all other axes. Stores $`c_\mathrm{mean} \cdot u_\mathrm{st}`$ at the nominal mark density, drop OMA and through OMA. Zero transition density and zero swing are filled analytically |
| `validation_prbs_mean_correction` | $`\lvert c_\mathrm{mean} - 1 \rvert`$ for PRBS data over a grid of $`x_c`$, $`w`$, $`t_r`$, and the largest swing that stays under the limit |
| `validation_lut_interpolation_accuracy` | errors of random table queries against direct runs: $`\lvert \Delta c_\mathrm{mean} \rvert`$, the through OMA difference scaled by $`4 r_e(1 - r_e)\max_x \lvert L(x + w) - L(x - w) \rvert`$, and the OMA ratio error |

## lut_interpolation.py

| Function | What it computes |
| --- | --- |
| `helper_interpolate_lut_corrections` | 6-D multilinear interpolation (64 corners) of the time-domain values and of the analytic static values at the same corners, with linear interpolation along $`r_e`$ for the through OMA. Outputs are the ratios and differences time-domain over static for mean energy, through OMA and drop OMA. Out-of-range queries are clamped and flagged, with $`t_d \le 2\min(p, 1-p)`$ also checked |
| `_helper_locate_cell` | cell index and fraction $`f = (v - a_i)/(a_{i+1} - a_i)`$ on one axis |

`physics_lut_query_keys` converts the plant optics of the two NRZ levels (phases $`\phi_0, \phi_1`$, amplitudes $`a_0, a_1`$, coupler power fractions $`K_\mathrm{th}^2, K_\mathrm{dr}^2`$, group delay $`t_\mathrm{rt}`$, bit rate $`B`$) into table keys:

```math
\begin{aligned}
m &= \left\lfloor \frac{\phi_0 + \phi_1}{4\pi} + \frac{1}{2} \right\rfloor, \qquad
\kappa_e = \frac{-\ln(1 - K_\mathrm{th}^2)}{t_\mathrm{rt}}, \qquad
\kappa_d = \frac{-\ln(1 - K_\mathrm{dr}^2)}{t_\mathrm{rt}}, \qquad
\kappa_{i,l} = \frac{-2\ln a_l}{t_\mathrm{rt}} \\
\bar{\kappa} &= \tfrac{1}{2}\left(\kappa_{i,0} + \kappa_{i,1}\right) + \kappa_e + \kappa_d, \qquad
x_l = \frac{2\left(\phi_l - 2\pi m\right)}{t_\mathrm{rt}\,\bar{\kappa}}, \qquad
\frac{t_r}{T} = t_r B, \qquad
\frac{\tau_p}{T} = \frac{B}{\bar{\kappa}}, \qquad
r_e = \frac{\kappa_e}{\bar{\kappa}}
\end{aligned}
```
