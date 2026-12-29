# measurements

Each file here repeats one kind of bench measurement on the simulated device, so a published number can be compared with the same read-out of the model. `replicas.py` in the parent folder maps every replica name in the target files to one `physics_` function in this folder. Most protocols are quasi-static: they solve the steady state of one ring (`StaticRing`) or of the whole bank, with the optics taken from the plant's own kernels in `mrm/plant`.

Target IDs name the entry in [../targets/](../targets/README.md) that a function reproduces: `CAL-n` calibration, `VAL-n` held-out validation, `BND-n` bounds. Abbreviations: FSR is the free spectral range, EO electro-optic, OMA the optical modulation amplitude and relOMA the same divided by the input power, PD the photodiode, TCR the temperature coefficient of resistance, NRZ non-return-to-zero (two-level) data, CW unmodulated light, and TX the transmitter.

## Files

Files are listed in the order a calculation uses them: inputs, one ring, the bank, then the protocols.

| File | What it does |
| --- | --- |
| [inputs.py](inputs.py) | resolves the preset, realized worlds and conditions for one measurement, and defines the `ReplicaResult` record and the 85.86 pm/K reference slope |
| [ring_setup.py](ring_setup.py) | selects one ring of one world: its optical parameters, line, heater law, DAC errors, data drive and local DC thermal gains |
| [heater_drive.py](heater_drive.py) | converts between heater power, heater-resistor temperature, normalized drive and DAC codes |
| [static_ring.py](static_ring.py) | steady state of one ring: optics on a temperature grid, heat balance, resonance orders and the lock point of an ideal settled controller |
| [buffers.py](buffers.py) | writable array copies for the compiled kernels, the cached packed plant, and a parabolic peak refinement |
| [bank.py](bank.py) | ring-to-ring DC thermal gain matrices and the line powers that reach each ring along the bus |
| [operating_point.py](operating_point.py) | heater powers and codes that hold every ring of the bank at its lock point, crosstalk included |
| [spectrum.py](spectrum.py) | laser sweeps: notch position, depth, width and loaded Q, with or without optical self-heating |
| [heater.py](heater.py) | notch depth, resonance shift and heater power per FSR against bench heater voltage, the cold resonance offset, and the shift against junction bias |
| [electro_optic.py](electro_optic.py) | small-signal EO bandwidth, monitor responsivity range and laser line statistics |
| [modulation.py](modulation.py) | apparent thermal sensitivity at a fixed heater code, and the relOMA maps against bias and ambient |
| [fixed_code.py](fixed_code.py) | loop-open relOMA against ambient at one fixed heater drive |
| [aggressor.py](aggressor.py) | the calibrated on-die aggressor and the temperature rise it causes at every ring and heater resistor |
| [channel_spacing.py](channel_spacing.py) | the aggressor trajectory in printed degC, the distance of other resonance orders to other lines, and the own-heater order-hop margin |
| [stabilization.py](stabilization.py) | heater codes the loop holds under the aggressor or an ambient sweep, and the bistability sweep |
| [tracking.py](tracking.py) | monitor current at the lock point, and the adapter that runs a lock through the time-domain engine |
| [feasibility.py](feasibility.py) | runs listed causal controllers against the aggressor and reports the monitor error band |
| [offline.py](offline.py) | reads saved mode-solver and thermal-solver results for the published third-party geometries |

`inputs.py`, `ring_setup.py` and `offline.py` hold no equations. `offline.py` returns stored values (group index, confinement, thermal time constants in us) from the extraction artefacts or a blocked result when they are absent. The one constant in `inputs.py` is `LM_DLAMBDA_DT_M_PER_K` $`= 15\ \mathrm{GHz/K} \cdot (1310\ \mathrm{nm})^2 / c = 85.86\ \mathrm{pm/K}`$.

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`T`$, $`T_\mathrm{base}`$, $`T_H`$, $`T_\mathrm{PD}`$ | ring, stage, heater-resistor and monitor-PD temperature | K |
| $`P_\mathrm{in}`$ | power of the probe line at the ring | W |
| $`P_h`$, $`P_\mathrm{abs}`$, $`P_j`$, $`P_d`$ | heater power, absorbed optical heat, junction heat, driver heat | W |
| $`Z_{xy}`$ | DC thermal gain from source $`x`$ (h heater, o optical, j junction, d driver) to observer $`y`$ (r ring, h heater resistor, p monitor PD) | K/W |
| $`a_r`$, $`a_h`$ | aggressor rise at the ring and at the heater resistor (`agg_r`, `agg_h`) | K |
| $`\theta_0, \theta_1`$ | through power fraction at NRZ level 0 and 1 | 1 |
| $`D_0, D_1`$, $`A_0, A_1`$ | drop fraction and absorbed-heat fraction at each level | 1 |
| $`\rho`$ | probability of level 1 (0 for CW) | 1 |
| $`u`$ | normalized heater drive, or volts for a bench voltage source | 1 or V |
| $`s(T)`$ | resonance shift per kelvin at fixed bias | m/K |
| $`\lambda_\mathrm{res}`$, $`T_\mathrm{ref}`$ | cold resonance wavelength and its reference temperature | m, K |
| $`w`$ | loaded linewidth in ring-temperature units | K |

## heater_drive.py

| Function | What it computes |
| --- | --- |
| `_physics_r_heater` | heater resistance $`R(T_H) = R_0\,(1 + \alpha\,(T_H - T_{R0}))`$, with cold resistance $`R_0`$ (ohm), TCR $`\alpha`$ (1/K) and its reference temperature $`T_{R0}`$ |
| `physics_u_from_power` | inverse driver law at $`R(T_H)`$: voltage drive $`u = \sqrt{P_h R}/V_\mathrm{FS}`$ (bench source: $`V_\mathrm{FS} = 1`$, so $`u`$ is in V), current drive $`u = \sqrt{P_h / R}/I_\mathrm{FS}`$, power drive $`u = P_h / P_\mathrm{FS}`$. The square-root laws are continued as odd functions for $`P_h < 0`$ |
| `physics_power_from_u` | heater power at drive $`u`$ with the TCR solved implicitly (`electrical.solver_static_heater_balance`), using the heater's own gain $`Z_{hh}`$ and the driver compliance |
| `validation_compliance_ok` | $`\sqrt{\max(P_h, 0)\,R(T_H)} \le V_\mathrm{comp}`$ |
| `physics_code_to_u` | drive of a DAC code through the realized transfer (bit errors and the integral nonlinearity bow), linear between codes |
| `physics_u_to_code` | inverse transfer as a fractional code, through the running maximum of $`u`$ over the codes so it stays single-valued |

## static_ring.py

| Function | What it computes |
| --- | --- |
| `StaticRing.physics_optics` | through, drop and intrinsic-loss fractions of the exact ring response at each wavelength, temperature and bias level: $`\theta = \lvert t \rvert^2`$, $`D = \lvert d \rvert^2`$, and absorbed heat $`A = \eta \cdot \mathrm{loss}`$ with $`\eta`$ the heat fraction. Phase, amplitude and couplings come from `phase.physics_evaluate_ring_optical_inputs` |
| `StaticRing.physics_junction_shift_m` | resonance shift $`\Delta\lambda_j(V)`$ of the junction alone at reverse bias $`V`$, at $`T_\mathrm{ref}`$, relative to the reference bias |
| `StaticRing.physics_s_at` | $`s(T) = s_0\,(1 + \beta\,(T - T_0))`$ |
| `StaticRing.physics_thermal_shift_m` | integral of $`s`$ from $`T_\mathrm{ref}`$: $`\Delta\lambda_\mathrm{th}(T) = s_0 \left[(T - T_\mathrm{ref}) + \tfrac{\beta}{2}\left((T - T_0)^2 - (T_\mathrm{ref} - T_0)^2\right)\right]`$ |
| `StaticRing.solver_t_for_shift` | inverse of that law on the positive-slope branch, returned as an absolute temperature |
| `StaticRing._physics_phase_at` | round-trip phase $`\phi_\mathrm{cold}(\lambda)`$ at $`T_\mathrm{ref}`$ and the reference bias |
| `_physics_order_phase_error`, `StaticRing.solver_order_offset_m` | cold position of order $`m + k`$ minus $`\lambda_\mathrm{res}`$: the root of $`\phi_\mathrm{cold}(\lambda) - 2\pi (m + k) = 0`$ within 0.4 FSR of $`\lambda_\mathrm{res} - k \cdot \mathrm{FSR}`$, with $`m = \mathrm{round}(\phi_\mathrm{cold}(\lambda_\mathrm{res}) / 2\pi)`$. Positive $`k`$ is bluer |
| `StaticRing.solver_t_res` | ring temperature that puts order $`m + k`$ on the laser: the $`T`$ with $`\Delta\lambda_\mathrm{th}(T) = \lambda - \lambda_\mathrm{res} - \Delta\lambda_k - \Delta\lambda_j(V)`$ |
| `_physics_fsr_m` | free spectral range in wavelength, $`\mathrm{FSR}_\lambda = \lambda_\mathrm{res}^2\,\mathrm{FSR}_\mathrm{Hz} / c`$ |
| `StaticRing.physics_linewidth_k` | loaded linewidth in temperature units, $`w = \lambda_\mathrm{res} / (Q_L\, s(T))`$ |
| `StaticRing.physics_nrz_levels` | the two reverse-bias levels of the datapath swing around the DC bias (`electrical.physics_binary_voltage_levels_row`) |
| `StaticRing.physics_data_heat` | junction $`C V^2`$ heat and driver heat of random NRZ data at the swing $`V_1 - V_0`$, with the series resistance taken as the mean of the two levels (`electrical.physics_switching_heat_row`) |
| `StaticRing.physics_monitor_current_a` | monitor photocurrent $`I_\mathrm{mon} = I_\mathrm{signal} + I_\mathrm{dark}`$ for a drop power, bus power and PD temperature (`sensing.MonitorHw`) |
| `StaticRing.physics_other_lines_terms` | heat and drop power from every other TX line $`l`$: $`\sum_l P_l\,[\rho A_1 + (1 - \rho) A_0]`$ and the same sum with $`D`$ |
| `StaticRing.physics_heat_balance` | heater power and drive that sustain each grid temperature (below) |
| `StaticRing.physics_state_grid` | optics plus heat balance on a temperature grid. When the loss depends on heater temperature it starts from $`T_H = T + (Z_{hh}/Z_{hr} - 1)(T - T_\mathrm{base})`$ and repeats the optics at the solved $`T_H`$ |
| `StaticRing.physics_lock` | lock point of an ideal settled controller on a grid of `span_linewidths` $`\cdot\, w`$ each side of resonance (rules below) |
| `StaticRing.helper_first_order` | the order whose crossing temperature is lowest among those at or above the heater-off ring temperature |

`StaticRing.physics_heat_balance` uses temperature as the independent variable, so the required heater power is explicit:

```math
\begin{aligned}
P_\mathrm{abs}(T) &= P_\mathrm{in}\,[\rho A_1(T) + (1 - \rho) A_0(T)] + P_\mathrm{abs,other} \\
P_h(T) &= \frac{T - T_\mathrm{base} - Z_{or} P_\mathrm{abs} - Z_{jr} P_j - Z_{dr} P_d - a_r}{Z_{hr}} \\
T_H(T) &= T_\mathrm{base} + Z_{hh} P_h + Z_{oh} P_\mathrm{abs} + Z_{jh} P_j + Z_{dh} P_d + a_h \\
T_\mathrm{PD}(T) &= T_\mathrm{base} + Z_{hp} P_h + Z_{op} P_\mathrm{abs} + Z_{jp} P_j + Z_{dp} P_d \\
\mathrm{relOMA}(T) &= \lvert \theta_1 - \theta_0 \rvert
\end{aligned}
```

The drive $`u(T)`$ follows from `physics_u_from_power` at $`T_H`$. relOMA is OMA divided by $`P_\mathrm{in}`$ at the through port.

`StaticRing.physics_lock` rules, each read at a fractional grid index by linear interpolation:

- `peak`: maximum of the level-averaged drop $`\rho D_1 + (1 - \rho) D_0`$, refined by a parabola.
- `resonance`: $`T = T_\mathrm{res}`$.
- `half_max`, `fraction`: the first point on the chosen flank where the drop falls to $`f \cdot \mathrm{peak}`$ ($`f = 0.5`$ for `half_max`). The hot flank has the laser blue of the resonance.
- `oracle`: maximum of $`\lvert \theta_1 - \theta_0 \rvert`$, restricted with `stable_only` to points where $`du/dT > 0`$.

A point is stable at fixed drive where the required drive rises with ring temperature, $`du/dT > 0`$. The reported detuning is line minus resonance: $`\lambda - (\lambda_\mathrm{res} + \Delta\lambda_k + \Delta\lambda_\mathrm{th}(T_\mathrm{lock}) + \Delta\lambda_j(V_\mathrm{mid}))`$. Note the sign is opposite to the detuning in `oracle.py`.

## buffers.py

| Function | What it computes |
| --- | --- |
| `_helper_refine_argmax` | vertex of the parabola through the largest sample and its neighbours, $`i + \tfrac12 (y_{i-1} - y_{i+1}) / (y_{i-1} - 2 y_i + y_{i+1})`$, used only when the second difference is negative |

## bank.py

| Function | What it computes |
| --- | --- |
| `physics_bank_gains` | the $`N \times N`$ DC gain matrices $`Z_{xy}`$ of one world; element $`[i, j]`$ maps source ring $`j`$ to observer ring $`i`$, so the off-diagonal elements are thermal crosstalk |
| `_physics_bus_segment_t2` | power transmission of one bus segment, $`\exp(-\alpha_\mathrm{bus} L)`$ with bus loss $`\alpha_\mathrm{bus}`$ (1/m) and ring spacing $`L`$ (m); 1 when the spacing is not given |
| `physics_bus_line_powers` | line powers at each ring from one forward pass along the bus order: after each ring the lines are multiplied by $`\rho\theta_1 + (1 - \rho)\theta_0`$ at that ring's temperature, and by the segment transmission before the next ring |

## operating_point.py

| Function | What it computes |
| --- | --- |
| `_solver_bank_codes` | heater powers and codes that hold all rings at their lock points for every time sample (below) |
| `_helper_code_stats` | per lane, swing $`= \max_t c - \min_t c`$; lane offsets $`= \max - \min`$ over lanes of the per-lane maxima and of the minima; code range $`= [\min, \max]`$ over all lanes |

`_solver_bank_codes` locks the rings in bus order, each seeing the lines left by the rings upstream, then solves the crosstalk-coupled balance with the matrices of `physics_bank_gains`:

```math
\begin{aligned}
\mathbf{Z}_{hr}\,\mathbf{P}_h &= \mathbf{T}_\mathrm{lock} - T_\mathrm{base} - \mathbf{Z}_{or}\mathbf{P}_\mathrm{abs} - \mathbf{Z}_{jr}\mathbf{P}_j - \mathbf{Z}_{dr}\mathbf{P}_d - \mathbf{a}_r \\
\mathbf{T}_H &= T_\mathrm{base} + \mathbf{Z}_{hh}\mathbf{P}_h + \mathbf{Z}_{oh}\mathbf{P}_\mathrm{abs} + \mathbf{Z}_{jh}\mathbf{P}_j + \mathbf{Z}_{dh}\mathbf{P}_d + \mathbf{a}_h
\end{aligned}
```

Powers become codes through `physics_u_from_power` and `physics_u_to_code`. A sample is flagged infeasible when $`P_h < 0`$, $`u > 1`$ or the compliance voltage is exceeded.

## spectrum.py

| Function | What it computes |
| --- | --- |
| `_solver_relax` | ring temperature at a fixed drive $`u_0`$: from a starting grid index, walk with the sign of $`g(T) = u_0 - u(T)`$ to the first sign change and interpolate the root linearly. Used for every sweep with self-heating, so the result depends on the sweep direction |
| `_physics_dbm_to_w` | $`P = 10^{-3} \cdot 10^{P_\mathrm{dBm}/10}`$ W; a missing power means $`P_\mathrm{in} \to 0`$ |
| `_physics_ring_temps_from_drive` | without light or data heat, $`T = T_\mathrm{base} + Z_{hr} P_h`$ and $`T_H = T_\mathrm{base} + Z_{hh} P_h`$, with $`P_h`$ from `physics_power_from_u` |
| `_physics_notch` | one low-power through notch (below) |
| `_physics_through_at` | level-0 through fraction $`\theta_0(\lambda)`$ at one wavelength, with ring temperature, heater temperature and bias held (one point of `StaticRing.physics_optics`); `_physics_notch` minimizes it |
| `_physics_through_minus_level` | $`\theta_0(\lambda) - \mathrm{level}`$; its two roots are the crossings used by `_physics_notch_width` |
| `_physics_notch_width` | full width between the two wavelengths where the through transmission crosses a given level, each found by root search |
| `_physics_laser_sweep` | quasi-static laser sweep at fixed drive: at each wavelength the ring temperature is the `_solver_relax` root continued from the previous wavelength, and through and drop are interpolated there |
| `_physics_dip_at_power` | through minimum of the swept thermal triangle at power: a coarse sweep over the cold notch plus the largest drag $`s(T_\mathrm{cold} + Z_{or} P_\mathrm{in}) \cdot Z_{or} P_\mathrm{in}`$, then a fine sweep around the minimum |
| `_physics_resonance_position` | measured resonance: the cold notch minimum for $`P_\mathrm{in} \to 0`$, else the swept dip |
| `physics_loaded_q_from_3db_width` | CAL-1: loaded Q of the plant's own topology, with the other topology and the 3 dB width as variants |

`_physics_notch` samples the level-0 through transmission across half an FSR each side, refines the minimum $`\lambda_\mathrm{min}`$ by bounded minimization, and reads:

```math
\begin{aligned}
\mathrm{ER} &= 10 \log_{10}\!\left(\theta_\mathrm{max} / \theta_\mathrm{min}\right) \quad \text{(extinction ratio, dB)} \\
\mathrm{FWHM} &= \text{full width at } \theta = \tfrac12 (\theta_\mathrm{max} + \theta_\mathrm{min}) \quad \text{(linewidth at half depth, m)} \\
\mathrm{FWHM}_{3\,\mathrm{dB}} &= \text{full width at } \theta = \tfrac12 \theta_\mathrm{max} \\
Q_L &= \lambda_\mathrm{min} / \mathrm{FWHM}
\end{aligned}
```

At a stated power `physics_loaded_q_from_3db_width` reads the width on the swept triangle instead, as the span of coarse samples at or below half depth.

## heater.py

The heater is a bench voltage source with the TCR solved. Sweeps are at $`P_\mathrm{in} \to 0`$ unless a power is given.

| Function | What it computes |
| --- | --- |
| `physics_notch_er_vs_heater_v` | CAL-2, VAL-2a/b: notch depth $`10 \log_{10}(\theta_\mathrm{max}/\theta_\mathrm{min})`$ at each heater voltage, for the add-drop and all-pass topologies |
| `_physics_resonance_shift_curve`, `physics_resonance_vs_heater_v` | CAL-4: $`\Delta\lambda(V) = \lambda_\mathrm{min}(V) - \lambda_\mathrm{min}(V_\mathrm{rel})`$ in nm |
| `physics_tuning_range_at_v` | VAL-1: the same shift at one voltage (default 1.5 V relative to 0 V) |
| `physics_cold_resonance_offset` | CAL-7: $`\lambda_\mathrm{line} - \lambda_\mathrm{min}`$ in nm; positive means the resonance is blue of the line |
| `_physics_notch_position`, `_physics_notch_position_minus_target`, `physics_heater_power_per_fsr` | CAL-3a/b: the voltage $`V_\mathrm{FSR}`$ at which the order-$`m`$ minimum reaches the cold position of the next redder order, $`\lambda_{\mathrm{min},m}(V_\mathrm{FSR}) = \lambda_{m-1}`$, found by root search on 0 to 5 V, and the heater power $`P_\mathrm{FSR} = P_h(V_\mathrm{FSR})`$; median or mean over worlds and rings |
| `physics_resonance_shift_vs_bias` | CAL-5: $`\Delta\lambda(V) = \lambda_\mathrm{min}(V) - \lambda_\mathrm{min}(0)`$ in pm against reverse bias, heater at 0 V. At measurement power the minimum is read on a red sweep, so the shift includes the change in self-heating; $`P_\mathrm{in} \to 0`$ is the variant without it |

The folder has no separate tuning-efficiency number: the heater response is reported as the shift against voltage and the power per FSR above.

## electro_optic.py

| Function | What it computes |
| --- | --- |
| `_physics_tcmt_through` | through transmission of the notch in temporal coupled-mode theory, $`\theta(\Delta) = \lvert 1 - \kappa_e / (j\Delta + \kappa/2) \rvert^2`$ |
| `_physics_negative_tcmt_through_slope` | $`-\lvert d\theta/d\Delta \rvert`$ by central difference with step $`10^{-6}\kappa`$; its minimum gives the `max_slope` detuning |
| `_physics_tcmt_through_minus_level` | $`\theta(\Delta) - \mathrm{level}`$; its root gives the `half_depth` detuning, $`\theta = \tfrac12(\theta(0) + 1)`$ |
| `_physics_eo_response` | index-only small-signal response of the through port times the junction RC low-pass (below) |
| `_physics_eo_waveform` | the same read-out from `mrm.waveform.physics_eo_bandwidth`, which adds loss modulation, $`C_j(V)`$ and the driver output resistance; laser at $`x = 2\Delta/\kappa = 1/\sqrt{3}`$ (`max_slope`) or 1 (`hwhm`, `half_depth`) |
| `_physics_bias_response_row` | one response row at one bias: `_physics_eo_waveform` for the `waveform` method, else `_physics_eo_response` with the driver resistance as source resistance (0 ohm when not given), renamed to the same keys with linewidth $`\kappa / 2\pi`$ (Hz) and $`x = 2\Delta/\kappa`$ |
| `_physics_predicted_bandwidth` | from those rows, the bandwidth at one bias in GHz, $`\mathrm{BW} / 10^9`$, or the ratio $`\mathrm{BW}(V_2)/\mathrm{BW}(V_1)`$ |
| `physics_eo_bandwidth_at_bias` | CAL-10, VAL-3a/b: the 3 dB bandwidth in GHz at one bias, or the ratio $`\mathrm{BW}(V_2)/\mathrm{BW}(V_1)`$ |
| `physics_pd_responsivity` | CAL-11: $`[\min, \max]`$ of the sampled monitor responsivity (A/W) over worlds and rings |
| `physics_laser_line_statistics` | CAL-12a-d: static error $`(f_\mathrm{line} - f_\mathrm{grid})/10^9`$ in GHz as the largest absolute value or the quartiles; 24 h wavelength drift $`\max \lvert \Delta f \rvert \lambda^2 / c`$ in nm; 24 h power drift $`\max \lvert 10^{\Delta_\mathrm{dB}/10} - 1 \rvert \cdot 100`$ in percent |

`_physics_eo_response`. Rates are in rad/s: $`\kappa = \kappa_i + \kappa_e + \kappa_d`$ is the total energy decay rate (so the linewidth is $`\kappa / 2\pi`$ in Hz), $`\kappa_e`$ the bus coupling rate, $`\Delta = \omega_\mathrm{laser} - \omega_\mathrm{res}`$ the detuning and $`\Omega = 2\pi f`$ the modulation frequency. For input amplitude 1 and unit resonance-frequency modulation:

```math
\begin{aligned}
A_0 &= \frac{-j\sqrt{\kappa_e}}{j\Delta + \kappa/2}, \qquad t_0 = 1 - j\sqrt{\kappa_e}\,A_0 \\
A_\pm &= \frac{j A_0 / 2}{\pm j\Omega + j\Delta + \kappa/2} \\
H_\mathrm{opt}(\Omega) &= 2\left[c\,A_+ + \overline{c\,A_-}\right], \qquad c = \overline{t_0}\,(-j\sqrt{\kappa_e}) \\
H(\Omega) &= \frac{H_\mathrm{opt}(\Omega)}{1 + j\Omega\,(R_s + R_\mathrm{source})\,C_j}
\end{aligned}
```

The bandwidth is the first frequency where $`20\log_{10}\lvert H/H_0 \rvert = -3`$ dB, interpolated linearly in dB, with $`H_0`$ taken at the first frequency of the grid (1 MHz in the replica). The detuning rule is `max_slope`, `hwhm` ($`\Delta = \kappa/2`$) or `half_depth`.

## modulation.py

| Function | What it computes |
| --- | --- |
| `_solver_fixed_drive_track` | ring temperature along a slow path at a fixed drive. At $`P_\mathrm{in} \to 0`$: $`T = T_\mathrm{base} + a_r + Z_{hr} P_h(u_0)`$. At power: the `_solver_relax` root of $`u_0 - u(T)`$, continued from the cold side |
| `physics_apparent_shift_fixed_code` | CAL-6: apparent thermal sensitivity at a fixed DAC code (below) |
| `_physics_decibels` | $`10 \log_{10}(\max(x, 0))`$; NaN stays NaN |
| `_physics_lock_map` | relOMA $`= \lvert \theta_1 - \theta_0 \rvert`$ at the lock point for every bias and ambient. A point counts only where $`P_h \ge 0`$, $`u \le 1`$, the compliance holds and, with `stable_only`, $`du/dT > 0`$. `oracle` takes the maximum relOMA; `setpoint_lock` takes drop $`= f \cdot \mathrm{peak}`$ on the hot flank |
| `_helper_first_crossing` | first $`x`$ where $`y`$ falls through a level, by linear interpolation between samples |
| `_physics_contour_offsets` | offsets in K below and above the peak ambient where the relOMA curve in dB first falls to each contour level |
| `_physics_evaluate_map_output`, `physics_reloma_map` | CAL-14, VAL-4a/b/c, VAL-5, BND-4: read-outs of the map in dB (below) |

`physics_apparent_shift_fixed_code`. The code is the integer code that puts the cold resonance on the line at the first temperature, $`P_{h0} = (T_\mathrm{lock} - T_0)/Z_{hr}`$, and is then held. Along the path,

```math
\mathrm{apparent} = \frac{\lambda_\mathrm{res}(T_\mathrm{end}) - \lambda_\mathrm{res}(T_\mathrm{start})}{T_\mathrm{rep,end} - T_\mathrm{rep,start}}, \qquad \lambda_\mathrm{res}(T) = \lambda_\mathrm{res} + \Delta\lambda_\mathrm{th}(T)
```

in pm/K. On the ambient path the reported temperature $`T_\mathrm{rep}`$ is the stage temperature. On the aggressor path the ring rises by $`x`$, the heater resistor by $`k x`$ with $`k`$ the DC ratio from `aggressor.py`, and $`T_\mathrm{rep} = T_0 + f_\mathrm{ref}\,x`$ with $`f_\mathrm{ref}`$ = `ring.thermal.reference_rise_frac`.

`physics_reloma_map` outputs, with $`y = 10\log_{10}(\mathrm{relOMA})`$ on the map:

- `level_db` (CAL-14): mean of $`y`$ over the bias and temperature window.
- `contour_bias_v` (VAL-4a/b): first bias, scanning 1.0 to 4.0 V in 0.025 V steps, where $`y`$ falls to the contour level.
- `spread_db` (VAL-4c): $`\max y - \min y`$ over the map.
- `max_variation_over_t_at_fixed_bias_db` (BND-4): $`\max_V\,(\max_T y - \min_T y)`$.
- `contour_offsets` (VAL-5): the offsets of `_physics_contour_offsets` on the loop-open curve of `fixed_code.py`, sampled every `sample_step_k`.

## fixed_code.py

| Function | What it computes |
| --- | --- |
| `_physics_balance_at_base` | required drive $`u(T)`$ and relOMA on the temperature grid at one ambient, cached |
| `_physics_fixed_drive_curve` | relOMA and ring temperature against ambient at a fixed drive, by `_solver_relax` continued along the sweep (up from cold, or down from hot) |
| `_physics_peak_ambient`, `_physics_peak_ambient_offset` | ambient of the relOMA peak of that curve (parabola refined), and its distance from `align_peak_c` |
| `_physics_drive_on_line` | drive that puts the resonance on the line at one ambient without self-heating: $`P_h = (T_r - T_b - Z_{jr} P_j - Z_{dr} P_d)/Z_{hr}`$, inverted through the driver law at $`T_H = T_b + Z_{hh} P_h + Z_{jh} P_j + Z_{dh} P_d`$ |
| `_physics_fixed_code_open_loop` | VAL-5 curve: the drive $`u_0`$ is the root of (peak ambient minus `align_peak_c`), bracketed by the on-line drives 10 degC beyond each end of the sweep. It also runs the opposite sweep and reports the hysteresis window where the two branches differ by more than $`0.05\,w`$ |

## aggressor.py

| Function | What it computes |
| --- | --- |
| `_physics_aggressor_heater_to_ring_ratio` | $`k = G_{\mathrm{heater},\,\mathrm{agg}} / G_{\mathrm{ring},\,\mathrm{agg}}`$, the heater-resistor rise per kelvin of ring rise from the aggressor, from the DC gain matrix $`G`$ |
| `_physics_aggressor_rises` | rise at every ring and heater-resistor observer over the last of `n_periods` periods, from a first-order-hold simulation of the thermal system driven by the calibrated aggressor power (`thermal.physics_simulate_temperature_history`), with $`t = 0`$ at the target cusp |

## channel_spacing.py

| Function | What it computes |
| --- | --- |
| `_physics_victim_trajectory_c` | victim rise $`x(t)`$ in periodic steady state, converted to printed degC: resonance referencing $`y = T_\mathrm{base} + \Delta\lambda(x)/s_\mathrm{ref}`$ with $`\Delta\lambda`$ the model's thermal shift law and $`s_\mathrm{ref}`$ = 85.86 pm/K; temperature referencing $`y = T_\mathrm{base} + f_\mathrm{therm}\,x`$ |
| `physics_aggressor_trajectory` | CAL-13a: that trajectory over one period. CAL-13b: the printed rate, $`(\max y - \min y)/P`$ for `delta_t_per_period` or $`(\max y - \min y)/t_\mathrm{rise}`$ for `one_sided_sawtooth`, in K/s |
| `_physics_min_order_distance`, `physics_adjacent_order_penalty` | BND-1: for every other resonance order $`o`$ of a ring locked on its own line, $`d = \min_l \lvert f_l - f_o \rvert / \mathrm{FWHM}_o`$ over the other TX lines $`l`$, with $`\mathrm{FWHM}_o = (\kappa_i + \kappa_e + \kappa_d)/2\pi`$ at the order's wavelength; the result is the smallest $`d`$. Orders are where the cold round-trip phase crosses $`2\pi \cdot \mathrm{integer}`$, and the comb translates rigidly |
| `_physics_own_heater_margins`, `physics_order_hop_margin` | BND-2: resonance shift supplied by a ring's own heater at the hot end, $`\Delta\lambda_\mathrm{th}(T_\mathrm{lock}) - \Delta\lambda_\mathrm{th}(T_\mathrm{lock} - Z_{hr,nn} P_n)`$ in nm; worst lane. Negative means the heater would have to cool the ring |

## stabilization.py

| Function | What it computes |
| --- | --- |
| `_physics_hypothesis_codes`, `physics_stabilizer_code_vs_t` | CAL-9a/b/c: the `_helper_code_stats` of the bank codes over one aggressor period, median over sampled dies, per driver-law and full-scale hypothesis. VAL-6: excursion $`= \mathrm{mean}_\mathrm{lanes}\,[c(T_\mathrm{lo}) - c(T_\mathrm{hi})]`$ for an ambient sweep with the order held |
| `_physics_stabilizer_dynamic` | the same excursion from an engine run with an ambient step at half the duration: median code before the step minus median code after settling, mean over lanes |
| `_physics_largest_jump` | the largest step of ring temperature between consecutive drive steps; it is a jump when it exceeds $`w/4`$, located at the mid drive of that step |
| `physics_bistability_sweep` | slow heater sweeps up and down with the laser parked on the line, each by `_solver_relax`. Bistable when the up jump is at a higher drive than the down jump; hysteresis $`= u_\mathrm{up} - u_\mathrm{down}`$, also in codes and mW. The detail adds the Lorentzian bistability ratio $`s(T_\mathrm{res})\, Z_{or} \cdot P_\mathrm{in} A_0 / (\tfrac12 F \lambda_\mathrm{res}/Q_L)`$, with $`F`$ = `BISTABILITY_FACTOR` in `mrm/plant/lorentzian.py`; a ratio above one permits bistability |

## tracking.py

| Function | What it computes |
| --- | --- |
| `_physics_locked_current`, `physics_monitor_current_at_lock` | CAL-8: monitor current $`I_\mathrm{signal} + I_\mathrm{dark}`$ in uA at the lock point (`half_max`, `peak` or `oracle`), with every line on and every ring locked, the dark current at the PD temperature of the locked state; the ring alone on its line is a variant |
| `_physics_dynamic_lock` | runs every ring through the time-domain engine from the quasi-static warm start of `_solver_bank_codes` and returns the recorded traces and factory setpoints |

## feasibility.py

| Function | What it computes |
| --- | --- |
| `physics_aggressor_feasibility` | BND-3a/b: for each listed controller, the victim's monitor current $`I`$ over the last aggressor period against its setpoint $`I_\mathrm{sp}`$: band $`[(\min I - I_\mathrm{sp})/I_\mathrm{sp},\ (\max I - I_\mathrm{sp})/I_\mathrm{sp}] \cdot 100`$ in percent, or $`[\min I - I_\mathrm{sp},\ \max I - I_\mathrm{sp}]`$ in uA. The reported band is the one with the smallest miss from the target band, then the narrowest |

## offline.py

These three read saved solver results from `mrm/data/extracted` and compute nothing. Each returns a blocked result when its file or entry is absent.

| Function | What it returns |
| --- | --- |
| `physics_mode_solve_published_geometry` | VAL-7a/b, from `modes_decea2019.json`: the group index at the outer radius (variant: at the centreline), or the Si energy fraction (variant: the Robinson $`dn_\mathrm{eff}/dn_\mathrm{Si}`$ reading of the paper's confinement) |
| `physics_self_heating_time_constant` | VAL-7c, from `thermal_val7_decea.json`: the stored self-heating time constant `tau_us` (us) |
| `physics_thermal_step_published_stack` | VAL-8a-e, from `thermal_val8_imec.json`: the stored `predicted` value of the selected target. Without a target the entry is chosen by output, observer and undercut. VAL-8e is two time constants (us) with their shares |

