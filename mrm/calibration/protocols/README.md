# protocols

One file per measurement family. Each builds the list of `Problem` objects for a group: the free parameters with their prior ranges, the hypotheses, and a `predict` function that applies the trial parameters to a preset and runs the matching simulated measurement (replica) from `mrm.validation.replicas`. Look here to see what a fit is allowed to change and which measurement it is compared with. The fits themselves live in [../fitting/](../fitting/README.md); the cost is described in [the parent README](../README.md).

Terms used on this page:

- Bench is the Lightmatter 2025 single-ring test device (preset `lightmatter_2025_single_ring_test_device`). Bank is the Lightmatter 2026 eight-ring transmitter (preset `lightmatter_2026_eight_ring_transmitter`), the default device.
- `CAL-n` is the ID of a calibration target in [../../validation/targets/](../../validation/targets/README.md).
- A thermo-optic world is one choice of the preset's `uncertainty.thermo_optic` entry: `H_solver` (the nominal, a tuning slope that rises with temperature) or `H86` (a constant 86 pm/K).
- FSR is the free spectral range, EO is electro-optic, and relOMA is the optical modulation amplitude divided by the input power.

## Files

| File | What it does |
| --- | --- |
| [\_\_init\_\_.py](__init__.py) | package comment only |
| [inputs.py](inputs.py) | preset names, the leaf paths the groups fit, and `Context`, which applies earlier fitted values (and widened leaf ranges) to a preset |
| [heater.py](heater.py) | CAL-3a, CAL-3b, CAL-4: heater power per FSR, cold resistance, droop |
| [coupling.py](coupling.py) | CAL-1, CAL-2: loaded Q, coupling branch, extinction mechanism |
| [junction.py](junction.py) | CAL-7 cold offset, CAL-5 bias tuning, CAL-10 EO bandwidth |
| [monitor.py](monitor.py) | CAL-8: monitor gain at the lock point |
| [modulation.py](modulation.py) | CAL-14: relOMA against drive swing, and the drive scan |
| [dac.py](dac.py) | CAL-9a, CAL-9b, CAL-9c: heater code statistics of one die |
| [laser.py](laser.py) | CAL-12b: laser line error population |

## What each protocol fits

| Group | Targets | Preset | Model (replica) | Free leaves, prior range | Hypotheses |
| --- | --- | --- | --- | --- | --- |
| heater | CAL-3a, CAL-3b, CAL-4 | bench | `physics_heater_power_per_fsr`, `physics_resonance_vs_heater_v` | $`P_\mathrm{FSR}`$ 24.9 to 37 mW, $`R_0`$ 35 to 58 ohm, heater self ratio 1 to 4 | thermo-optic world (`H_solver`, `H86`) times droop transfer (`same_rth_heater`, `same_ratio`) |
| coupling_er | CAL-1, CAL-2 | bench | `physics_loaded_q_from_3db_width`, `physics_notch_er_vs_heater_v` | $`Q_L`$ 2600 to 4200, `alpha_other` 0 to 30 dB/cm, one mechanism coefficient | branch (under, over) times mechanism (dispersion, ring_t_loss, heater_t_loss) times instrument floor (off, on) |
| offset | CAL-7 | bench | `physics_cold_resonance_offset` | resonance offset 5 to 10 nm | `cold_cavity` |
| junction | CAL-5 | bench | `physics_resonance_shift_vs_bias` | efficiency at 0 V, 50 to 95 pm/V | input power +4 dBm, or $`P_\mathrm{in} \to 0`$ |
| eo | CAL-10 | bench | `physics_eo_bandwidth_at_bias` | $`R_s`$ 15 to 390 ohm (log), $`C_j(0)`$ 6 to 30 fF (log) | `rs_free`, `c_free`, `both_free` |
| monitor | CAL-8 | bank | `physics_monitor_current_at_lock` | gain scale 0.5 to 2 (log) | lock set-point `half_max`, `peak`, `oracle` |
| modulation_depth | CAL-14 | bank | `physics_reloma_map` | drive swing 0.9 to 2.6 V | lock mode `oracle`, `setpoint_lock` |
| dac | CAL-9a, CAL-9b, CAL-9c | bank | `validation_heater_codes` | heater full-scale 1.4 to 1.8 V, per-ring sigma scale 0 to 1.5 | thermo-optic world (`H_solver`, `H86`) times aggressor referencing (temperature, resonance) |
| laser | CAL-12b | bank | `physics_laser_line_statistics` | line offset -20 to 20 GHz, sigma scale 0.25 to 2 (log) | `gaussian_die_plus_line` |

Nuisance parameters are fitted but never written to a preset: the swept device's own $`P_\mathrm{FSR}`$ and resistance ratio (heater), the instrument notch floor 28 to 60 dB (coupling_er), and the measured die's resonance offset 5 to 10 nm (dac).

## inputs.py

No math. `Context.assembly_device` layers the overrides in this order: earlier device leaves, earlier bank-only leaves (never on the bench or a preset derived from it), then the trial values. `io_write_range_preset` writes a scratch child preset that only widens the allowed range of some leaves.

## heater.py

The median device (CAL-3a, CAL-3b) and the voltage-swept device (CAL-4) are different devices. The swept device takes its own $`P_{\mathrm{FSR,dev}}`$ (mW) and its cold resistance $`R_{0,\mathrm{dev}} = \rho R_0`$, with $`\rho`$ the fitted resistance ratio. $`h`$ is the heater self ratio leaf.

| Function | What it computes |
| --- | --- |
| `_validation_heater_measurements` | predictions of the three targets; the swept device's self ratio is $`h_\mathrm{dev} = h \cdot P_{\mathrm{FSR,dev}} / P_\mathrm{FSR}`$ under `same_rth_heater` and $`h_\mathrm{dev} = h`$ under `same_ratio` |
| `_validation_heater_resistance_prior` | constraint residual, a Gaussian prior on the log resistance ratio: $`c = \ln \rho / \sigma_{\ln R}`$ |
| `assembly_heater_problems` | $`\sigma_{\ln R} = \sqrt{\sigma_\mathrm{die}^2 + \sigma_\mathrm{ring}^2}`$ from the preset's variation entry of the cold resistance (0.06 when it gives none); bounds of $`\rho`$ are $`e^{\pm 4 \sigma_{\ln R}}`$ |
| `_assembly_heater_diagnostics` | derived values at the fit, with $`Z`$ the heater to ring thermal impedance (K/W) and TCR the temperature coefficient of resistance: droop $`y = \mathrm{TCR} \cdot h \cdot Z`$ (1/W), $`R_\mathrm{th,H} = h Z`$, $`R_\mathrm{hot} = R_0 (1 + y P_\mathrm{FSR})`$, tuning efficiency $`\mathrm{FSR} / P_\mathrm{FSR}`$ (nm/mW) for each device |

The 14 shifts of the heater-voltage curve (CAL-4) are all differences against the same 0 V read-off, so they share one error. `CAL4_COMMON_SIGMA_NM` is that shared part:

```math
\sigma_c = \sqrt{0.04^2 - 0.03^2}\ \mathrm{nm} \approx 0.026\ \mathrm{nm}
```

It enters the likelihood as the off-diagonal covariance of the CAL-4 curve.

## coupling.py

Symbols: $`n_g`$ group index, $`\lambda`$ cold resonance wavelength (m), $`\alpha_\mathrm{rest}`$ intrinsic attenuation without `alpha_other` (1/m), $`k_d = \kappa_d / \kappa`$ drop coupler share of the total decay rate, $`x_0`$ cold 0 V coupling ratio (above 1 is over-coupled).

| Function | What it computes |
| --- | --- |
| `physics_instrument_notch_depth` | notch depth $`D`$ (dB) seen through an instrument floor $`F`$ (dB): $`D_\mathrm{seen} = -10 \log_{10}\left(10^{-D/10} + 10^{-F/10}\right)`$ |
| `CouplingConstants.physics_intrinsic_quality` | $`Q_i = \frac{2 \pi n_g}{\lambda\, \alpha_i}`$ with $`\alpha_i = \alpha_\mathrm{rest} + 10 \ln(10) \cdot \alpha_\mathrm{other}`$ ($`\alpha_\mathrm{other}`$ in dB/cm, result in 1/m) |
| `CouplingConstants.physics_cold_coupling_ratio` | $`x_0 = \frac{1/Q_L - 1/Q_i - k_d/Q_L}{1/Q_i + k_d/Q_L}`$, the through coupler rate over intrinsic plus drop rate |
| `_validation_coupling_branch` | constraint residual, a wall on the wrong side of critical coupling: $`c = \max(\ln x_0, 0) / 0.002`$ for an under-coupled hypothesis, $`c = \max(-\ln x_0, 0) / 0.002`$ for an over-coupled one ($`x_0`$ floored at $`10^{-9}`$) |
| `_solver_loss_for_coupling_ratio` | inverse of the ratio, used for start values: $`\frac{1}{Q_i} = \frac{1}{Q_L} \left( \frac{1}{1 + x_0} - k_d \right)`$, then $`\alpha_\mathrm{other} = \frac{2 \pi n_g / (\lambda Q_i) - \alpha_\mathrm{rest}}{10 \ln 10}`$ clipped to 0 to 30 dB/cm |

`_validation_coupling_measurements` predicts CAL-1 (loaded Q from the 3 dB width) and CAL-2 (notch depth against heater voltage), and passes the notch through the floor when the hypothesis has one. Each hypothesis frees one mechanism coefficient and holds the other two (loss rise with ring or heater temperature at 0, dispersion at the solver value). The dispersion bounds 0 to 0.04 1/nm are fit bounds, not a declared prior. `_assembly_coupling_diagnostics` records $`x_0`$, the branch, $`Q_i`$ and $`Q_L / Q_i`$.

## junction.py

No equations of its own; each `predict` sets one or two leaves and calls the replica.

| Function | What it sets up |
| --- | --- |
| `assembly_offset_problems` | CAL-7: the resonance offset leaf against the low-power 0 V spectrum |
| `assembly_junction_problems` | CAL-5: resonance shift at 0.8, 1.2 and 1.6 V reverse bias; the junction shape (built-in voltage, exponent) is held, only the efficiency at 0 V is free; fitted once per assumed input power |
| `assembly_eo_problems` | CAL-10: one bandwidth number fixes only the product of $`R_s`$ and $`C_j`$, so it is fitted with $`C_j(0)`$ held, with $`R_s`$ held, and with both free |

`_assembly_bandwidth_diagnostics` reports the RC pole and the optical FWHM in GHz and $`C_j`$ in fF from the replica's detail.

## monitor.py

No equations. The monitor target (CAL-8) is the monitor current at lock (15.5 uA); it identifies only the product of gain, line power and lock factor, so the lumped `gain_scale` is fitted once per assumed lock set-point.

## modulation.py

`assembly_modulation_depth_problems` fits the driver swing to the stabilized relOMA target (CAL-14) for each lock mode.

`validation_modulation_scan` is a grid scan, not a fit: relOMA against swing (0.9 to 5.5 V), against a scale on the junction efficiency, for centered and one-sided levels, and at alternative efficiencies.

| Function | What it computes |
| --- | --- |
| `_validation_drive_scan_point` | at the bias 1.075 V with NRZ levels $`V_\mathrm{lo}, V_\mathrm{hi}`$: swing $`\Delta\lambda_\mathrm{pp} = \Delta\lambda(V_\mathrm{hi}) - \Delta\lambda(V_\mathrm{lo})`$, $`\mathrm{FWHM} = \lambda_\mathrm{line} / Q_L`$, and the lumped depth $`D = \Delta\lambda_\mathrm{pp} / \mathrm{FWHM}`$ |

## dac.py

| Function | What it computes |
| --- | --- |
| `validation_heater_codes` | runs the heater-code protocol (CAL-9) on `n_dies` dies: aggressor A1 rises, bank locked at half maximum, heater codes per lane; with `uniform` every lane gets the victim ring's rise; returns the median over dies of the swing, lane offsets and code range |
| `_assembly_dac_device` | trial bank: per-ring geometry sigmas multiplied by the fitted scale, $`\sigma_\mathrm{ring} \to s\, \sigma_\mathrm{ring}`$, die-level geometry sigmas set to 0 |

The prediction is therefore the lane spread of one die, as a median over dies that differ only in their per-ring draws.

## laser.py

`_validation_line_frequency` sets the line offset and multiplies both the die and the line sigma of the line offset by one fitted scale (their ratio is held), then compares the quartiles of the sampled population (256 worlds, clipped at 20 GHz) with the line-error target (CAL-12b).
