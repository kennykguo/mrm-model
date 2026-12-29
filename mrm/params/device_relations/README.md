# device_relations

The algebraic relations that keep the ring parameters consistent. Each relation has a solver that fills the members the preset left free and a residual that checks the result. `mrm/params/relations.py` runs them in the order below on a `RelationContext`; all values are SI and broadcast over worlds and rings.

A relation needs all but one of its members to be given. Too few raises `UnderdeterminedError`. When every member is given they must agree, or `OverdeterminedError` is raised.

## Files

| File | What it does |
| --- | --- |
| [registry.py](registry.py) | `RELATIONS`: the ordered list of relations with their members, solver and residual. |
| [quantities.py](quantities.py) | Config path constants (`P_*`), the `RelationContext`, `Derivation` and `Relation` records, the two error types, and the shared residual and redundancy rules. |
| [geometry.py](geometry.py) | Geometry relation (`R3_geometry`): radius, group index and free spectral range (FSR), then length, round-trip time, mode order and the phase index. |
| [tuning_curve.py](tuning_curve.py) | The temperature law for the resonance: shift from a temperature rise, and its inverse. |
| [temperature.py](temperature.py) | Thermo-optic and heater relations (`R1_thermo_optic`, `R2_heater_efficiency`, `R2_heater_z`): index slopes from the measured tuning slope, heater efficiency, lock temperature and heater-to-ring thermal resistance. |
| [loss_budget.py](loss_budget.py) | Loss budget relation (`R4_loss_budget`): intrinsic Q and heat fraction from the four loss components. |
| [linewidth.py](linewidth.py) | Quality-factor relations (`R4_q`, `R4_heat_fraction`): the decay-rate sum, per-pass couplings, round-trip amplitude, and the heat split of the intrinsic loss. |
| [latency.py](latency.py) | Latency relation (`R5_latency`): each I/O latency in whole plant ticks. |

## Order of the solve

| Relation | Solver | Free members it can fill |
| --- | --- | --- |
| `R3_geometry` | `solver_ring_geometry` | one of radius, group index, FSR |
| `R1_thermo_optic` | `solver_thermo_optic_slopes` | the effective-index temperature slope |
| `R2_heater_efficiency` | `solver_heater_efficiency` | heater power per FSR or tuning efficiency |
| `R2_heater_z` | `solver_heater_resistance` | lock temperature, heater-to-ring thermal resistance |
| `R4_loss_budget` | `solver_optical_loss_budget` | intrinsic Q, heat fraction |
| `R4_q` | `solver_ring_linewidth` | one of the four Q values (or drop Q from the drop share) |
| `R4_heat_fraction` | `solver_absorbed_loss` | heating and non-heating loss |
| `R5_latency` | `assembly_channel_delays` | latency ticks per channel |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`R`$, $`L`$ | ring radius, circumference | m |
| $`n_g`$, $`n_\mathrm{eff}`$ | group index, effective (phase) index | 1 |
| $`\lambda_L`$ | wavelength of the ring's laser line | m |
| $`\delta_0`$ | resonance offset: line minus cold resonance | m |
| $`\lambda_{r0}`$ | cold resonance wavelength, $`\lambda_L - \delta_0`$ | m |
| $`\Delta f`$, $`\Delta\lambda`$ | FSR in frequency and in wavelength | Hz, m |
| $`m`$ | longitudinal mode order | 1 |
| $`\tau_\mathrm{rt}`$ | round-trip time | s |
| $`s_0`$, $`T_0`$, $`\beta`$ | tuning slope at its reference temperature, that temperature, fractional slope change per kelvin | m/K, K, 1/K |
| $`\alpha_L`$ | linear thermal expansion of the ring length | 1/K |
| $`P_\mathrm{FSR}`$ | heater power for one FSR of tuning | W |
| $`Z`$ | DC ring temperature rise per heater watt | K/W |
| $`Q_L, Q_i, Q_t, Q_d`$ | loaded, intrinsic, through-coupler and drop-coupler Q | 1 |
| $`x_d`$ | drop share of the total decay, $`Q_L/Q_d`$ | 1 |
| $`\alpha_i`$ | intrinsic power loss | 1/m |
| $`\eta`$ | share of the intrinsic loss that heats the ring | 1 |
| $`\omega`$ | angular frequency of the cold resonance | rad/s |

## quantities.py

| Function | What it computes |
| --- | --- |
| `validation_relative_difference` | $`\max \dfrac{\lvert a - r \rvert}{\max(\lvert r \rvert, 10^{-300})}`$ over the batch; infinity if any value is not finite, 0 for an empty batch |
| `helper_weakest_anchor` | the member with the weakest provenance; the first listed wins a tie |
| `solver_redundant_relation` | with no stated tolerance, accepts a residual $`\le 10^{-9}`$ and keeps every input; with `tolerance_rel`, requires residual $`\le`$ tolerance and recomputes the weakest member from the others |

## geometry.py

| Function | What it computes |
| --- | --- |
| `helper_frequency_anchor` | picks the given FSR with the stronger provenance (frequency on a tie); a wavelength FSR is converted with $`\Delta f = c\,\Delta\lambda / \lambda_L^2`$ |
| `solver_geometry_anchor` | the one free member: $`R = \dfrac{c}{2\pi n_g \Delta f}`$, $`n_g = \dfrac{c}{2\pi R\,\Delta f}`$, or $`\Delta f = \dfrac{c}{n_g\, 2\pi R}`$ (stored as $`\Delta\lambda = \Delta f\,\lambda_L^2/c`$ when the preset gave the FSR in wavelength) |
| `validation_geometry_residual` | largest of the errors in $`\Delta f\, n_g L / c = 1`$, $`n_\mathrm{eff,phase} L = m\,\lambda_{r0}`$ and $`L = 2\pi R`$ |

`solver_ring_geometry` solves the anchor above, then derives the rest:

```math
\begin{aligned}
L &= 2\pi R, \qquad \Delta f = \frac{c}{n_g L}, \qquad \Delta\lambda = \frac{\lambda_L^2}{c}\,\Delta f, \qquad \tau_\mathrm{rt} = \frac{n_g L}{c} \\
m &= \mathrm{round}\!\left(\frac{n_\mathrm{eff} L}{\lambda_{r0}}\right), \qquad n_\mathrm{eff,phase} = \frac{m\,\lambda_{r0}}{L}
\end{aligned}
```

The phase index replaces the configured one so that order $`m`$ sits exactly on the cold resonance; the difference is stored as `derived.optics.n_eff_correction`. An order below 1 is an error. For a device with sampled geometry, the radius and the order are held at the values of the nominal-geometry device of the same world, so the FSR follows the device's own $`n_g`$.

## tuning_curve.py

The resonance slope is linear in temperature, $`s(T) = s_0\,(1 + \beta\,(T - T_0))`$. With $`T_b`$ the starting temperature and $`x`$ the rise from it:

| Function | What it computes |
| --- | --- |
| `physics_shift_from_ring_rise` | the integral of $`s`$ over the rise: $`\Delta\lambda = s_0\left[(1 + \beta\,(T_b - T_0))\,x + \tfrac{1}{2}\beta x^2\right]`$ |
| `solver_ring_rise_from_shift` | the inverse on the positive-slope branch, with $`b = s_0(1 + \beta(T_b - T_0))`$ and $`a = \tfrac{1}{2} s_0 \beta`$: $`x = \dfrac{2\,\Delta\lambda}{b + \sqrt{b^2 + 4a\,\Delta\lambda}}`$; raises if $`b \le 0`$ or the root is not real |

When no reference temperature is passed, $`T_0 = T_b`$.

## temperature.py

| Function | What it computes |
| --- | --- |
| `solver_temperature_for_shift` | $`T = T_\mathrm{start} + x`$ with $`x`$ from `solver_ring_rise_from_shift` |
| `solver_tuning_anchor` | $`\dfrac{\partial n_\mathrm{eff}}{\partial T} = \dfrac{n_g}{\lambda_L} s_0 - n_\mathrm{eff,phase}\,\alpha_L`$, or the same identity solved for $`s_0`$ when the slope is the redundant member |
| `solver_thermo_optic_slopes` | requires $`T_0`$, $`\beta`$ and $`s_0`$, solves the first-order identity, then $`\dfrac{\partial^2 n_\mathrm{eff}}{\partial T^2} = \dfrac{n_g}{\lambda_L} s_0 \beta - n_\mathrm{eff,phase}\,\dfrac{d\alpha_L}{dT}`$ |
| `validation_tuning_residual` | error of $`\tfrac{\lambda_L}{n_g}\left(\tfrac{\partial n_\mathrm{eff}}{\partial T} + n_\mathrm{eff,phase}\alpha_L\right) = s_0`$ and of the second-order identity, the latter scaled by $`\lvert s_0 \rvert \max(\lvert\beta\rvert, 10^{-6})`$ |
| `assembly_measured_fsr_span` | the wavelength span the heater measurement covered: $`\Delta\lambda_\mathrm{meas} = \lambda_\mathrm{meas}^2\,\Delta f / c`$ at the stated reference wavelength, else $`\Delta\lambda`$ at the ring's own line |
| `solver_heater_anchor`, `solver_heater_efficiency` | tuning efficiency $`\eta_\mathrm{tune} = \Delta\lambda_\mathrm{meas} / P_\mathrm{FSR}`$ in m/W, solved for whichever of the two is free |
| `validation_heater_efficiency` | error of $`\eta_\mathrm{tune} P_\mathrm{FSR} = \Delta\lambda_\mathrm{meas}`$ |
| `validation_heater_residual` | the efficiency error, the lock-shift error (relative to one FSR), and the error of the shift produced by a rise $`Z\,P_\mathrm{FSR}`$ against $`\Delta\lambda_\mathrm{meas}`$ |

`solver_heater_resistance` finds the lock temperature and the thermal resistance. Heating red-shifts the resonance, so the offset is first reduced to the order the heater can reach. $`T_\mathrm{ref}`$ is the temperature at which the offset is stated and $`T_\mathrm{meas}`$ the temperature of the $`P_\mathrm{FSR}`$ measurement. Both integrals are solved with `solver_ring_rise_from_shift`.

```math
\begin{aligned}
\delta_\mathrm{lock} &= \delta_0 \ \mathrm{mod}\ \Delta\lambda \\
\int_{T_\mathrm{ref}}^{T_\mathrm{lock}} s(T)\,dT &= \delta_\mathrm{lock}, \qquad s_\mathrm{lock} = s_0\,(1 + \beta\,(T_\mathrm{lock} - T_0)) \\
\int_{T_\mathrm{meas}}^{T_\mathrm{meas} + \Delta T_\mathrm{FSR}} s(T)\,dT &= \Delta\lambda_\mathrm{meas}, \qquad Z = \frac{\Delta T_\mathrm{FSR}}{P_\mathrm{FSR}}
\end{aligned}
```

A separately given $`Z`$ is checked against this value under the redundancy rule.

## loss_budget.py

The budget has four components in 1/m: free-carrier absorption $`\alpha_\mathrm{fca}`$, other absorption $`\alpha_\mathrm{oth}`$, scattering $`\alpha_\mathrm{sca}`$ and bend radiation $`\alpha_\mathrm{rad}`$. Give all four or none.

`solver_optical_loss_budget`:

```math
\alpha_i = \alpha_\mathrm{fca} + \alpha_\mathrm{oth} + \alpha_\mathrm{sca} + \alpha_\mathrm{rad}, \qquad
Q_i = \frac{2\pi n_g}{\lambda_{r0}\,\alpha_i}, \qquad
\eta = \frac{\alpha_\mathrm{fca} + \alpha_\mathrm{oth}}{\alpha_i}
```

It also stores $`\alpha_\mathrm{heat} = \alpha_\mathrm{fca} + \alpha_\mathrm{oth}`$ and $`\alpha_\mathrm{nonheat} = \alpha_\mathrm{sca} + \alpha_\mathrm{rad}`$. Components must be nonnegative and the total positive.

| Function | What it computes |
| --- | --- |
| `solver_redundant_loss_inputs` | when $`Q_i`$ or $`\eta`$ is also given and the mismatch is within `tolerance_rel`: ranks the observations by provenance. Each component is one equation, a given $`Q_i`$ adds $`\sum_k \alpha_k = 2\pi n_g/(\lambda_{r0} Q_i)`$, a given $`\eta`$ adds $`\alpha_\mathrm{fca} + \alpha_\mathrm{oth} - \eta \sum_k \alpha_k = 0`$. Solved ring by ring; only the observations not kept are overwritten. A negative component beyond roundoff is an error. |
| `solver_independent_loss_inputs` | walks the observations from strongest to weakest, keeps the first four that are linearly independent (matrix rank test), and solves that 4 by 4 linear system for the four components |
| `validation_loss_budget` | errors of the $`Q_i`$ and $`\eta`$ equations above; 0 when no budget is given |

## linewidth.py

| Function | What it computes |
| --- | --- |
| `physics_cold_angular_frequency` | $`\omega = 2\pi c / \lambda_{r0}`$ |
| `solver_missing_quality_factor` | the one free Q from $`\dfrac{1}{Q_L} = \dfrac{1}{Q_i} + \dfrac{1}{Q_t} + \dfrac{1}{Q_d}`$; a nonpositive remaining rate is an error |
| `solver_linewidth_from_anchors` | with the drop share given: $`\dfrac{1 - x_d}{Q_L} = \dfrac{1}{Q_i} + \dfrac{1}{Q_t}`$ solved for the free one of $`Q_L, Q_i, Q_t`$, then $`Q_d = Q_L / x_d`$. Without it, the rate sum above. |
| `validation_drop_share` | when both $`Q_d`$ and $`x_d`$ are given, checks $`Q_L / Q_d = x_d`$ |
| `solver_absorbed_loss` | when there is no loss budget: $`\alpha_\mathrm{heat} = \eta\,\alpha_i`$ and $`\alpha_\mathrm{nonheat} = (1 - \eta)\,\alpha_i`$ |
| `validation_linewidth_residual` | errors of the rate sum, of $`-\ln(1 - \kappa^2) = \omega\tau_\mathrm{rt}/Q`$ for both couplers, and of $`-2\ln a = \omega\tau_\mathrm{rt}/Q_i`$ |
| `validation_absorbed_loss` | largest absolute error of $`\alpha_\mathrm{heat}/\alpha_i = \eta`$ and $`\alpha_\mathrm{nonheat}/\alpha_i = 1 - \eta`$ |

`solver_ring_linewidth` solves the Q values (from the anchors, or from the fabricated couplers below), then converts the decay rates to exact per-round-trip quantities. $`\kappa_t^2`$ and $`\kappa_d^2`$ are the power fractions coupled per pass and $`a`$ is the round-trip field amplitude.

```math
\kappa_t^2 = 1 - e^{-\omega \tau_\mathrm{rt} / Q_t}, \qquad
\kappa_d^2 = 1 - e^{-\omega \tau_\mathrm{rt} / Q_d}, \qquad
a = e^{-\omega \tau_\mathrm{rt} / (2 Q_i)}, \qquad
\alpha_i = \frac{2\pi n_g}{\lambda_{r0}\, Q_i}
```

`solver_fabricated_couplers` is used for a device with sampled geometry. It starts from the couplings of the nominal-geometry device and the log-coupling change $`\Delta\ln\kappa^2`$ from the geometry draw, and works back to Q with the device's own $`\omega`$ and $`\tau_\mathrm{rt}`$.

```math
\kappa^2 = \kappa_\mathrm{nom}^2\, e^{\Delta\ln\kappa^2}, \qquad
Q_\mathrm{port} = \frac{\omega\,\tau_\mathrm{rt}}{-\ln(1 - \kappa^2)}, \qquad
\frac{1}{Q_L} = \frac{1}{Q_i} + \frac{1}{Q_t} + \frac{1}{Q_d}, \qquad
x_d = \frac{Q_L}{Q_d}
```

Each $`\kappa^2`$ must stay inside (0, 1). If $`Q_i`$ is not already known it is $`2\pi n_g / (\lambda_{r0}\,\alpha_i)`$ with the nominal device's $`\alpha_i`$.

## latency.py

| Function | What it computes |
| --- | --- |
| `packing_scaled_delay_ticks` | $`\mathrm{rint}\!\left(\dfrac{t_\mathrm{lat} \cdot k}{\Delta t}\right)`$ as int64, with $`t_\mathrm{lat}`$ the latency in s, $`k`$ the world's latency scale and $`\Delta t`$ the plant tick; a half tick rounds to the even edge |
| `validation_latency_residual` | 0 when every stored tick count equals that rounding, 1 otherwise |

`assembly_channel_delays` applies this to the one config key that owns each channel (`LATENCY_OWNERS` in quantities.py).
