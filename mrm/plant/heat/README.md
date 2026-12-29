# heat

Heat transport through one bank of rings. The folder turns a layout and a thermal model into a list of first-order lags (single-time-constant responses), steps those lags in time, and reads temperatures at the rings, heaters, photodiodes and sensors. The [drive](../drive/README.md) folder supplies heater and junction power; the optics read the ring temperatures.

## Files

| File | What it does |
| --- | --- |
| [constants.py](constants.py) | source and observer kind codes, lag and pair labels, acceptance limits for a reduced-order model (ROM) of the finite-element heat solve, the measured crosstalk time table, array type names |
| [layout.py](layout.py) | `LayoutSites` (where things are), `ThermalScales` (how one chip differs from nominal), `InterimRom` (interim model parameters), and the two distance laws |
| [sites.py](sites.py) | places every source and observer, builds the index maps, and ranks ring pairs by neighbour distance |
| [rom.py](rom.py) | `ThermalRom` record for a finite-element fit, with save, load, checksum and quality warnings; no heat equation |
| [measured_paths.py](measured_paths.py) | builds the interim three-pole heat paths from measured heater and crosstalk gains |
| [extracted_paths.py](extracted_paths.py) | builds heat paths from a saved `ThermalRom`, interpolating its distance table |
| [scaling.py](scaling.py) | per-chip gain and time factors, and the package-tail split |
| [assembly.py](assembly.py) | `assembly_thermal_system`, the entry point that runs the stages above and packs a `ThermalSystem` |
| [system.py](system.py) | `ThermalSystem` record: lag arrays, index maps, steady state and readout |
| [steps.py](steps.py) | compiled kernels that advance the lags over one step and sum them into observer temperatures |
| [ramps.py](ramps.py) | time integral of a unit step response, for power ramps |
| [responses.py](responses.py) | history simulation, frequency, step and ramp responses, state space, reciprocity and feedback checks |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`x_m`$ | temperature contribution of lag m (one source to one observer) | K |
| $`r_m`$ | gain (residue) of lag m, the settled rise per watt | K/W |
| $`\tau_m`$ | time constant of lag m | s |
| $`P`$ | source power; $`P_\mathrm{start}`$ and $`P_\mathrm{end}`$ at the two ends of a step | W |
| $`h`$ | step duration, with $`y = h/\tau`$ | s |
| $`T_\mathrm{base}`$ | temperature with every source off | K |
| $`Z_0`$ | settled heater-to-ring gain of the interim model | K/W |
| $`d`$ | distance between two sites | um |

Every lag obeys $`\tau_m \, dx_m/dt = -x_m + r_m P`$, and an observer reads $`T = T_\mathrm{base} + \sum_m x_m`$ over its own lags.

## layout.py

| Function | What it computes |
| --- | --- |
| `physics_crosstalk_time_constant_s` | warmup time of a path across a gap d. Near field $`\tau_\mathrm{near} = \max(\tau_\mathrm{min},\ \tau_\mathrm{ref}(d/d_\mathrm{ref})^2)`$. Far field $`\tau_\mathrm{far}`$ is supplied, or interpolated from the measured table in constants.py. The capped law returns $`\max(\min(\tau_\mathrm{near}, \tau_\mathrm{far}),\ \tau_\mathrm{min})`$. The literal law returns $`\tau_\mathrm{near}`$ for $`d \le d_\mathrm{far}`$ and $`\tau_\mathrm{far}`$ beyond it |
| `physics_site_coupling_fraction` | settled gain of a site path as a fraction of $`Z_0`$, from centre distance: $`c(d) = \mathrm{clip}(c_\mathrm{nearest}\, d_\mathrm{ref}/d,\ c_\mathrm{floor},\ c_\mathrm{max})`$, with d floored at 1e-6 um |

## sites.py

| Function | What it computes |
| --- | --- |
| `physics_neighbor_ranks_and_distances` | centre distances $`d_{ij} = \lVert \mathbf{r}_i - \mathbf{r}_j \rVert`$ and a symmetric rank per ring pair: 1 for the nearest distinct distance, 2 for the next, 99 for anything farther, 0 on the diagonal. Distances within a relative 1e-6 share a rank |

## measured_paths.py

The interim model gives every source and observer pair a settled gain and a set of lags. A heater-shaped path splits its gain Z over three lags: $`f_F Z`$ at $`\tau_F`$, $`(1 - f_F - f_T) Z`$ at $`\tau_S`$ and $`f_T Z`$ at the package time $`\tau_T`$.

| Pair | Settled gain | Lags |
| --- | --- | --- |
| same ring, heater to ring, or light or junction to heater | $`Z_0`$ | the three heater lags |
| same ring, heater to heater | $`h Z_0`$ | the three heater lags, plus $`(h-1) Z_0`$ at $`\tau_\mathrm{hn}`$ |
| same ring, light or junction to ring | $`z Z_0`$ | $`f_\mathrm{sh}\, z Z_0`$ at $`\tau_\mathrm{sh}`$, the rest on the three heater lags |
| two rings | $`c_\mathrm{rank} Z_\mathrm{ref}`$ | one lag from the gap law, or the three heater lags when `crosstalk_dynamics` is `self` |
| any pair with a photodiode, driver, sensor or aggressor | $`c(d)\, Z_\mathrm{ref}`$ | one lag from the gap law |

Here z is the optical to heater gain ratio, h the heater self ratio, and $`f_\mathrm{sh}`$ the share on the waveguide core lag, which defaults to $`(z-1)/z`$. $`c_\mathrm{rank}`$ is the nearest, next or floor fraction picked by neighbour rank. For two rings $`Z_\mathrm{ref}`$ is the source ring's $`Z_0`$ for heater to ring, the observer ring's for light or junction to heater, and $`\sqrt{Z_{0,i} Z_{0,j}}`$ otherwise. For site paths it is the source ring's $`Z_0`$, else the observer ring's, else the bank mean.

| Function | What it computes |
| --- | --- |
| `_InterimHeatPaths.physics_path_time_constant_s` | edge gap $`g = \max(d - R_\mathrm{source} - R_\mathrm{observer},\ 0)`$, passed to `physics_crosstalk_time_constant_s`. A point site has zero radius |
| `assembly_append_interim_heat_path_lags` | walks every pair and applies the table above |

`validation_check_and_broadcast_interim_parameters` resolves defaults and checks bounds such as $`z \ge 1`$, $`h \ge 1`$ and $`f_F + f_T \le 1`$.

## extracted_paths.py

A `ThermalRom` (the saved reduced-order model) has K shared time constants. A same-ring pair whose sites sit within 1 um of the fitted offsets reads its K gains from `self_res`. Any other pair uses the distance table. Lags with $`\tau < \tau_\mathrm{split}`$ are labelled fast, the rest slow.

| Function | What it computes |
| --- | --- |
| `_physics_interpolate_cross_ring_thermal_gains` | gain of each lag at the actual centre distance, linear in d between table rows: $`r_k(d) = (1-\alpha) r_k(d_0) + \alpha\, r_k(d_1)`$ with $`\alpha = (d - d_0)/(d_1 - d_0)`$. Outside the grid the end value is held and a warning is raised |

## scaling.py

| Function | What it computes |
| --- | --- |
| `physics_replace_package_tail_preserving_dc_gain` | for each path, with eligible gain $`Z = \sum r`$ and share f: the package lag gets $`r_\mathrm{tail} = f Z`$ at the given $`\tau_\mathrm{tail}`$ (kept fixed afterwards), and every other eligible lag is multiplied by $`(1-f) Z / \sum r_\mathrm{other}`$. The settled gain of the path does not change |
| `physics_pair_dc_scale` | gain factor $`s_\mathrm{DC}`$ of one source and observer kind: the product of every matching rule (`*`, `source->observer`, `source->*`, `*->observer`) |
| `physics_lag_dc_factors` | $`s_\mathrm{DC}`$ looked up for every lag |
| `physics_shared_pair_time_scales` | one time factor per path for fitted paths that have fast and slow lags with gains of both signs, so their cancellation survives. $`w = \mathrm{clip}\left(\sum r (1 - e^{-\tau_\mathrm{split}/\tau}) / \sum r,\ 0,\ 1\right)`$ and $`k = s_\mathrm{fast}^{\,w}\, s_\mathrm{slow}^{\,1-w}`$ |
| `physics_lag_time_factors` | time factor of every lag: $`s_\mathrm{fast}`$ or $`s_\mathrm{slow}`$ by layer, replaced by k on the paths above |

## assembly.py

`assembly_thermal_system` runs seven stages: resolve inputs, build the paths (interim or extracted), split the package tail, stack into arrays, apply chip factors, prune and sort by observer, label optical lags. The chip factors are applied as

```math
\begin{aligned}
r' &= r \cdot s_\mathrm{DC} \cdot s_\mathrm{cross} \\
\tau' &= \tau \cdot s_\mathrm{time} \cdot s_\mathrm{R}
\end{aligned}
```

where $`s_\mathrm{cross}`$ is the crosstalk scale on cross-ring lags and 1 elsewhere, and $`s_\mathrm{R} = s_\mathrm{DC}`$ under the `resistance` hypothesis and 1 otherwise. A lag with a fixed time constant keeps its $`\tau`$. A lag is dropped when $`\lvert r \rvert`$ never exceeds the prune threshold in any world.

## system.py

| Function | What it computes |
| --- | --- |
| `ThermalSystem.physics_steady_state` | settled lag states for constant powers: $`x_m = r_m P_{\mathrm{src}(m)}`$ |
| `ThermalSystem.physics_observer_temperatures` | $`T_o = T_\mathrm{base} + \sum_{m \in o} x_m`$ |
| `ThermalSystem.physics_linear_hold_coefficients` | the step coefficients of steps.py for every lag |

## steps.py

The power is taken as linear across a step, and the lag update is exact for that.

`physics_linear_hold_lag_weights` gives the three weights of one lag for a step h:

```math
a = e^{-y}, \qquad b_\mathrm{end} = 1 - \frac{1-a}{y}, \qquad b_\mathrm{start} = \frac{1-a}{y} - a, \qquad y = \frac{h}{\tau}
```

Below $`y = 10^{-3}`$ the two b weights use their Taylor series through $`y^5`$. A step with $`h \le 0`$ returns $`a = 1`$ and zero weights.

| Function | What it computes |
| --- | --- |
| `physics_linear_hold_coefficients` | array form with the gain multiplied in: $`c_\mathrm{start} = r\, b_\mathrm{start}`$, $`c_\mathrm{end} = r\, b_\mathrm{end}`$ |
| `physics_constant_hold_coefficients` | power held across the step: $`c = c_\mathrm{start} + c_\mathrm{end} = r(1-a)`$ |
| `physics_advance_thermal_state_for_world` | $`x' = a x + s\,(c_\mathrm{start} P_\mathrm{start} + c_\mathrm{end} P_\mathrm{end})`$, with s a per-source multiplier (normally 1) |
| `physics_advance_thermal_state_for_world_with_step_size` | the same update with the weights computed per lag from $`\tau`$ and h |
| `physics_write_observer_temperatures_for_world` | $`T_o = T_\mathrm{base} + \sum_{m \in o} x_m`$ |
| `physics_advance_thermal_state_and_temperatures_for_world` | update and readout in one pass |
| `physics_separate_known_heat_and_source_gain_for_observer` | splits one observer's end-of-step rise as $`T - T_\mathrm{base} = T_\mathrm{known} + g_\mathrm{self} P_\mathrm{self}`$ when one source power is still unknown. $`T_\mathrm{known}`$ sums $`a x`$ over all its lags plus the driven rise from every other source; $`g_\mathrm{self} = \sum s\,(c_\mathrm{start} + c_\mathrm{end})`$ over the lags of the unknown source |
| `physics_advance_thermal_states`, `physics_write_observer_temperatures`, `physics_advance_thermal_states_and_temperatures` | the same equations looped over B worlds, after shape checks |

## ramps.py

| Function | What it computes |
| --- | --- |
| `physics_integrated_unit_step` | $`\int_0^t (1 - e^{-t'/\tau})\, dt' = t - \tau (1 - e^{-t/\tau})`$, with negative t treated as 0 and a series in $`t/\tau`$ below 1e-3 |

## responses.py

Each query sums a per-lag formula over the lags of a source and observer pair.

`physics_sum_selected_thermal_responses` does that sum. It keeps the lags whose source and observer are both selected, evaluates the per-lag formula $`z_k`$ on their $`\tau_k`$ and $`r_k`$, and adds every lag into its observer and source cell:

```math
Z_{o,s} = \sum_{k \in (o,s)} z_k
```

| Function | What it computes |
| --- | --- |
| `physics_simulate_temperature_history` | steps the lags through sampled powers and records observer temperatures. `zoh` uses $`P_\mathrm{end} = P_\mathrm{start}`$; `foh` ramps to the next sample |
| `physics_thermal_frequency_response` | $`Z(f) = \sum_k r_k / (1 + j 2\pi f \tau_k)`$ |
| `_physics_lag_frequency_gain` | one lag of the line above: $`z_k(f) = r_k / (1 + j \omega \tau_k)`$ with $`\omega = 2\pi f`$ (rad/s), complex, in K/W |
| `physics_thermal_step_response` | $`Z_\mathrm{step}(t) = \sum_k r_k (1 - e^{-t/\tau_k})`$ |
| `_physics_lag_step_gain` | one lag of the line above: $`z_k(t) = r_k (1 - e^{-t/\tau_k})`$, in K/W |
| `physics_thermal_ramp_response` | $`Z_\mathrm{ramp}(t) = \sum_k r_k \left[t - \tau_k (1 - e^{-t/\tau_k})\right]`$, in K s/W |
| `_physics_lag_ramp_gain` | one lag of the line above: $`r_k`$ times `physics_integrated_unit_step` at $`(t, \tau_k)`$ |
| `physics_thermal_dc_gain` | $`Z(0) = \sum_k r_k`$ |
| `_physics_lag_settled_gain` | one lag of the line above: $`z_k = r_k`$, since $`dx/dt = 0`$ removes $`\tau_k`$ |
| `physics_thermal_state_space` | $`A = \mathrm{diag}(-1/\tau_m)`$, $`B_{m,s} = r_m/\tau_m`$ for the source of lag m, $`C_{o,m} = 1`$ for the observer of lag m, $`D = 0`$ |
| `physics_reciprocity_error` | $`\max \lvert Z_\mathrm{fwd} - Z_\mathrm{rev} \rvert / \max \lvert Z \rvert`$ over heater to heater, light to ring, and heater to ring against light to heater pairs |
| `physics_self_heating_dc_gain_k_per_w` | per ring, the sum of r over the lags from its own absorbed light to its own mode temperature |
| `physics_cross_optical_lag_gain` | bound on the feedback from using last step's absorbed power across rings: $`g_i = \sum \lvert c_\mathrm{start} + c_\mathrm{end} \rvert \cdot \max \lvert dP_{\mathrm{abs},j}/dT_j \rvert`$ over cross-ring optical lags into ring i |
| `physics_conductivity_residue_scale` | thermal resistance multiplier from temperature dependent conductivity: $`\sum_i w_i\, k_i(T_\mathrm{ref}) / k_i(T)`$ over silicon film, oxide and substrate |

`validation_assert_cross_lag_gain` raises when that feedback gain reaches its limit (0.05 by default).
