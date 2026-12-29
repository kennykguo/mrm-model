# realization

Builds one physical device per simulated world from a validated preset. It draws the shared uncertainty, applies fabrication spread, solves the device relations for each world, and packs the results into the frozen SI parameter groups of `PlantParams`. `mrm/params/realize.py` calls the files here in the order listed.

Arrays have a leading world axis: `(B, N)` for B worlds and N rings, `(B, L)` for L laser lines, `(B, 1)` for a die-wide value.

## Files

| File | What it does |
| --- | --- |
| [world_draws.py](world_draws.py) | Seeds for each world and the addressed uniform and normal draws every other file uses. |
| [world_design.py](world_design.py) | Probability ranks for a Latin-hypercube batch, or ranks prescribed by a sensitivity study. |
| [distributions.py](distributions.py) | Quantile and rank (cumulative distribution, CDF) of each uncertainty law a preset can declare. |
| [sampled_inputs.py](sampled_inputs.py) | Starts every world at the nominal preset, then applies hypothesis choices, numeric uncertainty draws and sweep values. |
| [fabrication.py](fabrication.py) | Device-to-device spread of a single preset value, with die and ring components and distance correlation. |
| [geometry.py](geometry.py) | Width, thickness, slab and gap errors in nm, mapped to optical parameters through the extracted sensitivity tables (Jacobians). |
| [checks.py](checks.py) | Bounds check of sampled values, conversion to SI, and the finite-value check of the packed groups. |
| [layout.py](layout.py) | Line frequencies, site positions, ring distances, bus order and ring-to-line assignment. |
| [relation_worlds.py](relation_worlds.py) | Runs the relation solve once for the batch, or world by world when the evidence behind a redundant input differs between worlds. |
| [device_solution.py](device_solution.py) | Orders the steps: geometry and leaf variation, SI conversion, nominal-geometry anchors, then the relation solve. |
| [world_inputs.py](world_inputs.py) | `WorldInputs.packing_field`: broadcasts a solved value to the requested shape and records any default it used. |
| [optical_inputs.py](optical_inputs.py) | Packs `OpticsParams` and `LaserParams`. |
| [backscatter.py](backscatter.py) | Complex coupling between the two travelling waves of each resonance order. |
| [thermal_device.py](thermal_device.py) | Packs `ThermalParams` and the inputs of the thermal assembly. |
| [heat.py](heat.py) | Builds the interim thermal response for the bank and bounds the one-tick lag of cross-ring optical heating. |
| [hardware.py](hardware.py) | Packs the junction, the heater driver and DAC, and the drop-port monitor. |
| [device_timing.py](device_timing.py) | Periods, windows and latencies in whole plant ticks, with the timing compatibility rules. |
| [thermometers.py](thermometers.py) | Temperature sensor sites, sample timing, and per-device offset and gain errors. |
| [data_inputs.py](data_inputs.py) | Packs the bias DAC and the high-speed data path (driver, receiver, bit statistics). |
| [properties.py](properties.py) | The frozen dataclasses: `PlantParams` and one group per subsystem, plus `RealizeError`. |
| [selection.py](selection.py) | Takes one world out of a batch as a complete single-world `PlantParams`. |

## world_draws.py

Every draw has an address: world seed, stream (uncertainty or variation), a counter from the input's name, element index and slot. Adding a new input does not change existing draws.

| Function | What it computes |
| --- | --- |
| `_helper_draw_counter` | CRC32 of the name's UTF-8 bytes with the sign bit cleared |
| `_helper_world_uniforms` | uniforms in (0, 1), shape `(B, E)`, from `mrm.core.rng` at that address |
| `_helper_world_normals` | $`z = \Phi^{-1}(u)`$ of those uniforms, with $`\Phi`$ the standard normal CDF |
| `_assembly_seed_vector` | a scalar base seed $`s`$ gives world $`b`$ the seed $`s + b`$; an explicit list must hold one nonnegative int64 per world |
| `_helper_nominal_draw` | the nominal value of an uncertainty entry: its stated `nominal`, else 1 for a scale and 0 for an offset |

## world_design.py

| Function | What it computes |
| --- | --- |
| `assembly_latin_hypercube_columns` | one stratified rank column per uncertainty entry (sorted by name) from `scipy.stats.qmc.LatinHypercube`, seeded with the first uncertainty seed, clipped to $`[10^{-12},\, 1 - 10^{-12}]`$; a design installed by `assembly_use_world_design` replaces it |

## distributions.py

`helper_uncertainty_quantile` maps a rank $`u`$ to a value $`x`$ in the preset's units. `helper_uncertainty_rank` is the inverse (the CDF) and rejects a value the law cannot reach.

| Law | Quantile |
| --- | --- |
| interval, uniform | $`x = l + (h - l)\,u`$ |
| interval, loguniform | $`x = \exp\!\left(\ln l + (\ln h - \ln l)\,u\right)`$ |
| interval, triangular | peak $`p`$ is `nominal` or the midpoint; $`x = l + \sqrt{u\,(h - l)(p - l)}`$ for $`u < (p - l)/(h - l)`$, else $`x = h - \sqrt{(1 - u)(h - l)(h - p)}`$ |
| dist, normal | $`x = \mu + \sigma z`$ |
| dist, lognormal | $`x = \mu\, e^{\sigma z}`$, so `mean` is the median and `sigma` the spread of $`\ln x`$ |

For the two `dist` laws, $`z = \Phi^{-1}(u)`$ with $`u`$ clipped to $`[10^{-300},\, 1 - 10^{-16}]`$. With `truncate: [lo, hi]`, $`z`$ is the truncated-normal quantile between $`(lo - \mu)/\sigma`$ and $`(hi - \mu)/\sigma`$, or between $`(\ln lo - \ln\mu)/\sigma`$ and $`(\ln hi - \ln\mu)/\sigma`$ for the lognormal. Zero $`\sigma`$ returns $`\mu`$.

## sampled_inputs.py

| Function | What it computes |
| --- | --- |
| `_helper_hypothesis_indices` | a weighted choice: weights $`w_k`$ (1 by default, 0 for a choice ruled out), cumulative $`F_k = \sum_{j \le k} w_j / \sum_j w_j`$, and the chosen index is the first $`k`$ with $`F_k > u`$. A pinned entry or nominal mode returns one fixed choice. |
| `_assembly_numeric_uncertainty` | draws $`x`$ per world with `helper_uncertainty_quantile` and applies it to the target leaf: absolute sets it to $`x`$, scale multiplies by $`x`$, offset adds $`x`$ |
| `assembly_sampled_inputs` | runs the above for every entry, makes follower hypotheses take the label their leader drew, then overwrites swept leaves with the `grid` column (one value per world) |

## fabrication.py

| Function | What it computes |
| --- | --- |
| `_assembly_ring_correlation_factor` | Cholesky factor $`\mathbf{C}`$ of $`\rho_{ij} + 10^{-12}\delta_{ij}`$, with $`\rho_{ij} = e^{-d_{ij}/\ell}`$, $`d_{ij}`$ the ring centre distance and $`\ell`$ the correlation length. For uniform marginals $`\rho`$ is first replaced by $`2\sin(\pi\rho/6)`$. Applied as $`\mathbf{z}\,\mathbf{C}^\top`$. |

`_assembly_leaf_variation` draws a die component $`z_d`$ (one per world) and an element component $`z_e`$ (one per ring or line), each with unit variance. A normal law uses $`\Phi^{-1}(u)`$ and a uniform law uses $`\sqrt{3}\,(2u - 1)`$. Ring draws are correlated with the factor above; for a uniform law the correlation is applied to the normal scores and mapped back through $`\Phi`$. The base value $`v`$ becomes:

| Mode | New value |
| --- | --- |
| offset | $`v + \sigma_d z_d + \sigma_e z_e`$ |
| scale | $`v\, e^{\sigma_d z_d + \sigma_e z_e}`$ |
| relative (`rel_sigma`) | $`v\,(1 + \sigma_\mathrm{rel} z_e)\, e^{\sigma_d z_d}`$ |

The mode is scale for a lognormal law or when `rel_sigma` is given, else offset. With truncation on, a single uncorrelated normal offset component is drawn exactly inside the leaf range $`[lo, hi]`$ as $`v + \sigma \cdot q(u)`$, where $`q`$ is the truncated-normal quantile between $`(lo - v)/\sigma`$ and $`(hi - v)/\sigma`$. Every other case is clipped to the range, and the clipped fraction is recorded in the diagnostics.

## geometry.py

`_assembly_geometry_variation` draws an error in nm for each geometry dimension $`k`$ (width, thickness, slab, through gap, drop gap) and pushes it through each Jacobian table. $`J_k`$ is the table's coefficient for one output.

```math
\Delta g_k = \sigma_{d,k}\, z_d + \sigma_{r,k}\, z_r, \qquad \delta = \sum_k J_k\, \Delta g_k
```

With `width_closes_gaps`, each gap error becomes $`\Delta g_\mathrm{gap} - \Delta g_\mathrm{width}`$. How $`\delta`$ is applied depends on the output (`JACOBIAN_TARGETS`):

| Rule | Outputs | Effect on the target |
| --- | --- | --- |
| offset | resonance offset, $`n_\mathrm{eff}`$, $`n_g`$, tuning slope | adds $`\pm\delta`$ in preset units; a resonance wavelength Jacobian enters the offset with a minus sign |
| lnscale | log bend-radiation loss | multiplies by $`e^{\delta}`$ |
| exp | bend-radiation loss in dB/cm | multiplies by $`\exp\!\left(\sum_k s_k\,\Delta g_k\right)`$ with the log-slopes $`s_k`$ below |
| kappa2 | log through and drop coupling | accumulates $`\Delta\ln\kappa^2`$ for the Q solve |

The returned coupling change also includes coupler dispersion $`D`$ (per nm) at the moved cold resonance: $`\Delta\ln\kappa^2 \leftarrow \Delta\ln\kappa^2 + D\,\Delta\lambda_{r0}`$, where $`\Delta\lambda_{r0}`$ is the net geometry shift of the cold resonance in nm.

| Function | What it computes |
| --- | --- |
| `_helper_log_loss_sensitivities` | log-slope per geometry input: from stored plus and minus evaluations at step $`h`$, $`s_k = \dfrac{\ln\alpha_+ - \ln\alpha_-}{2h}`$; without them $`s_k = J_k / \alpha`$ with $`\alpha`$ the nominal loss; a zero coefficient stays zero |

## checks.py

| Function | What it computes |
| --- | --- |
| `_assembly_si_inputs` | converts every sampled array to SI after a bounds check and sets the cold resonance $`\lambda_{r0} = \lambda_L - \delta_0`$ (line wavelength minus the sampled offset) |

## layout.py

| Function | What it computes |
| --- | --- |
| `assembly_line_frequencies_hz` | the `channel_plan.lines` table when given, else $`f_k = f_c + \left(k - \tfrac{L - 1}{2}\right)\Delta f_\mathrm{ch}`$ for $`k = 0 \dots L - 1`$, with $`f_c`$ the centre frequency and $`\Delta f_\mathrm{ch}`$ the channel spacing |
| `_assembly_device_layout` | ring $`i`$ sits at its named site, or at $`(i \cdot \mathrm{pitch},\ 0)`$; ring distances are $`d_{ij} = \lVert \mathbf{r}_i - \mathbf{r}_j \rVert`$ in m |

## relation_worlds.py

| Function | What it computes |
| --- | --- |
| `solver_world_relations` | wraps `solver_device_relations` of [device_relations](../device_relations/README.md). If the evidence labels of every member of a relation that has a tolerance are the same in all worlds, it solves the batch once and returns an empty list. Otherwise it solves each world on its own row of values, anchors, holds and latency scale with that world's labels, and stacks the results back on the world axis. Only derivations and notes that are identical in every world stay on the batch context |

## device_solution.py

`solver_manufactured_devices` applies geometry variation, then leaf variation, converts to SI and solves the relations. When geometry varies, `_assembly_nominal_anchors` first solves the same world without the geometry errors and holds that device's radius, mode order, intrinsic loss and per-pass couplings as anchors, so a geometry error moves the resonance of a fixed order at a fixed mask radius (see [device_relations](../device_relations/README.md)).

## optical_inputs.py

| Function | What it computes |
| --- | --- |
| `_assembly_device_optics` | copies the solved optics and adds the loaded linewidth $`\mathrm{FWHM} = \dfrac{c}{\lambda_{r0}\, Q_L}`$ in Hz; the heat fraction is $`\alpha_\mathrm{heat}/\alpha_i`$ when the preset did not give it |
| `_assembly_device_lasers` | line frequency = grid frequency + per-line offset; chip input transmission $`= e^{-\ell}`$ with $`\ell`$ the input loss as a natural-log power ratio |

## backscatter.py

`_assembly_backscatter_coefficients` returns the per-round-trip coupling $`r_b`$, shape `(B, N, orders)`. $`\Delta f_s`$ is the configured resonance splitting in Hz and $`\Delta f`$ the FSR; $`z_1, z_2`$ are independent standard normals per ring and order.

```math
\beta = \frac{\Delta f_s}{2} \cdot \frac{z_1 + i z_2}{\sqrt{2}}, \qquad r_b = \frac{2\pi \beta}{\Delta f}
```

This gives a mean square of $`\lvert\beta\rvert`$ equal to $`(\Delta f_s/2)^2`$. With variation off, $`\beta = \Delta f_s / 2`$ (real). No configured splitting gives zero.

## thermal_device.py

| Function | What it computes |
| --- | --- |
| `_assembly_thermal_device` | optical-heat thermal resistance $`Z_\mathrm{opt} = Z \cdot r`$ in K/W, with $`Z`$ the heater-to-ring resistance and $`r`$ the configured ratio; self-heating gain $`G = s_\mathrm{lock}\, Z_\mathrm{opt}`$ in m/W |

## heat.py

`_validation_cross_ring_lag_gain` bounds the error from using the previous substep's absorbed power for cross-ring heating. It takes the steepest slope of an isolated Lorentzian absorption line. $`\kappa_i, \kappa_t, \kappa_d`$ are energy decay rates in 1/s, $`P_\mathrm{in}`$ is the brightest line after the chip input loss, and $`\eta`$ is the heat fraction.

```math
\begin{aligned}
\kappa_x &= \frac{\omega}{Q_x}, \qquad \omega = \frac{2\pi c}{\lambda_{r0}}, \qquad \kappa = \kappa_i + \kappa_t + \kappa_d \\
P_\mathrm{abs} &= \eta\, \frac{4\,\kappa_t \kappa_i}{\kappa^2}\, P_\mathrm{in}, \qquad w = \frac{\lambda_{r0}}{2 Q_L} \\
\left\lvert \frac{dP_\mathrm{abs}}{dT} \right\rvert_{\max} &= P_\mathrm{abs}\, \frac{3\sqrt{3}}{8\,w}\, \lvert s_\mathrm{lock} \rvert
\end{aligned}
```

That slope in W/K goes to `physics_cross_optical_lag_gain` in `mrm.plant.thermal` together with the assembled heat paths and the tick. The largest gain over the batch must stay below 0.05, or `realize.py` asks for a smaller tick. A single ring returns 0.

`_assembly_device_heat_paths` only passes the configured time constants, shares, distances and the derived heater gain to the interim thermal model.

## hardware.py

| Function | What it computes |
| --- | --- |
| `_assembly_junction` | amplitude of the depletion law $`\Delta\lambda(V) = A\left((V + V_\mathrm{bi})^m - V_\mathrm{bi}^m\right)`$, chosen so the slope at zero bias equals the configured efficiency $`e_0`$ in m/V: $`A = \dfrac{e_0}{m\, V_\mathrm{bi}^{\,m - 1}}`$ |
| `_assembly_heater` | per-device DAC errors: one standard normal per bit and an INL bow $`2u - 1`$ uniform on $`[-1, 1]`$; both zero with variation off. The code range must satisfy 0 <= `code_min` < `code_max` <= $`2^\mathrm{bits} - 1`$. |
| `_assembly_monitor` | packs the monitor; ADC integral and differential nonlinearity (INL, DNL) are set to zero with variation off, and the dark-current activation energy defaults to the value from `mrm.materials` |

## device_timing.py

| Function | What it computes |
| --- | --- |
| `_helper_period_ticks` | $`\mathrm{round}(T / \Delta t)`$ with $`T`$ the period, or $`1/\mathrm{rate}`$ for a rate key, and $`\Delta t`$ the plant tick |
| `_assembly_device_timing` | checks the rules, then packs `TimingParams`: ADC period at least one tick; integration window between one tick and the ADC period; channels per ADC times the window no longer than the ADC period for a round-robin shared converter; controller period no shorter than $`1/f_\mathrm{max}`$ of the heater DAC |

Latency ticks come from the latency relation `R5_latency` (`latency.py` in device_relations).

## thermometers.py

| Function | What it computes |
| --- | --- |
| `_assembly_thermometers` | per-device calibration errors, offset $`= \sigma_\mathrm{off}\, z`$ in K and gain error $`= \sigma_\mathrm{gain}\, z`$ with separate standard normals (zero with variation off); sensor latency in ticks is $`\mathrm{rint}(t_\mathrm{lat} \cdot k / \Delta t)`$ with the world's latency scale $`k`$ |

## data_inputs.py

| Function | What it computes |
| --- | --- |
| `_assembly_data_path` | link transmission $`= e^{-\ell}`$ with $`\ell`$ the link loss as a natural-log power ratio; everything else is copied |
