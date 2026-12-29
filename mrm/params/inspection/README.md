# inspection

Read-only views of a nominal device: the `mrm params` commands, the parameter tables, the explain chain from a number back to its sources, and a few physical diagnostics. `mrm/params/derive.py` runs the diagnostics and `mrm/params/table.py` re-exports the rendering functions.

Diagnostics use world 0 of a one-world `PlantParams` and are stored in the display units of `DIAGNOSTIC_UNITS`.

## Files

| File | What it does |
| --- | --- |
| [commands.py](commands.py) | Registers and runs the `mrm params` subcommands. |
| [reference.py](reference.py) | Builds the searchable parameter reference and the schema key table. |
| [explanations.py](explanations.py) | Lists a device's independent inputs and follows one parameter back through its derivations to them. |
| [comparison.py](comparison.py) | Lists the differences between two device definitions and validates a batch of worlds against a preset. |
| [display.py](display.py) | Formats numbers and unit labels for tables without changing the recorded value. |
| [evidence.py](evidence.py) | The `Derived` record, the display unit of each diagnostic, the bistability constant, and the weakest-source lookup. |
| [material_limit.py](material_limit.py) | Checks the measured tuning slope against what a silicon mode can supply. |
| [heating.py](heating.py) | Peak optical heating, the bistability ratio, and the ambient temperature at which the lock would hop an order. |
| [hardware_gains.py](hardware_gains.py) | Monitor codes per optical power and heater shift per DAC code. |
| [orders.py](orders.py) | Distance from each ring's neighbouring resonance orders to the other transmit lines. |

## evidence.py

| Name | What it computes |
| --- | --- |
| `BISTABILITY_FACTOR` | $`4\sqrt{3}/9 \approx 0.770`$, the Lorentzian bistability threshold in units of the linewidth |
| `helper_value_evidence` | follows a value's derivation inputs recursively and returns the weakest provenance; a missing record or a cycle counts as assumed |

## material_limit.py

`assembly_material_diagnostics` infers the silicon index weight the measured slope $`s_0`$ needs, and compares it with the limit of a mode fully in silicon. $`\Gamma_\mathrm{ox}`$ is the configured oxide index weight (0 when absent); the material slopes and the silicon group index $`n_{g,\mathrm{Si}}`$ come from `mrm.materials` at the line wavelength and the slope's reference temperature.

```math
\Gamma_\mathrm{Si} = \frac{\dfrac{n_g}{\lambda_L} s_0 - n_\mathrm{eff}\,\alpha_L - \Gamma_\mathrm{ox}\,\dfrac{dn_\mathrm{ox}}{dT}}{\dfrac{dn_\mathrm{Si}}{dT}}, \qquad
\Gamma_\mathrm{max} = \frac{n_g}{n_{g,\mathrm{Si}}}
```

A ratio $`\Gamma_\mathrm{Si} / \Gamma_\mathrm{max}`$ above 1 gives a warning.

## heating.py

`assembly_heating_diagnostics` treats each ring as an isolated resonance. $`\kappa_i, \kappa_t, \kappa_d`$ are energy decay rates in 1/s, $`T_\mathrm{in}`$ the chip input transmission, $`\alpha_\mathrm{bus}`$ the bus loss in 1/m, $`d`$ the ring spacing on the bus, $`j`$ the ring's position on the bus, $`\eta`$ the heat fraction and $`G`$ the self-heating gain in m/W.

```math
\begin{aligned}
\kappa_x &= \frac{2\pi c}{\lambda_{r0}\, Q_x}, \qquad \kappa = \kappa_i + \kappa_t + \kappa_d \\
P_\mathrm{in} &= P_\mathrm{line}\, T_\mathrm{in}\, e^{-\alpha_\mathrm{bus}\, d\, j}, \qquad
P_\mathrm{abs} = \eta\, \frac{4\,\kappa_t \kappa_i}{\kappa^2}\, P_\mathrm{in} \\
\mathrm{FWHM} &= \frac{\lambda_{r0}}{Q_L}, \qquad
\text{bistability ratio} = \frac{G\, P_\mathrm{abs}}{\tfrac{4\sqrt{3}}{9}\, \mathrm{FWHM}}
\end{aligned}
```

A ratio above 1 means more than one steady temperature is possible at some detuning. The order-hop temperature $`T_\mathrm{hop}`$ solves the tuning-curve integral from the offset's reference temperature $`T_\mathrm{ref}`$, with the lock offset reduced by the peak self-heating shift:

```math
\int_{T_\mathrm{ref}}^{T_\mathrm{hop}} s(T)\, dT = \delta_\mathrm{lock} - G\, P_\mathrm{abs}
```

It also reports the self-heating shift per input power, $`G\,\eta\,4\kappa_t\kappa_i/\kappa^2`$.

## hardware_gains.py

| Function | What it computes |
| --- | --- |
| `assembly_hardware_diagnostics` | monitor gain $`= \mathcal{R}\, g\, \dfrac{2^{b} - 1}{I_\mathrm{fs}}`$ codes per W (shown per microwatt), with $`\mathcal{R}`$ the responsivity in A/W, $`g`$ the gain scale, $`b`$ the ADC bits and $`I_\mathrm{fs}`$ the full-scale current; heater shift per code $`= \dfrac{dP}{dc}\, s_\mathrm{lock}\, Z`$ on up to five codes across the usable range |
| `physics_heater_power_slope` | ideal $`dP/dc`$ in W per code at code $`c`$, with $`c_\mathrm{max} = 2^\mathrm{bits} - 1`$ and cold resistance $`R`$: voltage drive $`\dfrac{2 V_\mathrm{fs}^2\, c}{c_\mathrm{max}^2 R}`$, current drive $`\dfrac{2 I_\mathrm{fs}^2\, c\, R}{c_\mathrm{max}^2}`$, power drive $`\dfrac{P_\mathrm{fs}}{c_\mathrm{max}}`$ |

## orders.py

`solver_adjacent_order_distances` places each ring's own order $`m`$ on its line, then finds the orders $`m + k`$ for $`k \ne 0`$ up to $`\lceil \mathrm{span}/\Delta f \rceil + 1`$ on both sides, where span is the frequency range of the transmit lines. The cold wavelength of each order starts from the free spectral range (FSR) estimate and is refined with Newton steps on the plant's phase model $`\phi(\lambda)`$ (at most 50, until the step is below $`10^{-19}`$ m):

```math
\lambda_k^{(0)} = \lambda_{r0} - k\, \frac{\lambda_{r0}^2\, \Delta f}{c}, \qquad
\lambda_k \leftarrow \lambda_k + \frac{\left(\phi(\lambda_k) - 2\pi (m + k)\right) \lambda_k^2}{2\pi c\, \tau_\mathrm{rt}(\lambda_k)}
```

All orders are then moved by the lock shift $`c / f_\mathrm{own} - \lambda_{r0}`$. The distance of an order is the smallest $`\lvert c/\lambda_k - f_j \rvert`$ over the other transmit lines $`j`$, reported in Hz and in units of the local linewidth $`(\kappa_i + \kappa_e + \kappa_d)/(2\pi)`$ from the plant's coupled-mode conversion at that wavelength. `derive.py` warns below 2 linewidths.

| Function | What it computes |
| --- | --- |
| `physics_cold_ring_at_wavelengths` | evaluates the plant phase kernel for one ring at its reference temperature and bias with the heater off, and returns round-trip phase, round-trip time, both power couplings and the round-trip amplitude at each wavelength |
