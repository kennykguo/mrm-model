# material_properties

Published material fits for silicon, oxide, nitride, germanium and the heater and wiring metals. The device parameters and the plant read refractive indices, thermal constants and junction constants from here; look here to see which published fit a number comes from. Every coefficient lives in `mrm/data/materials.json`.

## Files

| File | What it does |
| --- | --- |
| [source.py](source.py) | Reads `materials.json`, hashes it, picks nominal, low or high corners, converts wavelengths to micrometres and warns when a fit is used outside its measured range. |
| [silicon.py](silicon.py) | Silicon phase index, thermo-optic slope and curvature, dispersion, group index and band-edge absorption. |
| [cladding.py](cladding.py) | Oxide and nitride index, dispersion and group index, and the oxide thermo-optic slope. |
| [expansion.py](expansion.py) | Thermal expansion of silicon and oxide, and the upper bound on a ring's thermal wavelength shift. |
| [carriers.py](carriers.py) | Free-carrier index and loss change, its derivatives and temperature factor, and the two-photon and Kerr coefficients. |
| [junction.py](junction.py) | Band gap, intrinsic density, built-in voltage, carrier mobility, doped-silicon resistivity and heater resistance slope. |
| [photodiode.py](photodiode.py) | Germanium photodiode responsivity and dark current. |
| [thermal.py](thermal.py) | Thermal conductivity, specific heat, volumetric heat capacity, diffusivity and interface resistance of the stack materials. |
| [comparisons.py](comparisons.py) | The same quantities on the uncorrected Li index level and with the Masetti mobility, for source comparisons. |
| [catalog.py](catalog.py) | Collects the uncertainty of each quantity and renders the material reference table as Markdown. |
| [\_\_init\_\_.py](__init__.py) | Package marker. |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`\lambda`$ | vacuum wavelength (functions take metres, the fits use micrometres) | m |
| $`T`$ | absolute temperature | K |
| $`n`$, $`n_g`$ | phase index and material group index | 1 |
| $`N_e, N_h`$ | free electron and hole densities | $`\mathrm{cm^{-3}}`$ |
| $`k_B`$ | Boltzmann constant in eV/K, so $`k_B T`$ is a voltage in V | eV/K |

## silicon.py

`physics_li_index_derivatives` evaluates equation 22 of Li (1980) and differentiates it analytically. $`\varepsilon(T)`$ and $`d(T)`$ are cubic polynomials, $`A(T)`$ is quadratic, and $`d`$ is the relative length change.

```math
n^2 = \varepsilon(T) + \frac{e^{-3 d(T)}\, A(T)}{\lambda^2},
\qquad
\frac{\partial n}{\partial T} = \frac{1}{2n}\frac{\partial n^2}{\partial T},
\qquad
\frac{\partial^2 n}{\partial T^2} = \frac{1}{2n}\left[\frac{\partial^2 n^2}{\partial T^2} - 2\left(\frac{\partial n}{\partial T}\right)^2\right],
\qquad
\frac{\partial n}{\partial \lambda} = -\frac{e^{-3 d(T)}\, A(T)}{\lambda^3 n}
```

`physics_frey_index_dispersion` is the Frey (2006) Sellmeier with three poles whose strengths $`S_i(T)`$ and wavelengths $`\lambda_i(T)`$ are polynomials in temperature.

```math
n^2 = 1 + \sum_{i=1}^{3} \frac{S_i \lambda^2}{\lambda^2 - \lambda_i^2},
\qquad
\frac{\partial n}{\partial \lambda} = \frac{1}{2n}\sum_{i=1}^{3} \frac{-2 S_i \lambda \lambda_i^2}{\left(\lambda^2 - \lambda_i^2\right)^2}
```

| Function | What it computes |
| --- | --- |
| `physics_li_silicon_index` | $`n_\mathrm{Li}(\lambda, T)`$ from the Li fit |
| `physics_frey_silicon_index` | $`n_\mathrm{Frey}(\lambda, T)`$, refused outside 20 to 300 K |
| `physics_silicon_index_offset` | level correction $`n_\mathrm{Frey}(\lambda, T_0) - n_\mathrm{Li}(\lambda, T_0)`$ at the level temperature $`T_0`$ (295 K) |
| `physics_silicon_index` | the index the model uses: Li temperature shape on the Frey level, $`n_\mathrm{Si}(\lambda, T) = n_\mathrm{Li}(\lambda, T) + n_\mathrm{Frey}(\lambda, T_0) - n_\mathrm{Li}(\lambda, T_0)`$ |
| `physics_silicon_thermo_optic_slope` | $`\partial n/\partial T`$ of the Li fit |
| `physics_silicon_thermo_optic_curvature` | $`\partial^2 n/\partial T^2`$ of the Li fit |
| `physics_relative_silicon_slope_change` | $`\beta = (\partial^2 n/\partial T^2)/(\partial n/\partial T)`$ |
| `physics_silicon_slope_uncertainty` | spread of $`\partial n/\partial T`$: $`\sigma_{300} + (\sigma_{375} - \sigma_{300})\max(T - 300, 0)/75`$ |
| `physics_silicon_dispersion` | $`\partial n/\partial\lambda`$ with the same level correction as the index, converted to 1/m |
| `physics_silicon_group_index` | $`n_g = n - \lambda\,\partial n/\partial\lambda`$ |
| `physics_silicon_slope_at_1523_nm` | Cocorullo cross-check polynomial $`a_0 + a_1 T + a_2 T^2`$ |
| `physics_silicon_band_absorption` | band-to-band absorption $`\alpha = 4\pi k/\lambda`$ at 1260 and 1310 nm, interpolated linearly in $`\ln\alpha`$ between them |

## cladding.py

`physics_dielectric_sellmeier_response` evaluates a Sellmeier fit with strengths $`B_i`$ and pole wavelengths $`C_i`$ and its wavelength derivative.

```math
n^2 = 1 + \sum_i \frac{B_i \lambda^2}{\lambda^2 - C_i^2},
\qquad
\frac{dn}{d\lambda} = \frac{1}{2n}\sum_i \frac{-2 B_i \lambda C_i^2}{\left(\lambda^2 - C_i^2\right)^2}
```

| Function | What it computes |
| --- | --- |
| `physics_malitson_silica_index` | fused silica index from the Malitson coefficients, relative to air |
| `physics_oxide_thermo_optic_slope` | $`dn/dT = b + c\,(T - T_0)`$, with base $`b`$ chosen by oxide process (thermal or PECVD) and $`T_0 = 295`$ K |
| `physics_oxide_index` | $`n(\lambda, T) = n_\mathrm{Malitson}(\lambda)\, n_\mathrm{air} + \delta_\mathrm{film} + b\,(T - T_0) + \tfrac{1}{2} c\,(T - T_0)^2`$, where $`\delta_\mathrm{film}`$ shifts PECVD oxide to its measured level at 1310 nm and is zero otherwise |
| `physics_oxide_dispersion` | $`dn/d\lambda`$ of Malitson times $`n_\mathrm{air}`$, in 1/m |
| `physics_oxide_group_index` | $`n_g = n - \lambda\, dn/d\lambda`$ |
| `physics_nitride_index` | LPCVD nitride index from the Luke coefficients |
| `physics_nitride_dispersion` | its $`dn/d\lambda`$ in 1/m |
| `physics_nitride_group_index` | $`n_g = n - \lambda\, dn/d\lambda`$ |

## expansion.py

| Function | What it computes |
| --- | --- |
| `physics_silicon_expansion_coefficient` | Okada and Tokumaru: $`\alpha_\mathrm{Si} = \left[a\left(1 - e^{-b (T - T_0)}\right) + c\,T\right]\cdot 10^{-6}`$ in 1/K |
| `physics_silicon_thermal_strain` | $`\int_{T_\mathrm{ref}}^{T} \alpha_\mathrm{Si}\,dT`$ in closed form (below) |
| `physics_oxide_expansion_coefficient` | $`\alpha_\mathrm{SiO2} = a_{293} + c\,(T - T_0)`$ |
| `physics_thermal_shift_components` | bound on $`d\lambda/dT`$ in pm/K from a phase and group index pair: thermo-optic part $`\lambda\,(\partial n_\mathrm{Si}/\partial T)/n_{g,\mathrm{Si}}`$ plus expansion part $`\lambda\,(n_\mathrm{eff}/n_g)\,\alpha_\mathrm{Si}`$. The option `all_si` sets $`n_\mathrm{eff}/n_g = n_\mathrm{Si}/n_{g,\mathrm{Si}}`$ |
| `physics_ring_thermal_shift_ceiling` | the same bound with the model's silicon index and group index |

The strain, with $`\Delta T = T - T_\mathrm{ref}`$:

```math
\epsilon = \left[ a\left(\Delta T + e^{-b (T_\mathrm{ref} - T_0)}\,\frac{e^{-b \Delta T} - 1}{b}\right) + \tfrac{1}{2} c\,\Delta T\,(T + T_\mathrm{ref}) \right]\cdot 10^{-6}
```

## carriers.py

The fits take absolute densities. For a depletion change, evaluate both states and subtract.

| Function | What it computes |
| --- | --- |
| `physics_carrier_response_for_fit` | $`\Delta n = -(p N_e^{q} + r N_h^{s})`$ and $`\Delta\alpha = a N_e^{b} + c N_h^{d}`$ (per cm, returned per m) with the coefficients of the chosen paper and band |
| `physics_carrier_index_and_loss` | the same with the Nedeljkovic 2011 coefficients, which the model uses |
| `physics_carrier_index_and_loss_change` | response at state 1 minus response at state 0 |
| `physics_carrier_slopes_for_fit` | derivatives of those power laws: $`\partial n/\partial N_e = -p q N_e^{q-1}`$, $`\partial n/\partial N_h = -r s N_h^{s-1}`$, $`\sigma_e = a b N_e^{b-1}`$, $`\sigma_h = c d N_h^{d-1}`$ |
| `physics_carrier_sensitivities` | the same with the 2011 coefficients |
| `physics_carrier_temperature_factor` | $`1 + c\,(T - T_\mathrm{ref})`$ applied to the index or loss effect, with an assumed slope $`c`$ |
| `physics_two_photon_absorption` | tabulated two-photon coefficient in m/W for the chosen corner |
| `physics_kerr_index` | tabulated Kerr coefficient in $`\mathrm{m^2/W}`$ for the chosen corner |

## junction.py

| Function | What it computes |
| --- | --- |
| `physics_silicon_band_gap` | Varshni form $`E_g = E_{g0} - a T^2/(T + b)`$ in eV |
| `physics_intrinsic_carrier_density` | $`n_i = A\,(T/300)^{m}\, e^{-B/T}`$ in $`\mathrm{cm^{-3}}`$ |
| `physics_junction_builtin_voltage` | $`V_\mathrm{bi} = k_B T \ln\!\left(N_a N_d / n_i(T)^2\right)`$ |
| `physics_builtin_voltage_slope` | $`dV_\mathrm{bi}/dT = V_\mathrm{bi}/T - 2 k_B\,(m + B/T)`$ |
| `physics_arora_transport` | Arora mobility and its temperature derivative (below) |
| `physics_arora_mobility` | the mobility alone |
| `physics_masetti_mobility` | 300 K mobility $`\mu = \mu_\mathrm{min1}\, e^{-P_c/N} + \dfrac{\mu_\mathrm{max} - \mu_\mathrm{min2}}{1 + (N/C_r)^{\alpha}} - \dfrac{\mu_1}{1 + (C_s/N)^{\beta}}`$ |
| `physics_doped_silicon_resistivity` | $`\rho = 1/(q N \mu)`$ with the Arora mobility, converted from ohm cm to ohm m |
| `physics_doped_silicon_resistance_slope` | $`\tfrac{1}{\rho}\tfrac{d\rho}{dT} = -\tfrac{1}{\mu}\tfrac{d\mu}{dT}`$ at fixed dopant density |
| `physics_heater_temperature_coefficient` | tabulated resistance slope of a heater material family for the chosen corner |
| `physics_heater_resistance_ratio` | $`R(T)/R(T_0) = 1 + \mathrm{TCR}\,(T - T_0)`$ |

The Arora mobility, with $`\theta = T/300`$ and dopant density $`N`$:

```math
\begin{aligned}
\mu &= \mu_\mathrm{min}\,\theta^{m_1} + \frac{\mu_0\, T^{m_2}}{1 + s},
\qquad s = \left(\frac{N}{N_\mathrm{ref}\,\theta^{m_3}}\right)^{\alpha_0 \theta^{m_4}} \\
\frac{d\mu}{dT} &= \frac{1}{T}\left[ m_1\,\mu_\mathrm{min}\,\theta^{m_1} + \frac{\mu_0\, T^{m_2}}{1 + s}\left( m_2 - \frac{s}{1 + s}\,\alpha_0 \theta^{m_4}\left( m_4 \ln\frac{N}{N_\mathrm{ref}\,\theta^{m_3}} - m_3 \right)\right)\right]
\end{aligned}
```

## photodiode.py

| Function | What it computes |
| --- | --- |
| `physics_detector_quantum_limit` | $`R = \eta\,\lambda/(hc/q)`$ in A/W |
| `physics_germanium_responsivity` | $`R(T) = R_0\left(1 + c\,(T - T_0)\right)`$ |
| `physics_dark_current_activation_energy` | tabulated activation energy $`E_a`$ in eV for the chosen corner |
| `physics_germanium_dark_current` | Arrhenius law $`I_\mathrm{dark} = I_0 \exp\!\left[-\tfrac{E_a}{k_B}\left(\tfrac{1}{T} - \tfrac{1}{T_0}\right)\right]`$ |

## thermal.py

| Function | What it computes |
| --- | --- |
| `physics_bulk_silicon_conductivity` | $`k_\mathrm{bulk} = k_{300}\,(T/300)^{e}`$ in W/(m K) |
| `physics_silicon_film_conductivity` | device-layer film of thickness $`d`$: $`k = f / (1/k_\mathrm{bulk}(T) + 1/k_b)`$ with $`k_b = k_{300}\,(d/d_0)\,c_p(T)/c_p(300)`$ and doping factor $`f`$ |
| `physics_oxide_conductivity` | $`k = f_\mathrm{proc}\,k_{300}\,(T/300)^{e}`$, with $`f_\mathrm{proc}`$ below 1 for PECVD oxide and 1 otherwise |
| `physics_dielectric_conductivity` | tabulated low-k dielectric value, constant in temperature |
| `physics_metal_conductivity` | tabulated metal value for the chosen corner, constant in temperature |
| `physics_interface_heat_resistance` | tabulated boundary resistance in $`\mathrm{m^2\,K/W}`$ |
| `physics_palankovski_specific_heat` | $`c_p = c_{300} + c_1\,\dfrac{\theta^{\beta} - 1}{\theta^{\beta} + c_1/c_{300}}`$ with $`\theta = T/300`$, in J/(kg K) |
| `physics_silicon_specific_heat`, `physics_oxide_specific_heat` | that form with the silicon and oxide coefficients |
| `physics_volumetric_heat_capacity` | $`\rho\,c_p(T)`$ for silicon and oxide, a tabulated constant for the other materials |
| `physics_thermal_properties` | conductivity, volumetric heat capacity and diffusivity $`D = k/(\rho c_p)`$ of one stack material |

## comparisons.py

| Function | What it computes |
| --- | --- |
| `physics_li_silicon_dispersion` | $`\partial n/\partial\lambda`$ of the Li fit without the level correction, in 1/m |
| `physics_li_silicon_group_index` | $`n_g = n - \lambda\,\partial n/\partial\lambda`$ on the Li level |
| `physics_li_shift_ceiling` | `physics_thermal_shift_components` with the Li index pair |
| `physics_masetti_resistivity` | $`\rho = 1/(q N \mu)`$ with the Masetti mobility |
