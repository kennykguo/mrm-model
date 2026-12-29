# mode_study

Offline finite-element (FEM) mode solves of one waveguide cross-section, straight or bent, and the checks of their accuracy. The results are written as `modes_<xsec>.json` and `modes_study_bend.json`, the optical input tables of the simulator. [../common.py](../common.py) re-exports these names as `common.*`.

## Files

| File | What it does |
| --- | --- |
| [settings.py](settings.py) | mesh scales, sweep grids, finite difference steps and the switches of the optional blocks (`Settings`, and the coarse `--quick` set). |
| [geometry.py](geometry.py) | the candidate cross-sections (`XSec`, `XSECS`), the material indices of each region from `mrm.materials`, and the Si polygon. |
| [mesh.py](mesh.py) | the window with its optional absorbing boundary layer (perfectly matched layer, PML) (`Domain`), the element sizes (`MeshSpec`, every size times `scale`) and the graded triangle mesh with named regions. |
| [fem.py](fem.py) | assembles and solves the vector eigenproblem of the straight or bent guide (`FemProblem`) and picks the TE0, TM0 or TE1 mode. |
| [fields.py](fields.py) | one solved mode (`ModeSol`) and the integrals of its fields: power, confinement, index weights, loss. |
| [extractor.py](extractor.py) | `Extractor`: one mode solve at a given wavelength, temperature and radius with a small mesh cache, plus the finite difference derivatives and the three-layer slab solver. |
| [convergence.py](convergence.py) | Richardson extrapolation over mesh levels and the central difference with one Richardson step. |
| [properties.py](properties.py) | the blocks of the data file: wavelength and temperature sweeps, index weights, fractions, radiation loss, geometry sensitivities (Jacobian), slab sweep, parasitic families, Tidy3D and de Cea comparisons. |
| [mesh_checks.py](mesh_checks.py) | the reference radius for the design free spectral range (FSR), the mesh convergence series, the production mesh bias and the uncertainty of the Tidy3D comparison. |
| [cross_section.py](cross_section.py) | runs all of the above for one cross-section and writes `modes_<xsec>.json` with its sidecar. |
| [tidy3d.py](tidy3d.py) | an independent finite difference mode solve with Tidy3D's local solver on an interface-aligned grid. |
| [bend_checks.py](bend_checks.py) | checks of the bend formulation and of the PML loss: analytic 2-D ring (Bessel and Hankel), cylindrical Meep. |
| [bend_study.py](bend_study.py) | assembles the bend study from fresh solves or from stored results and writes `modes_study_bend.json`. |
| [artifacts.py](artifacts.py) | writes and reads a data file with its sidecar (hash, inputs, tool versions), and the radius that gives a target FSR. |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`x, y, s`$ | lateral (positive = outer side of the bend), vertical and propagation coordinates | um |
| $`\lambda`$, $`k_0 = 2\pi/\lambda`$ | free-space wavelength and wavenumber | um, rad/um |
| $`\beta`$, $`n_\mathrm{eff} = \beta/k_0`$ | complex propagation constant and effective index, fields go as $`e^{-j\beta s}`$ | rad/um, 1 |
| $`R`$ | bend radius at the guide centre (none for a straight guide) | um |
| $`\rho`$ | bend factor $`1 + x/R`$, 1 for a straight guide | 1 |
| $`\sigma`$ | PML stretch (`s` in the code), 1 outside the PML | 1 |
| $`\varepsilon = n^2`$ | permittivity, constant on each triangle | 1 |
| $`n_g`$ | group index | 1 |
| $`T`$ | temperature | K |

## geometry.py

| Function | What it computes |
| --- | --- |
| `physics_material_indices` | $`n_i(\lambda, T)`$ of the regions si, box, clad, air from `mrm.materials`, plus an optional offset $`n_i + \Delta n_i`$ |
| `physics_material_group_indices` | material group index $`n_{g,i} = n_i - \lambda\, dn_i/d\lambda`$ of each region (air is 1) |
| `physics_material_thermo_optic_slopes` | $`dn_i/dT`$ of each region in 1/K (air is 0) |
| `assembly_si_polygon` | rib or strip polygon; the width $`w`$ is at mid-height of the etched wall, so $`w_\mathrm{bot} = w + d`$, $`w_\mathrm{top} = w - d`$ with $`d = (t_\mathrm{film} - t_\mathrm{slab})/\tan\theta`$ and $`d = 0`$ for a vertical wall |

## fem.py

The unknowns are the transverse field $`\mathbf{e}_t = (e_x, e_y)`$ on Nedelec elements and a scaled longitudinal field $`e_z`$ on Lagrange elements (second order by default). The bend and the PML enter only through diagonal material tensors, so the solve is Maxwell's curl-curl equation in a straight frame:

```math
\nabla \times \left( \mu'^{-1}\, \nabla \times \mathbf{E} \right) = k_0^2\, \varepsilon'\, \mathbf{E}, \qquad \mathbf{E}(x, y, s) = \mathbf{E}(x, y)\, e^{-j \beta s}
```

`_physics_pml_stretch`: quadratic stretch over the PML depth $`u`$ (distance into the layer over its thickness $`d`$, strength $`a`$) and the stretched coordinate. The sign of the cubic term is minus in the right PML and plus in the left one.

```math
\sigma = 1 - j a u^2, \qquad \tilde{x} = x \mp j\, \frac{a\, d\, u^3}{3}
```

`physics_material_tensors`: tensor components in the order $`(x, y, s)`$ with $`\rho = 1 + \tilde{x}/R`$. The exact transform is used for production and for a straight guide; the isotropic one is femwell's conformal approximation, kept for comparison.

```math
\begin{aligned}
\text{exact:} \quad & \varepsilon' = \varepsilon\, \mathrm{diag}\!\left( \frac{\rho}{\sigma},\ \rho \sigma,\ \frac{\sigma}{\rho} \right), & \mu' &= \mathrm{diag}\!\left( \frac{\rho}{\sigma},\ \rho \sigma,\ \frac{\sigma}{\rho} \right) \\
\text{isotropic:} \quad & \varepsilon' = \varepsilon \rho^2\, \mathrm{diag}\!\left( \frac{1}{\sigma},\ \sigma,\ \sigma \right), & \mu' &= \mathrm{diag}\!\left( \frac{1}{\sigma},\ \sigma,\ \sigma \right)
\end{aligned}
```

`_physics_stiffness_integrand` and `_physics_mass_integrand`: the two bilinear forms, with test functions $`(\mathbf{v}_t, v_z)`$.

```math
\begin{aligned}
a &= \int \Big[ \frac{1}{k_0^2 \mu'_s} (\nabla_t \times \mathbf{e}_t)(\nabla_t \times \mathbf{v}_t)
 - \left( \varepsilon'_x e_x v_x + \varepsilon'_y e_y v_y \right)
 + \frac{\partial_x e_z\, v_x}{\mu'_y} + \frac{\partial_y e_z\, v_y}{\mu'_x} \\
 &\qquad + \varepsilon'_x e_x\, \partial_x v_z + \varepsilon'_y e_y\, \partial_y v_z
 - k_0^2\, \varepsilon'_s\, e_z v_z \Big]\, dx\, dy \\
b &= -\frac{1}{k_0^2} \int \left( \frac{e_x v_x}{\mu'_y} + \frac{e_y v_y}{\mu'_x} \right) dx\, dy
\end{aligned}
```

| Function | What it computes |
| --- | --- |
| `FemProblem.physics_permittivity_vector` | $`\varepsilon = n_i^2`$ on each triangle, cores and slab using the Si index |
| `FemProblem.solver_eigenpairs` | ARPACK shift-invert eigenpairs of $`(-A)\mathbf{x} = \beta^2 (-B)\mathbf{x}`$ nearest the shift; `metallic` sets the boundary unknowns to zero |
| `FemProblem.solver_modes` | assembles $`A`$, $`B`$ and solves near $`k_0^2 n_\mathrm{guess}^2`$, or $`1.1\, k_0^2 \max \lvert n_i \rvert^2`$ without a guess (one retry with a larger Krylov space and the shift times $`1 + 10^{-4}`$); takes the root with $`\mathrm{Re}\,\beta \ge 0`$, $`n_\mathrm{eff} = \beta/k_0`$, and rescales $`E_s = j k_0^2 e_z/\beta`$ |
| `helper_pick_mode` | keeps modes of the right polarization (TE fraction above or below 0.5) with enough core power and $`\mathrm{Im}\, n_\mathrm{eff} \le 10^{-8}`$; near a target index it prefers the least field in the PML, otherwise it takes the family member by descending $`\mathrm{Re}\, n_\mathrm{eff}`$ |

## fields.py

All integrals are quadrature sums over a named region or the whole window. $`\mathbf{H}`$ is stored as $`\eta_0 \mathbf{H}`$, and $`S_s = \mathrm{Re}(E_x H_y^* - E_y H_x^*)`$.

`ModeSol.physics_quadrature_fields`: the magnetic field from the curl of $`\mathbf{E}`$ with $`\partial_s \to -j\beta`$, and $`\rho = 1 + x/R`$ with the real $`x`$.

```math
\begin{aligned}
\eta_0 H_x &= \frac{j}{k_0 \mu'_x} \left( \partial_y E_s + j \beta E_y \right) \\
\eta_0 H_y &= \frac{j}{k_0 \mu'_y} \left( -j \beta E_x - \partial_x E_s \right) \\
\eta_0 H_s &= \frac{j}{k_0 \mu'_s}\, \nabla_t \times \mathbf{E}_t
\end{aligned}
```

| Function | What it computes |
| --- | --- |
| `physics_vacuum_wavenumber` | $`k_0 = 2\pi/\lambda`$ |
| `physics_propagation_constant` | $`\beta = n_\mathrm{eff} k_0`$ |
| `physics_loss_db_per_cm` | $`\alpha = -\tfrac{20}{\ln 10}\, k_0\, \mathrm{Im}(n_\mathrm{eff}) \cdot 10^4`$ in dB/cm, positive for a decaying mode |
| `physics_power` | $`P = \int S_s\, dA`$, twice the power in units of $`1/\eta_0`$ |
| `physics_weighted_field_energy` | $`W = \int \left( \rho \lvert \mathbf{E}_t \rvert^2 + \lvert E_s \rvert^2/\rho \right) dA`$ |
| `physics_index_weight` | first-order index weight $`\partial n_\mathrm{eff}/\partial n_i = n_i W_i / P`$ with $`n_i = \sqrt{\mathrm{Re}\, \bar{\varepsilon}_i}`$ (region mean), region integral over whole-window power |
| `physics_electric_energy` | $`U = \int \mathrm{Re}(\varepsilon) \left( \rho \lvert \mathbf{E}_t \rvert^2 + \lvert E_s \rvert^2/\rho \right) dA`$ |
| `physics_energy_fraction` | $`U_i / U`$ |
| `physics_field_integral` | $`I = \int \lvert \mathbf{E} \rvert^2\, dA`$ |
| `physics_field_fraction` | $`I_i / I`$ |
| `physics_pml_fraction` | share of $`I`$ at quadrature points inside the PML layers, 0 without a PML |
| `physics_te_fraction` | $`\int \lvert E_x \rvert^2 dA \,/ \int \left( \lvert E_x \rvert^2 + \lvert E_y \rvert^2 \right) dA`$, above 0.5 for a TE-like mode |
| `physics_power_fraction` | $`P_i / P`$ |
| `physics_mode_area_um2` | $`A_\mathrm{eff} = \left( \int S_s\, dA \right)^2 / \int S_s^2\, dA`$ in um^2 |
| `physics_centroid_x_um` | $`x_c = \int S_s\, x\, dA \,/ \int S_s\, dA`$ |
| `physics_lateral_parity` | $`\mathrm{Re}(a b^*) / (\lvert a \rvert \lvert b \rvert)`$ with $`a`$, $`b`$ the integrals of the dominant transverse field over $`x > 0`$ and $`x \le 0`$; +1 even, -1 odd |

## extractor.py

`physics_slab_dispersion_residual` and `solver_slab_neff`: effective index $`N`$ of a three-layer slab (film $`n_f`$, thickness $`t`$, between $`n_\mathrm{sub}`$ and $`n_\mathrm{cov}`$), mode order $`m`$. Brent's method finds the zero of the residual between the larger side index and $`n_f`$; no sign change means cut off.

```math
\kappa t - m \pi - \arctan\frac{q_\mathrm{sub} \gamma_\mathrm{sub}}{\kappa} - \arctan\frac{q_\mathrm{cov} \gamma_\mathrm{cov}}{\kappa} = 0, \qquad \kappa = k_0 \sqrt{n_f^2 - N^2}, \quad \gamma_i = k_0 \sqrt{N^2 - n_i^2}
```

with $`q_i = 1`$ for TE and $`q_i = n_f^2/n_i^2`$ for TM.

| Function | What it computes |
| --- | --- |
| `Extractor.physics_caustic_um` | outer distance where the bent mode is phase matched to the radiation channel, $`x_c = R\,(n_\mathrm{guess}/n_\mathrm{ch} - 1)`$; $`n_\mathrm{ch}`$ is the TE slab index of a rib or the higher cladding index of a strip; 2 um without a radius. With a PML the window ends 1.2 um beyond it, plus the PML |
| `Extractor.solver_mode` | one solve and mode pick; the shift-invert guess is 1.002 times the first TE0 index; with a PML, TE0 is picked near the index of the same solve without PML; TE1 is searched at least 0.01 below TE0 |
| `Extractor.physics_effective_index` | $`\mathrm{Re}\, n_\mathrm{eff}`$ of that solve |
| `Extractor.physics_group_index` | $`n_g = n_\mathrm{eff} - \lambda\, dn_\mathrm{eff}/d\lambda`$ by a central difference of step `dlam_um`, material dispersion included; with `rich` one Richardson step, error $`\lambda`$ times the derivative error |
| `physics_effective_index_at_wavelength` | wraps `Extractor.physics_effective_index` with the wavelength set to $`\lambda`$ (um) and the other solve options held, so it can be differenced in wavelength |
| `Extractor.physics_thermo_optic_slope` | $`dn_\mathrm{eff}/dT = \left[ n_\mathrm{eff}(T + h) - n_\mathrm{eff}(T - h) \right] / 2h`$ with $`h`$ = `dt_k` |
| `Extractor.physics_index_weights_fd` | $`\partial n_\mathrm{eff}/\partial n_i = \left[ n_\mathrm{eff}(n_i + \delta) - n_\mathrm{eff}(n_i - \delta) \right] / 2\delta`$ for si, box, clad (and air) with $`\delta`$ = `dn_idx` |

## convergence.py

| Function | What it computes |
| --- | --- |
| `physics_change_ratio_residual` | $`g(p) = \dfrac{h_3^p - h_2^p}{h_2^p - h_1^p} - \dfrac{f_3 - f_2}{f_2 - f_1}`$, zero at the observed order |
| `validation_richardson_extrapolation` | fits $`f(h) = f_0 + C h^p`$ to the three finest levels: $`p`$ by bisection of $`g`$ on $`[0.05, 12]`$, then $`C = (f_2 - f_1)/(h_2^p - h_1^p)`$, $`f_0 = f_1 - C h_1^p`$, error $`\lvert f_1 - f_0 \rvert`$. With a fixed $`p`$ two levels are enough. If the changes are not monotone or no order fits, $`f_0`$ is the finest value and the error is a change between levels |
| `physics_central_difference` | $`D(h) = \left[ f(x_0 + h) - f(x_0 - h) \right]/2h`$; with the Richardson step $`D = D(h/2) + \left[ D(h/2) - D(h) \right]/3`$ and error $`\lvert D - D(h/2) \rvert`$ |

## properties.py

| Function | What it computes |
| --- | --- |
| `physics_wavelength_sweep` | bent $`n_\mathrm{eff}`$ on the wavelength grid and least-squares fits $`n_\mathrm{eff} = c_0 + c_1 d + c_2 d^2`$ (and a cubic), $`d = \lambda - \lambda_0`$ in nm, with the largest residual of the quadratic |
| `physics_thermal_sweep` | per temperature $`n_\mathrm{eff}`$, $`n_g`$, $`dn_\mathrm{eff}/dT`$ and $`\dfrac{d\lambda}{dT} = \dfrac{\lambda_0}{n_g} \left( \dfrac{dn_\mathrm{eff}}{dT} + n_\mathrm{eff}\, \alpha_L \right)`$ in pm/K, with $`\alpha_L`$ the substrate-clamped expansion of Si; also the thermo-optic part alone and an $`n_\mathrm{eff}(\lambda, T)`$ table |
| `physics_index_weight_block` | finite difference weights $`w_i`$, the perturbation weights of the same mode, and the check $`\sum_i n_{g,i} w_i - n_g`$ (also $`\sum_i n_i w_i`$) |
| `physics_fractions_block` | power and energy fractions per material (Si is core plus slab), mode area, TE fraction, power centroid |
| `physics_radiation_loss` | PML loss in dB/cm for up to five choices of PML thickness, strength and window. The first one is reported, clipped at zero and set to zero below $`10^{-6}`$ dB/cm; the spread is max minus min |
| `physics_jacobian_block` | central differences per nm of width, film and slab at fixed radius: $`\partial n_\mathrm{eff}/\partial p`$, $`\partial \lambda_\mathrm{res}/\partial p = (\lambda_0/n_g)\, \partial n_\mathrm{eff}/\partial p`$, and the same differences of $`n_g`$, $`d\lambda/dT`$ and the PML loss |
| `physics_slab_sweep` | $`n_\mathrm{eff}`$, $`n_g`$ and PML loss for several slab thicknesses |
| `validation_tidy3d_block` | Tidy3D $`n_\mathrm{eff}`$ straight and bent on three grids with Richardson limits; bend shift is bent minus straight, compared with the FEM exact and isotropic shifts |
| `validation_mode_families` | TM0 and TE1, straight and bent. Guided straight if $`n_\mathrm{eff}`$ is above the radiation channel index; guided bent if the PML loss is below 100 dB/cm |
| `validation_decea_comparison` | de Cea 2019 ring: $`n_g`$ referred to the outer radius $`n_g R/R_\mathrm{out}`$, $`\mathrm{FSR} = \lambda^2/(2\pi R\, n_g)`$, the Si index weight as confinement factor, over a film sweep of 80 to 120 nm |

## mesh_checks.py

| Function | What it computes |
| --- | --- |
| `solver_reference_radius` | fixed point $`r = c / \left( 2\pi\, n_g(r)\, \mathrm{FSR} \right)`$: starts from the straight $`n_g`$, then at most 6 passes with the bent $`n_g`$ until $`r`$ moves by less than $`2 \cdot 10^{-5}`$ um |
| `validation_mesh_convergence` | $`n_\mathrm{eff}`$ (straight, exact, isotropic), $`n_g`$, $`dn_\mathrm{eff}/dT`$ and the Si weight on each mesh scale ($`h_\mathrm{core} = 10\ \mathrm{nm} \times`$ scale), each with a Richardson extrapolation |
| `validation_production_mesh_bias` | bias = production value minus $`f_0`$; $`\Delta\lambda_\mathrm{res} = \lambda_0\, \Delta n_\mathrm{eff}/n_g`$; relative radius bias $`-\Delta n_g/n_g`$ |
| `validation_tidy3d_crosscheck_uncertainty` | first-order limit of the two finest Tidy3D grids $`f_0 = f_1 - (f_2 - f_1)\, h_1/(h_2 - h_1)`$, the FEM minus Tidy3D difference for both limits, their distance as the order sensitivity, and resonance equivalents $`\lambda_0\, \Delta n/n_g`$ |

## cross_section.py

`io_extract_cross_section` calls the blocks above in order and adds a few derived numbers.

| Quantity | What it computes |
| --- | --- |
| group index slope | $`dn_g/d\lambda = -\lambda_0 \left( n_+ - 2 n_0 + n_- \right)/h^2`$ with $`h`$ = 5 nm; from the fit, $`n_g = c_0 - \lambda_0 c_1`$ and $`dn_g/d\lambda = -2 \lambda_0 c_2`$ |
| free spectral range | $`c/(2\pi R\, n_g)`$ in THz and $`\lambda_0^2/(2\pi R\, n_g)`$ in nm |
| temperature shape | quadratic fit $`s(T)`$ of $`d\lambda/dT`$, then $`\beta_T = s'(T_0)/s(T_0)`$ at 25 and 105 C |
| material uncertainty | $`(\lambda_0/n_g)\, w_\mathrm{Si}\, \sigma(dn_\mathrm{Si}/dT)`$ in pm/K |
| Si level alternative | $`\Delta\lambda_\mathrm{res} = (\lambda_0/n_g)\, \Delta n_\mathrm{eff}`$ between the two Si index levels |
| radiation Q | $`Q_\mathrm{rad} = 2\pi n_g/(\lambda_0 \alpha)`$ with $`\alpha`$ converted from dB/cm to 1/m |

## tidy3d.py

| Function | What it computes |
| --- | --- |
| `_assembly_grid_boundaries` | grid lines at offset $`+ k\, dl`$ over the fine region; outside, the cell size grows by a factor 1.2 per cell up to `dl_coarse` |
| `solver_tidy3d_neff` | local mode solve at $`f = c/\lambda`$; with a target and several modes it takes the smallest $`\lvert \mathrm{Re}\, n - n_\mathrm{target} \rvert + 10\, \lvert \mathrm{Im}\, n \rvert`$ |
| `solver_tidy3d_mode` | builds the cross-section with grid lines on the sidewalls and horizontal interfaces at cell centres; for a bend $`n_\mathrm{eff} = \tfrac{1}{2}\left( n_{+R} + n_{-R} \right)`$ |

## bend_checks.py

`physics_field_matching_determinant`: a 2-D ring of width $`w`$ (core $`n_1`$ in $`n_2`$), edges $`r_{1,2} = R \mp w/2`$, real order $`\nu`$. The field is $`J_\nu(k_0 n_2 r)`$ inside, $`F_c = A J_\nu(k_0 n_1 r) + B Y_\nu(k_0 n_1 r)`$ in the core and $`Y_\nu(k_0 n_2 r)`$ outside. $`A`$, $`B`$ match the field and its weighted derivative at $`r_1`$; the residual at $`r_2`$ is

```math
D(\nu) = F_c(r_2)\, q_2 n_2\, Y_\nu'(k_0 n_2 r_2) - q_1 n_1 \left[ A J_\nu'(k_0 n_1 r_2) + B Y_\nu'(k_0 n_1 r_2) \right] Y_\nu(k_0 n_2 r_2)
```

with $`q_i = 1`$ for E axial and $`q_i = 1/n_i^2`$ for H axial. `physics_outgoing_determinant` is the same for H axial with a complex $`k`$ in place of $`k_0`$, an integer order $`m`$ and the outgoing $`H_m^{(2)}`$ in place of $`Y_\nu`$ outside.

| Function | What it computes |
| --- | --- |
| `solver_exact_neff` | scans 3000 orders, brackets the sign changes of $`D`$, refines by Brent; $`n_\mathrm{eff} = \nu_\mathrm{max}/(k_0 R)`$ |
| `validation_bessel_benchmark` | FEM (exact and isotropic maps) minus the Bessel value, both polarizations, on a thin y-uniform ring mesh at several mesh sizes |
| `solver_constant_index_neff` | bent TE0 $`n_\mathrm{eff}`$ of the Meep comparison strip with constant indices |
| `validation_meep_check` | order $`m = \mathrm{round}(n_\mathrm{eff}\, 2\pi R/\lambda)`$, then 6 Newton steps on $`g(\lambda) = 2\pi R\, n_\mathrm{eff}(\lambda) - m \lambda`$ with the slope from a 1 nm step, for both maps; compared with the Meep resonance |
| `physics_meep_cylindrical_runs` | runs the cylindrical Meep script per resolution, with and without subpixel averaging; Harminv gives the resonance wavelength |
| `validation_meep_series_verdict` | Richardson in $`h = 1/\mathrm{res}`$ three ways (free order on three levels, first order on two pairs); estimate is the mid-range of the limits, uncertainty their half-range |
| `physics_two_level_limit` | $`f_0 = f_1 - (f_2 - f_1)/(q^p - 1)`$ with $`q = h_2/h_1`$ |
| `solver_order_needed` | bisection on $`p \in [0.2, 5]`$ for the order that puts that limit on a target |
| `validation_meep_order_sensitivity` | free-order fit on every consecutive triple, half-range of the limits, and $`df_0/dp`$ by a central difference over $`p`$ = 0.95 to 1.05 |
| `solver_complex_resonance` | Newton iteration $`k \leftarrow k - D(k)/D'(k)`$ on the outgoing determinant, derivative by a central difference of $`10^{-7}`$ |
| `solver_window_neff` | TE0 $`n_\mathrm{eff}`$ of the 2-D slice without PML |
| `validation_pml_benchmark_2d` | $`Q_\mathrm{exact} = \mathrm{Re}\, k/(2 \lvert \mathrm{Im}\, k \rvert)`$ against $`Q_\mathrm{FEM} = n_g/(2 \lvert \mathrm{Im}\, n_\mathrm{eff} \rvert)`$ for four PML settings, on a ring with the TE slab indices of the rib film and slab; $`\alpha = \tfrac{10}{\ln 10}\, 2\pi n_g/(\lambda Q)`$ |

## bend_study.py

| Function | What it computes |
| --- | --- |
| `io_bend_study` | bend shift = bent minus straight $`n_\mathrm{eff}`$ of the 400 x 200 nm strip for the exact map, the isotropic map and Tidy3D, then the 2-D benchmarks and Meep; the verdict is the largest error against Bessel on the finest mesh |
| `assembly_stored_bend_study` | the same record from stored results, no solver. Excess shift = isotropic minus exact; its ratio between two radii is compared with $`(R_2/R_1)^2`$; a wavelength equivalent uses $`\Delta\lambda = \lambda\, \Delta n_\mathrm{eff}/n_g`$ |

## artifacts.py

| Function | What it computes |
| --- | --- |
| `physics_radius_for_fsr_um` | $`r = \dfrac{c}{2\pi\, n_g\, \mathrm{FSR}}`$ in um |
