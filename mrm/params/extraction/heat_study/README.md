# heat_study

Offline finite-element (FEM) heat conduction study of the ring, its heater and the neighbouring sites. It solves the full stack once, reduces the result to a shared set of decaying modes, checks that reduction against the unreduced model, and writes the reduced-order model (ROM) files, format `thermal_rom/1`, that the simulator's thermal model loads. The stages are run from [../thermal_fem.py](../thermal_fem.py) and the reduction and fitting routines live in [../mor.py](../mor.py).

## Files

| File | What it does |
| --- | --- |
| [settings.py](settings.py) | `RunOptions`: mesh levels, pole count, Krylov shifts per decade, time steps per level and 3-D mesh sizes, with a coarse set for quick runs. |
| [device.py](device.py) | `ThermalConfig` (geometry, stack, boundary and site assumptions with their provenance), the source and observer names, and the material table. |
| [mesh.py](mesh.py) | Material rectangles in (r, z) for the ring model and the site model, the element size field, and the gmsh triangle mesh with one material per triangle. |
| [diffusion.py](diffusion.py) | `AxisymFEM`: assembles the axisymmetric conduction and heat capacity matrices and solves DC, frequency and step responses. |
| [observations.py](observations.py) | Optical mode weights, the 1 W source columns and the temperature averaging rows, for the own ring and for a victim at a distance. |
| [reduction.py](reduction.py) | Krylov models per FEM model, the common pole fit over every source and observer pair, and the comparison of that fit with the full FEM. |
| [extraction.py](extraction.py) | Runs one heater family and film end to end: models, reciprocity check, mesh study, fit ladder, summary numbers, files. |
| [convergence.py](convergence.py) | Tracked scalar outputs at each mesh level, Richardson error estimate and a conservative error bound. |
| [uncertainty.py](uncertainty.py) | Finite difference sensitivities to unpublished geometry, boundary and stack sweeps, and material temperature scaling. |
| [layered_check.py](layered_check.py) | Exact solution of a laterally infinite layered stack and its comparison with the FEM on a structured mesh. |
| [mesh3d.py](mesh3d.py) | 3-D shapes, tetrahedral mesh, `Fem3D`, the iterative solver and the reduced 3-D response of one ring or a bank. |
| [bank_check.py](bank_check.py) | Compares an eight ring 3-D bank with the single ring axisymmetric responses placed at the bank distances. |
| [imec.py](imec.py) | Replicates a published imec ring (heater and waveguide times, tuning efficiency) for the thermal validation targets (VAL-8a to VAL-8e). |
| [artifacts.py](artifacts.py) | Reads and writes the `.npz` and its JSON sidecar with a sha256 check, and compares the FEM heater gain with measured heater efficiency. |
| [sidecars.py](sidecars.py) | Refreshes sidecar fields from stored numbers without a solver and copies the shared check records to every sidecar. |
| [results.py](results.py) | Writes one named comparison as JSON next to the response files. |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`T`$ | temperature rise above the sink | K |
| $`P`$ | source power | W |
| $`k_r, k_z`$ | in-plane and vertical conductivity | W/(m K) |
| $`\rho c`$ | volumetric heat capacity | J/(m^3 K) |
| $`h`$ | contact conductance under the substrate | W/(m^2 K) |
| $`\mathbf{K}, \mathbf{M}`$ | conductance and heat capacity matrices on the free degrees of freedom | W/K, J/K |
| $`\mathbf{B}, \mathbf{C}`$ | source columns (each spreads 1 W) and observer rows (each a weighted average) | 1 |
| $`H`$ | transfer function from a source to an observer | K/W |
| $`r_k, \tau_k`$ | residue and time constant of pole k | K/W, s |
| $`d`$ | centre to centre distance from source to observer | um |
| $`f, s`$ | frequency and Laplace variable, $`s = j 2 \pi f`$ | Hz, 1/s |

## The equation being solved

Heat conduction with an anisotropic conductivity, on a cylinder with the same area as the square die:

```math
\rho c \, \frac{\partial T}{\partial t} = \frac{1}{r} \frac{\partial}{\partial r}\left( r \, k_r \frac{\partial T}{\partial r} \right) + \frac{\partial}{\partial z}\left( k_z \frac{\partial T}{\partial z} \right) + q
```

The axis, the die edge and the top are adiabatic. The bottom either holds $`T = 0`$ or passes the flux $`h T`$ to the sink. Material values are fixed within one solve. With basis functions $`\phi_i`$ the code assembles

```math
\mathbf{M} \frac{d\mathbf{T}}{dt} + \mathbf{K} \mathbf{T} = \mathbf{B} P, \qquad \mathbf{y} = \mathbf{C} \mathbf{T}, \qquad H(s) = \mathbf{C} \left( \mathbf{K} + s \mathbf{M} \right)^{-1} \mathbf{B}
```

and stores every pair as a sum of first order terms with shared time constants:

```math
H(f) = \sum_k \frac{r_k}{1 + j 2 \pi f \tau_k}, \qquad y(t) = \sum_k r_k \left( 1 - e^{-t/\tau_k} \right)
```

## device.py

The die radius is $`r_\mathrm{die} = L_\mathrm{side} / \sqrt{\pi}`$. The doped heater uses the film conductivity times `heater_doping_factor`.

| Function | What it computes |
| --- | --- |
| `_physics_film_conductivity` | Si film conductivity from `mrm.materials`, with the thickness clamped: $`k_\mathrm{film}(T, \max(t, 150\ \mathrm{nm}))`$ |
| `_physics_beol_effective_medium` | Cu and dielectric mix of one metal level with Cu fill $`\phi`$ and via ratio $`v`$: $`k_r = \phi k_\mathrm{Cu} + (1-\phi) k_d`$, $`k_z = v \phi k_\mathrm{Cu} + k_d / \max(1-\phi, 10^{-6})`$, $`\rho c = \phi (\rho c)_\mathrm{Cu} + (1-\phi)(\rho c)_d`$ |
| `physics_material_table` | $`(k_r, k_z, \rho c)`$ per material at one temperature. The shell around a metal heater of thickness $`t_s`$ carries the boundary resistance $`R_b`$ (m^2 K/W): $`k_\mathrm{shell} = t_s / (R_b + t_s / k_\mathrm{ox})`$ |

## diffusion.py

Coordinates are in um, so the conductivities are multiplied by 1e-6, the heat capacity by 1e-18 and $`h`$ by 1e-12 to give W/K and J/K. Elements are P2 triangles (P1 if `order` is not 2). A Dirichlet bottom removes its degrees of freedom; a Robin bottom keeps them all.

| Function | What it computes |
| --- | --- |
| `_physics_axisymmetric_conduction_form` | $`K_{ij} = \int 2 \pi r \left( k_r \, \partial_r \phi_i \, \partial_r \phi_j + k_z \, \partial_z \phi_i \, \partial_z \phi_j \right) dA`$ |
| `_physics_axisymmetric_capacity_form` | $`M_{ij} = \int 2 \pi r \, \rho c \, \phi_i \phi_j \, dA`$ |
| `_physics_axisymmetric_robin_form` | added to $`\mathbf{K}`$ on the bottom facets: $`\int 2 \pi r \, h \, \phi_i \phi_j \, ds`$ |
| `_physics_axisymmetric_region_load_form` | $`b_i = \int 2 \pi r \, w \, \phi_i \, dA`$ for a density $`w`$ per region |
| `assembly_region_vector` | that load divided by its sum, $`\mathbf{b} / \sum_i b_i`$, so a column spreads 1 W and a row is a volume average |
| `assembly_point_vector` | point weighted row $`v_i = \sum_p w_p \phi_i(x_p)`$ with $`\sum_p w_p = 1`$ |
| `solver_dc_gains` | $`H(0) = \mathbf{C} \mathbf{K}^{-1} \mathbf{B}`$ with one sparse LU of $`\mathbf{K}`$ |
| `solver_frequency_response` | $`H(f) = \mathbf{C} (\mathbf{K} + j 2 \pi f \mathbf{M})^{-1} \mathbf{B}`$, one LU per nonzero frequency |
| `assembly_krylov_rom` | rational Krylov basis at real shifts from 1 mHz to 3 GHz plus zero, then Galerkin projection to the modal form above (built in `mor.py`) |

`solver_step_response` integrates a unit power step with TR-BDF2. With $`g = 2 - \sqrt{2}`$, $`a = g/2`$, $`c_1 = 1/(g(2-g))`$ and $`c_2 = (1-g)^2/(g(2-g))`$, each step of size $`\Delta t`$ is a trapezoidal stage to $`t + g \Delta t`$ and a BDF2 stage to $`t + \Delta t`$:

```math
\begin{aligned}
(\mathbf{M} + a \Delta t \, \mathbf{K}) \, \mathbf{T}_g &= \mathbf{M} \mathbf{T}_n - a \Delta t \, \mathbf{K} \mathbf{T}_n + g \Delta t \, \mathbf{B} \\
(\mathbf{M} + a \Delta t \, \mathbf{K}) \, \mathbf{T}_{n+1} &= c_1 \mathbf{M} \mathbf{T}_g - c_2 \mathbf{M} \mathbf{T}_n + a \Delta t \, \mathbf{B}
\end{aligned}
```

The step starts at `dt0` and doubles after every `n_per_level` steps, so one LU serves each level.

## observations.py

Model A is one ring at the axis with the sources heater, waveguide absorption and junction. Model B is the driver and aggressor disks at the axis in the plain stack. A cross row observes a victim whose centre is $`d`$ away, assuming the source field is radially symmetric.

| Function | What it computes |
| --- | --- |
| `_physics_mode_weight_points` | TE0 weights at cross-section points from a femwell solve: observer $`w_\mathrm{obs} = n \, \tfrac{dn}{dT} \, \lvert E \rvert^2 \, dA`$, source $`w_\mathrm{src} = \lvert E \rvert^2 \, dA`$ in Si only. The mode is the TE mode with the most power in the core, and the solve fails if that is below 0.3. With `uniform_core` both are equal weights on a 21 by 9 grid over the rib |
| `_physics_mode_weight_arrays` | `_physics_mode_weight_points` returned as plain arrays $`(r, z, w_\mathrm{obs}, w_\mathrm{src})`$ and the method record, the form a subprocess can hand back |
| `physics_mode_weight` | runs `_physics_mode_weight_arrays` in a short-lived subprocess so the femwell memory is released; `uniform_core` is computed in place |
| `_helper_bin_points` | merges points into square cells; each cell sits at the centroid weighted by $`w_\mathrm{obs} + w_\mathrm{src}`$ and cells below 1e-7 of the largest are dropped |
| `_helper_annulus_points` | sweeps a victim cross-section point $`(r_p, z_p)`$ around its own centre: $`\rho = \sqrt{d^2 + r_p^2 + 2 d r_p \cos\varphi}`$, weight $`w_p r_p`$ |
| `_helper_disk_points` | polar grid on a disk of radius $`a`$ centred at $`d`$: $`\rho = \sqrt{(d + r\cos\theta)^2 + (r\sin\theta)^2}`$, weight $`r`$ |
| `assembly_ring_model` | columns: heater uniform in the heater body, absorption $`\propto w_\mathrm{src} \, r`$, junction with density $`\propto 1/t^2`$ in the rib and the slab within `contact_offset_um` ($`t`$ is the local Si thickness). Own ring row $`\propto w_\mathrm{obs} \, r`$ |
| `assembly_site_model` | columns: driver uniform on the inner disk, aggressor uniform on the whole disk; rows at the site distances $`d = \lVert \mathbf{o}_a - \mathbf{o}_b \rVert`$ from the site offsets |

## reduction.py

| Function | What it computes |
| --- | --- |
| `assembly_roms` | Krylov model and exact $`H(0)`$ per FEM model, with the check $`\max \lvert H_\mathrm{rom}(0) - H(0) \rvert / \lvert H(0) \rvert`$ |
| `solver_fit_models` | one shared set of $`\tau_k`$ fitted to all pairs from the Krylov model sampled on 126 frequencies (1 mHz to about 3 GHz) and 111 times (0.1 ns to 10 s), with the exact $`H(0)`$ imposed. Heater to heater and absorption to ring residues are kept non-negative. Records the cancellation measure $`\max_k \lvert r_k \rvert / \lvert H(0) \rvert`$ |
| `_solver_fit_from_responses` | the fit step of `solver_fit_models`: passes the sampled responses to `solver_fit_common_foster` in `mor.py`, polishing on the self pairs and the cross pairs at the `polish_d` distances, computes the cancellation measure, and sorts the residues and DC gains of each pair into the self and cross arrays |
| `solver_reference_data` | full FEM $`H(f)`$ at the 16 check frequencies and the TR-BDF2 step response. A second run at twice the step gives the error estimate $`\tfrac{1}{3} \max \lvert y_{2\Delta t} - y_{\Delta t} \rvert / \lvert H(0) \rvert`$ over 10 ns to 10 ms |
| `validation_rom_against_fem` | errors of the fitted model against the full FEM up to 1 MHz in dB and degrees, and in time $`\max_t \lvert \Delta y \rvert / y(\infty)`$ over 10 ns to 10 ms. Non-collocated pairs count only where $`\lvert H \rvert \ge 10^{-3} \lvert H(0) \rvert`$. Pass limits: 2 % in time, 0.3 dB, 3 degrees |

## extraction.py

| Function | What it computes |
| --- | --- |
| `solver_fit_ladder` | tries (pole count, minimum pole ratio) rungs and keeps the first that passes the limits and the residue bounds (8 for self pairs, 25 for cross pairs up to 300 um). If none passes, keeps the lowest score, where the score is the largest ratio of an error or a residue bound to its limit |
| `io_extract_thermal_rom` | reciprocity check $`\lvert Z_\mathrm{fwd} - Z_\mathrm{rev} \rvert / \lvert Z_\mathrm{fwd} \rvert`$ between heater to ring and ring weights to heater. Summary: DC gains in K/mW, crosstalk fraction $`H_\mathrm{cross}(0) / H_\mathrm{self}(0)`$ at the pitch, 63 % and 10 % rise times, and the bottom contact floor $`1 / (h \, \pi r_\mathrm{die}^2)`$ |

## convergence.py

| Function | What it computes |
| --- | --- |
| `physics_key_metrics` | the scalars tracked across mesh levels and sweeps: DC gains $`10^{-3} H(0)`$ in K/mW, crosstalk fraction at the pitch, and the times at which the step response reaches 63 % and 10 % of $`H(0)`$ |

`validation_richardson_mesh_error` takes the last three levels $`f_1, f_2, f_3`$ (coarse to fine) with refinement ratio $`R_h`$. When the changes shrink:

```math
p = \frac{\ln\left( (f_2 - f_1)/(f_3 - f_2) \right)}{\ln R_h}, \qquad f_\infty = f_3 + \frac{f_3 - f_2}{R_h^{\,p} - 1}, \qquad e = \frac{\lvert f_3 - f_\infty \rvert}{\lvert f_\infty \rvert}
```

with $`p`$ clamped to [1, 6] in the extrapolation. Otherwise $`e = \max(\lvert f_3 - f_2 \rvert, \lvert f_2 - f_1 \rvert) / \lvert f_3 \rvert`$. The reported `gci_rel` is $`1.25 \, e`$. `validation_mesh_convergence_study` then replaces $`f_3`$ by the production level value in $`e`$.

`validation_conservative_mesh_bound` normalizes the last two changes and the change after the production level by the production value, $`c_1 = (f_2 - f_1)/\lvert f_\mathrm{prod} \rvert`$, $`c_2 = (f_3 - f_2)/\lvert f_\mathrm{prod} \rvert`$, $`c_a = (f_3 - f_\mathrm{prod})/\lvert f_\mathrm{prod} \rvert`$. If the changes have the same sign, shrink, and exceed the re-meshing noise 1e-4, it adds the geometric tail with $`q = c_2/c_1`$:

```math
b = \left\lvert c_a + \frac{c_2 \, q}{1 - q} \right\rvert
```

Otherwise $`b = \max(\lvert c_1 \rvert, \lvert c_2 \rvert, \lvert c_a \rvert)`$. The bound is never below $`e`$.

## uncertainty.py

| Function | What it computes |
| --- | --- |
| `_physics_metrics_for` | `physics_key_metrics` of one configuration at one mesh level: builds the ring and site models with a cross row only at the pitch, with a new mode weight unless one is passed in |
| `physics_uncertainty_study` | forward difference log sensitivity of each metric $`m`$ to each parameter $`x`$ with step $`\Delta x`$: $`\tfrac{\partial \ln m}{\partial x} = (\ln \lvert m(x + \Delta x) \rvert - \ln \lvert m(x) \rvert) / \Delta x`$. One sigma share $`\lvert \partial \ln m / \partial x \rvert \, \sigma_x`$, total $`\sigma_{\ln} = \sqrt{\sum_x (\cdot)^2}`$, suggested range $`e^{\pm 2 \sigma_{\ln}}`$. Sweeps and temperatures 300 to 400 K are stored as ratios to the base run |
| `io_stage_uncertainty` | per pair DC and time constant ratios against temperature; the crosstalk DC ratio is the crosstalk fraction ratio times the own ring ratio |

## layered_check.py

`LayeredAnalytic` is an independent solution for a laterally infinite stack: Hankel transform in radius with wavenumber $`\xi`$, and a thermal transmission line in height.

`physics_green_response`: each layer of thickness $`d_l`$ has

```math
\gamma = \sqrt{\frac{k_r \xi^2 + s \, \rho c}{k_z}}, \qquad Y_c = k_z \gamma, \qquad Y_\mathrm{in} = Y_c \, \frac{Y_L + Y_c \tanh(\gamma d_l)}{Y_c + Y_L \tanh(\gamma d_l)}
```

The bottom load is $`h`$ (Robin) or 1e30 (Dirichlet) and the top load is zero. At the source plane $`\theta = 1/(Y_\mathrm{down} + Y_\mathrm{up})`$, and each layer between source and observer multiplies $`\theta`$ by $`1 / \left( \cosh(\gamma d_l) \, (1 + (Y_L/Y_c) \tanh(\gamma d_l)) \right)`$, with the real part of $`\gamma d_l`$ clipped at 600 in the cosh.

`physics_annulus_transform`: normalized transform of a uniform annulus $`a_1 < r < a_2`$ (a disk when $`a_1 \le 0`$):

```math
O(\xi) = \frac{2 \left( a_2 J_1(\xi a_2) - a_1 J_1(\xi a_1) \right)}{\xi \left( a_2^2 - a_1^2 \right)}
```

`physics_transfer_response`: volume average annular source to annular observer at centre distance $`d`$, with $`\bar{\theta}`$ averaged over both height spans by 4 point Gauss-Legendre rules and the integral done by the trapezoid rule on a log, linear, log grid:

```math
H(s) = \int_0^{\xi_\mathrm{max}} O_\mathrm{src}(\xi) \, O_\mathrm{obs}(\xi) \, J_0(\xi d) \, \bar{\theta}(\xi, s) \, \frac{\xi}{2\pi} \, d\xi
```

| Function | What it computes |
| --- | --- |
| `assembly_layered_tensor_mesh` | structured triangle mesh aligned with every interface, graded away from the rib and the film (no gmsh) |
| `io_stage_analytic` | $`\lvert H_\mathrm{FEM} - H_\mathrm{analytic} \rvert / \lvert H_\mathrm{analytic} \rvert`$ and the same difference over the FEM self DC gain, for the self, heater annulus and victim pairs. The Robin stack is compared only at 100 Hz and above |

## mesh3d.py

`Fem3D` uses P1 tetrahedra with the same boundaries and unit factors as `AxisymFEM`, without the $`2 \pi r`$ factor.

| Function | What it computes |
| --- | --- |
| `_physics_conduction_form_3d` | $`K_{ij} = \int \left( k_r (\partial_x \phi_i \partial_x \phi_j + \partial_y \phi_i \partial_y \phi_j) + k_z \, \partial_z \phi_i \partial_z \phi_j \right) dV`$ |
| `_physics_capacity_form_3d` | $`M_{ij} = \int \rho c \, \phi_i \phi_j \, dV`$ |
| `_physics_robin_form_3d` | added to $`\mathbf{K}`$ on the bottom facets: $`\int h \, \phi_i \phi_j \, dS`$ |
| `_physics_region_load_form_3d` | $`b_i = \int \chi \, \phi_i \, dV`$ with $`\chi = 1`$ in the named shapes; `assembly_region_vector` divides by $`\sum_i b_i`$ |
| `Fem3D.assembly_point_vector` | $`v_i = \sum_p w_p \lambda_i(x_p)`$ where $`\lambda_i`$ are the barycentric coordinates in the containing tetrahedron |
| `helper_locate_tets` | finds that tetrahedron among the nearest centroids by solving $`\mathbf{E} \mathbf{l} = \mathbf{x} - \mathbf{v}_0`$ for three coordinates, $`\lambda_0 = 1 - \sum_m l_m`$; inside when every $`\lambda \ge -10^{-9}`$ |
| `solver_amg_factory` | picks the preconditioner for `_solver_conjugate_gradient_columns`. Smoothed aggregation AMG is used when the median of $`A_{ii} / \sum_{j \ne i} \lvert A_{ij} \rvert`$ is below 1.05 and its operator complexity is below 2.5; otherwise Jacobi |
| `_solver_conjugate_gradient_columns` | solves $`\mathbf{A} \mathbf{x}_j = \mathbf{b}_j`$ for each right-hand side column by preconditioned conjugate gradients (`scipy.sparse.linalg.cg`, relative tolerance 1e-11, at most 2000 iterations). A zero column gives zero, and a column that does not converge raises |
| `helper_ring_observer_points_3d` | sweeps the mode weight cross-section around a ring centre at 48 angles with weight $`w_\mathrm{obs} \, r`$ |
| `physics_three_d_response` | $`H(0) = \mathbf{C} \mathbf{K}^{-1} \mathbf{B}`$ for the heaters of the driven rings, and the Krylov modal model with shifts from 10 mHz to 100 MHz plus zero |

## bank_check.py

All 3-D comparisons use a Dirichlet bottom under 200 um of substrate. $`y_\mathrm{ax}`$ is the axisymmetric single ring response at the exact bank distance, $`y_\mathrm{s}`$ the 3-D single ring probed at the victim position, $`y_\mathrm{bank}`$ the 3-D bank.

| Function | What it computes |
| --- | --- |
| `io_stage_three_d` | per crosstalk pair over 10 ns to 10 ms: superposition error $`\max_t \lvert y_\mathrm{bank} - y_\mathrm{ax} \rvert / H_\mathrm{ax}(0)`$ and multibody part $`\max_t \lvert y_\mathrm{bank} - y_\mathrm{s} \rvert / H_\mathrm{s}(0)`$. At DC the split is $`1 + e_\mathrm{dc} = (1 + e_\mathrm{disc})(1 + e_\mathrm{multi})`$ with $`e_\mathrm{disc} = H_\mathrm{s}(0)/H_\mathrm{ax}(0) - 1`$ and $`e_\mathrm{multi} = H_\mathrm{bank}(0)/H_\mathrm{s}(0) - 1`$. Also the lead effect, the error of log-log and linear interpolation of the distance table, and four silicide arcs against two full annuli |
| `packing_superposition_record` | pass flag: superposition error below 0.10 |

## imec.py

| Function | What it computes |
| --- | --- |
| `_physics_table_heat_capacity` | $`\rho c = \rho \, c_p`$ from a Table I density (kg/m^3) and specific heat (J/(kg K)) |
| `physics_imec_material_table` | the published Table I materials with $`\rho c`$ from `_physics_table_heat_capacity` and the same Cu mix as `_physics_beol_effective_medium` |
| `_physics_neff_femwell` | $`n_\mathrm{eff}`$ of the bent rib TE0 at one wavelength and temperature, read from the femwell solve of `_physics_mode_weight_points` |
| `_physics_dlambda_dt_arrays` | resonance shift from `_physics_neff_femwell` by central differences of 10 K and 5 nm: $`n_g = n_\mathrm{eff} - \lambda \, \tfrac{\partial n_\mathrm{eff}}{\partial \lambda}`$, $`\tfrac{d\lambda}{dT} = \tfrac{\lambda}{n_g} \left( \tfrac{\partial n_\mathrm{eff}}{\partial T} + n_\mathrm{eff} \, \alpha_L \right)`$, where $`\alpha_L`$ is the linear expansion of Si (1/K). Reported in pm/K, with and without the expansion term |
| `physics_mode_dlambda_dt` | runs `_physics_dlambda_dt_arrays` in a subprocess so the femwell memory is released |
| `physics_imec_response` | heater and waveguide gains $`10^{-3} H(0)`$ in C/mW, their 63 % times, coupling $`H_\mathrm{wg}(0) / H_\mathrm{heater}(0)`$, and a two pole fit with shares $`r_k / H_\mathrm{wg}(0)`$ |
| `io_stage_val8` | tuning efficiency (pm/mW) = gain (C/mW) times $`d\lambda/dT`$ (pm/K); relative error $`\text{predicted}/\text{target} - 1`$ against each tolerance. The geometry search score is $`\sqrt{\tfrac{1}{3} \sum_i \ln^2(x_i / x_i^\mathrm{target})}`$ over heater time, waveguide time and efficiency |

The full undercut is modelled as a cylinder of radius $`\sqrt{27 \cdot 45 / \pi}`$ um, the area of the published 27 by 45 um opening.

## artifacts.py

| Function | What it computes |
| --- | --- |
| `physics_dlambda_dt_hypotheses` | the candidate $`d\lambda/dT`$ values in pm/K; the solver one is read from the modes file of the same film and linearly interpolated to 25 C |
| `physics_rom_dc_scale` | how far the FEM heater gain is from the measured heater efficiency $`\eta`$ (nm/mW), for every pair of hypotheses: $`\text{scale} = 10^3 \eta / (Z \cdot d\lambda/dT)`$ with $`Z`$ in K/mW, and the required gain $`10^3 \eta / (d\lambda/dT)`$. Flagged outside [0.5, 2] |

## sidecars.py

| Function | What it computes |
| --- | --- |
| `physics_lightmatter_2025_rom_dc_scales` | the same scale for each stored geometry variant, from its stored $`Z`$ |
| `validation_analytic_disagreements` | lists layered check points with relative error above 0.01, each with its response as a fraction of the self DC response, $`\lvert H_\mathrm{analytic} \rvert / \lvert H_\mathrm{self}(0) \rvert`$ |
