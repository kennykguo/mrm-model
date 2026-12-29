# extraction

Offline solvers that write device data for the simulator: waveguide modes, ring to bus coupling, heat conduction, and the reduction of the heat model to a few time constants. The simulator reads the saved JSON and NPZ files and never imports this folder, so look here only to regenerate or check that data.

## Files

| File | What it does |
| --- | --- |
| [common.py](common.py) | re-exports the shared pieces of `mode_study/` (cross-sections, material indices, meshes, the finite-element (FEM) mode solver, file I/O) under one name; no math of its own |
| [modes.py](modes.py) | command line for the mode extraction; runs the bend study and one extraction per cross-section from `mode_study/` |
| [mode_study/](mode_study/README.md) | finite element mode solver for straight and bent guides, and the quantities taken from the modes |
| [coupling.py](coupling.py) | command line and driver for the coupler extraction; builds the power coupling tables, picks the through and drop gaps, and takes the derivatives |
| [coupler_fields.py](coupler_fields.py) | samples the bus and ring mode fields on a grid and computes the coupling by field overlap (method A) and by supermodes (method B) |
| [coupler_validation.py](coupler_validation.py) | repeats methods A and B on a 2-D effective index model and compares them with a full-wave Meep simulation (method C) |
| [thermal_fem.py](thermal_fem.py) | command line for the heat study; runs the stages `extract`, `uncertainty`, `analytic`, `3d`, `val8`, `propagate` from `heat_study/` |
| [heat_study/](heat_study/README.md) | finite element heat conduction of a ring in its chip stack, and the fit of its reduced thermal response |
| [mor.py](mor.py) | model order reduction: rational Krylov projection of the heat model, and the shared pole fit that the runtime reads |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`\lambda`$, $`k_0 = 2\pi/\lambda`$ | wavelength, vacuum wavenumber | um, rad/um |
| $`R`$, $`w`$, $`g_0`$ | ring centreline radius, guide width, closest edge to edge gap | um |
| $`\beta`$, $`\nu = \beta_\mathrm{ring} R`$ | propagation constant, azimuthal order of the bent mode | rad/um, 1 |
| $`K^2`$, $`t^2`$ | power coupled across and power kept in the bus, per pass | 1 |
| $`\mathbf{K}`$, $`\mathbf{M}`$ | conductance and heat capacity matrices of the heat model | W/K, J/K |
| $`\mathbf{B}`$, $`\mathbf{C}`$ | power distribution of the sources, averaging weights of the observers | 1 |
| $`\tau_k`$, $`r_k`$ | shared time constants, residues of one source and observer pair | s, K/W |
| $`s = j 2\pi f`$ | Laplace variable | rad/s |

Optical fields use $`\exp(j\omega t - j\beta s)`$. Magnetic fields are stored as $`\eta_0 \mathbf{H}`$.

## coupler_fields.py

The bus is straight along $`z`$ with its centre at $`x = 0`$. The ring centre is at $`x = -D`$ with $`D = R + w_r/2 + g_0 + w_b/2`$. Both isolated modes are normalized to unit power.

`packing_sampled_mode_fields` samples a FEM mode on a uniform grid and gets $`\eta_0 \mathbf{H}`$ from the curl of $`\mathbf{E}`$ by finite differences, with $`\rho = 1 + u/R`$ for the ring and $`\rho = 1`$ for the bus:

```math
\begin{aligned}
H_x &= \frac{j}{k_0 \rho}\left(\partial_y E_s + j\beta E_y\right) \\
H_y &= \frac{j}{k_0 \rho}\left(-j\beta E_x - \partial_u E_s\right) \\
H_s &= \frac{j\rho}{k_0}\left(\partial_u E_y - \partial_y E_x\right)
\end{aligned}
```

The physical third components are $`E_s/\rho`$ and $`H_s/\rho`$. The fields are scaled so that the FEM power integral $`\tfrac{1}{2}\mathrm{Re}\int (\mathbf{E}\times\mathbf{H}^*)\cdot\hat{s}\,dA`$ is 1; `power_grid` is the same integral summed on the grid as a check.

`physics_coupling_from_field_overlap` (method A). At each plane $`z`$ the ring fields are interpolated in $`u = r - R`$ (using $`D_r = \varepsilon E_r`$, which is continuous across the sidewalls), rotated by $`\theta = \mathrm{atan2}(z, x + D)`$ into $`(x, y, z)`$ and multiplied by $`\exp(-j\nu\theta)`$; the bus fields get $`\exp(-j\beta_\mathrm{bus} z)`$. The plane integrals are

```math
\begin{aligned}
P_{ji} &= \frac{1}{4}\int \left(\mathbf{E}_j^* \times \mathbf{H}_i + \mathbf{E}_i \times \mathbf{H}_j^*\right)\cdot\hat{z}\,dA \\
K_{ji} &= \frac{k_0}{4}\int \Delta\varepsilon_i\, \mathbf{E}_j^* \cdot \mathbf{E}_i\,dA
\end{aligned}
```

where $`\Delta\varepsilon_i = n_\mathrm{si}^2 - \varepsilon_\mathrm{bg}(y)`$ over the core of the guide that is not $`i`$. The diagonal of $`\mathbf{P}`$ is set to 1. The amplitudes $`\mathbf{c} = (c_\mathrm{bus}, c_\mathrm{ring})`$ follow

```math
\mathbf{P}\,\frac{d\mathbf{c}}{dz} = -j\,\mathbf{K}\,\mathbf{c},
\qquad
\mathbf{T} \leftarrow \exp\left(\tfrac{1}{2}\left(\mathbf{G}_k + \mathbf{G}_{k+1}\right) dz\right)\mathbf{T},
\qquad
\mathbf{G} = -j\,\mathbf{P}^{-1}\mathbf{K}
```

from $`-z_\mathrm{max}`$ to $`z_\mathrm{max}`$, with $`z_\mathrm{max} = \min\left(0.8R, \sqrt{2.8\,(R + w_r/2)}\right)`$ by default. The outputs are $`K^2 = \lvert T_{10} \rvert^2`$, $`t^2 = \lvert T_{00} \rvert^2`$, the power balance $`\mathbf{c}^H \mathbf{P}_\mathrm{end} \mathbf{c}`$ for unit bus input (about 1), and the first order value $`-j\int K_{rb}\,dz`$.

| Function | What it computes |
| --- | --- |
| `_physics_cross_power_overlap` | the $`P_{ji}`$ sum above over grid cells of area $`dA`$ |
| `CouplerGeom.physics_background_permittivity` | $`\varepsilon_\mathrm{bg}(y)`$: $`n_\mathrm{box}^2`$ for $`y < 0`$, $`n_\mathrm{si}^2`$ inside the slab, $`n_\mathrm{clad}^2`$ above; $`n_\mathrm{clad}^2`$ everywhere in the 2-D model |
| `CouplerGeom.physics_bus_permittivity` | $`n_\mathrm{si}^2`$ where $`\lvert x \rvert < w_b/2`$ at core heights, else $`\varepsilon_\mathrm{bg}`$ |
| `CouplerGeom.physics_ring_permittivity_local` | $`n_\mathrm{si}^2`$ where $`\lvert u \rvert < w_r/2`$ at core heights, else $`\varepsilon_\mathrm{bg}`$ |
| `physics_coupling_from_supermodes` | coupling rate of two parallel straight guides from their even and odd TE supermodes, $`\kappa(g) = \pi (n_\mathrm{even} - n_\mathrm{odd})/\lambda`$ in 1/um, one row per gap |
| `CouplerModel.physics_overlap_coupling` | method A at one wavelength and gap, using the cached sampled fields |

`physics_integrated_supermode_coupling` (method B). $`\ln\kappa(g)`$ is fitted with a quadratic in $`g`$. With $`R_o = R + w/2`$, $`\nu = n_\mathrm{ring} k_0 R`$ and $`\beta_\mathrm{bus} = n_\mathrm{bus} k_0`$:

```math
\begin{aligned}
g(z) &= g_0 + R_o - \sqrt{R_o^2 - z^2} \\
\Delta(z) &= \nu \arcsin\left(z / r_\mathrm{phase}\right) - \beta_\mathrm{bus} z \\
\frac{d\mathbf{c}}{dz} &=
\begin{bmatrix} 0 & -j\kappa e^{-j\Delta} \\ -j\kappa e^{+j\Delta} & 0 \end{bmatrix}\mathbf{c}
\end{aligned}
```

$`r_\mathrm{phase}`$ is $`R`$ by default (or the outer edge, or the gap centre). Each step of $`dz`$ uses the matrix exponential with midpoint $`\kappa`$ and $`\Delta`$, over $`\lvert z \rvert \le \min(5, 0.8R)`$ um. It returns $`K^2 = \lvert T_{10} \rvert^2`$ and, without the mismatch, $`K^2 = \sin^2\left(\int \kappa\,dz\right)`$.

## coupling.py

`io_extract_coupling` runs method A over the gap table, calls `solver_design_gaps`, checks grid and mesh convergence at the through gap, fills the $`K^2(\lambda, g)`$ table, and takes central differences of $`\ln K^2`$ in wavelength, gap, width, film and slab thickness.

| Function | What it computes |
| --- | --- |
| `physics_power_coupling_for_q` | per pass coupling for a decay rate Q, $`K^2 = 1 - \exp\left(-2\pi f / (\mathrm{FSR}\cdot Q)\right)`$ with $`f = c/\lambda`$ |
| `_helper_interp_gap_for_k2` | gap at a target $`K^2`$ by PCHIP interpolation of the gap against $`\ln K^2`$; outside the table, a straight line in $`\ln K^2`$ through the two end points |
| `_solver_gap_for_q` | the two functions above chained: Q to $`K^2`$ to gap, flagged when extrapolated |
| `_physics_coupler_block` | one coupler at its design gap: $`\partial \ln K^2/\partial\lambda`$ by central difference over $`\pm h`$ and $`\pm h/2`$, $`\partial \ln K^2/\partial g`$ over $`\pm 5`$ nm, coupler phase $`-\arg t_\mathrm{ring}`$, and $`Q_e = 2\pi f / \left(\mathrm{FSR}\cdot(-\ln(1 - K^2))\right)`$ |
| `_physics_bus_index`, `_physics_ring_index` | real part of the straight and bent mode effective index, for method B |

`solver_design_gaps` turns the Q and notch targets into gaps. With $`x = \kappa_d/\kappa`$ the drop fraction, $`Q_i`$ the intrinsic Q, $`Q_L`$ the loaded Q and $`r = 10^{-\mathrm{notch}/20}`$ the field amplitude of the notch:

```math
\begin{aligned}
\text{critical:}\quad & Q_L = \tfrac{1}{2} Q_i (1 - 2x), \qquad \frac{1}{Q_e} = \frac{1}{Q_i} + \frac{x}{Q_L} \\
\text{under } (-),\ \text{over } (+):\quad & Q_e = \frac{2 Q_L}{1 \pm r}, \qquad Q_i' = \frac{2 Q_L}{1 \mp r}, \qquad \frac{1}{Q_i} = \frac{1}{Q_i'} - \frac{x}{Q_L} \\
\text{drop:}\quad & Q_d = Q_L / x
\end{aligned}
```

Each $`Q_e`$ or $`Q_d`$ goes through `_solver_gap_for_q`. The drop gaps use the critical $`Q_L`$.

## coupler_validation.py

| Function | What it computes |
| --- | --- |
| `physics_effective_index_model_indices` | indices of the 2-D model: core $`n_1`$ is the TE slab index of the full film; cladding $`n_2`$ is the TE slab index of the slab (rib) or the cladding index (strip) |
| `physics_meep2d_coupling` | runs the 2-D Meep script once per gap and resolution; the script reports $`K^2 = \lvert c_\mathrm{ring} \rvert^2 / \lvert c_\mathrm{in} \rvert^2`$ and $`t^2 = \lvert c_\mathrm{bus} \rvert^2 / \lvert c_\mathrm{in} \rvert^2`$ from mode monitor coefficients at five frequencies |
| `_packing_sample_1d` | the sampling of `packing_sampled_mode_fields` with $`\partial_y = 0`$, normalized so that $`\tfrac{1}{2}\mathrm{Re}\sum (E_x H_y^* - E_y H_x^*)\,du = 1`$ per unit height |
| `validation_meep2d_coupling` | methods A and B on the 2-D model (B with $`\kappa = \pi(n_\mathrm{even} - n_\mathrm{odd})/\lambda`$ from two parallel 2-D guides) next to the Meep rows |

In `coupling.py` the Meep value at a gap is the mean of the two finest resolutions and its uncertainty is half their difference.

## mor.py

The heat model from the FEM is

```math
\mathbf{M}\,\frac{d\mathbf{T}}{dt} + \mathbf{K}\,\mathbf{T} = \mathbf{B}\,P,
\qquad
\mathbf{H}(s) = \mathbf{C}\left(\mathbf{K} + s\mathbf{M}\right)^{-1}\mathbf{B}
```

and the runtime form is a Foster sum with poles shared by every source and observer pair:

```math
H(s) = \sum_k \frac{r_k}{1 + s\tau_k}
```

| Function | What it computes |
| --- | --- |
| `Foster.physics_dc_gain` | $`H(0) = \sum_k r_k`$ |
| `Foster.physics_frequency_response` | $`H(j 2\pi f) = \sum_k r_k / (1 + j 2\pi f \tau_k)`$ |
| `Foster.physics_step_response` | $`y(t) = \sum_k r_k \left(1 - e^{-t/\tau_k}\right)`$ |
| `Foster.physics_time_to_fraction` | first time where $`y(t)/H(0)`$ reaches a fraction (default $`1 - e^{-1}`$), on a 4001 point log time grid with linear interpolation in $`\ln t`$ |
| `helper_log_shifts` | real shifts $`\sigma = 2\pi f`$, log spaced in $`f`$, with $`\sigma = 0`$ first |
| `solver_splu_factory` | SuperLU factorization of $`\mathbf{K} + \sigma\mathbf{M}`$; returns the solve |
| `_GrowingBasis.assembly_append_orthonormal` | classical Gram-Schmidt applied twice; a unit column is dropped when its remainder norm is below `tol` |
| `assembly_rational_krylov_basis` | orthonormal $`\mathbf{V}`$ spanning $`\left[(\sigma\mathbf{M} + \mathbf{K})^{-1}\mathbf{M}\right]^m (\sigma\mathbf{M} + \mathbf{K})^{-1}\mathbf{B}`$ for every shift $`\sigma`$ and $`m = 0 \ldots`$ `n_moments` $`- 1`$ |
| `helper_log_pole_grid` | log spaced $`\tau`$ from $`\tau_\mathrm{max}`$ down to $`\tau_\mathrm{min}`$ |
| `helper_separate_poles` | moves neighbours closer than `min_ratio` apart about their geometric mean $`c`$: $`c\sqrt{\rho_\mathrm{min}}`$ and $`c/\sqrt{\rho_\mathrm{min}}`$, up to 50 passes |
| `_assembly_foster_design` | basis columns $`1/(1 + s\tau_k)`$ and $`1 - e^{-t/\tau_k}`$ |
| `validation_time_errors` | $`\max_t \lvert y_\mathrm{model} - y_\mathrm{ref} \rvert / \lvert H_{0,\mathrm{ref}} \rvert`$ over a time window |
| `validation_freq_errors` | largest $`\lvert 20\log_{10}\lvert H_\mathrm{model}/H_\mathrm{ref} \rvert \rvert`$ in dB and largest phase of the ratio in degrees, optionally only where $`\lvert H_\mathrm{ref} \rvert \ge b\,\lvert H_{0,\mathrm{ref}} \rvert`$ |

`assembly_galerkin_modal` projects on $`\mathbf{V}`$ and diagonalizes. The reduced matrices are symmetrized, the eigenvectors satisfy $`\mathbf{x}_k^T \mathbf{M}_r \mathbf{x}_k = 1`$, and a rate $`\lambda_k \le 0`$ raises an error:

```math
\begin{aligned}
\mathbf{K}_r &= \mathbf{V}^T \mathbf{K} \mathbf{V}, \qquad \mathbf{M}_r = \mathbf{V}^T \mathbf{M} \mathbf{V}, \qquad \mathbf{K}_r \mathbf{x}_k = \lambda_k \mathbf{M}_r \mathbf{x}_k \\
\tau_k &= \frac{1}{\lambda_k}, \qquad r_k = \frac{\left(\mathbf{C}\mathbf{V}\mathbf{x}_k\right)\left(\mathbf{x}_k^T \mathbf{V}^T \mathbf{B}\right)}{\lambda_k}
\end{aligned}
```

`solver_vector_fit_real` finds the shared poles $`a_k = 1/\tau_k`$. With $`\Phi_k(s) = 1/(s + a_k)`$, each iteration solves, in the least squares sense and for all responses $`p`$ at once (a QR per response removes its own $`c_p`$),

```math
w_p \left(\sum_k c_{pk}\,\Phi_k - H_p \sum_k \tilde{c}_k\,\Phi_k\right) = w_p H_p
```

then moves the poles to the zeros of $`\sigma(s) = 1 + \sum_k \tilde{c}_k \Phi_k(s)`$:

```math
a \leftarrow \left\lvert \mathrm{Re}\ \mathrm{eig}\left(\mathrm{diag}(-a) - \mathbf{1}\,\tilde{\mathbf{c}}^T\right) \right\rvert
```

The new poles are clipped to the bounds, neighbours are kept a factor 1.02 apart, and the loop stops when the largest $`\lvert \Delta \ln\tau \rvert`$ is below `tol`.

`solver_fit_residues` fits the residues of each response on fixed poles with the DC gain imposed exactly:

```math
\min_{\mathbf{r}}\ \sum_f \left\lvert w_f \left(\Phi_f \mathbf{r} - H_f\right) \right\rvert^2 + \sum_t \left\lvert w_t \left(\Phi_t \mathbf{r} - Y_t\right) \right\rvert^2
\quad \text{subject to} \quad \sum_k r_k = H_0
```

The constraint is removed by writing $`\mathbf{r} = H_0 \mathbf{e}_K + \mathbf{N}\mathbf{z}`$ with $`\mathbf{1}^T \mathbf{N} = 0`$. Responses marked as driving point use a bounded solve with $`r_k \ge 0`$ and a heavily weighted DC row, then are rescaled to the exact $`H_0`$.

`solver_varpro_polish` refines the poles by nonlinear least squares on the same weighted misfit (`_solver_weighted_residual`), with the residues refitted at every evaluation. The unknowns are $`\ln\tau_1`$ of the fastest pole and the log gaps $`g_k = \ln\tau_k - \ln\tau_{k-1} \ge \ln\rho_\mathrm{min}`$ (`_packing_unpack_taus` maps them back). If the cost does not drop, the start poles are kept.

`solver_fit_common_foster` runs the whole fit: log spaced start poles, vector fit, polish (or only `helper_separate_poles`), final residues. Each response is weighted relative to itself:

```math
w_f = \frac{1}{\max\left(\lvert H \rvert,\ \mathrm{floor}\cdot\lvert H_0 \rvert\right)},
\qquad
w_t = \frac{w_\mathrm{time}}{\lvert H_0 \rvert\,\sqrt{T/F}}
```

with $`F`$ frequency samples and $`T`$ time samples. The floor is `floor_vf` for the vector fit and `floor_fit` for the polish and final residues.
