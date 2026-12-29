# validation

Compares published measurements with the same measurements made on the simulated device. It loads the target files, runs one measurement protocol per target, scores the result, and writes the validation report (`mrm report`). Look here to see how well the model reproduces hardware, or to add a target or a measurement.

## Files

| File | What it does |
| --- | --- |
| [targets/](targets/README.md) | the four target files (calibration, validation, bounds, excluded), their fields and the pass rules |
| [targets_io.py](targets_io.py) | loads the target files, checks the schema, the calibration and held-out split and the frozen hashes, and re-exports the scorer and unit conversion from `target_measurements/` |
| [target_measurements/](target_measurements/README.md) | the target record, unit conversion, entry checks, the isolation scan and the pass or fail score |
| [measurements/](measurements/README.md) | the simulated bench protocols: one steady-state ring, the bank, spectra, heater sweeps, modulation maps, lock points and aggressor runs |
| [replicas.py](replicas.py) | maps each replica name in the target files to one protocol in `measurements/`, runs it under the target's conditions and writes the predictions file |
| [oracle.py](oracle.py) | reference controller that reads the true plant state: the best stable target for the optical modulation amplitude (OMA), reachability, and the relOMA (OMA over input power) and OMA penalty metrics |
| [sensitivity.py](sensitivity.py) | tornado swings, Sobol indices and the Jacobian identifiability screen, on model evaluations supplied by the caller |
| [reporting/](reporting/README.md) | the computed parts and Markdown sections of the validation report |
| [report.py](report.py) | computes or loads the cached report parts, renders the Markdown and SVG charts, and checks staleness |
| [cli.py](cli.py) | registers `mrm report` |
| [\_\_init\_\_.py](__init__.py) | loads the replica modules on first access so reading targets does not import the plant |

`targets_io.py`, `replicas.py`, `report.py`, `cli.py` and `__init__.py` only load, check, dispatch and write. The math is in `oracle.py` and `sensitivity.py` below and in the subfolders.

## oracle.py

Detuning here is $`\delta = \lambda_\mathrm{res} - \lambda_\mathrm{line}`$ (m), so positive means the resonance is red of the laser. OMA is measured at the bus output, after the downstream rings.

| Function | What it computes |
| --- | --- |
| `physics_oracle_target` | per world and ring, the detuning that maximizes OMA among points that pass the thermal stability test $`g = Z_\mathrm{opt}(0)\,\frac{dP_\mathrm{abs}}{dT_R} < 1 - m`$, with $`Z_\mathrm{opt}`$ the optical thermal resistance (K/W), $`P_\mathrm{abs}`$ the absorbed power (W), $`T_R`$ the ring temperature (K) and $`m`$ = `stable_margin`. The search itself is `solver_oma_optimal_detuning` in `mrm/control`; the unrestricted optimum is returned too |
| `validation_reachable` | true where the heater can hold the target: $`P_h > 0`$, $`c_\mathrm{min} + 0.5 < c < c_\mathrm{max} - 0.5`$ for the static code $`c`$, $`dP/dc > 0`$ when that slope is finite, and supply scale not below 1 (otherwise no ring of the world is reachable) |
| `physics_reloma_db` | $`\mathrm{relOMA} = 10 \log_{10}\!\left(\max(\mathrm{OMA}, 10^{-300}) / P_\mathrm{in}\right)`$ in dB, with $`P_\mathrm{in}`$ the power of the ring's line at the ring (W) |
| `physics_oma_penalty_db` | $`10 \log_{10}(\mathrm{OMA}_\mathrm{oracle} / \mathrm{OMA})`$ in dB; an OMA that is not positive gives $`+\infty`$ |
| `Oracle.physics_target` | the targets the controller holds now, as an `OracleTarget`: detuning $`\delta^*`$ (m), OMA (W), the static code $`u_0`$ of each design and the reachable mask. The fields that are not tracked after reset are NaN. No equation |
| `Oracle._physics_disturbance_pm` | rebuilds the model state from the true plant state and returns the unexplained resonance disturbance and the true detuning error (below) |
| `Oracle.step` | full-state linear quadratic regulator (LQR) with feed-forward and an integral term on the true detuning error (below) |
| `Oracle._validation_conditions_moved` | retarget test: relative chip power change above `retarget_power_frac`, line shift above `retarget_lambda_m`, either drive level change above `retarget_v`, or ones-density change above $`10^{-3}`$ |

`Oracle._physics_disturbance_pm`. Each grouped thermal state is a plant lag divided by its residue (K/W), measured from the operating-point power of its source (heater or waveguide). With $`s`$ the resonance shift per kelvin (m/K), $`\mathbf{c}_R`$ the ring temperature per state and $`\delta^*`$ the target detuning:

```math
\begin{aligned}
z_i &= \frac{x_i}{r_i} - P_{\mathrm{op},i} \\
d_\mathrm{K} &= \frac{\delta - \delta^*}{s} - \mathbf{c}_R \cdot \mathbf{z} \\
d_\mathrm{pm} &= 10^{12}\, s\, d_\mathrm{K}, \qquad e_\mathrm{pm} = 10^{12}\,(\delta - \delta^*)
\end{aligned}
```

`Oracle.step`. With controller period $`T_s`$ in ms, integral gain $`k_i`$ = `ki_per_step`, LQR gain $`\mathbf{K}_f`$ and static code $`u_0`$ from the design on the true linear model, and $`\mathbf{q}`$ the heater commands still in the actuator pipeline (as deviations from $`u_0`$):

```math
\begin{aligned}
\dot d_k &= \frac{d_k - d_{k-1}}{T_s} \quad (0 \text{ on the first edge and after a retarget}) \\
I_k &= I_{k-1} + k_i\, e_k \\
c_k &= \mathrm{clip}\!\left(\mathrm{round}\!\left(u_0 - \mathbf{K}_f \begin{bmatrix} \mathbf{z} \\ \mathbf{q} \\ d_k + I_k \\ \dot d_k \end{bmatrix}\right),\; c_\mathrm{min},\; c_\mathrm{max}\right)
\end{aligned}
```

On the first edge of a design the integral is set so that $`c_k`$ equals the code already in the register. An unreachable ring holds $`u_0`$ and its integral is reset to zero.

## sensitivity.py

Inputs are uniform coordinates $`u \in [0, 1]`$, one column per `uncertainty` entry, mapped to draws exactly as the realization code does (`UncertaintySpace`, `EntryAxis`).

| Function | What it computes |
| --- | --- |
| `helper_sobol_design` | base matrices $`A`$ and $`B`$, each $`(n, d)`$, from one scrambled Sobol sequence of dimension $`2d`$ |
| `packing_saltelli_stack` | rows $`[A, B, AB_1, \dots, AB_d]`$, where $`AB_i`$ is $`A`$ with column $`i`$ taken from $`B`$ |
| `_helper_saltelli_jansen` | Saltelli (2010) first-order and Jansen (1999) total indices (below) |
| `helper_sobol_indices` | those indices plus percentile bootstrap intervals: resample the $`n`$ base rows with replacement, keeping the $`A`$, $`B`$ and $`AB_i`$ values of a row together, and take the $`(1 \mp \mathrm{conf})/2`$ percentiles |
| `_helper_estimate_binned_s1`, `helper_given_data_first_order` | first-order index from bin means of independent rows, with the bin-mean sampling noise removed (below); bins are equal-probability or the hypothesis cumulative weights |
| `helper_ishigami` | test function $`f = \sin x_1 + a \sin^2 x_2 + b\, x_3^4 \sin x_1`$ with $`x = -\pi + 2\pi u`$ |
| `helper_ishigami_indices` | its analytic indices from $`V_1 = \tfrac12 (1 + b\pi^4/5)^2`$, $`V_2 = a^2/8`$, $`V_{13} = 8 b^2 \pi^8 / 225`$, $`V = a^2/8 + b\pi^4/5 + b^2\pi^8/18 + \tfrac12`$: $`S = (V_1, V_2, 0)/V`$, $`S_T = (V_1 + V_{13}, V_2, V_{13})/V`$ |
| `EntryAxis.helper_u_of_value` | for a hypothesis choice $`i`$, the middle of its bin $`u = \tfrac12 (F_{i-1} + F_i)`$ with $`F`$ the cumulative weights; for a number, the inverse of the entry's quantile function |
| `EntryAxis.helper_tornado_points` | one-at-a-time points: $`u = 0, 1`$ for an interval, $`u = 0.025, 0.975`$ for a distribution, every reachable non-nominal choice for a hypothesis |
| `helper_tornado_table` | per metric and entry, $`\mathrm{swing} = \mathrm{hi} - \mathrm{lo}`$ over the entry's points, with the bar widened to include the nominal value |
| `helper_screen_top` | score of an entry = largest over metrics of $`\mathrm{swing} / \max(\text{finite swing of that metric})`$, an infinite swing counting as 1; keeps the top $`k`$ |
| `validation_identifiability` | singular value decomposition (SVD) of the normalized Jacobian and the half-prior rule (below) |

`_helper_saltelli_jansen`. With $`f_A`$, $`f_B`$ and $`f_{AB_i}`$ the model values on the three row sets and the mean taken over the $`n`$ base rows:

```math
\begin{aligned}
V &= \mathrm{Var}\!\left([f_A, f_B]\right) \\
S_i &= \frac{\mathrm{mean}\!\left(f_B\,(f_{AB_i} - f_A)\right)}{V} \\
S_{T,i} &= \frac{\mathrm{mean}\!\left((f_A - f_{AB_i})^2\right)}{2V}
\end{aligned}
```

A zero variance gives NaN indices.

`_helper_estimate_binned_s1`. For input $`i`$, with $`n_k`$ rows in bin $`k`$, bin mean $`m_k`$, bin sample variance $`s_k^2`$ (zero for a bin with one row), overall mean $`m`$, $`n`$ rows and output variance $`V`$:

```math
S_i = \frac{1}{V}\left[\frac{1}{n}\sum_k n_k (m_k - m)^2 - \frac{1}{n}\sum_k s_k^2\right]
```

Variation inside a bin is lost, so this estimate can be biased low for a smooth input.

`validation_identifiability`. $`J`$ is $`\partial(\text{residual}/\sigma) / \partial(\text{parameter}/\text{prior half-width})`$; rows with a non-finite entry are dropped. With $`J = U\,\mathrm{diag}(s)\,V^\mathsf{T}`$:

```math
\begin{aligned}
(J^\mathsf{T} J)^{+} &= V\,\mathrm{diag}(1/s_k^2)\,V^\mathsf{T} \quad \text{(null directions, } s_k \le \mathrm{rcond} \cdot s_\mathrm{max}\text{, dropped)} \\
h_j &= 1.96\,\sqrt{(J^\mathsf{T} J)^{+}_{jj}} \\
\mathrm{condition} &= s_\mathrm{max} / s_\mathrm{min}
\end{aligned}
```

$`h_j`$ is the linearized 95 % half-width in prior half-widths, set to infinity when the parameter loads on a null direction. A parameter meets the half-prior rule when $`h_j \le 0.5`$. A direction counts as identified when $`s_k \ge 1.96 / 0.5 \approx 3.92`$ (`HALF_PRIOR_SINGULAR_VALUE`). This is a necessary screen only.
