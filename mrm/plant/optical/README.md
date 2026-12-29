# optical

Settled (steady-state) optical fields of one ring, and the walk of optical power through a bank of rings on a shared bus. The plant calls this folder to get port powers, stored energy and the optical heat that the thermal solve needs.

## Files

Files are listed in the order the calculation runs: one ring at one laser line, one ring at every line, then the whole bus, then the self-heating adapter.

| File | What it does |
| --- | --- |
| [layout.py](layout.py) | Row and field index constants for every packed array, the array type aliases, and the constant for one phase turn. No math. |
| [coupling.py](coupling.py) | Converts between round-trip ring parameters and coupled-mode decay rates, and gives the phase slope for a resonance shift. |
| [scatterer.py](scatterer.py) | Interpolates the scatterer reflection between resonance orders and integrates energy and loss along a quarter ring. |
| [fields.py](fields.py) | Solves the clockwise and counterclockwise fields of one ring at one laser line, with and without phase derivatives. |
| [ring.py](ring.py) | Python entry point for one isolated ring: validates and broadcasts inputs, returns a `RingResponse` record or the 4 by 4 scattering matrix. |
| [wavelengths.py](wavelengths.py) | The same ring solve for unit forward input at every laser line, written into reusable workspaces; also allocates those workspaces and the output arrays. |
| [response.py](response.py) | Scales the per-watt response by the incident power, averages the two data levels, and gives absorbed power and its slopes for one ring. |
| [bus_power.py](bus_power.py) | Walks power from ring to ring in bus order, then writes bus output, returned reflection and the single-pass error bound. |
| [spectrum.py](spectrum.py) | Python entry point for the bus: validates and broadcasts inputs, runs the walk and returns a `BusResult` record. |
| [bounds.py](bounds.py) | Upper bounds on absorbed power and its first and second phase derivatives. |
| [heat_setup.py](heat_setup.py) | Packs ring parameters, spectra, workspaces and outputs into the two flat arrays shared with the thermal solve. No math beyond the phase slope from `coupling.py`. |
| [heat_views.py](heat_views.py) | Returns views into those flat arrays without copying. No math. |
| [heating.py](heating.py) | Sets the phase for a trial temperature, returns absorbed power and its temperature slope, and commits the accepted result downstream. |

## Symbols

Ports are numbered 0 input (reflection leaves here), 1 through, 2 drop (the monitor), 3 add. Fields are power-normalized, so power is the squared magnitude.

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`\varphi`$ | round-trip phase; the solvers take it with the coupler phase $`\psi`$ already added | rad |
| $`K_\mathrm{th}^2,\ K_\mathrm{dr}^2`$ | power coupling of the through and drop couplers | 1 |
| $`k_j,\ t_j`$ | field cross and self coupling, $`k_j = \sqrt{K_j^2}`$, $`t_j = \sqrt{1 - K_j^2}`$ | 1 |
| $`a`$ | field amplitude kept per round trip; $`\xi = -\ln a`$ | 1 |
| $`T_\mathrm{rt}`$ | round-trip group delay | s |
| $`r_b[n]`$ | complex round-trip backscatter coupling for resonance order $`n`$ | 1 |
| $`\rho,\ \tau`$ | reflection of each of the two scatterers and $`\tau = \sqrt{1 - \lvert \rho \rvert^2}`$ | 1 |
| $`p`$ | quarter-trip propagation factor, $`p = e^{-(\xi + i\varphi)/4}`$ | 1 |
| $`u,\ v`$ | clockwise and counterclockwise fields inside the ring | $`\sqrt{\mathrm{W}}`$ |
| $`s_j,\ s_j^\mathrm{out}`$ | incoming and outgoing field at port $`j`$ | $`\sqrt{\mathrm{W}}`$ |
| $`U_\mathrm{cw},\ U_\mathrm{ccw}`$ | stored energy in each direction | J |
| $`\ell`$ | intrinsic loss per input watt, $`\ell = P_\mathrm{loss} / P_\mathrm{in}`$ | 1 |
| $`\eta`$ | share of intrinsic loss that becomes heat | 1 |
| $`p_1`$ | probability of data level one; subscripts 0 and 1 mark the data level | 1 |
| $`P_{\mathrm{in},k}`$ | power arriving at ring $`k`$, per laser line | W |
| $`B_k,\ B_\mathrm{out}`$ | power transmission of the bus segment before ring $`k`$ and after the last ring | 1 |
| $`\lambda_L,\ \lambda_r`$ | laser wavelength and ring resonance wavelength | m |
| $`s_0,\ \beta`$ | thermal tuning slope at the reference temperature and its relative curvature | m/K, 1/K |

## coupling.py

| Function | What it computes |
| --- | --- |
| `physics_energy_decay_rates_from_ring` | energy decay rates in 1/s: $`\kappa_i = -2\ln a / T_\mathrm{rt}`$, $`\kappa_e = -\ln(1 - K_\mathrm{th}^2)/T_\mathrm{rt}`$, $`\kappa_d = -\ln(1 - K_\mathrm{dr}^2)/T_\mathrm{rt}`$ |
| `physics_coupled_mode_backscatter_rate` | mode-coupling rate in rad/s, $`g = r_b / T_\mathrm{rt}`$ |
| `physics_exact_ring_to_coupled_mode_parameters` | the same three rates on broadcast arrays; when $`r_b`$ is given also $`\beta_\mathrm{Hz} = r_b / (2\pi T_\mathrm{rt})`$ |
| `physics_coupled_mode_to_exact_ring_parameters` | the inverse: $`K_\mathrm{th}^2 = 1 - e^{-\kappa_e T_\mathrm{rt}}`$, $`K_\mathrm{dr}^2 = 1 - e^{-\kappa_d T_\mathrm{rt}}`$, $`a = e^{-\kappa_i T_\mathrm{rt}/2}`$ |
| `physics_backscatter_hz_to_round_trip_coupling` | $`r_b = 2\pi \beta_\mathrm{Hz} / \mathrm{FSR}`$ with the free spectral range (FSR) in Hz |
| `physics_phase_sensitivity_to_resonance_shift` | phase change per resonance shift at a fixed laser, $`d\varphi/d\lambda_r = 2\pi c\, T_\mathrm{rt} / \lambda_L^2`$ in rad/m |
| `physics_average_binary_data_levels` | $`\bar{x} = p_1 x_1 + (1 - p_1) x_0`$ |

## scatterer.py

Backscatter is modelled as two equal point scatterers at one quarter and three quarters of the round trip.

`physics_interpolate_scatterer_reflection_and_phase_derivative` picks the order below the phase and blends it with the next one. The table index wraps by the table length; the sign uses the absolute order.

```math
\begin{aligned}
n &= \lfloor \varphi / 2\pi \rfloor, \qquad \theta = \varphi - 2\pi n, \qquad \rho_n = -\tfrac{i}{2}(-1)^n \, \overline{r_b[n]} \\
\rho &= \cos^2(\theta/4)\,\rho_n + \sin^2(\theta/4)\,\rho_{n+1}, \qquad \frac{d\rho}{d\varphi} = \tfrac{1}{4}\sin(\theta/2)\,(\rho_{n+1} - \rho_n)
\end{aligned}
```

`physics_quarter_ring_energy_per_power_and_loss_fraction` gives, for one quarter segment and one watt entering it, the stored energy $`e`$ in J/W and the lost fraction $`f`$. The mean power ratio is set to 1 when $`q \le 10^{-300}`$.

```math
q = \xi / 2, \qquad f = 1 - e^{-q}, \qquad e = \frac{T_\mathrm{rt}}{4} \cdot \frac{1 - e^{-q}}{q}
```

`_helper_squared_magnitude` returns $`\lvert A \rvert^2`$ and `_helper_squared_magnitude_derivative` returns $`d\lvert A \rvert^2 / d\varphi = 2\,\mathrm{Re}(\overline{A}\; dA/d\varphi)`$.

## fields.py

`solver_exact_ring_fields_and_energy` is the reference form of the ring solve; nothing in the package calls it. It finds the pair $`x = (u, v)`$ just after the input coupler that reproduces itself after one round trip. $`H`$ carries the pair across half a ring (quarter trip, scatterer, quarter trip) and $`C_j`$ across coupler $`j`$.

```math
\begin{aligned}
H &= \frac{1}{\tau}\begin{bmatrix} p^2 & -\overline{\rho} \\ -\rho & p^{-2} \end{bmatrix}, \qquad
C_j = \begin{bmatrix} t_j & 0 \\ 0 & 1/t_j \end{bmatrix}, \qquad M = C_\mathrm{th}\, H\, C_\mathrm{dr}\, H \\
(I - M)\,x &= C_\mathrm{th} H e + d, \qquad
d = \begin{bmatrix} -i k_\mathrm{th} s_0 \\ i k_\mathrm{th} s_1 / t_\mathrm{th} \end{bmatrix}, \qquad
e = \begin{bmatrix} -i k_\mathrm{dr} s_3 \\ i k_\mathrm{dr} s_2 / t_\mathrm{dr} \end{bmatrix}
\end{aligned}
```

The 2 by 2 system is solved by Cramer's rule. The solved pair is then traced once around the ring. A quarter trip is $`u \to p\,u`$, $`v \to v/p`$; a scatterer is $`u \to (u - \overline{\rho}\,v)/\tau`$, $`v \to (v - \rho\,u)/\tau`$ using the values before the step. The port fields are read at the couplers:

```math
\begin{aligned}
s_0^\mathrm{out} &= t_\mathrm{th} s_1 - i k_\mathrm{th}\, v(0^+), & s_1^\mathrm{out} &= t_\mathrm{th} s_0 - i k_\mathrm{th}\, u(L^-) \\
s_2^\mathrm{out} &= t_\mathrm{dr} s_3 - i k_\mathrm{dr}\, u(L/2^-), & s_3^\mathrm{out} &= t_\mathrm{dr} s_2 - i k_\mathrm{dr}\, v(L/2^+)
\end{aligned}
```

Energy and loss come from the power entering each of the four quarter segments ($`u`$ enters at the start of a segment, $`v`$ at its end), with $`e`$ and $`f`$ from `scatterer.py`:

```math
U_\mathrm{cw} = e \sum_{m=1}^{4} \lvert u_m \rvert^2, \qquad
U_\mathrm{ccw} = e \sum_{m=1}^{4} \lvert v_m \rvert^2, \qquad
P_\mathrm{loss} = f \sum_{m=1}^{4} \left( \lvert u_m \rvert^2 + \lvert v_m \rvert^2 \right)
```

`solver_exact_ring_fields_and_phase_derivatives` does the same solve and also carries the analytic derivative with respect to $`\varphi`$ through every step, with couplings and loss held fixed. It returns the same seven values plus $`dP_\mathrm{loss}/d\varphi`$, $`dP_\mathrm{through}/d\varphi`$ and $`dP_\mathrm{drop}/d\varphi`$ in W/rad. The field slope solves $`(I - M)\,dx/d\varphi = dc/d\varphi + (dM/d\varphi)\,x`$ with $`dM/d\varphi = C_\mathrm{th}\,(H' C_\mathrm{dr} H + H C_\mathrm{dr} H')`$ and $`H' = dH/d\varphi`$.

| Function | What it computes |
| --- | --- |
| `physics_propagation_and_scatterer_coefficients` | $`p`$, $`1/p`$, $`\rho`$ and $`d\rho/d\varphi`$ for one line. Same interpolation as `scatterer.py`; $`p`$ is built from $`\cos(\theta/4)`$ and $`\sin(\theta/4)`$ rotated by $`n \bmod 4`$ quarter turns and scaled by $`e^{-\xi/4}`$ |
| `_helper_complex_reciprocal` | $`1/z = \overline{z} / \lvert z \rvert^2`$, raising on $`z = 0`$ |

## ring.py

| Function | What it computes |
| --- | --- |
| `physics_evaluate_ring_response_for_input_samples` | loops over flat samples and calls the derivative solver with $`\xi = -\ln a`$, $`t_j = \sqrt{1 - K_j^2}`$, $`k_j = \sqrt{K_j^2}`$ |
| `physics_evaluate_exact_ring_response` | checks ranges ($`0 \le K^2 < 1`$, $`0 < a \le 1`$, $`T_\mathrm{rt} > 0`$, $`\lvert r_b \rvert < 2`$), adds $`\psi`$ to $`\varphi`$, and returns a `RingResponse` |
| `physics_ring_scattering_matrix` | $`S_{ij} = s_i^\mathrm{out}`$ with unit input at port $`j`$ and zero elsewhere |
| `RingResponse.physics_reflected_power` | $`\lvert s_0^\mathrm{out} \rvert^2`$, power leaving port 0, in W |
| `RingResponse.physics_through_port_power` | $`\lvert s_1^\mathrm{out} \rvert^2`$, power leaving the through port, in W |
| `RingResponse.physics_drop_port_power` | $`\lvert s_2^\mathrm{out} \rvert^2`$, power leaving the drop port to the monitor, in W |
| `RingResponse.physics_add_port_power` | $`\lvert s_3^\mathrm{out} \rvert^2`$, power leaving the add port, in W |
| `RingResponse.physics_total_incident_power` | $`\sum_j \lvert s_j \rvert^2`$ in W |

## wavelengths.py

Both solvers assume one watt entering port 0 and nothing at the other ports, and run each stage as its own loop over the laser lines. The fixed point has a closed form:

```math
\begin{aligned}
S &= t_\mathrm{dr}\, p^2 + \frac{1}{t_\mathrm{dr}\, p^2}, \qquad
a_{11} = 1 - \frac{t_\mathrm{th}}{\tau^2}\left( t_\mathrm{dr}\, p^4 + \frac{\lvert\rho\rvert^2}{t_\mathrm{dr}} \right), \qquad
a_{22} = 1 - \frac{1}{t_\mathrm{th}\tau^2}\left( t_\mathrm{dr} \lvert\rho\rvert^2 + \frac{1}{t_\mathrm{dr}\, p^4} \right) \\
\Delta &= a_{11} a_{22} - \frac{\lvert\rho\rvert^2 S^2}{\tau^4}, \qquad
u(0^+) = \frac{-i k_\mathrm{th}\, a_{22}}{\Delta}, \qquad
v(0^+) = \frac{i k_\mathrm{th}\, \rho\, S}{t_\mathrm{th}\, \tau^2\, \Delta}
\end{aligned}
```

| Function | What it computes |
| --- | --- |
| `solver_ring_fields_at_all_laser_wavelengths` | the fields above, then the same trace as `fields.py`. Per input watt: reflected $`k_\mathrm{th}^2 \lvert v(0^+) \rvert^2`$, drop $`k_\mathrm{dr}^2 \lvert u(L/2^-) \rvert^2`$, add $`k_\mathrm{dr}^2 \lvert v(L/2^+) \rvert^2`$, through $`\lvert t_\mathrm{th} - i k_\mathrm{th} u(L^-) \rvert^2`$, energies $`e \sum \lvert u_m \rvert^2`$ and $`e \sum \lvert v_m \rvert^2`$ in J/W, loss $`\ell = f \sum (\lvert u_m \rvert^2 + \lvert v_m \rvert^2)`$. The loss slope row is set to zero |
| `solver_ring_fields_and_loss_phase_derivative_at_all_laser_wavelengths` | the same, plus $`d\ell/d\varphi = f \sum_m d(\lvert u_m \rvert^2 + \lvert v_m \rvert^2)/d\varphi`$ from the quotient rule on $`u(0^+)`$ and $`v(0^+)`$ and the product rule through each step |

## response.py

| Function | What it computes |
| --- | --- |
| `physics_evaluate_ring_response_per_input_watt` | builds $`\xi`$, $`t_j`$, $`k_j`$, $`p`$ and $`\rho`$ per line at total phase $`\varphi + \psi`$, then calls one of the two `wavelengths.py` solvers |
| `physics_evaluate_ring_absorbed_power_and_resonance_wavelength_derivative` | absorbed power and its slope for a rigid resonance shift at fixed input power, both below, without writing the other outputs |

`physics_evaluate_ring_optical_outputs` solves level zero (and level one when two levels are enabled; otherwise $`p_1 = 0`$), then for each line scales a per-watt quantity $`X`$ (through, drop, add, reflected, loss, either energy):

```math
X_k = P_{\mathrm{in},k}\,\bigl( p_1 X_1 + (1 - p_1) X_0 \bigr)
```

Absorbed power weights each level by its own $`\eta`$, and the slopes are taken with input power, coupling, loss and $`\eta`$ fixed:

```math
\begin{aligned}
P_\mathrm{abs} &= \sum_l P_{\mathrm{in},k,l}\,\bigl( p_1 \eta_1 \ell_1 + (1 - p_1)\, \eta_0 \ell_0 \bigr) \\
\frac{dP_\mathrm{abs}}{d\lambda_r} &= \sum_l P_{\mathrm{in},k,l}\,\Bigl( p_1 \eta_1 \frac{d\ell_1}{d\varphi} + (1 - p_1)\, \eta_0 \frac{d\ell_0}{d\varphi} \Bigr) \frac{d\varphi}{d\lambda_r}
\end{aligned}
```

It also stores the per-level through and drop powers $`P_{\mathrm{in},k} X_0`$ and $`P_{\mathrm{in},k} X_1`$, sums drop, absorbed and loss power over lines, and writes the averaged through power as the input of the next ring.

## bus_power.py

Different laser lines are independent and reflected light is not re-injected.

| Function | What it computes |
| --- | --- |
| `physics_propagate_bus_optical_power_into_output_buffers` | the walk in bus order: $`P_{\mathrm{in},k} = B_k \cdot P_\mathrm{through}`$ of the ring before it (the bus input for the first ring), then the two finalizers below |
| `physics_write_bus_output_and_returned_reflection_powers` | calls the next two functions |

`physics_write_bus_output_powers` walks upstream. With $`\bar{T}_i = P_{\mathrm{through},i} / P_{\mathrm{in},i}`$ the averaged transmission of ring $`i`$, ring $`j`$ held at data level $`x`$ gives at the bus output

```math
P_{\mathrm{out},x}^{(j)} = P_{\mathrm{through},x,j} \; B_\mathrm{out} \prod_{i > j} \bar{T}_i B_i, \qquad
P_\mathrm{out} = P_{\mathrm{through},\mathrm{last}} \; B_\mathrm{out}
```

`physics_write_returned_reflection_power_and_forward_error_bound` sums single reflections back at the bus input. Light reflected by ring $`k`$ crosses every upstream segment and ring twice, within one data state, so the mean of the squared transmission enters. $`\bar{R}_k = P_{\mathrm{refl},k} / P_{\mathrm{in},k}`$.

```math
\begin{aligned}
P_\mathrm{returned} &= P_\mathrm{in} \sum_k \bar{R}_k \prod_{j \le k} B_j^2 \prod_{j < k} \mathrm{E}[T_j^2], \qquad
\mathrm{E}[T_j^2] = (1 - p_1)\, T_{0,j}^2 + p_1 T_{1,j}^2 \\
\varepsilon &= \sum_{i < j} \sqrt{\bar{R}_i \bar{R}_j} = \tfrac{1}{2}\Bigl( \bigl( \textstyle\sum_k \sqrt{\bar{R}_k} \bigr)^2 - \sum_k \bar{R}_k \Bigr), \qquad
\text{bound} = \frac{1}{(1 - \varepsilon)^2} - 1
\end{aligned}
```

The bound is the relative error of forward power from the omitted repeated reflections, and is infinite when $`\varepsilon \ge 1`$. The code gets $`\mathrm{E}[T_j^2]`$ from stored watts as $`\bigl( P_0^2 + (\bar{P} - P_0)(P_1 + P_0) \bigr) / P_{\mathrm{in},j}^2`$, where $`P_0`$, $`P_1`$ and $`\bar{P}`$ are the level-zero, level-one and averaged through powers.

## spectrum.py

| Function | What it computes |
| --- | --- |
| `physics_propagate_bus_spectrum` | validates and broadcasts the inputs, sets $`d\varphi/d\lambda_r = 2\pi c\, T_\mathrm{rt} / \lambda_L^2`$ when wavelengths are given (zero otherwise), runs the `bus_power.py` walk and returns `BusResult` |
| `physics_absorbed_power_and_resonance_slope` | per ring, $`P_\mathrm{abs}`$ in W and $`dP_\mathrm{abs}/d\lambda_r`$ in W/m from `response.py`, with the power at each ring supplied by the caller |

## bounds.py

The bounds use the no-backscatter loss per watt $`\ell(\varphi) = C / (1 - 2r\cos\varphi + r^2)`$ with

```math
r = t_\mathrm{th}\, t_\mathrm{dr}\, a, \qquad C = K_\mathrm{th}^2\,(1 - a)\,(1 + t_\mathrm{dr}^2\, a), \qquad w_0 = 1 - p_1, \quad w_1 = p_1
```

Sums run over data levels $`x`$ and laser lines $`l`$. The margins (5, 25 and 10 percent) cover the exact-ring corrections and are verified only for $`\lvert r_b \rvert \le 1`$.

`physics_bound_ring_absorbed_power_and_phase_curvature` returns the power bound in W and the curvature bound in W/rad^2:

```math
B_P = \sum_{x,l} w_x P_\mathrm{in}\, \eta_x \min\!\Bigl( \frac{1.05\, C}{(1 - r)^2},\ 1 \Bigr), \qquad
B_{\varphi\varphi} = 1.25 \sum_{x,l} w_x P_\mathrm{in}\, \eta_x \frac{2 r C}{(1 - r)^4}
```

`physics_bound_ring_absorbed_power_phase_derivative` returns the slope bound in W/rad, evaluated at the phase of steepest slope (lines with $`r \le 0`$ are skipped):

```math
\begin{aligned}
A &= 1 + r^2, \qquad \cos\varphi^\ast = \frac{\sqrt{A^2 + 32 r^2} - A}{4r}, \qquad \sin\varphi^\ast = \sqrt{\max(1 - \cos^2\varphi^\ast,\ 0)} \\
B_\varphi &= 1.10 \sum_{x,l} w_x P_\mathrm{in}\, \eta_x \frac{2 r C \sin\varphi^\ast}{(A - 2 r \cos\varphi^\ast)^2}
\end{aligned}
```

## heating.py

The thermal solve calls these per ring, in bus order. Temperature enters only as a rigid shift of the ring's resonance; $`K^2`$, $`a`$ and $`\eta`$ stay at the values packed for the substep.

`_physics_set_trial_temperature_phase` writes the phase of both data levels at trial temperature $`T`$ and returns the tuning slope. For the first ring in bus order it also resets the walk to $`P_\mathrm{current} = P_\mathrm{in} B_k`$.

```math
\Delta T = T - T_\mathrm{ref}, \qquad
\Delta\lambda_r = s_0 \bigl( \Delta T + \tfrac{1}{2}\beta\, \Delta T^2 \bigr), \qquad
\varphi_x = \varphi_{x,\mathrm{ref}} + \frac{d\varphi}{d\lambda_r} \Delta\lambda_r, \qquad
\frac{d\lambda_r}{dT} = s_0 (1 + \beta\, \Delta T)
```

| Function | What it computes |
| --- | --- |
| `physics_absorbed_power_at_trial_temperature` | $`P_\mathrm{abs}(T)`$ from `response.py` at the trial phase, and $`dP_\mathrm{abs}/dT = (dP_\mathrm{abs}/d\lambda_r)(d\lambda_r/dT)`$ in W/K |
| `physics_commit_optics_at_solved_temperature` | writes the ring's full outputs at the accepted temperature, then $`P_\mathrm{current} \to P_\mathrm{current} B_\mathrm{next}`$, or the bus finalizers after the last ring |
| `physics_pass_through_power_to_next_ring` | only the last step of the commit: multiply by $`B_\mathrm{next}`$, or finalize the bus (with or without the reflection rows) |
| `physics_bound_absorbed_power_temperature_response` | thin wrapper around the next function |

`physics_bound_absorbed_power_temperature_response_from_ring_parameters` walks the bus with segment loss only (rings can only remove power) and converts the `bounds.py` phase bounds to temperature bounds for $`\lvert \Delta T \rvert \le \Delta T_\mathrm{max}`$:

```math
\begin{aligned}
g &= \max_l \Bigl\lvert \frac{d\varphi}{d\lambda_r} \Bigr\rvert, \qquad s_\mathrm{max} = \lvert s_0 \rvert\, (1 + \lvert \beta \rvert\, \Delta T_\mathrm{max}) \\
P_\mathrm{max} &= B_P, \qquad
B_T = B_\varphi\, g\, s_\mathrm{max}, \qquad
B_{TT} = B_{\varphi\varphi}\, (g\, s_\mathrm{max})^2 + B_\varphi\, g\, \lvert s_0 \beta \rvert
\end{aligned}
```

`cache_matches_last_optical_evaluation` and `cache_clear_last_optical_evaluation` only read and reset the ring index and temperature of the last evaluation.
