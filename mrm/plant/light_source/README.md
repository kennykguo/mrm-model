# light_source

The laser lines that feed the rings. This folder defines the wavelength grid, draws each device's static frequency error and drift rates, and gives every line's frequency and power at each plant tick, including slow drift and intensity noise.

## Files

| File | What it does |
| --- | --- |
| [constants.py](constants.py) | direction and polarization codes, published grid, accuracy and drift numbers, random-stream slots and tags |
| [grid.py](grid.py) | `LineTable` (one row per line: frequency, direction, source laser, polarization) and the builders for three wavelength plans: the Lightmatter 2026 eight-ring transmitter's two interleaved sets of lines, a two-wavelength bidirectional pair (1311 and 1331 nm, called L20 in the code), and a uniform grid |
| [variation.py](variation.py) | per-device static frequency errors, drift coefficients from a 24 h bound, broadcasting and stream-key helpers |
| [drift.py](drift.py) | a Brownian path that can be evaluated at any grid node without stepping through the ones before it |
| [emission.py](emission.py) | per-tick kernel: frequency and power of every line |
| [hardware.py](hardware.py) | `LaserHw` (realized settings) and `LaserBank` (state, seeds, and the per-tick call) |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`f_{0,l}`$, $`p_{0,l}`$ | static frequency (grid plus static error) and nominal power of line $`l`$ | Hz, W |
| $`r_f`$, $`r_p`$ | linear drift rates of frequency and relative power | Hz/s, 1/s |
| $`D_f`$, $`D_p`$ | random-walk coefficients of frequency and relative power | Hz/sqrt(s), 1/sqrt(s) |
| $`\rho_f`$, $`\rho_p`$ | fraction of the walk variance shared by the lines of one laser module | 1 |
| $`G`$ | period of the Brownian grid, in scenario time | s |
| $`c_t`$ | time compression (slow signals run this many times faster) | 1 |
| $`S_\mathrm{RIN}`$ | one-sided relative intensity noise (RIN) | 1/Hz |
| $`dt`$, $`k`$ | plant tick and tick index | s, 1 |
| $`u`$, $`z`$ | uniform draw in [0, 1), standard normal draw | 1 |

## grid.py

| Function | What it computes |
| --- | --- |
| `LineTable.physics_vacuum_wavelengths` | $`\lambda = c / f`$ |
| `assembly_interleaved_lightmatter_2026_grid` | the default device's plan: two sets of $`n`$ lines; set A at $`f_j = c/\lambda_c + \left(j - \tfrac{n-1}{2}\right) \Delta f - \tfrac{\delta}{2}`$, set B at $`f_j + \delta`$ (spacing $`\Delta f`$, offset $`\delta`$), sorted by frequency; `tx_slot` picks which set transmits |
| `assembly_duplex_l20_grid` | two lines at $`f = c / \lambda_\mathrm{tx}`$ and $`f = c / \lambda_\mathrm{rx}`$, sorted by frequency |
| `assembly_uniform_frequency_grid` | $`f_k = f_c + \left(k - \tfrac{n-1}{2}\right) \Delta f`$ |

## variation.py

Draws use the device seed, so they are fixed for a device. Line $`l`$ belongs to laser module $`m`$.

| Function | What it computes |
| --- | --- |
| `physics_static_frequency_errors` | with bound $`b`$ and common weight $`w`$: uniform, $`e_l = b \left[ w U_m + (1 - w) U_l \right]`$ with $`U = 2u - 1`$; or normal with the bound at three sigma, $`e_l = \tfrac{b}{3} \left[ \sqrt{w}\, Z_m + \sqrt{1 - w}\, Z_l \right]`$ with $`Z = \Phi^{-1}(u)`$ |
| `physics_drift_coefficients_from_daily_bound` | (rate, random-walk coefficient) for a 24 h bound $`b`$ and $`T_d = 86400\ \mathrm{s}`$: `worst_linear` gives $`r = b / T_d`$; `linear` gives $`r_l = b (2 u_l - 1) / T_d`$; `random_walk` gives $`D = \tfrac{1}{2} b / \sqrt{T_d}`$ (24 h RMS is half the bound); `none` gives zeros |

## drift.py

`physics_brownian_path_at_node` returns a standard Brownian motion $`W(j)`$ at integer node $`j`$ in $`[0, 2^d]`$ by Levy's midpoint construction. The endpoint is drawn first, then each midpoint $`m`$ of an interval $`[a, b]`$ is drawn given its two ends, following only the half that contains $`j`$:

```math
\begin{aligned}
W(0) &= 0, \qquad W(2^d) = \sqrt{2^d}\; z_0 \\
W(m) &= \tfrac{1}{2} \left[ W(a) + W(b) \right] + \sqrt{\tfrac{b - a}{4}}\; z_h, \qquad m = \tfrac{a + b}{2}
\end{aligned}
```

Each normal $`z_h`$ is keyed by the node's position $`h`$ in the binary tree, so $`W(j)`$ depends only on the seed and $`j`$, not on the order of evaluation. Nodes above $`2^d`$ return the endpoint value. `cache_brownian_grid_endpoint` fills these values for every line and module, for the frequency and the power walk.

## emission.py

`physics_emit_laser_lines_for_world` gives the frequency and power of each line over the tick $`[k, k+1)`$. Drift is evaluated at the middle of the tick in scenario time, $`t = (k + \tfrac{1}{2})\, dt\, c_t`$, and the Brownian paths are linearly interpolated between grid nodes $`j = \lfloor t / G \rfloor`$ and $`j + 1`$:

```math
\begin{aligned}
W(t) &= W(j) + \left( \tfrac{t}{G} - j \right) \left[ W(j+1) - W(j) \right] \\
f_l &= f_{0,l} + r_{f,l}\, t + D_{f,l} \sqrt{G} \left[ \sqrt{\rho_f}\, W^f_m(t) + \sqrt{1 - \rho_f}\, W^f_l(t) \right] + f_{\mathrm{offset},l} + f_{\mathrm{tune},l} \\
d_l &= \max\left( 0,\; 1 + r_{p,l}\, t + D_{p,l} \sqrt{G} \left[ \sqrt{\rho_p}\, W^p_m(t) + \sqrt{1 - \rho_p}\, W^p_l(t) \right] \right) \\
P_l &= p_{0,l}\; d_l\; \max(0, s_l)\; \max\left( 0,\; 1 + \sqrt{\frac{S_\mathrm{RIN}}{2\, dt}}\; z_{l,k} \right) \cdot \mathrm{enable}_l
\end{aligned}
```

$`s_l`$ is the scenario power scale and $`f_{\mathrm{offset},l}`$, $`f_{\mathrm{tune},l}`$ are the scenario and tuning frequency shifts. The RIN factor is the average of white noise over one tick, with variance $`S_\mathrm{RIN} / (2\, dt)`$, and is independent between lines. Time compression acts on the drift only, never on RIN. `physics_emit_laser_lines` and `physics_emit_laser_lines_parallel` run this for every world (the second in parallel, with identical results).

## hardware.py

`LaserHw.assembly_laser_hardware` stores $`f_0 = f_\mathrm{grid} + e_\mathrm{static}`$ and checks that $`\rho_f`$ and $`\rho_p`$ lie in [0, 1]. `assembly_laser_from_preset` recovers the static error as the realized line frequency minus the nominal grid, so it is not drawn twice.

| Function | What it computes |
| --- | --- |
| `LaserBank.physics_emit_tick` | prepares the kernel inputs: tuning shift $`f_\mathrm{tune} = \mathrm{code} \cdot \mathrm{LSB}_f`$; an enable value strictly between 0 and 1 multiplies the power scale; then calls the emission kernel |
