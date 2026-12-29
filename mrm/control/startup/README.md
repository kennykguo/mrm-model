# startup

What a controller may know about the nominal device before it has measured anything, and how it labels laser lines from one heater sweep. [calibration.py](../calibration.py) in the parent folder uses both files to run the factory sweep.

## Files

| File | What it does |
| --- | --- |
| [design.py](design.py) | the knowledge tokens and the config keys each one releases, and `NominalDesign`, which holds the released nominal values in SI and leaves the rest as `None` |
| [line_labels.py](line_labels.py) | the drive coordinate, the nominal heater power and current, and the pattern fit that assigns a laser line and free spectral range (FSR) order to each resonance crossing of a sweep |
| [\_\_init\_\_.py](__init__.py) | package docstring only |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`x`$ | code fraction, $`\mathrm{code}/\mathrm{code}_\mathrm{max}`$ clipped to $`[0, 1]`$ | 1 |
| $`q`$ | drive exponent: 2 for a voltage or current driver, 1 for a power driver | 1 |
| $`w`$ | drive coordinate $`x^q`$, proportional to ideal cold-resistance heater power | 1 |
| $`P_\mathrm{fs}`$ | ideal heater power at $`w = 1`$ | W |
| $`y`$ | heater droop coefficient, temperature coefficient of resistance (TCR) times heater thermal resistance | 1/W |
| $`s_0`$ | nominal thermo-optic tuning $`d\lambda/dT`$ | m/K |
| $`\lambda_0`$ | wavelength of the mean line frequency, $`c/\bar{f}`$ | m |
| $`f_m`$ | nominal frequency of laser line $`m`$ | Hz |
| $`L`$ | number of laser lines | 1 |

## design.py

Each property returns `None` when one of its inputs was not released.

| Function | What it computes |
| --- | --- |
| `NominalDesign.physics_fsr_m` | FSR in wavelength, $`\mathrm{FSR}_\lambda = \mathrm{FSR}_f\, \lambda_0^2 / c`$ |
| `NominalDesign.physics_fwhm_m` | linewidth, $`\lambda_0 / Q_L`$ |
| `NominalDesign.physics_tuning_m_per_w` | heater tuning, $`d\lambda/dP = \mathrm{FSR}_\lambda / P_\mathrm{FSR}`$ in m/W |
| `NominalDesign.physics_p_drive_fs_w` | $`P_\mathrm{fs} = V_\mathrm{fs}^2 / R_0`$ (voltage), $`I_\mathrm{fs}^2 R_0`$ (current) or the full-scale power (power), with $`R_0`$ the cold resistance |
| `NominalDesign.physics_tuning_m_per_w_drive` | resonance shift per unit of $`w`$ near $`w = 0`$, $`(d\lambda/dP)\, P_\mathrm{fs}`$ in m |
| `NominalDesign.physics_fwhm_w` | linewidth in drive units, $`(\lambda_0 / Q_L) / \big((d\lambda/dP)\, P_\mathrm{fs}\big)`$, first order with no droop |
| `assembly_nominal_design` | reads each field group only if a granted token releases it, then derives $`y = \mathrm{TCR} \cdot \rho_\mathrm{self} \cdot Z`$ with $`Z = \mathrm{FSR}_\lambda / (s_0 P_\mathrm{FSR})`$ in K/W and $`\rho_\mathrm{self}`$ the heater self ratio |
| `helper_drive_exponent` | $`q`$ for a driver law, 2 when the law is unknown |

## line_labels.py

| Function | What it computes |
| --- | --- |
| `helper_drive_from_code` | $`w = x^q`$ |
| `helper_code_from_drive` | nearest code, $`\mathrm{rint}(w^{1/q}\, \mathrm{code}_\mathrm{max})`$ clipped to the code range |
| `physics_heater_power_w` | nominal power with droop. Voltage drive solves $`P(1 + yP) = x^2 P_\mathrm{fs}`$, giving $`P = \big(\sqrt{1 + 4 y x^2 P_\mathrm{fs}} - 1\big)/(2y)`$ for $`y > 0`$. Current drive gives $`P = x^2 P_\mathrm{fs} / \max(1 - y x^2 P_\mathrm{fs},\ 10^{-3})`$. Power drive gives $`P = x P_\mathrm{fs}`$ |
| `physics_heater_current_a` | $`I = x I_\mathrm{fs}`$ for current drive, otherwise $`I = \sqrt{P / R}`$ with $`R = R_0 (1 + yP)`$ |
| `physics_predicted_crossing_pattern` | where a ring heated from the crossing of line $`m_0`$ meets the other lines, in FSR units: line $`m`$ at order $`j`$ sits at $`v = \mathrm{frac}\big((f_{m_0} - f_m)/\mathrm{FSR}\big) + j`$. Returns the $`k`$ smallest positions with their lines and orders |
| `_assembly_drive_shift_rows` | the drive map $`g(w) = w^\gamma / (1 + c\, w^\gamma)`$ on a grid of exponents $`\gamma`$ and curvatures $`c`$ |
| `helper_law_exponents` | exponents to try: $`(1, \tfrac{1}{2})`$ when the sweep was read with $`q = 2`$, $`(1, 2)`$ with $`q = 1`$, so a wrong driver-law assumption is still covered |
| `helper_fsr_prior_hz` | FSR search window: nominal FSR times $`1 \mp 0.2`$, widened to include the declared FSR range times $`1 \mp 0.03`$; 1.3 to 2.1 THz without FSR knowledge |
| `helper_drop_first_resonance`, `helper_with_first_resonance` | drop a ring's lowest crossing before the fit when it has at least $`L + 2`$, then label it afterwards as the crossing just before the first fitted one in the cyclic line order |

`solver_label_lines_by_pattern` labels one ring's sorted crossings $`w_i`$. For each FSR on a grid (321 points), each starting line $`m_0`$, each $`\gamma`$ and each curvature $`c`$ (21 points in $`[-0.25, 0.75]`$), it fits the transformed drives to the predicted positions by least squares:

```math
g(w_i) \approx a + b\, v_i, \qquad b = \frac{\sum_i (g_i - \bar{g})(v_i - \bar{v})}{\sum_i (v_i - \bar{v})^2}, \qquad a = \bar{g} - b\, \bar{v}
```

The residual is expressed in FSR units, and fits with $`b \le 0`$ are rejected:

```math
\mathrm{rms} = \frac{1}{b} \sqrt{ \frac{1}{K} \sum_{i=1}^{K} \big( g(w_i) - a - b\, v_i \big)^2 }
```

The smallest rms wins. `ambiguity` is the best rms among different label sequences divided by the winning rms. The fit is `ok` when rms is below 0.03, ambiguity is above `amb_min` (default 2), there are more crossings than lines, and, with `require_interior`, the winning FSR and curvature are not on the border of their grids (`_validation_on_search_edge`, within a quarter grid step of either end). Fewer than three crossings return no labels.

`solver_label_bank_by_pattern` fits one bank with a shared FSR, $`\gamma`$ and $`c`$. With $`\mathrm{rms}_n`$ the residual of ring $`n`$ at its best starting line, it minimizes

```math
\sum_{n} \min\big( \mathrm{rms}_n,\ 1 \big)^2
```

over the shared grid, then gives each ring its best starting line, its own $`a`$ and $`b`$, and an ambiguity equal to its second-best starting-line rms divided by its best. The `ok` rule is the same. Rings with fewer than three crossings are skipped and reported without labels.
