# design_models

The nominal models a model-based controller designs against: the steady state of one bank at a detuning target, the detuning that gives the most optical modulation amplitude (OMA) while staying thermally stable, and the linear delayed response around that point. [models.py](../models.py) in the parent folder assembles these into one state-space model per ring.

Everything here evaluates the plant's own static laws (`mrm.plant` phase, optics, electrical, thermal and sensing) on the nominal design, or on a known world for verification.

## Files

| File | What it does |
| --- | --- |
| [knowledge.py](knowledge.py) | checks the `model_nominal` token, realizes the nominal design once (nominal uncertainty, no variation) and caches it, and holds the finite-difference step sizes |
| [conditions.py](conditions.py) | `OperatingPoint` and `Conditions`, the detuning law, its inverse, the bank optics and the data-activity heat |
| [optical_target.py](optical_target.py) | heater powers and heater temperatures that hold the rings at given temperatures, the OMA curve over detuning, and the stable OMA-optimal detuning |
| [equilibrium.py](equilibrium.py) | the ideal heater law and `solver_static_point`, which returns the steady state and its local slopes as a `StaticPoint` |
| [response.py](response.py) | measurement age, exact held-input discretization with and without delay, and the `LinearModel` container with its gain, frequency and step responses |
| [\_\_init\_\_.py](__init__.py) | package docstring only |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`\delta`$ | detuning $`\lambda_\mathrm{res} - \lambda_\mathrm{line}`$, with $`\lambda_\mathrm{res}`$ averaged over the two data levels (non-return-to-zero, NRZ) | m |
| $`T_R, T_H`$ | ring and heater temperature | K |
| $`P_H, P_\mathrm{abs}, P_\mathrm{drop}`$ | heater power, absorbed optical power, drop (monitor) power | W |
| $`G`$ | DC thermal gain from each heat source to each observer | K/W |
| $`Z_\mathrm{opt}`$ | entry of $`G`$ from a ring's waveguide source to its own ring observer | K/W |
| $`T_s`$ | controller period | s |
| $`N`$ | rings in the bank | 1 |

Finite-difference steps: 2 mK in temperature, 0.1 pm in rigid detuning, 8 codes in heater code.

## conditions.py

| Function | What it computes |
| --- | --- |
| `assembly_conditions_from_config` | line wavelengths $`\lambda = c/f`$; chip power per line $`P_\mathrm{laser} \cdot T_\mathrm{in} \cdot \mathrm{scale}`$; base temperature from the operating point, else scenario ambient, else 298.15 K; the two NRZ junction levels from bias and swing; transition density from the operating point, else the config, else $`2p(1-p)`$ with ones density $`p`$ |
| `physics_resonance_detuning_m` | $`\delta = \lambda_\mathrm{cold} + \tfrac{1}{2}(\Delta\lambda_\mathrm{lo} + \Delta\lambda_\mathrm{hi}) - \lambda_\mathrm{line}`$, where the two shifts are the plant's resonance shift at $`T_R`$ for each NRZ level and the line is the ring's assigned one |
| `_solver_ring_temperature_for_detuning` | Newton iteration from 400 K (or a given start), $`T \leftarrow T - (\delta(T) - \delta_\mathrm{target}) / \delta'(T)`$ with $`\delta'`$ by central difference at $`\pm 0.01`$ K; at most 50 steps, stops when the largest step is below $`10^{-10}`$ K |
| `physics_bank_optics` | the plant's bus solve at given $`T_R, T_H`$, averaged over NRZ levels with the ones density, including bus segment loss and backscatter. Also returns the series resistance $`\tfrac{1}{2}(R_{s,\mathrm{lo}} + R_{s,\mathrm{hi}})`$ and the effective swing capacitance |
| `_physics_data_heat` | junction and driver heat from the plant's switching-heat law with swing $`V_\mathrm{hi} - V_\mathrm{lo}`$, bit rate and transition density; the driver's share of switched-load heat is left out |

## optical_target.py

`_solver_heater_powers` fills the known sources $`\mathbf{P}_\mathrm{known}`$ (absorbed light, junction, driver, aggressors) and solves the $`N \times N`$ system for the heater powers that put every ring at its target temperature. $`T_\mathrm{extra}`$ is an optional added temperature at each observer.

```math
\begin{aligned}
G_{\mathrm{ring},\mathrm{heater}}\, \mathbf{P}_H &= \mathbf{T}_R - T_\mathrm{base} - \mathbf{T}_\mathrm{extra} - G_{\mathrm{ring},\cdot}\, \mathbf{P}_\mathrm{known} \\
\mathbf{T}_\mathrm{obs} &= T_\mathrm{base} + \mathbf{T}_\mathrm{extra} + G\, \mathbf{P}
\end{aligned}
```

| Function | What it computes |
| --- | --- |
| `_physics_world_thermal_dc_gain` | $`G`$ of one world, shape (observers, sources) |
| `_solver_heater_temperatures` | heater temperatures at the static point. Returns $`T_R`$ when the round-trip loss does not depend on heater temperature; otherwise 3 fixed-point passes of optics, data heat and the heater solve above |
| `physics_oma_curve` | over a detuning grid (default 109 points from $`-1.2`$ to $`+1.5`$ linewidths, $`\mathrm{FWHM}_\lambda = \lambda^2\, \mathrm{FWHM}_f / c`$), with every ring at the same detuning of its own line: $`\mathrm{OMA} = \lvert P_\mathrm{out,1} - P_\mathrm{out,0} \rvert`$ on the ring's line, and the optical thermal loop gain $`Z_\mathrm{opt}\, dP_\mathrm{abs}/dT_R`$ by central difference |
| `_physics_stable_oma` | OMA at a trial detuning, or $`-\infty`$ when the loop gain is not below $`1 - \mathrm{margin}`$ |
| `solver_oma_optimal_detuning` | the grid point with the largest OMA among stable points, refined by 30 golden-section steps on one grid spacing either side; the refined point is kept only if it beats the grid. Also returns the best OMA without the stability limit |

With heater power held, the local thermal equilibrium is stable when

```math
Z_\mathrm{opt}\, \frac{dP_\mathrm{abs}}{dT_R} < 1 - \mathrm{margin}
```

## equilibrium.py

`_HeaterLaw` is the ideal digital-to-analog converter (DAC) and driver law of one world.

| Function | What it computes |
| --- | --- |
| `_HeaterLaw.physics_dac_drive` | normalized drive at a float code by linear interpolation between the two neighbouring integer codes, $`u = u_\mathrm{lo} + \mathrm{frac}\,(u_\mathrm{hi} - u_\mathrm{lo})`$, with an ideal DAC (no bit errors, no bow) |
| `_HeaterLaw.physics_heater_power_and_current`, `_HeaterLaw.physics_heater_power` | the plant's heater power and current at that drive and heater temperature, with no in-tick self-heating |
| `_HeaterLaw.solver_code_for_power` | float code that gives a target power, by 60 bisections over the code range; a target outside the range returns the range end |
| `_physics_optical_temperature_slopes` | $`dP_\mathrm{abs}/dT`$ and $`dP_\mathrm{drop}/dT`$ by central difference, moving all ring temperatures or all heater temperatures together |
| `StaticPoint.physics_selfheat_factor` | $`1 - Z_\mathrm{opt}\, dP_\mathrm{abs}/dT_R`$, the factor that divides the heater-to-detuning DC gain |

`solver_static_point` solves the whole bank in this order:

1. ring temperatures from the detuning target (`_solver_ring_temperature_for_detuning`);
2. bank optics and data heat, then the heater solve, repeated up to 4 times until heater temperatures move less than $`10^{-9}`$ K;
3. float heater codes from the heater law;
4. monitor code from signal plus dark and background current at the photodiode temperature.

It also reports:

| Quantity | Equation |
| --- | --- |
| supply scale | $`\min\big(1,\ \sqrt{P_\mathrm{max}/\sum P},\ I_\mathrm{max}/\sum I\big)`$, each term applied only when its limit is exceeded; below 1 the supply cannot deliver the point |
| OMA | $`\lvert P_\mathrm{out,1} - P_\mathrm{out,0} \rvert`$ on the ring's line at the bus output |
| monitor noise per sample | $`\sigma_y = \sqrt{\sigma_\mathrm{white}^2 + 1/12}`$ codes, white current noise times codes per A plus one code of quantization |
| loop gain | $`Z_\mathrm{opt}\, dP_\mathrm{abs}/dT_R`$ |
| peak monitor code | $`y_\mathrm{peak} = y + g_y (P_\mathrm{drop}(\delta = 0) - P_\mathrm{drop})`$ with $`g_y`$ in codes per W |
| slopes | central differences in $`T_R`$, $`T_H`$ and rigid detuning (all lines moved by $`\mp h`$); $`s = d\delta/dT_R`$; $`dP_H/d\mathrm{code}`$ at fixed $`T_H`$ over 16 codes, shifted inward at the ends of the code range; $`dP_H/dT_H`$ at fixed code |

## response.py

`helper_measurement_age_ticks` averages the age of the monitor information at controller edges over one repeat of the controller and ADC schedules. At edge $`t_e`$ the released samples are those ending at $`s`$ with $`t_e - \ell - P < s \le t_e - \ell`$ and $`(s - \phi) \bmod P_\mathrm{adc} = 0`$, where $`P`$ is the controller period, $`\ell`$ the ADC latency and $`\phi`$ the ADC phase, all in ticks. A sample with an integration window of $`W`$ ticks has age

```math
a = t_e - \Big( s - \frac{W - 1}{2} \Big) + \tau_\mathrm{AFE}
```

Mode `mean` averages the ages at an edge and `latest` takes the smallest. Edges with no sample are skipped.

`assembly_zero_order_hold` discretizes $`\dot{x} = A_c x + B_c u`$ for an input held over $`T_s`$ with one matrix exponential:

```math
\exp\left( \begin{bmatrix} A_c & B_c \\ 0 & 0 \end{bmatrix} T_s \right) = \begin{bmatrix} \Phi & \Gamma \\ 0 & I \end{bmatrix}, \qquad \Phi = e^{A_c T_s}, \quad \Gamma = \int_0^{T_s} e^{A_c t} B_c\, dt
```

`assembly_delayed_zero_order_hold` splits a pure input delay as $`q T_s + r`$ with $`q = \lfloor \mathrm{delay}/T_s \rfloor`$:

```math
x_{k+1} = \Phi\, x_k + \Gamma_0\, u_{k-q} + \Gamma_1\, u_{k-q-1}, \qquad \Gamma_0 = \Gamma(T_s - r), \quad \Gamma_1 = e^{A_c (T_s - r)}\, \Gamma(r)
```

$`\Gamma_1`$ is zero when $`r = 0`$.

| Function | What it computes |
| --- | --- |
| `LinearModel.helper_loop_delay_s` | $`\tau = (\tau_u + \tau_m)\, dt`$, command delay plus measurement age in ticks times the tick length |
| `LinearModel.solver_static_gain` | continuous DC gain $`D_c - C_c A_c^{-1} B_c`$ |
| `LinearModel.solver_frequency_response` | $`D_c + C_c (sI - A_c)^{-1} B_c`$ at $`s = 2\pi j f`$; the heater column is multiplied by $`e^{-s\tau}`$ when the delay is included |
| `LinearModel.solver_step_response` | unit step response $`C_c\, \Gamma(t - \tau) + D_c`$ for $`t > \tau`$ and zero before; only the heater input is delayed |
| `LinearModel.helper_delay_history_length` | $`\lfloor \tau / T_s \rfloor + 1`$ past heater codes |
| `LinearModel.assembly_delayed_model` | the delayed recursion above with the past heater codes $`u_{k-1}, \dots, u_{k-n_d}`$ appended to the state as a shift register, $`z_{k+1} = \Phi_z z_k + G_u u_k + G_d d_k`$ and $`y_k = C z_k + D_d d_k`$. The disturbance input is not delayed |
| `LinearModel.helper_selfheat_factor` | this ring's $`1 - Z_\mathrm{opt}\, dP_\mathrm{abs}/dT_R`$ from the static point |
