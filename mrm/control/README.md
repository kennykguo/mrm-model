# control

Controllers read sensor codes and return integer device commands such as heater and bias digital-to-analog converter (DAC) codes. This folder holds the interface between a controller and the simulated device, the startup calibration, the nominal small-signal models a model-based controller may use, the fixed point arithmetic shared with C and Verilog, and the shipped controllers.

A controller only sees what `ControllerSpec` allows. It never reads the sampled device or the hidden simulation state.

## Files

| File | What it does |
| --- | --- |
| [api.py](api.py) | one import point for the controller interface: re-exports the classes and helpers of [interface/](interface/README.md), the channel tables and the timing checks |
| [interface/](interface/README.md) | the interface itself: `ControllerSpec`, `Observation`, action checks, per-ring and per-die wrappers, multi-rate composition and the flat arrays of compiled controllers |
| [registry.py](registry.py) | finds a controller class by registered name or `package.module:Class` path, builds it from experiment parameters, and refuses any controller that reads the true plant state |
| [knowledge.py](knowledge.py) | `NominalView`, the filter that releases only the nominal design values named by the granted knowledge tokens, with a fingerprint of what was released |
| [startup/](startup/README.md) | the nominal design values a controller may know at startup, the nominal heater law, and the fit that labels laser lines from one heater sweep |
| [calibration.py](calibration.py) | the simulated factory heater sweep: sweep plan, line-enable schedule, the table of measured crossings and its temperature correction |
| [design_models/](design_models/README.md) | the steady operating point of the nominal bank, the detuning target that gives the most optical modulation amplitude (OMA), and the discretized delayed response |
| [models.py](models.py) | builds one small-signal state-space model per ring from the pieces in `design_models/` |
| [fixed_point_arithmetic.py](fixed_point_arithmetic.py) | integer kernels for one register operation each: overflow, rounding shift, cast, add, multiply, dense layer, float conversion |
| [fxp.py](fxp.py) | `QFormat` and array wrappers around those kernels, and the reference fixed point proportional-integral (PI) controller `FxpPi` |
| [lfsr.py](lfsr.py) | Galois linear-feedback shift register for repeatable dither bits, its mask table for widths 2 to 63, and the test that a mask gives the maximal period |
| [baselines/](baselines/README.md) | the shipped feedback, acquisition, bank-supervision and model-based controllers, each registered by name |
| [tlc/](tlc/README.md) | the thermal lock controller (TLC), heater feedback for an eight-ring transmitter: an adapter that collects monitor sample blocks and runs one ported controller core per simulated bank |
| [cli.py](cli.py) | the `mrm golden`, `mrm bridge` and `mrm vectors` commands: metric snapshots of fixed runs, the binary lockstep bridge, and recorded controller vectors |
| [\_\_init\_\_.py](__init__.py) | package comment only |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`w`$ | heater drive coordinate, $`(\mathrm{code}/\mathrm{code}_\mathrm{max})^q`$ | 1 |
| $`\delta`$ | detuning, resonance wavelength minus laser line wavelength | m |
| $`T_R, T_H`$ | ring and heater temperature | K |
| $`e`$ | monitor error, measured code minus setpoint | analog-to-digital converter (ADC) codes |
| $`F`$ | fraction bits of a fixed point format | bits |
| $`B, N, L`$ | simulated worlds, rings per world, laser lines | 1 |

## calibration.py

The sweep, the resonance detection and the line labels come from [startup/](startup/README.md) and the ramp acquisition controller. This file adds the plan and the table.

| Function | What it computes |
| --- | --- |
| `CalBench.physics_advance_with_commands` | interface only, no body here: the test station applies the named actuator codes and advances its plant by `n_ticks` ticks. `assembly_factory_cal_table` drives the sweeps through it |
| `FactoryProcedure.helper_line_sets` | the all-lines mask, then $`\lceil \log_2 L \rceil`$ masks where sweep $`k`$ enables the lines whose index has bit $`k`$ set |
| `FactoryProcedure.assembly_procedure_plan` | drive step $`dw = w_\mathrm{FWHM}/3.5`$ (or 0.004 without linewidth knowledge), sweep length $`\lceil w_\mathrm{max}/dw \rceil + 3`$ controller periods, and when `group_size` is `None` a group of $`\lfloor 0.9 \min(P_\mathrm{max}/P_1, I_\mathrm{max}/I_1) \rfloor`$ rings clamped to 1 and $`N`$, where $`P_1, I_1`$ are one ring's nominal power and current at $`w_\mathrm{max}`$ |
| `FactoryCalTable.physics_predicted_drive` | lowest recorded drive of a line at or above `w_min`, shifted for die temperature by $`\Delta w = -(T_\mathrm{die} - T_\mathrm{cal})\, s_0 / (d\lambda/dw)`$ with $`s_0`$ in m/K and $`d\lambda/dw`$ in m per drive unit; no shift when either is unknown |
| `_helper_die_temperature_c` | first temperature sensor, $`T = \mathrm{code} \cdot \mathrm{lsb} + \mathrm{offset}`$ in degC |
| `_helper_match_shifted_events` | tests 41 common drive shifts in $`[-d_\mathrm{max}, d_\mathrm{max}]`$ and keeps the one that matches the most line-coding events to all-lines events within a tolerance; ties go to the smaller shift |
| `assembly_factory_cal_table` | runs the sweeps and fills the table. Matching uses tolerance $`0.3\, \Delta w_\mathrm{min}`$ and $`d_\mathrm{max} = 0.45\, \Delta w_\mathrm{min}`$, with $`\Delta w_\mathrm{min}`$ the smallest spacing between a ring's crossings. Line-coding sweep $`k`$ sets bit $`k-1`$ of a crossing's label. A confident pattern fit supplies the stored labels; otherwise the coding labels stay and the ring is not ok |

## models.py

The model is in deviations from the static point solved by [design_models/](design_models/README.md). Inputs are heater code and an additive ring temperature disturbance $`d`$ in K. Outputs are monitor code and detuning in m.

`_assembly_ring_thermal_block` groups the plant's thermal lags of one ring by source (heater or waveguide) and time constant. Each group is one state $`z_i`$ driven by its source power $`u_\mathrm{src}`$. An observer (ring or heater temperature) reads each state through the summed residues $`r_m`$ (K/W) of the lags in that group that end at it:

```math
\frac{dz_i}{dt} = \frac{u_\mathrm{src} - z_i}{\tau_i}, \qquad T_\mathrm{obs} = \sum_i \Big( \sum_{m \in i,\ \mathrm{obs}} r_m \Big) z_i
```

`_assembly_ring_model` closes that block with the local slopes of the static point:

```math
\begin{aligned}
dP_\mathrm{heater} &= k_u\, du + k_T\, dT_H \\
dP_\mathrm{abs} &= a_R (dT_R + d) + a_H\, dT_H \\
dP_\mathrm{drop} &= m_R (dT_R + d) + m_H\, dT_H
\end{aligned}
```

Here $`k_u`$ is W/code, $`k_T, a_R, a_H, m_R, m_H`$ are W/K, $`s = d\lambda_\mathrm{res}/dT_R`$ is m/K and $`g_y`$ is monitor codes per W. With $`\mathbf{c}_R, \mathbf{c}_H`$ the rows that read ring and heater temperature and $`\mathbf{b}_h, \mathbf{b}_w`$ the columns that apply heater and absorbed power:

```math
\begin{aligned}
A &= A_\mathrm{th} + \mathbf{b}_h k_T \mathbf{c}_H + \mathbf{b}_w (a_R \mathbf{c}_R + a_H \mathbf{c}_H) \\
B &= \begin{bmatrix} \mathbf{b}_h k_u & \mathbf{b}_w a_R \end{bmatrix} \\
C &= \begin{bmatrix} g_y (m_R \mathbf{c}_R + m_H \mathbf{c}_H) \\ s\, \mathbf{c}_R \end{bmatrix}, \qquad
D = \begin{bmatrix} 0 & g_y m_R \\ 0 & s \end{bmatrix}
\end{aligned}
```

A nonzero heater DAC settle time adds one state $`c_f`$ that drives the heater column in place of the code, $`dc_f/dt = (u - c_f)/\tau_\mathrm{settle}`$. $`A`$ and $`B`$ are then discretized exactly for a held input over $`T_s`$ (`assembly_zero_order_hold`); $`C`$ and $`D`$ stay continuous. The own-ring block leaves out thermal coupling between rings.

| Function | What it computes |
| --- | --- |
| `helper_ring_block_lags` | for each grouped state, the plant lag that represents it, its residue in K/W and its source (0 heater, 1 waveguide) |
| `_assembly_loop_timing` | controller period in whole ticks; command delay $`\tau_u = \mathrm{latency} + \mathrm{DAC\ delay} + \mathrm{round}(t_\mathrm{transport}/dt)`$ ticks; measurement age $`\tau_m`$ from `helper_measurement_age_ticks` (window of 1 tick and an added analog front-end time constant $`\tau_\mathrm{AFE}/dt`$ for an RC front end, zero for mode `none`). The model's loop delay is $`\tau_u + \tau_m`$ |
| `_physics_drop_at_detuning` | total drop power of each ring with every ring held at a given detuning |
| `_solver_detuning_for_fraction` | positive detuning where $`P_\mathrm{drop}(\delta) = \mathrm{frac} \cdot P_\mathrm{drop}(0)`$, by 50 bisections on $`[0, 2\ \mathrm{nm}]`$ |
| `assembly_linear_bank_models` | one static solve, then one model per ring; the target is the explicit detuning, else the drop fraction, else the OMA-optimal stable detuning. Nominal results are cached |
| `assembly_linear_model` | the model of one ring from that list |

## fixed_point_arithmetic.py

Raw integers are int64. A format has a width of `bits` (at most 62), a sign flag and `frac` fraction bits; raw $`r`$ stands for $`r \cdot 2^{-\mathrm{frac}}`$. A signed format holds $`[-2^{\mathrm{bits}-1},\ 2^{\mathrm{bits}-1}-1]`$ and an unsigned one $`[0,\ 2^{\mathrm{bits}}-1]`$.

Overflow modes (`helper_fixed_overflow`):

| Mode | Result for a value outside the range |
| --- | --- |
| `WRAP` | $`x \bmod 2^{\mathrm{bits}}`$, read as two's complement when signed |
| `SATURATE` | the nearer end of the range |
| `CHECKED` | raises `OverflowError` |

Rounding of $`x \cdot 2^{-s}`$ (`helper_fixed_round_shift`, $`0 \le s \le 62`$), with $`h = 2^{s-1}`$, $`q = \lfloor x/2^s \rfloor`$ and $`r = x - q\,2^s`$:

| Mode | Result |
| --- | --- |
| `FLOOR` | $`q`$ |
| `HALF_UP` | $`\lfloor (x + h)/2^s \rfloor`$ |
| `HALF_EVEN` | $`q + 1`$ if $`r > h`$, or if $`r = h`$ and $`q`$ is odd; else $`q`$ |
| `TOWARD_ZERO` | $`q + 1`$ if $`x < 0`$ and $`r \ne 0`$; else $`q`$ |
| `HALF_AWAY` | $`\lfloor (x + h)/2^s \rfloor`$ for $`x \ge 0`$, $`-\lfloor (h - x)/2^s \rfloor`$ for $`x < 0`$ |

| Function | What it computes |
| --- | --- |
| `helper_fixed_raw_min`, `helper_fixed_raw_max` | the ends of the raw range above |
| `helper_fixed_cast` | with $`s = \mathrm{frac}_\mathrm{in} - \mathrm{frac}_\mathrm{out}`$: for $`s \ge 0`$ round $`x \cdot 2^{-s}`$ then apply overflow; for $`s < 0`$ return $`x \cdot 2^{-s}`$, with overflow tested before the left shift |
| `packing_fixed_from_float` | rounds $`v \cdot 2^{\mathrm{frac}}`$ by the same five rules (floor plus at most one code), then applies overflow. NaN gives 0, or raises when checked. Infinity goes to a rail even in wrap mode. A finite $`\lvert v \rvert \ge 2^{115-\mathrm{frac}}`$ saturates, raises, or wraps to 0 |
| `packing_fixed_to_float` | $`r \cdot 2^{-\mathrm{frac}}`$ |
| `helper_fixed_add`, `helper_fixed_subtract`, `helper_fixed_negate` | $`a + b`$, $`a - b`$, $`-a`$ on raw values with the same fraction bits, then overflow |
| `helper_fixed_multiply` | exact product $`a b`$ at $`\mathrm{frac}_a + \mathrm{frac}_b`$ fraction bits, one cast to the output format (one rounding, one overflow step). Raises `ValueError` in every mode when $`\lvert a b \rvert`$ would exceed $`2^{62} - 1`$ |
| `helper_fixed_matvec` | dense layer $`y_o = \mathrm{cast}\big(b_o + \sum_i w_{oi} x_i\big)`$. The accumulator is signed, `acc_bits` wide, at $`\mathrm{frac}_w + \mathrm{frac}_x`$ fraction bits. Each product and each running sum is fitted to it, the final value is cast once, and with `relu` a negative output becomes 0 |

## fxp.py

`QFormat` uses the Texas Instruments Q notation. Signed `Qm.n` has $`1 + m + n`$ bits and unsigned `UQm.n` has $`m + n`$, with $`n`$ fraction bits and a total of 1 to 62 bits. In Q7.8 the gain 0.37512 rounds to raw 96, which stands for 0.375, and raw 40000 saturates to 32767. The wrappers (`packing_quantized_codes`, `packing_real_values`, `helper_add_codes`, `helper_subtract_codes`, `helper_multiply_codes`, `packing_cast_codes`, `QFormat.helper_fit_codes`) apply the kernels to arrays and default to `half_even` rounding and `saturate` overflow. `helper_multiply_codes` refuses operand formats whose widths sum to more than 62 bits.

`helper_fixed_pi_update` is one PI update for one valid monitor sample. Gains $`k_p, k_i`$ and the integrator $`I`$ are raw values with the same $`F`$ fraction bits, $`e_k = y_k - y_\mathrm{set}`$ is in ADC codes, $`u_0`$ is the heater code at hand-off and $`[c_\mathrm{lo}, c_\mathrm{hi}]`$ is the heater code range:

```math
\begin{aligned}
I_k &= \mathrm{clamp}\Big( \mathrm{sat}\big(I_{k-1} + k_i e_k\big),\ (c_\mathrm{lo} - u_0)\,2^F,\ (c_\mathrm{hi} - u_0)\,2^F \Big) \\
u_k &= \mathrm{clamp}\Big( \mathrm{round}\big( (u_0\,2^F + k_p e_k + I_k)\, 2^{-F} \big),\ c_\mathrm{lo},\ c_\mathrm{hi} \Big)
\end{aligned}
```

`sat` saturates at the signed accumulator width and `round` is the configured rounding shift. `FxpPi` defaults: gains in Q3.20 (24 bits, quantized `half_even` with checked overflow), integrator in Q19.20 (40 bits), output rounding `half_up`, error at most 17 signed bits. Positive gains lock on the drop flank where the monitor code falls as the heater code rises.

| Function | What it computes |
| --- | --- |
| `helper_fixed_pi_step` | per ring: at the first step take $`u_0`$ from the applied heater readback (or the held command) and zero the integrator. On a new valid sample either capture it as the setpoint or run the update above. The held heater code is written every step |
| `validation_fixed_pi_error_bound` | bound on fixed minus float output in heater codes, $`1 + 2^{-(F+1)} \big( \sum_{j \le k} \lvert e_j \rvert + \lvert e_k \rvert \big)`$, valid when both use the same $`u_0`$, setpoint and integrator clamp |
| `FxpPi.helper_quantized_proportional_gain`, `FxpPi.helper_quantized_integral_gain` | the gains as implemented, $`k_\mathrm{raw} \cdot 2^{-F}`$ |

## lfsr.py

A Galois register that shifts right. The state $`s`$ is an $`n`$-bit nonzero integer, the mask must have bit $`n-1`$ set, and $`\oplus`$ is bitwise exclusive or.

| Function | What it computes |
| --- | --- |
| `helper_lfsr_step` | output bit $`b = s \bmod 2`$, next state $`s' = \lfloor s/2 \rfloor \oplus (b \cdot \mathrm{mask})`$ |
| `helper_lfsr_bits` | $`k`$ steps ($`1 \le k \le 62`$) packed first bit lowest, $`\sum_{i=0}^{k-1} b_i 2^i`$ |
| `helper_lfsr_pm1`, `helper_lfsr_fill_pm1` | one step mapped to a dither sign $`2b - 1`$, for one register or an array of registers |
| `helper_lfsr_period_bruteforce` | number of steps until the state returns to the seed, or -1 |
| `helper_characteristic_polynomial` | $`p(x) = x^n + \sum_{j=0}^{n-1} \mathrm{mask}_j\, x^{\,n-1-j}`$ over GF(2), stored with the coefficient of $`x^k`$ at bit $`k`$ |
| `validation_maximal_period` | true when the period is $`2^n - 1`$: requires $`x^{2^n - 1} \equiv 1 \pmod{p}`$ and $`x^{(2^n-1)/q} \not\equiv 1 \pmod{p}`$ for every prime $`q`$ dividing $`2^n - 1`$ |
| `_helper_polynomial_product_mod`, `_helper_x_pow_mod` | product of two GF(2) polynomials modulo $`p`$, and $`x^e \bmod p`$ by square and multiply |
| `_helper_is_probable_prime`, `_helper_pollard_brent`, `_helper_prime_factors` | Miller-Rabin with fixed bases, Pollard rho (Brent's variant) and trial division below 1000, used to factor $`2^n - 1`$ |

`MAXIMAL_MASKS` gives one maximal mask for each width from 2 to 63: the first primitive trinomial $`x^n + x^k + 1`$ in increasing $`k`$, or the first primitive pentanomial. For $`n = 16`$ the mask is `0xD008`, so

```math
p(x) = x^{16} + x^{12} + x^3 + x + 1
```

and the Verilog update is `s <= {1'b0, s[15:1]} ^ (s[0] ? 16'hD008 : 16'h0000)`. The `Lfsr` class keeps the state in Python and gives the same bits as the compiled kernels.

## cli.py

| Function | What it computes |
| --- | --- |
| `validation_compare_golden` | integer, boolean and text metrics must match exactly. Finite floats $`a`$ (reference) and $`b`$ pass when $`\lvert a - b \rvert \le 10^{-9} \max(\lvert a \rvert, \lvert b \rvert) + 10^{-12} \max \lvert a_\mathrm{finite} \rvert`$, where the last maximum runs over the finite reference values of that metric. NaN matches NaN and infinities must match in sign |
