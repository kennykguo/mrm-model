# tlc

The thermal lock controller (TLC): heater feedback that keeps each ring of the eight-ring transmitter on its laser line. The files here adapt mrm's controller interface (10 us update edges, converter codes, pm) to the controller in `core/` (100 us blocks, heater power fraction, GHz), and build that controller's parameters from the nominal design. Look here for the `tlc`, `tlc_pi`, `tlc_arm2` and `tlc_wdm` controllers.

## Files

| File | What it does |
| --- | --- |
| [controller.py](controller.py) | The `tlc`, `tlc_pi` and `tlc_arm2` controllers. Collects monitor samples at every edge, runs one core per world every tenth edge, and emits one planned heater sample per edge. |
| [units.py](units.py) | Conversions between heater power fraction and DAC code, monitor code and fraction of full scale, GHz and pm. |
| [sample_buffer.py](sample_buffer.py) | Fixed-size buffer that gathers the monitor samples of several edges into one core block and raises if it would drop one. |
| [tone_plan.py](tone_plan.py) | Plans for the dither tones (the small probe tones added to each heater): the collision rule on the 250 Hz grid, the search for a plan with N tones, and the plan for sampled dither shapes. |
| [priors.py](priors.py) | Builds the core's plant and controller parameters from the nominal design: lineshape fit, heater and self-heating paths, crosstalk, monitor scale. |
| [faithful_core.py](faithful_core.py) | Wraps the unmodified core behind the adapter's interface: cached priors, dither shape and tone plan choice, warm and cold start, added DAC latency. |
| [stub_core.py](stub_core.py) | Stand-in core that holds the start command and adds a sine dither, used to test the adapter without the real core. |
| [arm2.py](arm2.py) | The tuned controller (`arm2`): a subclass of the core, adapted to the default device, that holds the monitor scale stiff, waits for a ring lost to the red, and restarts a ring that fell off to the blue. |
| [hybrid.py](hybrid.py) | The `tlc_wdm` controller. The wavelength-division multiplexing (WDM) bank supervisor of [../baselines/](../baselines/README.md) acquires, then each world is handed to a fresh tuned core warm-started at the applied heater codes. |
| [telemetry_log.py](telemetry_log.py) | Keeps one telemetry row per core step and saves them as an npz file. |
| [__init__.py](__init__.py) | Package docstring only. |
| [core/](core/README.md) | The controller itself, ported from a four-ring design, in ten numbered stages (`b1` to `b10`): dither, lock-in, Kalman filter, supervisor, model predictive control, calibration. |
| [aligned_thermal_fade/](aligned_thermal_fade/README.md) | Opt-in controller that adds dark-current handling, recovery from a deep shared fade and gain correction after a moderate fade. |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`u`$ | heater command as a fraction of full-scale heater power | 1 |
| $`c`$, $`c_\mathrm{min}`$, $`c_\mathrm{max}`$ | heater DAC code and its range | codes |
| $`\delta`$ | detuning, resonance minus laser line, positive when the ring is heated past the line | GHz |
| $`\gamma`$ | half width at half maximum of the drop resonance | GHz |
| $`m`$ | resonance shift of one data level of the drive | GHz |
| $`L_\mathrm{avg}`$ | data-averaged drop lineshape, defined in [core/](core/README.md) | 1 |
| $`p`$ | monitor DC scale, the level a ring would read at the lineshape value 1 | FS (fraction of full scale) |
| $`y`$ | monitor level as a fraction of ADC full scale | FS |
| $`T_s`$ | core period, 100 us | s |

## units.py

The heater digital-to-analog converter (DAC) sets a voltage, so heater power goes as the code squared.

| Function | What it computes |
| --- | --- |
| `physics_power_fraction_from_code` | power fraction of a code, $`u = (c / c_\mathrm{max})^2`$ |
| `physics_min_power_fraction` | smallest reachable power, $`u_\mathrm{min} = (c_\mathrm{min} / c_\mathrm{max})^2`$ |
| `physics_code_from_power_fraction` | nearest code, $`c = \mathrm{clip}(\mathrm{round}(c_\mathrm{max} \sqrt{\mathrm{clip}(u, 0, 1)}),\, c_\mathrm{min},\, c_\mathrm{max})`$, with NaN read as $`u = 0`$ |
| `helper_normalize_monitor_codes` | monitor level $`y = y_\mathrm{codes} / y_\mathrm{fs}`$ |
| `physics_pm_per_ghz` | wavelength step per GHz at a line of frequency $`f`$: $`\lambda = c_0 / f`$, then $`\lambda^2 / c_0 \cdot 10^{21}`$ in pm/GHz, with $`c_0`$ the speed of light |

`validation_power_fraction_unreachable` flags $`u < u_\mathrm{min}`$ or $`u > 1`$, and `validation_code_at_rail` flags a command whose nearest code is $`c_\mathrm{min}`$ or $`c_\mathrm{max}`$.

## tone_plan.py

The lock-in integrates over 4 ms, so sine tones sit on a 250 Hz grid and are counted in bins $`k_i = f_i / 250\,\mathrm{Hz}`$.

| Function | What it computes |
| --- | --- |
| `validation_tone_plan_collisions` | lists every broken rule. Each tone needs $`k_i \ge 8`$. Each demodulated line $`x \in \{k_i, 2 k_i\}`$ needs $`\lvert x - y \rvert \ge 2`$ bins for every other line $`y`$: the other rings' $`k_j`$ and $`2 k_j`$, every sum $`k_a + k_b`$ and difference $`\lvert k_a - k_b \rvert`$ of two tones, and every multiple of the 10 kHz update ripple ($`40 n`$ bins) |
| `solver_collision_free_tone_plan` | depth-first search over increasing bins. It returns the plan with the lowest top tone, and among those the lexicographically smallest |
| `_solver_extend_tone_plan` | the recursive step of that search. It appends the next bin, from one above the last tone up to the fixed top bin $`k_\mathrm{top}`$, drops any prefix that `validation_tone_plan_collisions` rejects (checked up to bin $`4 k_\mathrm{top}`$), and returns the first plan of $`N`$ tones whose last tone is exactly $`k_\mathrm{top}`$ |
| `helper_bins_to_hz` | $`f_i = 250\,\mathrm{Hz} \cdot k_i`$ |
| `validation_sampled_tone_plan_collisions` | the same check for sampled shapes with $`f_i = 100\,\mathrm{kHz} / P_i`$. At ring $`i`$, $`f_i`$ and $`2 f_i`$ must be at least 500 Hz from: its own harmonics 3, 5, 7, 9; harmonics 1, 3, 5, 7, 9 and the second harmonic of every ring within `reach`; sums and differences of any two tones within reach; and 10 kHz to 120 kHz in 10 kHz steps |
| `assembly_sampled_tone_plan` | periods $`P = (26, 22, 16, 14)`$ output samples, repeated every four rings, checked with reach $`\min(N - 1, 3)`$ |

The stored eight-ring sine plan is `EIGHT_RING_BINS` = (16, 24, 28, 34, 36, 42, 46, 54), which is 4.0 to 13.5 kHz.

## priors.py

Everything is read from the nominal design at the static point that gives the most optical modulation amplitude (OMA). Per-ring values that the core stores as one number are averaged over rings.

| Function | What it computes |
| --- | --- |
| `assembly_lightmatter_2026_priors` | the parameter set. The equations are listed below the table |
| `_physics_drop_lineshape_residual` | fit residual $`A \cdot L_\mathrm{avg}(\delta - \delta_0;\, \gamma, m) - P_\mathrm{drop}(\delta)`$ for the unknowns $`(\gamma, A, \delta_0)`$ |
| `_solver_fit_drop_lineshape` | bounded least squares of that residual over $`\lvert \delta - \delta_\mathrm{peak} \rvert \le 1.5\, w_0`$, where $`w_0`$ is half the width of the region above half maximum (at least 1 GHz). The absorbed-power peak is the projection $`(g \cdot P_\mathrm{abs}) / (g \cdot g)`$ on the fitted unit shape $`g`$, and the reported misfit is the rms residual over the drop maximum |
| `_assembly_fast_slow_heat_paths` | splits one ring's own thermal poles. The fastest pole below 1 ms is the fast path. $`R_f`$ is its residue sum, $`R_s`$ the sum of all other residues including the ms tail. Each time constant is a residue-weighted mean, $`\tau = \sum_k R_k \tau_k / \sum_k R_k`$, the slow one over the remaining poles below 1 ms only |
| `_assembly_crosstalk_heat_path` | DC coupling at distance $`d = 1, 2, 3`$: $`c_d = \sum_k R_k^{(d)} / \sum_k R_k^\mathrm{own}`$. One time constant for all, $`\tau_x = \sum_d w_d \tau_d / \sum_d w_d`$ with $`w_d`$ the neighbour's residue sum and $`\tau_d`$ its residue-weighted mean (1 ms if nothing couples) |
| `_physics_ring_pm_per_ghz` | `physics_pm_per_ghz` at each ring's line |

`assembly_lightmatter_2026_priors`, with $`g_\lambda`$ the pm per GHz of the ring's line:

```math
\begin{aligned}
\kappa &= \frac{d\lambda_\mathrm{res}}{dT} \cdot \frac{10^{12}}{g_\lambda} \\
m &= \frac{\lvert \lambda_\mathrm{res}(v_\mathrm{hi}) - \lambda_\mathrm{res}(v_\mathrm{lo}) \rvert}{2} \cdot \frac{10^{12}}{g_\lambda} \\
u_\mathrm{op} &= (c_\mathrm{op} / c_\mathrm{max})^2, \qquad P_\mathrm{max} = \mathrm{mean}(P_h / u_\mathrm{op}) \\
\delta_\mathrm{unheated} &= \delta_\mathrm{op} - \kappa \left( R_h P_h + R_\mathrm{sh} P_\mathrm{abs} \right) \\
y_\mathrm{peak} &= A \cdot \frac{\text{codes per watt}}{y_\mathrm{fs}}, \qquad P_\mathrm{fs} = \mathrm{mean}\!\left( \frac{P_\mathrm{laser} D}{y_\mathrm{peak}} \right) \\
a_\mathrm{abs} &= \mathrm{mean}\!\left( \frac{P_\mathrm{abs,peak}}{P_\mathrm{in}} \right), \qquad \sigma_\mathrm{pd} = \frac{\mathrm{mean}(\sigma_y)}{y_\mathrm{fs}}
\end{aligned}
```

Here $`d\lambda_\mathrm{res}/dT`$ is in m/K and the resonance wavelengths in m, $`R_h`$ and $`R_\mathrm{sh}`$ are the total heater and self-heating resistances (K/W), $`P_h`$ and $`P_\mathrm{abs}`$ the heater and absorbed power at the static point (W), $`A`$ the fitted drop peak (W), $`D`$ the dip depth and $`P_\mathrm{fs}`$ the optical power that gives monitor full scale (mW). The controller parameters take the tone plan, no decimation and a 60 kHz low-pass filter cutoff. `_helper_apply_r13_er_floor` drops the 3.5 dB extinction floor to 0 dB when the setpoint search in `core/b6_setpoints.py` finds no setpoint that meets it.

## stub_core.py

| Function | What it computes |
| --- | --- |
| `helper_first_heater_plan` | hold plus dither at the output sample times $`t_k = t_0 + k\, T_s / n_\mathrm{out}`$: $`u_{k,i} = \mathrm{clip}(u_{\mathrm{hold},i} + a \sin(2 \pi f_i t_k),\, 0,\, 1)`$ |

## controller.py

The core runs every `core_every_n_edges` edges, so $`T_s = n_\mathrm{out} \cdot T_\mathrm{edge}`$, and edge $`e`$ emits plan slot $`e \ \mathrm{mod}\  n_\mathrm{out}`$ converted to a code by `units.py`.

| Function | What it computes |
| --- | --- |
| `_helper_note_block_start` | start time of a block from its first sample tick $`n_1`$, taken at the centre of the integration window of the analog-to-digital converter (ADC): $`t_0 = (n_1 - \tfrac{1}{2} n_\mathrm{win}) \cdot t_\mathrm{tick}`$ |
| `telemetry` | core estimates in mrm units: detuning, sigma and dither amplitude in pm are the GHz values times $`g_\lambda`$, and the drift rate in pm/ms is the GHz/s value times $`g_\lambda \cdot 10^{-3}`$ |
| `_helper_inject_pd_fault` | overwrites one ring's samples inside the fault window with NaN, 0.31, or $`1 - 1 / y_\mathrm{fs}`$ |

`helper_pad_to_common_count` fills a ring's missing sample slots with NaN so later samples keep their time slots.

## arm2.py

| Function | What it computes |
| --- | --- |
| `_helper_stiffen_dc_scale` | for each selected ring, zeroes the covariance between $`p`$ and every other state and caps its variance: $`P_{pp} \leftarrow \min(P_{pp},\, (r\, \lvert p \rvert)^2)`$ with $`r`$ = `stiff_scale_rel` |
| `_helper_constrained_ukf_update` | stiffens rings that have tracked for `stiff_settle_s`, have $`u`$ above `stiff_min_u` and are not heater-limited, runs the filter update, then limits the change of the scale: $`p \leftarrow \mathrm{clip}(p,\, p_0 (1 - \rho T_s),\, p_0 (1 + \rho T_s))`$ with $`\rho`$ = `scale_rate_max` and $`p_0`$ the value before the update |
| `_helper_supervise_red_wait` | a ring that left TRACK with $`\hat{\delta} - \delta_t > 0`$ and $`u`$ at or below `red_floor_u` waits instead of re-acquiring. It stores its scale and the level expected at the operating point, $`y_\mathrm{exp} = p \cdot L_\mathrm{avg}(\delta_t;\, \gamma, m)`$ |
| `_helper_red_wait_step` | re-locks the waiting ring (variance $`4\,\mathrm{GHz}^2`$, stored $`p`$) when the lock-in is valid, $`z_1 < 0`$ and $`y_0 \ge y_\mathrm{exp}`$. After `red_wait_s` it hands the ring to the source back-off with floor $`\max(u - \Delta_\mathrm{back} / g_0,\, 0)`$ |
| `_helper_check_blue_fall` | a tracking ring with $`u`$ above `red_floor_u` whose block level stays below `fall_level` times $`p \cdot L_\mathrm{avg}(\delta_t)`$ for `fall_steps` steps restarts acquisition in its ramp phase with variance $`100\,\mathrm{GHz}^2`$. Lock detection is held off for 1.25 lock-in windows |

$`\delta_t`$ is the ring's setpoint, $`\Delta_\mathrm{back}`$ is `reacquire_backoff` and $`g_0`$ the open-loop heater gain, both from [core/](core/README.md).
