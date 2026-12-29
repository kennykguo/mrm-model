# sim

Runs the plant in time. Look here to run a scenario or an experiment and to see what happens in one tick. This folder holds the compiled engine that advances every world tick by tick, a readable NumPy copy of the same tick for checking it, the static locked-state survey used for warm starts, the scoring of each run, and the experiment commands built on top. The device physics itself lives in [../plant](../plant/README.md).

## Files

| File | What it does |
| --- | --- |
| [runner.py](runner.py) | `physics_run_scenario`: loads inputs, builds plant and controller, resets, advances time in kernel blocks, collects metrics and traces. Also splits scoring segments and rounds block ends to controller edges. |
| [run_inputs.py](run_inputs.py) | Resolves the device, the four seed streams, the scenario and the controller of a run. |
| [kernel.py](kernel.py) | Splits the worlds into chunks, runs each chunk of [tick/](tick/README.md) on a thread pool, and re-exports the row index constants. No equations. |
| [kernel_ref.py](kernel_ref.py) | `ReferenceEngine`: the same tick in NumPy, one tick at a time, keeping every tick's truth for parity tests. |
| [reference_outputs.py](reference_outputs.py) | Truth, cold-wavelength solve and oracle scan for the reference engine, written independently of the compiled ones. |
| [steady_state.py](steady_state.py) | `solver_locked_steady_state`: static survey of lock targets, temperatures, heater powers and codes over ambient and bias. |
| [lock_conditions.py](lock_conditions.py) | Pieces of that survey: heat balance in another data state, static heater drive, heater code for a power. |
| [warm_start.py](warm_start.py) | Picks each world's initial heater codes from the survey at its reset ambient and bias. |
| [metrics.py](metrics.py) | Re-exports the names of [scoring/](scoring/README.md). No code of its own. |
| [state_spec.py](state_spec.py) | Re-exports the registry in [state_layout/](state_layout/README.md), builds the row index constants and the layout signature. |
| [experiment.py](experiment.py) | Runs an experiment file, writes the run directory, reruns it, estimates its cost. Uses [experiments/](experiments/README.md). |
| [cli.py](cli.py) | The `mrm run`, `sweep`, `mc`, `compare`, `robust`, `acceptance` and `rerun` commands. |
| [manifest.py](manifest.py) | Re-exports the names of [records/](records/README.md). |
| [bridge.py](bridge.py) | Command line for the external-controller bridge in [controller_link/](controller_link/README.md). |
| [vectors.py](vectors.py) | Records the flat observation and action vectors at each controller edge, saves and loads them, and replays them against a controller. |
| [vector_stream.py](vector_stream.py) | The recorded arrays of one run and their checksum. |
| [vector_hex.py](vector_hex.py) | Hex word files and a Verilog layout header for HDL test benches. |
| [\_\_init\_\_.py](__init__.py) | A comment index; loads the vector writer on first use. |
| [tick/](tick/README.md) | One compiled simulation step for one world, stage by stage. Most of the math is here. |
| [scoring/](scoring/README.md) | Streaming lock, optical modulation amplitude (OMA), bit error rate (BER) and heater metrics, trace windows, and a full-trace check of the same metrics. |
| [experiments/](experiments/README.md) | Planning, running, summarizing and judging the cases of an experiment. |
| [records/](records/README.md) | Run directories, HDF5 traces, provenance hashes and bit-exact comparison of two runs. |
| [state_layout/](state_layout/README.md) | Names, order and meaning of every packed state row and kernel parameter. |
| [controller_link/](controller_link/README.md) | Frame protocol for a controller running outside the process. |

## Order of operations in one tick

`_physics_advance_world_steps` in [tick/timeline.py](tick/timeline.py) runs this for each world. Tick k ends the interval [k - 1, k); one step covers [k, k + h), with h = 1 under the fixed policy. The bracketed keys are the section names in [state_layout/sections.py](state_layout/sections.py).

1. [edge] If a fast kernel is on, feed it the monitor samples released by k.
2. [edge] At a controller edge: release the sensor delay queues (FIFOs), pack the observation, step the controller, clip the command and queue it for k + latency, schedule the next edge. A Python controller returns here and resumes after it writes its command.
3. [latch] Commands due at k reach the digital-to-analog converter (DAC) command inputs and the other registers.
4. [scenario] Scenario values at k and k + 1; latch a rising controller-reset fault.
5. [laser] Line frequency and power, reset ramp, input loss, chip power, wavelength.
6. [data, fault] Ones density, transition density, swing, driver enable, bias offset, the bit pattern of the tick, fault mask and glitch offset.
7. [bias] Bias DAC: latch, fast-kernel offset, latency FIFO, code transfer, held noise, slew and settle.
8. [nrz] The two junction voltages of the two-level (NRZ) data signal.
9. [optics_in] Ring phases, loss, absorbed share and coupling at the previous ring temperature; rebased tuning slope; swing capacitance; bounds on absorbed power for the solve.
10. [activity] Junction and driver switching heat.
11. [thermal_in] Source powers at both ends of the step. Junction, driver, previous heater power and previous absorbed power are held; aggressor powers use the scenario values at k and k + h.
12. [substep] Choose h (auto policy only) and pick the lag coefficients for that h.
13. [heater_split, heater] Heater-resistor temperature without this step's own heater power and its self gain; then the heater DAC path, the driver law with temperature-dependent resistance, and the supply limit.
14. [thermal] Advance the thermal lags and solve every ring's temperature with its absorbed light, in bus order; each accepted ring sets the light reaching the next.
15. [sense_in, sensors] Photodiode (PD) power, background, photodiode and analog-to-digital converter (ADC) temperature, dark current, OMA and BER; then monitor, error counter, temperature sensors and heater readback for each of the h ticks.
16. [truth, oracle, metrics] Ground truth at k + h, the oracle (the best lock point computed from the true device state) on its period, score accumulators and trace windows.
17. [bookkeeping] Detuning rate of the step, step and tick counters, k advances by h.

The equations of each stage are in [tick/README.md](tick/README.md).

## kernel.py

`_physics_advance_world_chunks_on_pool` splits B worlds into contiguous chunks with edges $`\mathrm{round}(i B / n)`$ for $`i = 0 \dots n`$ and n workers. Worlds share nothing, and every random draw depends only on (seed, stream, ring, tick, slot), so the thread count does not change results.

`_physics_advance_world_chunk` is the work of one chunk: for each world b with $`b_0 \le b < b_1`$ it calls `_physics_advance_world_block` of [tick/](tick/README.md) and stores the number of ticks that world advanced. No equations of its own.

## kernel_ref.py

`ReferenceEngine.physics_advance_one_tick` follows the same order with h = 1 and no fast kernel, calling the batched plant functions directly (`thermal.physics_separate_known_heat_and_source_gain_for_observer`, `selfheat.solver_coupled_temperatures`) instead of the packed tables of the compiled tick. The quantities it forms itself are the same as in the compiled tick:

| Quantity | Equation |
| --- | --- |
| power step and input loss | $`10^{d/10}`$ and $`10^{-L/10}`$ for values in dB |
| wavelength | $`\lambda = c / f`$ |
| phase sensitivity | $`\partial\varphi/\partial\lambda_r = 2\pi c \, T_\mathrm{rt} / (\lambda_l - \delta)^2`$ (rad/m) |
| heater-resistor temperature | $`T_H = T_\mathrm{base}(k+1) + T_\mathrm{pre} + g P_H`$ |
| OMA | $`\lvert P_{\mathrm{out},1} - P_{\mathrm{out},0} \rvert`$ on the declared line (W) |

`ReferenceEngine._physics_sample_bitstat_window` is a thin wrapper: at a controller edge it passes the level-1 and level-0 drop powers of the previous tick, with the threshold, ones density, background power, PD and ADC temperatures, gain setting and laser RIN, to the data-path bank's `physics_sample_monitor_window`. `ReferenceEngine.physics_advance_ticks` calls `physics_advance_one_tick` n times.

`validation_full_trace_metrics` passes the stored per-tick truth to the full-trace scorer in [scoring/](scoring/README.md).

## reference_outputs.py

| Function | What it computes |
| --- | --- |
| `solver_cold_wavelength` | five Newton steps on $`n(x) L / x = \mathrm{target}`$, $`x \leftarrow x + (n(x) L / x - \mathrm{target}) \, x^2 / (n_g(x) L)`$, same operation order as `solver_cold_phase_coordinate` in [tick/](tick/README.md) |
| `packing_reference_truth` | the truth fields of [tick/truth.py](tick/truth.py) in NumPy: nearest order, detuning, line the ring sits on, wrong-line state, monitor current, relative optical modulation amplitude (relOMA) |
| `physics_reference_oracle` | the detuning scan of [tick/oracle.py](tick/oracle.py) in NumPy: stable and unrestricted maximum of $`\lvert T_1 - T_0 \rvert`$, with the parabola refinement for the oracle lock reference |

## steady_state.py

`solver_locked_steady_state` works on a grid of ambient temperature, bias, world and ring, with no time stepping. For each grid point and ring, in bus order, and repeated `iterations` times because loss and coupling depend on temperature:

| Step | Equation |
| --- | --- |
| heater-up order | $`m = \lceil \tfrac{1}{2}(\varphi_0 + \varphi_1) / 2\pi \rceil`$ at ambient temperature |
| scan positions | $`\varphi_i = 2\pi m + \tfrac{\partial\varphi}{\partial\lambda_r} \, x_i \, \mathrm{FWHM}`$, $`x_i \in [-1.5, 1.5]`$, $`\mathrm{FWHM} = \lambda_l^2 \Delta f / c`$; the two levels sit at $`\varphi_i \mp \tfrac{1}{2}(\varphi_1 - \varphi_0)`$ |
| relOMA at a scan point | $`\lvert T_1 - T_0 \rvert`$ of the two through-port powers |
| tuning slope | $`s(T) = s_0 (1 + \beta (T - T_0))`$ (m/K) |
| absorption slope | $`\tfrac{dP_\mathrm{abs}}{d\lambda} = P_\mathrm{bus} \cdot \tfrac{1}{2}(\eta_0 \tfrac{\partial A_0}{\partial\varphi} + \eta_1 \tfrac{\partial A_1}{\partial\varphi}) \tfrac{\partial\varphi}{\partial\lambda_r}`$ (W/m) |
| stable point | $`Z_\mathrm{self} \, s(T) \, \tfrac{dP_\mathrm{abs}}{d\lambda} < 1`$ with the ring's static self-heating gain $`Z_\mathrm{self}`$ (K/W) |
| lock target | the stable point with the largest relOMA, refined by the parabola vertex through its neighbours (at most half a grid step), then converted to an exact detuning with `solver_cold_phase_coordinate` |
| absorbed power | $`P_\mathrm{abs} = P_\mathrm{bus} \cdot \tfrac{1}{2}(\eta_0 A_0 + \eta_1 A_1)`$ at the target |
| target temperature | $`T_\mathrm{target} = T_\mathrm{ring} + (d_\mathrm{target} - d_\mathrm{now}) / s(T)`$ |
| light passed on | $`P_\mathrm{bus} \leftarrow P_\mathrm{bus} \cdot \tfrac{1}{2}(T_0 + T_1)`$ on the ring's own line, after the bus segment loss before each ring |

Then all heater powers are solved together through the DC thermal gain matrix $`G`$ (K/W), which accounts for crosstalk:

```math
Z_h P_h = T_\mathrm{target} - T_\mathrm{amb} - G_{\mathrm{ring},\cdot} \, P_\mathrm{src}, \qquad T_\mathrm{obs} = T_\mathrm{amb} + G \, P_\mathrm{src}
```

$`Z_h`$ is the block of $`G`$ from heater sources to ring observers, and $`P_\mathrm{src}`$ holds absorbed, junction and driver heat (and the heater powers in the second equation).

After the last iteration:

| Quantity | Equation |
| --- | --- |
| heater code | smallest code whose static power at the solved heater temperature reaches $`P_h`$; none if $`P_h < 0`$ or the top code falls short |
| reachable mode | a ring with $`P_h < 0`$ moves to order $`m + 1`$ and the bank is solved again, at most N + 1 times |
| supply scale | $`\min(1, \sqrt{P_\mathrm{max} / \sum P}, I_\mathrm{max} / \sum I)`$ over the rings with a code; below 1 clears `code_ok` for the whole bank |
| wrong-line risk | number of foreign lines with $`0 < (\lambda_\mathrm{line} - \lambda_\mathrm{cold}) \bmod \mathrm{FSR} + j \, \mathrm{FSR} \le \lambda_\mathrm{lock} - \lambda_\mathrm{cold}`$, $`\mathrm{FSR} = \lambda_r^2 / (n_g L)`$ |
| code range coverage | fraction of (ambient, bias) points where every ring of the world has a valid code |

`packing_survey_contrast`: bank relOMA $`= 10 \log_{10}`$ of the mean linear relOMA over rings (dB), and its span over ambient, $`\max - \min`$ at each bias and world. This is the number checked by the bound that the oracle relOMA varies by less than 1 dB over temperature (BND-4).

## lock_conditions.py

| Function | What it computes |
| --- | --- |
| `_solver_data_state_heat_balance` | the same heat balance held at the traffic-on target phase, for another data state: $`P_\mathrm{abs} = P_\mathrm{bus} ((1 - \rho) \eta_0 A_0 + \rho \, \eta_1 A_1)`$ and through power $`(1 - \rho) T_0 + \rho T_1`$ with ones density $`\rho`$, scaled swing, that state's junction and driver heat, then the heater solve above |
| `_physics_heater_drive` | static heater power, voltage and current of one code at a given heater temperature, from the plant DAC transfer and driver law with zero extra self-heating gain |
| `_physics_heater_power_at_code` | the power element of `_physics_heater_drive`, $`P_H(\mathrm{code}, T_H)`$ (W); this is the map the bisection below evaluates |
| `_solver_heater_code_for_power` | bisection on the monotone code-to-power map for the smallest code with $`P(\mathrm{code}) \ge P_\mathrm{target}`$; NaN when the top code cannot reach it |

## warm_start.py

`solver_warm_start_codes` runs one survey on the distinct reset ambients (base temperature in K minus 273.15) and mean bias targets of the worlds, each rounded to 6 decimals, with the reset data state. Each world reads its own grid point. A ring without a code starts at `code_min`; codes are rounded to integers. No further equations. The work is in `_solver_warm_start_codes_and_masks`, which also returns the masks of rings without a code, of worlds whose lock codes exceed the heater supply, and of rings moved to the next order in the reachable mode.

## runner.py

| Function | What it computes |
| --- | --- |
| `_physics_run_with_step_policy` | the body of `physics_run_scenario`, which calls it with the `fixed` step policy (h = 1): build, reset or warm start, advance each scoring segment on the open-loop, compiled or Python path, collect results. No equations of its own |
| `_physics_run_open_loop` | advances the plant to the segment end in kernel blocks with `plant.physics_run_ticks` in open-loop mode; block ends come from `_helper_block_end_tick` |
| `_physics_run_python_controller` | runs the kernel until it pauses at a controller edge, samples the sensors, steps the Python controller, validates and packs its command, then resumes the kernel. On a round-robin edge only the active ring's per-ring commands change; a controller-reset fault resets the controller before its step |
| `_helper_block_end_tick` | without edge jitter, the block end is rounded forward to a controller edge: $`\mathrm{phase} + \lceil (k_\mathrm{end} - \mathrm{phase}) / \mathrm{period} \rceil \cdot \mathrm{period}`$, capped at the segment end |
| `_helper_score_segments` | converts `score_from_s` to ticks; a tick k is a nominal edge when $`(k - \mathrm{phase}) \bmod \mathrm{period} = 0`$, and on the Python path a split on an edge moves one tick later |

## state_spec.py

`cache_registry_layout_signature` joins the block row names and the `KParams` and `KState` field names into one string and returns

```math
\left( (\mathrm{crc32} \cdot 2^{30}) \oplus \mathrm{adler32} \right) \bmod 2^{62}
```

The kernel stores this in its compiled cache and refuses to run when it no longer matches.

## Vector files

| Function | Format |
| --- | --- |
| `io_write_hex_words`, `io_read_hex_words` in vector_hex.py | each int64 word is written as 16 hex digits of its two's complement ($`w \bmod 2^{64}`$), one word per line, row-major |
| `VectorStream.io_array_checksum` in vector_stream.py | SHA-256 over, for each array in a fixed order, its name, dtype string and shape as text (each followed by a vertical bar), then the array bytes |
