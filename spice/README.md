# SPICE model of the eight-ring transmitter

A SPICE netlist of the default device (the Lightmatter 2026 eight-ring transmitter, called `lightmatter_2026_eight_ring_transmitter` in file names): eight microrings on one bus, with their heaters, data drivers, monitor photodiodes and the heat paths between them.

It serves two purposes:

- **Cross-check.** The netlist states the same physics as `mrm/plant/` in a second, independent solver. `verify.py` compares the two.
- **Understanding.** Every temperature, optical power and detuning is a node you can plot. The testbenches show lock, crosstalk, thermal bistability and a closed loop.

Nothing outside `spice/` depends on this folder. `generate.py` only reads the `mrm` package.

## Quick start

Open any `tb_*.cir` file in LTspice with **File > Open** (choose "all files"), then press **Run**. Click **Plot Settings > Add Trace** and pick a node, for example `V(det_pm0)`. To plot one node against another, right-click the horizontal axis and type the node in "quantity plotted".

| Testbench | What it shows | Plot first |
| --- | --- | --- |
| `tb_operating_point.cir` | All eight rings locked at the Python model's warm-start heater codes | The `.op` listing |
| `tb_heater_step.cir` | Ring 3's heater code steps by 300 codes, no controller | `V(det_pm3)`, `V(t_ring3)`, then `V(det_pm2)` for crosstalk |
| `tb_aggressor_step.cir` | A 20 mW heater beside ring 0 turns on, no controller | `V(det_pm0)` .. `V(det_pm7)` |
| `tb_bias_step.cir` | Every junction bias drops by 50 mV | `V(det_pm0)`, `V(reloma0)` |
| `tb_input_loss_step.cir` | The chip input loses 0.5 dB | `V(p_abs0)`, `V(t_ring0)`, `V(det_pm0)` |
| `tb_heater_sweep.cir` | Ring 0's heater ramps down, up and back, showing thermal bistability | `V(det_pm0)` or `V(p_drop0)` against `V(code0)` |
| `tb_laser_sweep.cir` | All laser lines sweep across the resonances | `V(p_drop0)` against `V(d_lam_pm)` |
| `tb_closed_loop.cir` | A proportional-integral (PI) lock on every ring rejects the nearby heater | `V(det_pm0)`, `V(code0)` |

The probes `det_pm` and `reloma` report each ring's detuning from its laser line (in pm) and its modulation depth.

The netlists were run with LTspice 17.2.4 on macOS. Each testbench takes 5 to 70 seconds. Other SPICE programs have not been tried: the behavioral sources use `limit`, `pow`, `floor`, `min`, `max` and the LTspice source options `tripdv` and `tripdt`.

## Files

| File | Content |
| --- | --- |
| `mrm_cells.lib` | The building blocks, one subcircuit each: `mrm_ring`, `heater`, `heater_dac`, `nrz_driver`, `monitor_pd`, `monitor_adc`, `thermal_lag`, `pi_lock`. Each starts with its equations and pin list. |
| `lightmatter_2026_bank.lib` | The bank: eight ring blocks on the bus and the shared heater supply. Its header lists every input and output node. |
| `lightmatter_2026_thermal.lib` | The heat paths: 970 `thermal_lag` cells, one per lag of the Python model's thermal system and in the same order. |
| `lightmatter_2026_inputs.inc` | The nominal drive: lasers, bias, data and the heater codes that lock every ring. |
| `tb_*.cir` | The testbenches above. |
| `generate.py` | Writes all of the files above from the `mrm` package. |
| `verify.py`, `ltspice.py` | Run LTspice in batch mode and compare with the Python engine. |
| [circuit/](circuit/README.md) | The model drawn as LTspice schematics made of ordinary parts: all eight rings on the shared bus. Use this drawn version. |
| `schematic/` | An earlier, smaller drawn version. See [Earlier drawn version](#earlier-drawn-version). |

## Use the bank in your own netlist

Include `lightmatter_2026_bank.lib` and `lightmatter_2026_inputs.inc`, then connect sources to the offset nodes. Every input is its nominal value plus an offset node `d_<name>` that rests at zero.

```spice
.include lightmatter_2026_bank.lib
.include lightmatter_2026_inputs.inc
* raise ring 2's heater by 150 codes at 1 ms
Vstep d_code2 0 PULSE(0 150 1m 1n 1n 1 2)
.tran 0 10m 0 5u
```

## How a ring becomes a circuit

A **signal node** carries one physical quantity as a voltage in SI units: temperature in K, power in W, wavelength in m, heater setting in codes. Heater terminals, junction levels and the photodiode output are real electrical nodes. A probe in another unit says so in its name, such as `det_pm`.

Follow one ring around the loop:

1. **Heater.** `heater_dac` turns `code` into a voltage. `heater` is a resistor that rises with its own temperature, `R = r0*(1 + tcr*(T - tref))`. Its power goes to node `p_heater`.
2. **Heat paths.** Each `thermal_lag` cell is a current source into a parallel R and C, so `tau*dx/dt = r*P - x`. A temperature node such as `t_ring0` is a series chain of these cells standing on `t_base`. This is the Python model's sum of first-order lags, cell for cell.
3. **Resonance.** In `mrm_ring`, heat and junction bias move the resonance by `shift(T, V)`. The round-trip phase at each laser line follows from the same index expansion as `mrm/plant/phase.py`.
4. **Light.** The ring's through, drop and lost fractions come from the add-drop ring equations at both data levels, weighted by the ones density `rho`. The through power of each line feeds the next ring on the bus.
5. **Self-heating.** The absorbed power `p_abs` is a heat source of the same thermal network. SPICE solves this loop directly, which is why the ring has two stable states in `tb_heater_sweep.cir`.
6. **Monitor.** `monitor_pd` turns drop power and its own temperature into photocurrent. `monitor_adc` turns that current into a continuous code.

## What the netlist leaves out

The netlist is continuous in time and free of noise. The Python engine is sampled and has noise sources. These parts of the Python model are absent:

- The 1 us simulation tick, the controller period, and the latencies of the digital-to-analog converter (DAC), analog-to-digital converter (ADC) and commands
- The ADC integrate-and-dump window, sampling, quantization and nonlinearity
- DAC bit-weight errors (the integral-nonlinearity bow is included)
- Laser intensity noise, shot noise, front-end noise, bias-DAC noise and flicker noise
- The temperature sensor electronics (the `t_die0` node gives the true temperature at the sensor site)
- Ring backscatter, a current or power heater driver, heater slew and monitor stray light. `generate.py` stops if the device uses one of them.
- The bit-error and bit-statistics outputs
- The Python controllers. `pi_lock` in `tb_closed_loop.cir` is a continuous stand-in with its own gains.

The netlist describes one device: the nominal parameters without device variation, from `experiments/study-steady-pi-lock.yaml`.

## Agreement with the Python engine

`verify.py` runs the same event in LTspice and in the `mrm` engine, then compares every ring. All five cases agreed when last checked (2026-11-30).

**Settled state.** All eight rings at the warm-start heater codes.

| Quantity | Value at ring 0 | Largest difference over the eight rings |
| --- | --- | --- |
| Ring temperature | 408.366 K | 0.0007 K |
| Heater temperature | 411.391 K | 0.0017 K |
| Heater power | 13.718 mW | 0.0005 mW |
| Absorbed optical power | 1539.2 uW | 0.21 uW |
| Drop power at the monitor | 27.957 uW | 0.004 uW |
| Monitor current | 26.571 uA | 0.003 uA |
| Detuning | 120.72 pm | 0.05 pm |
| Modulation depth | 0.2448 | 0.00005 |
| Bus output power per line | 758.2 uW | 0.38 uW |

**Steps without a controller.** 20 ms after each event, compared at the end of every 1 us simulation tick.

| Testbench | Largest detuning change | Largest difference | In the 20 us after the step |
| --- | --- | --- | --- |
| `tb_heater_step.cir` | 15.2 pm | 0.07 pm | 0.81 pm |
| `tb_aggressor_step.cir` | 88.1 pm | 0.07 pm | 0.05 pm |
| `tb_bias_step.cir` | 0.46 pm | 0.07 pm | 0.11 pm |
| `tb_input_loss_step.cir` | 24.1 pm | 0.08 pm | 0.97 pm |

Ring temperatures agree within 1.3 mK in every case. The 0.07 pm floor appears in every case, including the settled state. It is consistent with the engine noise sources that the netlist omits. It was not broken down further.

![heater step in both solvers](plots/tb_heater_step.png)

The last column is larger because an abrupt step excites the 0.4 us self-heating pole. The engine holds absorbed power constant inside each 1 us tick, so for about 10 us it trails the continuous solution by up to 1 pm. Rerunning the engine with `sim.dt_plant_s` of 0.1 us moves it toward the SPICE trace: one microsecond after the loss step the gap falls from 0.85 pm to 0.08 pm. `verify.py` reports this window and leaves it out of the pass limit.

The two sweeps and the closed loop have no Python counterpart here. They are demonstrations.

![bistable heater sweep](plots/tb_heater_sweep.png)

![closed loop against the aggressor](plots/tb_closed_loop.png)

### Run the check

From the repository root. It takes about two minutes, or four with `--plot`.

```sh
.venv/bin/python spice/verify.py --plot
```

`--plot` also runs the two demonstrations and writes all figures into `spice/plots/`. LTspice leaves `.raw` and `.log` files beside each testbench. `spice/.gitignore` excludes them.

## Regenerate the netlists

Run the generator after the Python model or the device preset changes, then verify again.

```sh
.venv/bin/python spice/generate.py
```

The event sizes and times of the step testbenches are constants at the top of `generate.py`. `verify.py` reads the same constants, so both sides stay in step.

## Earlier drawn version

`schematic/` draws the model with ordinary parts so you can read it as a circuit and click a wire to plot it. It is smaller than [circuit/](circuit/README.md): it joins the rings by heat only, holds only near the lock point, and was not checked again after the model changed. Prefer `circuit/`, which draws all eight laser lines through all eight rings on one bus, uses a resistor divider for each crossing of a ring and a line, and has a monitor that integrates and resets with switches.

| Sheet | What it draws |
| --- | --- |
| `one_ring.asc` | One ring as a closed loop. Start here. |
| `ring_tank.asc` | The resonance alone as a tuned RLC circuit with the same quality factor of 3837 and the same power split, for an AC sweep. |
| `bank.asc` | All eight rings. Each column is a heater DAC, a `ring` block and a `crosstalk` block. |
| `ring.asc`, `crosstalk.asc` | The sheets behind the two blocks. Right-click a block in `bank.asc` to open one. |

| Part of the model | On the sheet |
| --- | --- |
| Heater | A voltage source across a resistor. The resistor value rises 0.14 % per kelvin. |
| Heat flow | Resistors, capacitors and current sources. Node voltage is temperature in K and current is heat in W. Three RC cells are shared by every heat source of a ring. One more cell leads to the ring and one to the heater. |
| Heat between rings | One RC cell per other ring, driven by a `G` source that carries that ring's heat. |
| Monitor | A current source into a 25 kohm load with 80 pF. 40 uA full scale reads 1 V. |
| Ring resonance | **Formulas.** Five behavioral sources compute the detuning and three Lorentzians, `peak/(1 + x*x)`. The resonance has no part-level form at these time scales: the light is a 227 THz carrier and the heat moves in microseconds. |

Simplifications, valid near the lock point (for large sweeps such as the bistability loop, use the netlists):

- Each ring responds to its own laser line. The other seven lines add a fixed amount to its drop and absorbed light, taken at the lock point (about 9 % for ring 0).
- The small loss of a line in the rings before its own is folded into the laser power at each ring.
- The two data levels use fixed junction shifts at 1.05 V bias and 1.3 V swing. Bias is not a live input.
- Photodiode dark current and the heat of the data drivers are constants.
- The monitor load is an RC average. The Python model integrates and dumps.

`schematic/check.py` reads each sheet back into a netlist from its wires, simulates it, and compares it with the netlist bank. Largest differences when last checked (2026-11-30):

| Sheet | Compared with | Largest difference |
| --- | --- | --- |
| `one_ring.asc` | Ring 0 of the bank, settled | 0.001 K ring temperature, 0.09 pm detuning, 0.05 % on absorbed light, drop light and monitor current |
| `one_ring.asc` | Ring 0 after a 300-code heater step (15.2 pm move) | 0.11 pm |
| `ring_tank.asc` | The exact ring equations across 8 linewidths, at 0, 2 and 4 K | 0.003 of the laser power |
| `bank.asc` | All eight rings, settled | 0.001 K, 0.10 pm, 0.05 % monitor current |
| `bank.asc` | All eight rings after ring 3's heater step | 0.24 pm |

LTspice for macOS cannot simulate an `.asc` file from the command line, so the check does not open the sheets in the LTspice window. The block parameters on `bank.asc` use the `SpiceLine` attribute and have not been tried in the window.

```sh
.venv/bin/python spice/schematic/build.py   # redraw the sheets from the mrm package
.venv/bin/python spice/schematic/check.py   # simulate them and compare
```

## LTspice notes

- **Operating point.** A ring at the lock codes can also rest cold, on the short-wavelength (blue) side of its line. `lightmatter_2026_inputs.inc` carries `.nodeset` hints for the locked branch, as the Python warm start does. The bank file tells LTspice to use source stepping, because plain Newton iteration cannot start from zero through `cos(phase)`.
- **Tolerances.** The bank file sets `reltol=1e-4` with small absolute tolerances. Below `reltol=1e-5` the LTspice step control stalls on rounding noise.
- **Large signals.** LTspice rejects a time step in which a behavioral source moves by about a volt. Nodes that carry codes or picometres would then crawl. Their sources carry `tripdv=1e9 tripdt=1p`, which switches that rule off. Do the same for any source you add that outputs a code.
- **Saved signals.** Each testbench saves the bank-level nodes. Delete its `.save` lines to keep the inside of every cell, such as `V(xring0:c00)`, the cosine of the round-trip phase of ring 0 at line 0 and data level 0.
