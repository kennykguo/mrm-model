# SPICE model of the eight-ring transmit bank

this folder holds a SPICE netlist of the `g26` transmit bank - eight microrings on one bus, with their heaters, data drivers, monitor photodiodes and the heat paths between them. it serves two purposes.

- **cross-verification.** the netlist states the same physics as `mrm/plant/` in a second, independent solver. `verify.py` compares the two.
- **understanding.** every temperature, optical power and detuning is a node you can plot. the testbenches show lock, crosstalk, thermal bistability and a closed loop.

nothing outside `spice/` changes. `generate.py` only reads the `mrm` package.

## how do i open it in LTspice?

open any `tb_*.cir` file with **File > Open** (choose "all files"), then press **Run**. click **Plot Settings > Add Trace** and pick a node, for example `V(det_pm0)`. the netlists were run with LTspice 17.2.4 on macOS. each testbench takes 5 to 70 seconds. other SPICE programs have not been tried. the behavioral sources use `limit`, `pow`, `floor`, `min`, `max` and the LTspice source options `tripdv` and `tripdt`.

| testbench | what it shows | plot first |
| --- | --- | --- |
| `tb_operating_point.cir` | all eight rings locked at the Python model's warm-start heater codes | the `.op` listing |
| `tb_heater_step.cir` | ring 3's heater code steps by 300 codes, open loop | `V(det_pm3)`, `V(t_ring3)`, then `V(det_pm2)` for crosstalk |
| `tb_aggressor_step.cir` | a 20 mW heater beside ring 0 turns on, open loop | `V(det_pm0)` .. `V(det_pm7)` |
| `tb_bias_step.cir` | every junction bias drops by 50 mV | `V(det_pm0)`, `V(reloma0)` |
| `tb_input_loss_step.cir` | the chip input loses 0.5 dB | `V(p_abs0)`, `V(t_ring0)`, `V(det_pm0)` |
| `tb_heater_sweep.cir` | ring 0's heater ramps down, up and back - thermal bistability | `V(det_pm0)` or `V(p_drop0)` against `V(code0)` |
| `tb_laser_sweep.cir` | all laser lines sweep across the resonances | `V(p_drop0)` against `V(d_lam_pm)` |
| `tb_closed_loop.cir` | a PI lock on every ring rejects the aggressor | `V(det_pm0)`, `V(code0)` |

to plot one node against another, right-click the horizontal axis and type the node in "quantity plotted".

## what is in each file?

| file | content |
| --- | --- |
| `mrm_cells.lib` | the building blocks, one subcircuit each - `mrm_ring`, `heater`, `heater_dac`, `nrz_driver`, `monitor_pd`, `monitor_adc`, `thermal_lag`, `pi_lock`. each starts with its equations and pin list. |
| `g26_bank.lib` | the bank - eight ring blocks on the bus and the shared heater supply. its header lists every input and output node. |
| `g26_thermal.lib` | the heat paths - 970 `thermal_lag` cells, one per lag of the plant's thermal system and in the same order. |
| `g26_inputs.inc` | the nominal drive - lasers, bias, data and the heater codes that lock every ring. |
| `tb_*.cir` | the testbenches above. |
| `generate.py` | writes all of the files above from the `mrm` package. |
| `verify.py`, `ltspice.py` | run LTspice in batch mode and compare with the Python engine. |
| `schematic/` | the same model drawn as LTspice schematics - see "is there a drawn schematic?" below. |
| `circuit/` | the drawn model to use - all eight rings on the shared bus, made of ordinary parts. see [circuit/README.md](circuit/README.md). |

to use the bank in your own netlist, include `g26_bank.lib` and `g26_inputs.inc`, then connect sources to the offset nodes. every input is its nominal value plus an offset node `d_<name>` that rests at zero.

```spice
.include g26_bank.lib
.include g26_inputs.inc
* raise ring 2's heater by 150 codes at 1 ms
Vstep d_code2 0 PULSE(0 150 1m 1n 1n 1 2)
.tran 0 10m 0 5u
```

## how does a ring become a circuit?

a **signal node** carries one physical quantity as a voltage in SI units - temperature in K, power in W, wavelength in m, heater code in codes. heater terminals, junction levels and the photodiode output are real electrical nodes. a probe in another unit says so in its name, such as `det_pm`.

follow one ring around the loop.

1. **heater.** `heater_dac` turns `code` into a voltage. `heater` is a resistor that rises with its own temperature, `R = r0*(1 + tcr*(T - tref))`. its power goes to node `p_heater`.
2. **heat paths.** each `thermal_lag` cell is a current source into a parallel R and C, so `tau*dx/dt = r*P - x`. a temperature node such as `t_ring0` is a series chain of these cells standing on `t_base`. this is the plant's sum of first-order lags, cell for cell.
3. **resonance.** in `mrm_ring`, heat and junction bias move the resonance by `shift(T, V)`. the round-trip phase at each laser line follows from the same index expansion as `mrm/plant/phase.py`.
4. **light.** the ring's through, drop and lost fractions come from the add-drop ring equations at both data levels, weighted by the ones density `rho`. the through power of each line feeds the next ring on the bus.
5. **self-heating.** the absorbed power `p_abs` is a heat source of the same thermal network. SPICE solves this loop directly, which is why the ring has two stable states in `tb_heater_sweep.cir`.
6. **monitor.** `monitor_pd` turns drop power and its own temperature into photocurrent. `monitor_adc` turns that current into a continuous code.

the two probes `det_pm` and `reloma` report the detuning and the modulation depth of each ring on its own line.

## is there a drawn schematic?

yes, in `schematic/`. the netlists above state the full model as text. the sheets in `schematic/` draw it with ordinary parts, so you can read it as a circuit and click a wire to plot it. open an `.asc` file in LTspice and press **Run**.

| sheet | what it draws |
| --- | --- |
| `one_ring.asc` | one ring as a closed loop. start here. |
| `ring_tank.asc` | the resonance alone as a tuned RLC circuit, for an AC sweep. |
| `bank.asc` | all eight rings. each column is a heater DAC, a `ring` block and a `crosstalk` block. |
| `ring.asc`, `crosstalk.asc` | the sheets behind the two blocks. right-click a block in `bank.asc` to open one. |

**what is a real part and what is a formula?**

| part of the model | on the sheet |
| --- | --- |
| heater | a voltage source across a resistor. the resistor value rises 0.14 % per kelvin. |
| heat flow | resistors, capacitors and current sources. node voltage is temperature in K and current is heat in W. three RC cells are shared by every heat source of a ring. one more cell leads to the ring and one to the heater. |
| heat between rings | one RC cell per other ring, driven by a `G` source that carries that ring's heat. |
| monitor | a current source into a 25 kohm load with 80 pF. 40 uA full scale reads 1 V. |
| ring resonance | **formulas.** five behavioral sources compute the detuning and three Lorentzians, `peak/(1 + x*x)`. |

the resonance has no part-level form at these time scales. the light is a 227 THz carrier and the heat moves in microseconds. `ring_tank.asc` shows what the formula stands for - a series RLC circuit with the same Q of 3837 and the same power split. its source resistance is the bus coupler. the power in three more resistors is the light absorbed, scattered and dropped to the monitor. warming the ring detunes the tank.

**what do the sheets simplify?**

- each ring responds to its own laser line. the other seven lines add a fixed amount to its drop and absorbed light, taken at the lock point - about 9 % for ring 0.
- the small loss of a line in the rings before its own is folded into the laser power at each ring. the sheets therefore join rings by heat only.
- the two data levels use fixed junction shifts at 1.05 V bias and 1.3 V swing. bias is not a live input.
- photodiode dark current and the heat of the data drivers are constants.
- the monitor load is an RC average. the Python model integrates and dumps.

these hold near the lock point. for large sweeps, such as the bistability loop, use the netlists.

**do the sheets agree with the netlists?** `schematic/check.py` reads each sheet back into a netlist from its wires, simulates it, and compares it with the netlist bank. on 2026-11-30 the largest differences were

| sheet | compared with | largest difference |
| --- | --- | --- |
| `one_ring.asc` | ring 0 of the bank, settled | 0.001 K ring temperature, 0.09 pm detuning, 0.05 % on absorbed light, drop light and monitor current |
| `one_ring.asc` | ring 0 after a 300-code heater step (15.2 pm move) | 0.11 pm |
| `ring_tank.asc` | the exact ring equations across 8 linewidths, at 0, 2 and 4 K | 0.003 of the laser power |
| `bank.asc` | all eight rings, settled | 0.001 K, 0.10 pm, 0.05 % monitor current |
| `bank.asc` | all eight rings after ring 3's heater step | 0.24 pm |

LTspice for macOS cannot simulate an `.asc` file from the command line. the check therefore does not open the sheets in the LTspice window. the block parameters on `bank.asc` use the `SpiceLine` attribute and have not been tried in the window.

```sh
.venv/bin/python spice/schematic/build.py   # redraw the sheets from the mrm package
.venv/bin/python spice/schematic/check.py   # simulate them and compare
```

**which drawn version do i use?** use `circuit/`. it was chosen on 2026-12-01 and checked against the model at commit `f996a65`. it draws all eight laser lines through all eight rings on one bus. each crossing of a ring and a line is a divider of resistors, not a formula. its monitor integrates and resets with switches. `schematic/` above is an earlier, smaller version. it joins the rings by heat only and holds near the lock point. it was not checked again after the model changed.

## what does the netlist leave out?

the netlist is continuous in time and free of noise. the Python engine is sampled and has noise sources. these parts of the plant are absent.

- the 1 us plant tick, the controller period, and the DAC, ADC and command latencies
- the ADC integrate-and-dump window, sampling, quantization, INL and DNL
- DAC bit-weight errors (the INL bow is included)
- laser RIN, shot noise, front-end noise, bias-DAC noise and flicker noise
- the temperature sensor electronics (the `t_die0` node gives the true sensor-site temperature)
- ring backscatter, a current or power heater driver, heater slew, monitor stray light - `generate.py` stops if the realized world uses one of them
- the bit-error and bit-statistics observables
- the Python controllers. `pi_lock` in `tb_closed_loop.cir` is a continuous stand-in with its own gains.

the netlist describes one world - the nominal `g26` parameters without device variation, from `experiments/examples/steady_pi_lock.yaml`.

## how well does it agree with the Python engine?

`verify.py` runs the same event in LTspice and in the `mrm` engine, then compares every ring. on 2026-11-30 all five cases agreed.

**settled state.** all eight rings at the warm-start heater codes. the largest difference over the eight rings is

| quantity | value at ring 0 | largest difference |
| --- | --- | --- |
| ring temperature | 408.366 K | 0.0007 K |
| heater temperature | 411.391 K | 0.0017 K |
| heater power | 13.718 mW | 0.0005 mW |
| absorbed optical power | 1539.2 uW | 0.21 uW |
| drop power at the monitor | 27.957 uW | 0.004 uW |
| monitor current | 26.571 uA | 0.003 uA |
| detuning | 120.72 pm | 0.05 pm |
| modulation depth | 0.2448 | 0.00005 |
| bus output power per line | 758.2 uW | 0.38 uW |

**open-loop steps.** 20 ms after each event, compared at the end of every 1 us plant tick.

| testbench | largest detuning change | largest difference | in the 20 us after the step |
| --- | --- | --- | --- |
| `tb_heater_step.cir` | 15.2 pm | 0.07 pm | 0.81 pm |
| `tb_aggressor_step.cir` | 88.1 pm | 0.07 pm | 0.05 pm |
| `tb_bias_step.cir` | 0.46 pm | 0.07 pm | 0.11 pm |
| `tb_input_loss_step.cir` | 24.1 pm | 0.08 pm | 0.97 pm |

ring temperatures agree within 1.3 mK in every case. the 0.07 pm floor appears in every case, including the settled state. it is consistent with the noise sources of the engine that the netlist omits. it was not broken down further.

![heater step in both solvers](plots/tb_heater_step.png)

the last column needs a note. an abrupt step excites the 0.4 us self-heating pole. the engine holds absorbed power constant inside each 1 us tick, so for about 10 us it trails the continuous solution by up to 1 pm. rerunning the engine with `sim.dt_plant_s` of 0.1 us moves it toward the SPICE trace - one microsecond after the loss step the gap falls from 0.85 pm to 0.08 pm. `verify.py` reports this window and leaves it out of the pass limit.

the two sweeps and the closed loop have no Python counterpart here. they are demonstrations.

![bistable heater sweep](plots/tb_heater_sweep.png)

![closed loop against the aggressor](plots/tb_closed_loop.png)

run the check yourself from the repository root. it takes about two minutes, or four with `--plot`.

```sh
.venv/bin/python spice/verify.py --plot
```

`--plot` also runs the two demonstrations and writes all figures into `spice/plots/`. LTspice leaves `.raw` and `.log` files beside each testbench - `spice/.gitignore` excludes them.

## how do i regenerate the netlists?

run the generator after the plant or the preset changes, then verify again.

```sh
.venv/bin/python spice/generate.py
```

the event sizes and times of the step testbenches are constants at the top of `generate.py`. `verify.py` reads the same constants, so both sides stay in step.

## notes for LTspice

- **operating point.** a ring at the lock codes can also rest cold and blue of its line. `g26_inputs.inc` carries `.nodeset` hints for the locked branch, as the Python warm start does. the bank file tells LTspice to use source stepping, because plain Newton cannot start from zero through `cos(phase)`.
- **tolerances.** the bank file sets `reltol=1e-4` with small absolute tolerances. below `reltol=1e-5` the LTspice step control stalls on rounding noise.
- **large signals.** LTspice rejects a time step in which a behavioral source moves by about a volt. nodes that carry codes or picometres would then crawl. their sources carry `tripdv=1e9 tripdt=1p`, which switches that rule off. do the same for any source you add that outputs a code.
- **saved signals.** each testbench saves the bank-level nodes. delete its `.save` lines to keep the inside of every cell, such as `V(xring0:c00)`, the cosine of the round-trip phase of ring 0 at line 0 and data level 0.
