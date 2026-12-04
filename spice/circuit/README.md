# the eight-ring transmit bank as a circuit

these sheets draw the microring model with parts that a circuit designer knows - resistors, capacitors, a diode, switches and sources. use them to see what the model contains. where a part of the model is not a plain component, the sheet says so, and this page lists it.

the netlists one folder up (`spice/*.lib`, `spice/tb_*.cir`) are the accuracy reference. these sheets are checked against the same Python engine.

## what do i open?

open `tx8.asc` in LTspice and click **Run**. the run takes about 30 seconds and writes about 180 MB of waveforms.

| sheet | what it shows |
| --- | --- |
| `tx8.asc` | the bank. eight laser lines on one bus, eight `ring` blocks, the substrate between the rings, and the shared sources. |
| `ring.asc` | one ring in six panels. right-click a `ring` block on `tx8.asc`, then open its schematic. |
| `tap.asc` | one ring and one laser line. it is a current divider. each ring contains eight. |
| `study_ring_rlc.asc` | the ring resonance as an RLC circuit. an AC sweep. run it alone. |
| `study_modulator.asc` | the modulator diode at 50 Gb/s. it measures the switching heat. run it alone. |
| `study_heat.asc` | the heater, the heat network and the self-heating loop of ring 3, on one sheet with no blocks. run it alone. |

at the start of the run, all eight rings are locked. at 101 us, the heater code of ring 3 increases by 300. plot `t_ring3` (K), `detune3` (pm), `mon3` (code) and `I(Vout3)` (W that remain on line 3). in a ring sheet, plot `v_int` to see the monitor integrate and reset.

## are there pictures of the heat circuits?

yes, in `pictures/`. `picture.py` draws them from the `.asc` files. they are not screen captures. each part, wire and text is at the position that the sheet gives it.

| picture | what it shows |
| --- | --- |
| `heat_one_ring.png` | all of `study_heat.asc`. |
| `heat_heater_and_network.png` | the heater and the heat network of one ring. |
| `heat_network.png` | the heat network alone - five R and C pairs between the ring and the substrate. |
| `heat_light_divider.png` | the light of the ring's own laser line. `Rabsorb` starts the self-heating loop. |
| `heat_resonance_shift.png` | the sources that change temperature into resonance shift. |
| `heat_between_rings.png` | the substrate matrix of `tx8.asc` - the heat paths between the rings. |

`study_heat.asc` shows one ring alone. three sources hold the rest of the bank at its locked state - the temperature under the ring (`Vsub`), the light that the ring absorbs from the other seven lines (`Iother`) and the heat of the data switching (`Idata`).

## what does a voltage or a current mean?

| on the sheet | meaning |
| --- | --- |
| a current on the bus wires and in a tap | light power. 1 A = 1 W. |
| a voltage in the heat network and the substrate | temperature. 1 V = 1 K. |
| a current in the heat network and the substrate | heat. 1 A = 1 W. |
| the voltages `shift0` and `shift1` | resonance shift. 1 V = 1 nm. |
| heater, junction and monitor nodes | real volts and amps. |

## what is in a ring?

follow the loop through the panels of `ring.asc`.

1. **heater.** a DAC makes a voltage. the voltage heats a resistor. the resistor increases 0.14 % for each kelvin.
2. **heat flow.** resistors and capacitors. each R with its C is one delay of the heat. three pairs lead from the ring body to the substrate. absorbed light enters through one more pair (the ring core, 0.4 us). heater power enters through a different pair (1.5 us). these pairs are the first-order lags of the plant.
3. **resonance shift.** three voltage sources in series. they add the shift from heat and the shift from the junction voltage of each data bit.
4. **light.** eight taps, one for each laser line. in a tap, the light divides between four resistors - `Rthrough` (stays on the bus), `Rdrop` (to the monitor), `Rabsorb` (becomes heat) and `Rscatter` (is lost). only `Rthrough` changes with tuning. the divider is the exact ring equation. an ammeter and two controlled sources at the input copy the light forward. thus a later ring cannot change an earlier ring.
5. **monitor.** the photodiode is a current source, 0.95 A for each watt. a switch keeps the integrating capacitor empty, then opens for 2 us. a second switch copies the result to a hold capacitor every 4 us.
6. **modulator.** a diode in reverse bias with its series resistance. at this time scale it only sets a voltage. the data is two DC levels.

on `tx8.asc`, the **substrate** is a matrix. each row is the place under one ring. each cell is one R and C pair with a source that copies the heat of a different ring. the heat of a ring leaves its sheet through an ammeter, `Vheat`. the matrix reads those ammeters.

## which parts are formulas?

six expressions remain. each one is visible next to its part.

| where | the expression | why it is not a component |
| --- | --- | --- |
| `Rthrough` in `tap.asc` | `1/((t1 - t2*a)^2 + 4*t1*t2*a*sin(phi/2)^2)` | this is the resonance. no fixed part changes its value by a factor of one million with tuning. |
| `Bshift_heat`, `Bshift_bit0`, `Bshift_bit1` | shift from temperature and from junction voltage | SPICE cannot show the index of a material or the charge of a diode as a node. |
| `Rheater` and `Bpower` | resistance against temperature, and power `V*I` | a resistor value cannot follow a node without an expression. |
| `Bdata` | switching heat of the junction | the model does not simulate bits. `study_modulator.asc` measures the same heat on the real diode. |
| `Bdark` | dark current of the photodiode against temperature | the temperature of a SPICE diode is a setting, not a node. |
| `Bdetune` | detuning in pm | it is a probe. nothing uses it. |

**the ring resonance has no component in the bank.** `study_ring_rlc.asc` shows its nearest circuit - an LC pair with a source. the internal resistance of the source is the bus coupler. the circuit reflects the power that it cannot take. that reflection is the light that stays on the bus. the bank does not simulate this oscillation. light settles in the ring in picoseconds, and heat moves in microseconds. thus the bank uses only the settled result. that is why `tap.asc` has resistors where the study sheet has L and C. also, one LC pair is one resonance. a real ring has a resonance every 1.8 THz, and `tap.asc` contains all of them.

## what do the sheets simplify?

- the phase of the light is a straight line against the shift, centred on the lock point (7.7 nm). the error is about 1 pm at 1 nm from the lock point and 4 pm at 2 nm.
- the loss for each data bit comes from the values `vbias` and `swing`. the bias node moves only the resonance. to move the two together, change the value `vbias`.
- the photodiode has the temperature of the substrate under its ring. the model gives the photodiode its own heat path. this decreases the monitor code by 0.06 %.
- the eight data drivers are one heat source with one R and C pair for each ring. the settled temperature is exact. only a start or a stop of the data gives a different transient.
- not included - the limit of the shared heater supply, the INL of the DAC, the second aggressor position, the drift of the ADC reference, the rounding of the monitor code, and the delays of the DAC, the ADC and the controller. there is no controller. the heater codes are sources.

## do the sheets agree with the Python model?

`check.py` simulates the sheets and compares them with the `mrm` engine. on 2026-12-04, with the model at commit `61ae795`, all cases agreed.

| case | reference | largest difference |
| --- | --- | --- |
| `tx8.asc` at rest, all eight rings | the engine in its settled lock state | 0.0005 K ring temperature, 0.02 pm detuning, 0.06 % monitor code, 0.02 % bus output power |
| `tx8.asc` after the heater step of ring 3 (15 pm) | the engine, open loop, 3 ms | 0.03 pm. 0.87 pm in the 20 us after the step, where the 1 us tick of the engine is late |
| `study_modulator.asc` | the switching-heat formula of the model, 145.6 uW | 1.0 %. the share of the driver is exact |
| `study_ring_rlc.asc` | the exact ring, within one linewidth | 0.0008 of the input power |
| `study_heat.asc` at rest | ring 3 of the engine in its settled lock state | 0.00004 K ring temperature, 0.003 uW absorbed light, 0.0002 pm detuning |
| `study_heat.asc` after the heater step (15 pm) | ring 3 of the engine, open loop, 3 ms | 0.29 pm and 0.004 K. the sheet holds the other rings fixed. in the bank they also move, a small amount |

the check has two limits.

- LTspice for macOS cannot simulate an `.asc` file from the command line. thus `check.py` reads each sheet into a netlist from its wires, pins and labels (`asc.py`) and simulates that netlist.
- **Run was not clicked in the LTspice window.** an earlier layout of each sheet was opened there on 2026-11-30 and was drawn correctly. the first run in the window is the remaining test of the block parameters and of the `.save` line.

```sh
.venv/bin/python spice/circuit/build.py   # draw the sheets again from the mrm package
.venv/bin/python spice/circuit/check.py   # simulate the sheets and compare, about two minutes
.venv/bin/python spice/circuit/picture.py # draw the pictures again from the sheets
```

## notes for LTspice

- the `.save` line on `tx8.asc` keeps the nodes inside each ring and each tap. then you can plot them. to save less, delete the line.
- the monitor clock makes about 180 time points every 4 us. for a long run, expect a large waveform file.
- a ring can also be stable when it is cold. the `.nodeset` line starts the rings in the locked state.
- to step a different ring, move the label `code_step` from `Vcode3` to a different `Vcode`. then connect `Vcode3` to ground.
- to use the aggressor heater, set `Iaggressor` to `PULSE(0 20m 1m 1u 1u 1 2)`.
