# The eight-ring transmitter as a circuit

LTspice schematics that draw the microring model with parts a circuit designer knows: resistors, capacitors, a diode, switches and sources. Use them to see what the model contains. Where a part of the model is not a plain component, the sheet says so and this page lists it.

The netlists one folder up ([spice/](../README.md): `*.lib`, `tb_*.cir`) are the accuracy reference. These sheets are checked against the same Python engine.

## Quick start

Open `tx8.asc` in LTspice and click **Run**. The run takes about 30 seconds and writes about 180 MB of waveforms.

All eight rings start locked. At 101 us the heater code of ring 3 increases by 300. Plot `t_ring3` (K), `detune3` (pm), `mon3` (code) and `I(Vout3)` (the watts that remain on line 3). In a ring sheet, plot `v_int` to see the monitor integrate and reset.

| Sheet | What it shows |
| --- | --- |
| `tx8.asc` | The bank: eight laser lines on one bus, eight `ring` blocks, the substrate between the rings, and the shared sources. |
| `ring.asc` | One ring in six panels. Right-click a `ring` block on `tx8.asc`, then open its schematic. |
| `tap.asc` | One ring and one laser line. It is a current divider. Each ring contains eight. |
| `study_ring_rlc.asc` | The ring resonance as an RLC circuit, for an AC sweep. Run it alone. |
| `study_modulator.asc` | The modulator diode at 50 Gb/s. It measures the switching heat. Run it alone. |
| `study_heat.asc` | The heater, the heat network and the self-heating loop of ring 3, on one sheet with no blocks. Run it alone. |

## Reading the sheets

| On the sheet | Meaning |
| --- | --- |
| A current on the bus wires and in a tap | Light power. 1 A = 1 W. |
| A voltage in the heat network and the substrate | Temperature. 1 V = 1 K. |
| A current in the heat network and the substrate | Heat. 1 A = 1 W. |
| The voltages `shift0` and `shift1` | Resonance shift. 1 V = 1 nm. |
| Heater, junction and monitor nodes | Real volts and amps. |

## What is in a ring

Follow the loop through the panels of `ring.asc`.

1. **Heater.** A digital-to-analog converter (DAC) makes a voltage. The voltage heats a resistor. The resistance increases 0.14 % for each kelvin.
2. **Heat flow.** Resistors and capacitors. Each R with its C is one delay of the heat. Three pairs lead from the ring body to the substrate. Absorbed light enters through one more pair (the ring core, 0.4 us). Heater power enters through a different pair (1.5 us). These pairs are the first-order lags of the Python model.
3. **Resonance shift.** Three voltage sources in series. They add the shift from heat and the shift from the junction voltage of each data bit.
4. **Light.** Eight taps, one for each laser line. In a tap, the light divides between four resistors: `Rthrough` (stays on the bus), `Rdrop` (to the monitor), `Rabsorb` (becomes heat) and `Rscatter` (is lost). Only `Rthrough` changes with tuning. The divider is the exact ring equation. An ammeter and two controlled sources at the input copy the light forward, so a later ring cannot change an earlier ring.
5. **Monitor.** The photodiode is a current source, 0.95 A for each watt. A switch keeps the integrating capacitor empty, then opens for 2 us. A second switch copies the result to a hold capacitor every 4 us.
6. **Modulator.** A diode in reverse bias with its series resistance. At this time scale it only sets a voltage. The data is two DC levels.

On `tx8.asc`, the **substrate** is a matrix. Each row is the place under one ring. Each cell is one R and C pair with a source that copies the heat of a different ring. The heat of a ring leaves its sheet through an ammeter, `Vheat`. The matrix reads those ammeters.

## Pictures of the heat circuits

`picture.py` draws these from the `.asc` files. They are not screen captures: each part, wire and label is at the position the sheet gives it.

| Picture | What it shows |
| --- | --- |
| [heat_one_ring.png](pictures/heat_one_ring.png) | All of `study_heat.asc`. |
| [heat_heater_and_network.png](pictures/heat_heater_and_network.png) | The heater and the heat network of one ring. |
| [heat_network.png](pictures/heat_network.png) | The heat network alone: five R and C pairs between the ring and the substrate. |
| [heat_light_divider.png](pictures/heat_light_divider.png) | The light of the ring's own laser line. `Rabsorb` starts the self-heating loop. |
| [heat_resonance_shift.png](pictures/heat_resonance_shift.png) | The sources that turn temperature into resonance shift. |
| [heat_between_rings.png](pictures/heat_between_rings.png) | The substrate matrix of `tx8.asc`: the heat paths between the rings. |

`study_heat.asc` shows one ring alone. Three sources hold the rest of the bank at its locked state: the temperature under the ring (`Vsub`), the light the ring absorbs from the other seven lines (`Iother`) and the heat of the data switching (`Idata`).

## Parts that are formulas

Six expressions remain. Each one is visible next to its part.

| Where | The expression | Why it is not a component |
| --- | --- | --- |
| `Rthrough` in `tap.asc` | `1/((t1 - t2*a)^2 + 4*t1*t2*a*sin(phi/2)^2)` | This is the resonance. No fixed part changes its value by a factor of one million with tuning. |
| `Bshift_heat`, `Bshift_bit0`, `Bshift_bit1` | Shift from temperature and from junction voltage | SPICE cannot show the index of a material or the charge of a diode as a node. |
| `Rheater` and `Bpower` | Resistance against temperature, and power `V*I` | A resistor value cannot follow a node without an expression. |
| `Bdata` | Switching heat of the junction | The model does not simulate bits. `study_modulator.asc` measures the same heat on the real diode. |
| `Bdark` | Dark current of the photodiode against temperature | The temperature of a SPICE diode is a setting, not a node. |
| `Bdetune` | Detuning in pm | It is a probe. Nothing uses it. |

**The ring resonance has no component in the bank.** `study_ring_rlc.asc` shows its nearest circuit: an LC pair with a source. The internal resistance of the source is the bus coupler. The circuit reflects the power it cannot take, and that reflection is the light that stays on the bus.

The bank does not simulate this oscillation. Light settles in the ring in picoseconds and heat moves in microseconds, so the bank uses only the settled result. That is why `tap.asc` has resistors where the study sheet has L and C. Also, one LC pair is one resonance. A real ring has a resonance every 1.8 THz, and `tap.asc` contains all of them.

## Simplifications

- The phase of the light is a straight line against the shift, centred on the lock point (7.7 nm). The error is about 1 pm at 1 nm from the lock point and 4 pm at 2 nm.
- The loss for each data bit comes from the values `vbias` and `swing`. The bias node moves only the resonance. To move the two together, change the value `vbias`.
- The photodiode has the temperature of the substrate under its ring. The Python model gives the photodiode its own heat path. This decreases the monitor code by 0.06 %.
- The eight data drivers are one heat source with one R and C pair for each ring. The settled temperature is exact. Only a start or a stop of the data gives a different transient.
- Not included: the limit of the shared heater supply, the integral nonlinearity of the DAC, the second position of the nearby heater, the drift of the analog-to-digital converter (ADC) reference, the rounding of the monitor code, and the delays of the DAC, the ADC and the controller. There is no controller. The heater codes are sources.

## Agreement with the Python model

`check.py` simulates the sheets and compares them with the `mrm` engine. All cases agreed when last checked (2026-12-04, model at commit `61ae795`).

| Case | Reference | Largest difference |
| --- | --- | --- |
| `tx8.asc` at rest, all eight rings | The engine in its settled lock state | 0.0005 K ring temperature, 0.02 pm detuning, 0.06 % monitor code, 0.02 % bus output power |
| `tx8.asc` after the heater step of ring 3 (15 pm) | The engine, no controller, 3 ms | 0.03 pm. 0.87 pm in the 20 us after the step, where the 1 us tick of the engine is late |
| `study_modulator.asc` | The switching-heat formula of the model, 145.6 uW | 1.0 %. The share of the driver is exact |
| `study_ring_rlc.asc` | The exact ring, within one linewidth | 0.0008 of the input power |
| `study_heat.asc` at rest | Ring 3 of the engine in its settled lock state | 0.00004 K ring temperature, 0.003 uW absorbed light, 0.0002 pm detuning |
| `study_heat.asc` after the heater step (15 pm) | Ring 3 of the engine, no controller, 3 ms | 0.29 pm and 0.004 K. The sheet holds the other rings fixed. In the bank they also move, a small amount |

The check has two limits:

- LTspice for macOS cannot simulate an `.asc` file from the command line. `check.py` therefore reads each sheet into a netlist from its wires, pins and labels (`asc.py`) and simulates that netlist.
- **Run has not been clicked in the LTspice window on the current sheets.** An earlier layout of each sheet was opened there and drew correctly. The first run in the window is the remaining test of the block parameters and of the `.save` line.

## Rebuild and check

From the repository root:

```sh
.venv/bin/python spice/circuit/build.py   # draw the sheets again from the mrm package
.venv/bin/python spice/circuit/check.py   # simulate the sheets and compare, about two minutes
.venv/bin/python spice/circuit/picture.py # draw the pictures again from the sheets
```

## LTspice notes

- The `.save` line on `tx8.asc` keeps the nodes inside each ring and each tap so you can plot them. To save less, delete the line.
- The monitor clock makes about 180 time points every 4 us. For a long run, expect a large waveform file.
- A ring can also be stable when it is cold. The `.nodeset` line starts the rings in the locked state.
- To step a different ring, move the label `code_step` from `Vcode3` to a different `Vcode`. Then connect `Vcode3` to ground.
- To use the nearby (aggressor) heater, set `Iaggressor` to `PULSE(0 20m 1m 1u 1u 1 2)`.
