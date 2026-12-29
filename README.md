# mrm: a simulator for silicon microring modulator banks

[![An eight-ring chip: a glass fibre brings laser light in, each ring picks one colour, and one heater warms its ring](docs/pictures/chip-demo.gif)](docs/pictures/chip-demo.mp4)

*Illustration of the eight-ring bank, not to scale. The heat map is the model's own 3-D heat solve for one 20 mW heater, slowed down. [Full-quality video](docs/pictures/chip-demo.mp4)*

`mrm` simulates eight ring modulators on one shared waveguide: the light, the heat, the electrical drive, the sensors and the controller that keeps each ring on its laser line. Use it to test a control algorithm, or to see how a device or packaging choice changes the result, before you have hardware.

- **Whole device.** Ring optics, heat flow between rings, optical self-heating, heater and data drive, monitor photodiodes and converters, in one time-stepped model.
- **Grounded in data.** The default device is Lightmatter's 2026 eight-ring transmitter, built from published measurements, field and heat solver results, and stated assumptions. [Every number can be traced to its source](docs/how-to/TRACE-A-NUMBER.md).
- **Experiments as files.** One YAML file names the device, the controller, the disturbance and the pass criteria.
- **Bring your own controller.** Start from a [Python or compiled template](examples/controllers/README.md), or use the built-in ones.
- **Browser viewer.** Play back a run: what changed, what the controller saw, and how each ring scored, with a 3-D heat map and a chip layout you can download as GDSII.

## Installation

Requires Python 3.12 or newer. The viewer also needs Node.js 18 or newer.

```sh
git clone https://github.com/kennykguo/mrm-model.git
cd mrm-model
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

Optional extras: `extract` adds the field and heat solvers used to rebuild the stored solver results, and `hdl` adds cocotb for hardware-description-language checks. A normal experiment needs neither.

## Quick start

Run an experiment in which a nearby heater switches on and off while a controller holds the rings on their laser lines:

```sh
.venv/bin/mrm run experiments/nearby-heater-pi.yaml
```

Then open the result in the viewer:

```sh
npm --prefix viewer run dev
```

Open the address it prints and select your run. **Rich visuals → 3-D die** shows the heat map and spectrum at the selected time. The first run compiles the model, which can take several minutes.

To repeat the same experiment on eight randomly sampled devices, run [the Monte Carlo version](experiments/nearby-heater-monte-carlo.yaml). To write your own, see the [experiment guide](experiments/README.md) and the [worked example](docs/learn/6-A-WORKED-EXPERIMENT.md).

## How it works

![Block diagram of one simulated device: drives, heat paths, phase, ring optics, sensors and controller](docs/pictures/architecture.png)

Eight rings, A to H, share one waveguide (the bus) from the lasers to the receiver. Each ring passes or blocks one laser colour to send data. Each has a data driver, a tuning heater, and a monitor photodiode that feeds the controller.

![Eight rings on a shared bus, with ring D enlarged to show its driver, heater, monitor photodiode and heat path to the die](docs/pictures/ring-bank.png)

A ring only works when its resonance sits on its laser line, and heat moves the resonance. Heat comes from the ring's own heater, from its neighbours, from the light it absorbs and from the rest of the chip. The model steps all of this together, and the controller adjusts the heaters to hold every ring in place.

New to ring modulators? Start with [six short pages](docs/learn/1-THE-DEVICE.md) that need only basic optics.

<details>
<summary><b>The parts of the model, with pictures</b></summary>

### Ring optics

Light circulates in both directions in each ring. Two couplers connect the ring to the bus and to a second waveguide that feeds the monitor photodiode.

![One ring with two couplers, two scatterers and four ports](docs/pictures/model-optical.png)

### Heat paths

Every heat source warms every part of the bank to some degree: each ring, its heater, its monitor photodiode and the chip's temperature sensor.

![Heater and absorption crosstalk between eight rings, and the source-to-temperature map](docs/pictures/model-thermal.png)

### Optical self-heating

Light absorbed in a ring warms it, which shifts its resonance, which changes how much light it absorbs. The model solves this loop at every step.

![Loop from absorbed power to ring temperature, resonance, detuning and circulating field](docs/pictures/model-selfheat.png)

### Electrical drive

The heater's resistance rises as it warms, so at a fixed voltage its power falls. The data drive charges the ring's junction through the driver, which heats both.

![Heater resistance feedback and the junction charging circuit](docs/pictures/model-electric.png)

</details>

<details>
<summary><b>The equations, with curves from the default device</b></summary>

### One ring

The through port carries the data and the drop port feeds the monitor. The two data levels shift the resonance, and their difference at the laser is the optical modulation amplitude.

![Through and drop power of one ring for the two data levels, with the round-trip and port equations](docs/slides/model-appendix/figures/model-01-ring.png)

### Resonance shift and shared bus

Temperature and junction bias move the resonance. Each laser line passes every ring in bus order.

![Resonance shift, data-level average and bus equations above the bus transmission across eight laser lines](docs/slides/model-appendix/figures/model-02-shift-bus.png)

### Heat paths

Each heat path is a first-order lag, stepped exactly.

![Ring temperature after a power step from its own heater, absorbed light and a neighbour's heater](docs/slides/model-appendix/figures/model-03-thermal.png)

### Optical self-heating

Absorbed light depends on ring temperature, so the model solves the balance implicitly at every step.

![Optical heating and heat removal against ring temperature, with two stable equilibria and one unstable](docs/slides/model-appendix/figures/model-04-selfheat.png)

### Heater drive

![Heater power against DAC output with and without resistance rise, and the shared supply limit](docs/slides/model-appendix/figures/model-05-heater.png)

### PN junction

![Resonance shift and capacitance against reverse bias, with the data swing shaded](docs/slides/model-appendix/figures/model-06-junction.png)

### Laser

![Eight laser lines 400 GHz apart, with the grid and intensity-noise equations](docs/slides/model-appendix/figures/model-07-laser.png)

### Photodiode and ADC

![Photodiode, integrator and ADC chain, with dark current against temperature](docs/slides/model-appendix/figures/model-08-monitor.png)

### Monitor noise

![Shot, amplifier and laser intensity noise per sample against photocurrent](docs/slides/model-appendix/figures/model-09-noise.png)

### Bit error ratio

The run solves the two data levels at each step. A receiver law converts their difference to an error probability, and the count accumulates over 50,000 bits per step.

![Received modulation amplitude and bit error ratio against detuning, with the receiver equations](docs/slides/model-appendix/figures/model-10-ber.png)

</details>

## Verification

The model is checked against independent solvers and published measurements.

| Part | Built from | Checked against |
| --- | --- | --- |
| Optics | Lightmatter OFC 2025 and 2026 papers, silicon material data; Femwell, scikit-fem | Tidy3D, MPB mode comparison, Meep field simulation |
| Heat | imec heater and crosstalk studies; scikit-fem, SciPy, PyAMG | Mesh convergence, energy balance, a full eight-ring finite-element solve |
| Fit to hardware | Published spectra, heater sweeps and bias sweeps; bounded least squares | Parameter profile fits, measurements held out of the fit |

How well the model matches hardware is in the [hardware comparison](docs/results/HARDWARE-COMPARISON.md), and what it does not capture is in [known limitations](docs/results/KNOWN-LIMITATIONS.md).

<details>
<summary><b>Solver pictures</b></summary>

Field simulation of one ring:

![Meep field simulation of one ring on its grid](docs/pictures/ring-field-simulation.png)

Heat solution on the eight-ring mesh:

![Heat solution on the eight-ring finite-element mesh](docs/pictures/heat-solution-mesh.png)

A SPICE version of the heat model, which repeats it in a second solver, is in progress. [Netlists and checks](spice/README.md) · [Drawn circuit](spice/circuit/README.md)

![Heat network of one ring as resistors and capacitors](spice/circuit/pictures/heat_network.png)

![Light divider of one ring, which feeds its self-heating](spice/circuit/pictures/heat_light_divider.png)

</details>

## Documentation

| I want to | Start here |
| --- | --- |
| Understand the device | [Six short pages, in order](docs/learn/1-THE-DEVICE.md) |
| Look up a word, symbol or code | [Glossary](docs/GLOSSARY.md) |
| Run and read an experiment | [Worked experiment](docs/learn/6-A-WORKED-EXPERIMENT.md) · [Experiment guide](experiments/README.md) · [Viewer guide](viewer/README.md) |
| Describe my own device | [Describe a device](docs/how-to/DESCRIBE-A-DEVICE.md) |
| Write a controller | [Controller templates](examples/controllers/README.md) |
| Know where a number came from | [Trace a number](docs/how-to/TRACE-A-NUMBER.md) |
| Compare controllers | [Controller comparison](docs/results/CONTROLLER-COMPARISON.md) |
| Find everything else | [All documentation](docs/README.md) · [Source folders](mrm/README.md) · [Tests](tests/README.md) · [Tools](tools/README.md) |

## Contributing

See the [contributing guide](docs/contributing/README.md). Before you open a pull request, run the required checks:

```sh
.venv/bin/python linting/required.py
.venv/bin/python -m pytest
```

The full test suite takes over an hour. [The tests guide](tests/README.md) shows how to run one file or one test.
