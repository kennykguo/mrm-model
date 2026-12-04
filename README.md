# Experiments with a silicon microring bank

[Set up an experiment and find disturbances and controllers](experiments/README.md).

`mrm` simulates eight rings on a shared optical bus. You choose the device properties, decide what happens over time, and record the response. The default bank (Lightmatter’s 2026 eight-ring transmitter) combines published measurements, solver calculations and assumptions. A **world** is one realization of the whole bank.

![Block diagram of one simulated world: drives, heat paths, phase, ring optics, sensors and controller](docs/architecture.png)

## Run a thermal experiment

Open [the nearby-heater experiment](experiments/nearby-heater-pi.yaml). The file names the Lightmatter 2026 transmitter, the PI controller, the heater site and waveform, and the criteria for keeping a lane locked. To repeat the cycle on eight sampled banks, use [the Monte Carlo definition](experiments/nearby-heater-monte-carlo.yaml). Both files contain their full setup.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/mrm run experiments/nearby-heater-pi.yaml
npm --prefix webviz run dev
```

Open the local address that the viewer prints. Select your experiment to see what changed, what the controller saw, and how the eight rings scored. Open **Rich visuals → 3-D die** for the heat map and spectrum at the selected time. The first model run may take several minutes to compile. [Experiment files and recording format](experiments/README.md) · [Viewer guide](webviz/README.md)

## What the model computes

### Ring bank

Eight rings, A to H, share one bus from the laser bank to the link receiver. Each ring has a data driver on its PN junction, a tuning heater and a monitor photodiode that feeds the controller. All eight sit on a common die with a temperature sensor, aggressor heaters and a heat sink.

![Eight rings on a shared bus, with ring D enlarged to show its driver, heater, monitor photodiode and heat path to the die](docs/model-ring-bank.png)

### Ring optics

Each ring carries a clockwise and a counter-clockwise field. Two couplers connect it to the input/through bus and the add/drop bus, and two scatterers couple the two directions. The drop port feeds the monitor photodiode.

![One ring with two couplers, two scatterers and four ports](docs/model-optical.png)

### Heat paths

Every heat source warms every temperature in the bank through a thermal impedance. The sources are each ring's tuning heater, waveguide absorption, PN junction and driver, plus external aggressor heaters. The temperatures are each ring, its heater resistor and monitor photodiode, and the die sensor.

![Heater and absorption crosstalk between eight rings, and the source-to-temperature map](docs/model-thermal.png)

### Self-heating

Absorbed light heats the ring. The resonance moves to longer wavelength, the detuning from the laser changes, and so does the circulating field and the absorbed power. The model solves this loop at every step.

![Loop from absorbed power to ring temperature, resonance, detuning and circulating field](docs/model-selfheat.png)

### Electrical drive

The heater is voltage driven. Its resistance rises with temperature, so at a fixed voltage the power falls as it warms. The data drive charges the junction capacitance through the driver and series resistance, which heats both.

![Heater resistance feedback and the NRZ junction charging circuit](docs/model-electric.png)

## Verification

| Domain | Sources and modelling | Verification |
| --- | --- | --- |
| Optical | Lightmatter OFC 2025/2026, silicon material data; Femwell, scikit-fem | Tidy3D, MPB mode comparison, Meep FDTD |
| Thermal | imec heater and crosstalk studies; scikit-fem, SciPy, PyAMG | Mesh convergence, energy balance, full eight-ring FEM solve |
| Calibration | Published spectra, heater and bias sweeps; bounded least squares | Parameter profile fits, held-out measurements |

Optical FDTD simulation

![Meep FDTD field of one ring on its grid](thermal-bank-mesh/fdtd-render/ring-fdtd-field.png)

Thermal FEM mesh

![Heat solution on the eight-ring FEM mesh](thermal-bank-mesh/fem-render/thermal-fem-mesh.png)

SPICE model (in progress). It repeats the plant in a second solver. [Netlists and checks](spice/README.md) · [Drawn circuit](spice/circuit/README.md)

![Heat network of one ring as resistors and capacitors](spice/circuit/pictures/heat_network.png)

![Light divider of one ring, which feeds its self-heating](spice/circuit/pictures/heat_light_divider.png)

## Where should I look next?

| What I want to know | Where to start |
| --- | --- |
| How does the rest of the code fit around the plant? | [Repository map](docs/README.md) |
| Was this number measured, fitted, calculated or assumed? Which solver results enter a live run? | [Model evidence (PDF)](docs/guide/evidence/main.pdf) · [Editable LaTeX](docs/guide/evidence/main.tex) · [Parameter sources](mrm/params/sources.yaml) |
| Can a heater controller recover after the light level drops? | [Run the power-step comparison](docs/tlc/README.md) |
| How well does the model match hardware, and where does it miss? | [Measured and predicted values by target ID](docs/VALIDATION.md) · [Known limitations](docs/KNOWN_ISSUES.md) |
| Which check covers this result, why does it exist, and when did it last run? | [Test guide](tests/README.md) · [Tool index](tools/README.md) |
| How do I change the package and check its readability? | [Source conventions](docs/CODE_STYLE.md) · [Three lint stages](linting/README.md) |
| Where can I find more runs or a retired study? | [Current experiments](experiments/) · [Earlier studies](experiments/README.md#earlier-studies) |

The optional `extract` installation extra adds the offline field and heat solvers. The optional `hdl` extra adds cocotb for hardware-description-language checks. A normal Python experiment reads the committed solver results.
