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

## Verification

| Domain | Sources and modelling | Verification |
| --- | --- | --- |
| Optical | Lightmatter OFC 2025/2026, silicon material data; Femwell, scikit-fem | Tidy3D, MPB mode comparison, Meep FDTD |
| Thermal | imec heater and crosstalk studies; scikit-fem, SciPy, PyAMG | Mesh convergence, energy balance, full eight-ring FEM solve |
| Calibration | Published spectra, heater and bias sweeps; bounded least squares | Parameter profile fits, held-out measurements |

| Optical FDTD simulation | Thermal FEM mesh |
| :---: | :---: |
| ![Meep FDTD field of one ring on its grid](thermal-bank-mesh/fdtd-render/ring-fdtd-field.png) | ![Heat solution on the eight-ring FEM mesh](thermal-bank-mesh/fem-render/thermal-fem-mesh.png) |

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
