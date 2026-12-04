# Experiments with a silicon microring bank

[Set up an experiment and find disturbances and controllers](experiments/README.md).

`mrm` simulates eight rings on a shared optical bus. You choose the device properties, decide what happens over time, and record the response. The default G26 bank combines published measurements, solver calculations and assumptions. A **world** is one realization of the whole bank.

Start with the drive-pulse experiment. It removes the drive swing from ring 0 for two milliseconds. You can see the optical modulation disappear and recover, then check why its average over the run is lower than its final value. [Experiment guide (PDF)](docs/guide/experiment/main.pdf) · [Editable LaTeX](docs/guide/experiment/main.tex)

## How do I run the model?

From the repository root, install the development environment once. The first run compiles the simulation kernel and can take several minutes.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/mrm run experiments/worked/pulse.yaml --threads 2
```

The command prints a run directory. Substitute that path for `RUN` below and open the HTML file the exporter prints.

```sh
.venv/bin/python webviz/export_run.py RUN
```

Select **Relative optical modulation** and **Ring 0**. The window ending at 7 ms falls inside the pulse. The value is zero. At 10.5 ms it has recovered to approximately 0.24247. The score card covers 5–12 ms, including the interruption. [Worked YAML](experiments/worked/pulse.yaml)

## How do I make it my experiment?

Copy the worked folder. Its YAML files define the device and experiments. One short Python file shows how to supply your own waveform. [Worked files](experiments/worked/)

| Question | File to edit | What changes |
| --- | --- | --- |
| Which device am I simulating? | [device.yaml](experiments/worked/device.yaml) | Physical inputs inherited from G26. Each override records where its value came from. |
| What happens, and when do I measure it? | [pulse.yaml](experiments/worked/pulse.yaml) | Target rings, pulse timing and residual swing, starting state, duration, scoring start and signals to save. |
| How do I write my own disturbance? | [recovery_ramp.py](experiments/worked/recovery_ramp.py) | Replace an instant recovery with a linear ramp. The two lists give the times and the drive swing at each time. The experiment guide gives the command and a saved value to check. |
| What if one parameter has a different value? | [pulse_sweep.yaml](experiments/worked/pulse_sweep.yaml) | A deliberate comparison at 0 and 7 GHz resonance splitting under the same disturbance. |
| How widely do these results vary across devices? | [pulse_mc.yaml](experiments/worked/pulse_mc.yaml) | Eight sampled worlds. The distributions describe our uncertainty about the device. |

```sh
.venv/bin/mrm run experiments/worked/pulse_sweep.yaml --threads 2
.venv/bin/mrm run experiments/worked/pulse_mc.yaml --threads 2
```

From Python, `mrm.io_run_experiment("experiments/worked/pulse.yaml")` runs the same experiment and returns its metrics, cases and output directory. Earlier checkouts called this entry point `mrm.run`.

For either result, `webviz/export_run.py RUN --list` lists case names, world indices and available records. Invoke it with the environment's Python. Add `--case CASE --world N` to export that world. The four curated G26 demonstrations also include a 3-D die, spectra and thermal maps. Start them with `npm --prefix webviz run dev` and open the address it prints. [Viewer guide](webviz/README.md)

## Where should I look next?

| What I want to know | Where to start |
| --- | --- |
| How does the rest of the code fit around the plant? | [Repository map](docs/README.md) |
| Was this number measured, fitted, calculated or assumed? Which solver results enter a live run? | [Model evidence (PDF)](docs/guide/evidence/main.pdf) · [Editable LaTeX](docs/guide/evidence/main.tex) · [Parameter sources](mrm/params/sources.yaml) |
| Can a heater controller recover after the light level drops? | [Run the power-step comparison](docs/tlc/README.md) |
| How well does the model match hardware, and where does it miss? | [Measured and predicted values by target ID](docs/VALIDATION.md) · [Known limitations](docs/KNOWN_ISSUES.md) |
| Which check covers this result, why does it exist, and when did it last run? | [Test guide](tests/README.md) · [Tool index](tools/README.md) |
| How do I change the package and check its readability? | [Source conventions](docs/CODE_STYLE.md) · [Three lint stages](linting/README.md) |
| Where can I find more runs or a retired study? | [Example experiments](experiments/examples/) · [Acceptance experiments](experiments/acceptance/) · [Archive](archive/README.md) |

The optional `extract` installation extra adds the offline field and heat solvers. The optional `hdl` extra adds cocotb for hardware-description-language checks. A normal Python experiment reads the committed solver results.
