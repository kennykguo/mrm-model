# Experiments

Each YAML file here is one experiment: a device, a controller, a timeline of disturbances, and the rules for scoring the result. Copy a file, edit it, and run it.

## Quick start

Run from the repository root.

```sh
.venv/bin/mrm run experiments/nearby-heater-pi.yaml
.venv/bin/mrm run experiments/nearby-heater-monte-carlo.yaml
npm --prefix viewer run dev
```

The first command heats one ring from a nearby heater while a proportional-integral (PI) controller holds the lock. The second repeats it on eight sampled banks (Monte Carlo). The third opens the [viewer](../viewer/README.md) on the newest run.

## Which file to open

| Goal | Open |
| --- | --- |
| Change a disturbance and run it | [nearby-heater-pi.yaml](nearby-heater-pi.yaml) |
| Write your first setup | [walkthrough-pulse.yaml](walkthrough-pulse.yaml). Its device, sweep and Monte Carlo companions also start with `walkthrough-`. |
| See what a controller must do to pass a benchmark | [check-nearby-heater-cycle.yaml](check-nearby-heater-cycle.yaml). Each `check-*.yaml` file defines one benchmark and its pass/fail rules. |
| Compare controller settings | [study-sweep-pi-gains.yaml](study-sweep-pi-gains.yaml). The `study-` files explore a design question. |
| Repeat the controller comparisons | [reference-matrix.yaml](reference-matrix.yaml) lists the setups, controllers and device variations used. |
| Run a single disturbance | The unprefixed file named for it, such as [laser-wavelength-sweep.yaml](laser-wavelength-sweep.yaml). |

File names ending in `-tlc`, `-wdm` or `-hybrid` use the thermal locking controller, the wavelength-division-multiplexing supervisor, or the two combined.

## What an experiment file sets

Each file names a [device preset](../mrm/params/presets/) for the bank physics and spells out its own timeline, controller settings and run plan.

| What you choose | YAML field | Example |
| --- | --- | --- |
| Physical bank | `device` | `lightmatter_2026_eight_ring_transmitter` selects Lightmatter’s 2026 eight-ring transmitter. |
| Starting state and controller | `experiment.start`, `controller` | `warm` settles the bank at its computed operating point. `cold` starts the heaters at minimum code. |
| What changes during the run | `scenario` | Choose a heater site, power or temperature target, waveform, and timing. [Heating plus optical loss](nearby-heater-and-optical-loss.yaml) shows two simultaneous disturbances. |
| What varies between banks | `experiment.kind`, `n_mc`, `variation`, `uncertainty`, `seeds` | `run` gives one nominal bank. `mc` with `n_mc: 8` gives one nominal bank and eight draws. Each draw simulates all eight coupled rings. |
| What counts as success | `metrics`, `score_from_s`, `acceptance` | Set the lock band and scoring interval. Add rules for peak error, modeled bit error rate, or another score. A completed run can miss a target. |

## Output files

Each run writes its own directory under `runs/` and prints the path when it finishes.

| File in the run directory | What it contains |
| --- | --- |
| `inputs/`, `experiment.resolved.yaml`, `manifest.json` | The author's setup, resolved physical values, code revision, per-bank inputs and run identity. The manifest appears after the recording passes its shape checks. |
| `metrics.json`, `report.txt` | Per-ring scores for every simulated bank, configured criteria and results. Population totals exclude the nominal bank. |
| `trace.h5` | Full-precision recorded windows with time, world (one simulated bank) and ring axes. Only the nominal bank needs time traces. |
| `replay/` | The nominal bank's setup and geometry, all 18 programmed inputs, controller and ring traces, spectra, full spatial heat maps, crosstalk, timing, hardware limits and statistics. The same groups appear for `run` and `mc`. |

The manifest records two format versions. The setup version (`v1`) tells the model how to read the YAML. The export version (`v2`) tells the viewer what files, fields and axes to expect. It also records the Git commit, a fingerprint of local changes, input hashes and seeds, so two runs with the same format can still be told apart by model code.

## Reading a replay

Open the run in the [viewer](../viewer/README.md) and play the nominal bank from start to end.

- Each heat map covers the full die area and is stamped with its actual snapshot time. It comes from the model's heat-transfer law. The rings and monitors also carry their own simulated temperatures.
- The recorder saves up to 64 evenly spaced snapshots, plus frames around programmed starts and ends. Faster events still show in each active input's per-frame minimum and maximum, which are evaluated on every simulation tick.
- For [a drive interruption](drive-pulse.yaml), watch relative modulation fall to zero.
- For [a cold start](cold-start-monte-carlo.yaml), compare the initial heater codes with the first command and the number of rings locked at the end.

## Replay a saved thermal-fade run

```sh
.venv/bin/python -m tools.replay_fade PATH_TO_SAVED_RUN
```

Use a saved run under `runs/experiments/fade-controller/<experiment>/` as the input. The command repeats the recorded disturbance, controller settings, seeds, thermal corner and controller knowledge. It writes a timestamped folder under `runs/experiments/thermal-fade-v2/<experiment>/`. Open that run in the viewer, and read `comparison.json` to see which scores changed from the original, including all eight sampled banks in the cold campaign.
