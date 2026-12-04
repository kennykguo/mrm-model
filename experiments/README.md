# Write an experiment

Copy one YAML file and edit it. Start with [one nearby heater and a PI controller](nearby-heater-pi.yaml) or [the same disturbance across eight sampled banks](nearby-heater-monte-carlo.yaml). Each file names a [device preset](../mrm/params/presets/) and spells out its own timeline.

| What you choose | YAML field | Example |
| --- | --- | --- |
| Physical bank | `device` | `lightmatter_2026_eight_ring_transmitter` selects Lightmatter’s 2026 eight-ring transmitter. |
| Starting state and controller | `experiment.start`, `controller` | `warm` settles the bank at its computed operating point. `cold` starts the heaters at minimum code. |
| What changes during the run | `scenario` | Choose a heater site, power or temperature target, waveform, and timing. [Heating plus optical loss](nearby-heater-and-optical-loss.yaml) shows two simultaneous disturbances. |
| What varies between banks | `experiment.kind`, `n_mc`, `variation`, `uncertainty`, `seeds` | `run` gives one nominal bank. `mc` with `n_mc: 8` gives one nominal bank and eight draws. Each draw simulates all eight coupled rings. |
| What counts as success | `metrics`, `score_from_s`, `acceptance` | Set the lock band and scoring interval; add rules for peak error, modeled BER, or another score. A completed run can miss a target. |

```sh
.venv/bin/mrm run experiments/nearby-heater-pi.yaml
.venv/bin/mrm run experiments/nearby-heater-monte-carlo.yaml
npm --prefix webviz run dev
```

## What gets saved?

The **setup version** (`v1`) tells the model how to read the YAML. The **export version** (`v2`) tells the viewer what files, fields and axes to expect. The manifest also records the Git commit, local-change fingerprint, input hashes and seeds. Two runs can use the same format and different model code.

| File in the run directory | What it contains |
| --- | --- |
| `inputs/`, `experiment.resolved.yaml`, `manifest.json` | The author's setup, resolved physical values, code revision, per-bank inputs and run identity. The manifest appears after the recording passes its shape checks. |
| `metrics.json`, `report.txt` | Per-ring scores for every simulated bank, configured criteria and results. Population totals exclude the nominal bank. |
| `trace.h5` | Full-precision recorded windows with time, world and ring axes. Only the nominal bank needs time traces. |
| `replay/` | The nominal bank's setup and geometry, all 18 programmed inputs, controller and ring traces, spectra, full spatial heat maps, crosstalk, timing, hardware limits and statistics. The same groups appear for `run` and `mc`. |

Play the nominal bank from beginning to end. Each heat map covers the full die area shown by the viewer. Its timestamp gives the actual snapshot time. The map comes from the model’s heat-transfer law; the rings and monitors also carry their simulated observer temperatures. The recorder saves up to 64 evenly spaced snapshots, plus frames around programmed starts and ends. Faster events still appear in each active input’s per-frame minimum and maximum, evaluated on every plant tick.

For [a drive interruption](drive-pulse.yaml), watch relative modulation fall to zero. For [a cold start](cold-start-monte-carlo.yaml), compare the initial heater codes with the first command and the number of rings locked at the end. [Viewer guide](../webviz/README.md)

## Earlier studies

The grouped subfolders (acceptance, examples, tlc and worked) keep the original experiment definitions and the inputs used by historical comparisons. These include parameter grids, controller comparisons, long thermal soaks and direct steady-state solves. A direct solve has temperature and bias axes instead of a time trace. Existing saved results keep their original format and revision.

## Replay a saved thermal-fade run

From the repository root, run `python -m tools.replay_fade PATH_TO_SAVED_RUN` with the project environment active. Use the descriptive link under `runs/experiments/fade-controller/<experiment>/` as the input. The command repeats the recorded disturbance, controller settings, seeds, thermal corner and controller knowledge. It writes a timestamped folder under `runs/experiments/thermal-fade-v2/<experiment>/`. Open the run in the viewer. Read `comparison.json` to see which scores changed from the original, including all eight sampled banks in the cold campaign.
