# Viewer

A browser viewer for recorded experiments: scrub through time and see the inputs, the controller's commands, each ring's response, heat maps, spectra and scores.

## Quick start

Run an experiment, then start the viewer from the repository root and open the address it prints.

```sh
.venv/bin/mrm run experiments/walkthrough-pulse.yaml
npm --prefix viewer run dev
```

The newest recording opens first. **Browse all experiments** lists every experiment by what it does to the chip, with one row per controller and a mark for whether the rings stayed locked. Only the latest run of each is listed until you tick **Show every saved run**.

The viewer needs Node 18 or newer and has no packages to install. Its first visit needs internet access for the plotting libraries.

| Command (from the repository root) | What it does |
| --- | --- |
| `npm --prefix viewer run dev` | Serves the viewer locally and reloads on changes. Set `PORT` for another port (default 8000). |
| `npm --prefix viewer run regen` | Regenerates the built-in demonstration data with `generate.py`. |
| `npm --prefix viewer run check` | Checks the demonstration data against fresh simulations with `check_data.py`. |

The catalog reads completed runs under `runs/`. Set `MRM_RUNS_DIR` to browse one folder.

## Where to look

| Question | Where to look |
| --- | --- |
| Which bank am I watching? | **Setup details** identifies the replayed bank. In Monte Carlo, **What changed between sampled banks?** lists the observed spread in inputs and scores. |
| What changed during this run? | Move the clock. The overview shows the programmed inputs, the monitor reading, the applied heater command, and the simulated ring response. Under **What changes during this run?**, choose any of the 18 inputs to see its timeline. Active inputs also have a minimum and maximum for each frame. |
| Did the controller keep the link working? | Follow the optical modulation amplitude at the bus output, relative modulation and predicted bit error rate for the selected ring. **Did the experiment meet its targets?** gives the interval, ring selection, rule, observed value and outcome. |
| Where did the heat go? | **Detailed views → 3-D die** draws the chip as a physical device in its material colors. With **Heat overlay: on**, each ring, heater, monitor photodiode and the chip surface also takes the color of its own temperature, from blue (no change) to red (hot); switch it off to see the plain device. **Connections and package: on** adds the silicon base, the clear glass over the devices, a fibre in a groove at each end of the bus, the tapers, the heater wiring and the bond pads: these show how such a chip is built, are not in the simulation and are not the real layout, and layer heights are not to scale. The page also shows the temperature map from above and the optical spectra at the displayed snapshot time. **Crosstalk** shows how much each heat source contributed. |
| What is drawn on the chip, and how big is it? | **Detailed views → Chip layout** shows the bank as a flat mask drawing at true size, with a GDSII download. |
| Did the hardware run out of range? | Open **Hardware limits** for the heater rails and converter limits. **Parts over the run** shows the commands, optical outputs and electrical state over time. |

Recordings made by earlier versions show only the quantities their recorder saved. Rerun the experiment to get a complete replay.

### Terms

- **Detuning** is the ring's resonance wavelength minus its assigned laser wavelength, shown in picometres (pm).
- **Lock error** is the detuning minus a reference. In the pulse example a separate steady run established each ring's reference, printed below the scores.
- **Relative optical modulation** is the difference between the two through-port power levels divided by the incident power on the ring's assigned line. Zero means the two output levels coincide.
- A **case** is one group of devices run with the same experiment settings. A sweep has a case for each parameter setting.
- A **world** is one simulated device (bank of eight rings) in a case. Monte Carlo can put many sampled worlds in one case.

## Chip layout and GDSII download

**Detailed views → Chip layout** draws the eight rings the way a layout editor does: one colour and fill per layer, at true size, with a scale bar and cursor coordinates. Drag to move, scroll to zoom, click a ring to select it.

- **From the model** (solid outlines): rings, bus and drop waveguides, heaters, and the sites of the monitor photodiodes, drivers and nearby heater. Sizes and positions come from `site/data/meta.json`. Each layer says what is assumed; the waveguide routing is drawn, not modelled.
- **Illustrative connections** (dashed outlines, hidden until you switch them on or press **Fibre end**): fibres in etched grooves, the tapers between fibre and bus, heater wiring to bond pads, and the photodiode bodies. They follow the published description of the chip platform, are not the real layout, and do not affect the simulation.

**Download GDSII** saves the layers that are switched on (1 nm grid, coordinates in µm, one cell). Model layers use layer numbers below 100, illustrative layers 101 and up. The file is a drawing of the simulated layout, not a design for manufacturing. `node viewer/scripts/check-layout.mjs` checks the shapes and the file against `meta.json`.

## Export a run to one offline file

Set `RUN` to the directory printed on the last line of your experiment.

```sh
RUN=runs/REPLACE_WITH_YOUR_RUN_DIRECTORY
.venv/bin/python viewer/export_run.py "$RUN" --list
.venv/bin/python viewer/export_run.py "$RUN" --case main --world 0
```

Open the printed HTML file in a browser. It includes the recorded data and works offline.

- `--list` shows which cases have traces.
- For the [worked Monte Carlo run](../experiments/walkthrough-pulse-mc.yaml), `--case worlds --world 7` opens the eighth sampled device.
- Set `experiment.record` before running if you need to replay a signal. A metrics-only result needs a new run to record a time series.

### Worked example: read a trace

Using the export of `experiments/walkthrough-pulse.yaml` above:

1. Select **Relative optical modulation** and **Ring 0**.
2. Move the time slider. The number at **7 ms** is the average over the preceding 100 ticks (0.1 ms in this setup). It reads **0**. By **10.5 ms** the ring has recovered to **0.242468**. Select ring 1 to see a neighbor under the same disturbance.
3. Read **Score for the selected ring**. Ring 0 averages **0.173102** from 5 to 12 ms. The drive had returned by the final frame, but the score includes the outage. Green shading marks the interval used for scoring.
4. Open **Run and source data**. The path names the HDF5 record and gives the sample, world and ring axes. The run also saves the score in `metrics.json`. [Worked experiment](../docs/learn/6-A-WORKED-EXPERIMENT.md)

The slider selects a recording window. Its label says whether you are seeing a mean, an endpoint or a bound over the window.

Under **Bit errors for this ring**, the worked pulse gives ring 0 a predicted mean of **0.142857** during scoring. Its 7 ms scoring interval is shorter than a 2 s observation window, so the window count is zero and the largest window error rate is unavailable. [What the bit counts establish](../docs/results/KNOWN-LIMITATIONS.md#short-runs-cannot-establish-a-bit-error-ratio)

## Built-in demonstrations

The **Experiment** picker includes four demonstrations of the default device (the Lightmatter 2026 eight-ring transmitter, nominal values). They also show spectra and thermal maps computed for selected instants.

### Worked example: the nearby heater cycle

Pick the original nearby heater cycle recording and ring 0, then scrub to **66 ms**.

- The mean detuning for the latest 0.25 ms window is 502.666 pm. Ring 0's reference is 125.30 pm, so the plotted lock error is about **+377.37 pm**.
- At the last complete window, 135.5 ms, the error has fallen to about +0.15 pm.
- The score still reports a 454.86 pm peak because it includes the earlier excursion.
- All eight rings ended locked.

[Frame values, reference and scores](site/data/scenario_a1_aggressor.json)

A spectrum or thermal map uses the nearest saved instantaneous state. Its time appears on the panel. **Lock performance** summarizes the scoring interval.

## Related pages

- [Data and verification reference](CURATED-REFERENCE.md): where each demonstration plot comes from and how its data was checked.
- [Worked ramp](../examples/scenarios/recovery_ramp.py): a starting point for a disturbance of your own.
- [Experiments](../experiments/README.md): how to write and run an experiment.
