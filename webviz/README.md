# Read a recorded experiment

Run `npm --prefix webviz run dev` and open the address it prints. The newest recording opens first. **Browse all experiments** lists every experiment by what it does to the chip, with one row per controller and a mark for whether the rings stayed locked. Only the latest run of each is listed until you tick **Show every saved run**.

| Question | Where to look |
| --- | --- |
| Which bank am I watching? | **Setup details** identifies the replayed bank. In Monte Carlo, **What changed between sampled banks?** lists the observed spread in inputs and scores. |
| What changed during this run? | Move the clock. The overview shows the programmed inputs, the monitor reading, the applied heater command, and the simulated ring response. Under **What changes during this run?**, choose any of the 18 inputs to see its timeline. Active inputs also have a minimum and maximum for each frame. |
| Did the controller preserve the link? | Follow bus-output OMA, relative modulation and predicted BER for the selected ring. **Did the experiment meet its targets?** gives the interval, ring selection, rule, observed value and outcome. |
| Where did the heat go? | **Detailed views → 3-D die** shows the full spatial map and optical spectra at the displayed snapshot time. **Crosstalk** shows how much each heat source contributed. |
| Did the hardware run out of range? | Open **Hardware limits** for the heater rails and converter limits. **Parts over the run** shows the commands, optical outputs and electrical state over time. |

The catalog reads completed manifests under `runs/`. Set `MRM_RUNS_DIR` to browse one folder. Earlier exports can show the quantities their recorder saved. A rerun from the current definition produces its own complete nominal replay. The separate bistability sweep in older recordings has its own inputs and time axis.

## Read an older recording offline

Run these commands from the repository root. Set `RUN` to the directory printed on the last line of your experiment.

```sh
.venv/bin/mrm run experiments/walkthrough-pulse.yaml
RUN=runs/REPLACE_WITH_YOUR_RUN_DIRECTORY
.venv/bin/python webviz/export_run.py "$RUN" --list
.venv/bin/python webviz/export_run.py "$RUN" --case main --world 0
```

Open the printed HTML file in a browser. It includes the recorded data and works offline. A **case** is one group of devices run with the same experiment settings. A **world** is one device in that group. Each world in this example contains eight rings. A sweep has a case for each chosen parameter setting. Monte Carlo can put many sampled worlds in one case.

## Read a trace

1. Select **Relative optical modulation** and **Ring 0**. This is the difference between the two through-port power levels divided by the incident power on the ring's assigned line. A value of zero means that the two output levels coincide.
2. Move the time slider. The number at **7 ms** is the average over the preceding 100 ticks, or 0.1 ms in this setup. It reads **0**. By **10.5 ms** the ring has recovered to **0.242468**. Select ring 1 to see a neighbor under the same disturbance.
3. Read **Score for the selected ring**. Ring 0 averages **0.173102** from 5 to 12 ms. The drive had returned by the final frame. The score includes the outage. Green shading marks the interval used for scoring.
4. Open **Run and source data**. The path names the HDF5 record and gives the sample, world and ring axes. The run also saves the score in `metrics.json`. [Worked experiment](../docs/learn/6-A-WORKED-EXPERIMENT.md)

**Detuning** is the ring resonance wavelength minus its assigned laser wavelength. The viewer converts metres to picometres (pm). **Lock error** subtracts a further reference from the detuning. In the pulse example a separate steady run established each ring's reference. Read the reference printed below the scores. The slider selects a recording window. Its label tells you whether you are seeing a mean, an endpoint or a bound over the window.

Use `--list` to see which cases have traces. For the worked Monte Carlo run, `--case worlds --world 7` opens the eighth sampled device. Set `experiment.record` before running if you need to replay a signal. A metrics-only result needs a new run to record a time series. [Monte Carlo setup](../experiments/walkthrough-pulse-mc.yaml)

Under **Bit errors for this ring**, the worked pulse gives ring 0 a predicted mean of **0.142857** during scoring. Its 7 ms scoring interval is shorter than a 2 s observation window. The window count is zero and the largest window error rate is unavailable. [What the bit counts establish](../docs/results/KNOWN-LIMITATIONS.md#can-a-short-run-establish-a-bit-error-ratio)

## Follow the original heater recording in 3-D

The Experiment picker includes four nominal G26 demonstrations. It also shows spectra and thermal maps computed for selected instants in those runs. Start it from the repository root and open the local address it prints.

```sh
npm --prefix webviz run dev
```

In **Experiment**, pick the original nearby heater cycle heating recording and ring 0. Scrub to **66 ms**. The mean detuning for the latest 0.25 ms window is 502.666 pm. Ring 0’s reference is 125.30 pm, so the plotted lock error is about **+377.37 pm**. At the last complete window, 135.5 ms, the error has fallen to about +0.15 pm. The score still reports a 454.86 pm peak because it includes the earlier excursion. All eight rings ended locked. [Frame values, reference and scores](site/data/scenario_a1_aggressor.json)

A spectrum or thermal map uses the nearest saved instantaneous state. Its time appears on the panel. **Lock performance** summarizes the scoring interval. The curated site's first visit needs internet access for the plotting libraries.

To reproduce a curated plot or inspect the assumptions behind it, use the [data and verification reference](CURATED-REFERENCE.md). To make a disturbance of your own, edit the [worked ramp](../experiments/walkthrough_recovery_ramp.py).
