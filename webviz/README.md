# Read a saved experiment

Start with the physical question you ran. In the [worked pulse](../experiments/worked/pulse.yaml), ring 0 loses its drive swing from 6 to 8 ms. The replay lets you see when its optical modulation disappears, how much returns and how the interruption affects the score.

## Open a run in the demo viewer

Run `npm --prefix webviz run dev` from the repository root and open the address it prints. **Experiment** lists the four demo recordings and saved experiments. **Find run** searches by experiment, scenario or controller. Use **Include earlier models** to see results from older model revisions. **Version unknown** means the recorded revision could not be matched to a clean model.

Choose a saved run, then a **case**, **world** and **ring**. The same playback bar and tabs follow that selection:

| Tab | What to look for |
| --- | --- |
| Run overview | Bank, starting condition, controller, programmed events and recorded response. Select an event to move the clock. |
| 3-D die | Read all rings at the same time. Eight-ring G26 runs can color the reference die layout with a recorded signal. Full temperature maps and spectra are available in the demo recordings. |
| Parts over the run | Pick a part and a recorded quantity. The plot labels the controller’s observations, its actions and internal simulated quantities. |
| Statistics | Search saved scores and inspect final readings for each ring, wavelength and thermal observer. |
| Lock performance | Final locks, recovery and predicted BER. A run with no completed BER window has no peak window BER. |
| Hardware limits and Crosstalk | Inspect saved heater-limit scores or compare neighbors during the same disturbance. Individual heat-source contributions require a recording that contains them. |

For the worked pulse, open **Parts over the run → Ring → Relative optical modulation**. Select ring 0 and move the clock to **7 ms**. The reading is **0**. Select ring 1 at the same time to see the neighboring lane keep its contrast. **Compare runs** puts a second saved experiment beside the first at the same time.

The picker reads experiment manifests under `runs/` in the main and linked checkouts. To use one archive, set `MRM_RUNS_DIR` before starting the server. The viewer checks trace identity and reads the saved scores even when no time trace exists. Programmed event times appear when the reconstructed built-in scenario matches the fingerprint saved with the run. Steady-state surveys use temperature and bias selectors.

## Export an offline replay

Run these commands from the repository root. Set `RUN` to the directory printed on the last line of your experiment.

```sh
.venv/bin/mrm run experiments/worked/pulse.yaml
RUN=runs/REPLACE_WITH_YOUR_RUN_DIRECTORY
.venv/bin/python webviz/export_run.py "$RUN" --list
.venv/bin/python webviz/export_run.py "$RUN" --case main --world 0
```

Open the printed HTML file in a browser. It includes the recorded data and works offline. A **case** is one group of devices run with the same experiment settings. A **world** is one device in that group. Each world in this example contains eight rings. A sweep has a case for each chosen parameter setting. Monte Carlo can put many sampled worlds in one case.

## Read a trace

1. Select **Relative optical modulation** and **Ring 0**. This is the difference between the two through-port power levels divided by the incident power on the ring's assigned line. A value of zero means that the two output levels coincide.
2. Move the time slider. The number at **7 ms** is the average over the preceding 100 ticks, or 0.1 ms in this setup. It reads **0**. By **10.5 ms** the ring has recovered to **0.242468**. Select ring 1 to see a neighbor under the same disturbance.
3. Read **Score for the selected ring**. Ring 0 averages **0.173102** from 5 to 12 ms. The drive had returned by the final frame. The score includes the outage. Green shading marks the interval used for scoring.
4. Open **Run and source data**. The path names the HDF5 record and gives the sample, world and ring axes. The run also saves the score in `metrics.json`. [Experiment guide (PDF)](../docs/guide/experiment/main.pdf)

**Detuning** is the ring resonance wavelength minus its assigned laser wavelength. The viewer converts metres to picometres (pm). **Lock error** subtracts a further reference from the detuning. In the pulse example a separate steady run established each ring's reference. Read the reference printed below the scores. The slider selects a recording window. Its label tells you whether you are seeing a mean, an endpoint or a bound over the window.

Use `--list` to see which cases have traces. For the worked Monte Carlo run, `--case worlds --world 7` opens the eighth sampled device. Set `experiment.record` before running if you need to replay a signal. A metrics-only result needs a new run to record a time series. [Monte Carlo setup](../experiments/worked/pulse_mc.yaml)

Under **Bit errors for this ring**, the worked pulse gives ring 0 a predicted mean of **0.142857** during scoring. Its 7 ms scoring interval is shorter than a 2 s observation window. The window count is zero and the largest window error rate is unavailable. [What the bit counts establish](../docs/KNOWN_ISSUES.md#can-a-short-run-establish-a-bit-error-rate)

## Explore a bank in 3-D

The Experiment picker includes four nominal G26 demonstrations. It also shows spectra and thermal maps computed for selected instants in those runs. Start it from the repository root and open the local address it prints.

```sh
npm --prefix webviz run dev
```

In **Run overview**, pick the A1 heating experiment and ring 0. Scrub to **66 ms**. The mean detuning for the latest 0.25 ms window is 502.666 pm. Ring 0’s reference is 125.30 pm, so the plotted lock error is about **+377.37 pm**. At the last complete window, 135.5 ms, the error has fallen to about +0.15 pm. The score still reports a 454.86 pm peak because it includes the earlier excursion. All eight rings ended locked. [Frame values, reference and scores](site/data/scenario_a1_aggressor.json)

A spectrum or thermal map uses the nearest saved instantaneous state. Its time appears on the panel. **Lock performance** summarizes the scoring interval. The curated site's first visit needs internet access for the plotting libraries.

To reproduce a curated plot or inspect the assumptions behind it, use the [data and verification reference](curated-reference.md). To make a disturbance of your own, edit the [worked ramp](../experiments/worked/recovery_ramp.py).
