# Set up a bank experiment

Start with [the drive pulse](worked/pulse.yaml). Ring 0 loses its electrical swing from 6 to 8 ms. The other seven rings keep their drive. To try a different setup, copy the [worked folder](worked/) and edit the following five choices.

| Choice | Where to edit | What it means in the drive pulse |
|---|---|---|
| Bank | `extends` and [device.yaml](worked/device.yaml) | Start with eight G26 rings. The device file sets the assumed resonance splitting. [Other presets](../mrm/params/presets/) |
| Starting condition | `experiment.start` | `warm` starts from a computed lock point, useful for testing recovery. Use `cold` to include power-up and acquisition. Use `cold_settled` to start with minimum heater codes, lasers on and temperatures already settled. |
| Timeline | `scenario.name`, `scenario.params`, `experiment.duration_s` | Run for 12 ms. Select `squelch`, ring 0, the on and off times, and the fraction of drive left during the pulse. |
| Controller | `controller.name` and `controller.params` | `pi_lock_c` adjusts the heaters from monitor readings. Change the controller name to compare feedback algorithms on the same pulse. |
| Score | `metrics`, `experiment.score_from_s`, `experiment.record` | Scoring starts at 5 ms. The saved modulation trace shows when contrast disappears. The mean includes the outage even though contrast returns before the run ends. |

Run `.venv/bin/python -m mrm.cli run experiments/worked/pulse.yaml --runs-dir runs/experiments/drive-pulse` from the repository root. In the printed directory, open `report.txt` for the scores. To see the timeline, run `.venv/bin/python webviz/export_run.py RUN_DIRECTORY` and open the HTML it produces.

## How to timestamp each run

Keep one reusable setup in YAML. Each execution gets its own timestamped results folder:

```text
runs/experiments/<experiment-name>/<YYYYMMDDTHHMMSSZ>_<input-hash>/
```

Pass the experiment folder with `--runs-dir`, as in the drive-pulse command above. The simulator supplies the **run start time in UTC** and the first eight characters of the input hash. For example, `20261204T005102Z_a2d1cdb3` started on December 3 at 7:51:02 p.m. in Toronto (December 4 at 00:51:02 UTC). If two runs have the same timestamp and hash, the simulator appends `_2`, then `_3`.

In an index or report, show one row per execution with its **start date, time and timezone**, plus a link to the original run ID. Read the timestamp from `manifest.json` → `created_utc`. The thermal-fade index displays Toronto time and groups runs by scenario. Its links keep the original UTC run IDs.

## Which disturbances can I use?

| What you want to change | Names you can put in `scenario.name` |
|---|---|
| Heat near the bank or the die temperature | `xpu_power_step`, `aggressor_direct`, `soak` |
| Light entering the bank | `fibre_loss_step`, `laser_drift`, `laser_failover` |
| Electrical bias, data swing or traffic | `bias_step`, `bias_ripple`, `squelch`, `traffic_start_stop` |

To see every registered name and the arguments for one disturbance, run this from the repository root. Replace `squelch` with the name you want.

```sh
.venv/bin/python -c 'from mrm.scenarios.registry import helper_scenario_names, packing_builder_help; print(*helper_scenario_names(), sep="\n"); print(packing_builder_help("squelch"))'
```

For a custom timeline, [recovery_ramp.py](worked/recovery_ramp.py) shows how to build a drive waveform from times and levels. For two disturbances in one run, see the [combined heat and optical loss experiment](tlc/hotspot_and_fade.yaml).

## Which controller should I open?

- **Run an existing controller.** The [baselines](../mrm/control/baselines/) include feedback and acquisition controllers. The [TLC guide](../docs/tlc/README.md) compares the earlier tuned controller with the version that recovers from optical power drops.
- **Write your own.** Copy a [controller template](../examples/controllers/README.md). Select it with `controller.name: your_module:YourClass` using an importable module.
- **List selectable names.** The [registry](../mrm/control/registry.py) resolves names to implementations. Print the live list with the command below.

```sh
.venv/bin/python -c 'from mrm.control.registry import helper_available_controllers; print(*helper_available_controllers(), sep="\n")'
```

## What can Monte Carlo vary?

One world is one complete eight-ring bank. The [worked Monte Carlo experiment](worked/pulse_mc.yaml) repeats the same pulse on eight sampled banks. That gives eight bank responses, each with eight coupled rings.

| What changes | Example in G26 | What you control |
|---|---|---|
| Fabrication across dies and rings | Width and silicon thickness have a common die offset and a local ring offset. Bus and drop coupler gaps have local errors. Heater resistance and tuning power also vary. | `variation: sample` and the device seed |
| Laser and monitor differences | Laser lines have shared and line-specific frequency offsets. Each ring’s photodiode responsivity, ADC offset and ADC gain can vary. | The same fabrication setting and device seed |
| Uncertain model inputs | Heat transferred to a neighbor can be stronger or weaker across worlds. | `uncertainty: sample` and the uncertainty seed |
| Measurement noise and random disturbances | A different noise seed changes the noise sequence. The scenario seed affects scenarios that draw random inputs. The programmed pulse times stay fixed. | Noise and scenario seeds |

The [G26 preset](../mrm/params/presets/g26.yaml) gives the distributions and their sources under `variation` and `uncertainty`. These draws show sensitivity to the assumed spread. To compare two exact values, use the [parameter sweep](worked/pulse_sweep.yaml). To compare two controllers fairly, reuse the same preset, start, timeline, seeds and scoring window.
