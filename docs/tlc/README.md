# Can the heater controller recover when less light reaches the bank?

All eight rings start locked. At 10 ms the experiment increases fibre loss by 1 dB. About 79% of the original optical power still reaches the bank. This makes the monitor current fall and changes how much the light heats each ring. The controller sees monitor samples and heater commands. It must work out how to adjust the heaters with the light level and the ring temperature both changing.

Run the new controller from the repository root:

```sh
.venv/bin/python -m mrm.cli run experiments/reference-aligned-one-db.yaml
```

For the same experiment with the earlier tuned controller:

```sh
.venv/bin/python -m mrm.cli run experiments/reference-aligned-one-db.yaml --set controller.name=tlc_arm2
```

Open the run directory printed at the end. In report.txt, check “Rings unlocked at the end” and “Rings on a foreign line at the end”. Then check the longest lock excursion. A controller can recover all eight wavelengths and still lose lock during the disturbance.

## Reruns on main revision `0f3be51`

The nominal 1 dB experiment finished with all eight rings on their assigned wavelengths. Across the eight controller runs in the comparisons below, all 110 saved datasets per run, including heater commands and optical signals, matched the earlier port exactly. The [trace comparison](trace-checks-0f3be51.json) lists completed reruns on this revision. Each entry gives the earlier run ID, the new run ID and any channels that changed.

The original matrix and the initial port results below have their own run IDs. To compare a matrix run on this revision with the fork, use `python -m tools.tlc_compare_archive --runs-dir runs/tlc-0f3be51/matrix --out docs/tlc/matrix-comparison-0f3be51.csv`.

## Initial comparison on fbb6f37

These runs use main revision `fbb6f37`, a single nominal device, and noise seed zero. Both controllers received the same disturbance and used the same 5 pm lock threshold with 1 pm hysteresis. The RMS column averages the eight per-ring RMS errors using the fork's trace analysis. Each row is one simulation.

| Shared input power step | Controller | Rings locked to their assigned line at the end | Rings on a wrong line | Mean RMS error |
| --- | --- | ---: | ---: | ---: |
| −1 dB | Earlier tuned controller | 0/8 | 0 | 59.29 pm |
| −1 dB | New fade recovery | 8/8 | 0 | 2.94 pm |
| −3 dB | Earlier tuned controller | 0/8 | 6 | 3,088.16 pm |
| −3 dB | New fade recovery | 7/8 | 0 | 126.71 pm |

With heating beside the photodiode, the earlier controller finished with two assigned locks and five rings on a wrong line. The new controller finished with seven assigned locks and zero on a wrong line. Its mean RMS error was 11.36 pm, matching the published value to two decimal places. The earlier controller measured 1,425.15 pm here versus 2,203.10 pm in the fork’s final report. The fork’s earlier 151-run matrix lists a third value for the earlier controller, 2,293.85 pm, with four wrong lines. Rerunning the fork itself at ca25c5e reproduced that earlier matrix result to two decimal places, including all four wrong lines (run 20261204T000409Z_ae801d26). The final report gives no stock run ID. Its 2,203.10 pm value remains unverified. Comparing the two stock traces, the largest difference in the first 20 µs average is only 0.037 pm. The first average that differs by more than 1 pm occurs at 48.54 ms. That locates where the runs start to separate during heating. The [run IDs and scores](nominal-comparison.json) identify the local inputs and results.

When heat and the 3 dB drop arrive together, neither controller recovers any assigned locks. The new controller finishes with seven rings on a wrong line here. The fork reported four. The new controller’s mean RMS error falls from 2,973.94 pm with stock control to 1,843.91 pm. That smaller error still leaves all eight rings unlocked.

The final assigned-lock counts in these eight runs match the fork. After the readability edits, all eight replays matched their pre-cleanup runs exactly across all 110 saved datasets per replay. The [trace checks](trace-checks.json) give both run IDs. For the new controller at −1 dB, the longest excursion was 0.279 ms. These runs check recovery on the simulated device. A hardware claim would require a measured response to the same power step.

The [original report](https://github.com/safregia/mrm-model/blob/ca25c5e544f18ee916e0ce331907812170bf9b5f/docs/tlc/SOFTWARE_STRICT_ALIGNED_THERMAL_FADE.md) records the fork's other timings, noise seeds, heating cases and cold starts. The [experiment files](../../experiments/tlc) specify the inputs. The [original results](https://github.com/safregia/mrm-model/blob/ca25c5e544f18ee916e0ce331907812170bf9b5f/docs/tlc/results.json) retain the fork's run IDs.

## What else can I run?

| Question | Experiment |
| --- | --- |
| Can the controller recover when half the light is lost? | `power_step_tlc.yaml` adds 3 dB of fibre loss at 10 ms. |
| What happens when a nearby heater warms the photodiode? | `monitor_heater_cycle_tlc.yaml` moves the heat source beside the monitors. |
| What if both problems happen together? | `hotspot_and_fade.yaml` drops the light level at the peak of heating, 65.35 ms into the run. |
| Can the controller find each wavelength from a cold start? | `cold_campaign_tlc.yaml` starts eight banks with their heaters off and varies ambient temperature and noise. This test uses a 300 pm capture window. |

The earlier tuned controller is named `tlc_arm2`. The new one is named `tlc_software_strict_aligned_thermal_fade`. The new controller follows smaller drops while tracking. For a large shared drop it scans the heaters to find the resonances again. When heat makes a photodiode unreliable, it can use a neighboring ring's heater history.

For the original controller comparison, run `bash tools/tlc_run_all.sh --runs-dir runs/tlc-matrix`. Its matrix includes the original controller, its tuned version, PI and other baselines. The separate −1 dB experiment above selects the new variant directly.

To repeat the two-controller comparison across the 15 disturbance and startup cases, run `python -m tools.tlc_fade_compare`. Add `--corners` to test four thermal presets with either matching or nominal controller assumptions. Add `--repeat` to change noise seeds and shift the timing of the 1 dB step. The historical report gives the number of seeds. The repeat command uses consecutive seeds starting at zero.

## What physics does the controller know?

The simulated transmitter still uses the current electrical, optical and thermal plant. The controller builds a smaller model from the nominal device settings released by the experiment. It fits a resonance curve, groups the heater response into fast and slow parts, and estimates how much neighboring heaters affect the ring. A voltage DAC code becomes an estimated heater power fraction by squaring its fraction of full-scale voltage. The plant computes the actual heater power using the supply and heater resistance. A difference between the controller's estimate and the simulated device can affect recovery.

In the matching-knowledge runs, the controller receives the nominal design for that thermal preset. In the mismatch runs, the plant uses the changed thermal response while the controller starts with the standard G26 design. Both controllers still have to infer drift from the monitor samples.

Two controller choices matter when interpreting a failed recovery. When searching for lock, the controller estimates how far the resonance moved during the monitor averaging window using the startup scan rate. The recovery scan can move faster. Also, the controller caps the base heater command before adding its small probe signal. The final command is clipped to the DAC range, so the probe can briefly take the command above the controller's base cap. Both choices come from the original controller. Either can be tested separately before changing its tuning.

The [matrix comparison](matrix-comparison.csv) links each pair by the experiment name, controller and run IDs. The RMS value uses the first world's scored trace, as in the original matrix. The final ring counts include every world. The [verification inputs](verification-inputs.json) identify the plant, controller source and matrix used for the reruns.

To update the comparison after a matrix run, run `python -m tools.tlc_compare_archive` from the repository root. The CSV includes completed runs only.

The archive stays local. On a fresh checkout, the comparison tool needs the fork’s `docs/tlc/results.json` at `archive/tlc/ca25c5e/docs/tlc/results.json`. The original results link above points to that exact revision.
