# Finding a simulator check

Start with the question you want the result to answer. A golden file captures a previous simulation. A validation target records a measurement and its acceptance tolerance. Both can expose a change, but only the latter compares the model with hardware.

| Question | Implementation or experiment | Where to look |
| --- | --- | --- |
| What if two measurements imply different ring parameters? | [Device equations and their order](../mrm/params/device_relations/registry.py) | [Independent geometry, heating, linewidth and clock checks](closure/test_relations.py). Search the test results for `test_printed_heat_fraction` to find the case with measured linewidth and a weaker loss estimate. |
| Does my scenario change the intended ring or laser line at the time I requested? | [Worked pulse](../experiments/walkthrough-pulse.yaml) and [named disturbance builders](../mrm/scenarios/disturbances/) | [Authoring checks](verification/test_scenario_authoring.py) · [Dotted override through the plant clock](verification/test_scenarios.py) |
| How does a target at the ring become heater power? | [Measured trajectories and power fit](../mrm/scenarios/heater_fit/) | [Heater fit, sample times and independent checks](verification/test_heater_target.py) |
| Does the compiled tick give the same answer as the Python calculation? | [Compiled kernel](../mrm/sim/kernel.py) and [reference engine](../mrm/sim/kernel_ref.py) | [Kernel parity checks](verification/test_kernel_parity.py) |
| Do steady-state ring fields conserve energy? | [Ring optics](../mrm/plant/optics.py) | [Exact fields, independent scattering solver and energy tests](verification/test_optics.py) |
| Do sampled device parameters satisfy their physical relations? | [Parameter relations](../mrm/params/relations.py) | [Closure tests](closure/test_relations.py) |
| Does nearby heating disturb the lock? | [nearby heater cycle experiment](../experiments/study-nearby-heater-cycle-pi-lock.yaml) | Run overview in the [replay viewer](../webviz/README.md). For changes relative to the original device, see the [golden cases](golden/README.md). |
| Did my calibration report actually use my fitted device? | [Comparison of fitted and original devices](../mrm/calibration/report.py) | [Two records with different resonance offsets](calibration/test_calibrated_preset.py). Search for `test_calibration_report_uses_the_device_in_the_selected_fit`. Include `-m calibration` when rerunning it. |
| Can a missing measurement look like a perfect fit? | [Calibration residuals](../mrm/calibration/likelihood.py) | [Fit checks](calibration/test_fit_machinery.py). Search for `test_missing_interval_prediction_cannot_fit_or_pass` or `test_missing_curve_points_keep_the_measured_covariance`. |
| Does the model reproduce a published measurement? | [Target definitions](../mrm/validation/targets/) and [measurement protocols](../mrm/validation/replicas.py) | Search for the target ID, such as `VAL-4c`, in the [validation report](../docs/results/HARDWARE-COMPARISON.md). |
| Did all simulated devices meet the requirement? | [Rule evaluation](../mrm/sim/experiments/scoring.py) and [per-world scores](../mrm/sim/experiments/population.py) | [Acceptance, missing data and sampled lock times](verification/test_experiment.py). Search results for `test_population_distinguishes` to see the case where only one device locks. |
| Did the run observe a bit error measurement window? | [Per-tick counters](../mrm/sim/scoring/accumulate.py) and [independent calculation from a full trace](../mrm/sim/scoring/full_trace.py) | [Scoring checks](verification/test_metrics.py). Search for `test_no_traffic_and_incomplete_windows` or `test_a4_ber_requires_a_window` for the soak acceptance rule. |
| Does a grid point run on the clock its setup requested? | [Case checks](../mrm/sim/experiments/preflight.py) and [dry-run estimate](../mrm/sim/experiment.py) | [Clock and compression checks](verification/test_experiment.py). Search for `test_dry_run_uses_each_grid_points_plant_clock` or `test_a_sweep_cannot_accelerate_one_point`. |
| Can the worst monitor current fall outside the last plotted window? | [Reference and monitor scores](../mrm/sim/experiments/reference.py) | [Last-tick laser shutoff](verification/test_experiment_runs.py). Search for `test_monitor_scores_include_the_last_partial_trace_window` to compare the score with a one-tick trace. |
| Does my offline replay show the recorded world and ring? | [Replay exporter](../webviz/export_run.py) | [HDF5 slice and mixed-run checks](verification/test_saved_replay.py) |
| Does the curated viewer agree with a fresh run? | [Curated data generator](../webviz/generate.py) | [Independent checks](../webviz/check_data.py) and `webviz/site/data/checks.json` |

## Save a searchable result

Start with the module description when present. Read the individual test and its assertions for the conditions, expected value and tolerance. For example, `test_val8_efficiency[VAL-8c]` checks whether the simulated heater shift per milliwatt agrees with an external measurement. Find its target and tolerance in `mrm/data/extracted/thermal_val8_imec.json`. A failing comparison is evidence about this model under these conditions.

From the repository root, give the result directory the name of the change or experiment. A pytest identifier includes the source file, function and parameterized case. The XML keeps these identifiers, failure messages and timing together.

```sh
mkdir -p runs/verification-reports-and-replays/optics-review
.venv/bin/python -m pytest tests/verification/test_optics.py -q \
  --junitxml=runs/verification-reports-and-replays/optics-review/optics.xml
.venv/bin/python -m pytest tests/verification/test_optics.py::test_energy_balance_exact_all_ports -q
```

A simulation prints its output directory when it finishes. Open `report.txt` for the results, then `manifest.json` for code and input provenance. The resolved YAML records the configuration used. Experimental run reports and pytest results answer different questions and have independent identifiers.

Search by test name, module or target ID. Each match gives the suite start time, outcome, pytest identifier and XML file. Failures and skips also show the reason pytest recorded. An `xfail` is a check that ran and failed as expected. Use `--latest` to see the most recent recorded result for each case. Filtering by failure then shows which checks still failed on their latest run.

```sh
.venv/bin/python tools/test_results.py VAL-8c --latest
.venv/bin/python tools/test_results.py --latest --status failure --under runs/verification-reports-and-replays
```

## Why was a particular check written?

Copy its full pytest identifier from a saved result. This prints its source line, its stated purpose when available, and the command that repeats that particular case.

```sh
.venv/bin/python tools/test_results.py --explain \
  'tests/validation/test_thermal_replication.py::test_val8_efficiency[VAL-8c]'
```

The measurement ID in brackets selects the device condition. Open the printed line to see the prediction, the target and the acceptance test. If you want a test that has never run in this checkout, search the collected cases first. For example, `.venv/bin/python -m pytest --collect-only -q tests -k val8` lists the matching identifiers.

| Directory | Question it answers |
| --- | --- |
| [verification](verification/) | Does a specific calculation, software interface, scenario or recorder work as designed? Look for a file named after the part you are changing. |
| [closure](closure/) | Can the preset values, units and source relationships all hold at the same time? |
| [validation](validation/) | Does the prediction fall within the tolerance of a held-out target? Look for the measurement ID. |
| [calibration](calibration/) | Did the fit use its allowed data and produce a consistent saved preset? |
| [golden](golden/) and [hdl](hdl/) | Does the simulation still reproduce a saved result, and does the hardware-language controller replay the saved commands? |
| [perf](perf/) | How long does this workload take on the machine used for the run? |
| [data](data/) | Which small inputs do the software tests run against? |

## Thermal locking controller

The tests in [tlc](tlc) check how the controller reads monitors, sets heaters and uses only released device information. The [1 dB recovery check](tlc/test_aligned_fade_experiment.py) runs the public experiment and checks the final lock and wavelength on every ring. Two source-comparison tests also use the original four-ring simulation. Set `ECE496_PATH` to a checkout of [the source at ae9556b](https://github.com/msilve160/ECE496_project/tree/ae9556b80fbc08bf1bd207d6b6dee69eabeeb0a4) to include them.
