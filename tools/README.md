# Tools

Helper scripts for narrower jobs than running an experiment. An ordinary experiment starts with `.venv/bin/mrm run` (see [Experiments](../experiments/README.md)). Run everything here from the repository root.

## Which tool to run

| Job | Start here | Result |
| --- | --- | --- |
| Find out whether a particular test ran | [test_results.py](test_results.py) followed by a test name or measurement ID | Searches saved JUnit reports by outcome or name. Give `--explain` a full pytest identifier to find its source, purpose and rerun command. See the [test guide](../tests/README.md). |
| Limit memory during a simulation or an offline solver job | [memguard.py](memguard.py) followed by `--` and the command | Runs the command and reports its exit code and peak memory use. |
| Measure time spent in a simulation tick | [perf_bench.py](perf_bench.py) for repeatable cases, [perf_profile.py](perf_profile.py) for a profile | Timings and diagnostics. Read the command's help before comparing machines or thread counts. |
| Compare controller results | [scorecard_compare.py](scorecard_compare.py) | A comparison using the cases defined in that script. For a custom experiment, use the run's own metrics. |
| Locate the source behind an equation or variable in the browser | [gen_variable_map.py](gen_variable_map.py) and [gen_derivation_sources.py](gen_derivation_sources.py) | Regenerate the indexes used by the variable explorer. [variable_labels.py](variable_labels.py) checks the formula syntax and provides plain-text labels. |
| Build a geometry drawing or an equation diagram | [build_eight_ring_system.py](build_eight_ring_system.py) and the `build_*diagram*` or `build_excalidraw_*` scripts | Diagram assets for the documentation. The simulator reads its geometry from the device preset, not from these drawings. |
| Clear a stale local compilation cache | [clear_numba_cache.py](clear_numba_cache.py) | Removes cached compiled code. A later simulation recompiles it. |
| Repeat a saved thermal-fade run | [replay_fade.py](replay_fade.py) | A new run and a `comparison.json` of changed scores. See [Experiments](../experiments/README.md#replay-a-saved-thermal-fade-run). |

To open a saved simulation in a browser, use the [replay exporter](../viewer/export_run.py), described in the [viewer guide](../viewer/README.md).

## Compare heater controllers

Scripts named `tlc_*` run and compare the thermal locking controller against the other controllers.

| What to check | Command | What it saves |
| --- | --- | --- |
| Final lock after a shared 1 dB drop in optical power | `.venv/bin/mrm run experiments/reference-aligned-one-db.yaml` | Run report, metrics and optical trace |
| Recovery from a loss of light across disturbances | `.venv/bin/python -m tools.tlc_fade_compare --corners --repeat` | Paired runs and a report under `runs/tlc-fade-comparison/` |
| The original 151 controller and thermal comparisons | `bash tools/tlc_run_all.sh --out runs/tlc-matrix/results.md` | One directory per run and a table with the run list |

See the [light-loss recovery results](../docs/results/LIGHT-LOSS-RECOVERY.md) for the inputs and results.
