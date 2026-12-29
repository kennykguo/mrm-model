# Which tool should I run?

An ordinary experiment starts with `.venv/bin/mrm run`. The helpers here answer narrower questions from the repository root.

| Job | Start here | Result |
| --- | --- | --- |
| Find out whether a particular test ran | [test_results.py](test_results.py) followed by a test name or target ID | Searches saved JUnit reports by outcome or name. Give `--explain` a full pytest identifier to find its source, purpose and rerun command. |
| Limit memory during a simulation or an offline solver job | [memguard.py](memguard.py) followed by `--` and the command | Runs the command and reports its exit code and peak memory use. |
| Measure time spent in a plant tick | [perf_bench.py](perf_bench.py) for repeatable cases, [perf_profile.py](perf_profile.py) for a profile | Timings and diagnostics. Read the command's help before comparing machines or thread counts. |
| Compare controller results | [scorecard_compare.py](scorecard_compare.py) | A comparison using the cases defined in that script. For a custom experiment, use the run's own metrics. |
| Locate the source behind an equation or variable in the browser | [gen_variable_map.py](gen_variable_map.py) and [gen_derivation_sources.py](gen_derivation_sources.py) | Regenerate the indexes consumed by the variable explorer. [variable_labels.py](variable_labels.py) checks the formula syntax and provides plain-text labels. |
| Build a geometry drawing or an equation diagram | [build_eight_ring_system.py](build_eight_ring_system.py) and the `build_*diagram*` or `build_excalidraw_*` scripts | Diagram assets for the documentation. The plant reads its geometry from the preset. |
| Clear a stale local compilation cache | [clear_numba_cache.py](clear_numba_cache.py) | Removes cached compiled code. A later simulation recompiles it. |

To run a test or find its last result, see the [test guide](../tests/README.md). To open a saved simulation in a browser, use the [replay exporter](../webviz/export_run.py).

## Compare heater controllers

| What to check | Command from the repository root | What it saves |
| --- | --- | --- |
| Final lock after a shared 1 dB drop | `.venv/bin/python -m mrm.cli run experiments/reference-aligned-one-db.yaml` | Run report, metrics and optical trace |
| Fade recovery across disturbances | `python -m tools.tlc_fade_compare --corners --repeat` | Paired runs and a report under `runs/tlc-fade-comparison/` |
| The original 151 controller and thermal comparisons | `bash tools/tlc_run_all.sh --out runs/tlc-matrix/results.md` | One directory per run and a table with the run list |

See the [controller comparison](../docs/results/LIGHT-LOSS-RECOVERY.md) for the inputs and results.
