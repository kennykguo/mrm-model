# Finding a simulator check

Start with the question you want the result to answer. A golden file captures a previous simulation. A validation target records a measurement and its acceptance tolerance. Both can expose a change, but only the latter compares the model with hardware.

| Question | Implementation or experiment | Where to look |
| --- | --- | --- |
| Does the compiled tick give the same answer as the Python calculation? | [Compiled kernel](../mrm/sim/kernel.py) and [reference engine](../mrm/sim/kernel_ref.py) | [Kernel parity checks](verification/test_kernel_parity.py) |
| Do steady-state ring fields conserve energy? | [Ring optics](../mrm/plant/optics.py) | [Exact fields, independent scattering solver and energy tests](verification/test_optics.py) |
| Do sampled device parameters satisfy their physical relations? | [Parameter relations](../mrm/params/relations.py) | [Closure tests](closure/test_relations.py) |
| Does nearby heating disturb the lock? | [A1 experiment](../experiments/examples/a1_pi_lock.yaml) | Run overview in the [replay viewer](../webviz/README.md). For changes relative to the original device, see the [golden cases](golden/README.md). |
| Does the model reproduce a published measurement? | [Target definitions](../mrm/validation/targets/) and [measurement protocols](../mrm/validation/replicas.py) | Search for the target ID, such as `VAL-4c`, in the [validation report](../docs/VALIDATION.md). |
| Does the replay show what the simulation recorded? | [Data generator](../webviz/generate.py) | [Independent replay checks](../webviz/check_data.py) and `webviz/site/data/checks.json` |

## Save a searchable result

Start with the module description when present. Read the individual test and its assertions for the conditions, expected value and tolerance. For example, `test_val8_efficiency[VAL-8c]` checks whether the simulated heater shift per milliwatt agrees with an external measurement. Find its target and tolerance in `mrm/data/extracted/thermal_val8_imec.json`. A failing comparison is evidence about this model under these conditions.

From the repository root, give the result directory the name of the change or experiment. A pytest identifier includes the source file, function and parameterized case. The XML keeps these identifiers, failure messages and timing together.

```sh
mkdir -p runs/checks/optics-review
.venv/bin/python -m pytest tests/verification/test_optics.py -q \
  --junitxml=runs/checks/optics-review/optics.xml
.venv/bin/python -m pytest tests/verification/test_optics.py::test_energy_balance_exact_all_ports -q
```

A simulation prints its output directory when it finishes. Open `report.txt` for the results, then `manifest.json` for code and input provenance. The resolved YAML records the configuration used. Experimental run reports and pytest results answer different questions and have independent identifiers.

Search saved results across runs with a test name, module or target ID. Each match shows the suite timestamp, outcome, pytest identifier and original report. Pass the identifier in quotes to pytest to repeat the test. Pytest records expected failures as skipped in its JUnit output. The original XML contains the reason.

```sh
.venv/bin/python tools/test_results.py VAL-8c
.venv/bin/python tools/test_results.py --status failure --under runs/checks
```
