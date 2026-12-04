# How an experiment fits together

[Set up an experiment and find disturbances and controllers](../experiments/README.md).

Start with one question. If ring 0 loses its drive swing for two milliseconds, how much of the transmitted modulation comes back? The worked experiment answers it with one device. Two more runs ask how the answer changes when you choose different splitting values or draw eight devices from the preset's uncertainty model. [Follow the experiment (PDF)](guide/experiment/main.pdf) · [Editable guide](guide/experiment/main.tex) · [Experiment files](../experiments/worked/)

### What happens between the YAML file and the replay?

1. **Before the run**, the device preset supplies physical inputs. Some values point to measurements or tables from earlier solver studies. The parameter loader resolves those references and draws the device properties for each world.
2. **During the run**, the scenario supplies the disturbance, such as the loss of drive on ring 0. Each world contains a whole bank. Its rings share light and heat, so the engine advances those rings together. Different worlds can run on different threads. Selecting multiple threads alone still gives one device when the experiment requests one world.
3. **After the run**, the viewer reads a saved signal for the chosen case, world and ring. In the pulse example, ring 0 has recovered by 10.5 ms. Its 5–12 ms score still includes the two milliseconds with no modulation. The trace and the score answer different parts of the same question.

### Where do I make a change?

| I want to change or inspect… | What happens there | Where to go |
| --- | --- | --- |
| The device | A child preset inherits G26. Each physical input has a value, unit and source. The parameter loader resolves the inputs. Realization turns the selections and seeds into arrays for the simulated devices. | [Worked device](../experiments/worked/device.yaml) · [Shipped presets](../mrm/params/presets/) · [Device draw](../mrm/params/realize.py) · [Physical arrays and units](../mrm/params/realization/properties.py) |
| The disturbance | A scenario describes signals over time. The worked pulse changes one ring's drive swing. Builders can also specify changes in temperature, laser power and traffic. | [Worked scenario settings](../experiments/worked/pulse.yaml) · [Custom ramp](../experiments/worked/recovery_ramp.py) · [Pulse and traffic builders](../mrm/scenarios/disturbances/traffic.py) · [All named disturbances](../mrm/scenarios/library.py) |
| Which worlds run | An experiment joins a device, a scenario and an optional controller. The planner turns a sweep grid into cases or a Monte Carlo sample count into batches. | [Sweep](../experiments/worked/pulse_sweep.yaml) · [Monte Carlo](../experiments/worked/pulse_mc.yaml) · [Case planner](../mrm/sim/experiments/case_plan.py) |
| How the bank advances | The runner initializes one plant per batch. The compiled kernel advances the physical state, observes the sensors and applies actions at the scheduled times. The core modules define channel shapes, timing and random streams. | [Run inputs and seeds](../mrm/sim/run_inputs.py) · [Warm start](../mrm/sim/warm_start.py) · [Runner](../mrm/sim/runner.py) · [Kernel](../mrm/sim/kernel.py) · [Core](../mrm/core/) |
| Which controller sees the readings | A controller gets observations and returns commands through the interface you already know. Select it in the experiment. Open loop leaves the plant without feedback. | [Controller template](../examples/controllers/template_python_controller.py) · [Available controllers](../mrm/control/registry.py) |
| Where a time series or score comes from | The recorder reduces each chosen signal over windows. The metrics accumulator scores the run from its scoring start. The writer stores both alongside the input record. | [Recorder and metrics](../mrm/sim/metrics.py) · [Acceptance rules](../mrm/sim/experiments/scoring.py) · [Across rings and worlds](../mrm/sim/experiments/population.py) · [Trace writer](../mrm/sim/records/trace.py) |
| What the replay shows | A portable HTML replay reads one saved case and world. The curated demonstration separately computes spectra, geometry and thermal maps. | [Export a saved run](../webviz/README.md#open-your-own-result) · [Curated viewer and its data](../webviz/README.md) |

### How do I read a Monte Carlo score?

For the bank lock time, each world reports the start of the last interval in which every ring stayed locked through the end, measured in seconds from scoring start. A world that ends with an unlocked ring contributes infinity, even if that ring locked earlier. In the eight-world worked pulse, five devices ended with every ring locked. Their mean was 3.7954 ms. The other three devices ended with an unlocked ring, giving an infinite overall mean. In `metrics.json`, look for `summary.quantiles.time_to_lock_s`. Its `n`, `nan` and `n_finite` give the total worlds, missing measurements and finite readings. The percentiles come from the ordered observations, including infinite results. The last two lines beneath the distribution in `report.txt` give the number of devices that ended locked and their mean time. [World summaries](../mrm/sim/experiments/population.py) · [Worked Monte Carlo](../experiments/worked/pulse_mc.yaml)

A comparison experiment can also include a **named corner** such as a deliberately slow thermal response. The comparison report counts the chosen corners and randomly drawn devices separately. Its ranking section gives each condition one vote when asking whether controllers keep their nominal order. The population percentiles use only the sampled devices. [Comparison](../mrm/sim/experiments/comparison.py) · [Example experiment](../experiments/examples/compare_locks.yaml)

### Why should I trust a number?

| My question | Input → output and who uses it |
| --- | --- |
| Was this value measured, fitted, computed or assumed? | The preset points to its source and generation. Optical extraction turns assumed geometry into saved mode and coupler tables that the preset reads. Meep's isolated-ring study and the thermal FEM bank check provide independent comparisons. [Evidence guide (PDF)](guide/evidence/main.pdf) · [Editable source](guide/evidence/main.tex) · [Saved solver data](../mrm/data/extracted/) |
| Did a fit use this measurement? | Calibration runs replicas of measurements and fits selected parameters using calibration targets. Held-out measurements have separate IDs and tolerances. Reports record when their results were computed. [Calibration](../mrm/calibration/) · [Target register](../mrm/validation/targets/README.md) · [Measurements by protocol](../mrm/validation/measurements/) · [Validation report](VALIDATION.md) |
| Could an assumption explain this result? | Check the actual world choices and the preset source first. The issue list describes missing measurements, conditions under which the model misses and the result you should interpret cautiously. [Known limitations](KNOWN_ISSUES.md) · [Open hardware questions](QUESTIONS_FOR_LIGHTMATTER.md) |
| Which test or independent calculation checks it? | Tests cover physical identities, compiled-versus-reference behavior, previous simulations and measurement protocols. The optional local `spice/` study supplies a separate circuit representation. Mesh and CAD assets describe assumed geometry used in solver studies and visual inspection. [Test guide](../tests/README.md) · [Mesh and CAD](../thermal-bank-mesh/) |

### What if the experiment specifies temperature instead of heater power?

In A1, the published curve describes the disturbance at one ring. The plant needs the watts delivered by a nearby heater. Before the run, the scenario fitter takes that world's heat path to the ring and finds a nonnegative power waveform that comes closest to the curve. Its record keeps both the power and the remaining error. A heater can add power quickly, but turning it off still leaves the ring to cool at its own rate. Read the fit error before treating the requested temperature as achieved. The published A1 temperature trace was fitted with a rectified sine. Choosing a triangle keeps the requested swing and period but supplies a different target. The scenario description and its source record identify which one you ran. [A1 target](../mrm/scenarios/disturbances/heaters.py) · [Fit and residuals](../mrm/scenarios/heater_fit/fit.py) · [Independent checks](../tests/verification/test_heater_target.py)

### Where do the other folders enter?

- **To run something**, start with [worked setups](../experiments/worked/), [other example experiments](../experiments/examples/) or [acceptance experiments](../experiments/acceptance/). The [command dispatcher](../mrm/cli.py) routes each command to its implementation. The [examples folder](../examples/) contains controller templates and a notebook.
- **To inspect or reproduce a result**, start with the directory printed by the run. Read `report.txt` for the outcome, `manifest.json` for the case and world, and `trace.h5` for the signal. Run `.venv/bin/mrm rerun <run-directory>` to repeat the saved setup. The comparison reports which recorded quantities differ, including a one-count change in an integer counter. [Repeat check](../mrm/sim/records/comparison.py) · [Tools](../tools/README.md)
- **To change package code**, use the [three-stage lint instructions](../linting/README.md). The [archive index](../archive/README.md) identifies retired work. The [engine guide](ENGINE.md) follows one tick from inputs to recording. The [architecture reference](ARCHITECTURE.md) links those calculations to the sources of their physical inputs. The [optical field equations](../mrm/plant/optical/fields.py) and [single-ring heating solver](../mrm/plant/selfheat.py) provide the implementation.
- **To follow a result back to a study**, use the [technical references by question](handoff/README.md). They identify which study supplied an input, what was tested and where the original conditions are recorded.

### Where does the model get a material property?

For the worked device, the silicon index determines part of the optical path. The model takes its change with temperature from Li's measurements and fixes its absolute level to Frey's vacuum measurements at 295 K. At 1310 nm and 300 K this gives about 3.5057. Li alone gives about 3.5016. The optical extraction study records the difference as a source comparison. Run `.venv/bin/mrm params table g26` to see the source, units and supported range for this and other properties. [Material reference](PARAMETERS.md) · [Original measurements and comparisons](research/02_materials.md) · [Checks against the published tables](../tests/verification/test_materials.py)

### What if my preset gives two answers for one quantity?

A radius, a group index and a spacing between resonances describe the same round-trip time. Supply two and the simulator calculates the third. If you supply all three, they must agree unless you give that relation a measurement tolerance. Within that tolerance the source labels decide which number yields. For example, if your measured resonance spacing implies a different group index from a rough estimate, the solved device uses the index implied by the measurement. Run `.venv/bin/python -m mrm.cli params explain <your-device.yaml> ring.optics.n_g` to see the value and the measurements behind it. [Worked consistency checks](../tests/closure/test_relations.py)

### What does the optical heating warning mean?

When you run `mrm params table`, the nominal checks give you calculations to compare with a run. For example, the optical heating estimate treats the assigned laser line and one isolated resonance. A value above the bistability threshold means multiple steady temperatures are possible at some detunings. Read the ring temperature in the trace to see which state your experiment reached. [Heating estimate and its inputs](../mrm/params/inspection/heating.py)
