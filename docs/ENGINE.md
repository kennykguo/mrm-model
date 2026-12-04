# What happens when I run an experiment?

A run follows one device through time. In the worked example, the device has eight rings and the drive on ring 0 disappears from 6 to 8 ms. The engine keeps track of all eight rings because they share an optical bus, heater supply and thermal paths. The experiment sets the duration and score window. Each nominal run saves the same analysis channels. [Worked YAML](../experiments/drive-pulse.yaml) · [Run it and read its replay](../experiments/README.md)

## Which device am I simulating?

The experiment names one device preset. The loader resolves that preset’s physical values and reads any solver tables it needs. Realization turns that description into one set of physical values per world. Use a bare name such as `g26` for a shipped preset. Use a file path for your own device. If a path with an explicit directory is missing, the loader reports the missing file. One world is a complete bank. For a single G26 world the ring index runs from 0 through 7. Ring 7 and world 7 identify different things. [Device preset](../mrm/params/presets/swing_pulse_device.yaml) · [Realization](../mrm/params/realize.py) · [Where the numbers came from](guide/evidence/main.pdf)

| Experiment | What changes | Where the result lives |
| --- | --- | --- |
| Nominal run | One device uses the nominal inputs. | The worked run has one case, `main`, with world 0. |
| Worked sweep | You choose the values. The worked sweep repeats the experiment with splitting set to 0 and 7 GHz. | Each setting gets a case. Compare ring 0 in the two cases. |
| Monte Carlo | You choose distributions and a sample count. Each draw can change shared device assumptions and local fabrication variation. | The nominal bank has the replay. The manifest identifies each batch of sampled banks, and the scores give a row per draw. |

Each sweep point gets its own starting state, duration and recording clock. For a 100 kHz controller, an automatic trace window can cover 10 ticks on a 1 µs clock or 100 ticks on a 0.1 µs clock. Both samples span 10 µs. The case label in the saved file identifies which setup produced the trace. [Case planner](../mrm/sim/experiments/case_plan.py) · [Clock and reset check](../tests/verification/test_experiment_runs.py)

In the Monte Carlo example the same pulse reaches every world. Separate seeds control the uncertain parameters, manufacturing variation, noise and randomized scenario inputs. Keep the seeds and model version to reproduce a draw. The planner can divide a large set into batches. Inside each batch the engine assigns contiguous groups of worlds to worker threads, up to one worker per world. Asking for eight threads with one world still simulates one device. [Sweep](../experiments/walkthrough-pulse-sweep.yaml) · [Monte Carlo](../experiments/drive-pulse-monte-carlo.yaml) · [Batch planner](../mrm/sim/experiments/case_plan.py) · [Thread dispatch](../mrm/sim/kernel.py)

If you give a numeric input a truncated distribution, the two limits are in the input's native units. For example, a monitor dark current with mean 1 nA, standard deviation 0.1 nA and limits 2.0–2.1 nA draws only from that upper tail. Independent numerical integration checks the probability assigned within such narrow tails. A sensitivity study can also prescribe the probability ranks of particular worlds and check which physical values they reproduce. [Draw calculation](../mrm/params/realization/distributions.py) · [Independent probability checks](../tests/verification/test_sensitivity.py)

A world's physics must also survive a change in batch size. In a four-world check, the test preset labels a line spacing of 1.8 THz as measured and supplies a group index of 4. These give a radius of 6.62687 µm. Another device has weaker evidence for the spacing, so the solver keeps its 6.65 µm radius and calculates the spacing instead. Each device now gives the same result alone and in the batch. If several supplied inputs describe the same equation, a preset can give a tolerance for reconciling them. Inspect the selected world's `diagnostics["relation_notes"]` to see which input the solver recalculated. [Reproduction test](../tests/verification/test_params_realize.py) · [World-by-world calculation](../mrm/params/realization/relation_worlds.py)

## How do the device and disturbance meet?

1. **Start the bank.** A warm start selects heater codes and settles the thermal state under the starting conditions. Read the warm-start diagnostics for any ring that could not reach its requested operating point. A cold start includes acquisition in the trajectory. [Starting codes](../mrm/sim/warm_start.py) · [Thermal settling](../mrm/plant/plant.py)
2. **Advance one clock tick.** At a controller edge, measurements that have arrived become an observation. The selected controller can return commands through the template interface. The engine queues them until their configured delays expire. An open-loop run sends no new controller commands. [Controller template](../examples/controllers/template_python_controller.py) · [One world's event order](../mrm/sim/tick/timeline.py)
3. **Apply the inputs.** The scenario supplies the drive, laser, traffic and environment for this instant. The bank advances the electrical and optical state, solves the coupled heating response and samples its sensors. A recorded physical value can be available to the reader before a sensor reports it to the controller. [Scenario and command inputs](../mrm/sim/tick/inputs.py) · [Thermal update](../mrm/sim/tick/heat_step.py) · [Sampling](../mrm/sim/tick/sensors.py)
4. **Record and score.** The engine updates scores for the requested interval and writes the selected channels to trace windows. In the worked run the plant ticks every microsecond. A point from `reloma@100:mean` averages 100 ticks and is labelled with the window's end time. A minimum/maximum envelope retains the extremes, and `last` retains the last sample. [Recording rules](../mrm/sim/scoring/records.py) · [Channels and units](../mrm/sim/scoring/fields.py)

## What do the numbers on the replay mean?

**Relative optical modulation** is the difference between the two transmitted power levels in magnitude, divided by the power entering the ring on its declared line. In the worked case, ring 0's window ending at 7 ms reads zero. At 10.5 ms it reads about 0.24247. The score over 5–12 ms is about 0.17310 because the two milliseconds without modulation are part of that interval. [Trace-to-score walkthrough](guide/experiment/main.pdf)

**Detuning** is the ring resonance wavelength minus the wavelength of its declared laser line. **Lock error** subtracts an operating reference from that detuning. In the worked example a steady pre-run supplies a separate reference for each world and ring. It uses complete recording windows in its final 5 ms. A different experiment can score relative to the line centre, a specified target or the best stable modulation point calculated by the model. Check the reference and the units before comparing results. [How the reference is measured](../mrm/sim/experiments/reference.py) · [Scoring settings](../mrm/sim/scoring/settings.py)

Use the run directory printed by the command. `manifest.json` identifies the worlds and seeds. `trace.h5` stores the selected signals, their time stamps and ring values. `metrics.json` stores the individual scores, and `report.txt` summarizes them. To see your trace, run `.venv/bin/python webviz/export_run.py RUN` and open the HTML file it prints. The export shows the selected case and world, so check those labels before comparing rings. [Replay guide](../webviz/README.md)

## Where do I look when a result surprises me?

| Question | Evidence to inspect |
| --- | --- |
| Was the correct device simulated? | Read the resolved YAML, then the manifest's world choices. The [parameter reference](PARAMETERS.md) gives units and source tags. |
| Did a short excursion occur? | Compare the full scoring interval with the recorded envelope. The final lock state describes the last instant. The [limitations](KNOWN_ISSUES.md) give a measured example from the acquisition test. |
| Does the model agree with hardware? | Find the measurement ID, protocol and tolerance in the [evidence guide](guide/evidence/main.pdf). The [test index](../tests/README.md) explains how to find the latest recorded result for that ID. |
| Where is a state variable calculated? | Follow its units, inputs and source in the [variable map](variables/index.html). |
| How can I verify a change to compiled physics? | Clear local compiled caches with `.venv/bin/python tools/clear_numba_cache.py`, restart Python and run the [compiled-versus-reference checks](../tests/verification/test_kernel_parity.py). A cached caller can retain an earlier version of an imported equation. The first run recompiles. |

### Features not built yet

The reference-tap photodiode is a reserved device setting. The plant rejects a preset that enables it. External controllers can exchange observations and commands through the bridge. An in-kernel external bridge remains a historical proposal. [Device schema](../mrm/params/schema_catalog.py) · [Bridge](../mrm/sim/bridge.py)

The [archived engineering reference](../archive/docs/engine_reference.md) preserves the numbered sections cited in older studies, including controller comparisons, timing measurements and historical integration options.
