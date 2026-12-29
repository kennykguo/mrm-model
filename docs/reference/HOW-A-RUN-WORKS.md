# How a run works

A reference for what the engine does between "run" and "result". For the physics, start with the [learning pages](../README.md#new-here-read-these-in-order).

## 1. The inputs meet

| Input | Says | Written in |
| --- | --- | --- |
| **Device** | What the chip is | A preset file. [Describe a device](../how-to/DESCRIBE-A-DEVICE.md) |
| **Scenario** | What happens to it, and when | The experiment file |
| **Controller** | Who sets the heaters | The experiment file, by name |

The worked example uses this [Device preset](../../mrm/params/presets/swing_pulse_device.yaml). Use a bare name for a shipped device, or a file path for your own.

The engine turns the device file into one set of numbers for each simulated chip, called a **world**.

| Kind of experiment | Worlds |
| --- | --- |
| One run | One nominal chip |
| A sweep | One case for each value you list |
| Monte Carlo | One nominal chip to replay, plus as many randomly drawn chips as you ask for |

Four separate random seeds control the manufacturing errors, the uncertain values, the noise and any randomness in the scenario. Keep the seeds and the code version to repeat a draw. A chip gives the same result alone or in a batch.

## 2. The chip is started

<a id="start-states"></a>

- **Warm start.** The engine solves for the heater codes that put each ring at its operating point, then lets the heat settle. If a ring cannot reach its point, the run report says so.
- **Cold start.** All heaters begin off. Finding each laser becomes part of the run.

A warm ring settles a little away from its exact target, because the heater supply is shared and codes are whole numbers.

## 3. Time moves in steps

One step is 1 µs unless you change it. Time is counted in whole steps, so it never drifts. In each step, in this order:

| | What happens | Code |
| --- | --- | --- |
| 1 | If a controller update is due, finished sensor readings are delivered, the controller runs, and its commands join a queue | [timing](../../mrm/core/timing.py) |
| 2 | The scenario sets the lasers, data and surroundings for this instant | [inputs](../../mrm/sim/tick/inputs.py) |
| 3 | Temperature and voltage give each ring its resonance and loss | [phase](../../mrm/plant/phase.py) |
| 4 | Heater codes whose delay has passed become heater power | [electrical](../../mrm/plant/electrical.py) |
| 5 | Light passes all eight rings in turn while each ring's temperature is solved together with the light it absorbs | [heat step](../../mrm/sim/tick/heat_step.py) |
| 6 | The monitors collect light, and finished readings join a queue for the controller | [sensors](../../mrm/sim/tick/sensors.py) |
| 7 | Signals are recorded and scored | [records](../../mrm/sim/scoring/records.py) |

The controller sees only step 1's readings, after their delays. The recorder also sees the true physical state. That is why a replay can show a temperature the controller never knew.

## 4. Results are saved

The engine scores every step, but records only the signals you ask for, usually averaged over a window. [Read a result](../how-to/READ-A-RESULT.md)

## Running many chips at once

Chips are divided into groups, one group for each thread. Asking for eight threads with one chip still simulates one chip. Large studies are split into batches automatically. [Planner](../../mrm/sim/experiments/case_plan.py)

## Changing the physics code

The engine is compiled, and old compiled code can be reused by mistake after an edit. Clear it, restart Python, then compare the compiled engine with the plain reference version:

```sh
.venv/bin/python tools/clear_numba_cache.py
```

```sh
.venv/bin/python -m pytest -q tests/verification/test_kernel_parity.py
```

### Features not built yet

A photodiode that measures the incoming light is reserved in the device settings, but the simulator rejects a device that enables it. External controllers connect through a Python [bridge](../../mrm/sim/bridge.py), which is slower than a compiled controller.
