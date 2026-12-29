# Documentation

This project simulates a chip that puts data onto light. Eight tiny silicon rings sit beside one waveguide, and each ring switches one laser colour on and off. The rings only work while their temperature is held to a small fraction of a degree, so most of the project is about heat and about the controller that manages it.

## New here? Read these in order

You need basic optics: what a waveguide is, and what interference is. Each page takes a few minutes and builds on the one before.

| Page | The question it answers |
| --- | --- |
| [1. The device](learn/1-THE-DEVICE.md) | What is being simulated, and why is it hard to operate? |
| [2. Light in a ring](learn/2-LIGHT-IN-A-RING.md) | How does a ring block one colour and pass the others? |
| [3. Heat](learn/3-HEAT.md) | Why does a warm ring change colour, and how can light heat its own ring? |
| [4. Voltages and sensors](learn/4-VOLTAGES-AND-SENSORS.md) | How does data get in, and what can the controller actually measure? |
| [5. Keeping a ring locked](learn/5-KEEPING-A-RING-LOCKED.md) | How does feedback hold the ring in place, and how does it fail? |
| [6. A worked experiment](learn/6-A-WORKED-EXPERIMENT.md) | What does a real run look like, number by number? |

Met a word or a code you don't know? Look in the [glossary](GLOSSARY.md).

## Want to do something?

| Task | Page |
| --- | --- |
| Write and run an experiment | [Experiment guide](../experiments/README.md) |
| Understand the numbers in a result | [Read a result](how-to/READ-A-RESULT.md) |
| Change a property of the device | [Describe a device](how-to/DESCRIBE-A-DEVICE.md) |
| Find out where a number came from | [Trace a number](how-to/TRACE-A-NUMBER.md) |
| Fit the model to measurements again | [Refit a device](how-to/REFIT-A-DEVICE.md) |
| Repeat an optical or thermal field calculation | [Rerun a solver study](how-to/RERUN-A-SOLVER-STUDY.md) |
| Estimate how long a run takes | [Estimate run time](how-to/ESTIMATE-RUN-TIME.md) |

## Want to know how good it is?

| Question | Page |
| --- | --- |
| Does the model match real hardware? | [Comparison with hardware](results/HARDWARE-COMPARISON.md). One of eight reserved measurements matched. |
| What should I not trust? | [Known limitations](results/KNOWN-LIMITATIONS.md) |
| Which controller works best? | [Controller comparison](results/CONTROLLER-COMPARISON.md) |
| Can a controller recover when the light dims? | [Recovery after a loss of light](results/LIGHT-LOSS-RECOVERY.md) |

## Looking something up?

These are reference pages. Search them; don't read them through.

| Reference | Contents |
| --- | --- |
| [Architecture](reference/ARCHITECTURE.md) | Units, time scales, file formats and accuracy rules |
| [How a run works](reference/HOW-A-RUN-WORKS.md) | What the simulation engine does at each step |
| [Parameter values](reference/PARAMETER-VALUES.md) | Every value of the default device, with its source |
| [Parameter keys](reference/PARAMETER-KEYS.md) | Every setting a file may contain |
| [Variables](reference/VARIABLES.md) | Every quantity in the running model, and an [interactive map](reference/variables/README.md) |
| [Change log](reference/CHANGELOG.md) | Decisions and numerical changes, newest first |
| [Research notes](research/README.md) | The literature review behind the parameters |

Changing the code or these pages? See [contributing](contributing/README.md). The equations behind each source folder are in that folder's own README, starting from [mrm/](../mrm/README.md).
