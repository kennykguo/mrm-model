# Documentation

This project simulates a chip that puts data onto light. Eight tiny silicon rings sit beside one waveguide, and each ring switches one laser colour on and off. The rings only work while their temperature is held to a small fraction of a degree, so most of the project is about heat and about the controller that manages it.

To install and run a first experiment, see the [project README](../README.md).

<a id="new-here-read-these-in-order"></a>

## Learn the model

Six short pages, each building on the one before. You need basic optics: what a waveguide is, and what interference is.

| Page | What it explains |
| --- | --- |
| [1. The device](learn/1-THE-DEVICE.md) | What is simulated, and why it is hard to operate |
| [2. Light in a ring](learn/2-LIGHT-IN-A-RING.md) | How a ring blocks one colour and passes the others |
| [3. Heat](learn/3-HEAT.md) | Why a warm ring changes colour, and how light heats its own ring |
| [4. Voltages and sensors](learn/4-VOLTAGES-AND-SENSORS.md) | How data gets in, and what the controller can measure |
| [5. Keeping a ring locked](learn/5-KEEPING-A-RING-LOCKED.md) | How feedback holds the ring in place, and how it fails |
| [6. A worked experiment](learn/6-A-WORKED-EXPERIMENT.md) | A real run, number by number |

Unknown words and short codes are in the [glossary](GLOSSARY.md).

## How-to guides

| Task | Page |
| --- | --- |
| Write and run an experiment | [Experiment guide](../experiments/README.md) |
| Understand the numbers in a result | [Read a result](how-to/READ-A-RESULT.md) |
| Change a property of the device | [Describe a device](how-to/DESCRIBE-A-DEVICE.md) |
| Find out where a number came from | [Trace a number](how-to/TRACE-A-NUMBER.md) |
| Fit the model to measurements again | [Refit a device](how-to/REFIT-A-DEVICE.md) |
| Repeat an optical or thermal field calculation | [Rerun a solver study](how-to/RERUN-A-SOLVER-STUDY.md) |
| Estimate how long a run takes | [Estimate run time](how-to/ESTIMATE-RUN-TIME.md) |

## Results

| Question | Page |
| --- | --- |
| Does the model match real hardware? | [Comparison with hardware](results/HARDWARE-COMPARISON.md). One of eight reserved measurements matched. |
| What should I not trust? | [Known limitations](results/KNOWN-LIMITATIONS.md) |
| Which controller works best? | [Controller comparison](results/CONTROLLER-COMPARISON.md) |
| Can a controller recover when the light dims? | [Recovery after a loss of light](results/LIGHT-LOSS-RECOVERY.md) |

## Reference

Pages to search, not to read through.

| Reference | Contents |
| --- | --- |
| [Architecture](reference/ARCHITECTURE.md) | Units, time scales, file formats and accuracy rules |
| [How a run works](reference/HOW-A-RUN-WORKS.md) | What the simulation engine does at each step |
| [Parameter values](reference/PARAMETER-VALUES.md) | Every value of the default device, with its source |
| [Parameter keys](reference/PARAMETER-KEYS.md) | Every setting a file may contain |
| [Variables](reference/VARIABLES.md) | Every quantity in the running model, and an [interactive map](reference/variables/README.md) |
| [Change log](reference/CHANGELOG.md) | Decisions and numerical changes, newest first |
| [Research notes](research/README.md) | The literature review behind the parameters |

The equations behind each source folder are in that folder's own README, starting from [mrm/](../mrm/README.md).

## Contributing

See the [contributing guide](contributing/README.md) before changing the code or these pages.
