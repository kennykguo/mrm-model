# Run an experiment and read the result

Start with the nearby-heater experiment. One heater turns on beside a bank of eight rings. The controller reads each ring’s monitor and adjusts its heater. You can follow one ring through the disturbance, then repeat the same setup on eight sampled banks.

| Step | What to look for | Open |
| --- | --- | --- |
| 1. Set up the experiment | Choose the bank, starting condition, timeline, controller and score. The nearby-heater file shows all five together. | [Setup guide](../experiments/README.md) · [Nearby-heater YAML](../experiments/nearby-heater-pi.yaml) |
| 2. Choose how many banks to run | One world is one whole bank. The eight rings interact within it. In the Monte Carlo example, eight sampled banks run the same experiment and a separate nominal bank supplies the replay. | [Monte Carlo YAML](../experiments/nearby-heater-monte-carlo.yaml) · [How the engine runs worlds](ENGINE.md) |
| 3. Read the result | In the viewer, follow the programmed disturbance, monitor reading, heater command and ring response on one clock. Look at the scoring window and rules to see which targets the controller met. | [Viewer guide](../webviz/README.md) · [How to interpret a result](guide/interpreting-results.md) |

For a worked example with numbers, the [drive-pulse walkthrough (PDF)](guide/experiment/main.pdf) follows a two-millisecond loss of modulation through an earlier recording.

## Understand the model

| Question | Where to start |
| --- | --- |
| How do the optical, electrical and thermal paths connect? | [Bank diagrams](diagrams/README.md) · [Architecture](ARCHITECTURE.md) |
| Which values come from measurements, fits, offline solvers or assumptions? | [Model evidence (PDF)](guide/evidence/main.pdf) · [Studies and calibration records](handoff/README.md) |
| Where does the model agree with hardware, and what still needs a measurement? | [Hardware comparisons](VALIDATION.md) · [Known limitations](KNOWN_ISSUES.md) · [Questions for Lightmatter](QUESTIONS_FOR_LIGHTMATTER.md) |
| How do I change a device value or look up a recorded quantity? | [Write a preset](PARAMETERS_FORMAT.md) · [G26 values](PARAMETERS.md) · [Available fields](parameter-keys.md) · [Model variables](VARIABLES.md) |
| What did the thermal-fade controller experiments show? | [Controller results and comparisons](tlc/README.md) |

## Find the implementation

- **Inputs and timing.** The device preset supplies physical properties. The scenario sets what changes over time. The runner advances the bank and schedules controller updates. [Device presets](../mrm/params/presets/) · [Disturbances](../mrm/scenarios/library.py) · [Runner](../mrm/sim/runner.py)
- **Control and scoring.** Select a controller by its registered name. The run saves per-ring scores in `metrics.json` and a summary in `report.txt`. For a Monte Carlo study, the population summary covers the sampled banks. [Controller registry](../mrm/control/registry.py) · [Controller template](../examples/controllers/template_python_controller.py) · [Scoring rules](../mrm/sim/experiments/scoring.py)
- **Checks and development.** Use the test guide to locate a check and its results. Use the contributor guides when editing code, writing explanations or drawing figures. [Tests](../tests/README.md) · [Tools](../tools/README.md) · [Contributor guides](contributing/README.md) · [Change history](CHANGELOG.md)
