# Archived code and documents

For a current experiment, start with the [repository map](../docs/README.md). The files below preserve earlier implementations, decisions and checks.

### Earlier guides and audits

| Archived document | Why it was moved | Current reference |
| --- | --- | --- |
| [Engine brief](docs/handoff/ENGINE_BRIEF.md) | The integrated engine guide replaced the original brief. | [Engine guide](../docs/ENGINE.md) |
| [Name changes](docs/RENAMES.md) | A lookup for names in old runs and commits. | [Current package map](../docs/README.md) |
| [Physics readability inventory](docs/PHYSICS_READABILITY.md) | A dated review of particular functions and line numbers. | [Function documentation rules](../linting/structure/README.md) |
| [Optics style audit](docs/OPTICS_STYLE_AUDIT.md) and [type inventory](docs/OPTICS_TYPES.md) | The audit was resolved. Current shapes, units and types live beside the functions. | [Ring optics](../mrm/plant/optics.py) |
| [Optics consolidation](docs/OPTICS_CONSOLIDATION.md) | Records the retirement of earlier implementations and their comparisons. | [Optical evidence](../docs/guide/evidence/main.pdf) and [optics tests](../tests/verification/test_optics.py) |

### Retired implementations

- [heater DAC and PWM](heater-pwm/README.md) - retired driver, switching waveform and historical comparisons.
- [extracted junction](extracted-junction/README.md) - offline 160 nm PN-junction study, voltage tables and calibration comparison.
- [optics](optics/README.md) - retired optical comparisons and approximations.
- [learning](rl/README.md) - optional Gymnasium environments, neural inference, and learning examples.

these files are excluded from the installed mrm package. archived tests are opt-in.
