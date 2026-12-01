# Archived code and documents

For a current experiment, start with the [repository map](../docs/README.md). The files below preserve earlier implementations, decisions and checks.

### Earlier guides and audits

| Archived document | Why it was moved | Current reference |
| --- | --- | --- |
| [October G26 validation](validation/g26/report.md) and [calibrated G26 validation](validation/g26_calibrated/report.md) | Preserve the dated predictions, fits, numerical studies, charts and machine-readable results from the older plant. | [Current hardware comparisons and reproduction commands](../docs/VALIDATION.md) |
| [October 10 prediction records](validation/2026-10-10-predictions.json) | These 44 measurement protocols ran at revision `d2328b4`. They preserve the original values and three blocked results. | [Repeat a measurement and find its current result](../docs/VALIDATION.md) |
| [Earlier replay design and data notes](docs/webviz_display_notes.md) | Detailed panel layout, field descriptions and numeric examples for an earlier export. | [Current viewer data and checks](../webviz/curated-reference.md) |
| [Model walkthrough](docs/EXPLAINED.md) | Its examples use an older setup. | [Worked experiment](../docs/guide/experiment/main.pdf) and [evidence guide](../docs/guide/evidence/main.pdf) |
| [Original project brief](docs/research/00_capstone_brief.md) and [coverage checklist](docs/research/00_prior_notes_checklist.md) | These record the research question and initial list of hypotheses. The preset coverage test still checks the list. | [Device inventory](../docs/PARAMETERS.md) and [coverage check](../tests/closure/test_presets.py) |
| [Physics reading log](docs/READABILITY_PASS.md) and [thermal derivations](docs/THERMAL_IMPLEMENTATION_NOTES.md) | These preserve the earlier walkthroughs, equations and test results under their original function names. | [Thermal implementation](../mrm/plant/thermal.py) and [current limitations](../docs/KNOWN_ISSUES.md) |
| [Engine](docs/handoff/engine.md), [scenarios](docs/handoff/scenarios.md) and [experiment planning](docs/handoff/experiments.md) | These are the original integration records, including retired settings and dated timings. | [Worked setup](../experiments/worked/), [experiment guide](../docs/guide/experiment/main.pdf) and [engine reference](../docs/ENGINE.md) |
| [Sensing](docs/handoff/plant_sensing.md), [electrical](docs/handoff/plant_electrical.md) and [thermal](docs/handoff/plant_thermal.md) | These give the wiring instructions and signatures used when those components were first integrated. | [Plant modules](../mrm/plant/) and [model evidence](../docs/guide/evidence/main.pdf) |
| [Parameter inventory](docs/handoff/params_content.md) and [measurement protocols](docs/handoff/replicas.md) | These record the first preset and the October predictions. | [Current parameter sources](../mrm/params/sources.yaml) and [measurement implementations](../mrm/validation/measurements/) |
| [Hardware integration](docs/handoff/hardware.md) | This records the original bench timings and work on replaying controller inputs. | [External controller interface](../mrm/sim/bridge.py) and [hardware checks](../tests/hdl/) |
| [Optical integration note](docs/handoff/plant_optics.md) | Its function signatures and model switches describe the earlier optical implementation. | [Current coupler phase convention](../docs/handoff/plant_optics.md) and [ring optics](../mrm/plant/optics.py) |
| [Parameter integration note](docs/handoff/params_machinery.md) | The implementation now connects the device configuration, solver inputs and plant directly. The note records the original assignments and unresolved choices. | [Parameter format](../docs/PARAMETERS_FORMAT.md) and [evidence guide](../docs/guide/evidence/main.pdf) |
| [October model review](docs/model_review_2026_10.md) | The 51 numbered findings belong to the October hardware comparisons and implementation review. | [Current limitations and checked measurements](../docs/KNOWN_ISSUES.md) |
| [Engine brief](docs/handoff/ENGINE_BRIEF.md) | The integrated engine guide replaced the original brief. | [Engine guide](../docs/ENGINE.md) |
| [October textbook guide (PDF)](docs/guide/mrm_guide.pdf) and [LaTeX source](docs/guide/mrm_guide.tex) | Its worked equations remain available here. Line numbers, API names and run instructions describe the October checkout. | [Current experiment guide](../docs/guide/experiment/main.pdf) and [evidence guide](../docs/guide/evidence/main.pdf) |
| [Name changes](docs/RENAMES.md) | A lookup for names in old runs and commits. | [Current package map](../docs/README.md) |
| [Physics readability inventory](docs/PHYSICS_READABILITY.md) | A dated review of particular functions and line numbers. | [Function documentation rules](../linting/structure/README.md) |
| [Optics style audit](docs/OPTICS_STYLE_AUDIT.md) and [type inventory](docs/OPTICS_TYPES.md) | The audit was resolved. Current shapes, units and types live beside the functions. | [Ring optics](../mrm/plant/optics.py) |
| [Optics consolidation](docs/OPTICS_CONSOLIDATION.md) | Records the retirement of earlier implementations and their comparisons. | [Optical evidence](../docs/guide/evidence/main.pdf) and [optics tests](../tests/verification/test_optics.py) |
| [Integration log](docs/handoff/integrator.md), [report handoff](docs/handoff/report.md) and [final review](docs/handoff/final_review.md) | Preserve the design decisions, test outcomes and unresolved questions from October. | [Run guide](../docs/guide/experiment/main.pdf), [validation report](../docs/VALIDATION.md) and [known issues](../docs/KNOWN_ISSUES.md) |
| [Feedback controllers](docs/handoff/controllers_a.md), [acquisition and supervision](docs/handoff/controllers_b.md), [model-based controllers](docs/handoff/controllers_c.md) and [control interface review](docs/handoff/core_control_api.md) | The original implementation reviews include controller internals, old test counts and comparisons for particular commits. | [Controller interface](../examples/controllers/template_python_controller.py), [engine scorecard](../docs/handoff/controller_scorecard.md) and [test guide](../tests/README.md) |
| [Optical extraction](docs/handoff/extract_modes.md) and [thermal extraction](docs/handoff/extract_thermal.md) | The original solver settings, mesh convergence, failed comparisons and memory studies are preserved here. | [Repeat an optical calculation](../docs/handoff/extract_modes.md) and [check the heat response](../docs/handoff/extract_thermal.md) |
| [Calibration study](docs/handoff/calibration.md) and [target selection](docs/handoff/validation_targets.md) | The fit and target split were made on earlier revisions. | [Fit and preset](../docs/handoff/calibration.md) and [held-out measurements](../docs/handoff/validation_targets.md) |
| [Original timings](docs/handoff/perf.md) | Older layouts and software revisions were used for the benchmark comparisons. | [Estimate or measure a run](../docs/handoff/perf.md) |
| [Waveform study](docs/handoff/waveform.md) and [materials handoff](docs/handoff/materials.md) | These preserve detailed convergence checks, parameter ranges and integration notes. | [Waveform checks](../docs/handoff/waveform.md) and [current material data](../docs/handoff/materials.md) |
| [Learning handoff pointer](docs/handoff/rl.md) | Points to the implementation history of the retired learning environment. | [Learning archive](rl/README.md) |

The [numbered engine reference](docs/engine_reference.md) preserves the older execution options, timing studies and controller comparisons cited by past experiments. The [current engine guide](../docs/ENGINE.md) follows the device, world, time window and score in a saved run.

The [earlier parameter specification](docs/parameter_format_reference.md) retains the detailed YAML grammar, field-by-field runtime tables and original design comparisons. The [device setup guide](../docs/PARAMETERS_FORMAT.md) now follows one physical input into a world, and the [current field list](../docs/parameter-keys.md) is generated from the schema.

### Retired implementations

- [Preset fallback test adapter](testing/preset_fallback.md) previously replaced the production loader during tests. The [current check](../tests/closure/test_presets.py) verifies the value, source and warning produced by the loader itself.
- [heater DAC and PWM](heater-pwm/README.md) - retired driver, switching waveform and historical comparisons.
- [extracted junction](extracted-junction/README.md) - offline 160 nm PN-junction study, voltage tables and calibration comparison.
- [optics](optics/README.md) - retired optical comparisons and approximations.
- [learning](rl/README.md) - optional Gymnasium environments, neural inference, and learning examples.

these files are excluded from the installed mrm package. archived tests are opt-in.
