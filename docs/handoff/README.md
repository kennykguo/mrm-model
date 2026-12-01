# When you need the underlying study

Start with the [evidence guide](../guide/evidence/main.pdf) for the quantities used by a normal run. Use the records below when you need a measurement condition, a solver setting or the reason an input carries uncertainty. Each study page links to its saved evidence and to the original calculation record.

| Question about my result | Where to check |
| --- | --- |
| Which published measurement supplied a device input? | Find the source key in the [preset](../../mrm/params/presets/g26.yaml) and look it up in the [source register](../../mrm/params/sources.yaml). The [public measurement review](../research/01_lightmatter_public.md) records the device generation, measurement conditions and limits of the inference. |
| Which geometry or material property was assumed in the optical calculation? | The [material data](../../mrm/data/materials.json) supply coefficients. The [mode and coupler study](extract_modes.md) records how to repeat a field calculation and inspect its source record. |
| Where did the heat-response curves come from? | The [thermal extraction record](extract_thermal.md) gives the geometry, boundary conditions and bank comparison for the finite-element study. The [thermal evidence guide](../guide/evidence/main.pdf) explains why G26 uses the measurement-anchored response. The [earlier thermal derivations](../../archive/docs/THERMAL_IMPLEMENTATION_NOTES.md) give the equations behind that choice. |
| Did calibration use the same measurement I am comparing against? | The [target register](../../mrm/validation/targets/README.md) distinguishes measurements used in fitting from held-out comparisons. The [fit record](calibration.md) identifies groups, outcomes and stale inputs. The [protocols](../../mrm/validation/measurements/) implement the simulated measurements. The [original measurement notes](../../archive/docs/handoff/replicas.md) record choices such as input power and sweep direction. |
| Which run produced a quoted controller or timing number? | The [controller scorecard](controller_scorecard.md) records the device, scenario and score for each listed run. The [speed measurements](perf.md) document the machine and workloads behind the CLI's time estimate. A new experiment can have a different duration and cost. |

Historical implementation reviews and integration logs are in the [archive](../../archive/README.md). For commands to run your own experiment, start with the [worked pulse](../guide/experiment/main.pdf).

To look up a [material coefficient](materials.md), start with the input table. To [check a waveform result](waveform.md), choose the numerical or measurement comparison that addresses your question. The [target guide](validation_targets.md) explains how to tell which measurements were available to the fit.
