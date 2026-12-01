# Was a measurement used to fit the model?

Find its ID in the [target register](../../mrm/validation/targets/README.md). Each entry gives the device population, measurement conditions, units, source and tolerance. The register also explains which measurements share a device or use the same underlying evidence.

| Where the ID appears | What it means for your experiment |
| --- | --- |
| [Calibration targets](../../mrm/validation/targets/calibration.yaml) | A parameter fit can use these values. Check the fit record for the particular group and revision. |
| [Held-out targets](../../mrm/validation/targets/validation.yaml) | The target was reserved for a prediction check. Compare the simulated measurement under its declared conditions with the published value and tolerance. |
| [Bounds](../../mrm/validation/targets/bounds.yaml) | The check asks whether a quantity stays on the allowed side of a limit. |
| [Excluded measurements](../../mrm/validation/targets/excluded.yaml) | The record explains why the evidence could not support the comparison. |

For a concrete example, read the `VAL-4c` row in the [hardware comparison](../VALIDATION.md). Then open its [measurement implementation](../../mrm/validation/measurements/) or run `.venv/bin/python tools/test_results.py VAL-4c` to find recorded checks by ID. The [original split and subsequent corrections](../../archive/docs/handoff/validation_targets.md) preserve why measurements were assigned to each group.
