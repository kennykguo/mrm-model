# What changes when I select a calibrated device?

The nominal worked experiment extends `g26`. Choosing `g26_calibrated` instead loads a child preset with fitted values and uncertainty choices. Those values came from repeating a set of published measurements in simulation and adjusting selected parameters to account for them. For example the heater group compared the effect of applied heater power with the measured wavelength shift. A measurement used to fit a parameter can show that the fit reproduced its input. To test prediction on another measurement, find the corresponding held-out target. [Device presets](../../mrm/params/presets/) · [Fitting targets](../../mrm/validation/targets/calibration.yaml) · [Held-out targets](../../mrm/validation/targets/validation.yaml)

**Which revision was fitted?** The saved record identifies October 16, 2026 and revision `b92c519-dirty`. Later changes to the optical response and heater relations changed predictions from the same parameter values. Selecting the calibrated preset today combines the saved fit with the current equations. The worked guide identifies the preset for each result. [Saved fit and its stale-input note](../../mrm/calibration/latest_fit.json) · [Current limitations](../KNOWN_ISSUES.md#which-saved-results-still-describe-my-run)

**How do I inspect or repeat the fit?** Open the fit record for the target IDs, fitted quantities, residuals and unresolved alternatives. The fitting code uses the measurement protocols. For a new fit in a separate directory, use the commands below from the repository root. `--no-preset` keeps the result in the selected JSON file. A partial fit carries other groups forward from the existing record and lists their origin in the notes. `--no-before-after` skips the comparison table. [Fit groups](../../mrm/calibration/groups.py) · [CLI options](../../mrm/calibration/cli.py)

```sh
mkdir -p runs/calibration-check
.venv/bin/mrm calibrate --groups heater --out runs/calibration-check/heater.json --no-preset --no-before-after
```

The detailed fit record gives the original measurements, before-and-after tables, parameter ranges and cases where the data could not distinguish competing physical explanations. Section 4.2 covers loaded Q, coupling and extinction. [Full calibration study](../../archive/docs/handoff/calibration.md) · [Tests of the fitting process and fitted device](../../tests/calibration/)
