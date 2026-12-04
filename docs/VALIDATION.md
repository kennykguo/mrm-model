# How well does the simulation match a device?

In the worked pulse experiment, the model predicts how much the light changes when the drive voltage drops. To judge that prediction, look for a hardware measurement of the same quantity under comparable conditions. **VAL-4c** measures the spread in relative optical modulation amplitude on G26. The published spread is 0.9 dB. The nominal device predicts 3.233 dB. A pulse can replay exactly while the plant still overstates how much the modulation varies. [Worked pulse](guide/experiment/main.pdf) · [VAL-4c and its measurement conditions](../mrm/validation/targets/validation.yaml)

## Which measurements matched?

These eight targets were reserved before calibration. On December 1, 2026, the measurement protocols ran from a clean checkout of `1b01489`, using the preset for each measured generation. One result fell within its target's tolerance. The tolerances below are the allowed simulation errors. Each target also records the uncertainty of the measured value. [Target register](../mrm/validation/targets/README.md) · [Measurement implementations](../mrm/validation/measurements/)

| Target and measurement | Device | Measured | Predicted | Allowed error | Result |
| --- | --- | ---: | ---: | ---: | --- |
| VAL-2a, optical notch depth at 1.4 V heater drive | G25 | 18.0 dB | 36.96 dB | 1.5 dB | Too deep |
| VAL-2b, notch depth at 1.5 V | G25 | 16.9 dB | 33.41 dB | 1.5 dB | Too deep |
| VAL-3a, electro-optic bandwidth at 2 V reverse bias | G25 | 35.4 GHz | 45.57 GHz | 3 GHz | Too high |
| VAL-3b, ratio of bandwidth at 2 V to bandwidth at 1 V | G25 | 1.09 | 1.038 | 0.06 | Within tolerance |
| VAL-4a, bias where modulation reaches −3 dB at 0 °C | G26 | 3.15 V | No crossing | 0.3 V | Miss |
| VAL-4b, same crossing at 105 °C | G26 | 3.40 V | No crossing | 0.3 V | Miss |
| VAL-4c, spread in stabilized modulation | G26 | 0.9 dB | 3.233 dB | 0.3 dB | Too wide |
| VAL-5, wider side of the open-loop temperature response | G26 | Cold side | Hot side | Correct side and offsets within 2 K | Miss |

### What do the misses mean for my experiment?

**Depth of a G25 notch.** At 1.4 V, the measured minimum transmits 1.58% of the light transmitted off resonance. The model gives 0.020%. These fractions follow directly from the 18.0 and 36.96 dB depths. The measurement record leaves the ring topology uncertain. Removing the drop port in the replica still predicts a 33.07 dB notch. The optical power used in the measurement is also unknown. A simulated minimum this deep gives an optimistic estimate of how much light the ring can reject. [Spectrum measurement](../mrm/validation/measurements/spectrum.py)

**G25 bandwidth.** At 2 V the replica uses a 50 Ω source, a 100 Ω junction series resistance and 8.36 fF of junction capacitance. Those values put the electrical pole at 127 GHz, using 1/(2πRC). The combined optical and electrical response reaches −3 dB at 45.57 GHz. Removing the source resistance raises that prediction to 47.66 GHz, farther from the measured 35.4 GHz. The model captures the relative change with bias within the stated tolerance. Its absolute bandwidth remains too high for this bench. [Bandwidth measurement](../mrm/validation/measurements/electro_optic.py)

**G26 modulation over temperature.** The replica searches for the largest modulation that a stable, attainable heater setting can produce at each bias and ambient temperature. It finds such settings at both 0 and 105 °C. Even its best level over the bias sweep is about −5.99 dB, below the measured −3 dB contour. Switching to a half-peak monitor setpoint still gives a 3.162 dB spread for VAL-4c, versus the measured 0.9 dB. These results limit predictions of modulation margin from either a bias sweep or a controller replay. [Modulation map](../mrm/validation/measurements/modulation.py)

**G26 with the heater held fixed.** The published heater code is unknown. For VAL-5 the replica fits one continuous heater drive so that modulation peaks at 69.6 °C. At −16 dB the measured curve extends 7.6 K below that peak and 4.9 K above it. The model gives 2.94 K below and 10.66 K above. Reversing the sweep at the same drive gives the same sampled offsets. Doubling the simulated temperature range around resonance also preserves them. The prediction puts more operating margin on the hot side. The published plot was read the other way, and the target register records that this reading still needs an independent check. [Fixed-heater calculation](../mrm/validation/measurements/fixed_code.py) · [VAL-5 measurement record](../mrm/validation/targets/validation.yaml)

To repeat the table from the repository root, run the following commands. The JSON records which preset was used, the measurement conditions, the prediction and the score for each ID.

```sh
mkdir -p runs/model-validation-results
.venv/bin/python -m mrm.validation.replicas \
  --ids VAL-2a VAL-2b VAL-3a VAL-3b VAL-4a VAL-4b VAL-4c VAL-5 \
  --out runs/model-validation-results/held-out.json
```

With no `--out`, the command writes `runs/model-validation-results/predictions.json`. Each record pairs the published value with the simulated one and identifies the device used. An unknown measurement ID is reported before the run starts.

## Where do I find the other comparisons?

- **Resonance splitting.** G26 splitting is unknown. Repeating VAL-4c with the borrowed 7 GHz value gives 3.234 dB. The two modeled values are too close for this measurement to distinguish the settings. [Physical assumptions and other misses](KNOWN_ISSUES.md)
- <a id="closure-crosstalk-dynamics"></a>**Thermal response.** The published imec transients check an offline finite-element calculation. Three of four scored comparisons miss their limits. The running model uses a thermal response anchored to measurements. Heat transfer between rings in the G26 package remains uncertain. [FEM results and tolerances](KNOWN_ISSUES.md#how-much-confidence-should-i-place-in-a-heating-transient) · [Crosstalk check](../tests/closure/test_thermal_crosstalk.py)
- **Calibration.** A target beginning with `CAL` was available during fitting. The fit record names the targets actually used. A target beginning with `BND` checks a limit. Each entry states the measurement or calculation behind it. [Fit a device](handoff/calibration.md) · [Target register](../mrm/validation/targets/README.md)
- **Earlier studies.** The October reports preserve the full target tables, parameter fits, uncertainty studies and controller comparisons from those revisions. Each part has a calculation date. [G26 report](../archive/validation/g26/report.md) · [Calibrated G26 report](../archive/validation/g26_calibrated/report.md)

To generate a detailed report with fresh measurement predictions, run `.venv/bin/mrm report --preset g26 --recompute predictions`. Open `runs/model-validation-results/g26/report.md`. Its table identifies when each section was computed and flags older inputs. Use `--fast` to render saved results or omit both options to repeat all four calculations, including the multi-world runs.

## How can I verify which targets were withheld?

The checks compare the two files below to the hashes recorded when they were frozen. This keeps a later fit from silently changing the measurements or their tolerances. The register records any approved changes and the tests check fit isolation. [Freeze history](../mrm/validation/targets/README.md) · [Isolation tests](../tests/verification/test_validation_isolation.py)

<!-- frozen-targets:begin (owned by the target split; the report generator must copy this block verbatim) -->
| file | sha256 | frozen on |
|---|---|---|
| mrm/validation/targets/validation.yaml | `49c8a7f182666f0824dfd00871da86653abeca7a8fc39809f7d99d69831a0f02` | 2026-10-09 |
| mrm/validation/targets/bounds.yaml | `187c9f9404f7be43292d91f3bbc474a0d54e4dc67cdc028d849cc4398386304b` | 2026-10-09 |
<!-- frozen-targets:end -->
