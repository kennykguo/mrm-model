# Trace a number

Every physical value in a device file records where it came from. This page shows how to look that up, and how to judge the evidence.

## Usage

```sh
.venv/bin/mrm params explain lightmatter_2026_eight_ring_transmitter ring.optics.q_loaded
```

This shows the quality factor of the default device (how narrow its resonance is), 3850, and says it was *inferred* from an earlier chip. A talk about that chip reported 3500, and its plotted linewidth suggests 3900 to 4200. The model uses the middle of that span. So this number is not a measurement of the Lightmatter 2026 eight-ring transmitter, even though the device file carries its name.

## Evidence labels

Labels, strongest first:

| Label | Meaning |
| --- | --- |
| `printed` | Stated in the source |
| `read-off` | Read from a published plot |
| `calibrated` | Fitted so the model reproduces a measurement |
| `inferred` | Simple arithmetic on published values |
| `solver` | Computed by a field solver for an assumed shape |
| `literature` | Measured by someone else on a similar device |
| `assumed` | No source. A reasonable guess. |

A value calculated from others takes the weakest label among them.

## Evidence for key values

| Quantity | Evidence for the default device |
| --- | --- |
| Laser spacing, number of rings | Printed for this device |
| Resonance width, heater power, data swing, monitor sensitivity | From the 2025 test chip |
| How the width splits between loss and coupling | Assumed. Several combinations fit equally well. |
| Shift per degree | Computed for an assumed waveguide shape: 65 pm/K at 25 °C. A published remark suggests 86 pm/K, kept as a variant. |
| Heat speeds and crosstalk | From other groups' chips |
| Resonance splitting | Unknown. Assumed zero. |
| Electronics noise and delays | Mostly assumed |

All values with sources: [Parameter values](../reference/PARAMETER-VALUES.md). Source codes are explained in the [source list](../../mrm/params/sources.yaml).

## Material properties

Refractive index, thermal conductivity and similar data are in one [table](../../mrm/data/materials.json), with the valid range for each. Thin silicon films conduct heat much worse than bulk silicon, so the two are stored separately. Background: [material research note](../research/02_MATERIALS.md).

## Calibration and validation measurements

Agreement with a measurement means little if the model was fitted to it. Look up the measurement's code.

| Listed in | Meaning |
| --- | --- |
| [calibration.yaml](../../mrm/validation/targets/calibration.yaml) | May be used for fitting. Agreement only shows that the fit worked. |
| [validation.yaml](../../mrm/validation/targets/validation.yaml) | Set aside before fitting. Agreement is a real test. |
| [bounds.yaml](../../mrm/validation/targets/bounds.yaml) | A limit that must not be broken |
| [excluded.yaml](../../mrm/validation/targets/excluded.yaml) | Not used, with the reason |

How the reserved measurements came out: [Comparison with hardware](../results/HARDWARE-COMPARISON.md)

## What each kind of test shows

| Kind of test | Shows |
| --- | --- |
| Energy balance | The equations conserve energy |
| Fast engine against reference engine | Two versions of the code agree |
| Repeat of a saved run | Nothing has changed since it was saved |
| Reserved measurement | The model predicts real hardware |

Only the last one says anything about a real chip.
