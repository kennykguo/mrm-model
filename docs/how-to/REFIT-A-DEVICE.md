# Refit a device

Fitting adjusts uncertain device values until the simulator reproduces published measurements. The result is a new device file.

## Status of the fitted device

The shipped fitted device is out of date. `lightmatter_2026_eight_ring_transmitter_calibrated` was fitted on 16 October 2026, and the optical and heater equations have changed since. The same fitted values now give different predictions. Experiments use the unfitted default device, the Lightmatter 2026 eight-ring transmitter. [Fit record](../../mrm/calibration/latest_fit.json)

## Run a fit

Fit one group of values and keep the result in its own file:

```sh
mkdir -p runs/calibration-check
.venv/bin/mrm calibrate --groups heater --out runs/calibration-check/heater.json --no-preset --no-before-after
```

`--no-preset` leaves the shipped device files alone. `--no-before-after` skips a comparison table. The heater group took about 84 minutes when it was last repeated, on 1 December 2026. Groups you do not refit are copied from the older record, and the file says so.

## Check a fit

The `offset` group makes a good small test. It fits a single value: how far the cold resonance sits from the laser. The measurement (calibration target `CAL-7`) is 7.6 ± 0.1 nm. A repeat fit gave 7.600 nm, with a 95% interval of 7.404 to 7.796 nm.

That only shows the fitting works, because the model was given the answer. To test a prediction, compare with a measurement that was [set aside](../results/HARDWARE-COMPARISON.md).

To see every target before and after a fit:

```sh
.venv/bin/mrm calibrate --before-after-only --out runs/calibration-check/offset.json
```

In the output, `plant_after_fingerprint` identifies the exact device used. Recompute any older table that lacks it.

## Why one heater value fits every ring

The heater was measured by sweeping a ring across a full free spectral range, the distance from one resonance to the next. The shift per degree grows along the way. Averaging over the full sweep gives 5.704 K/mW. Taking the slope only where the ring locks gives 5.475 K/mW, 4.0% lower.

The model uses the full-sweep value because that is what was measured. It also stays the same for rings that lock at different points. [Heater equations](../../mrm/params/device_relations/README.md)

**In the code:** [fitting](../../mrm/calibration/README.md) · [simulated measurements](../../mrm/calibration/protocols/README.md)
