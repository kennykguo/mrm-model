# Demonstration data reference

Where each plot in the viewer's four built-in demonstrations comes from, what its values mean, and how the data was checked. To replay your own experiment instead, see the [viewer guide](README.md).

## The four demonstrations

Each follows one nominal bank of the default device (the Lightmatter 2026 eight-ring transmitter). The eight rings share an optical bus and can heat their neighbors. The demonstrations compare disturbances. To study fabrication spread, run the [worked Monte Carlo experiment](../experiments/walkthrough-pulse-mc.yaml).

| Demonstration | What changes | What the slider covers |
| --- | --- | --- |
| Steady lock | The controller starts from a settled bank. Use this to see the normal variation at its operating point. | 40 ms, in 0.1 ms windows. [Experiment](../experiments/study-steady-pi-lock.yaml) |
| Nearby heater cycle | A nearby heat source warms ring 0. Its heater reaches the lower rail and has no more power to remove. | 135.7 ms simulated. The last complete 0.25 ms window ends at 135.5 ms. [Experiment](../experiments/study-nearby-heater-cycle-pi-lock.yaml) |
| Laser power step | Light on all lines rises by 10% at 10 ms. Look at the optical heating and the final lock state. | 30 ms, in 0.1 ms windows. The generator applies the step to the steady setup. [Scenario definitions](generate.py) |
| Cold start | The supervisor starts a bank at 25 °C and acquires its laser lines. | 35 ms, in 0.1 ms windows. The generator selects one nominal case from the [cold-start experiment](../experiments/check-cold-start.yaml). |

## What a plotted value represents

- **Lock error** is the ring's detuning (resonance wavelength minus laser wavelength) minus its reference, in picometres. In the nearby heater cycle the reference is the ring's steady operating detuning before the disturbance. A frame can show a mean and a band from the lowest to the highest tick value. **Lock performance** scores the full scoring interval. For a numerical example, follow ring 0 at 66 ms in the [viewer guide](README.md#worked-example-the-nearby-heater-cycle).
- **Thermal map** estimates temperature rise at 6,000 points by applying the site's heat-response law to the run's power history. Each ring also has a separate temperature calculation that includes local optical heating, so use the ring reading for a ring's temperature. The map can underestimate temperature near the waveguide. The drawn shapes use assumed geometry. [Map generation](generate.py) · [Thermal evidence](../docs/how-to/TRACE-A-NUMBER.md)
- **Spectrum** evaluates one ring at the nearest saved instantaneous state. Its timestamp can differ from the slider time. Earlier rings filter the power arriving on each laser line, and the bus-power panel accounts for that filtering. The nominal device assumes zero resonance splitting. The phase model also keeps the cold free spectral range (the spacing between resonances) as a ring heats, which limits the accuracy of adjacent resonance positions. [Optical calculation](../mrm/plant/optics.py) · [Device assumptions](../docs/reference/ARCHITECTURE.md)
- **Device statistics** typically use samples taken at controller updates, 10 µs apart. Percentiles of those samples can hide brief events. Detuning and monitor-code envelopes keep the extremes of every simulation tick. Read the units and time interval beside each value. [Statistics calculation](derived.py)

## Find the value behind a plot

Under **Did the experiment meet its targets?**, open **Recording and source data**. It links the exact data files for the selected demonstration. All are in [site/data/](site/data/).

| File | What to read |
| --- | --- |
| `meta.json` | Source revision, generation date, geometry, physical limits and list of scenarios. [Generation metadata](site/data/meta.json) |
| `scenario_*.json` | Frame end times, input disturbances, per-ring traces, reference and scored metrics. [Nearby heater cycle trace](site/data/scenario_a1_aggressor.json) |
| `spectra_*.json`, `thermal_*.json` | Timestamped optical spectra and temperature maps at selected frames. |
| `devices_*.json`, `stats_*.json` | Heater, laser, detector and controller readings, per-ring statistics and time at hardware limits. |
| `bistability.json` | A separate sweep of ring 0's heater code without a controller. It follows the rising and falling branches. |
| `checks.json` | Comparisons of the trace, metrics, thermal maps and spectral calculations. [Saved checks](site/data/checks.json) |

## How the data was checked

The shipped data were generated on 2026-12-01 from clean revision `faab372`.

- For the four demonstrations the generator compared a plain run with a run that also captured intermediate states. The traces and metrics matched.
- The independent checker (`check_data.py`) reruns selected experiments, solves the optical junction equations separately, and checks the JSON values against the underlying device states. All 107 checks passed on that export.

These checks establish agreement with the simulator. For comparisons with measured hardware, see the [evidence guide](../docs/how-to/TRACE-A-NUMBER.md).

## Check or regenerate the data

From the repository root. The first command checks the published data. The second creates a fresh export in a separate directory.

```sh
npm --prefix viewer run check
.venv/bin/python tools/memguard.py -- .venv/bin/python viewer/generate.py \
  --date "$(date +%F)" --out runs/curated-replay
```
