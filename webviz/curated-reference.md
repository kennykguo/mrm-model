# Where does a curated plot come from?

Open **Run overview** and choose an experiment and a ring. If you want to replay your own experiment, export its saved trace using the [replay guide](README.md#open-your-own-result).

## Which device and disturbance am I seeing?

Each demonstration follows one nominal G26 bank with eight rings. All share an optical bus and can heat their neighbors. These four runs compare disturbances. To study fabrication spread, generate the [worked Monte Carlo experiment](../experiments/worked/pulse_mc.yaml).

| Demonstration | What changes | What the slider covers |
| --- | --- | --- |
| Steady lock | The controller starts from a settled bank. Use this to see the normal variation at its operating point. | 40 ms, in 0.1 ms windows. [Experiment](../experiments/examples/steady_pi_lock.yaml) |
| Nearby heater cycle | A nearby heat source warms ring 0. Its heater reaches the lower rail and has no more power to remove. | 135.7 ms simulated. The last complete 0.25 ms window ends at 135.5 ms. [Experiment](../experiments/examples/nearby_heater_cycle_pi_lock.yaml) |
| Laser power step | Light on all lines rises by 10% at 10 ms. Look at the optical heating and the final lock state. | 30 ms, in 0.1 ms windows. The generator applies the step to the steady setup. [Scenario definitions](generate.py) |
| Cold start | The supervisor starts a bank at 25 °C and acquires its lines. | 35 ms, in 0.1 ms windows. The generator selects one nominal case from the [cold-start experiment](../experiments/acceptance/cold_start.yaml). |

## What does a plotted value represent?

- **Lock error** is the ring's detuning minus its reference, in picometres. In nearby heater cycle the reference is the ring's steady operating detuning before the disturbance. A frame can show a mean and a band from the lowest to highest tick value. **Lock performance** scores the full scoring interval. For a numerical example, follow ring 0 at 66 ms in the [replay guide](README.md#explore-a-bank-in-3-d).
- **Thermal map** estimates temperature rise at 6,000 points by applying the site's heat-response law to the run's power history. Each ring has a separate thermal observer that includes local optical heating. Use the ring reading for its temperature. The map can underestimate temperature near the waveguide. The drawn shapes use assumed geometry. [Map generation](generate.py) · [Thermal evidence](../docs/guide/evidence/main.pdf)
- **Spectrum** evaluates one ring at the nearest saved instantaneous state. Its timestamp can differ from the slider time. Earlier rings filter the power arriving on each laser line. The bus-power panel accounts for that filtering. The nominal assumes zero resonance splitting. The phase model also keeps the cold free spectral range as a ring heats, which limits the accuracy of adjacent resonance positions. [Optical calculation](../mrm/plant/optics.py) · [Device assumptions](../docs/ARCHITECTURE.md)
- **Device statistics** typically use samples taken at controller edges, 10 µs apart. Percentiles of those samples can hide brief events. Detuning and monitor-code envelopes retain tick extremes. Read the units and time interval beside each value. [Statistics calculation](derived.py)

## How do I find the value behind a plot?

Open **Experiment, scoring and source data** to see the input file, overrides and recording interval. The JSON link opens the exact data for the selected demonstration. Each file family has one job.

| File in the data folder | What to read |
| --- | --- |
| `meta.json` | Source revision, generation date, geometry, physical limits and list of scenarios. [Generation metadata](site/data/meta.json) |
| `scenario_*.json` | Frame end times, input disturbances, per-ring traces, reference and scored metrics. [nearby heater cycle trace](site/data/scenario_a1_aggressor.json) |
| `spectra_*.json`, `thermal_*.json` | Timestamped optical spectra and temperature maps at selected frames. |
| `devices_*.json`, `stats_*.json` | Heater, laser, detector and controller readings, per-ring statistics and time at hardware limits. |
| `bistability.json` | A separate open-loop sweep of heater code that follows rising and falling branches of ring 0. |
| `checks.json` | Comparisons of the trace, metrics, thermal maps and spectral calculations. [Saved checks](site/data/checks.json) |

## How was the data checked?

The shipped data were generated from clean revision `faab372`. For the four demonstrations the generator compared a plain run with a run that also captured intermediate states. The traces and metrics matched. The independent checker reruns selected experiments, solves the optical junction equations separately, and checks the JSON values against the underlying device states. All 107 checks passed on the December 1, 2026 export. These checks establish agreement with the simulator. For comparisons with measured hardware, see the [evidence guide](../docs/guide/evidence/main.pdf).

From the repository root, run the first command to check the published data. The second command creates a fresh export in a separate directory.

```sh
npm --prefix webviz run check
.venv/bin/python tools/memguard.py -- .venv/bin/python webviz/generate.py \
  --date "$(date +%F)" --out runs/curated-replay
```

For the original panel specification, detailed field descriptions and historical checks, see the [archived viewer notes](../archive/docs/webviz_display_notes.md).
