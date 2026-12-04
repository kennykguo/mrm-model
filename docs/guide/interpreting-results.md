# Reading a model result

## How do I read a Monte Carlo score?

For the bank lock time, each world reports the start of the last interval in which every ring stayed locked through the end, measured in seconds from scoring start. A world that ends with an unlocked ring contributes infinity, even if that ring locked earlier. In the historical eight-world worked pulse, five devices ended with every ring locked. Their mean was 3.7954 ms. The other three devices ended with an unlocked ring, giving an infinite overall mean. In `metrics.json`, look for `summary.quantiles.time_to_lock_s`. Its `n`, `nan` and `n_finite` give the total worlds, missing measurements and finite readings. The percentiles come from the ordered observations, including infinite results. The last two lines beneath the distribution in `report.txt` give the number of devices that ended locked and their mean time. [World summaries](../../mrm/sim/experiments/population.py) · [Worked Monte Carlo](../../experiments/walkthrough-pulse-mc.yaml)

A comparison experiment can also include a **named corner** such as a deliberately slow thermal response. The comparison report counts the chosen corners and randomly drawn devices separately. Its ranking section gives each condition one vote when asking whether controllers keep their nominal order. The population percentiles use only the sampled devices. [Comparison](../../mrm/sim/experiments/comparison.py) · [Example experiment](../../experiments/study-compare-locks.yaml)

## What if the experiment specifies temperature instead of heater power?

In nearby heater cycle, the published curve describes the disturbance at one ring. The plant needs the watts delivered by a nearby heater. Before the run, the scenario fitter takes that world's heat path to the ring and finds a nonnegative power waveform that comes closest to the curve. Its record keeps both the power and the remaining error. A heater can add power quickly, but turning it off still leaves the ring to cool at its own rate. Read the fit error before treating the requested temperature as achieved. The published nearby heater cycle temperature trace was fitted with a rectified sine. Choosing a triangle keeps the requested swing and period but supplies a different target. The scenario description and its source record identify which one you ran. [nearby heater cycle target](../../mrm/scenarios/disturbances/heaters.py) · [Fit and residuals](../../mrm/scenarios/heater_fit/fit.py) · [Independent checks](../../tests/verification/test_heater_target.py)

## Where does the model get a material property?

For the worked device, the silicon index determines part of the optical path. The model takes its change with temperature from Li's measurements and fixes its absolute level to Frey's vacuum measurements at 295 K. At 1310 nm and 300 K this gives about 3.5057. Li alone gives about 3.5016. The optical extraction study records the difference as a source comparison. Run `.venv/bin/mrm params table g26` to see the source, units and supported range for this and other properties. [Material reference](../PARAMETERS.md) · [Original measurements and comparisons](../research/02_materials.md) · [Checks against the published tables](../../tests/verification/test_materials.py)

## What if my preset gives two answers for one quantity?

A radius, a group index and a spacing between resonances describe the same round-trip time. Supply two and the simulator calculates the third. If you supply all three, they must agree unless you give that relation a measurement tolerance. Within that tolerance the source labels decide which number yields. For example, if your measured resonance spacing implies a different group index from a rough estimate, the solved device uses the index implied by the measurement. Run `.venv/bin/python -m mrm.cli params explain <your-device.yaml> ring.optics.n_g` to see the value and the measurements behind it. [Worked consistency checks](../../tests/closure/test_relations.py)

## What does the optical heating warning mean?

When you run `mrm params table`, the nominal checks give you calculations to compare with a run. For example, the optical heating estimate treats the assigned laser line and one isolated resonance. A value above the bistability threshold means multiple steady temperatures are possible at some detunings. Read the ring temperature in the trace to see which state your experiment reached. [Heating estimate and its inputs](../../mrm/params/inspection/heating.py)
