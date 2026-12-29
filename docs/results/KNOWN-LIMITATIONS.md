# Known limitations

Read this before drawing a conclusion from a run.

## The short list

| If you care about... | Know that... |
| --- | --- |
| How strong the modulation is | The model is about 3 dB too weak and varies too much. [Details](HARDWARE-COMPARISON.md#what-the-misses-mean-for-you) |
| How fast heat moves | The speeds come from other groups' chips |
| Heat between rings | The real package is unknown |
| Resonance splitting | Unknown for this device, assumed zero |
| A bit error ratio | Short runs cannot establish one |
| A fitted device | The fit is older than the current equations |
| An older saved run | Several scores were calculated differently then. [List](#can-i-still-use-an-older-run) |

## Is the heating speed right?

Not proven. Normal runs use measured heat speeds from a similar published device. As a check, a separate field calculation tried to predict another published heater:

| Measurement | Published | Calculated | Allowed error | |
| --- | ---: | ---: | ---: | --- |
| Heater response time (`VAL-8a`) | 5 µs | 1.13 µs | 30% | Too fast |
| Waveguide response time (`VAL-8b`) | 10 µs | 3.12 µs | 30% | Too fast |
| Tuning per mW (`VAL-8c`) | 222 pm/mW | 291 pm/mW | 25% | Too strong |
| Tuning per mW, silicon removed beneath (`VAL-8d`) | 843 pm/mW | 676 pm/mW | 30% | Match |

The same method also missed its limit when one ring's response was used to predict eight rings: 13.89% error against an allowed 10%. This is why normal runs do not use it.

The fastest stable control loop depends directly on these speeds. Try your controller on the [slow and fast variants](../../mrm/params/presets/README.md) before trusting it.

## Can a short run establish a bit error ratio?

No. The worked example covers 7 ms. Ring 0 sends 350 million bits and 50 million are wrong, nearly all during the 2 ms outage. That describes the outage, not the link.

The worst-window score needs a full 2 s of data, so shorter runs report "unavailable". Some older files show zero there, which was misleading.

Random-looking test patterns are counted by their average number of ones. A result cannot tell you which particular bits caused an error.

## What can "locked at the end" hide?

Everything before the end. In the worked example ring 0 ends locked after 2 ms with no data. In a steady tracking test all eight rings report lock, yet ring 7 strays by 4.5 pm against that test's 3 pm limit. Look at the trace over the whole scoring period.

## Does speeding up a slow temperature change alter the result?

It can. Long temperature tests are compressed in time to make them practical, and a compressed run can step over a short peak. Experiments that use compression compare it with real time first and save the result in `convergence.json`. If you supply a saved comparison, check that it covers your speed. After changing a controller kept outside this repository, run the comparison again, because such changes are not detected.

## Does the laser sweep test pass?

Not fully. Sweeping the laser by 4 nm in 80 ms gave a peak lock error of 14 pm against a 5 pm target. Every ring stayed on its own laser and the error-rate rule passed. [Experiment](../../experiments/check-laser-wavelength-sweep.yaml)

## Can I still use an older run?

| Older result | Problem |
| --- | --- |
| Fitted devices and full validation reports | Made before the optical and heater equations changed |
| Monitor change scores | Ignored a partial window at the end of a run, and once missed a 99.99% drop |
| Runs with a scenario setting changed by `--set` | The change was recorded but could be ignored. Check the actual response. |
| Controller surveys and acceptance tables | Valid only for the code version they name |

To repeat an old result, use the code version in its `manifest.json`.

## Why did the peaks change in three historical runs?

Earlier versions gave even the nominal chip small random converter and thermometer errors. Now the nominal chip has none. The peaks moved by less than 0.02 pm, and putting the old errors back restores them to within 0.0001 pm:

| Run | Saved peak | Now | Now, with old errors restored |
| --- | ---: | ---: | ---: |
| Nothing changes, ring 0 | 120.99361 pm | 120.97883 pm | 120.99361 pm |
| Nearby heater, ring 0 | 572.25548 pm | 572.25164 pm | 572.25548 pm |
| Compressed temperature test, whole chip | 126.44497 pm | 126.44559 pm | 126.44498 pm |

Three exact-replay tests still fail for this reason. [Saved runs](../../tests/golden/README.md)

Running the same experiment without compilation, or on a different processor, can also change the last digits: up to 6 × 10⁻¹³ K in one comparison.

## How do I find the latest result of a check?

```sh
.venv/bin/python tools/test_results.py VAL-8c
```
