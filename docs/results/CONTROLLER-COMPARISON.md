# Controller comparison

How the shipped controllers compare. Every controller ran on the same simulated chip, with the same noise and no manufacturing errors, on 3 December 2026. Scores are for that simulated chip, not for hardware. [Full table and conditions](CONTROLLER-SCORECARD.md)

## Summary

- **Five approaches keep all eight rings in both realistic tests:** plain proportional-integral feedback, the same with the chip thermometer added, fast bias correction, wobbling the bias, and predicting with a model of the chip.
- **A strong heater nearby beats all of them for a moment.** The best still let ring 0 stray by about 450 pm, because ring 0 already has its own heater fully off. That is a limit of the heater, not of the control method.
- **Seeking the monitor's peak is the wrong goal.** At the peak, bright and dim levels almost meet and the data disappears.
- **Starting from cold needs a plan for the whole chip.** Controllers that let each ring grab the first laser it meets put all eight rings on the wrong colour.

<a id="what-each-controller-does"></a>

## Controllers

| Name in files | What it does |
| --- | --- |
| `pi_lock` | Finds the peak of the monitor photodiode reading once, then holds 70% of it with proportional-integral feedback |
| `feedforward_pi` | The same, plus a correction from the chip thermometer |
| `midranging` | Corrects quickly with the data bias, then lets the slow heater take over |
| `dither_lockin` | Wobbles the heater and measures the slope of the response |
| `bias_dither` | Wobbles the data bias instead, which is much faster |
| `es_po` | Tries a step each way and keeps the better one, climbing to the peak |
| `es_sine` | Climbs to the peak using a small sine wave |
| `kalman_lqg` | Estimates temperatures from a model of the chip (a Kalman filter), then applies an optimal correction |
| `mpc` | Uses the same estimate and plans heater moves ahead, within the heater's limits (model predictive control) |
| `ramp_acquire`, `acquire_then_lock`, `bitstat_lock` | Sweep up from cold and lock to the first resonance found. They differ in how they hold it. |
| `wdm_supervisor` | Maps all resonances first, assigns a laser to each ring, then locks them one by one |

A name ending in `_c` is the same method compiled for speed, with the same results. `composite` is `pi_lock` run through a wrapper that can combine controllers, so it scores the same.

## Test 1: nothing disturbs the chip

Forty milliseconds at a steady 25 °C, starting at the operating point. A ring counts as locked within 5 pm of its operating point. Jitter and errors are in picometres (pm) of resonance wavelength.

| Controller | Rings locked | Typical jitter | Modulation lost against the best possible |
| --- | ---: | ---: | ---: |
| `kalman_lqg`, `mpc` | 8 of 8 | 0.01 pm or less | 0.00 dB |
| `bias_dither` | 8 of 8 | 0.88 pm | 0.04 dB |
| `pi_lock` | 8 of 8 | 0.01 pm | 0.11 dB |
| `feedforward_pi` | 8 of 8 | 0.09 pm | 0.11 dB |
| `midranging` | 8 of 8 | 0.04 pm | 0.11 dB |
| `dither_lockin` | 4 of 8 | 8.58 pm | 0.15 dB |
| `es_sine` | 0 of 8, still drifting | 3.20 pm | 0.30 dB, growing to about 13 dB |
| `es_po` | 3 of 8 | 296 pm | 6.16 dB |

`dither_lockin` is not really failing here. Its own wobble is larger than the 5 pm lock band.

The controllers below start cold instead, so their scores include finding the lasers.

| Controller | Rings locked | On their own laser | Modulation lost |
| --- | ---: | ---: | ---: |
| `wdm_supervisor` | 8 of 8 | 8 of 8 | 1.31 dB |
| `ramp_acquire` | 8 of 8 | 0 of 8 | 32.5 dB |
| `bitstat_lock` | 7 of 8 | 0 of 8 | 32.4 dB |
| `acquire_then_lock` | 5 of 8 | 0 of 8 | 32.1 dB |

## Test 2: a heater beside ring 0

A heater 30 µm from ring 0 follows a published disturbance: strong enough to swing ring 0 by 88.5 °C over 131 ms.

| Controller | Locked at the end | Worst error, ring 0 | Worst error, other rings | Modulation lost |
| --- | ---: | ---: | ---: | ---: |
| `kalman_lqg`, `mpc` | 8 of 8 | 464 pm | 15 pm | 0.03 dB |
| `midranging` | 8 of 8 | 473 pm | 13 pm | 0.12 dB |
| `pi_lock` | 8 of 8 | 455 pm | 15 pm | 0.14 dB |
| `feedforward_pi` | 8 of 8 | 454 pm | 15 pm | 0.14 dB |
| `bias_dither` | 8 of 8 | 1,197 pm | 750 pm | 0.20 dB |
| `dither_lockin` | 0 of 8 | 1,368 pm | 597 pm | 0.53 dB |
| `es_sine`, `es_po` | 0 of 8 | over 5,000 pm | over 2,400 pm | 7.6 to 8.3 dB |
| Cold-start controllers | 0 of 8 | over 4,600 pm | over 4,800 pm | 9.6 to 31 dB |

At the hottest moment ring 0 needs less than zero heater power, so it drifts until the heat passes. The controllers that do well are the ones that catch it again.

## Test 3: the heater is beside the monitor

The same heater moves to 5 µm from ring 0's photodiode, which heats it past 600 °C. No real chip would be laid out this way. It is a stress test.

The hot photodiode produces so much current in the dark that it looks like light. Controllers that trust the reading are led astray. The best result is three rings locked out of eight, from `bias_dither`.

## Limitations

These are single runs with default settings, one chip and one set of random numbers. They show how the methods differ. They do not rank tuned controllers, and they do not include manufacturing errors. Every controller was also allowed to know the exact nominal properties of the chip, which a real one would not. That helps the model-based methods most.
