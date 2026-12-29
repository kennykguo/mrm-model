# Controller templates

Starting points for writing your own heater controller, plus a guide to the feedback controllers that ship with the model. A controller reads the monitor photodiode of each ring and sets its heater so the ring stays tuned to its laser line ("locked").

To run a controller against a disturbance, see [Write an experiment](../../experiments/README.md).

## Quick start

Copy one template, rename the class and the controller name, and replace the calculation in `step`. Each file's header explains what the controller may read and write.

| File | What it shows | Interface |
| --- | --- | --- |
| [template_python_controller.py](template_python_controller.py) | An integral lock that holds the drop monitor at a fraction of a known peak | `BaseController`, vectorized over all simulated banks and rings |
| [template_per_ring.py](template_per_ring.py) | A perturb-and-observe peak seeker written for one ring | `PerRing` adapter |
| [template_compiled_controller.py](template_compiled_controller.py) | The same integral lock compiled with Numba (flat `int64` arrays), with the signature of the per-sample fast kernel | `CompiledController` |

`tests/verification/test_ctrl_a_examples.py` runs all three on a toy ring. `tests/verification/test_ctrl_a_corners.py` (slow) runs `pi_lock` on every named corner preset.

## Built-in feedback controllers

These live in [mrm/control/baselines/](../../mrm/control/baselines/). Select one by its registry name in the `controller` field of an experiment file.

| Registry name | Module | Idea | Actuators | Compiled |
| --- | --- | --- | --- | --- |
| `pi_lock`, `pi_lock_c` | `pi_lock.py` | Proportional-integral (PI) lock of the drop monitor at a fraction of its measured peak, on the stable long-wavelength (red) side. Maps the peak, recaptures after a fall, schedules its gain on the heater driver law, optional second integrator (type 2, `k2`). | heater | yes (parity tested) |
| `dither_lockin`, `dither_lockin_c` | `dither_lockin.py`, `dither_lockin_compiled.py` | Three-level heater dither with drift-free demodulation at the dither frequency and its second harmonic. Locks at the peak (first harmonic = 0) or the inflection (second harmonic = 0). | heater | yes (parity tested) |
| `bias_dither` | `bias_dither.py` | Dithers the junction bias and demodulates every converter sample in the fast kernel. The heater integrates the error. | heater + bias | fast kernel + step |
| `es_po`, `es_sine` | `extremum_seeking.py` | Perturb and observe, and sinusoidal extremum seeking. Both seek the monitor peak. | heater | no |
| `feedforward_pi` | `feedforward.py` | `pi_lock` plus feed-forward from the die temperature sensor. | heater | no |
| `midranging` | `midranging.py` | The bias holds the lock (fast). The heater re-centres the bias (slow). | heater + bias | no |

### What a controller can see

A controller receives only the `ControllerSpec` and the `Observation`: converter codes from the monitors, sample ticks, temperature-sensor codes and the codes already applied. Knowledge of the device comes only from `spec.nominal`, and only for the tokens listed under `controller_interface.knowledge` (`heater_law`, `heater_r_nominal`, `heater_efficiency`, `dlambda_dt_nominal`, `linewidth`, `thermal_dynamics`, `bias_efficiency`, `line_grid`, `ring_to_line`).

The default device lists only `line_grid` and `ring_to_line`. The controllers therefore tune themselves from what they measure: a map of the peak and its slope, or a short bias or heater identification step.

### Settings

- **Lock point.** For `pi_lock` and `pi_lock_c`, `controller.params.fraction` is a tunable setting. Its default of 0.7 (70% of the measured monitor peak) is an operating-point choice. It is not a physical constant and does not guarantee the largest slope or modulation amplitude. The integral-lock templates use the same default. `experiments/study-sweep-pi-gains.yaml` compares several values.
- **Starting state.** At reset the ring must sit on the stable (hot) branch of its assigned line, red of the laser. An acquisition controller, the wavelength-division-multiplexing (WDM) supervisor or a warm start puts it there. The heater code is `init_codes` or the latched register `tx.heater.applied`.
- **How `pi_lock` starts.** `start='map'` maps the peak itself. `start='lock'` takes a factory table (`peak_codes`, `slope_per_code`). `start='capture'` ramps until it captures a line. It locks on the first line it meets, so in a bank the supervisor must choose the line.
- **Settling delay.** `start_delay_s` holds the starting code while the thermal state settles after a cold start.
- **Bias controllers** need `controller_interface.bind.tx.bias: controller` and no absolute `scenario.bias_v`.

## Device physics that shapes the controllers

Numbers are for the default device (the Lightmatter 2026 eight-ring transmitter) and come from the tests. Run a test with `-s` to print its `CTRL_A_METRIC` lines.

- **Self-heating.** Light absorbed in the ring heats it, with a bistability ratio of about 6, so the ring has two stable states. The lock must sit red of the laser. Self-heating divides the heater-to-detuning gain, and every disturbance, by 3 to 7. The fold where the stable branch ends is about 9 pm blue of the peak, so peak locks (first-harmonic dither, extremum seeking) fall off it. A fall moves the resonance about 1.5 nm blue. There rings 4 to 7 meet the line four channels down with their next resonance order, so the recapture logic ignores captures below a code guard.
- **Junction bias.** The bias barely tunes the resonance in this model. A 0.2 V step moves it 0.1 to 0.5 pm, because the change in free-carrier-absorption self-heating cancels most of the electro-optic shift. The bias mainly changes the loss. The bias-dither and mid-ranging controllers work, mostly through the loss term (the measured monitor slope against bias is positive on several rings). Under the nearby heater cycle the bias saturates at once. Mid-ranging then falls back to the heater PI (`saturation_fallback`, 9.7 pm maximum at the affected ring). Without the fallback the lock was lost.
- **Clipped monitor.** The monitor peak can exceed the converter full scale. The monitor `gain_scale` goes up to 2, and +8 dBm at the ring in the `lightmatter_2026_eight_ring_transmitter_strong_optical_self_heating` corner (strong optical self-heating) puts the peak at about 2.5 times full scale. `pi_lock` then takes full scale as the peak (telemetry `peak_codes` = 65535) and locks further red. If the monitor is clipped from the start, it first ramps red until the reading falls below the fraction times full scale (state `declip`), then locks about 275 to 315 pm red in that corner. This costs a large part of the optical modulation amplitude.
- **Fall detection.** Every lock here detects a fall as a monitor drop of more than 35% of the peak within 3 steps, to below 40% of the peak. A fold fall does that. So would a red step of the line or ring of about 200 pm within about 30 us, which is then mistaken for a fall: the recapture ramps the wrong way and ends in `FAULT`. Both the nearby heater cycle and the periodic heater ramp are far slower. `test_ctrl_a_pi.py::test_fast_red_step_is_not_mistaken_for_a_fall` records this as a strict expected failure.
- **Nearby heater at its peak rate.** The nearby heater cycle at its peak rate (2127 degC/s, 183 pm/ms at the affected ring) is tested in `tests/verification/test_ctrl_a_scenarios.py::test_aggressor_at_the_printed_rates`. The test uses a 20 K swing, so the hottest point of the cycle arrives within about 15 ms, on the reference harness of `test_ctrl_a_harness.py`. The PI holds it within about 2 pm (type 2: 2.8 pm) at the default heater site, and within about 7 to 8 pm (type 2: 6.8 pm) at a stress site 5 um from the monitor photodiode. The heater dither cannot follow it (about 120 pm). The full cycle (the 88.5 K swing of `experiments/check-nearby-heater-cycle.yaml`, on the engine) is not held at the default site. Ring 0's heater sits at code 0 for about 15 ms at the hottest point. This is a limit of heater authority, not loop gain. The ring leaves its lock point by about 455 pm while rings 1 to 7 stay within 15 pm, as in the [controller scorecard](../../docs/results/CONTROLLER-SCORECARD.md). In the stress scenario `monitor_heater_cycle` the heat source sits 5 um from ring 0's monitor photodiode, which is not a realistic layout. The full cycle then heats the photodiode about 6 times more than the ring. Its dark current moves the fraction-of-peak lock point red until the lock is lost near the hottest point.
- **Power sensitivity.** The inflection (second-harmonic) dither lock is nearly independent of optical power: -9 pm for a -1 dB change, against -57 pm for the fraction-of-peak PI.
