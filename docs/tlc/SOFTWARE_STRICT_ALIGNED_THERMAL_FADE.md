# Software-only recovery for tuned TLC

`software-strict-aligned-thermal-fade` is a software-only extension of stock tuned TLC (`tlc_arm2`).

- **Per-ring dark-current estimation.** Uses dither to estimate extra dark current and checks recent monitor readings and heater commands to reduce false detections.
- **Neighbor-assisted heater HOLD.** Uses a healthy neighbor's heater request to estimate a bounded command when a ring's own monitor becomes unreliable.
- **Deep shared-fade recovery.** Locates the resonance with a bounded heater scan, estimates the new optical scale, and verifies the red flank before resuming tracking.
- **Smaller shared-fade correction.** Aligns monitor samples to the drop and accounts for the change in self-heating so the controller can update optical gain while tracking.

## Estimate dark current from the existing monitor

**Problem addressed.** In photodiode-adjacent A1 (R11), heating raises ring 0's monitor current while its resonance is moving. The controller needs to separate extra dark current from changes in the light reaching the monitor. It also needs to avoid declaring an offset when traffic squelch or ordinary thermal motion changes the optical reading.

The controller evaluates the ring response at the UKF's estimated detuning. The signed first dither harmonic gives an optical scale from the local slope. It then uses that same scale to predict the signed second harmonic, which depends on the local curvature.

```text
estimated optical scale = signed first harmonic / calibrated first-harmonic response
estimated optical DC = estimated optical scale × modeled average ring response
candidate dark offset = measured DC − estimated optical DC
```

Laser power scales the optical DC and both harmonics. Detuning changes their relative responses. The estimator treats a slowly varying dark-current contribution as additive DC over a usable dither window. A weak second harmonic can leave these effects ambiguous, so agreement is one of several checks. Once the offset activates, the UKF estimates it alongside the optical states, and the lock supervisor uses the corrected monitor current.

**False detections during ordinary thermal motion.** The offset starts inactive and needs four consecutive qualifying updates. Over the recent 4 ms window, the range of fast monitor averages must stay within 4% of ADC full scale, smoothed DC must rise by at least 0.015% of full scale, and the heater command may rise by at most 0.2% of full-scale heater power. A narrow range of readings can still have a small upward trend. The range and heater checks reject windows in which a fast resonance excursion or a heater ramp makes the optical estimate unreliable. The final variant matched stock in slow-thermal and TEC-package local A1 under both controller priors.

**False detections during traffic squelch (R12).** When data modulation goes to zero, the nonlinear ring response can change the monitor DC and harmonics even with steady laser input. If at least six usable monitors jump in the same direction, the controller pauses new offset activations for 16 ms in G26. Each jump must exceed the larger of 2.5% of ADC full scale and 4% of the previous reading. The pause lets the 4 ms harmonic window clear and the estimator settle. Tracking and active offset estimates continue. The final variant matched stock on R12.

## Use a neighboring ring during monitor loss

**Problem addressed.** In PD-adjacent A1, extra dark current can push ring 0's monitor past its 40 µA ADC range. At the rail, actual currents such as 45 µA and 46 µA produce the same reading. The controller needs a heater command it can use while the small optical changes that guide tracking are unavailable.

During ordinary tracking, each ring controls its own heater. The controller records paired heater commands while all rings are in TRACK and all offset estimates are inactive. When an offset activates, it fits the affected ring's historical command against each immediately adjacent ring's command and chooses the qualifying fit with the lowest RMS error. It keeps up to 400 accepted updates, equivalent to 40 ms of samples. A fit needs at least 100 updates, at least 1.2% of full-scale heater power variation on each ring, a slope between 0.25 and 5, and an RMS fit error below 8% of the affected ring's recorded power span.

```text
estimated heater power = fitted intercept + fitted slope × neighbor's planned heater power
affected ring's base request = min(learned upper bound, max(0, estimated heater power))
```

The intercept accounts for different heater biases. The slope describes how the two commands have moved together. For example, suppose the affected ring and neighbor were at 28% and 30% power, respectively, and the fitted slope is 0.8. If the neighbor drops to 25%, the affected ring's estimate is 28% + 0.8 × (25% − 30%) = 24%. The upper bound is the affected ring's largest power command in the fit history.

With an active offset and a qualifying fit, the fallback can start while the ring is still in TRACK if the estimated dark current reaches 2% of ADC full scale, or 0.8 µA. Entering HOLD with an active offset also enables it, even if the estimate is smaller. If the selected neighbor leaves TRACK or activates its own offset, the affected ring holds its own last base heater command. A fade scan and its post-capture settling interval take precedence.

In R11, the fit includes the early part of the same hotspot ramp while the rings still have usable feedback. A new heat source that warms the affected ring much more than its neighbor can make that relationship inaccurate. In an earlier seed-0 comparison, the offset estimator alone finished with 0/8 locks. Adding the neighbor-assisted fallback finished with 7/8. In the final variant's seed-0 replay, neighbor assistance began at 47.9 ms while ring 0 was still in TRACK. Its first saved full-scale ADC sample was at 51.6 ms. Ring 0 still ended about 24 pm off target, while the other seven rings finished locked in all five tested noise seeds.

## Reacquire after a deep shared fade

**Problem addressed.** The standalone −3 dB loss (R7) can move rings far enough from their operating points that ordinary tracking cannot recover. The controller enters a bounded heater scan when at least five of eight eligible rings each fall below 28% of their recent monitor-current reference for two consecutive blocks. The threshold uses monitor current, which depends on input power and resonance position. At scan entry in the original seed-0 −3 dB replay, the median monitor current was about 17% of its reference.

The controller models the loss of optical self-heating during the scan. It moves the heater across the optical peak to estimate how much effective optical scale remains and checks the estimate against peaks from other rings. It then uses that revised scale to set a return target.

```text
target monitor current ≈ pre-fade monitor reference × estimated fraction of optical scale remaining
```

At the candidate target, a brief increase in heater power must make the monitor current fall. The current must return near target afterward. This checks the local red-flank slope. The same slope can occur on a foreign wavelength. After verification, the controller refreshes the optical self-heating model and reseeds the UKF for tracking.

Earlier seed-0 ablations with only the self-heating update or only the search both finished with 0/8 locks. The two together recovered 7/8. The final variant combines those functions with the red-flank check and recovered 7/8 in all three standalone −3 dB runs.

## Correct a smaller shared fade while tracking

**Problem addressed.** In the standalone −1 dB test, input power drops to about 79% of its prior value, but the first monitor block reads about 96% of its prior level. Reduced optical heating moves the rings toward resonance, increasing how much light reaches the monitor and masking much of the loss. Raising the deep-scan threshold to 97% started a scan at the drop in a threshold-only replay, but it recovered 0/8 final locks and also started scans during traffic squelch.

The new path looks for a coherent drop across at least six of eight tracking rings. It locates the edge in the existing ADC samples. An edge near the block start uses the block average. For a later edge, the controller gathers about 72 µs of post-edge samples, spanning blocks if needed. This keeps pre-drop samples from diluting the estimate. The earlier block-average prototype ended with 0/8 locks when the step was shifted by 30 or 80 µs in the seed-0 timing tests. The aligned version reached 8/8 at both shifts.

```text
estimated optical scale after / optical scale before
    ≈ (monitor current after / monitor current before)
      × (ring response before / ring response after)
```

The short-term thermal model estimates how much the detuning changed as optical heating fell. For example, if the measured current ratio is 0.96 and the modeled ring response increases by a factor of 1.21, the inferred optical-scale ratio is 0.96 / 1.21 ≈ 0.79. When the estimates agree across rings and the modeled detuning stays on the red flank, the controller updates its optical scale and self-heating model and reseeds the UKF while tracking. This recovered all eight rings at the three tested −1 dB timings. Both power-loss paths require a shared event. A single-wavelength loss remains an open benchmark.

## G26 benchmark results

The matched comparison covers the standalone cases in the [TLC benchmark matrix](../../experiments/tlc/matrix.yaml), the fault and cold-start replays, and two supplemental power-loss cases. The original standalone loss steps occur at 10 ms. The joint case applies the shared −3 dB step at the photodiode-adjacent A1 hot cusp, 65.35 ms into the run.

A final lock requires the assigned wavelength and the benchmark detuning tolerance. The warm tests use a 5 pm tolerance with 1 pm hysteresis. The cold tests use the bundle's 300 pm tolerance with 20 pm hysteresis. RMS is the mean of the per-ring detuning RMS values over the scoring interval. The variant matched stock tuned TLC exactly on all three reported metrics in **26 of 31 cases**, including all 16 thermal corners.

| Case | Final assigned locks, stock → variant | Wrong wavelengths, stock → variant | RMS detuning (pm), stock → variant |
| --- | ---: | ---: | ---: |
| Standalone −1 dB loss | 0/8 → 8/8 | 0 → 0 | 59.31 → 2.95 |
| Standalone −3 dB loss | 0/8 → 7/8 | 6 → 0 | 3,086.06 → 126.64 |
| Photodiode-adjacent A1 | 2/8 → 7/8 | 5 → 0 | 2,203.10 → 11.36 |
| −3 dB during photodiode-adjacent A1 | 0/8 → 0/8 | 7 → 4 | 2,996.63 → 1,708.11 |
| Eight-world cold campaign | 0/64 → 0/64 | 36 → 36 | 3,142.02 → 3,125.25 |

The standalone −1 dB result held across nine runs with three step timings and three noise seeds. The variant held seven locks with zero wrong wavelengths in all three standalone −3 dB runs and all five standalone photodiode-adjacent A1 runs. Slow-thermal local A1 matched stock under both priors across three seeds.

The joint fade and photodiode-heating case still recovered zero assigned wavelengths. Its ring 0 peak error increased from 5,108.82 to 5,139.53 pm even as bank-average RMS fell. The cold-start campaign also finished with zero assigned locks.
