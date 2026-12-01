# How much can I trust this result?

If a run gives a surprising number, first repeat the run with its saved inputs. Then find a comparison with a device measurement for the quantity you care about. These answer two different questions. The drive-pulse example reproduces exactly in the same numerical environment. Its predicted modulation depth still has a substantial hardware discrepancy. [Worked experiment](guide/experiment/main.pdf) · [Model evidence](guide/evidence/main.pdf)

## How well does the model predict optical modulation?

The G26 measurement labelled **VAL-4c** gives a spread of 0.9 dB in relative optical modulation amplitude. The measurement replica predicts 3.233 dB with the nominal ring and 3.234 dB with 7 GHz of resonance splitting. Both predictions overstate how much the modulation varies. Of eight held-out targets from VAL-2a through VAL-5, only VAL-3b fell inside its tolerance at either splitting. For VAL-4a and VAL-4b the model never reached the measured −3 dB modulation level between 1 and 4 V. It therefore produced no crossing voltage for either target. The worked sweep shows the sensitivity to a borrowed device parameter. G26's actual splitting remains unknown. [Targets and measurement conditions](../mrm/validation/targets/validation.yaml) · [Replica calculations](../mrm/validation/replicas.py)

## How much confidence should I place in a heating transient?

The running model uses a thermal response anchored to measurements. G26's package and its paths between rings are uncertain. For example, the nominal preset borrows nearest-neighbor coupling from a naturally cooled device. A model with a temperature-controlled package sheds heat differently. The crosstalk test compares the predictions for those two conditions. [Crosstalk comparison](../tests/closure/test_thermal_crosstalk.py) · [Package evidence](handoff/extract_thermal.md)

The separate finite-element study predicts how quickly a published imec heater and waveguide warm up. The table gives the time to reach 63% of the final temperature rise and the steady wavelength shift per unit heater power. All four results below were checked against their saved targets on December 1, 2026. [Saved FEM calculation](../mrm/data/extracted/thermal_val8_imec.json) · [Reproduction tests](../tests/validation/test_thermal_replication.py)

| Measurement | Published | FEM | Allowed difference | Result |
| --- | ---: | ---: | ---: | --- |
| VAL-8a, heater response time | 5 µs | 1.13 µs | 30% | Too fast |
| VAL-8b, waveguide response time | 10 µs | 3.12 µs | 30% | Too fast |
| VAL-8c, heater efficiency without undercut | 222 pm/mW | 291 pm/mW | 25% | Too high |
| VAL-8d, heater efficiency with full undercut | 843 pm/mW | 676 pm/mW | 30% | Within tolerance |

The separate eight-ring FEM check also missed its acceptance limit. Its largest specified discrepancy was 13.89%, against a 10% limit. You can inspect exactly which quantity was compared in the saved bank calculation. [Eight-ring response](../mrm/data/extracted/thermal_rom_inring_noundercut_160.json)

## What does the A3 laser sweep move?

A3 scans the laser past a ring. During its rising ramp, the default “heating” direction moves a 1310 nm reference line to 1306 nm in 80 ms. The die temperature stays under the thermal model's control. Every selected line receives the same frequency shift, so a line starting at a different wavelength travels a slightly different distance in nanometers. Earlier runs used a constant frequency ramp and fell about 12 pm short at the reference line. In the corrected A3 acceptance run, peak lock error reached 14.019 pm against a 5 pm target. The line assignment, resonance-order and bit-error criteria passed. [Run this experiment](../experiments/acceptance/a3_laser_sweep.yaml) · [Sweep definition](../mrm/scenarios/disturbances/laser.py) · [Wavelength check](../tests/verification/test_scenarios.py)

## Can a short run establish a bit error rate?

The worked pulse scores 7 ms of traffic. Ring 0 sends 350 million simulated bits and the receiver predicts 50 million errors, giving a mean bit error rate (BER) of 0.142857. The separate window statistic needs a full two-second interval that contains traffic. This run has zero complete windows, so its largest window BER is unavailable. Older result files could show zero in that field. The saved-run replay shows the mean and the window reading separately under **Bit errors for this ring**. The A4 soak now requires a window with traffic on every lane to pass its windowed BER check. [Worked pulse](../experiments/worked/pulse.yaml) · [A4 criterion](../experiments/acceptance/a4_soak.yaml) · [Independent tick-by-tick check](../mrm/sim/scoring/full_trace.py)

## Can I use the bit counts to study a particular data pattern?

At a requested one-bit fraction of one half, the model counts the actual repeating PRBS7, PRBS9, PRBS15 and PRBS23 patterns. With a PRBS pattern selected, it draws a random ones count for each PRBS31 window and for windows at an intermediate density other than one half. A fully idle or fully active window gives the exact count. The PRBS31 result can describe average traffic, but it cannot identify which bits in that sequence caused an excursion. [Counting equation](../mrm/plant/traffic/transmission.py) · [Pattern checks](../tests/verification/test_datapath.py)

## Does a faster soak reproduce the temperature peak?

In a 12 ms triangular soak from 25 °C to 25.001 °C, the scenario input sampled every millisecond sees the peak at real time and at 6× speed. At 4× speed the peak falls between samples. The largest recorded temperature is 25.000667 °C. The experiment now compares the requested speed with real time and records the tested speeds in `convergence.json`. When supplying a saved comparison, choose one that includes your speed. Removing `experiment.convergence_certificate` runs the comparison for your setup. [Reproduce the sampling example](../tests/verification/test_scenario_authoring.py) · [Metrics and tolerances](../mrm/scenarios/convergence.py)

A saved compression comparison identifies the model package, numerical backend, resolved device and seeds. If you edit a controller in a separate Python package while keeping its import name, its file contents are outside this fingerprint. Run a fresh convergence comparison after changing an external controller. [Inputs covered by the checksum](../mrm/sim/records/identity.py)

## What can a final “locked” indicator hide?

In the worked pulse, ring 0 ends locked even though its modulation fell to zero for 2 ms. In a separate steady tracking check, all eight rings reported lock, yet ring 7 reached 4.535 pm error against the 3 pm limit. The acquisition check on the same nominal device passed. To see how far your ring moved, select its world and inspect the trace over the scoring interval. [Acquisition check](../tests/verification/test_ctrl_a_pi.py) · [Steady tracking check](../tests/verification/test_ctrl_a_midrange.py) · [Read the replay](../webviz/README.md)

## Which saved results still describe my run?

- **Calibration and validation.** The bundled calibrated presets and full validation reports identify their source revisions. Their fits predate later changes to the plant. Use the reports to find a target ID, its protocol and uncertainty. To calculate new measurement predictions for G26, run `.venv/bin/mrm report --preset g26 --recompute predictions`. This updates the prediction cache and report. Other sections keep their own calculation dates. The report flags changed model inputs and older results that lack a complete input record. [Fit record](handoff/calibration.md) · [Validation targets and results](VALIDATION.md)
- **Numerical reproduction.** On Apple Silicon, disabling JIT compilation for the warm-start comparison changed recorded ring temperatures by up to 6.82 × 10⁻¹³ K. Actuator and monitor codes matched. A quarter-ring propagation angle of 0.6640081096025057 radians gave a one-step difference in the floating-point sine between the compiled combined sine/cosine routine and Python. A 90-digit sine calculation rounded to the Python result. The exact-replay check across those backends remains open. Record the numerical environment when reproducing a trace. [Reproduction check](../tests/verification/test_experiment_runs.py)
- **Compressed soak recording.** In the extended test run, the largest ring detuning over the soak was 126.44559 pm. The historical recording contains 126.44497 pm. The per-ring maxima differ by up to 0.00950 pm. The golden test checks exact replay and reports this difference. Both numbers are simulated. [Golden cases and run commands](../tests/golden/README.md)
- **Controller recording.** The original four-millisecond G26 recording reproduced exactly at its source revision (`7b74c22`). Its commands still replay exactly when the controller receives the saved observations. Running the current nominal plant with the original stimulus changes 12,697 of 98,400 observation words. At tick zero the first recorded heater command was 34,802 counts and the repeat gave 34,800. The nominal electronics now use zero random manufacturing error. A previous comparison, before this correction, documented another difference at tick 10 (`3e46554`). [Recording and reproduction command](../tests/golden/README.md) · [Replay and plant checks](../tests/verification/test_vectors.py)
- **Scenario overrides in older runs.** A run could record a dotted override such as `--set scenario.params.residual_swing=0.25` and still apply the whole option map from the original YAML. In the worked pulse this gave zero optical modulation at 7 ms. With the quarter-swing override applied, the recorded value is 0.060881. When using an older run with a scenario override, check the actual response and model revision. [Worked example](guide/experiment/main.pdf) · [Override check](../tests/verification/test_scenarios.py)
- **Older experiments.** Acceptance tables, the historical A4 soak, controller surveys and several optical and thermal estimates belong to specific revisions. The original review preserves all 51 numbered issues, including the shifted resonance orders, supply limits, heater range under A1/A2 and the assumptions behind the fits. Check those conditions before carrying a historical conclusion into a new experiment. [Numbered review with evidence](../archive/docs/model_review_2026_10.md) · [Open measurement questions](QUESTIONS_FOR_LIGHTMATTER.md)

To find the last test result on this checkout, run `.venv/bin/python tools/test_results.py VAL-8c`. Each result includes the timestamp, outcome and test identifier. [Find and rerun a check](../tests/README.md)
