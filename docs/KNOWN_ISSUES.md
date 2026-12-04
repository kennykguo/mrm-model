# How much can I trust this result?

If a run gives a surprising number, first repeat the run with its saved inputs. Then find a comparison with a device measurement for the quantity you care about. These answer two different questions. The drive-pulse example reproduces exactly in the same numerical environment. Its predicted modulation depth still has a substantial hardware discrepancy. [Worked experiment](guide/experiment/main.pdf) · [Model evidence](guide/evidence/main.pdf)

## How well does the model predict optical modulation?

The G26 measurement labelled **VAL-4c** gives a spread of 0.9 dB in relative optical modulation amplitude. The measurement replica predicts 3.233 dB with the nominal ring and 3.234 dB with 7 GHz of resonance splitting. Both predictions overstate how much the modulation varies. Repeating the eight targets from VAL-2a through VAL-5 on the preset for each measured generation gave one pass, VAL-3b on the G25 bench. For VAL-4a and VAL-4b the model never reached the measured −3 dB modulation level between 1 and 4 V. It therefore produced no crossing voltage for either target. The worked sweep shows the sensitivity to a borrowed device parameter. G26's actual splitting remains unknown. [Targets and measurement conditions](../mrm/validation/targets/validation.yaml) · [Replica calculations](../mrm/validation/replicas.py)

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

## What does the laser wavelength sweep laser sweep move?

laser wavelength sweep scans the laser past a ring. During its rising ramp, the default “heating” direction moves a 1310 nm reference line to 1306 nm in 80 ms. The die temperature stays under the thermal model's control. Every selected line receives the same frequency shift, so a line starting at a different wavelength travels a slightly different distance in nanometers. Earlier runs used a constant frequency ramp and fell about 12 pm short at the reference line. In the corrected laser wavelength sweep acceptance run, peak lock error reached 14.019 pm against a 5 pm target. The line assignment, resonance-order and bit-error criteria passed. [Run this experiment](../experiments/acceptance/laser_wavelength_sweep.yaml) · [Sweep definition](../mrm/scenarios/disturbances/laser.py) · [Wavelength check](../tests/verification/test_scenarios.py)

## How can I check an offline thermal mesh?

Give the whole mesh a uniform 1 K temperature rise. There is then no internal temperature gradient, so total heat loss through the bottom contact should equal its conductance per square metre times its exposed area. A fine layer near a sink at −775 µm exposed a bug in how the solver found that face. On the test meshes it counted about three times the expected heat loss for an annulus and four times for a box. Both now give the expected heat loss. This test checks the boundary calculation. The eight-ring comparison still sets the limit on using these offline models in an experiment. [Heat-flow check](../tests/verification/test_thermal_rom.py) · [Eight-ring result](ARCHITECTURE.md)

The mesh study repeats each calculation at finer spacings to estimate how much the result still changes. A missing value on any level now stops the comparison. If only the last two values agree, the estimate retains the preceding change. Rechecking 15 quantities in each of the six saved thermal studies gave the same estimates. [Mesh calculation](../mrm/params/extraction/heat_study/convergence.py) · [Grid refinement method](https://www.grc.nasa.gov/www/wind/valid/tutorial/spatconv.html)

## Can a short run establish a bit error rate?

The worked pulse scores 7 ms of traffic. Ring 0 sends 350 million simulated bits and the receiver predicts 50 million errors, giving a mean bit error rate (BER) of 0.142857. The separate window statistic needs a full two-second interval that contains traffic. This run has zero complete windows, so its largest window BER is unavailable. Older result files could show zero in that field. The saved-run replay shows the mean and the window reading separately under **Bit errors for this ring**. The thermal soak soak now requires a window with traffic on every lane to pass its windowed BER check. [Worked pulse](../experiments/worked/pulse.yaml) · [thermal soak criterion](../experiments/acceptance/thermal_soak.yaml) · [Independent tick-by-tick check](../mrm/sim/scoring/full_trace.py)

## Can I use the bit counts to study a particular data pattern?

At a requested one-bit fraction of one half, the model counts the actual repeating PRBS7, PRBS9, PRBS15 and PRBS23 patterns. With a PRBS pattern selected, it draws a random ones count for each PRBS31 window and for windows at an intermediate density other than one half. A fully idle or fully active window gives the exact count. The PRBS31 result can describe average traffic, but it cannot identify which bits in that sequence caused an excursion. [Counting equation](../mrm/plant/traffic/transmission.py) · [Pattern checks](../tests/verification/test_datapath.py)

## Does a faster soak reproduce the temperature peak?

In a 12 ms triangular soak from 25 °C to 25.001 °C, the scenario input sampled every millisecond sees the peak at real time and at 6× speed. At 4× speed the peak falls between samples. The largest recorded temperature is 25.000667 °C. The experiment now compares the requested speed with real time and records the tested speeds in `convergence.json`. When supplying a saved comparison, choose one that includes your speed. Removing `experiment.convergence_certificate` runs the comparison for your setup. [Reproduce the sampling example](../tests/verification/test_scenario_authoring.py) · [Metrics and tolerances](../mrm/scenarios/convergence.py)

A saved compression comparison identifies the model package, numerical backend, resolved device and seeds. If you edit a controller in a separate Python package while keeping its import name, its file contents are outside this fingerprint. Run a fresh convergence comparison after changing an external controller. [Inputs covered by the checksum](../mrm/sim/records/identity.py)

## What can a final “locked” indicator hide?

In the worked pulse, ring 0 ends locked even though its modulation fell to zero for 2 ms. In a separate steady tracking check, all eight rings reported lock, yet ring 7 reached 4.535 pm error against the 3 pm limit. The acquisition check on the same nominal device passed. To see how far your ring moved, select its world and inspect the trace over the scoring interval. [Acquisition check](../tests/verification/test_ctrl_a_pi.py) · [Steady tracking check](../tests/verification/test_ctrl_a_midrange.py) · [Read the replay](../webviz/README.md)

## Why did the peaks change in three historical runs?

The earlier nominal device drew random manufacturing errors for its converters and thermometers. Today's nominal device uses the specified values with zero random fabrication error. To measure what this changes, we repeated each case on revision `1b01489` with the original draws restored. All three runs kept resonance splitting at its historical value of 0 GHz. [Golden cases and conditions](../tests/golden/README.md)

Each entry is a peak absolute detuning in picometres. The first two rows follow ring 0 with the fixed-point controller. The last row takes the largest peak across all eight rings with the soak controller.

| Run | Historical recording | Current nominal device | Current model with original hardware draws |
| --- | ---: | ---: | ---: |
| Static, ring 0 | 120.99361 | 120.97883 | 120.99361 |
| Nearby heater cycle, ring 0 | 572.25548 | 572.25164 | 572.25548 |
| Compressed temperature soak, whole bank | 126.44497 | 126.44559 | 126.44498 |

Restoring the draws explains the two ring-0 peaks to the precision shown. In the soak, the difference in the whole-bank peak shrank from 0.000619 to 0.00000288 pm. Individual ring peaks still differed by up to 0.00405 pm after restoring the draws. All three exact-replay tests still fail. These comparisons show how the simulation changed. [Hardware measurements](VALIDATION.md)

The short static and nearby heater cycle recordings also reported a worst-window bit error rate of zero. Neither ran long enough to complete a two-second observation window. The current result reads “unavailable.” [Window calculation](../mrm/sim/scoring/results.py)

## Which saved results still describe my run?

- **Calibration and validation.** The bundled calibrated presets and full validation reports identify their source revisions. Their fits predate later changes to the plant. Use the reports to find a target ID, its protocol and uncertainty. To calculate new measurement predictions for G26, run `.venv/bin/mrm report --preset g26 --recompute predictions`. Open `runs/model-validation-results/g26/report.md` for the new result. Other sections keep their own calculation dates. The report flags changed model inputs and older results that lack a complete input record. [Fit record](handoff/calibration.md) · [Validation targets and results](VALIDATION.md)
- **Numerical reproduction.** On Apple Silicon at revision `1b01489`, disabling JIT compilation for the 0.3 ms warm-start comparison changed the recorded mean ring temperatures by up to 6.25 × 10⁻¹³ K. The recorded heater and monitor codes matched exactly. A quarter-ring propagation angle of 0.6640081096025057 radians gave a one-step difference in the floating-point sine between the compiled combined sine/cosine routine and Python. A 90-digit sine calculation rounded to the Python result. The exact-replay check across those backends remains open. Record the numerical environment when reproducing a trace. [Reproduction check](../tests/verification/test_experiment_runs.py)
- **Controller recording.** The original four-millisecond G26 recording reproduced exactly at its source revision (`7b74c22`). Its commands still replay exactly when the controller receives the saved observations. Running the current nominal plant with the original stimulus changes 12,697 of 98,400 observation words. At tick zero the first recorded heater command was 34,802 counts and the repeat gave 34,800. The nominal electronics now use zero random manufacturing error. A 400-edge repeat before and after splitting the controller arithmetic produced identical observation words, actuator words, ticks and write flags. A previous comparison, before this correction, documented another difference at tick 10 (`3e46554`). [Recording and reproduction command](../tests/golden/README.md) · [Replay and plant checks](../tests/verification/test_vectors.py)
- **Monitor scores in older runs.** An earlier calculation used only complete recording windows to measure the worst current change. In a 10.003 ms experiment with all lasers switched off in the final tick, it reported a 0.035% drop on ring 0. The one-tick trace showed a 99.99% drop. The current score includes every simulated endpoint after the actual scoring start. A plotted trace can still end one or more ticks before the run ends. [Calculation](../mrm/sim/experiments/reference.py) · [Last-tick comparison](../tests/verification/test_experiment_runs.py)
- **Scenario overrides in older runs.** A run could record a dotted override such as `--set scenario.params.residual_swing=0.25` and still apply the whole option map from the original YAML. In the worked pulse this gave zero optical modulation at 7 ms. With the quarter-swing override applied, the recorded value is 0.060881. When using an older run with a scenario override, check the actual response and model revision. [Worked example](guide/experiment/main.pdf) · [Override check](../tests/verification/test_scenarios.py)
- **Older experiments.** Acceptance tables, the historical thermal soak soak, controller surveys and several optical and thermal estimates belong to specific revisions. The original review preserves all 51 numbered issues, including the shifted resonance orders, supply limits, heater range under nearby heater cycle/periodic heater ramp and the assumptions behind the fits. Check those conditions before carrying a historical conclusion into a new experiment. [Numbered review with evidence](../archive/docs/model_review_2026_10.md) · [Open measurement questions](QUESTIONS_FOR_LIGHTMATTER.md)

To find the last test result on this checkout, run `.venv/bin/python tools/test_results.py VAL-8c`. Each result includes the timestamp, outcome and test identifier. [Find and rerun a check](../tests/README.md)
