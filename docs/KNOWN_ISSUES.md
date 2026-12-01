# How much can I trust this result?

If a run gives a surprising number, first repeat the run with its saved inputs. Then find a comparison with a device measurement for the quantity you care about. These answer two different questions. The drive-pulse example reproduces exactly in the same numerical environment. Its predicted modulation depth still has a substantial hardware discrepancy. [Worked experiment](guide/experiment/main.pdf) · [Model evidence](guide/evidence/main.pdf)

## How well does the model predict optical modulation?

The G26 measurement labelled **VAL-4c** gives a spread of 0.9 dB in relative optical modulation amplitude. The measurement replica predicts 3.233 dB with the nominal ring and 3.234 dB with 7 GHz of resonance splitting. Both predictions overstate how much the modulation varies. Of eight held-out targets from VAL-2a through VAL-5, only VAL-3b fell inside its tolerance at either splitting. The worked sweep shows the sensitivity to a borrowed device parameter. G26's actual splitting remains unknown. [Targets and measurement conditions](../mrm/validation/targets/validation.yaml) · [Replica calculations](../mrm/validation/replicas.py)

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

## Can I use the bit counts to study a particular data pattern?

At a requested one-bit fraction of one half, the model counts the actual repeating PRBS7, PRBS9, PRBS15 and PRBS23 patterns. With a PRBS pattern selected, it draws a random ones count for each PRBS31 window and for windows at an intermediate density other than one half. A fully idle or fully active window gives the exact count. The PRBS31 result can describe average traffic, but it cannot identify which bits in that sequence caused an excursion. [Counting equation](../mrm/plant/traffic/transmission.py) · [Pattern checks](../tests/verification/test_datapath.py)

## What can a final “locked” indicator hide?

It describes the final state. During a nominal acquisition test all eight rings reported lock by the end, but ring 7 reached −10.23 pm detuning during the run. That check requires every ring to stay above −8 pm. In a separate steady tracking test, ring 7 had a 3.255 pm peak error against a 3 pm limit. Both checks exercise controller test fixtures. For your experiment, select its world and ring and look at the trace during the interval of interest. [Acquisition check](../tests/verification/test_ctrl_a_pi.py) · [Steady tracking check](../tests/verification/test_ctrl_a_midrange.py) · [Read the replay](../webviz/README.md)

## Which saved results still describe my run?

- **Calibration and validation.** The bundled calibrated presets and full validation reports identify their source revisions. Their fits predate later changes to the plant. Use the reports to find a target ID, its protocol and uncertainty. To calculate new measurement predictions for G26, run `.venv/bin/mrm report --preset g26 --recompute predictions`. This updates the prediction cache and report. Other sections keep their own calculation dates. The report flags changed model inputs and older results that lack a complete input record. [Fit record](handoff/calibration.md) · [Validation targets and results](VALIDATION.md)
- **Numerical reproduction.** On Apple Silicon, disabling JIT compilation for the warm-start comparison changed recorded ring temperatures by up to 6.82 × 10⁻¹³ K. Actuator and monitor codes matched. A quarter-ring propagation angle of 0.6640081096025057 radians gave a one-step difference in the floating-point sine between the compiled combined sine/cosine routine and Python. A 90-digit sine calculation rounded to the Python result. The exact-replay check across those backends remains open. Record the numerical environment when reproducing a trace. [Reproduction check](../tests/verification/test_experiment_runs.py)
- **Controller recording.** At the revision that last updated the four-millisecond G26 controller recording (`7b74c22`), rerunning the original experiment reproduced every observation and command, including the full saved checksum. The current controller also replays those recorded inputs exactly. Rerunning the plant produces 1,490 different observation words out of 98,400. The first change is one monitor ADC count at tick 10 (43,509 in the recording and 43,508 in the repeat). The first heater command differs at tick 250. The configuration and controller layout fingerprints match. In a controlled repeat, restoring the historical limit of ten inner heating iterations during warm start still left 1,327 observation words different from the original. That limit alone does not explain the discrepancy. The original file and the fresh run can be compared channel by channel. [Recording and reproduction command](../tests/golden/README.md) · [Replay and plant checks](../tests/verification/test_vectors.py)
- **Older experiments.** Acceptance tables, the historical A4 soak, controller surveys and several optical and thermal estimates belong to specific revisions. The original review preserves all 51 numbered issues, including the shifted resonance orders, supply limits, heater range under A1/A2 and the assumptions behind the fits. Check those conditions before carrying a historical conclusion into a new experiment. [Numbered review with evidence](../archive/docs/model_review_2026_10.md) · [Open measurement questions](QUESTIONS_FOR_LIGHTMATTER.md)

To find the last test result on this checkout, run `.venv/bin/python tools/test_results.py VAL-8c`. Each result includes the timestamp, outcome and test identifier. [Find and rerun a check](../tests/README.md)
