# Where does the simulated heat response come from?

For the G26 experiment, measurements anchor the three-pole thermal response. An offline finite-element study separately predicted how heat from a ring, driver or heater spreads through a layered chip. It saved six reduced models covering three heater geometries and two silicon-film thicknesses. Two layers of checking matter when interpreting those results. [Running thermal model](../../mrm/plant/thermal.py) · [Thermal equations and device evidence](../guide/evidence/main.pdf)

| Question | What the check found |
| --- | --- |
| Does the mesh solve a known heat problem? | A coarse repeat compared a uniform layered stack against its analytic solution. For the heated ring and heater annulus the largest relative error was below 0.125% across the reported points. For an observer 50 µm away at 1 MHz the discrepancy was nearly 100% of that tiny response, about 0.000285% of the heated ring's steady response. Accuracy depends on what and where you measure. [Layered calculation](../../mrm/params/extraction/heat_study/layered_check.py) |
| Can one ring's calculated response predict a whole bank? | Combining the individual responses gave a maximum discrepancy of 13.89% against a modeled eight-ring bank. The acceptance limit was 10%. The saved study therefore supports a sensitivity check. The worked G26 run uses the measurement-anchored response. [Eight-ring result](../../mrm/data/extracted/thermal_rom_inring_noundercut_160.json) |
| Does the simulated heater match a measured heater? | Three of the four imec targets with numerical acceptance tests missed tolerance. For example the model predicted a heater rise time of 1.13 µs against 5 µs. The imec structure and G26 have different geometries. [Target-by-target results](../KNOWN_ISSUES.md#how-much-confidence-should-i-place-in-a-heating-transient) |

## Repeat the layered check

Run this from the repository root with the extraction dependencies installed. It writes the complete comparison to `runs/thermal-check/crosscheck_analytic.json`. Each row identifies the observation site, frequency, complex heat response in K/W and error. The coarse setting reproduces the first row of the table. A full mesh-convergence study takes longer. [Solver settings](../../mrm/params/extraction/heat_study/settings.py)

```sh
.venv/bin/python tools/memguard.py --heavy -- .venv/bin/python -m mrm.params.extraction.thermal_fem \
  --family inring_noundercut --film 160 --stage analytic --quick --out runs/thermal-check
```

## Repeat the bank comparison

Use the same command with `--stage 3d`. Choose a new output directory. The file `crosscheck_3d.json` contains each driven ring, each neighboring ring and their largest difference over the 10 ns to 10 ms step response. With `--quick` the solver uses three rings and a coarser mesh. Remove `--quick` for the eight-ring comparison and the separate study of silicide heater arcs. The bank and the arcs are solved afresh. Earlier versions could reuse a previous result after the solver or its inputs had changed. [Bank calculation](../../mrm/params/extraction/heat_study/bank_check.py) · [Original mesh settings and memory use](../../archive/docs/handoff/extract_thermal.md)

On revision `1b01489`, a fresh solve reproduced the saved 13.89% discrepancy. It drove rings 0 and 3 separately and compared the seven other rings for each drive. The largest difference came from heating ring 0 and watching ring 2, 100 µm away. After a unit power step, the full bank settled at 8.09 K/W there. The single-ring model predicted 9.39 K/W. The 13.89% figure uses the largest difference over time divided by that 9.39 K/W reference. The acceptance limit is 10%. The comparison tests two models of the same assumed geometry. A G26 measurement would be needed to establish the actual crosstalk on that chip. [Original eight-ring data](../../mrm/data/extracted/thermal_rom_inring_noundercut_160.json)

To inspect the six shipped response files, run `.venv/bin/python -m pytest -q tests/verification/test_thermal_rom.py -m 'not slow'`. [Saved response files](../../mrm/data/extracted/)
