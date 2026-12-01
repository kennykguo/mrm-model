# Where can I check a waveform result?

Use the waveform calculation when the physical question concerns changes within one bit period, such as the shape of an eye opening or how strongly a ring responds at high frequency. A saved lookup table summarizes waveform calculations over a grid. Its sidecar records the grid, source assumptions and verification results. [Waveform modules](../../mrm/waveform/) · [Table and source metadata](../../mrm/data/extracted/waveform_lut_nrz.json)

| Question | Check |
| --- | --- |
| Does a time step reproduce the independent differential-equation solution? | Run `.venv/bin/python -m pytest -q tests/verification/test_waveform.py -k dop853`. These tests compare the optical and electrical calculations with an independent integrator. [Numerical comparisons](../../tests/verification/test_waveform.py) |
| Does the predicted bandwidth agree with a device measurement? | The electro-optic bandwidth protocol applies the CAL-10 fit, then evaluates the held-out VAL-3a bandwidth and VAL-3b ratio at their specified conditions. [Measurement tests](../../tests/validation/test_eo_bandwidth.py) · [Target values](../../mrm/validation/targets/validation.yaml) |

The [original waveform study](../../archive/docs/handoff/waveform.md) records driver-edge assumptions, the grid limits of the lookup table, convergence tests and model discrepancies. The [experiment guide](../guide/experiment/main.pdf) explains how to read a modulation signal recorded on the slower plant clock.
