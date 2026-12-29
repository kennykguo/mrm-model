# Comparison with hardware

**One of eight reserved measurements came out within its allowed error.** The simulator is useful for comparing controllers with each other. It does not yet predict how a real chip will perform.

These eight were set aside before any fitting. They were simulated on 1 December 2026, each on the model of the device that was actually measured.

## The results

| What was measured | Device | Measured | Simulated | Allowed error | |
| --- | --- | ---: | ---: | ---: | --- |
| Depth of the resonance dip, 1.4 V on the heater (`VAL-2a`) | 2025 test chip | 18.0 dB | 37.0 dB | 1.5 dB | Too deep |
| The same at 1.5 V (`VAL-2b`) | 2025 test chip | 16.9 dB | 33.4 dB | 1.5 dB | Too deep |
| Modulation bandwidth at 2 V (`VAL-3a`) | 2025 test chip | 35.4 GHz | 45.6 GHz | 3 GHz | Too fast |
| Bandwidth at 2 V divided by bandwidth at 1 V (`VAL-3b`) | 2025 test chip | 1.09 | 1.04 | 0.06 | **Match** |
| Voltage where modulation reaches −3 dB, at 0 °C (`VAL-4a`) | 2026 transmitter | 3.15 V | Never reached | 0.3 V | Miss |
| The same at 105 °C (`VAL-4b`) | 2026 transmitter | 3.40 V | Never reached | 0.3 V | Miss |
| How much modulation varies over temperature and voltage (`VAL-4c`) | 2026 transmitter | 0.9 dB | 3.23 dB | 0.3 dB | Too variable |
| Which side of the peak tolerates more temperature change, heater fixed (`VAL-5`) | 2026 transmitter | Cold side | Hot side | Same side, within 2 °C | Miss |

## What the misses mean for you

**The simulated dip is too deep.** At the bottom of the dip the real chip still passes 1.6% of the light. The model passes 0.02%. Any result that depends on how dark a "zero" can be is optimistic. The optical power used in the measurement and the exact ring layout were not published, so the cause is uncertain.

**The simulated ring is too fast.** The change with voltage is right, but the absolute bandwidth is about 10 GHz too high. This affects the shape of single bits, not slow thermal control.

**Modulation is too weak and too variable.** Even at its best setting the model reaches only about −6 dB, where the real chip reaches −3 dB. Do not read an absolute modulation margin from a simulation.

**The safe side may be wrong.** With the heater fixed, the real chip loses modulation after cooling by 7.6 °C or warming by 4.9 °C. The model says 2.9 °C and 10.7 °C. The published plot is hard to read here and needs a second look.

## Heat

<a id="closure-crosstalk-dynamics"></a>

Normal runs use heat speeds from published measurements on other chips. A separate field calculation of one published heater missed three of four measurements. [Is the heating speed right?](KNOWN-LIMITATIONS.md#is-the-heating-speed-right)

How fast heat travels between rings in the real package is not known. Two published packages give very different answers, and the [crosstalk test](../../tests/closure/test_thermal_crosstalk.py) keeps that disagreement visible.

## Repeat the comparison

```sh
mkdir -p runs/model-validation-results
```

```sh
.venv/bin/python -m mrm.validation.replicas \
  --ids VAL-2a VAL-2b VAL-3a VAL-3b VAL-4a VAL-4b VAL-4c VAL-5 \
  --out runs/model-validation-results/held-out.json
```

For a full report with fresh predictions, run `.venv/bin/mrm report --preset lightmatter_2026_eight_ring_transmitter --recompute predictions` and open `runs/model-validation-results/lightmatter_2026_eight_ring_transmitter/report.md`.

**In the code:** [simulated measurements](../../mrm/validation/measurements/README.md) · [every target and its conditions](../../mrm/validation/targets/README.md)

## Proof that the targets were not changed

The two target files are fingerprinted so that nobody can quietly adjust a target to suit the model. A test compares the files with this table.

<!-- frozen-targets:begin (owned by the target split; the report generator must copy this block verbatim) -->
| file | sha256 | frozen on |
|---|---|---|
| mrm/validation/targets/validation.yaml | `49c8a7f182666f0824dfd00871da86653abeca7a8fc39809f7d99d69831a0f02` | 2026-10-09 |
| mrm/validation/targets/bounds.yaml | `187c9f9404f7be43292d91f3bbc474a0d54e4dc67cdc028d849cc4398386304b` | 2026-10-09 |
<!-- frozen-targets:end -->
