# Rerun a solver study

Some device values come from field calculations done in advance. A normal run reads the saved tables and never solves them again. This page shows how to repeat one.

Each saved table has a partner file ending in `.sidecar.json`, which records the shape, materials, mesh and checks behind it. [Saved tables](../../mrm/data/extracted/)

## Installation

Install the extra solvers first:

```sh
.venv/bin/python -m pip install -e '.[extract]'
```

The commands below start with a memory guard, because the larger meshes can fill a laptop's memory.

## Waveguide modes: how light travels in the waveguide

**What it gives:** the effective and group index, and how far the resonance moves per degree. For the assumed waveguide this is 65.075 pm/K at 25 °C.

```sh
.venv/bin/python tools/memguard.py --heavy -- .venv/bin/python -m mrm.params.extraction.modes \
  --quick --study no --xsec strip400x200 --out runs/mode-check
```

This quick example solves a 400 × 200 nm strip, which is not the default shape. The default is `rib160`.

**How far to trust it:** the calculation is precise for the shape it is given, but the real shape is not published. A separate check of a whole ring with a time-domain solver moved by several nanometres as its grid was refined, so it cannot confirm small shifts. [Solver comparison](../research/05_TOOLS.md)

## Couplers: how light crosses between waveguides

**What it gives:** the fraction of light that crosses each gap, and how that changes with wavelength and gap width.

Crossing also changes the phase of the light that stays in the ring. The model adds this coupler phase to the travel phase, so a resonance occurs where their sum is a whole number of turns. [Coupler calculation](../../mrm/params/extraction/README.md)

## Heat response: how heat spreads

**What it gives:** how quickly heat from each source reaches each ring. Six versions are saved, covering three heater designs and two silicon thicknesses.

**Normal runs do not use these tables.** They use heat speeds taken from published measurements, because the field calculation missed its own checks:

| Check | Result | Limit |
| --- | --- | --- |
| Simple layered block against the exact answer | Within 0.125% at the heated ring | |
| One ring's response used to predict eight rings | 13.89% error | 10% |
| A published heater from another group | Three of four measurements missed | [Details](../results/KNOWN-LIMITATIONS.md#heat-speeds-are-not-validated) |

Repeat the layered block:

```sh
.venv/bin/python tools/memguard.py --heavy -- .venv/bin/python -m mrm.params.extraction.thermal_fem \
  --family inring_noundercut --film 160 --stage analytic --quick --out runs/thermal-check
```

For the eight-ring check, change `--stage analytic` to `--stage 3d` and remove `--quick`. The largest error comes from heating ring 0 and watching ring 2, 100 µm away. The full calculation gives 8.09 K/W there and the shortcut gives 9.39 K/W.

## Shape of a single bit

Control runs average over bits. To study one bit, such as how open the eye is or how the ring responds at high frequency, use the [waveform tools](../../mrm/waveform/README.md). They follow the light and voltage within each bit.

```sh
.venv/bin/python -m pytest -q tests/verification/test_waveform.py -k dop853
```

That command checks the waveform calculation against an independent integrator.
