# Golden traces and golden vectors

Saved simulation results that the tests compare against on every run. These tests block CI.

- **Golden traces** answer one question: has a code change altered the simulated device that earlier controller results were scored on?
- **Golden vectors** fix the exact input and output streams of the fixed-point proportional-integral (PI) controller, so its C and Verilog versions can be checked bit for bit.

File and preset names use `lightmatter_2026_eight_ring_transmitter`, the short alias of the default device (the Lightmatter 2026 eight-ring transmitter).

## Quick start

```sh
.venv/bin/mrm golden                       # rerun every case and compare (exit 1 on a difference)
.venv/bin/mrm golden --list
.venv/bin/mrm golden --update --case lightmatter_2026_eight_ring_transmitter__static --reason "why the simulated device changed"
```

## Golden traces

Files are named `<preset>__<scenario>.npz`. Each stores one array per run and metric, under `<run>/<metric>`. The cases and their conditions are defined in `GOLDEN_CASES`, and `validation_compare_golden` checks a repeat against the stored arrays. [Case definitions and comparison](../../mrm/control/cli.py)

| File | Scenario | Controllers run |
| --- | --- | --- |
| `lightmatter_2026_eight_ring_transmitter__static.npz` | Static lock, 25 degC, 20 ms | `open_loop`, `pi_lock_c`, `fxp_pi` |
| `lightmatter_2026_eight_ring_transmitter__a1_slide10_aggressor.npz` | The fast nearby heater cycle, one period from the cool minimum | `open_loop`, `pi_lock_c`, `fxp_pi` |
| `lightmatter_2026_eight_ring_transmitter__soak_compressed.npz` | The compressed thermal soak: one 20.3 min cycle 33 -> 108 -> 33 degC at time compression 100 (12.18 s), automatic substeps, scored from 5 ms | `pi_lock_c` only. Pytest marks the case `slow`. |

The soak case is the compression-100 point of the convergence experiment that validated that compression. A compressed result needs agreement at compression 1, 10 and 100, and the experiment covered only `pi_lock_c`.

### Conditions shared by every case

- The nominal device, seeds 0, one simulated bank.
- Heaters start at the steady-state lock codes with the thermal state settled.
- Fixed 1 us ticks, except the soak (automatic).
- The static and nearby-heater cases build their scenario by registry name with no configuration defaults. The bias is not driven and sits at the bias converter's initial 1.0 V.
- The soak takes the scenario of its configuration (`scenario: config`, as an experiment file does), with the bias at 1.05 V.
- These recordings assume zero resonance splitting, and the cases request it explicitly. The current preset also records a 7 GHz estimate for a sensitivity comparison.

Other changes can still affect the comparison. For example, the nominal device now has zero random hardware errors, and the worst-window bit error rate needs a complete observation window. [Results of repeating these recordings](../../docs/results/KNOWN-LIMITATIONS.md#peak-changes-in-three-saved-runs)

### Updating a trace

A file changes only through `mrm golden --update --reason ...`, which prints one changelog line per changed file. `test_golden.py::test_every_golden_file_is_in_the_changelog` fails until [docs/reference/CHANGELOG.md](../../docs/reference/CHANGELOG.md) contains each file's data hash. Never edit a file by hand: `io_load_golden` checks the hash.

## Golden vectors

`vectors/fxp_pi__lightmatter_2026_eight_ring_transmitter__aggressor_square.npz` holds the observation and action streams (flat `int64` arrays) of `mrm.control.fxp.FxpPi` on the nominal device. The disturbance is a square-wave nearby heater: 0.05 W at the default heater site, period 2 ms, phase 1 ms. The recording covers 4 ms (400 controller updates) from a settled warm start.

Only the `.npz` is committed. The hex files for Verilog's `$readmemh` are generated from it:

```sh
.venv/bin/mrm vectors hex tests/golden/vectors/fxp_pi__lightmatter_2026_eight_ring_transmitter__aggressor_square.npz --out /some/dir/fxp_pi
.venv/bin/mrm vectors replay tests/golden/vectors/fxp_pi__lightmatter_2026_eight_ring_transmitter__aggressor_square.npz
```

The second command replays the recording through the compiled `FxpPi` controller.

### Regenerating the vectors

`tests/verification/test_vectors.py` checks that the current model still produces the committed file. Regenerate only with a changelog line that names the new file's sha256: the first 12 hex digits of `vectors.io_load_vectors(path).io_array_checksum()`. `test_golden.py::test_every_golden_file_is_in_the_changelog` checks it.

```sh
.venv/bin/mrm vectors record --preset lightmatter_2026_eight_ring_transmitter --override ring.optics.backscatter_splitting_ghz=0 --scenario aggressor_direct \
    --scenario-params '{"waveform": "square", "power_w": 0.05, "period_s": 0.002, "duty": 0.5, "phase_s": 0.001}' \
    --controller mrm.control.fxp:FxpPi --duration-s 4e-3 --out <dir>/fxp_pi__lightmatter_2026_eight_ring_transmitter__aggressor_square
# then copy <dir>/fxp_pi__lightmatter_2026_eight_ring_transmitter__aggressor_square.npz here
```

### Tests that use the vectors

| Test | What it checks |
| --- | --- |
| `tests/verification/test_vectors.py` | Replays, and that the model still produces the file |
| `tests/verification/test_bridge_c.py` | The C version of the controller |
| `tests/hdl/` | The Verilog version, simulated with Icarus Verilog |
