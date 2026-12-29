# Describe a device

A device file, also called a preset, lists the properties of the chip. Start from the default device, the Lightmatter 2026 eight-ring transmitter, and change what differs.

## Change one value

This device is the default device with its resonances split by 7 GHz:

```yaml
extends: lightmatter_2026_eight_ring_transmitter
meta: {kind: preset, name: my_ring_bank}
ring:
  optics:
    backscatter_splitting_ghz:
      value: 7.0
      provenance: assumed
      generation: none
      source: MODEL
      note: "Sensitivity case. No splitting measurement exists for this device."
```

| Line | Meaning |
| --- | --- |
| `extends` | Start from this device |
| `value` | The number, in the unit at the end of the name: GHz here |
| `provenance` | How you know it. [Labels](TRACE-A-NUMBER.md#evidence-labels) |
| `generation` | Which hardware it describes, or `none` |
| `source` | A key from the [source list](../../mrm/params/sources.yaml). `MODEL` means this project's own assumption. |

A working example to copy: [walkthrough-device.yaml](../../experiments/walkthrough-device.yaml)

## Validate the file

```sh
.venv/bin/mrm params validate experiments/walkthrough-device.yaml
```

```sh
.venv/bin/mrm params explain experiments/walkthrough-device.yaml ring.optics.backscatter_splitting_ghz
```

The first finds missing or misspelled settings. The second shows one value with its evidence.

## Override a value for one run

A quick test needs no new file. Change the value in the run command:

```sh
.venv/bin/mrm run experiments/walkthrough-pulse.yaml --set ring.optics.backscatter_splitting_ghz=7
```

Some values have named alternatives, each with its own evidence. Choose one with `--alt`.

## Over-specified values

Radius, group index and resonance spacing describe the same round trip, so any two fix the third. If you give all three and they disagree, loading fails, unless you state a tolerance. With a tolerance, the value with the weakest evidence gives way.

## Vary the device

| To find out | Setting |
| --- | --- |
| What happens on the nominal chip (stated values, no random variation) | `experiment.uncertainty: nominal` and `experiment.variation: off` |
| Whether one doubtful number changes the conclusion | `experiment.kind: sweep` with a list of values |
| How much the unknowns of the design matter | `uncertainty` entries. One draw for the whole chip. |
| How much manufacturing errors matter | `variation` entries. Each gives a spread shared by the chip and, optionally, one for each ring. |

### How a manufacturing error is applied

Each draw below is a random number with mean 0 and variance 1.

| Kind of error | Value used |
| --- | --- |
| Additive | `base + die_sigma * die_draw + local_sigma * local_draw` |
| Log scale | `base * exp(die_sigma * die_draw + local_sigma * local_draw)` |
| Fractional, per ring | `base * (1 + rel_sigma * local_draw) * exp(die_sigma * die_draw)` |

In a file, `local_sigma` is written `ring_sigma` or `line_sigma`.

Nearby rings tend to have similar errors. With `corr_length_um: 50`, two rings 30 µm apart have a correlation of exp(−30/50) ≈ 0.55.

Values outside their allowed range are clipped, and the fraction clipped is reported.

## Use a saved solver result

```yaml
from: extracted/modes_rib160.json:n_g
```

This reads the group index from a saved table. The loader checks the table's checksum first. [How tables are made](RERUN-A-SOLVER-STUDY.md)

## Add a thermometer

List it under `temp_sensors` with a name and position. Its reading appears as `temp.<name>`. Unless you say otherwise it has 12 bits, steps of 0.0625 °C, and one reading each millisecond that arrives a millisecond late.

## Inspect chips in Python

```python
from mrm import params

device = params.io_load_device("lightmatter_2026_eight_ring_transmitter")
bank = params.assembly_device_worlds(device, batch=4, seeds=7, uncertainty="sample", variation="sample")
one = bank.helper_select_world(2)
print(one.optics.lambda_res_cold_m[0] * 1e9)  # unheated resonance of each ring of chip 2, in nm
```

Chip `b` of a batch uses the base seed plus `b`, so you can recreate one chip alone. The exception is Latin hypercube sampling, which spreads its draws over the whole batch: recreate the full batch instead.

**See also:** [every allowed setting](../reference/PARAMETER-KEYS.md) · [default values](../reference/PARAMETER-VALUES.md) · [how chips are built](../../mrm/params/realization/README.md)
