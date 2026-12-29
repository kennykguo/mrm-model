# channel_layout

Describes every sensor and actuator channel between the plant and a controller, and lays those channels out as flat int64 vectors for compiled controllers. [../channels.py](../channels.py) re-exports the public names.

## Files

| File | What it does |
| --- | --- |
| [channel.py](channel.py) | `ChannelSpec`: one channel's name, kind, shape symbols, integer dtype, code range, unit, rate and latency, plus the helpers that turn shape symbols into sizes. |
| [thermometer.py](thermometer.py) | `TempSensorHw`: the nominal converter of one on-die temperature sensor (bits, kelvin per code, temperature at code zero, rate, latency). |
| [hardware.py](hardware.py) | `ChannelHardware` and the v1 channel table. Fills each channel's code range, storage type, scale, rate and latency from the converter settings. |
| [bindings.py](bindings.py) | Gives every actuator channel one owner, controller or scenario, and reports conflicting bindings. |
| [packets.py](packets.py) | `AbiLayout` (the binary layout shared with compiled controllers): fixed channel ids, the offset of each channel in the observation and action vectors, packing and unpacking, and a layout fingerprint. |
| [\_\_init\_\_.py](__init__.py) | Package marker. |

Shape symbols: B worlds, N rings, L laser lines, S temperature sensors, M monitor samples per controller step. Every channel shape starts with B.

## channel.py

| Function | What it computes |
| --- | --- |
| `helper_sample_capacity` | most samples one controller step can receive, for controller period $`P`$ and per-ring ADC period $`A`$ in ticks: $`M = \lceil P/A \rceil`$ |

## hardware.py

`_assembly_channel_from_row` sets the integer code range and the nominal linear scale of each channel. For a converter of $`b`$ bits:

| Rule | Code range |
| --- | --- |
| unsigned | $`0`$ to $`2^{b} - 1`$ |
| signed | $`-2^{b-1}`$ to $`2^{b-1} - 1`$ |
| heater | configured minimum to configured maximum, where the maximum defaults to $`2^{b} - 1`$ (`ChannelHardware.helper_max_heater_code`) |
| line index | $`-1`$ (unassigned) to the number of lines minus one |
| gain index | $`0`$ to the number of gains minus one |
| bit statistic | $`0`$ to the number of bits in the window |
| flag | $`0`$ to $`1`$ |
| tick, nonnegative | $`0`$ to $`2^{63} - 1`$ |
| count | $`0`$ to $`2^{31} - 1`$ |

The nominal conversion from a code $`c`$ to a physical value is $`x = x_0 + s\,c`$:

| Channel scale | $`s`$ | $`x_0`$ |
| --- | --- | --- |
| bias voltage | $`(V_\mathrm{max} - V_\mathrm{min})/(2^{b} - 1)`$ | $`V_\mathrm{min}`$ |
| laser tune | frequency step per code in Hz | 0 |
| monitor ADC | full-scale current $`/(2^{b} - 1)`$ | 0 |
| temperature | kelvin per code of the sensor | temperature at code zero in degrees Celsius |
| readback voltage, readback current | full scale $`/(2^{b} - 1)`$ | 0 |

## packets.py

`assembly_packet_layout` places the fields one after another. The size of a field is the product of its per-world shape.

```
obs = [ header, 4 words ][ sensor values ][ new-sample flags ]
act = [ actuator values bound to the controller ]
```

The header is (tick, active ring, reserved, reserved), with active ring $`-1`$ meaning every ring. The flags drop the M axis. Channel ids are fixed and append-only, and temperature channels take `TEMP_ID_BASE` plus their index in the sensor table.
