# interface

The boundary between a controller and a simulated bank. The simulator hands a controller a fixed `ControllerSpec` at reset and an `Observation` at every update, and takes back integer command arrays by channel name. [api.py](../api.py) in the parent folder re-exports everything here.

This folder is mostly bookkeeping: shapes, ownership, timing in whole ticks and array layouts. The few equations are listed at the end.

## Files

| File | What it does |
| --- | --- |
| [facts.py](facts.py) | the hardware facts a controller may read: `DacFacts`, `AdcFacts` and `TempSensorFacts`, the schedule and out-of-range options, and the interface error types |
| [specification.py](specification.py) | `ControllerSpec`: sizes, tick and update timing, converter facts, declared channels and who owns each actuator, bus order, the nominal line grid and knowledge-filtered design. Built from hardware facts or from a model configuration, with a fingerprint that does not depend on seeds or worlds |
| [observations.py](observations.py) | `Observation` (read-only sensor arrays and new-sample flags at one tick), the `Controller` protocol, and `BaseController` with parameter handling and array helpers |
| [actions.py](actions.py) | `ActionValidator` checks ownership, shape and integer type of each command, then clips and counts or raises; `helper_merge_round_robin` keeps the held command of every inactive ring; `validation_telemetry` checks diagnostic arrays |
| [views.py](views.py) | `PerRing` and `PerDie` run an algorithm written for one ring or one world across the whole batch, and keep the previous command for anything not written |
| [composite.py](composite.py) | `CompositeController` runs several controllers at different rates on a common tick grid. Each child gets the measurements collected since its own last update, and a later child overrides an earlier one on the same channel |
| [compiled.py](compiled.py) | `CompiledController` packs the spec, observations and commands into flat int64 and float64 arrays and calls a compiled `init` and `step` once per world |
| [packet_fields.py](packet_fields.py) | index constants of the packed spec header and the fast-kernel arrays, and lookups for a channel's offset or a controller parameter in those arrays |
| [\_\_init\_\_.py](__init__.py) | package docstring only |

## Shapes and timing

Channel arrays start with the world axis. $`B`$ is simulated worlds, $`N`$ rings per world, $`L`$ laser lines, $`M`$ the most monitor samples one update can receive per ring, and $`S`$ temperature sensors. One tick lasts `tick_s` seconds and a controller update spans `period_ticks` ticks. A command issued at tick $`k`$ reaches the command register at $`k`$ plus the controller's `latency_ticks`; the device then applies its own digital-to-analog converter (DAC) delay, slew limit and settling.

## Equations

| Function | What it computes |
| --- | --- |
| `ControllerSpec.helper_period_s`, `ControllerSpec.helper_rate_hz` | controller period $`T_s = \mathrm{period\ ticks} \cdot \mathrm{tick}`$ in s and update rate $`1/T_s`$ |
| `ControllerSpec.helper_active_ring_at_tick` | under `round_robin`, update index $`j = \lfloor (\mathrm{tick} - \mathrm{phase}) / \mathrm{period} \rfloor`$ selects ring $`j \bmod N`$; otherwise -1, meaning all rings |
| `helper_nominal_line_grid_hz` | the listed line frequencies when the config gives them, else a symmetric grid $`f_k = f_c + \big(k - \tfrac{L-1}{2}\big)\, \Delta f`$ for $`k = 0, \dots, L-1`$ |
| `Observation.helper_time_s` | $`t = \mathrm{tick} \cdot dt`$, never accumulated |
| `TempSensorFacts` | a sensor code converts to degC as $`\mathrm{offset} + \mathrm{lsb} \cdot \mathrm{code}`$, with lsb in K per code |
| `ActionValidator.validation_actions` | in `clip` mode a command becomes $`\min(\max(c,\ c_\mathrm{min}),\ c_\mathrm{max})`$ and each clipped element adds one to that channel's counter; in `error` mode it raises |
| `CompositeController.helper_base_period_ticks` | the wrapper's update period, the greatest common divisor of every child period and every nonzero child phase, in ticks |
| `_ChildObservationWindow.helper_add_observation` | between a child's updates: `latest` channels are replaced, `sum` and `count` channels add, `all` and `any` flags combine with and and or, and sample blocks keep the newest $`M`$ samples per ring |
| `helper_fast_observation_size`, `helper_fast_action_size` | lengths of the fast-kernel arrays, $`2 + 3N`$ for `[tick, N, new[N], code[N], sample_tick[N]]` and $`2N`$ for `[heater offsets[N], bias offsets[N]]` |
