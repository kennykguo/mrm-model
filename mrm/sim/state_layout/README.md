# state_layout

The registry of everything the compiled engine carries: each packed state row, each state array and each fixed parameter, with its name, unit, shape, the stage that writes it and what it depends on. [../state_spec.py](../state_spec.py) collects these tables, the tick code in [../tick/](../tick/README.md) addresses rows by the index constants built from them, and `docs/reference/VARIABLES.md` is generated from them. Look here to find what a state row or parameter means. There are no equations.

The order of fields in a block is the compiled row order. Changing a name or the order changes the layout signature, and the numba cache must be cleared (`tools/clear_numba_cache.py`).

## Files

| File | What it does |
| --- | --- |
| [fields.py](fields.py) | The record types: `Var` (one row), `Block` (an ordered group of rows with an index prefix and a row-count name), `ShRow` (a self-heating workspace row), `Arr` (a state array), `Param` and `ParamGroup` (kernel parameters), and the small builders for each. |
| [sections.py](sections.py) | `SECTIONS`: the named stages of one step in event order (build, reset, edge, latch, scenario, laser, data, fault, bias, nrz, optics_in, activity, thermal_in, substep, heater_split, heater, thermal, sense_in, sensors, truth, oracle, metrics, bookkeeping). Also the lifetime kinds of a value and the module aliases used in writer descriptions. |
| [rings.py](rings.py) | Per-ring blocks: `RF` floats, `RI` integers, `R8` int8 flags, `RB` booleans. Shape (B, rows, N). |
| [worlds.py](worlds.py) | Per-world blocks `WI` integers and `WF` floats, shape (B, rows), and the per-line block `LF`, shape (B, rows, L). |
| [heating.py](heating.py) | `SH_ROWS`: the rows of the packed optical self-heating workspace, mapped to the plant optics constants that locate them. |
| [arrays.py](arrays.py) | `KSTATE`: every mutable array of a running world in tuple order (the blocks above, laser caches, FIFOs, sensor state, scenario values, thermal lags, controller state, score and trace buffers). |
| [parameters.py](parameters.py) | `KPARAM_GROUPS`: every fixed kernel parameter in tuple order, with the plant, config or uncertainty entry it comes from. A leading axis written as B or 1 means one row may be shared by all worlds. |
| [outputs.py](outputs.py) | Which state each truth field, observation channel and command channel is computed from or written to, and display symbols for them. |

## How rows are indexed

`Block.helper_index_constant_name` gives each row the constant `<prefix><NAME>` (for example `RF_T_RING`), equal to its position in the block; the block's row count gets its own constant (for example `NRF`). `helper_index_constants` in [../state_spec.py](../state_spec.py) collects them and rejects duplicates. The layout signature that guards the compiled cache is described in [../README.md](../README.md).
