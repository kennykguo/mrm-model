# params

Turns a device preset (a YAML file with units in the key names and a source for every number) into the SI arrays the plant runs on. It loads and checks the preset, solves the algebraic relations that tie the ring parameters together, draws one device per simulated world, and can explain where any number came from. Look here to add or change a device, or to trace a parameter back to its source.

The usual path is `io_load_device` (config.py), then `assembly_device_worlds` (realize.py), which calls `solver_device_relations` (relations.py). `assembly_nominal_diagnostics` (derive.py) gives a one-world view with extra checks. The preset syntax is in [docs/how-to/DESCRIBE-A-DEVICE.md](../../docs/how-to/DESCRIBE-A-DEVICE.md).

## Files

| File | What it does |
| --- | --- |
| [\_\_init\_\_.py](__init__.py) | Re-exports the loader, the realizer, the nominal diagnostics, the unit helpers and the table functions. |
| [units.py](units.py) | Parses the unit suffix of a key such as `dlambda_dt_pm_per_k` and converts values to SI and back. |
| [schema_catalog.py](schema_catalog.py) | Declares every permitted preset key: type, level (die, ring, line, global), bounds, and when it is required. |
| [schema.py](schema.py) | Registers those keys and checks which inputs a given device needs or forbids. |
| [sources.yaml](sources.yaml) | Registry of source keys (papers, talks, notes, model assumptions) that preset entries cite. |
| [config.py](config.py) | `io_load_device`: reads a preset by name, path or mapping, applies inheritance, values from solver files, alternatives and overrides, validates, and returns a `Config` in preset units. |
| [configuration/](configuration/README.md) | The pieces of the loader: YAML reading, inheritance, leaves (single parameter values), solver-file lookup, pins, overrides, and all validation. |
| [relations.py](relations.py) | Runs the device relations in dependency order and reports each relation's residual. |
| [device_relations/](device_relations/README.md) | The relations themselves: geometry and free spectral range (FSR), thermo-optic slope, heater efficiency and thermal resistance, loss and Q, latency in ticks. |
| [realize.py](realize.py) | `assembly_device_worlds`: builds `PlantParams` for a batch of worlds and rejects a device whose relations or timing do not close. |
| [realization/](realization/README.md) | Sampling of uncertainty and fabrication spread, the per-world relation solve, and packing of each parameter group. |
| [derive.py](derive.py) | `assembly_nominal_diagnostics`: one nominal device plus diagnostics, warnings and the weakest source behind each diagnostic. |
| [inspection/](inspection/README.md) | The diagnostics used by derive.py and the `mrm params` commands (table, explain, compare). |
| [table.py](table.py) | Re-exports the inspection functions that render parameter views and register the CLI commands. |
| [symbols.py](symbols.py) | Maps config and derived paths to LaTeX symbols for the variable map. No effect on the simulation. |
| [presets/](presets/README.md) | The device presets: the Lightmatter 2026 eight-ring transmitter (the default device), the Lightmatter 2025 single-ring test device, their calibrated versions, and the corner presets. |
| [extraction/](extraction/README.md) | Offline solvers (optical modes, ring-bus coupling, finite-element heat conduction and its model reduction) that write the data files presets read; the runtime never imports them. |

## units.py

A key's last name is split into a quantity name and the longest valid unit suffix. Suffix tokens multiply, `per` moves every following token to the denominator, `rt` takes the square root of the next token, and a trailing 2 or 3 is a power. A key with no recognized suffix is dimensionless. `_c` on a difference (sigma, delta, rise, offset and similar) and `_dbm` on a spread or step are rejected.

`helper_to_si` converts a preset value $`x`$ by the kind of its suffix. `helper_from_si` applies the inverse.

| Kind | Example suffix | To SI |
| --- | --- | --- |
| linear | `pm_per_k`, `um2`, `pa_per_rt_hz` | $`x \cdot k`$, with $`k`$ the product of the token scales raised to their exponents |
| celsius | `_c` | $`T = x + 273.15`$ in K |
| db | `_db` | $`\ln(P_2/P_1) = x \cdot \ln(10)/10`$ |
| dbm | `_dbm` | $`P = 10^{-3} \cdot 10^{x/10}`$ in W |
| db per length | `_db_per_cm` | $`\alpha = x \cdot \dfrac{\ln(10)/10}{\ell}`$ in 1/m, with $`\ell`$ the length unit in m, so that $`P(z) = P(0)\, e^{-\alpha z}`$ |
| db per hz | `_db_per_hz` | $`10^{x/10}`$ in 1/Hz |

Going back to dBm or dB/Hz, the SI value is floored at $`10^{-300}`$ before the logarithm.

## relations.py

| Function | What it computes |
| --- | --- |
| `solver_device_relations` | Calls each solver of `RELATIONS` in order on one `RelationContext` (geometry first, because later relations need the FSR). |
| `validation_relation_residuals` | The largest relative error of each relation over the batch; NaN when a required value is missing. Inputs that are all given must agree within $`10^{-9}`$ unless the preset states `tolerance_rel`. |

## realize.py

`assembly_device_worlds` works in this order: seeds, layout, shared uncertainty and sweep values, fabrication spread, the relation solve, then one packer per parameter group.

| Step | What it computes |
| --- | --- |
| line wavelengths | $`\lambda_L = c / f_L`$ for each ring's assigned line, repeated for every world |
| relation closure | raises `RealizeError` unless every relation residual is $`\le 10^{-12}`$ |
| self-heating lag | raises `RealizeError` unless the cross-ring lag gain is below `SELFHEAT_LAG_GAIN_MAX` $`= 0.05`$ (see [realization/](realization/README.md), heat.py) |

## derive.py

`assembly_nominal_diagnostics` realizes one world with uncertainty at nominal and variation off, runs the material, heating and hardware diagnostics, and adds the distance from each ring's neighbouring resonance orders to the other transmit lines. It warns when that distance is under 2 linewidths (full width at half maximum, FWHM). Each diagnostic takes the weakest provenance among its inputs.
