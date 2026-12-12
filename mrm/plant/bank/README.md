# bank

Startup and storage for the simulated ring bank. [../plant.py](../plant.py) calls these to pack the realized device into the arrays the compiled engine runs on, to put every world in its reset state, and to hand back a snapshot of the physical state.

## where to find things

| file | what it does |
| --- | --- |
| [engine_records.py](engine_records.py) | `assembly_engine_records` packs every module's parameters into the constant record (KParams), allocates the mutable state (KState), and sizes the queues for the declared timing. |
| [initial_state.py](initial_state.py) | Puts each world in its reset state at tick k0: clears the state, sets the scenario values, base temperature, heater and bias registers, data pattern positions and the first controller edge. Also sets the converter reference temperature and replaces the noise stream keys when the noise seed changes. |
| [inputs.py](inputs.py) | `assembly_plant_heater_inputs` turns a requested temperature or resonance change at a victim ring into the heat waveform to apply at the source, using that ring's heat response and its tuning law $`s(T) = s_0 (1 + \beta (T - T_0))`$. The fit itself lives in `mrm/scenarios`. |
| [truth.py](truth.py) | `Truth`, a copy of the physical state at one tick: per-ring fields, per-line powers and wavelengths, all optics outputs, observer temperatures, thermal lag states and latched heater codes. For analysis only; controllers do not receive it. |
| [arrays.py](arrays.py) | Copies and broadcasts values into writable contiguous arrays so the compiled engine is not recompiled, checks that storage, and reads the tick jitter of a controller edge from the schedule stream. |
| [\_\_init\_\_.py](__init__.py) | One comment line naming the folder. |

## engine_records.py

`assembly_engine_records` is mostly packing. The conversions it does itself:

- line wavelength from line frequency $`f`$ (Hz): $`\lambda = c / f`$
- linewidth and free spectral range from Hz to m, for the scoring buffers: $`\Delta\lambda = \lambda^2 \, \Delta f / c`$
- thermal lag coefficients for each allowed step length $`h = 2^p \, \Delta t`$, $`p = 0`$ up to the largest automatic step, with tick length $`\Delta t`$ (s). The coefficients come from the thermal system in [../heat/](../heat/README.md).
- command queue slots for controller latency $`d`$ and the shortest edge spacing (period $`P`$ minus tick jitter $`J`$, at least 1), all in ticks: $`\lfloor d / \max(P - J, 1) \rfloor + 1`$

## initial_state.py

`assembly_reset_device_state` sets these values at reset:

- base temperature, the start value of every ring, heater and detector temperature: $`T_\mathrm{base} = T_\mathrm{package} + \Delta T_\mathrm{xpu}`$, both read from the scenario at k0 (K)
- branch start temperature for the first self-heating solve: $`-\infty`$ for the laser ramp and cold branch protocols, $`+\infty`$ for the hot branch
- heater code: the minimum code, or the given code clamped to the heater code range
- bias code when the scenario owns the bias, from the scenario voltage $`V`$ and the converter range $`V_\mathrm{min}`$ to $`V_\mathrm{max}`$ (V) with top code $`c_\mathrm{max}`$:

```math
c = \min\left( c_\mathrm{max}, \; \max\left( 0, \; \mathrm{round}\left( \frac{(V - V_\mathrm{min}) \, c_\mathrm{max}}{V_\mathrm{max} - V_\mathrm{min}} \right) \right) \right)
```

- data pattern start position of each ring: $`\lfloor u \cdot N_\mathrm{prbs} \rfloor`$, with $`u`$ a uniform draw keyed by world and ring and $`N_\mathrm{prbs}`$ the pattern period in bits
- first controller edge at or after k0, with edge phase $`k_\phi`$ and period $`P`$ in ticks: index $`j_0 = \lceil (k_0 - k_\phi) / P \rceil`$ (0 when $`k_0 \le k_\phi`$), at tick $`k_\phi + j_0 P`$ plus that edge's jitter

`assembly_initial_adc_temperatures` sets the converter reference temperature to the detector temperature or to the base temperature, depending on where the converter sits.
