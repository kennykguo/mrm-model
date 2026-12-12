# mrm

A simulator for a bank of silicon microring modulators and the controller that keeps each ring locked to its laser line. Every folder has its own README that lists its files and the equations its functions implement. Start here to find the right folder.

## where to find things

| folder or file | what it does |
| --- | --- |
| [plant/](plant/README.md) | the physics of the ring bank: ring optics, heat flow, heaters, junction drive, laser lines, sensors and data traffic |
| [waveform/](waveform/README.md) | the fast dynamics of one ring under data bits over a short time window |
| [material_properties/](material_properties/README.md) | material laws: refractive index, thermo-optic slope, carrier effects, thermal conductivity, detector response |
| [params/](params/README.md) | loads device presets, converts them to SI once, and samples the device arrays the plant runs on. `params/extraction/` holds the offline optical and thermal solvers |
| [data/](data/README.md) | stored material coefficients and offline solver results |
| [core/](core/README.md) | the integer clock, channel layouts and repeatable random streams shared by everything else |
| [scenarios/](scenarios/README.md) | disturbances over time: ambient temperature, laser drift, heater and bias steps, traffic changes |
| [control/](control/README.md) | the controller interface, fixed point arithmetic, and the baseline and thermal lock controllers |
| [sim/](sim/README.md) | runs the plant, scenario and controller together tick by tick, then scores the run |
| [calibration/](calibration/README.md) | fits device parameters to measured targets |
| [validation/](validation/README.md) | reproduces published measurements with the model and compares them |
| [units.py](units.py) | physical constants and unit conversions |
| [materials.py](materials.py) | one import point for every function in `material_properties/`; no math of its own |
| [cli.py](cli.py) | builds the `mrm` command line from the commands each folder registers |
| [\_\_init\_\_.py](__init__.py) | package glossary and the lazy import of the experiment runner |

## how the pieces connect

A preset and its uncertainty choices become one sampled device, called a world. The plant advances that device one tick at a time (1 µs by default). The scenario supplies the disturbances for each tick. On controller edges the controller reads sensor codes and returns heater and bias codes. The true temperatures, detunings and powers stay hidden from the controller and are used only for scoring.

Inside the code every quantity is in SI: m, s, W, K, Hz, A, V, rad, J. Hz always means cycles per second.

## units.py

Constants: $`c_0 = 299\,792\,458\ \mathrm{m/s}`$, $`q = 1.602\,176\,634 \times 10^{-19}\ \mathrm{C}`$, $`h = 6.626\,070\,15 \times 10^{-34}\ \mathrm{J\,s}`$, $`k_B = 1.380\,649 \times 10^{-23}\ \mathrm{J/K}`$, $`\varepsilon_0 = 8.854\,187\,8128 \times 10^{-12}\ \mathrm{F/m}`$, $`T_0 = 273.15\ \mathrm{K}`$.

| function | what it computes |
| --- | --- |
| `physics_kelvin_from_celsius` | $`T = T_C + T_0`$ |
| `physics_celsius_from_kelvin` | $`T_C = T - T_0`$ |
| `physics_power_ratio_from_decibels` | $`r = 10^{D/10}`$ |
| `physics_decibels_from_power_ratio` | $`D = 10 \log_{10} \max(r, 10^{-300})`$ |
| `physics_watts_from_dbm` | $`P = 10^{-3} \cdot 10^{L/10}`$ with $`P`$ in W and $`L`$ in dBm |
| `physics_dbm_from_watts` | $`L = 10 \log_{10} \left( \max(P, 10^{-300}) / 10^{-3} \right)`$ |
| `physics_frequency_from_vacuum_wavelength` | $`f = c_0 / \lambda`$ |
| `physics_vacuum_wavelength_from_frequency` | $`\lambda = c_0 / f`$ |
| `physics_wavelength_interval_from_frequency` | $`\Delta\lambda = \Delta f \, \lambda^2 / c_0`$. The sign of the input is kept, so a positive frequency interval gives a positive wavelength interval |
| `physics_frequency_interval_from_wavelength` | $`\Delta f = \Delta\lambda \, c_0 / \lambda^2`$, with the same sign rule |
