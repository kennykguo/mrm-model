# Architecture

Rules and formats shared by the whole code base. This is a reference page. To learn how the model works, start with the [learning pages](../README.md#learn-the-model).

![Block diagram of one simulated chip: drives, heat paths, phase, ring optics, sensors and controller](../pictures/architecture.png)

```text
device file + random choices  →  one simulated chip  →  scores and recorded signals
                                        ↑
                              scenario + controller
```

Field solvers run in advance and save tables that the device file reads. They never run during a simulation.

## 1. Units, naming, provenance

**SI inside the code.** Values are in m, s, W, K, Hz, A, V, rad and J. Hz always means cycles per second. An angular rate ends in `_rad_per_s`.

**Units in the name of every setting.** `ring_pitch_um` is in micrometres. Files use convenient units and the loader converts them to SI exactly once. Allowed unit endings, from [units.py](../../mrm/params/units.py):

```text
nm um mm m pm s ms us ns ps hz khz mhz ghz thz w mw uw nw a ma ua na v mv ohm f ff k c db dbm
pct frac per rt ev
```

`per` and `rt` (square root) build compound units such as `pm_per_k`. A setting without units has no ending.

**A source for every number.** Each physical value in a device file carries these fields. A question mark means optional.

```text
{value, provenance, generation, source, range?, alternatives?, note?, textbook?, disagrees?}
```

| Field | Meaning |
| --- | --- |
| `provenance` | How the value was obtained: `printed`, `read-off`, `calibrated`, `inferred`, `solver`, `literature` or `assumed`, strongest first. [What they mean](../how-to/TRACE-A-NUMBER.md#evidence-labels). A `derived` value takes the weakest label of its inputs. `override` marks a value you changed and `private` marks confidential data. |
| `generation` | Which hardware it describes, such as `LIGHTMATTER_2025` (Lightmatter's 2025 test chip), `LIGHTMATTER_2026` (the Lightmatter 2026 eight-ring transmitter), `GF` (the chip foundry), `PAT` (a patent) or `none` |
| `source` | A key in the [source list](../../mrm/params/sources.yaml) |

A bare number is allowed only as an override.

## 2. Where problems can hide

When a result looks wrong, check the three places where one part hands over to another.

| Hand-over | What crosses | Look at |
| --- | --- | --- |
| Field solver → device file | A saved table, protected by a checksum | [Saved tables](../../mrm/data/extracted/) and their `.sidecar.json` files |
| Device and scenario → simulation | Arrays for each chip, and event times converted to steps | [Building a chip](../../mrm/params/realization/README.md) · [Scenarios](../../mrm/scenarios/README.md) |
| Simulation → score | Signals averaged over windows | [Scoring](../../mrm/sim/scoring/README.md) |

## 3. Time scales

Each process is handled at the speed that matters for control.

| What | How fast | How it is treated |
| --- | --- | --- |
| Light filling the ring | about 3 ps | Assumed to settle instantly |
| Data diode charging | about 4 ps | Only its average heat is kept |
| One bit | 20 ps | Both data levels are solved, then averaged by the fraction of ones |
| Absorbed light heating the ring | 0.05 to 1 µs | Solved together with the light at each step |
| Monitor and converter | 1 to 10 µs | Simulated, with delays |
| Heater to ring | 1 to 100 µs | Sum of exponentials, stepped exactly |
| Neighbours, chip and package | 0.1 to 10 ms | Slow exponentials |
| Surroundings and laser drift | seconds to hours | Set by the scenario, and can be compressed in time |

The step is `sim.dt_plant_s`: 1 µs by default, or 0.1 µs. The separate [waveform tools](../../mrm/waveform/README.md) follow light within a single bit.

## 4. Sections of a device or experiment file

```text
meta fidelity sim channel_plan laser optical_path
ring {geometry optics junction heater thermal monitor bias_dac}
driver temp_sensors layout array uncertainty variation
controller_interface controller scenario metrics experiment datapath
```

[Every allowed setting](PARAMETER-KEYS.md) · [Values of the default device](PARAMETER-VALUES.md)

## 5. Saved solver tables

All tables are in `mrm/data/extracted/`. Each has a sidecar file with its schema, checksum, shape, materials, tool versions, mesh and checks. Changing a table without updating its sidecar makes the load fail.

### 5.1 Waveguide modes: `modes_<shape>.json`

One file for each assumed cross-section. It holds a straight and a bent waveguide, the bent one at radius `r_ref_um`.

```text
xsec: {width_nm, film_nm, slab_nm, sidewall_deg, clad}, r_ref_um, lambda0_nm, t_ref_c
n_eff_poly_lambda: [c0, c1, c2]     n_eff_bent(lambda) = c0 + c1*(lam-lam0) + c2*(lam-lam0)^2, lam in nm
n_g, dn_g_dlambda_per_nm
dneff_dt_per_k: {t_c, value}        change of effective index with temperature, bent mode
alpha_l_per_k: {t_c, value}         thermal expansion used
dlambda_dt_pm_per_k: {t_c, value}   = (lam/n_g)*(dneff/dT + n_eff*alpha_L)
index_weights: {si, sio2, ...}      share of each material in n_eff
power_fraction, mode_area_um2, alpha_rad_db_per_cm
jacobian                            change of each result per nm of width, film and slab
crosscheck                          the same mode from a second solver
```

### 5.2 Couplers: `coupling_<shape>.json`

For the `through` and `drop` couplers: the fraction of power crossing in one pass (`kappa2_per_pass`), its relative change per nm of wavelength and of gap, the phase added to the light that stays (`coupler_phase_rad`), and a table over wavelength and gap.

### 5.3 Heat response: `thermal_rom_<heater>_<film>.npz`

How heat from each source reaches each observer over time, stored as a sum of exponentials. The file prefix `thermal_rom` stands for thermal reduced-order model: a detailed heat calculation compressed into a few exponentials.

```text
taus_s           (K,)          time constants, shared by all paths, 10 ns to 10 ms
sources          heater, waveguide_absorption, junction, driver, aggressor
observers        ring_mode_weighted, heater_resistor, monitor_pd, temp_sensor
self_res         (S, O, K)     K/W, within one ring
cross_r_um       (D,)          distances between ring centres
cross_res        (S, O, D, K)  K/W, between rings
site_offsets_um                default positions of the monitor, thermometer and driver
```

The response to a power step is `sum_k r_k (1 - exp(-t/tau_k))`. Individual terms can be negative when source and observer are apart.

There are three heater designs (`inring_noundercut`, `silicide_undercut`, `metal_above`) and two silicon thicknesses (160 and 200 nm).

**Normal runs do not use these files.** They use a three-exponential response tied to published heater and crosstalk measurements, named `interim` in the setting `fidelity.thermal_model`. The solver tables missed their own accuracy limit: 13.9% error for eight rings, where 10% is allowed. A table may replace measured or assumed values only through the calibration split, which keeps fitted and reserved measurements apart.

### 5.4 Data diode

This table is computed for each simulated chip rather than loaded. It covers −0.5 to 4 V of reverse voltage and lists index change, absorption, capacitance and series resistance. In this project a positive bias is always a reverse bias.

## 6. Choosing a controller

Set `controller.name` in the experiment. A controller receives sensor readings and returns commands. It cannot read the true state. [Names](../results/CONTROLLER-COMPARISON.md#controllers) · [Template](../../examples/controllers/template_python_controller.py)

## 7. Accuracy rules

1. **Every number has a source.** The loader rejects one without.
2. **The strongest applicable evidence wins.** Measurements of this device come first, then solver results, then other people's devices, then assumptions. A published value that breaks a physical limit is kept as a variant, not as the default.
3. **Related values are computed, not typed twice.** For example, radius, group index and resonance spacing must agree.
4. **Fitting and testing stay separate.** Code that fits may read only `calibration.yaml`. The reserved targets are protected by checksums.
5. **Claims about controllers include uncertainty.** Give the nominal result, the worst variant, and the spread over random chips. Say that the result depends on assumed heat speeds.
6. **Plan large runs.** Check with `--dry-run` first.

## 8. Design history

The [research notes](../research/README.md) hold the literature review and the original design review. The [change log](CHANGELOG.md) records later decisions.
