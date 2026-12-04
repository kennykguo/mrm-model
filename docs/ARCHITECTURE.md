# Architecture: how the parts fit together

This reference covers units, device inputs and the order of a simulation tick. For your first run, follow the [worked experiment](guide/experiment/main.pdf). If a result looks surprising, use the [evidence guide](guide/evidence/main.pdf) to trace its inputs.

The main flow is:

```text
preset + uncertainty choices → realized device parameters → plant + scenario + controller
                                                                   ↓
                                                        metrics and recorded traces
```

Offline solvers supply saved results to the parameter-loading stage. They do not run inside the simulator.

### How much resonance splitting does G26 have?

Imperfections in a ring can split one resonance into two nearby resonances. The available G26 measurements do not give that separation. The default assumes zero splitting, which reproduces the historical G26 calculation. The preset also records a 7 GHz estimate from a different chip as the physical parameter alternative `aim_ring`. Both values use the same optical equations.

Across eight held-out measurements (VAL-2a through VAL-5), just VAL-3b met its tolerance at either setting. For example, the measured spread in G26’s relative optical modulation amplitude in VAL-4c was 0.9 dB. The predictions were 3.233 dB and 3.234 dB at 0 and 7 GHz. Those measurements do not distinguish the two assumptions. [G26 preset](../mrm/params/presets/g26.yaml) · [Measurement comparisons](../mrm/validation/replicas.py)

## Where to start reading

For a first experiment, follow the drive pulse from the device preset to one ring in the replay. The repository map shows where to change the setup or find the equation behind a result. [Worked experiment](guide/experiment/main.pdf) · [Repository map](README.md)

For an accuracy question, start with the evidence for the particular number. The detailed records preserve the measurement conditions, solver settings and failed comparisons. [Model evidence](guide/evidence/main.pdf) · [Technical references](handoff/README.md)

### One tick through the modules

The engine schedules sensor releases, controller updates and plant calculations on an integer clock. The [engine guide](ENGINE.md#how-do-the-device-and-disturbance-meet) follows a measurement and command through that clock.

```text
controller edge (mrm/core/timing.py)   sensors release their samples, the controller steps, commands are queued
  → scenario and laser                 disturbance signals and the laser lines for this tick
  → phase (mrm/plant/phase.py)         ring temperature and bias → round-trip phase, coupling, loss
  → heater (mrm/plant/electrical.py)   heater code → heater power
  → heat step (mrm/plant/thermal.py    one implicit step: the heat paths (sums of RC lags) carry the heat, and
     and mrm/plant/selfheat.py)        every ring's temperature is solved with the light it absorbs; the walk of
                                       the light along the bus (mrm/plant/optics.py) runs inside this step
  → sensing (mrm/plant/sensing.py)     drop power → photocurrent → ADC code, queued for the next controller edge
  → Truth and metrics                  the true state and the score (the controller never sees them)
```

## 1. Units, naming, provenance

### Use SI inside the code

Internal values use m, s, W, K, Hz, A, V, rad and J. **Hz always means cycles per second.**
Name angular rates `*_rad_per_s` so that the two cannot be confused.

Configuration keys carry their units in their names, following `<name>[_<qualifier>]_<unit>`.
The allowed tokens come from the single table in `mrm/params/units.py`:

```text
nm um mm m pm s ms us ns ps hz khz mhz ghz thz w mw uw nw a ma ua na v mv ohm f ff k c db dbm
pct frac per rt ev
```

Combine tokens with `per` and `rt` for compound units. `_c` denotes Celsius, an affine unit;
`_db` and `_dbm` are logarithmic units. Unitless keys have no unit suffix. `mrm.params` converts
configuration values to SI **exactly once**.

### Record where every number came from

The allowed provenance labels are a closed set. Their ranking, strongest first, is:

```text
printed > read-off > calibrated > inferred > solver > literature > assumed
```

Three additional labels are allowed: `derived` inherits the weakest provenance of its inputs;
`override` marks an override; and `private` marks private data. Generation tags are also a closed set:
`G25 G26 EVK100 L20 M1000 Guide OCP OCI GF PAT none`.

Every preset leaf must be a mapping with these fields:

```text
{value, provenance, generation, source, range?, alternatives?, note?, textbook?, disagrees?}
```

A question mark denotes an optional field. `source` names an entry in `mrm/params/sources.yaml`.
Bare numbers are allowed only in overrides, where the loader tags them `override` automatically.
The loader enforces these rules.

## 2. Where the inputs and outputs meet

For a map of the whole repository, follow the [worked experiment from YAML to replay](README.md). Three boundaries matter when following an unexpected physical result.

| Boundary | What crosses it | Where to inspect it |
| --- | --- | --- |
| Offline study → device preset | The mode and coupler solvers write tables. A preset names the table and field it uses. A sidecar records the inputs, solver settings and checks on that table. | [Extraction code](../mrm/params/extraction/) · [Saved tables](../mrm/data/extracted/) · [Evidence guide](guide/evidence/main.pdf) |
| Device and scenario → running bank | Realization builds arrays for each sampled device. The scenario compiler maps disturbance times to plant ticks. The runner hands both to the kernel, which advances all coupled rings of a world together. | [Realization](../mrm/params/realize.py) · [Scenario compiler](../mrm/scenarios/compiler.py) · [Runner](../mrm/sim/runner.py) |
| Running bank → reported score or plot | The recorder reduces signals over time windows. Scoring accumulates measurements from the configured start. The manifest identifies the settings, case and world used. The replay displays the saved arrays. | [Recorder and metrics](../mrm/sim/metrics.py) · [Manifest](../mrm/sim/manifest.py) · [Replay guide](../webviz/README.md) |

For a particular variable, the [variable index](VARIABLES.md) points into the implementation. The [technical references](handoff/README.md) preserve the study conditions and independent comparisons behind the model.

## 3. Time scales

The simulator treats each process at the time scale needed for controller work. It solves very fast
optics as a steady state during a control run; the separate `waveform/` path resolves short optical
and electrical transients.

| Physics | Time scale | Treatment |
|---|---|---|
| Photon lifetime | ~3 ps | Adiabatic: exact steady-state ring per substep in control mode; TCMT ODE in `waveform/` |
| NRZ bits (50 Gb/s) | 20 ps | Solve both optical data levels each tick and weight their powers by the fraction of ones |
| Junction RC | ~4 ps | Waveform mode only |
| Waveguide-core self-heating | 0.05–1 µs | Measured-anchor thermal poles and an implicit solve |
| AFE / integrating ADC | 1–10 µs | Sensing state |
| Heater/ring thermal | 1–100 µs | ROM poles, exact ZOH/FOH |
| Crosstalk, substrate, package | 0.1–10 ms | Slow ROM poles |
| Ambient, TEC, laser drift | Seconds to hours | Scenario signals; `time_compression` |

Here **TCMT** is temporal coupled-mode theory; **ROM** is a reduced-order model; **AFE** is the
analog front end. A zero-order hold (**ZOH**) keeps an input constant over a step; a first-order hold
(**FOH**) interpolates it linearly. “Mark density” is the fraction of data bits that are ones.

The plant tick is `sim.dt_plant_s`: 1 µs by default, with 0.1 µs allowed. Time is stored as an
`int64` tick count, so time never drifts. The waveform study can resolve individual bits separately. The control run computes the two optical levels for each plant tick.

## 4. Config tree

The top-level configuration sections are:

```text
meta fidelity sim channel_plan laser optical_path
ring {geometry optics junction heater thermal monitor bias_dac}
driver temp_sensors layout array uncertainty variation
controller_interface controller scenario metrics experiment datapath
```

`mrm/params/schema_catalog.py` is the authoritative list of keys. `docs/PARAMETERS.md` is generated from that
schema and the presets.

Some keys of the first design are gone: `ring.optics.absorbed_fraction` (the heat fraction now comes from a
loss budget), `d2n_eff_dt2_per_k2` and `controller_interface.*_latency_samples` (latencies are now in seconds and
become integer ticks). `array.pitch_um` is replaced by `layout.sites`, and
`temp_sensor` by `temp_sensors`.

## 5. Artefact formats

An **artefact** is a saved offline solver result. All artefacts live in `mrm/data/extracted/`.
Each has a JSON sidecar recording its schema, the data file's SHA-256 hash, geometry/material/film
inputs, tool versions, mesh or resolution, validation numbers and `created_utc`.
When a preset references a saved table, the device loader hashes the file before reading its value. Changing the table without updating its sidecar makes the load fail. [Solver table reader](../mrm/params/configuration/artifacts.py)

### 5.1 Modes: `modes_<xsec>.json` (schema `modes/1`)

Each cross-section hypothesis (`rib160`, `rib200`, `strip400x200`, …) has one file. It contains both
a straight-waveguide solution and a bent-waveguide solution at `r_ref_um`:

```
xsec: {width_nm, film_nm, slab_nm, sidewall_deg, clad}, r_ref_um, lambda0_nm, t_ref_c
n_eff_poly_lambda: [c0, c1, c2]     n_eff_bent(lambda) = c0 + c1*(lam-lam0) + c2*(lam-lam0)^2, lam in nm
n_g, dn_g_dlambda_per_nm
dneff_dt_per_k: {t_c: [...], value: [...]}        thermo-optic of the bent mode vs absolute temperature
alpha_l_per_k: {t_c: [...], value: [...]}         clamped expansion used
dlambda_dt_pm_per_k: {t_c: [...], value: [...]}   = (lam/n_g)*(dneff/dT + n_eff*alpha_L)  (H_solver)
index_weights: {si: , sio2: , ...}                dn_eff/dn_i;  check: sum n_g,i dn_eff/dn_i = n_g
power_fraction: {si: , ...}, mode_area_um2, alpha_rad_db_per_cm (bend radiation at r_ref)
jacobian: {d: [width_nm, film_nm, slab_nm], of: {lambda_res_nm_per_nm: [...], n_g_per_nm: [...], ...}}
crosscheck: {tidy3d_n_eff, femwell_n_eff, delta, same_r_ref: true}
```

### 5.2 Coupling: `coupling_<xsec>.json` (schema `coupling/1`)

For each coupler (`through` and `drop`), store these values at its design gap:
`kappa2_per_pass` at `lambda0`, `dln_kappa2_dlambda_per_nm`, `dln_kappa2_dgap_per_nm`,
`coupler_phase_rad`, and a table `kappa2(lambda_nm, gap_nm)`.

The calculation uses a curved-gap supermode/coupled-mode integral along the bend.

### 5.3 Thermal ROM: `thermal_rom_<family>_<film>.npz` (schema `thermal_rom/1`)

The thermal ROM describes how heat from each source reaches each temperature observer over time.
Its arrays are:

```
taus_s             (K,)        shared pole set (must span 10 ns .. 10 ms)
sources            [heater, waveguide_absorption, junction, driver, aggressor]
observers          [ring_mode_weighted, heater_resistor, monitor_pd, temp_sensor]
self_res           (S, O, K)   K/W, source of ring i -> observer of ring i (observer sites at their default offsets)
cross_r_um         (D,)        centre-to-centre distance grid (radially symmetric approximation, valid d > 2R)
cross_res          (S, O, D, K) K/W
site_offsets_um    {monitor_pd: [x, y], temp_sensor: [x, y], driver: [x, y]}  defaults used for self_res
```

For any source–observer pair, the step response is `sum_k r_k (1 - exp(-t/tau_k))`.
Residues may have mixed signs when the source and observer are at different locations.

The sidecar records the family, stack, mesh and errors relative to the full finite-element model
(FEM). Required error records are time-domain error below 2% of steady state over 10 ns–10 ms;
frequency-domain error below 0.3 dB and 3 degrees from DC to 1 MHz; and the eight-ring bank's
superposition error.

There are three families: `inring_noundercut` (default), `silicide_undercut` and `metal_above`,
with 160 and 200 nm films. All six artefacts exist in `mrm/data/extracted/`.

Experiments use the three-pole thermal response anchored to heater and crosstalk measurements.
The recorded preset identifies this calculation as `fidelity.thermal_model: interim`.
Each sampled world carries its own heater gains, time constants and stack assumptions.
The six FEM artefacts are available for offline validation. In the recorded eight-ring test the
FEM superposition error was 13.9%, above the 10% acceptance limit. VAL-8a/b/c also failed.
The calibration split fits only the targets in `calibration.yaml` and evaluates the held-out
measurements separately.

### 5.4 How does bias change the junction?

Each simulated device builds its own voltage table from the analytic depletion law. The grid runs from
−0.5 to 4 V. Each row gives the effective-index change from zero bias, absolute free-carrier absorption,
capacitance per unit active length and series resistance times active length. The plant interpolates
these quantities at each data voltage and scales them to the active part of the ring. CAL-5 fits the
ring’s zero-bias tuning efficiency from resonance shift versus voltage.

## 6. What changes when I select a controller?

Set `controller.name` in the experiment. At an update time, the controller receives the enabled sensor readings and returns actuator commands. The plant applies those commands after the configured delays. The scorer can read the underlying physical state as well as the sensor outputs. This is why a replay can show the ring temperature even when a controller only measured an electrical code. [Controller interface](../examples/controllers/template_python_controller.py) · [Names available to an experiment](../mrm/control/registry.py)

For the worked example, keep the same controller to compare device assumptions under the same feedback. To examine the plant's response with feedback removed, use the open-loop command on page four of the [experiment guide](guide/experiment/main.pdf). The [controller comparison](handoff/controller_scorecard.md) records the conditions used when comparing particular controllers.

## 7. Accuracy rules

1. **Every number needs provenance.** A missing provenance label is a bug, enforced by the loader.
2. **Prefer the strongest applicable evidence.** Measured Lightmatter data takes priority over solver
   output, which takes priority over literature, which takes priority over assumptions. If a printed
   value is not a measurement, or violates a physical bound calculated from materials data, use a
   bound-respecting default. Keep the printed value as a required robustness alternative and state
   the gap in `docs/VALIDATION.md`.
3. **Compute dependent quantities after sampling.** Only the relation solvers may compute them.
4. **Read a test in context.** Verification checks implementation behavior. Closure checks whether inputs and relationships agree. Golden traces capture a past simulation. Hardware targets specify the measurement conditions and tolerance. Each generated test report records the cases that ran and their outcomes. [Test guide](../tests/README.md)
5. **Keep calibration separate from validation.** Calibration may read only `targets/calibration.yaml`.
   Held-out targets are frozen by SHA-256.
6. **Report uncertainty with controller claims.** Include the nominal result, worst named corner
   and quantiles over the uncertainty set. The first line of every controller report must say that
   performance is conditional on the assumed thermal dynamics.
7. **Plan large runs.** Memory depends on the number of worlds in a batch, the ring count and the requested traces. Use `--dry-run` to inspect the plan. The Monte Carlo example explicitly records its signals so each world can be replayed. [Worked Monte Carlo setup](../experiments/walkthrough-pulse-mc.yaml) · [Memory and timing tools](../tools/README.md)

## 8. Where to look up a design decision

The [design review](research/07_design_critique.md) records the original requirements and decisions. For what runs today, consult the [known limitations](KNOWN_ISSUES.md), the experiment's resolved inputs and the [current evidence guide](guide/evidence/main.pdf).

The evidence behind the parameters is in `docs/research/01..06`: 01 covers Lightmatter publications
and the GF 45SPCLO platform; 02 covers materials, with `02_materials.json`; 03 covers compact-model
equations; 04 covers thermal data and control literature; 05 covers tools; and 06 audits the textbook.
The project brief is [research/00_capstone_brief.md](../archive/docs/research/00_capstone_brief.md).

The optional learning environment and fixed-point neural inference helper are preserved in [archive/rl](../archive/rl/README.md), outside the installed package.
