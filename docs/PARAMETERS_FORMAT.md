# How do I describe the device in my experiment?

Start with the worked device. It extends the shipped G26 preset and changes one quantity, the separation between the two resonances of a ring. The scenario specifies the electrical disturbance over time. The experiment joins the two and chooses which worlds to run. [Worked device](../experiments/walkthrough-device.yaml) · [Pulse experiment](../experiments/walkthrough-pulse.yaml) · [Experiment guide](guide/experiment/main.pdf)

## Where do I put a new value?

Copy `experiments/walkthrough-device.yaml` beside your experiment. Set the experiment’s `extends` to your device file or follow the worked example’s chain of files. A child preset inherits its parents in order, then applies its own changes. In the example below, changing `value` from 0 to 7 sets a 7 GHz splitting. Its physical meaning is a property of the device. Both values use the same optical equations.

```yaml
extends: g26
meta: {kind: preset, name: my_ring_bank}
ring:
  optics:
    backscatter_splitting_ghz:
      value: 7.0
      provenance: assumed
      generation: none
      source: MODEL
      note: "Sensitivity case. We do not have a splitting measurement on G26."
```

For a one-off comparison, change the experiment with `--set`. The worked sweep already records separate 0 and 7 GHz cases. A physical override takes precedence over a hypothesis that would otherwise set that property. A named alternative can be selected with `--alt`. Some named choices represent linked properties of the same device, so choosing one also fixes its linked label. [Worked sweep](../experiments/walkthrough-pulse-sweep.yaml) · [Hypothesis rules](../mrm/params/configuration/hypothesis_checks.py)

```sh
.venv/bin/mrm params validate experiments/walkthrough-device.yaml
.venv/bin/mrm params explain experiments/walkthrough-device.yaml ring.optics.backscatter_splitting_ghz
.venv/bin/mrm params explain g26 ring.optics.backscatter_splitting_ghz --set ring.optics.backscatter_splitting_ghz=7
```

## Which unit and source should I use?

The suffix gives the unit at entry. For example, 7 in `backscatter_splitting_ghz` means 7 GHz. The runtime field `backscatter_splitting_hz` then contains 7,000,000,000 Hz. Temperature inputs ending in `_c` use degrees Celsius and become kelvins. A power level in dBm becomes watts. A loss in dB becomes a natural-log power ratio internally, and its power transmission is `exp(-loss)`. For a specific field, look it up before converting the number yourself. [Available fields](parameter-keys.md) · [Unit conversions](../mrm/params/units.py)

In a preset, give each physical value its source. `provenance` describes how the value was obtained, `generation` identifies the device generation, and `source` points to a citation. A plausible `range` describes the particular input. The schema’s physical limits also apply to a sweep or a manufactured device. `mrm params explain` shows the evidence for a given value or the inputs of a derived one. [G26 parameter table](PARAMETERS.md) · [Source register](../mrm/params/sources.yaml) · [How to judge the evidence](guide/evidence/main.pdf)

A `from` entry identifies a value saved by an offline calculation. For example, `extracted/modes_rib160.json:n_g` selects the group index from the rib-waveguide study. The loader verifies the file’s checksum against its sidecar. An `at` entry interpolates along one tabulated coordinate within its saved range. A preset can declare a fallback if a file is missing. A damaged file or failed lookup raises an error. [Solver table reader](../mrm/params/configuration/artifacts.py) · [Optical extraction](handoff/extract_modes.md)

The `temp_sensors` table lists the thermometers installed on the device. An empty list gives you no temperature channels. A row named `probe` creates `temp.probe`. If the row only gives a name and location, its assumed converter has 12 bits, 0.0625 K per code, and code zero at −40 °C. It samples every millisecond and delivers the value one millisecond later at nominal timing. Set the row’s converter fields to use your own measurements. [Converter defaults](../mrm/core/channel_layout/thermometer.py) · [Custom device test](../tests/verification/test_params_realize.py)

## What changes from one world to the next?

| Physical question | What to edit |
| --- | --- |
| What happens on my nominal device? | Set `experiment.uncertainty: nominal` and `experiment.variation: off`. The rings keep their specified properties. |
| Does one poorly known number change my conclusion? | Set `experiment.kind: sweep` with a list of deliberate values for that field. Keep the same disturbance and starting condition. |
| How much do plausible designs differ? | An `uncertainty` entry chooses a numerical interval, distribution, or named hypothesis once per world. Rings on the same die share that design choice. |
| How much do manufactured devices and their rings differ? | A `variation` entry gives a die-wide spread and optionally a ring or laser-line spread. Geometry errors can also move several optical properties together through the saved solver sensitivities. |

Use the Monte Carlo recipe for the seed, world count and repeatable run command. The experiment guide follows one selected world into its replay. [Worked Monte Carlo recipe](../experiments/walkthrough-pulse-mc.yaml) · [Worlds, threads and replay](guide/experiment/main.pdf)

## How does a local manufacturing tolerance work?

A die error is shared by all elements in one world. A local error belongs to one ring or laser line. The sampler converts the requested standard deviations to physical values as follows.

| Setting | Manufactured value |
| --- | --- |
| Additive tolerance | `base + die_sigma * die_draw + local_sigma * local_draw` |
| Log-scale tolerance | `base * exp(die_sigma * die_draw + local_sigma * local_draw)` |
| Fractional local tolerance | `base * (1 + rel_sigma * local_draw) * exp(die_sigma * die_draw)` |

For `local_sigma`, use `ring_sigma` or `line_sigma` in the preset. Each draw has zero mean and variance one before range limits. For a lognormal property, enter the spread in log units. A fractional local tolerance already sets the local spread.

For example, two rings 30 µm apart with `corr_length_um: 50` have local errors correlated by about 0.55, since `exp(-30/50) ≈ 0.55`. Normal errors use the distance correlation matrix directly. For uniform errors the sampler correlates Gaussian ranks, then converts them to bounded uniform draws. The correlation refers to the local errors before the die term, any multiplicative transformation, and clipping. [Gaussian rank conversion, Lemma 3.1](https://www.columbia.edu/~my2550/papers/copulagraph.final.pdf#page=6)

For an independent additive normal, a finite preset range can be applied by sampling the truncated distribution directly. This applies to a single local component or to a die-level property with only a die spread. Other bounded inputs are clipped after drawing. Look in `PlantParams.diagnostics["clipped"]` for the fraction of entries at which clipping changed the value.

## How do the chosen values reach the plant?

A world is one complete device. To inspect the devices before advancing time, use the Python entry point below. Normal experiment runs perform the same assembly for you.

```python
from mrm import params

device = params.io_load_device("g26")
bank = params.assembly_device_worlds(device, batch=4, seeds=7, uncertainty="sample", variation="sample")
one = bank.helper_select_world(2)
print(one.optics.lambda_res_cold_m[0] * 1e9)  # cold wavelength of each ring in world 2, in nm
```

1. **Choose each device.** Start with the preset and draw its uncertain design values. A sweep can then fix a property explicitly. For example, `grid={"ring.optics.backscatter_splitting_ghz": [0, 7]}` with `batch=2` gives the two worlds different splittings in GHz. [Shared inputs and sweep](../mrm/params/realization/sampled_inputs.py)
2. **Manufacture and solve it.** If fabrication is sampled, draw dimensional and local property errors. Check the numbers against the schema’s physical limits in their declared units, convert to SI, then solve for dependent quantities. With geometry variation, a second solve establishes the mask radius, integer order and nominal coupling of that world. A negative monitor responsivity, for example, now identifies the field, world and element that failed. [Device relations and fabrication](../mrm/params/realization/device_solution.py)
3. **Build the live plant inputs.** Assemble the rings, laser, heaters, sensors, timing and data path. The heat response uses each world’s heater calibration, optical absorption and coupling settings. For a monitor 25 µm from a heater, its coupling fraction equals the nearest-neighbor fraction times the reference distance divided by 25 µm, limited by the configured floor and cap. The result is in `bank.thermal.system`. [Assembly entry point](../mrm/params/realize.py) · [Two-device check](../tests/verification/test_params_realize.py)
4. **Check the device before the first tick.** Required plant inputs and the full-scale value of each active driver must be finite. Timing settings must yield valid integer periods and integration windows. Relative relation residuals must be at most `1e-12`. [Physical inputs](../mrm/params/realization/checks.py) · [Timing checks](../mrm/params/realization/device_timing.py)

The model also checks the lag from cross-ring optical heating. It multiplies the one-tick thermal response in K/W by an estimated slope of absorbed optical power in W/K, sums the neighboring contributions and requires a gain below 0.05. An input-only call with `thermal_hook=None` builds just those paths for the same check. The slope assumes an isolated Lorentzian driven by the strongest input line. Split or overlapping resonances can have different slopes. [Feedback estimate](../mrm/params/realization/heat.py)

## Where can I inspect a particular result?

The resolved experiment YAML gives the setup. The manifest records which case, seeds, overrides and choices produced the result. To inspect individual ring values before running, use the Python example above and select the same world. A base integer seed assigns world index `b` the seed `base + b` for ordinary independent sampling. A Latin hypercube spreads the whole batch across probability intervals, so reproducing a world requires reproducing that design. [Run records](ENGINE.md) · [Experiment and replay guide](guide/experiment/main.pdf)

| Question | Open |
| --- | --- |
| Which fields change the measured optical, electrical or thermal response? | [Searchable device field list](parameter-keys.md) · [G26 values](PARAMETERS.md) |
| Which quantities does the live plant read, and in what units? | [Runtime parameter groups](../mrm/params/realization/properties.py) · [Variable explorer](variables/index.html) |
| Which optical or thermal quantities are solved from other inputs? | [Relation groups](../mrm/params/relations.py) · [How the physical evidence was used](guide/evidence/main.pdf) |
| What do the historical study alternatives and assumptions mean? | [Earlier detailed parameter specification](../archive/docs/parameter_format_reference.md) · [Current limitations](KNOWN_ISSUES.md) |
