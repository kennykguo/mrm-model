# Glossary

Plain meanings for the words, symbols and short codes used in this project. Saved runs and tests depend on the codes, so the software keeps them.

## Devices

Every device file has a long descriptive name and a short alias. Both load the same file. These pages use the long name.

| You may see | It means |
| --- | --- |
| **Lightmatter 2026 eight-ring transmitter**, **default device**, `lightmatter_2026_eight_ring_transmitter` | The default device: Lightmatter's eight-ring transmitter, published at the OFC conference in 2026. Short alias `lightmatter_2026_eight_ring_transmitter`, also written Lightmatter 2026. The G stands for generation. |
| **2025 test chip**, `lightmatter_2025_single_ring_test_device` | Lightmatter's earlier single-ring device, published in 2025. Several properties of the 2026 device are borrowed from it. Short alias `lightmatter_2025_single_ring_test_device`, also written Lightmatter 2025. |
| **Calibrated** device, `lightmatter_2026_eight_ring_transmitter_calibrated` | The 2026 transmitter with some values replaced by a fit to measurements. Short alias `lightmatter_2026_eight_ring_transmitter_calibrated`. |
| `lightmatter_2026_eight_ring_transmitter_slow_heat_response`, `lightmatter_2026_eight_ring_transmitter_slow_heat_response`, `lightmatter_2026_eight_ring_transmitter_thermal_shift_86_pm_per_kelvin`, ... | Variants of the 2026 transmitter with one assumption changed on purpose. [Full list](../mrm/params/presets/README.md) |

## Measurement codes

Each published measurement used by the project has a code. The first letters say what it may be used for.

| Code starts with | It means |
| --- | --- |
| `CAL` | Calibration. The model may be fitted to this value. |
| `VAL` | Validation. This value was set aside first and is only used to test predictions. |
| `BND` | Bound. A limit the model must respect. |
| `EXC` | Excluded. Recorded with the reason it is not used. |

The number only identifies the entry. `VAL-4c`, for example, is "how much the modulation varies over temperature on the 2026 transmitter". [All entries](../mrm/validation/targets/README.md)

Source codes such as `LM26-P` or `R04` name a paper or a research note. [Source list](../mrm/params/sources.yaml)

## Optics

| Word or symbol | Meaning |
| --- | --- |
| **Resonance** | A wavelength that fits a whole number of times around the ring, so light builds up inside it. |
| **Linewidth** (FWHM) | Width of the resonance at half its depth: about 60 GHz, or 0.34 nm, here. |
| **Quality factor** $`Q`$ | Optical frequency divided by linewidth. A high $`Q`$ means a narrow resonance. *Loaded* $`Q`$ includes the light lost to both waveguides. |
| **Free spectral range** (FSR) | Distance from one resonance of a ring to its next: 1.8 THz here. |
| **Thermo-optic effect** | Silicon's refractive index rises with temperature, so a warmer ring resonates at a longer wavelength. |
| **Detuning** | Resonance wavelength minus laser wavelength. Positive means the ring is on the long-wavelength (warm) side of its laser. |
| **Line** | One laser colour. The default device has eight. |
| **Wrong line**, foreign line | A ring has settled on a laser colour that belongs to another ring. |
| **Through port** | Where light leaves after passing the ring. It carries the data. |
| **Drop port** | A second waveguide that takes a small part of the light in the ring to the monitor. |
| **Backscatter**, **splitting** | Roughness can reflect light backwards inside the ring. Strong reflection splits one resonance into two. |
| **Optical modulation amplitude** (OMA) | Power of a "one" minus power of a "zero". *Relative* modulation (`reloma` in files) divides it by the power entering the ring. |
| **Extinction ratio** | Power of a "one" divided by power of a "zero". |
| **pm** | Picometre, a thousandth of a nanometre. Detuning is quoted in pm. |

## Heat

| Word or symbol | Meaning |
| --- | --- |
| **Self-heating** | Light absorbed in the ring warms the ring. |
| **Thermal crosstalk** | Heat from one ring reaching its neighbours. Shortened to `xt` in some setting names. |
| **Thermal impedance** $`Z`$ | Temperature rise per watt, usually in K/mW. |
| **Time constant**, *pole* $`\tau`$ | Time to cover 63% of a response. A "three-pole" response is the sum of three such exponentials. |
| **Aggressor** | A nearby heater switched on to disturb the rings on purpose. |
| **Bistable** | Two stable temperatures exist for the same heater setting. |
| **Undercut** | Silicon removed beneath the ring so heat escapes more slowly. |
| `interim` thermal model | The thermal response used in every normal run. It is tied to published measurements rather than to a field solver. |
| **Reduced-order model** (ROM) | A detailed heat calculation compressed into a few exponentials. |

## Electronics and link

| Word or symbol | Meaning |
| --- | --- |
| **Code** | The whole number sent to a converter. A 16-bit heater code runs from 0 to 65,535. |
| **DAC**, **ADC** | Converters from number to voltage, and from current to number. |
| **Monitor** | The photodiode on the drop port. It is the controller's main sensor. |
| **Dark current** | Current a photodiode gives without light. It grows quickly with temperature. |
| **NRZ** | Non-return-to-zero: two voltage levels, one bit per symbol. |
| **PRBS** | A repeating test pattern that looks like random bits. |
| **Bit error ratio** (BER) | Fraction of bits received wrongly. |

## Control

| Word or code | Meaning |
| --- | --- |
| **Lock** | Holding the resonance at a chosen detuning. The usual test is within 5 pm of the operating point. |
| **Lock error** | Detuning minus the chosen operating point. |
| **Excursion** | A moment when the error leaves the 5 pm band. |
| **Acquisition** | Finding the right resonance after start-up. |
| **Warm start**, **cold start** | Start at the solved operating point, or start with all heaters off. |
| **Dither** | A small deliberate wobble used to sense which way to move. |
| `pi_lock` | Proportional-integral feedback that holds the monitor at a fixed reading. |
| `tlc` (TLC) | Thermal locking controller, from a companion student project. `tlc_arm2` is its retuned version. |
| `_c` at the end of a name | The same controller, compiled to run faster. |

[What each controller does](results/CONTROLLER-COMPARISON.md#controllers)

## Simulation

| Word | Meaning |
| --- | --- |
| **Plant** | Control engineering's word for the thing being controlled: here the simulated chip. |
| **Tick** | One simulation step, 1 µs by default. |
| **World** | One complete eight-ring chip with its own random manufacturing errors. |
| **Case** | A group of worlds run with the same settings. |
| **Nominal** | Using the stated values with no random variation. |
| **Corner** | A device with chosen assumptions pushed to an extreme. |
| **Preset** | A file describing a device. |
| **Scenario** | What changes during a run, such as a heater pulse. |
| **Truth** | Physical values the simulator knows but the controller never sees. |
| **Golden file** | A saved result used to notice if the simulation changes. |
| **Sidecar** | A small file beside a data file that records how it was made. |

Rings are lettered A to H in drawings and numbered 0 to 7 in files: A is 0, H is 7.
