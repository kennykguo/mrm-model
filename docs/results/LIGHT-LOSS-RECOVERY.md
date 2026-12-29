# Recovery after a loss of light

**The question:** a connector is knocked and every ring suddenly gets less light. Can the controller keep all eight rings on their own lasers?

This is hard because the monitor cannot tell "less light" from "ring has drifted". Less light also means less self-heating, so the rings really do move.

## The answer

| Light lost at 10 ms | Controller | Rings on their own laser at the end | Rings on a wrong laser | Average error |
| --- | --- | ---: | ---: | ---: |
| 21% (1 dB) | Earlier version | 0 of 8 | 0 | 59 pm |
| 21% (1 dB) | **Fade recovery** | **8 of 8** | 0 | 2.9 pm |
| 50% (3 dB) | Earlier version | 0 of 8 | 6 | 3,088 pm |
| 50% (3 dB) | **Fade recovery** | **7 of 8** | 0 | 127 pm |
| None, but heat beside the monitors | Earlier version | 2 of 8 | 5 | 1,425 pm |
| None, but heat beside the monitors | **Fade recovery** | **7 of 8** | 0 | 11 pm |
| 50%, with heat beside the monitors | Earlier version | 0 of 8 | 7 | 2,974 pm |
| 50%, with heat beside the monitors | **Fade recovery** | **0 of 8** | 7 | 1,844 pm |

Fade recovery handles a small loss, and nearly handles a large one. **It fails when heat and a large loss arrive together.**

Each row is one run on one nominal chip. These results have not been checked against hardware. The error is the root-mean-square lock error, averaged over the eight rings.

## How fade recovery works

1. **Small loss:** keep tracking, and correct the assumed light level.
2. **Large loss shared by all rings:** sweep the heaters to find the resonances again.
3. **A monitor too hot to trust:** use the heater history of a neighbouring ring instead.

It keeps a small internal model: a resonance curve, a fast and a slow heat response, and the effect of neighbouring heaters. The real simulated chip is more complicated, and that mismatch is part of the test.

In files the fade-recovery controller is `tlc_software_strict_aligned_thermal_fade` and the earlier version is `tlc_arm2`. Both come from the thermal locking controller of a companion student project. [How it is built, with equations](../../mrm/control/tlc/README.md)

## Try it

```sh
.venv/bin/mrm run experiments/reference-aligned-one-db.yaml
```

The same experiment with the earlier version:

```sh
.venv/bin/mrm run experiments/reference-aligned-one-db.yaml --set controller.name=tlc_arm2
```

In `report.txt`, read "Rings unlocked at the end" and "Rings on a foreign line at the end". Then read the longest excursion: a ring can finish locked after losing data on the way. In the 1 dB run the longest gap was 0.28 ms.

| Other situations | Experiment |
| --- | --- |
| Half the light lost | [reference-power-step-tlc.yaml](../../experiments/reference-power-step-tlc.yaml) |
| Heat beside the monitors | [reference-monitor-heater-cycle-tlc.yaml](../../experiments/reference-monitor-heater-cycle-tlc.yaml) |
| Both at once | [reference-hotspot-and-fade.yaml](../../experiments/reference-hotspot-and-fade.yaml) |
| Start from cold, eight chips | [reference-cold-campaign-tlc.yaml](../../experiments/reference-cold-campaign-tlc.yaml) |

## Can these numbers be reproduced?

The number of rings locked on their own laser matches the [original project's report](https://github.com/safregia/mrm-model/blob/ca25c5e544f18ee916e0ce331907812170bf9b5f/docs/tlc/SOFTWARE_STRICT_ALIGNED_THERMAL_FADE.md) in all eight runs. Two details differ. With heat and a 3 dB loss together, this project finds seven rings on a wrong laser and the report gives four. With heat beside the monitors, the earlier controller's error is 1,425 pm here and 2,203 pm in the report. Re-running the original code gave a third value, 2,294 pm, so the reported figure is unconfirmed.
