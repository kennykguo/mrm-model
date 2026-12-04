# The four-ring controller inside the eight-ring experiment

Every 100 µs in the nominal run, the controller collects a block of monitor readings. It looks for the small tones it added to the heaters, estimates where each ring sits relative to its laser, and plans the next block of heater commands. Look in the [experiment guide](../../../../docs/tlc/README.md) to see how this behaves on eight rings.

| Follow the signal | Code |
| --- | --- |
| Add a small probe to each heater. Clean the incoming monitor samples and measure the response at each probe frequency. | `b1_dither.py`, `b2_conditioner.py`, `b3_lockin.py` |
| Predict thermal motion and correct that estimate from the monitor. | `b4_thermal_model.py`, `b4_ukf.py` |
| Choose a target, decide whether to track or search, and calculate a heater command. | `b5_supervisor.py`, `b6_setpoints.py`, `b7_mpc.py`, `b7_pi.py` |
| Limit the output, record alarms and update the controller's estimates of heater gain and coupling. | `b8_output.py`, `b9_diagnostics.py`, `b10_calibration.py` |
| Follow one complete update. | `controller.py` |

## Where the code came from

The source is the [ECE496 four-ring controller at ae9556b](https://github.com/msilve160/ECE496_project/tree/ae9556b80fbc08bf1bd207d6b6dee69eabeeb0a4/thermal_control). Its Apache 2.0 [license](LICENSE) and file headers are included. The first port allowed a different ring count and supplied device parameters through the controller interface. The current port gives the functions descriptive names and documents their inputs, units and array shapes. The [original change list](../../../../archive/tlc/ca25c5e/CORE_CHANGES.md) records the changes from ECE496 to the fork.

The source comparison uses the four-ring ECE496 simulator as a test fixture. Six runs check that the port gives the same heater, mode and state traces at three operating conditions with two probe shapes. Two more tests compare steady operation and heating with published scores. Those scores came from an earlier noise model. Their tests use the noise settings from that publication. The eight-ring experiments use the current G26 plant.
