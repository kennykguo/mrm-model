# model the ring bank's physical state and hardware interfaces.
# optics.py      ring and bus power — through, drop, absorbed, and reflected light.
# phase.py       temperature, bias, and wavelength to phase, coupling, and loss.
# selfheat.py    temperature consistent with the optical heat absorbed at that temperature.
# thermal.py     heat paths, thermal-model assembly, and exact first-order lag updates.
# electrical.py  heater and bias actuators, junction tables, and data-activity heat.
# sensing.py     photodiodes, front ends, ADCs, temperature sensors, readbacks, and faults.
# laser.py       line frequencies, power, drift, noise, and line enable.
# datapath.py    ones counts, bit statistics, BER, and delivered error counts.
# io.py          sensor-channel mapping and the controller's command pipeline.
# plant.py       Plant — the Python interface to the compiled engine and its internal Truth.
# start with optics.physics_evaluate_exact_ring_response for one ring's optical response.
# phase.physics_evaluate_ring_optical_inputs supplies its phase and loss inputs.
# mrm.sim.kernel advances the coupled plant in simulation ticks.
