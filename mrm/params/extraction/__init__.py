# offline physics solvers that write device data for the simulator.
# start with common.py for cross-sections, material indices, meshes, and optical mode solving.
# then read modes.py for ring properties and coupling.py for power transfer between the ring and bus waveguides.
# thermal_fem.py solves heat flow.
# mor.py reduces that heat model to a small set of shared time constants for the runtime.
# solvers write JSON or NPZ data plus sidecars with inputs, tool versions, and hashes.
# runtime code reads the artifacts without importing these solvers.
# run solver jobs through `tools/memguard.py --heavy`.
# see docs/reference/ARCHITECTURE.md for artifact formats.
