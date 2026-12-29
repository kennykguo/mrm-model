"""Heater feedback for an eight-ring transmitter.

Each simulated bank gets its own controller. The adapter collects monitor
samples, passes a block to the controller, and sends its next heater code at
each update. The original controller, the tuned controller and the version
with fade recovery share this interface. See docs/results/LIGHT-LOSS-RECOVERY.md for a run.
"""
