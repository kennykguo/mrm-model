"""A Python controller that handles B simulated worlds with N rings in each world. N = 8 for now.

### What is this file?
This is a template file.
Copy this file. Rename the class and the controller name used in experiment files. Replace the calculation in "step(...)" with your own function.

### Overview
The monitor measures light leaving the ring's drop port. This example adjusts the heater to hold that reading at
an adjustable fraction of a supplied peak reading.

### Not a full controller
For a controller that measures the peak and can recover after losing the target, see
"mrm/control/baselines/pi_lock.py".

### Sequence of steps
Before its default peak measurement, the ring must already be near the intended laser line on the stable side.
Here, the ring's resonance wavelength is longer than the laser wavelength. The full controller in "pi_lock.py" then performs these tasks -
1. Find the peak. Lower the heater setting in small steps to find the highest monitor reading. The dip moves right to left. The laser stays fixed.
2. Measure the response near the target. Record how much the monitor reading changes for a small heater-setting change. Use the same right-to-left sweep.
3. Hold the target. Adjust the heater to maintain the chosen fraction of the measured peak. Imagine the point at the left of the transmission curve
4. Detect a sudden drop in the monitor reading. Increase the heater setting to return the ring to the stable side. Imagine it starting on the right, moving left, then moving back to the right
5. Adjust correction strength when one heater-setting step produces a different change in power.

### Hyperparameters
"fraction" is a controller hyperparameter - an adjustable setting. Its default is 0.7, or 70% of the monitor peak.
This fraction is not a physical constant.

### What information can this controller use?
Read measurements from "obs" and controller configuration from "spec".
"obs" contains sensor readings, sample times, and settings already applied to the device.
The list in "spec.knowledge" says which device properties the controller is allowed to know.
Use "NominalModel.assembly_from_spec(spec)" to read these permitted properties from "spec.nominal".
Return heater settings as whole numbers.
Do not read "Truth". It contains internal simulation values that are not exposed to the controller as measurements.

Run it - "mrm.sim.runner.physics_run_scenario(cfg, controller=MyIntegralLock(peak_codes=58000), duration_s=5e-3, ...)".
Alternatively, import this module and select "my_integral_lock" in the experiment file.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mrm.control.api import BaseController, ControllerSpec, Observation # shared setup + helpers, controller spec, and measurements available
from mrm.control.baselines.pi_lock import helper_block_inputs # average the new monitor samples and report which rings may update
from mrm.control.registry import assembly_register_controller # controller name setup



@assembly_register_controller("my_integral_lock")
class MyIntegralLock(BaseController):
    """Raise the heater setting when the monitor reading is above the target. Lower it when the reading is below."""
    name = "my_integral_lock"

    @dataclass
    class Params: # supplied calibration and controller settings
        peak_codes: float = 58000.0     # peak monitor reading measured earlier and supplied to this controller
        fraction: float = 0.7           # adjustable target as a fraction of the peak
        k_i_codes: float = 400.0        # larger values make larger heater corrections
        latency_ticks: int = 0          # simulated computation delay; zero adds no delay


    # The full controller:
    #     1. Changes the heater setting in small steps.
    #     2. Reads the monitor ADC after each change.
    #     3. Keeps the largest reading it has seen.
    #     4. Detects when readings start falling after the peak.


    # store the heater code limits and clear the heater commands and monitor averages.
    def reset(
        self: MyIntegralLock,  # self = controller (mixed units) - heater commands and monitor averages for every world and ring - type MyIntegralLock
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - stores the cleared state and the heater code limits on self - type None
        super().reset(spec)
        self.latency_ticks = int(self.params.latency_ticks)
        self.heater_commands_codes = None
        self.monitor_readings_codes = self.assembly_zeros("B", "N")
        self.heater_code_min = float(spec.heater_dac.code_min)
        self.heater_code_max = float(spec.heater_dac.code_max)

    # Called at the configured controller period.
    # axes - B = worlds, N = rings.
    def step(
        self: MyIntegralLock,  # self = controller (mixed units) - heater commands and monitor averages for every world and ring - type MyIntegralLock
        obs: Observation,  # obs = sample (mixed units) - released sensor readings, validity flags and applied settings at this controller step - type Observation
    ) -> dict[str, np.ndarray]:  # return = commands (heater codes) - whole-number heater settings under "tx.heater" - type dict[str, np.ndarray], each int64 with shape (B, N)
        controller_settings = self.params
        if self.heater_commands_codes is None:
            # Start from the heater commands already applied to the device.
            self.heater_commands_codes = np.asarray(obs["tx.heater.applied"], dtype=float).copy()

        # Average the monitor samples released since the previous step, for each world and ring.
        # Without new samples, keep that ring's previous average.
        # can_update_ring is True only if new samples exist, the monitor is valid,
        # and the ring is active. False means keep its heater command unchanged.
        # Both results are arrays with shape (B, N), one entry per world and ring.
        self.monitor_readings_codes, can_update_ring = helper_block_inputs(
            obs, self.monitor_readings_codes
        )
        # The error is the distance from the target reading, as a fraction of the peak reading.
        target_monitor_codes = controller_settings.fraction * controller_settings.peak_codes
        monitor_error_fraction = (
            self.monitor_readings_codes - target_monitor_codes
        ) / controller_settings.peak_codes

        # On this side of the resonance a reading above the target means the ring is too close to the laser line.
        # Raising the heater moves it away, so the correction has the same sign as the error.
        heater_correction_codes = controller_settings.k_i_codes * monitor_error_fraction
        proposed_heater_commands_codes = self.heater_commands_codes + heater_correction_codes
        # Keep the stored command inside the heater range so it cannot keep growing past a limit.
        limited_heater_commands_codes = np.clip(
            proposed_heater_commands_codes, self.heater_code_min, self.heater_code_max
        )
        self.heater_commands_codes = np.where(
            can_update_ring, limited_heater_commands_codes, self.heater_commands_codes
        )
        return {"tx.heater": np.rint(self.heater_commands_codes).astype(np.int64)}

    # Report the stored heater command and whether each ring is close to its target reading.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: MyIntegralLock,  # self = controller (mixed units) - heater commands and monitor averages for every world and ring - type MyIntegralLock
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - "integrator" in heater codes and the "locked" flag - type dict[str, np.ndarray], each shape (B, N)
        controller_settings = self.params
        # A ring counts as locked when its reading is within 2% of the peak from the target fraction.
        monitor_fraction_of_peak = self.monitor_readings_codes / controller_settings.peak_codes
        is_near_target = np.abs(monitor_fraction_of_peak - controller_settings.fraction) < 0.02
        # Before the first step there is no heater command yet, so report zeros.
        return {
            "integrator": (
                self.heater_commands_codes.copy()
                if self.heater_commands_codes is not None
                else self.assembly_zeros("B", "N")
            ),
            "locked": is_near_target,
        }
