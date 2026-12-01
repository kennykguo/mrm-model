# Read a snapshot of simulated physical quantities at one time.
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from numpy.typing import NDArray


# hold physical state at the current tick for analysis and the unregistered oracle.
# registered controllers do not receive Truth.
# they receive only their declared sensor channels.
# fields maps TRUTH_FIELDS names to (B, N) arrays.
# truth.name and truth["name"] read these fields.
# per-line chip power, bus output power, and wavelength have shape (B, L).
# out_rl, out_r, and out_l contain all optics outputs, indexed by optics.RING_LINE_OUTPUT_*, RING_OUTPUT_*, and LASER_LINE_OUTPUT_*.
# t_obs contains (B, O) observer temperatures in K.
# obs_names identifies its columns.
# x contains (B, M) thermal lag states.
# heater_applied contains (B, N) latched heater codes.
# conditions holds one control.models.Conditions per world for the last interval.
# see mrm.sim.metrics.TRUTH_FIELDS for temperatures, detuning, absorbed power, and modulation metrics.
@dataclass
class Truth:
    tick: int                  # current tick
    t_s: float                 # tick * dt, s
    fields: dict               # TRUTH_FIELDS name -> (B, N) array
    p_chip_w: np.ndarray       # (B, L) chip-input power per line, W
    p_out_w: np.ndarray        # (B, L) bus-output power per line, W
    lam_m: np.ndarray          # (B, L) line wavelength, m
    out_rl: np.ndarray         # (B, RING_LINE_OUTPUT_ROW_COUNT, N, L) optics outputs per ring and line
    out_r: np.ndarray          # (B, RING_OUTPUT_ROW_COUNT, N) optics outputs per ring
    out_l: np.ndarray          # (B, LASER_LINE_OUTPUT_ROW_COUNT, L) optics outputs per line
    t_obs: np.ndarray          # (B, O) thermal observer temperatures, K
    obs_names: tuple           # the O observer names
    x: np.ndarray | None = None               # (B, M) thermal lag states
    heater_applied: np.ndarray | None = None  # (B, N) latched heater codes
    conditions: list | None = None            # B mrm.control.models.Conditions

    # expose a named per-ring quantity as an attribute of the physical snapshot.
    # axes - B = simulated worlds, N = rings or lanes.
    def __getattr__(
        self: Truth,  # self = snapshot (mixed units) - physical quantities at the captured tick - type Truth
        name: str,  # name = name (1) - requested physical trace field - type str scalar
    ) -> (
        NDArray[np.float64]  # return = y (field units) - requested per-ring trace values - type float64 ndarray, shape (B,N)
    ):
        truth_fields = self.__dict__.get("fields")
        # look in the field dictionary only after dataclass initialization has installed it.
        if truth_fields is not None and name in truth_fields:
            return truth_fields[name]
        raise AttributeError(name)


    # read a per-ring snapshot quantity by its trace name.
    # axes - B = simulated worlds, N = rings or lanes.
    def __getitem__(
        self: Truth,  # self = snapshot (mixed units) - physical quantities at the captured tick - type Truth
        name: str,  # name = name (1) - requested physical trace field - type str scalar
    ) -> (
        NDArray[np.float64]  # return = y (field units) - requested per-ring trace values - type float64 ndarray, shape (B,N)
    ):
        return self.fields[name]
