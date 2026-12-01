# Translate a settled operating point into the initial state of a time-domain run.
from __future__ import annotations

import warnings

import numpy as np

from mrm.plant.plant import Plant
from mrm.sim import kernel
from mrm.sim.lock_conditions import (
    DATA_STATE_KEYS,
)
from mrm.sim.steady_state import (
    solver_locked_steady_state,
)
from mrm.params.config import Config

# constants
# `physics_run_scenario(..., heater_code=<mode>)` / `solver_warm_start_codes` modes
WARM_START_MODES = ("locked_steady_state", "locked_steady_state_reachable")


# old mode names (before 2026-10-21), still accepted - {old: new}
WARM_START_ALIASES = {"quasi_static": "locked_steady_state",
                      "quasi_static_reachable": "locked_steady_state_reachable"}


# warm start
# the warm-start mode name of `mode` (an old alias of `WARM_START_ALIASES` becomes its new name).
def helper_warm_start_mode_name(
    mode: str,  # mode = mode (1) - warm-start mode name, or an old name listed in WARM_START_ALIASES - type str scalar
) -> (
    str  # return = mode (1) - current warm-start mode name, or the input unchanged when it is not an old alias - type str scalar
):
    # an unknown name passes through unchanged so the caller can reject it against WARM_START_MODES.
    return WARM_START_ALIASES.get(mode, mode)


# return integer heater codes shaped `(B, N)` from the static lock survey.
# `locked_steady_state` finds the best stable relOMA point on each assigned line at the world's reset ambient and mean bias.
# `locked_steady_state_reachable` also moves a ring to the next bluer order when its original lock would need negative heater power.
# repeat when added crosstalk forces another ring to hop.
# legacy quasi_static aliases map to these modes.
# use the reset data state, including missing traffic heat.
# omit aggressor power, scenario laser offsets, and transient filtering by unlocked rings.
# the survey assumes a locked bank.
# `settle=True` in run initializes the thermal state.
# warn when a ring lacks a finite code and replace it with code_min.
# warn when bank power exceeds the supply but retain those codes for the plant's droop law.
# a supply-limited bank cannot hold all requested locks.
# `return_no_code` also returns the boolean mask for rings without a code.
# the run manifest records this mask, supply limits, and order hops.
# axes - B = worlds, N = rings.
def solver_warm_start_codes(
    plant: Plant,  # plant = plant (mixed units) - realized device parameters and reset simulation state - type Plant
    cfg: Config,  # cfg = settings (1) - unsampled configuration for the plant's already realized device - type Config
    *,
    mode: str = "locked_steady_state",  # mode = mode (1) - name in WARM_START_MODES or an old alias in WARM_START_ALIASES - type str scalar
    return_no_code: bool = False,  # return_no_code = flag (1) - also return the mask of rings without a lock code - type bool scalar
) -> np.ndarray | tuple[  # return = codes (codes) - initial heater code of each ring when return_no_code is False - type int64 ndarray, shape (B, N)
    np.ndarray,  # return[0] = codes (codes) - initial heater code of each ring - type int64 ndarray, shape (B, N)
    np.ndarray,  # return[1] = no_code (1) - rings without a finite lock code that start at code_min - type bool ndarray, shape (B, N)
]:
    codes, no_code, _, _ = _solver_warm_start_codes_and_masks(plant, cfg, mode, stacklevel=3)
    # return_no_code selects the pair that includes the missing-code mask.
    return (codes, no_code) if return_no_code else codes


# return reset-tick data signals as `(B, N)` arrays for the static survey.
# read driver enable, swing scale, transition density, and ones density from the scenario values already evaluated during reset.
# axes - B = worlds, N = rings.
def packing_reset_data_state(
    plant: Plant,  # plant = plant (mixed units) - realized device with scenario values evaluated at reset - type Plant
) -> (
    dict  # return = data_state (1) - driver_enable, swing_scale, transition_density and ones_density at the reset tick, each a float array of shape (B, N) - type dict
):
    layout = plant.scen_arrays.layout
    reset_values = plant.S.sc_v0
    out = {}
    # copy each data signal from its slot in the packed reset scenario values.
    for k in DATA_STATE_KEYS:
        # the scenario layout gives each signal's offset and width in sc_v0.
        offset, width = layout[f"data.{k}"]
        out[k] = np.array(reset_values[:, offset:offset + width], float)
    return out


# return warm-start codes and masks for missing codes, supply limits, and order hops.
# survey distinct reset ambients and biases once, then select each world's point.
# codes, missing-code masks, and hop masks have shape `(B, N)`.
# supply-limit masks have shape `(B,)`.
# substitute code_min for a missing code.
# axes - B = worlds, N = rings.
def _solver_warm_start_codes_and_masks(
    plant: Plant,  # plant = plant (mixed units) - realized device parameters and reset simulation state - type Plant
    cfg: Config,  # cfg = settings (1) - unsampled configuration for the plant's already realized device - type Config
    mode: str,  # mode = mode (1) - name in WARM_START_MODES or an old alias in WARM_START_ALIASES - type str scalar
    stacklevel: int = 2,  # stacklevel = frames (1) - warnings.warn stack level that attributes a warning to the caller - type int scalar
) -> tuple[
    np.ndarray,  # return[0] = codes (codes) - initial heater code of each ring, code_min where no lock code exists - type int64 ndarray, shape (B, N)
    np.ndarray,  # return[1] = no_code (1) - rings without a finite lock code - type bool ndarray, shape (B, N)
    np.ndarray,  # return[2] = supply_limited (1) - worlds whose lock codes exceed the array heater supply - type bool ndarray, shape (B,)
    np.ndarray,  # return[3] = hopped (1) - rings moved to a bluer order in reachable mode - type bool ndarray, shape (B, N)
]:
    # old mode names map to their current names before validation.
    mode = helper_warm_start_mode_name(mode)
    # the survey supports only the two warm-start modes.
    if mode not in WARM_START_MODES:
        raise ValueError(f"heater_code mode must be one of {WARM_START_MODES}, got {mode!r}")
    plant_params = plant.pp
    B = int(plant_params.batch)
    # the survey grid takes the reset base temperature in degC.
    t_base_c = plant.S.world_float[:, kernel.WF_T_BASE0] - 273.15
    # each world is surveyed at its mean bias DAC target voltage over rings.
    bias_v = plant.S.ring_float[:, kernel.RF_BI_VT, :].mean(axis=1)
    # one survey on the grid of the distinct ambients x the distinct biases of the worlds - world b reads the grid point of its own ambient and bias
    ambients_c, ambient_indices = np.unique(np.round(t_base_c, 6), return_inverse=True)
    biases_v, bias_indices = np.unique(np.round(bias_v, 6), return_inverse=True)
    # reachable mode lets the survey move a ring to the next bluer order instead of requiring negative heater power.
    survey = solver_locked_steady_state(plant_params, cfg=cfg, ambient_c=ambients_c, bias_v=biases_v,
                                       order="reachable" if mode == "locked_steady_state_reachable" else "heater_up",
                                       data_state=packing_reset_data_state(plant))
    # each world reads the survey point at its own ambient and bias.
    codes = np.stack([survey.heater_code[ambient_indices[b], bias_indices[b], b] for b in range(B)])
    supply_limited = np.array([bool(survey.supply_limited[ambient_indices[b], bias_indices[b], b]) for b in range(B)])
    hopped = np.stack([survey.order_hopped[ambient_indices[b], bias_indices[b], b] for b in range(B)])
    # warn when bank power exceeds the supply but retain those codes for the plant's droop law.
    if np.any(supply_limited):
        # report the shared drive scale that the supply limit imposes on each limited world.
        droop = [round(float(survey.supply_scale[ambient_indices[b], bias_indices[b], b]), 4)
                 for b in np.nonzero(supply_limited)[0]]
        warnings.warn(f"warm_start_codes: {int(supply_limited.sum())} of {B} worlds (worlds "
                      f"{np.nonzero(supply_limited)[0].tolist()}, droop factors {droop}) exceed the array heater "
                      f"supply limit at their lock codes: the plant droops every heater, so those rings cannot hold "
                      f"their locks", stacklevel=stacklevel)
    # the survey marks a missing code with NaN.
    no_code = ~np.isfinite(codes)
    # warn when a ring lacks a finite code and replace it with code_min.
    if np.any(no_code):
        # count the rings without a code and list the worlds that contain them.
        warnings.warn(f"warm_start_codes: {int(no_code.sum())} of {no_code.size} rings have no locked-steady-state "
                      f"lock code (worlds {sorted(set(np.nonzero(no_code)[0].tolist()))}); they start at code_min",
                      stacklevel=stacklevel)
        codes = np.where(no_code, float(plant.heater_params.code_lo), codes)
    return (
        np.rint(codes).astype(np.int64),
        no_code,
        supply_limited,
        hopped,
    )
