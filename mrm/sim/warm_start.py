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
    solve_locked_steady_state,
)

# constants
# `run(..., heater_code=<mode>)` / `warm_start_codes` modes
WARM_START_MODES = ("locked_steady_state", "locked_steady_state_reachable")


# old mode names (before 2026-10-21), still accepted - {old: new}
WARM_START_ALIASES = {"quasi_static": "locked_steady_state",
                      "quasi_static_reachable": "locked_steady_state_reachable"}


# warm start
# the warm-start mode name of `mode` (an old alias of `WARM_START_ALIASES` becomes its new name).
def warm_start_mode(mode: str) -> str:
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
def warm_start_codes(
    plant: Plant,
    cfg,
    *,
    mode: str = "locked_steady_state",
    return_no_code: bool = False,
) -> np.ndarray | tuple[
    np.ndarray,
    np.ndarray,
]:
    codes, no_code, _, _ = _warm_start_codes(plant, cfg, mode, stacklevel=3)
    return (codes, no_code) if return_no_code else codes


# return reset-tick data signals as `(B, N)` arrays for the static survey.
# read driver enable, swing scale, transition density, and ones density from the scenario values already evaluated during reset.
def reset_data_state(plant: Plant) -> dict:
    layout = plant.scen_arrays.layout
    reset_values = plant.S.sc_v0
    out = {}
    for k in DATA_STATE_KEYS:
        offset, width = layout[f"data.{k}"]
        out[k] = np.array(reset_values[:, offset:offset + width], float)
    return out


# return warm-start codes and masks for missing codes, supply limits, and order hops.
# survey distinct reset ambients and biases once, then select each world's point.
# codes, missing-code masks, and hop masks have shape `(B, N)`.
# supply-limit masks have shape `(B,)`.
# substitute code_min for a missing code.
def _warm_start_codes(
    plant: Plant,
    cfg,
    mode: str,
    stacklevel: int = 2,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    mode = warm_start_mode(mode)
    if mode not in WARM_START_MODES:
        raise ValueError(f"heater_code mode must be one of {WARM_START_MODES}, got {mode!r}")
    plant_params = plant.pp
    B = int(plant_params.batch)
    t_base_c = plant.S.world_float[:, kernel.WF_T_BASE0] - 273.15
    bias_v = plant.S.ring_float[:, kernel.RF_BI_VT, :].mean(axis=1)
    # one survey on the grid of the distinct ambients x the distinct biases of the worlds - world b reads the grid point of its own ambient and bias
    ambients_c, ambient_indices = np.unique(np.round(t_base_c, 6), return_inverse=True)
    biases_v, bias_indices = np.unique(np.round(bias_v, 6), return_inverse=True)
    survey = solve_locked_steady_state(plant_params, cfg=cfg, ambient_c=ambients_c, bias_v=biases_v,
                                       order="reachable" if mode == "locked_steady_state_reachable" else "heater_up",
                                       data_state=reset_data_state(plant))
    codes = np.stack([survey.heater_code[ambient_indices[b], bias_indices[b], b] for b in range(B)])
    supply_limited = np.array([bool(survey.supply_limited[ambient_indices[b], bias_indices[b], b]) for b in range(B)])
    hopped = np.stack([survey.order_hopped[ambient_indices[b], bias_indices[b], b] for b in range(B)])
    if np.any(supply_limited):
        droop = [round(float(survey.supply_scale[ambient_indices[b], bias_indices[b], b]), 4)
                 for b in np.nonzero(supply_limited)[0]]
        warnings.warn(f"warm_start_codes: {int(supply_limited.sum())} of {B} worlds (worlds "
                      f"{np.nonzero(supply_limited)[0].tolist()}, droop factors {droop}) exceed the array heater "
                      f"supply limit at their lock codes: the plant droops every heater, so those rings cannot hold "
                      f"their locks", stacklevel=stacklevel)
    no_code = ~np.isfinite(codes)
    if np.any(no_code):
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
