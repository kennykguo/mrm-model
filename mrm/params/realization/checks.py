# Convert values to SI and check the assembled array fields for finite physical inputs.
from __future__ import annotations

from dataclasses import fields
from typing import Any

import numpy as np

from mrm.params import relations, schema
from mrm.params.config import Config
from mrm.params.realization.properties import (
    HeaterParams,
    JunctionParams,
    LaserParams,
    OpticsParams,
    RealizeError,
    ThermalParams,
)
from mrm.params.units import to_si

# fields that may legitimately hold nan (absent optional inputs, or not used by the selected model)
_NAN_ALLOWED = {
    "optics": {"alpha_fca_per_m"},
    "junction": {"v_bi_v", "depletion_exponent", "depletion_a_m", "loss_ratio_q"},
    "heater": {"full_scale_v", "full_scale_a", "full_scale_w"},
}


# required full-scale field by driver code — voltage, current, power
_DRIVER_LAW_FULL_SCALE = {0: "full_scale_v", 1: "full_scale_a", 2: "full_scale_w"}


# reject non-finite required values and missing heater-law full scales.
# allow documented placeholders for optional or unused fields.
# check only the full-scale field required by each world's selected heater driver law.
def _assert_finite(optics: OpticsParams, thermal: ThermalParams, heater: HeaterParams, laser: LaserParams,
                   junction: JunctionParams) -> None:
    bad = []
    for group_name, group in (("optics", optics), ("thermal", thermal), ("laser", laser), ("junction", junction)):
        for field_info in fields(group):
            value = getattr(group, field_info.name)
            if (isinstance(value, np.ndarray) and value.dtype.kind in "fc" and field_info.name not in _NAN_ALLOWED.get(group_name, ())
                    and not np.all(np.isfinite(value))):
                bad.append(f"{group_name}.{field_info.name}")
    for name in ("p_fsr_w", "r_cold_ohm", "r_ref_temp_k", "tcr_per_k"):
        if not np.all(np.isfinite(getattr(heater, name))):
            bad.append(f"heater.{name}")
    for code, full_scale_field in _DRIVER_LAW_FULL_SCALE.items():
        rows = heater.driver_mode[:, 0] == code
        if rows.any() and not np.all(np.isfinite(getattr(heater, full_scale_field)[rows])):
            bad.append(f"heater.{full_scale_field} (needed by driver_mode code {code} in {int(rows.sum())} worlds)")
    if bad:
        raise RealizeError(f"non-finite values after realize(): {', '.join(bad)}; check the inputs of these "
                           f"quantities (an uncertainty draw, a hypothesis choice or a missing key)")


# convert sampled config values to SI and identify known relation members.
# include scalar global values, assigned line wavelengths, and cold resonances.
# the cold resonance is line wavelength minus the sampled offset.
def _si_values(cfg: "Config", leaf_arrays: dict, lam_line: np.ndarray) -> tuple[dict, set]:
    si_values: dict[str, Any] = {}
    for p, a in leaf_arrays.items():
        si_values[p] = to_si(p, a)
    for path, leaf in cfg.leaves.items():
        if path in si_values or leaf.helper_needs_relation:
            continue
        key = schema.lookup(path)
        if key is not None and key.type in ("float", "int") and key.level == "global" and not isinstance(
                leaf.value, list):
            si_values[path] = to_si(path, leaf.value)
    si_values["derived.optics.lambda_line_m"] = lam_line
    si_values["derived.optics.lambda_res_cold_m"] = lam_line - si_values[relations.P_OFFSET]
    given = {p for p in si_values if p in cfg.leaves and not cfg.leaves[p].helper_needs_relation}
    given |= {"derived.optics.lambda_line_m", "derived.optics.lambda_res_cold_m"}
    return si_values, given
