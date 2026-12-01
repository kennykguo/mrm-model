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
from mrm.params.units import helper_to_si

# fields that may legitimately hold nan (absent optional inputs, or not used by the selected model)
_NAN_ALLOWED = {
    "optics": {"alpha_fca_per_m"},
    "junction": {"loss_ratio_q"},
}


# required full-scale field by driver code — voltage, current, power
_DRIVER_LAW_FULL_SCALE = {0: "full_scale_v", 1: "full_scale_a", 2: "full_scale_w"}


# reject non-finite required values and missing heater-law full scales.
# allow documented placeholders for optional or unused fields.
# check only the full-scale field required by each world's selected heater driver law.
def _validation_finite_device_inputs(
    optics: OpticsParams,  # optics = optics (SI units) - realized optical inputs for each ring and world - type OpticsParams
    thermal: ThermalParams,  # thermal = thermal (SI units) - heat response and tuning coefficients for each world - type ThermalParams
    heater: HeaterParams,  # heater = heater (SI units) - electrical drive settings and full scales by world - type HeaterParams
    laser: LaserParams,  # laser = laser (SI units) - source parameters for the simulated lines - type LaserParams
    junction: JunctionParams,  # junction = junction (SI units) - voltage response of the active ring material - type JunctionParams
) -> (
    None  # return = None - raise RealizeError listing unusable required device inputs - type None
):
    bad = []
    # Check the numerical groups that feed the optical and thermal equations in every world.
    for group_name, group in (("optics", optics), ("thermal", thermal), ("laser", laser), ("junction", junction)):
        # Check the float and complex arrays declared by each group.
        for field_info in fields(group):
            value = getattr(group, field_info.name)
            # Labels, integer indices and scalar settings have no missing floating-point coefficients to check.
            if not isinstance(value, np.ndarray) or value.dtype.kind not in "fc":
                continue
            valid = np.isfinite(value)
            # An optional coefficient can be absent (NaN), while an infinite coefficient has no physical meaning.
            if field_info.name in _NAN_ALLOWED.get(group_name, ()):
                valid |= np.isnan(value)
            # One unusable member is enough to invalidate its world.
            if not np.all(valid):
                bad.append(f"{group_name}.{field_info.name}")
    # The heater power and resistance law are required for all three driver types.
    for name in ("p_fsr_w", "r_cold_ohm", "r_ref_temp_k", "tcr_per_k"):
        # A missing heater calibration would make the predicted heat indeterminate.
        if not np.all(np.isfinite(getattr(heater, name))):
            bad.append(f"heater.{name}")
    # Each driver type has its own required voltage, current or power limit.
    for code, full_scale_field in _DRIVER_LAW_FULL_SCALE.items():
        rows = heater.driver_mode[:, 0] == code
        # An unused full scale may be missing in other worlds without invalidating this driver.
        if rows.any() and not np.all(np.isfinite(getattr(heater, full_scale_field)[rows])):
            # Count the worlds using this driver so the diagnostic identifies the affected part of the batch.
            bad.append(f"heater.{full_scale_field} (needed by driver_mode code {code} in {int(rows.sum())} worlds)")
    # Report all affected physical inputs together before starting the plant.
    if bad:
        raise RealizeError(f"non-finite values after device assembly: {', '.join(bad)}; check the inputs of these "
                           f"quantities (an uncertainty draw, a hypothesis choice or a missing key)")


# Report the first manufactured input that lies outside the device model's numerical domain.
def _validation_sampled_field(
    path: str,  # path = field (1) - physical quantity as named in the preset - type str scalar
    values: np.ndarray,  # values = draws (field units) - sampled values with shape (worlds, elements) where elements counts die, ring or line entries - type np.ndarray
) -> (
    None  # return = None - raise a diagnostic naming the field and world for an impossible value - type None
):
    limits = schema.SCHEMA[path].bounds
    valid = np.isfinite(values)
    # The schema limits are in native field units, before conversion to SI or use in the relations.
    if limits is not None:
        # Both endpoints are admissible for a closed interval.
        valid &= (values >= limits[0]) & (values <= limits[1])
    # Give the experiment author the exact world and element to reproduce.
    if not np.all(valid):
        world, element = np.argwhere(~valid)[0]
        value = values[world, element]
        # A missing finite draw and a finite physically inadmissible draw have different remedies.
        reason = f"outside the physical bounds {list(limits)}" if np.isfinite(value) else "non-finite"
        # Stop before an impossible field reaches the unit conversion and relation solve.
        raise RealizeError(f"{path}: world {world}, element {element} has {value!s} ({reason})")


# convert sampled config values to SI and identify known relation members.
# include scalar global values, assigned line wavelengths, and cold resonances.
# the cold resonance is line wavelength minus the sampled offset.
def _assembly_si_inputs(
    cfg: Config,  # cfg = device (mixed units) - resolved preset in its declared units - type Config
    leaf_arrays: dict,  # leaf_arrays = draws (field units) - device inputs expanded by world and physical element - type dict
    lam_line: np.ndarray,  # lam_line = wavelength (m) - laser wavelength assigned to each ring; world and ring axes broadcast - type float64 ndarray, shape matches per-ring inputs
) -> tuple[
    dict,  # return[0] = values (SI units) - sampled and shared numeric inputs keyed by physical path - type dict
    set,  # return[1] = anchors (1) - supplied inputs available before solving the physical relations - type set
]:
    si_values: dict[str, Any] = {}
    # Every sampled array is still in the units named in its preset key.
    for p, a in leaf_arrays.items():
        _validation_sampled_field(p, a)
        si_values[p] = helper_to_si(p, a)
    # Shared scalar settings do not have a separate array in each world.
    for path, leaf in cfg.leaves.items():
        # Keep the sampled value. A relation supplies any input still marked for derivation.
        if path in si_values or leaf.helper_needs_relation:
            continue
        key = schema.SCHEMA.get(path)
        # Only global numeric scalars belong in the physical relation context.
        if key is not None and key.type in ("float", "int") and key.level == "global" and not isinstance(
                leaf.value, list):
            si_values[path] = helper_to_si(path, leaf.value)
    si_values["derived.optics.lambda_line_m"] = lam_line
    # The preset offset measures laser wavelength minus the cold resonance wavelength.
    si_values["derived.optics.lambda_res_cold_m"] = lam_line - si_values[relations.P_OFFSET]
    given = {p for p in si_values if p in cfg.leaves and not cfg.leaves[p].helper_needs_relation}
    given |= {"derived.optics.lambda_line_m", "derived.optics.lambda_res_cold_m"}
    return (
        si_values,
        given,
    )
