# Read the material coefficient table and record its source and units.
from __future__ import annotations

from numpy.typing import ArrayLike

import functools
import hashlib
import json
import pathlib
import warnings

import numpy as np

from mrm.units import C0, H_PLANCK, K_B, Q_E

MODEL_ID = "materials/1"
LAM_REF_M = 1.31e-6                       # O-band design wavelength used by the tables, m
_DATA_PATH = pathlib.Path(__file__).resolve().parents[1] / "data" / "materials.json"

K_B_EV = K_B / Q_E                        # Boltzmann constant, eV/K
HC_EV_UM = H_PLANCK * C0 / Q_E * 1e6      # h c / q, eV um (1.239841984)


# a material model was evaluated outside the range its source supports (the result is an extrapolation).
class MaterialRangeWarning(UserWarning):
    pass


# data access
# the parsed `mrm/data/materials.json` (schema `materials/1`).
# Treat it as read-only.
@functools.lru_cache(maxsize=1)
def io_material_data(
) -> (
    dict  # return = table (source units) - cached source records including coefficients, validity and references - type dict
):
    # Read the packaged coefficient file in UTF-8 so publication and unit text survive intact.
    with open(_DATA_PATH, "r", encoding="utf-8") as fh:
        document = json.load(fh)
    # The field meanings used below depend on the declared version of the material schema.
    if document.get("_meta", {}).get("schema") != MODEL_ID:
        # A different schema could attach another unit or meaning to the same key.
        raise ValueError(f"{_DATA_PATH} is not schema {MODEL_ID}")
    return document


# the coefficients of material entry `key` of materials.json.
def helper_material_coefficients(
    key: str,  # key = entry (1) - material record key in materials.json - type str scalar
) -> (
    dict  # return = coefficients (source units) - recorded numerical constants for the specified material property - type dict
):
    return io_material_data()[key]["coefficients"]


# sha256 of `mrm/data/materials.json`.
# extraction sidecars record it as the materials-model input.
@functools.lru_cache(maxsize=1)
def io_material_digest(
) -> (
    str  # return = digest (1) - SHA-256 fingerprint of the coefficient file - type str scalar
):
    return hashlib.sha256(_DATA_PATH.read_bytes()).hexdigest()


# the `materials` block that an artefact sidecar embeds as an input (docs/reference/ARCHITECTURE.md, '5. Saved solver tables').
def packing_material_sources(
) -> (
    dict  # return = inputs (1) - schema, source path, data digest and index laws used in extraction - type dict
):
    return {"schema": MODEL_ID, "file": "mrm/data/materials.json", "sha256": io_material_digest(),
            "si_index_model": "li1980 temperature shape on the frey level", "sio2_index_model": "malitson1965 x n_air + Leviton/Frey dn/dT"}


# `x` as a float ndarray.
def helper_material_array(
    x: ArrayLike,  # x = value (native units) - numerical material values supplied to this operation, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    np.ndarray  # return = values (input units) - floating-point values with the same shape as the supplied scalar or array - type np.ndarray
):
    return np.asarray(x, dtype=float)


# return a Python float for scalar results and an ndarray otherwise.
def packing_material_value(
    x: ArrayLike,  # x = value (native units) - numerical material values supplied to this operation, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = value (input units) - a Python float for a scalar or a floating array for a set of conditions, broadcast over the supplied physical conditions - type float | np.ndarray
):
    x = np.asarray(x, dtype=float)
    # Return a Python number only for a scalar. Keep the independent wavelength and temperature axes of arrays.
    return float(x) if x.ndim == 0 else x


# warn (MaterialRangeWarning) when any value of `x` is outside the supported range [lo, hi].
def validation_material_range(
    name: str,  # name = quantity (1) - human-readable property name attached to a range warning - type str scalar
    x: ArrayLike,  # x = value (native units) - numerical material values supplied to this operation, broadcast over the supplied physical conditions - type ArrayLike
    lo: float | None,  # lo = lower (input units) - lower supported value or an open endpoint - type float | None
    hi: float | None,  # hi = upper (input units) - upper supported value or an open endpoint - type float | None
    unit: str = '',  # unit = unit (1) - unit label printed alongside the values - type str scalar
) -> (
    None  # return = None - warn about extrapolation and reject nonfinite physical inputs - type None
):
    x = np.asarray(x, dtype=float)
    # An empty sample contains no condition that could exceed either measurement boundary.
    if x.size == 0:
        # Stop before taking a minimum or maximum on the empty set.
        return
    # Missing or infinite values give no physical condition to compare with the source.
    if not np.all(np.isfinite(x)):
        # A range warning would imply that an extrapolated numerical value could be reported.
        raise ValueError(f"{name}: expected finite values in {unit}")
    minimum, maximum = float(x.min()), float(x.max())
    # Unit conversion can round an endpoint by one representable value, for example 1360 nm expressed in micrometres.
    bad_lo = lo is not None and minimum < np.nextafter(lo, -np.inf)
    bad_hi = hi is not None and maximum > np.nextafter(hi, np.inf)
    # Warn once with the extremes of the supplied batch when any sample needs extrapolation.
    if bad_lo or bad_hi:
        warnings.warn(f"{name}: evaluated at [{minimum:.4g}, {maximum:.4g}] {unit}, outside the supported "
                      f"range [{lo}, {hi}] {unit}; the result is an extrapolation",
                      MaterialRangeWarning, stacklevel=3)


# spec = {"nominal" — x, "range" — [lo, hi], ...}.
# corner in nominal | low | high | stress (if present).
def helper_material_corner(
    spec: dict,  # spec = bounds (property units) - nominal material value and its cited alternatives - type dict
    corner: str,  # corner = corner (1) - nominal value or an uncertainty endpoint listed in the source record - type str scalar
) -> (
    float  # return = value (property units) - physical value at the requested point of the cited uncertainty range - type float scalar
):
    # The nominal corner selects the central estimate quoted by the source.
    if corner == "nominal":
        # This value can differ from the midpoint of the accepted range.
        return float(spec["nominal"])
    # The low corner selects the lower recorded physical coefficient.
    if corner == "low":
        # Source ranges put the lower endpoint first.
        return float(spec["range"][0])
    # The high corner selects the upper recorded coefficient.
    if corner == "high":
        # Source ranges put the upper endpoint second.
        return float(spec["range"][1])
    # Some fits include a separate stress value from another measurement.
    if corner == "stress" and corner in spec:
        # Use it only for a material record that actually names this extra case.
        return float(spec[corner])
    raise ValueError(f"unknown material corner {corner!r}. Use nominal, low, high or a listed stress value.")


# wavelength in um from `lam_m` (m).
# raises when it is not positive or looks like nm or um.
# warns outside [lo, hi] um.
def helper_wavelength_microns(
    lam_m: ArrayLike,  # lam_m = wavelength (m) - vacuum wavelength of the incident light, broadcast over the supplied physical conditions - type ArrayLike
    name: str = 'lambda',  # name = quantity (1) - human-readable property name attached to a range warning - type str scalar
    lo: float | None = None,  # lo = lower (input units) - lower supported value or an open endpoint - type float | None
    hi: float | None = None,  # hi = upper (input units) - upper supported value or an open endpoint - type float | None
) -> (
    np.ndarray | np.floating  # return = wavelength (um) - vacuum wavelength in the units of the source equation, same shape as the input - type np.ndarray | np.floating
):
    # Multiply metres by one million to use the micrometre units of the source equations.
    lam = helper_material_array(lam_m) * 1e6
    # A vacuum wavelength must be positive.
    if np.any(lam <= 0.0):
        # A sign or unit error would invalidate dispersion and photon-energy calculations.
        raise ValueError(f"{name}: wavelength must be positive (lam_m in metres)")
    # Values above 100 micrometres are far outside these optical fits and usually indicate a unit error.
    if np.any(lam > 100.0):
        # Show the largest input in the caller's units so the offending wavelength is easy to identify.
        raise ValueError(f"{name}: lam_m={np.max(lam) / 1e6:g} looks like nm or um; pass metres")
    validation_material_range(name, lam, lo, hi, "um")
    return lam
