# Read the material coefficient table and record its source and units.
from __future__ import annotations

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
def data() -> dict:
    with open(_DATA_PATH, "r", encoding="utf-8") as fh:
        document = json.load(fh)
    if document.get("_meta", {}).get("schema") != MODEL_ID:
        raise ValueError(f"{_DATA_PATH} is not schema {MODEL_ID}")
    return document


# the coefficients of material entry `key` of materials.json.
def _coeffs(key: str) -> dict:
    return data()[key]["coefficients"]


# sha256 of `mrm/data/materials.json`.
# extraction sidecars record it as the materials-model input.
@functools.lru_cache(maxsize=1)
def data_sha256() -> str:
    return hashlib.sha256(_DATA_PATH.read_bytes()).hexdigest()


# the `materials` block that an artefact sidecar embeds as an input (docs/ARCHITECTURE.md, '5. Artefact formats').
def materials_provenance(si_level: str = "frey") -> dict:
    return {"schema": MODEL_ID, "file": "mrm/data/materials.json", "sha256": data_sha256(),
            "si_index_model": f"li1980 temperature shape on the {si_level} level" if si_level == "frey"
            else "li1980 (alternative level)", "sio2_index_model": "malitson1965 x n_air + Leviton/Frey dn/dT"}


# `x` as a float ndarray.
def _as_array(x):
    return np.asarray(x, dtype=float)


# return a Python float for scalar results and an ndarray otherwise.
def _float_or_array(x):
    x = np.asarray(x, dtype=float)
    return float(x) if x.ndim == 0 else x


# warn (MaterialRangeWarning) when any value of `x` is outside the supported range [lo, hi].
def _check_range(name: str, x, lo: float | None, hi: float | None, unit: str = "") -> None:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return
    bad_lo = lo is not None and np.nanmin(x) < lo
    bad_hi = hi is not None and np.nanmax(x) > hi
    if bad_lo or bad_hi:
        warnings.warn(f"{name}: evaluated at [{np.nanmin(x):.4g}, {np.nanmax(x):.4g}] {unit}, outside the supported "
                      f"range [{lo}, {hi}] {unit}; the result is an extrapolation",
                      MaterialRangeWarning, stacklevel=3)


# spec = {"nominal" — x, "range" — [lo, hi], ...}.
# corner in nominal | low | high | stress (if present).
def _corner_value(spec: dict, corner: str) -> float:
    if corner == "nominal":
        return float(spec["nominal"])
    if corner == "low":
        return float(spec["range"][0])
    if corner == "high":
        return float(spec["range"][1])
    if corner in spec:
        return float(spec[corner])
    raise ValueError(f"corner must be nominal, low or high (got {corner!r})")


# wavelength in um from `lam_m` (m).
# raises when it is not positive or looks like nm or um.
# warns outside [lo, hi] um.
def _wavelength_um(lam_m, name="lambda", lo=None, hi=None):
    lam = _as_array(lam_m) * 1e6
    if np.any(lam <= 0.0):
        raise ValueError(f"{name}: wavelength must be positive (lam_m in metres)")
    if np.nanmax(lam) > 100.0:
        raise ValueError(f"{name}: lam_m={np.nanmax(lam) / 1e6:g} looks like nm or um; pass metres")
    _check_range(name, lam, lo, hi, "um")
    return lam
