# Thermal conduction, interface resistance and stored heat in the material stack.
from __future__ import annotations

import numpy as np

from mrm.material_properties.cladding import (
    _sio2_kind,
)
from mrm.material_properties.source import (
    _as_array,
    _check_range,
    _coeffs,
    _corner_value,
    _float_or_array,
    data,
)


# thermal transport
# bulk Si thermal conductivity, W/(m K) — 148 (T/300)^-1.3 (Palankovski 2000, printed), ~250-500 K, +/-5 %.
# 167.2 (273 K), 148.0 (300 K), 110.7 (375 K), 101.8 (400 K).
# CRC/TPRC recalled set 168/148/98.9 (within ~3 %).
def k_si_bulk_w_per_m_k(t_k):
    coefficients = _coeffs("k_si_bulk")
    T = _as_array(t_k)
    _check_range("k_si_bulk_w_per_m_k", T, 250.0, 500.0, "K")
    return _float_or_array(coefficients["k300"] * (T / 300.0) ** coefficients["exponent"])


# in-plane thermal conductivity of a single-crystal SOI device layer, W/(m K) (derived Matthiessen fit).
# use 1/k = 1/k_bulk(T) + 1/k_b.
# k_b = 148*(d/d0)*c_p(T)/c_p(300 K), with d0=170 nm.
# the anchor is Aubain and Bandaru 2010 - 90 +/-10 W/(m*K) at 260 nm.
# that anchor permits d0=125-221 nm, with assumed uncertainty of +/-15%.
# at 300 K, films of 220, 200, and 160 nm give 83.5, 80.0, and 71.8 W/(m*K).
# at 375 K, the 220 nm film loses about 13%, while the thinner films give 70.1 and 64.2 W/(m*K).
# +/-15 %.
# Valid 150-300 nm only (it gives 45 vs ~74 at 74 nm and 105 vs ~89 at 420 nm).
# `doping_factor` ~0.8 for 1e19-1e20 cm^-3 regions (assumed. ~1e18 adds < 10 %).
def k_si_film_w_per_m_k(t_k, film_nm, d0_nm: float | None = None, doping_factor: float = 1.0):
    coefficients = _coeffs("k_si_film")
    d0 = coefficients["d0_nm"] if d0_nm is None else d0_nm
    T = _as_array(t_k)
    thickness_nm = _as_array(film_nm)
    _check_range("k_si_film_w_per_m_k (film)", thickness_nm, *_valid_range("k_si_film", "film_nm"), unit="nm")
    _check_range("k_si_film_w_per_m_k", T, 250.0, 500.0, "K")
    boundary_conductivity = (float(_coeffs("k_si_bulk")["k300"]) * (thickness_nm / d0) * _as_array(cp_si_j_per_kg_k(T))
          / float(cp_si_j_per_kg_k(300.0)))
    return _float_or_array(doping_factor / (1.0 / _as_array(k_si_bulk_w_per_m_k(T)) + 1.0 / boundary_conductivity))


# supported range [lo, hi] of variable `var` for material entry `key` (from materials.json).
def _valid_range(key: str, var: str):
    r = data()[key].get("valid_range", {}).get(var)
    return (None, None) if r is None else (float(r[0]), float(r[1]))


# SiO2 thermal conductivity, W/(m K) — 1.38 (T/300)^0.33 (Palankovski 2000, printed), 250-500 K, +/-10 %.
# thermal/fused/box — 1.38 at 300 K, 1.485 at 375 K (Corning prints 1.30 or 1.38).
# pecvd/beol — 0.9x (Lee & Cahill 1997, films > 100 nm. apparent 0.83-1.23 for 50-500 nm films).
def k_sio2_w_per_m_k(t_k, kind: str = "thermal"):
    k = _sio2_kind(kind)
    coefficients = _coeffs("k_sio2")
    T = _as_array(t_k)
    _check_range("k_sio2_w_per_m_k", T, 250.0, 500.0, "K")
    f = coefficients["pecvd_factor"] if k == "pecvd" else 1.0
    return _float_or_array(f * coefficients["k300"] * (T / 300.0) ** coefficients["exponent"])


# low-k SiOC —H ILD thermal conductivity, W/(m K) — dense 0.7, 30 % porous 0.1 (2014 microfin study, printed abstract).
# temperature-independent (assumed).
# uncertainty a factor ~2.
def k_low_k_w_per_m_k(t_k, kind: str = "dense"):
    coefficients = _coeffs("k_low_k")
    if kind not in ("dense", "porous30"):
        raise ValueError("low-k kind must be 'dense' or 'porous30'")
    T = _as_array(t_k)
    return _float_or_array(np.full_like(T, coefficients[kind]))


_METALS = ("cu_bulk", "cu_beol", "w_bulk", "w_film", "tin_film")


# thermal conductivity of BEOL metals and heater films, W/(m K), temperature-independent over 273-400 K (assumed).
# cu_bulk 400 (handbook, assumed).
# cu_beol 315 (250-380, Wiedemann-Franz with rho 2-2.5 uOhm cm, derived).
# w_bulk 173 (assumed).
# w_film 80 (60-100, WF plus a 62 % phonon part, derived/assumed).
# tin_film 20 (10-30, assumed).
# `corner` = nominal | low | high.
def k_metal_w_per_m_k(metal: str, t_k, corner: str = "nominal"):
    if metal not in _METALS:
        raise ValueError(f"metal must be one of {_METALS}")
    v = _corner_value(_coeffs("k_metals")[metal], corner)
    return _float_or_array(np.full_like(_as_array(t_k), v))


# thermal boundary resistance of an interface, m^2 K/W.
# si_sio2 — 2e-8 (Lee & Cahill 1997, printed. like ~20 nm of oxide, negligible next to a 2 um BOX).
# metal_dielectric — 2e-7 (10x, printed ratio, value inferred. like ~0.25 um of oxide, NOT negligible for a metal heater <= 1 um from the ring).
def thermal_boundary_resistance_m2_k_per_w(interface: str = "si_sio2"):
    coefficients = _coeffs("thermal_boundary_resistance")
    if interface not in coefficients:
        raise ValueError(f"interface must be one of {sorted(coefficients)}")
    return float(coefficients[interface])


# Palankovski 2000 specific-heat form c_p(T), J/(kg K), with coefficients `c` (c300, c1, beta).
def _cp_palankovski(T, c):
    x = (T / 300.0) ** c["beta"]
    return c["c300"] + c["c1"] * (x - 1.0) / (x + c["c1"] / c["c300"])


# specific heat of Si, J/(kg K) — Palankovski 2000 form (printed coefficients 711, 255, 1.85), 200-400 K checked.
# within 0.5 % (298 K) and 1.2 % (400 K) of NIST-JANAF. 677.1 / 711.0 / 780.7 / 797.9 at 273 / 300 / 375 / 400 K.
def cp_si_j_per_kg_k(t_k):
    T = _as_array(t_k)
    _check_range("cp_si_j_per_kg_k", T, 200.0, 500.0, "K")
    return _float_or_array(_cp_palankovski(T, _coeffs("cp_si")))


# specific heat of amorphous SiO2, J/(kg K) — Palankovski 2000 form (709, 696, 1.5), ~250-500 K, +/-5 %.
def cp_sio2_j_per_kg_k(t_k):
    T = _as_array(t_k)
    _check_range("cp_sio2_j_per_kg_k", T, 250.0, 500.0, "K")
    return _float_or_array(_cp_palankovski(T, _coeffs("cp_sio2")))


RHO_SI_KG_PER_M3 = float(_coeffs("density")["si"])
RHO_SIO2_KG_PER_M3 = float(_coeffs("density")["sio2"])


# volumetric heat capacity rho*c_p, J/(m^3 K).
# si (also si_film, si_bulk, doped Si) — 2329 x c_p,Si(T) — 1.656e6 at 300 K, 1.818e6 at 375 K (derived, +/-1.5 %).
# sio2 (thermal, pecvd, beol, box, fused) — 2200 x c_p,SiO2(T) — 1.560e6 / 1.816e6 (derived, +/-5 %).
# cu 3.45e6, w 2.55e6, tin 3.1e6 (assumed handbook values, constant), low_k 1.3e6 (assumed, NO source. 0.9-1.8e6).
def rho_c_j_per_m3_k(material: str, t_k, corner: str = "nominal"):
    T = _as_array(t_k)
    material_key = _RHO_C_ALIASES.get(material.lower())
    if material_key is None:
        raise ValueError(f"unknown material {material!r} for rho_c; use one of {sorted(_RHO_C_ALIASES)}")
    if material_key == "si":
        return _float_or_array(RHO_SI_KG_PER_M3 * _as_array(cp_si_j_per_kg_k(T)))
    if material_key == "sio2":
        return _float_or_array(RHO_SIO2_KG_PER_M3 * _as_array(cp_sio2_j_per_kg_k(T)))
    return _float_or_array(np.full_like(T, _corner_value(_coeffs("rho_c")[material_key], corner)))


_RHO_C_ALIASES = {
    "si": "si", "si_film": "si", "si_bulk": "si", "si_doped": "si",
    "sio2": "sio2", "sio2_thermal": "sio2", "sio2_pecvd": "sio2", "sio2_beol": "sio2", "sio2_fused": "sio2",
    "box": "sio2", "cu": "cu", "cu_beol": "cu", "cu_bulk": "cu", "w": "w", "w_film": "w", "w_bulk": "w",
    "tin": "tin", "tin_film": "tin", "low_k": "low_k", "low_k_dense": "low_k", "low_k_porous30": "low_k",
}


THERMAL_MATERIALS = ("si_film", "si_bulk", "sio2_thermal", "sio2_pecvd", "low_k_dense", "low_k_porous30",
                     "cu_beol", "cu_bulk", "w_film", "w_bulk", "tin_film")


# thermal conductivity, volumetric heat capacity and diffusivity of one stack material at T.
# `material` in `THERMAL_MATERIALS`.
# `si_film` needs `film_nm`.
# returns `{"k_w_per_m_k", "rho_c_j_per_m3_k", "diffusivity_m2_per_s"}` (arrays broadcast over t_k).
def thermal_properties(material: str, t_k, film_nm=None, corner: str = "nominal") -> dict:
    material_key = material
    if material_key == "si_film":
        if film_nm is None:
            raise ValueError("si_film needs film_nm")
        conductivity = k_si_film_w_per_m_k(t_k, film_nm)
    elif material_key == "si_bulk":
        conductivity = k_si_bulk_w_per_m_k(t_k)
    elif material_key in ("sio2_thermal", "sio2_pecvd"):
        conductivity = k_sio2_w_per_m_k(t_k, material_key.split("_")[1])
    elif material_key in ("low_k_dense", "low_k_porous30"):
        conductivity = k_low_k_w_per_m_k(t_k, material_key[len("low_k_"):])
    elif material_key in _METALS:
        conductivity = k_metal_w_per_m_k(material_key, t_k, corner)
    else:
        raise ValueError(f"material must be one of {THERMAL_MATERIALS}")
    heat_capacity = rho_c_j_per_m3_k(material_key, t_k, corner)
    return {"k_w_per_m_k": conductivity, "rho_c_j_per_m3_k": heat_capacity,
            "diffusivity_m2_per_s": _float_or_array(_as_array(conductivity) / _as_array(heat_capacity))}
