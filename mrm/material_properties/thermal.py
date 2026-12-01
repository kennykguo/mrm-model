# Thermal conduction, interface resistance and stored heat in the material stack.
from __future__ import annotations

from numpy.typing import ArrayLike

import numpy as np

from mrm.material_properties.cladding import (
    helper_oxide_process,
)
from mrm.material_properties.source import (
    helper_material_array,
    validation_material_range,
    helper_material_coefficients,
    helper_material_corner,
    packing_material_value,
    io_material_data,
)


# thermal transport
# bulk Si thermal conductivity, W/(m K) — 148 (T/300)^-1.3 (Palankovski 2000, printed), ~250-500 K, +/-5 %.
# 167.2 (273 K), 148.0 (300 K), 110.7 (375 K), 101.8 (400 K).
# CRC/TPRC recalled set 168/148/98.9 (within ~3 %).
def physics_bulk_silicon_conductivity(
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = conductivity (W/(m K)) - heat flux per temperature gradient in the chosen material, broadcast over the supplied physical conditions - type float | np.ndarray
):
    coefficients = helper_material_coefficients("k_si_bulk")
    temperature_k = helper_material_array(t_k)
    validation_material_range("k_si_bulk_w_per_m_k", temperature_k, 250.0, 500.0, "K")
    # Scale the 300 K bulk conductivity by the fitted temperature power for phonon scattering in silicon.
    return packing_material_value(coefficients["k300"] * (temperature_k / 300.0) ** coefficients["exponent"])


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
def physics_silicon_film_conductivity(
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    film_nm: ArrayLike,  # film_nm = thickness (nm) - silicon device layer thickness normal to the wafer, broadcast over the supplied physical conditions - type ArrayLike
    d0_nm: float | None = None,  # d0_nm = length (nm) - fitted boundary-scattering length, or the measured film fit when absent - type float | None
    doping_factor: float = 1.0,  # doping_factor = factor (1) - fractional conductivity retained by the doped film - type float scalar
) -> (
    float | np.ndarray  # return = conductivity (W/(m K)) - heat flux per temperature gradient in the chosen material, broadcast over the supplied physical conditions - type float | np.ndarray
):
    coefficients = helper_material_coefficients("k_si_film")
    # An explicitly measured boundary length overrides the fit's nominal thin-film value.
    d0 = coefficients["d0_nm"] if d0_nm is None else d0_nm
    temperature_k = helper_material_array(t_k)
    thickness_nm = helper_material_array(film_nm)
    # Film thickness, boundary length and doping multiplier all scale a positive physical conductivity.
    if np.any(thickness_nm <= 0) or not np.isfinite(d0) or d0 <= 0 or not np.isfinite(doping_factor) or doping_factor <= 0:
        # Nonpositive scales would produce a singular boundary conductance or reverse heat flow.
        raise ValueError("film thickness, boundary length and conductivity multiplier must all be positive")
    validation_material_range("k_si_film_w_per_m_k (film)", thickness_nm, *helper_measured_range("k_si_film", "film_nm"), unit="nm")
    # The source separately limits the temperatures used in this thickness-dependent fit.
    validation_material_range("k_si_film_w_per_m_k", temperature_k, 250.0, 500.0, "K")
    # Boundary-limited conductivity scales with layer thickness and with specific heat relative to 300 K.
    boundary_conductivity = (float(helper_material_coefficients("k_si_bulk")["k300"]) * (thickness_nm / d0) * helper_material_array(physics_silicon_specific_heat(temperature_k))
          / float(physics_silicon_specific_heat(300.0)))
    # Bulk and boundary scattering add in inverse conductivity; the doping factor scales the resulting film conductivity.
    return packing_material_value(doping_factor / (1.0 / helper_material_array(physics_bulk_silicon_conductivity(temperature_k)) + 1.0 / boundary_conductivity))


# supported range [lo, hi] of variable `var` for material entry `key` (from materials.json).
def helper_measured_range(
    key: str,  # key = entry (1) - material record key in materials.json - type str scalar
    var: str,  # var = axis (1) - input name in the published range record - type str scalar
) -> tuple[
    float | None,  # return[0] = lower (source units) - least supported value or None for an open bound - type float | None
    float | None,  # return[1] = upper (source units) - greatest supported value or None for an open bound - type float | None
]:
    bounds = io_material_data()[key].get("valid_range", {}).get(var)
    # Some material records give no experimental interval for this input.
    if bounds is None:
        # Missing bounds mean the source supplies neither a lower nor an upper measured endpoint.
        return (
            None,
            None,
        )
    return (
        float(bounds[0]),
        float(bounds[1]),
    )


# SiO2 thermal conductivity, W/(m K) — 1.38 (T/300)^0.33 (Palankovski 2000, printed), 250-500 K, +/-10 %.
# thermal/fused/box — 1.38 at 300 K, 1.485 at 375 K (Corning prints 1.30 or 1.38).
# pecvd/beol — 0.9x (Lee & Cahill 1997, films > 100 nm. apparent 0.83-1.23 for 50-500 nm films).
def physics_oxide_conductivity(
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    kind: str = 'thermal',  # kind = process (1) - material identity or deposition process named in the source table - type str scalar
) -> (
    float | np.ndarray  # return = conductivity (W/(m K)) - heat flux per temperature gradient in the chosen material, broadcast over the supplied physical conditions - type float | np.ndarray
):
    process = helper_oxide_process(kind)
    coefficients = helper_material_coefficients("k_sio2")
    temperature_k = helper_material_array(t_k)
    validation_material_range("k_sio2_w_per_m_k", temperature_k, 250.0, 500.0, "K")
    # Porosity of deposited oxide reduces its conductivity relative to thermal or fused oxide.
    process_factor = coefficients["pecvd_factor"] if process == "pecvd" else 1.0
    # Scale the measured thermal-oxide value by the process factor and its fitted temperature power.
    return packing_material_value(process_factor * coefficients["k300"] * (temperature_k / 300.0) ** coefficients["exponent"])


# low-k SiOC —H ILD thermal conductivity, W/(m K) — dense 0.7, 30 % porous 0.1 (2014 microfin study, printed abstract).
# temperature-independent (assumed).
# uncertainty a factor ~2.
def physics_dielectric_conductivity(
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    kind: str = 'dense',  # kind = process (1) - material identity or deposition process named in the source table - type str scalar
) -> (
    float | np.ndarray  # return = conductivity (W/(m K)) - heat flux per temperature gradient in the chosen material, broadcast over the supplied physical conditions - type float | np.ndarray
):
    coefficients = helper_material_coefficients("k_low_k")
    # The available measurements distinguish dense dielectric and thirty-percent porosity.
    if kind not in ("dense", "porous30"):
        # Each porosity needs its own measured conductivity.
        raise ValueError("low-k kind must be 'dense' or 'porous30'")
    temperature_k = helper_material_array(t_k)
    return packing_material_value(np.full_like(temperature_k, coefficients[kind]))


_METALS = ("cu_bulk", "cu_beol", "w_bulk", "w_film", "tin_film")


# thermal conductivity of BEOL metals and heater films, W/(m K), temperature-independent over 273-400 K (assumed).
# cu_bulk 400 (handbook, assumed).
# cu_beol 315 (250-380, Wiedemann-Franz with rho 2-2.5 uOhm cm, derived).
# w_bulk 173 (assumed).
# w_film 80 (60-100, WF plus a 62 % phonon part, derived/assumed).
# tin_film 20 (10-30, assumed).
# `corner` = nominal | low | high.
def physics_metal_conductivity(
    metal: str,  # metal = film (1) - copper, tungsten or nitride entry with its fabrication process - type str scalar
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    corner: str = 'nominal',  # corner = corner (1) - nominal value or an uncertainty endpoint listed in the source record - type str scalar
) -> (
    float | np.ndarray  # return = conductivity (W/(m K)) - heat flux per temperature gradient in the chosen material, broadcast over the supplied physical conditions - type float | np.ndarray
):
    # Metal film conductivity depends on the metal and the fabrication process.
    if metal not in _METALS:
        # Report the materials for which a conductivity value exists.
        raise ValueError(f"metal must be one of {_METALS}")
    conductivity = helper_material_corner(helper_material_coefficients("k_metals")[metal], corner)
    return packing_material_value(np.full_like(helper_material_array(t_k), conductivity))


# thermal boundary resistance of an interface, m^2 K/W.
# si_sio2 — 2e-8 (Lee & Cahill 1997, printed. like ~20 nm of oxide, negligible next to a 2 um BOX).
# metal_dielectric — 2e-7 (10x, printed ratio, value inferred. like ~0.25 um of oxide, NOT negligible for a metal heater <= 1 um from the ring).
def physics_interface_heat_resistance(
    interface: str = 'si_sio2',  # interface = boundary (1) - pair of materials across which heat must flow - type str scalar
) -> (
    float  # return = boundary resistance (m² K/W) - temperature jump per normal heat flux at the interface - type float scalar
):
    coefficients = helper_material_coefficients("thermal_boundary_resistance")
    # Thermal resistance is a property of a pair of materials in contact.
    if interface not in coefficients:
        # An unmeasured interface cannot inherit a value from another boundary.
        raise ValueError(f"interface must be one of {sorted(coefficients)}")
    return float(coefficients[interface])


# Palankovski 2000 specific-heat form c_p(T), J/(kg K), with coefficients `c` (c300, c1, beta).
def physics_palankovski_specific_heat(
    T: ArrayLike,  # T = temperature (K) - temperatures used to evaluate the material property, broadcast over the supplied physical conditions - type ArrayLike
    c: dict,  # c = fit (mixed units) - reference capacity, amplitude and temperature exponent of the material - type dict
) -> (
    float | np.ndarray  # return = specific heat (J/(kg K)) - energy needed per kilogram for a one-kelvin temperature rise, broadcast over the supplied physical conditions - type float | np.ndarray
):
    # The specific-heat fit uses absolute temperature relative to 300 K raised to the material exponent.
    temperature_factor = (helper_material_array(T) / 300.0) ** c["beta"]
    # The correction vanishes at 300 K and approaches a finite high-temperature value.
    return c["c300"] + c["c1"] * (temperature_factor - 1.0) / (temperature_factor + c["c1"] / c["c300"])


# specific heat of Si, J/(kg K) — Palankovski 2000 form (printed coefficients 711, 255, 1.85), 200-400 K checked.
# within 0.5 % (298 K) and 1.2 % (400 K) of NIST-JANAF. 677.1 / 711.0 / 780.7 / 797.9 at 273 / 300 / 375 / 400 K.
def physics_silicon_specific_heat(
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = specific heat (J/(kg K)) - energy needed per kilogram for a one-kelvin temperature rise, broadcast over the supplied physical conditions - type float | np.ndarray
):
    temperature_k = helper_material_array(t_k)
    validation_material_range("cp_si_j_per_kg_k", temperature_k, 200.0, 500.0, "K")
    return packing_material_value(physics_palankovski_specific_heat(temperature_k, helper_material_coefficients("cp_si")))


# specific heat of amorphous SiO2, J/(kg K) — Palankovski 2000 form (709, 696, 1.5), ~250-500 K, +/-5 %.
def physics_oxide_specific_heat(
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = specific heat (J/(kg K)) - energy needed per kilogram for a one-kelvin temperature rise, broadcast over the supplied physical conditions - type float | np.ndarray
):
    temperature_k = helper_material_array(t_k)
    validation_material_range("cp_sio2_j_per_kg_k", temperature_k, 250.0, 500.0, "K")
    return packing_material_value(physics_palankovski_specific_heat(temperature_k, helper_material_coefficients("cp_sio2")))


RHO_SI_KG_PER_M3 = float(helper_material_coefficients("density")["si"])
RHO_SIO2_KG_PER_M3 = float(helper_material_coefficients("density")["sio2"])


# volumetric heat capacity rho*c_p, J/(m^3 K).
# si (also si_film, si_bulk, doped Si) — 2329 x c_p,Si(T) — 1.656e6 at 300 K, 1.818e6 at 375 K (derived, +/-1.5 %).
# sio2 (thermal, pecvd, beol, box, fused) — 2200 x c_p,SiO2(T) — 1.560e6 / 1.816e6 (derived, +/-5 %).
# cu 3.45e6, w 2.55e6, tin 3.1e6 (assumed handbook values, constant), low_k 1.3e6 (assumed, NO source. 0.9-1.8e6).
def physics_volumetric_heat_capacity(
    material: str,  # material = material (1) - stack layer or film identity - type str scalar
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    corner: str = 'nominal',  # corner = corner (1) - nominal value or an uncertainty endpoint listed in the source record - type str scalar
) -> (
    float | np.ndarray  # return = capacity (J/(m³ K)) - energy needed per unit volume for a one-kelvin temperature rise, broadcast over the supplied physical conditions - type float | np.ndarray
):
    temperature_k = helper_material_array(t_k)
    material_key = _RHO_C_ALIASES.get(material.lower())
    # Map a device layer to the material whose density and heat capacity it has.
    if material_key is None:
        # Without a material match there is no volumetric heat capacity for this layer.
        raise ValueError(f"unknown material {material!r} for rho_c; use one of {sorted(_RHO_C_ALIASES)}")
    # Bulk, doped and thin-film silicon share the silicon heat-capacity fit.
    if material_key == "si":
        # Multiply silicon heat capacity per kilogram by silicon mass density to obtain heat stored per cubic metre and kelvin.
        return packing_material_value(RHO_SI_KG_PER_M3 * helper_material_array(physics_silicon_specific_heat(temperature_k)))
    # Thermal and deposited oxide share the silica specific-heat fit.
    if material_key == "sio2":
        # Multiply the oxide's mass-specific heat by the silica density for the energy stored in a unit volume.
        return packing_material_value(RHO_SIO2_KG_PER_M3 * helper_material_array(physics_oxide_specific_heat(temperature_k)))
    return packing_material_value(np.full_like(temperature_k, helper_material_corner(helper_material_coefficients("rho_c")[material_key], corner)))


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
def physics_thermal_properties(
    material: str,  # material = material (1) - stack layer or film identity - type str scalar
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    film_nm: ArrayLike | None = None,  # film_nm = thickness (nm) - silicon film thickness broadcast over the temperature grid, required for a silicon film - type ArrayLike | None
    corner: str = 'nominal',  # corner = corner (1) - nominal value or an uncertainty endpoint listed in the source record - type str scalar
) -> (
    dict  # return = response (SI units) - thermal conductivity, volumetric heat capacity and thermal diffusivity of the material - type dict
):
    material_key = material
    # In a silicon device film the boundaries reduce conductivity relative to bulk silicon.
    if material_key == "si_film":
        # The measured thin-film law needs an actual layer thickness.
        if film_nm is None:
            # A film of unspecified thickness has no unique conductivity.
            raise ValueError("si_film needs film_nm")
        conductivity = physics_silicon_film_conductivity(t_k, film_nm)
    # Bulk silicon uses the unconfined conductivity fitted to its material measurements.
    elif material_key == "si_bulk":
        conductivity = physics_bulk_silicon_conductivity(t_k)
    # Deposition determines the oxide conductivity correction for this layer.
    elif material_key in ("sio2_thermal", "sio2_pecvd"):
        conductivity = physics_oxide_conductivity(t_k, material_key.split("_")[1])
    # Dielectric porosity controls its measured thermal conductivity.
    elif material_key in ("low_k_dense", "low_k_porous30"):
        conductivity = physics_dielectric_conductivity(t_k, material_key[len("low_k_"):])
    # Each metal film uses the conductivity range for its own fabrication process.
    elif material_key in _METALS:
        conductivity = physics_metal_conductivity(material_key, t_k, corner)
    else:
        # Other layers have no calibrated thermal property record.
        raise ValueError(f"material must be one of {THERMAL_MATERIALS}")
    heat_capacity = physics_volumetric_heat_capacity(material_key, t_k, corner)
    # Diffusivity is conductivity divided by volumetric heat capacity, in square metres per second.
    return {"k_w_per_m_k": conductivity, "rho_c_j_per_m3_k": heat_capacity,
            "diffusivity_m2_per_s": packing_material_value(helper_material_array(conductivity) / helper_material_array(heat_capacity))}
