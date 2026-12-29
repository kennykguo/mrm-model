# List the optical, electrical and thermal assumptions with their stated uncertainty.
from __future__ import annotations

from numpy.typing import ArrayLike

import warnings

import numpy as np

from .comparisons import physics_li_silicon_group_index
from .silicon import physics_li_silicon_index
from mrm.material_properties.carriers import (
    physics_kerr_index,
    physics_carrier_response_for_fit,
    physics_two_photon_absorption,
)
from mrm.material_properties.cladding import (
    physics_oxide_thermo_optic_slope,
    physics_oxide_group_index,
    physics_oxide_index,
)
from mrm.material_properties.expansion import (
    physics_silicon_expansion_coefficient,
    physics_oxide_expansion_coefficient,
    physics_ring_thermal_shift_ceiling,
)
from mrm.material_properties.junction import (
    HEATER_FAMILIES,
    physics_builtin_voltage_slope,
    physics_silicon_band_gap,
    physics_heater_temperature_coefficient,
    physics_intrinsic_carrier_density,
    physics_doped_silicon_resistance_slope,
    physics_junction_builtin_voltage,
)
from mrm.material_properties.photodiode import (
    GE_PD_DARK_I0_A_RANGE,
    physics_germanium_dark_current,
    physics_dark_current_activation_energy,
    physics_detector_quantum_limit,
)
from mrm.material_properties.silicon import (
    physics_silicon_thermo_optic_curvature,
    physics_silicon_thermo_optic_slope,
    physics_silicon_group_index,
    physics_silicon_index,
    physics_relative_silicon_slope_change,
    physics_silicon_index_offset,
)
from mrm.material_properties.source import (
    LAM_REF_M,
    MODEL_ID,
    MaterialRangeWarning,
    helper_material_coefficients,
    io_material_data,
    io_material_digest,
)
from mrm.material_properties.thermal import (
    _METALS,
    physics_dielectric_conductivity,
    physics_metal_conductivity,
    physics_bulk_silicon_conductivity,
    physics_silicon_film_conductivity,
    physics_oxide_conductivity,
    physics_volumetric_heat_capacity,
    physics_interface_heat_resistance,
)


# uncertainty summary
# summarize material uncertainty for reference, outside the engine.
# abs and rel entries carry source-spread half-widths called sigma.
# these are not fitted standard deviations.
# range entries carry bounds and a nominal.
# Source comparisons identify differences between published fits; normal runs use the named nominal source.
# all numbers come from materials.json.
def packing_material_uncertainties(
) -> (
    dict  # return = evidence (source units) - spread, range or source comparison for each reported material quantity - type dict
):
    dataset = io_material_data()
    family_coefficients = dataset["heater_tcr_family"]["coefficients"]
    uncertainties = {
        "si_index_abs": {"kind": "abs", "sigma": dataset["si_index_recommended"]["uncertainty"]["n_abs"],
                         "note": "recommended (Frey) level"},
        "si_index_level": {"kind": "source comparison", "nominal": "frey", "alternatives": ["li"],
                           "delta_at_1310nm": -float(physics_silicon_index_offset(LAM_REF_M))},
        "si_dn_dt_per_k": {"kind": "abs", "sigma_300K": dataset["si_dn_dt"]["coefficients"]["sigma_300K"],
                           "sigma_375K": dataset["si_dn_dt"]["coefficients"]["sigma_375K"],
                           "function": "physics_silicon_slope_uncertainty",
                           "low_corner": "franta2017", "high_corner": "lukes"},
        "si_dn_dt_slope_per_k": {"kind": "range", "nominal": float(physics_relative_silicon_slope_change(LAM_REF_M, 300.0)),
                                 "lo": dataset["si_dn_dt_slope"]["coefficients"]["range_per_k"][0],
                                 "hi": dataset["si_dn_dt_slope"]["coefficients"]["range_per_k"][1]},
        "si_n_g": {"kind": "abs", "sigma": dataset["si_group_index"]["uncertainty"]["abs"]},
        "sio2_n_thermal": {"kind": "abs", "sigma": dataset["sio2_index_films"]["uncertainty"]["thermal_n_abs"]},
        "sio2_n_pecvd": {"kind": "abs", "sigma": dataset["sio2_index_films"]["uncertainty"]["pecvd_n_abs"]},
        "sio2_dn_dt": {"kind": "rel", "sigma": dataset["sio2_dn_dt"]["uncertainty"]["rel"]},
        "si_alpha_l_per_k": {"kind": "abs", "sigma": dataset["si_alpha_l"]["uncertainty"]["abs"]},
        "sio2_alpha_l_per_k": {"kind": "abs", "sigma": dataset["sio2_alpha_l"]["uncertainty"]["abs"]},
        "k_si_bulk": {"kind": "rel", "sigma": dataset["k_si_bulk"]["uncertainty"]["rel"]},
        "k_si_film": {"kind": "rel", "sigma": dataset["k_si_film"]["uncertainty"]["rel"],
                      "d0_nm_range": dataset["k_si_film"]["coefficients"]["d0_nm_range"]},
        "k_sio2": {"kind": "rel", "sigma": dataset["k_sio2"]["uncertainty"]["rel"]},
        "k_low_k": {"kind": "factor", "factor": dataset["k_low_k"]["uncertainty"]["factor"]},
        "rho_c_si": {"kind": "rel", "sigma": dataset["rho_c"]["uncertainty"]["si_rel"]},
        "rho_c_sio2": {"kind": "rel", "sigma": dataset["rho_c"]["uncertainty"]["sio2_rel"]},
        "plasma_model": {"kind": "source comparison", "nominal": "nsm2011", "alternatives": ["soref1987"]},
        "plasma_rel": {"kind": "rel", "sigma": dataset["plasma_nsm2011"]["uncertainty"]["rel"]},
        "tpa_beta_m_per_w": {"kind": "range", "nominal": physics_two_photon_absorption(), "lo": physics_two_photon_absorption("low"),
                             "hi": physics_two_photon_absorption("high")},
        "kerr_n2_m2_per_w": {"kind": "range", "nominal": physics_kerr_index(), "lo": physics_kerr_index("low"),
                             "hi": physics_kerr_index("high")},
        "ge_dark_ea_ev": {"kind": "range", "nominal": physics_dark_current_activation_energy(), "lo": physics_dark_current_activation_energy("low"),
                          "hi": physics_dark_current_activation_energy("high"), "stress": physics_dark_current_activation_energy("stress")},
        "ge_dark_i0_a_25c": {"kind": "range", "lo": GE_PD_DARK_I0_A_RANGE[0], "hi": GE_PD_DARK_I0_A_RANGE[1]},
        "ge_resp_tc_per_k": {"kind": "range", "nominal": 0.0,
                             "lo": dataset["ge_pd_responsivity"]["coefficients"]["tc_per_k_range"][0],
                             "hi": dataset["ge_pd_responsivity"]["coefficients"]["tc_per_k_range"][1]},
    }
    # A heater's material selects its own resistance slope and uncertainty interval.
    for f in HEATER_FAMILIES:
        uncertainties[f"heater_tcr_per_k_{f}"] = {"kind": "range", "nominal": family_coefficients[f]["nominal"],
            "lo": family_coefficients[f]["range"][0],
                                      "hi": family_coefficients[f]["range"][1],
                                          "provenance": family_coefficients[f]["provenance"]}
    # Thin-film and bulk metals have different conductivity limits in the source data.
    for metal in _METALS:
        spec = dataset["k_metals"]["coefficients"][metal]
        uncertainties[f"k_{metal}"] = {"kind": "range", "nominal": spec["nominal"], "lo": spec["range"][0],
            "hi": spec["range"][1]}
    return uncertainties


# docs table
# (source, provenance) of material entry `key`.
def helper_material_source(
    key: str,  # key = entry (1) - material record key in materials.json - type str scalar
) -> tuple[
    str,  # return[0] = source (1) - publication, measurement or fit that supplied the property - type str scalar
    str,  # return[1] = evidence (1) - measured, inferred or assumed origin of this material value - type str scalar
]:
    entry = io_material_data()[key]
    return (
        entry.get("source", ""),
        entry.get("provenance", ""),
    )


# Save one material quantity beside the fitted equation, its measurement source and the units shown to the reader.
def packing_material_row(
    rows: list[dict],  # rows = table (display units) - ordered material records to which this section adds rows - type list[dict]
    temperatures: np.ndarray,  # temperatures = temperatures (K) - one table column per entry, shape (columns,) where columns counts evaluation temperatures - type np.ndarray
    prop: str,  # prop = property (1) - name of the quantity as the reader sees it - type str scalar
    symbol: str,  # symbol = symbol (1) - conventional notation for the reported material property - type str scalar
    unit: str,  # unit = unit (1) - unit label printed alongside the values - type str scalar
    values: ArrayLike,  # values = values (native units) - calculated physical quantities for the requested temperatures, broadcast over the supplied physical conditions - type ArrayLike
    func: str,  # func = function (1) - implementation name and any physical setting needed to reproduce the row - type str scalar
    key: str,  # key = entry (1) - material record key in materials.json - type str scalar
    unc: str,  # unc = uncertainty (display units) - published or inferred error quoted for the values - type str scalar
    rng: str,  # rng = range (source units) - conditions over which the measurement or fit is supported - type str scalar
    scale: float = 1.0,  # scale = scale (display/native) - multiplier from calculation units to the table units - type float scalar
    src: str | None = None,  # src = citation (1) - row-specific source when it differs from the material record - type str | None
    prov: str | None = None,  # prov = evidence (1) - origin of this row when it differs from the main source label - type str | None
) -> (
    None  # return = None - append the evaluated rows and their evidence to the table - type None
):
    source, provenance = helper_material_source(key)
    # Convert into the table unit once and repeat a temperature-independent material value across the requested columns.
    displayed_values = np.broadcast_to(np.asarray(values, dtype=float), temperatures.shape) * scale
    rows.append({"property": prop, "symbol": symbol, "unit": unit, "values": displayed_values.tolist(),
                 "scale": scale, "function": func, "uncertainty": unc, "valid_range": rng,
                 "source": src or source, "provenance": prov or provenance})


# the material values used by the plant, evaluated by this module at `lam_m` and `temps_k`.
# each row — `property, symbol, unit, values (one per temperature, in the display unit), scale (display = SI x scale), function, uncertainty, valid_range, source, provenance`.
# Used to generate the materials part of docs/reference/PARAMETER-VALUES.md (see `material_table_markdown`).
def packing_material_rows(
    lam_m: float = LAM_REF_M,  # lam_m = wavelength (m) - vacuum wavelength used throughout the material table - type float scalar
    temps_k: ArrayLike = (300.0, 375.0),  # temps_k = temperatures (K) - one temperature or a one-dimensional list of table columns, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    list[dict]  # return = reference (display units) - ordered material quantities with one value per temperature, their source and range - type list[dict]
):
    T = np.atleast_1d(np.asarray(temps_k, dtype=float))
    # Each printed column represents one finite positive absolute temperature.
    if T.ndim != 1 or T.size == 0 or not np.all(np.isfinite(T)) or np.any(T <= 0):
        # An empty or multidimensional grid cannot label a one-dimensional set of table columns.
        raise ValueError("the material reference needs a nonempty list of positive finite temperatures in kelvin")
    rows: list[dict] = []
    # Extrapolations carry their range in the adjacent column; avoid interleaving repeated warnings with the Markdown.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterialRangeWarning)



        # Table rows retain their individual valid ranges even when the reader requests an extrapolated temperature.
        packing_optical_material_rows(rows, lam_m, T)
        packing_heat_material_rows(rows, T)
        packing_electrical_material_rows(rows, lam_m, T)
    return rows


# Compare index, dispersion, thermal expansion and the ring tuning ceiling at the listed temperatures.
def packing_optical_material_rows(
    rows: list[dict],  # rows = table (display units) - ordered material records to which this section adds rows - type list[dict]
    lam_m: float,  # lam_m = wavelength (m) - vacuum wavelength used throughout the material table - type float scalar
    T: np.ndarray,  # T = temperatures (K) - one table column per entry, shape (columns,) where columns counts evaluation temperatures - type np.ndarray
) -> (
    None  # return = None - append the evaluated rows and their evidence to the table - type None
):
    packing_material_row(rows, T, "Si index (recommended: Li shape, Frey level)", "n_Si", "1", physics_silicon_index(lam_m, T), "physics_silicon_index", "si_index_recommended",
        "+/-5e-4 (Li level is 4.1e-3 lower)", "1.26-1.36 um, 250-400 K")
    packing_material_row(rows, T, "Si index (Li 1980 level, alternative)", "n_Si,Li", "1", physics_li_silicon_index(lam_m, T), "physics_li_silicon_index",
        "si_index_li1980", "+/-2e-3", "1.2-14 um, 100-750 K")
    packing_material_row(rows, T, "Si thermo-optic coefficient", "dn_Si/dT", "1e-4/K", physics_silicon_thermo_optic_slope(lam_m, T), "physics_silicon_thermo_optic_slope",
        "si_dn_dt", "+/-0.07e-4 (300 K), +/-0.10e-4 (375 K)", "1.2-14 um, 100-750 K", scale=1e4)
    packing_material_row(rows, T, "Si second T-derivative", "d2n_Si/dT2", "1e-7/K^2", physics_silicon_thermo_optic_curvature(lam_m, T), "physics_silicon_thermo_optic_curvature",
        "si_d2n_dt2", "1.7-2.8e-7 across sources", "as Li", scale=1e7)
    packing_material_row(rows, T, "Si dn/dT normalized slope", "beta_Si", "1e-3/K", physics_relative_silicon_slope_change(lam_m, T), "physics_relative_silicon_slope_change",
        "si_dn_dt_slope", "1.0-1.45e-3 across sources", "273-400 K", scale=1e3)
    packing_material_row(rows, T, "Si material group index (recommended)", "n_g,Si", "1", physics_silicon_group_index(lam_m, T), "physics_silicon_group_index", "si_group_index",
        "+/-0.02", "1.26-1.36 um")
    # The original Li scale quantifies how much the absolute index anchor changes group velocity.
    packing_material_row(rows, T, "Si material group index (Li level)", "n_g,Si,Li", "1", physics_li_silicon_group_index(lam_m, T), "physics_li_silicon_group_index",
        "si_group_index", "+/-0.02", "1.26-1.36 um")
    packing_material_row(rows, T, "SiO2 index, thermal oxide / BOX (absolute)", "n_SiO2", "1", physics_oxide_index(lam_m, T), "physics_oxide_index", "sio2_index_films",
        "+/-3e-3", "0.21-3.71 um")
    packing_material_row(rows, T, "SiO2 index, PECVD / BEOL", "n_SiO2,PECVD", "1", physics_oxide_index(lam_m, T, "pecvd"), "physics_oxide_index(kind='pecvd')",
        "sio2_index_films", "+/-0.01", "0.21-3.71 um")
    packing_material_row(rows, T, "SiO2 thermo-optic, thermal oxide", "dn_SiO2/dT", "1e-6/K", physics_oxide_thermo_optic_slope(T), "physics_oxide_thermo_optic_slope",
        "sio2_dn_dt", "+/-15 %", "30-310 K measured; above 300 K assumed", scale=1e6)
    packing_material_row(rows, T, "SiO2 thermo-optic, PECVD / BEOL", "dn_SiO2,PECVD/dT", "1e-6/K", physics_oxide_thermo_optic_slope(T, "pecvd"),
        "physics_oxide_thermo_optic_slope(kind='pecvd')", "sio2_dn_dt", "+/-15 %", "as above", scale=1e6)
    packing_material_row(rows, T, "SiO2 material group index", "n_g,SiO2", "1", physics_oxide_group_index(lam_m, T), "physics_oxide_group_index", "sio2_index_malitson",
        "+/-1e-4", "0.21-3.71 um")
    # Expansion adds a length change to the thermo-optic index change in the ring resonance condition.
    packing_material_row(rows, T, "Si linear expansion", "alpha_L,Si", "1e-6/K", physics_silicon_expansion_coefficient(T), "physics_silicon_expansion_coefficient", "si_alpha_l",
        "+/-0.2e-6", "120-1500 K", scale=1e6)
    packing_material_row(rows, T, "SiO2 linear expansion", "alpha_L,SiO2", "1e-6/K", physics_oxide_expansion_coefficient(T), "physics_oxide_expansion_coefficient",
        "sio2_alpha_l", "+/-0.05e-6", "273-473 K", scale=1e6)
    packing_material_row(rows, T, "Ring thermal-shift ceiling (n_eff/n_g = 0.6)", "dlambda/dT_max", "pm/K",
        physics_ring_thermal_shift_ceiling(lam_m, T)[0], "physics_ring_thermal_shift_ceiling", "ring_thermal_shift_ceiling",
        "-4 to +3 pm/K", "Si-core, SiO2-clad rings")


# Compare heat transport in the substrate, device layer, cladding, heater and interfaces.
def packing_heat_material_rows(
    rows: list[dict],  # rows = table (display units) - ordered material records to which this section adds rows - type list[dict]
    T: np.ndarray,  # T = temperatures (K) - one table column per entry, shape (columns,) where columns counts evaluation temperatures - type np.ndarray
) -> (
    None  # return = None - append the evaluated rows and their evidence to the table - type None
):
    packing_material_row(rows, T, "Si thermal conductivity, bulk", "k_Si", "W/(m K)", physics_bulk_silicon_conductivity(T), "physics_bulk_silicon_conductivity",
        "k_si_bulk", "+/-5 %", "250-500 K")
    # Film thickness changes boundary scattering, so show three fabrication thicknesses alongside bulk silicon.
    for d in (160.0, 200.0, 220.0):
        packing_material_row(rows, T, f"Si thermal conductivity, {d:.0f} nm film (in-plane)", f"k_Si,{d:.0f}", "W/(m K)",
            physics_silicon_film_conductivity(T, d), f"physics_silicon_film_conductivity(t, {d:.0f})", "k_si_film", "+/-15 %",
            "150-300 nm films")
    packing_material_row(rows, T, "SiO2 thermal conductivity, thermal oxide", "k_SiO2", "W/(m K)", physics_oxide_conductivity(T), "physics_oxide_conductivity",
        "k_sio2", "+/-10 % (Corning also prints 1.30)", "250-500 K")
    packing_material_row(rows, T, "SiO2 thermal conductivity, PECVD / BEOL", "k_SiO2,PECVD", "W/(m K)", physics_oxide_conductivity(T, "pecvd"),
        "physics_oxide_conductivity(kind='pecvd')", "k_sio2", "+/-10 %", "films > 100 nm")
    packing_material_row(rows, T, "Low-k SiOC:H (dense / 30 % porous)", "k_lowk", "W/(m K)", physics_dielectric_conductivity(T, "dense"),
        "physics_dielectric_conductivity", "k_low_k", "factor 2; porous 0.1", "room temperature")
    # These metal films can conduct substantially less heat than the same material in bulk.
    for m, lab in (("cu_beol", "Cu BEOL line"), ("w_film", "W film"), ("tin_film", "TiN film")):
        rng = helper_material_coefficients("k_metals")[m]["range"]
        packing_material_row(rows, T, f"{lab} thermal conductivity", f"k_{m}", "W/(m K)", physics_metal_conductivity(m, T),
            f"physics_metal_conductivity('{m}')", "k_metals", f"{rng[0]:g}-{rng[1]:g}", "273-400 K (T-independent)")
    # A temperature calculation also needs the energy stored per cubic metre in each layer.
    for m, lab, key in (("si", "Si", "rho_c"), ("sio2", "SiO2", "rho_c"), ("cu", "Cu", "rho_c"),
                        ("w", "W", "rho_c"), ("tin", "TiN", "rho_c"), ("low_k", "low-k", "rho_c")):
        unc = {"si": "+/-1.5 %", "sio2": "+/-5 %",
               "low_k": "0.9-1.8 (assumed, no source)"}.get(m, "+/-5 % (assumed)")
        prov = {"si": "derived", "sio2": "derived"}.get(m, "assumed")
        packing_material_row(rows, T, f"Volumetric heat capacity, {lab}", f"rho c_{lab}", "MJ/(m^3 K)", physics_volumetric_heat_capacity(m, T),
            f"physics_volumetric_heat_capacity('{m}')", key, unc, "273-400 K", scale=1e-6, prov=prov)
    packing_material_row(rows, T, "Thermal boundary resistance Si/SiO2", "R_I", "1e-8 m^2 K/W", physics_interface_heat_resistance(),
        "physics_interface_heat_resistance", "thermal_boundary_resistance", "metal/dielectric ~10x",
        "78-400 K", scale=1e8)


# Compare carrier-density effects, heater resistance and detector response with their source evidence.
def packing_electrical_material_rows(
    rows: list[dict],  # rows = table (display units) - ordered material records to which this section adds rows - type list[dict]
    lam_m: float,  # lam_m = wavelength (m) - vacuum wavelength used throughout the material table - type float scalar
    T: np.ndarray,  # T = temperatures (K) - one table column per entry, shape (columns,) where columns counts evaluation temperatures - type np.ndarray
) -> (
    None  # return = None - append the evaluated rows and their evidence to the table - type None
):
    # Evaluate the original and updated carrier fits at identical densities for a direct source comparison.
    for model, lab, key in (("nsm2011", "NSM 2011 (default)", "plasma_nsm2011"),
                            ("soref1987", "Soref-Bennett 1987", "plasma_soref1987")):
        dn, da = physics_carrier_response_for_fit(1e18, 1e18, model)
        packing_material_row(rows, T, f"Free-carrier delta_n at 1e18 e + 1e18 h, {lab}", "delta_n_fc", "1e-3", dn,
            f"physics_carrier_response_for_fit(model='{model}')", key, "~+/-15 %", "1e17-1e20 cm^-3, 300 K", scale=1e3)
        packing_material_row(rows, T, f"Free-carrier delta_alpha at 1e18 e + 1e18 h, {lab}", "delta_alpha_fc", "1/cm", da,
            f"physics_carrier_response_for_fit(model='{model}')", key, "~+/-15 %", "1e17-1e20 cm^-3, 300 K", scale=1e-2)
    packing_material_row(rows, T, "Two-photon absorption", "beta_TPA", "cm/GW", physics_two_photon_absorption(), "physics_two_photon_absorption", "tpa_beta",
        "0.5-2.0 cm/GW", "~1.3 um, 300 K", scale=1e11)
    packing_material_row(rows, T, "Kerr index", "n_2", "1e-14 cm^2/W", physics_kerr_index(), "physics_kerr_index", "kerr_n2", "3-6e-14",
        "1.2-1.55 um", scale=1e18)
    packing_material_row(rows, T, "Si band gap", "E_g", "eV", physics_silicon_band_gap(T), "physics_silicon_band_gap", "si_bandgap", "+/-2 meV", "0-1000 K")
    packing_material_row(rows, T, "Si intrinsic density", "n_i", "1e10 cm^-3", physics_intrinsic_carrier_density(T), "physics_intrinsic_carrier_density", "si_intrinsic_density",
        "+/-1 % at 300 K", "78-340 K (extrapolated above)", scale=1e-10)
    packing_material_row(rows, T, "Built-in voltage, 1e18/1e18 cm^-3", "V_bi", "V", physics_junction_builtin_voltage(1e18, 1e18, T), "physics_junction_builtin_voltage", "pn_builtin_voltage",
        "BGN lowers by ~0.05 V", "273-400 K")
    # The junction voltage slope determines how much heating shifts the electrical bias point.
    packing_material_row(rows, T, "dV_bi/dT, 1e18/1e18 cm^-3", "dV_bi/dT", "mV/K", physics_builtin_voltage_slope(1e18, 1e18, T), "physics_builtin_voltage_slope",
        "pn_builtin_voltage", "-", "273-400 K", scale=1e3)
    packing_material_row(rows, T, "TCR of n-type Si heater, 1e19 cm^-3 (Arora)", "TCR_Si", "1e-3/K", physics_doped_silicon_resistance_slope(1e19, T),
        "physics_doped_silicon_resistance_slope", "doped_si_tcr", "+/-50 %", "250-500 K", scale=1e3)
    # Use the evidence and spread for the particular heater material in each row.
    for fam in HEATER_FAMILIES:
        spec = helper_material_coefficients("heater_tcr_family")[fam]
        # Convert both ends of the fractional resistance slope to the table units alongside the nominal coefficient.
        packing_material_row(rows, T, f"Heater TCR, family {fam}", f"TCR_{fam}", "1e-3/K", physics_heater_temperature_coefficient(fam),
            f"physics_heater_temperature_coefficient('{fam}')", "heater_tcr_family",
            f"{spec['range'][0] * 1e3:g}-{spec['range'][1] * 1e3:g}e-3", "273-400 K",
            scale=1e3, src=spec["source"], prov=spec["provenance"])
    packing_material_row(rows, T, "Ge PD responsivity limit (eta = 1)", "R_max", "A/W", physics_detector_quantum_limit(lam_m),
        "physics_detector_quantum_limit", "ge_pd_responsivity", "LIGHTMATTER_2025 measured 0.88-1.04", "-")
    packing_material_row(rows, T, "Ge PD dark current, ratio to 25 C (Ea 0.37 eV)", "I_d/I_d0", "1", physics_germanium_dark_current(1.0, T),
        "physics_germanium_dark_current", "ge_pd_dark_current", "Ea 0.35-0.38 eV (stress 0.5)", "25-85 C data")


# markdown rendering of `material_table`.
def packing_material_reference(
    lam_m: float = LAM_REF_M,  # lam_m = wavelength (m) - vacuum wavelength used throughout the material table - type float scalar
    temps_k: ArrayLike = (300.0, 375.0),  # temps_k = temperatures (K) - one temperature or a one-dimensional list of table columns, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    str  # return = reference (display units) - Markdown table linking the material values to their evidence and calculation - type str scalar
):
    rows = packing_material_rows(lam_m, temps_k)
    # Use one labeled column for each temperature so a material value can be read back at its evaluation point.
    head = ["Property", "Symbol", "Unit"] + [f"{t:g} K" for t in np.atleast_1d(temps_k)] + ["Uncertainty", "Valid range",
                                                                              "Provenance", "Source", "Function"]
    out = [f"Materials model `{MODEL_ID}` at {lam_m * 1e9:.0f} nm (sha256 {io_material_digest()[:12]}).", "",
           "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    # Preserve the physical grouping and the order of the temperatures when rendering the reference.
    for r in rows:
        vals = [f"{v:.5g}" for v in r["values"]]
        # Keep citation and evidence class alongside each numerical prediction and the function that produced it.
        out.append("| " + " | ".join([r["property"], r["symbol"], r["unit"], *vals, r["uncertainty"],
                                      r["valid_range"], r["provenance"], r["source"].replace("|", r"\|"), f"`{r['function']}`"]) + " |")
    # A final newline makes the generated table usable in a Markdown file or on standard output.
    return "\n".join(out) + "\n"
