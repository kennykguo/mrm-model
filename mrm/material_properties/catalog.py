# List the optical, electrical and thermal assumptions with their stated uncertainty.
from __future__ import annotations

import warnings

import numpy as np

from mrm.material_properties.carriers import (
    kerr_n2_m2_per_w,
    plasma_dispersion,
    tpa_beta_m_per_w,
)
from mrm.material_properties.cladding import (
    dn_dt_sio2_per_k,
    n_g_sio2,
    n_sio2,
)
from mrm.material_properties.expansion import (
    alpha_l_si_per_k,
    alpha_l_sio2_per_k,
    dlambda_dt_ceiling_pm_per_k,
)
from mrm.material_properties.junction import (
    HEATER_FAMILIES,
    dvbi_dt_v_per_k,
    eg_si_ev,
    heater_tcr_per_k,
    ni_si_per_cm3,
    tcr_doped_si_per_k,
    vbi_v,
)
from mrm.material_properties.photodiode import (
    GE_PD_DARK_I0_A_RANGE,
    ge_pd_dark_current_a,
    ge_pd_dark_ea_ev,
    ge_pd_responsivity_limit_a_per_w,
)
from mrm.material_properties.silicon import (
    d2n_dt2_si_per_k2,
    dn_dt_si_per_k,
    n_g_si,
    n_si,
    si_dn_dt_slope_per_k,
    si_index_offset_frey,
)
from mrm.material_properties.source import (
    LAM_REF_M,
    MODEL_ID,
    MaterialRangeWarning,
    _coeffs,
    data,
    data_sha256,
)
from mrm.material_properties.thermal import (
    _METALS,
    k_low_k_w_per_m_k,
    k_metal_w_per_m_k,
    k_si_bulk_w_per_m_k,
    k_si_film_w_per_m_k,
    k_sio2_w_per_m_k,
    rho_c_j_per_m3_k,
    thermal_boundary_resistance_m2_k_per_w,
)


# uncertainty summary
# summarize material uncertainty for reference, outside the engine.
# abs and rel entries carry source-spread half-widths called sigma.
# these are not fitted standard deviations.
# range entries carry bounds and a nominal.
# switch entries list model alternatives.
# all numbers come from materials.json.
def material_uncertainties() -> dict:
    dataset = data()
    family_coefficients = dataset["heater_tcr_family"]["coefficients"]
    uncertainties = {
        "si_index_abs": {"kind": "abs", "sigma": dataset["si_index_recommended"]["uncertainty"]["n_abs"],
                         "note": "recommended (Frey) level"},
        "si_index_level": {"kind": "switch", "nominal": "frey", "alternatives": ["li"],
                           "delta_at_1310nm": -float(si_index_offset_frey(LAM_REF_M))},
        "si_dn_dt_per_k": {"kind": "abs", "sigma_300K": dataset["si_dn_dt"]["coefficients"]["sigma_300K"],
                           "sigma_375K": dataset["si_dn_dt"]["coefficients"]["sigma_375K"],
                           "function": "dn_dt_si_sigma_per_k",
                           "low_corner": "franta2017", "high_corner": "lukes"},
        "si_dn_dt_slope_per_k": {"kind": "range", "nominal": float(si_dn_dt_slope_per_k(LAM_REF_M, 300.0)),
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
        "plasma_model": {"kind": "switch", "nominal": "nsm2011", "alternatives": ["soref1987"]},
        "plasma_rel": {"kind": "rel", "sigma": dataset["plasma_nsm2011"]["uncertainty"]["rel"]},
        "tpa_beta_m_per_w": {"kind": "range", "nominal": tpa_beta_m_per_w(), "lo": tpa_beta_m_per_w("low"),
                             "hi": tpa_beta_m_per_w("high")},
        "kerr_n2_m2_per_w": {"kind": "range", "nominal": kerr_n2_m2_per_w(), "lo": kerr_n2_m2_per_w("low"),
                             "hi": kerr_n2_m2_per_w("high")},
        "ge_dark_ea_ev": {"kind": "range", "nominal": ge_pd_dark_ea_ev(), "lo": ge_pd_dark_ea_ev("low"),
                          "hi": ge_pd_dark_ea_ev("high"), "stress": ge_pd_dark_ea_ev("stress")},
        "ge_dark_i0_a_25c": {"kind": "range", "lo": GE_PD_DARK_I0_A_RANGE[0], "hi": GE_PD_DARK_I0_A_RANGE[1]},
        "ge_resp_tc_per_k": {"kind": "range", "nominal": 0.0,
                             "lo": dataset["ge_pd_responsivity"]["coefficients"]["tc_per_k_range"][0],
                             "hi": dataset["ge_pd_responsivity"]["coefficients"]["tc_per_k_range"][1]},
    }
    for f in HEATER_FAMILIES:
        uncertainties[f"heater_tcr_per_k_{f}"] = {"kind": "range", "nominal": family_coefficients[f]["nominal"],
            "lo": family_coefficients[f]["range"][0],
                                      "hi": family_coefficients[f]["range"][1],
                                          "provenance": family_coefficients[f]["provenance"]}
    for metal in _METALS:
        spec = dataset["k_metals"]["coefficients"][metal]
        uncertainties[f"k_{metal}"] = {"kind": "range", "nominal": spec["nominal"], "lo": spec["range"][0],
            "hi": spec["range"][1]}
    return uncertainties


# docs table
# (source, provenance) of material entry `key`.
def _source_and_provenance(key):
    entry = data()[key]
    return entry.get("source", ""), entry.get("provenance", "")


# the material values used by the plant, evaluated by this module at `lam_m` and `temps_k`.
# each row — `property, symbol, unit, values (one per temperature, in the display unit), scale (display = SI x scale), function, uncertainty, valid_range, source, provenance`.
# Used to generate the materials part of docs/PARAMETERS.md (see `material_table_markdown`).
def material_table(lam_m: float = LAM_REF_M, temps_k=(300.0, 375.0)) -> list[dict]:
    T = np.asarray(temps_k, dtype=float)
    rows: list[dict] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterialRangeWarning)

        def add(prop, symbol, unit, values, func, key, unc, rng, scale=1.0, src=None, prov=None):
            s, p = _source_and_provenance(key)
            vals = np.broadcast_to(np.asarray(values, dtype=float), T.shape) * scale
            rows.append({"property": prop, "symbol": symbol, "unit": unit, "values": [float(v) for v in vals],
                         "scale": scale, "function": func, "uncertainty": unc, "valid_range": rng,
                         "source": src or s, "provenance": prov or p})

        add("Si index (recommended: Li shape, Frey level)", "n_Si", "1", n_si(lam_m, T), "n_si", "si_index_recommended",
            "+/-5e-4 (Li level is 4.1e-3 lower)", "1.26-1.36 um, 250-400 K")
        add("Si index (Li 1980 level, alternative)", "n_Si,Li", "1", n_si(lam_m, T, "li"), "n_si(level='li')",
            "si_index_li1980", "+/-2e-3", "1.2-14 um, 100-750 K")
        add("Si thermo-optic coefficient", "dn_Si/dT", "1e-4/K", dn_dt_si_per_k(lam_m, T), "dn_dt_si_per_k",
            "si_dn_dt", "+/-0.07e-4 (300 K), +/-0.10e-4 (375 K)", "1.2-14 um, 100-750 K", scale=1e4)
        add("Si second T-derivative", "d2n_Si/dT2", "1e-7/K^2", d2n_dt2_si_per_k2(lam_m, T), "d2n_dt2_si_per_k2",
            "si_d2n_dt2", "1.7-2.8e-7 across sources", "as Li", scale=1e7)
        add("Si dn/dT normalized slope", "beta_Si", "1e-3/K", si_dn_dt_slope_per_k(lam_m, T), "si_dn_dt_slope_per_k",
            "si_dn_dt_slope", "1.0-1.45e-3 across sources", "273-400 K", scale=1e3)
        add("Si material group index (recommended)", "n_g,Si", "1", n_g_si(lam_m, T), "n_g_si", "si_group_index",
            "+/-0.02", "1.26-1.36 um")
        add("Si material group index (Li level)", "n_g,Si,Li", "1", n_g_si(lam_m, T, "li"), "n_g_si(level='li')",
            "si_group_index", "+/-0.02", "1.26-1.36 um")
        add("SiO2 index, thermal oxide / BOX (absolute)", "n_SiO2", "1", n_sio2(lam_m, T), "n_sio2", "sio2_index_films",
            "+/-3e-3", "0.21-3.71 um")
        add("SiO2 index, PECVD / BEOL", "n_SiO2,PECVD", "1", n_sio2(lam_m, T, "pecvd"), "n_sio2(kind='pecvd')",
            "sio2_index_films", "+/-0.01", "0.21-3.71 um")
        add("SiO2 thermo-optic, thermal oxide", "dn_SiO2/dT", "1e-6/K", dn_dt_sio2_per_k(T), "dn_dt_sio2_per_k",
            "sio2_dn_dt", "+/-15 %", "30-310 K measured; above 300 K assumed", scale=1e6)
        add("SiO2 thermo-optic, PECVD / BEOL", "dn_SiO2,PECVD/dT", "1e-6/K", dn_dt_sio2_per_k(T, "pecvd"),
            "dn_dt_sio2_per_k(kind='pecvd')", "sio2_dn_dt", "+/-15 %", "as above", scale=1e6)
        add("SiO2 material group index", "n_g,SiO2", "1", n_g_sio2(lam_m, T), "n_g_sio2", "sio2_index_malitson",
            "+/-1e-4", "0.21-3.71 um")
        add("Si linear expansion", "alpha_L,Si", "1e-6/K", alpha_l_si_per_k(T), "alpha_l_si_per_k", "si_alpha_l",
            "+/-0.2e-6", "120-1500 K", scale=1e6)
        add("SiO2 linear expansion", "alpha_L,SiO2", "1e-6/K", alpha_l_sio2_per_k(T), "alpha_l_sio2_per_k",
            "sio2_alpha_l", "+/-0.05e-6", "273-473 K", scale=1e6)
        add("Ring thermal-shift ceiling (n_eff/n_g = 0.6)", "dlambda/dT_max", "pm/K",
            dlambda_dt_ceiling_pm_per_k(lam_m, T)[0], "dlambda_dt_ceiling_pm_per_k", "ring_thermal_shift_ceiling",
            "-4 to +3 pm/K", "Si-core, SiO2-clad rings")
        add("Si thermal conductivity, bulk", "k_Si", "W/(m K)", k_si_bulk_w_per_m_k(T), "k_si_bulk_w_per_m_k",
            "k_si_bulk", "+/-5 %", "250-500 K")
        for d in (160.0, 200.0, 220.0):
            add(f"Si thermal conductivity, {d:.0f} nm film (in-plane)", f"k_Si,{d:.0f}", "W/(m K)",
                k_si_film_w_per_m_k(T, d), f"k_si_film_w_per_m_k(t, {d:.0f})", "k_si_film", "+/-15 %",
                "150-300 nm films")
        add("SiO2 thermal conductivity, thermal oxide", "k_SiO2", "W/(m K)", k_sio2_w_per_m_k(T), "k_sio2_w_per_m_k",
            "k_sio2", "+/-10 % (Corning also prints 1.30)", "250-500 K")
        add("SiO2 thermal conductivity, PECVD / BEOL", "k_SiO2,PECVD", "W/(m K)", k_sio2_w_per_m_k(T, "pecvd"),
            "k_sio2_w_per_m_k(kind='pecvd')", "k_sio2", "+/-10 %", "films > 100 nm")
        add("Low-k SiOC:H (dense / 30 % porous)", "k_lowk", "W/(m K)", k_low_k_w_per_m_k(T, "dense"),
            "k_low_k_w_per_m_k", "k_low_k", "factor 2; porous 0.1", "room temperature")
        for m, lab in (("cu_beol", "Cu BEOL line"), ("w_film", "W film"), ("tin_film", "TiN film")):
            rng = _coeffs("k_metals")[m]["range"]
            add(f"{lab} thermal conductivity", f"k_{m}", "W/(m K)", k_metal_w_per_m_k(m, T),
                f"k_metal_w_per_m_k('{m}')", "k_metals", f"{rng[0]:g}-{rng[1]:g}", "273-400 K (T-independent)")
        for m, lab, key in (("si", "Si", "rho_c"), ("sio2", "SiO2", "rho_c"), ("cu", "Cu", "rho_c"),
                            ("w", "W", "rho_c"), ("tin", "TiN", "rho_c"), ("low_k", "low-k", "rho_c")):
            unc = {"si": "+/-1.5 %", "sio2": "+/-5 %",
                   "low_k": "0.9-1.8 (assumed, no source)"}.get(m, "+/-5 % (assumed)")
            prov = {"si": "derived", "sio2": "derived"}.get(m, "assumed")
            add(f"Volumetric heat capacity, {lab}", f"rho c_{lab}", "MJ/(m^3 K)", rho_c_j_per_m3_k(m, T),
                f"rho_c_j_per_m3_k('{m}')", key, unc, "273-400 K", scale=1e-6, prov=prov)
        add("Thermal boundary resistance Si/SiO2", "R_I", "1e-8 m^2 K/W", thermal_boundary_resistance_m2_k_per_w(),
            "thermal_boundary_resistance_m2_k_per_w", "thermal_boundary_resistance", "metal/dielectric ~10x",
            "78-400 K", scale=1e8)
        for model, lab, key in (("nsm2011", "NSM 2011 (default)", "plasma_nsm2011"),
                                ("soref1987", "Soref-Bennett 1987", "plasma_soref1987")):
            dn, da = plasma_dispersion(1e18, 1e18, model)
            add(f"Free-carrier delta_n at 1e18 e + 1e18 h, {lab}", "delta_n_fc", "1e-3", dn,
                f"plasma_dispersion(model='{model}')", key, "~+/-15 %", "1e17-1e20 cm^-3, 300 K", scale=1e3)
            add(f"Free-carrier delta_alpha at 1e18 e + 1e18 h, {lab}", "delta_alpha_fc", "1/cm", da,
                f"plasma_dispersion(model='{model}')", key, "~+/-15 %", "1e17-1e20 cm^-3, 300 K", scale=1e-2)
        add("Two-photon absorption", "beta_TPA", "cm/GW", tpa_beta_m_per_w(), "tpa_beta_m_per_w", "tpa_beta",
            "0.5-2.0 cm/GW", "~1.3 um, 300 K", scale=1e11)
        add("Kerr index", "n_2", "1e-14 cm^2/W", kerr_n2_m2_per_w(), "kerr_n2_m2_per_w", "kerr_n2", "3-6e-14",
            "1.2-1.55 um", scale=1e18)
        add("Si band gap", "E_g", "eV", eg_si_ev(T), "eg_si_ev", "si_bandgap", "+/-2 meV", "0-1000 K")
        add("Si intrinsic density", "n_i", "1e10 cm^-3", ni_si_per_cm3(T), "ni_si_per_cm3", "si_intrinsic_density",
            "+/-1 % at 300 K", "78-340 K (extrapolated above)", scale=1e-10)
        add("Built-in voltage, 1e18/1e18 cm^-3", "V_bi", "V", vbi_v(1e18, 1e18, T), "vbi_v", "pn_builtin_voltage",
            "BGN lowers by ~0.05 V", "273-400 K")
        add("dV_bi/dT, 1e18/1e18 cm^-3", "dV_bi/dT", "mV/K", dvbi_dt_v_per_k(1e18, 1e18, T), "dvbi_dt_v_per_k",
            "pn_builtin_voltage", "-", "273-400 K", scale=1e3)
        add("TCR of n-type Si heater, 1e19 cm^-3 (Arora)", "TCR_Si", "1e-3/K", tcr_doped_si_per_k(1e19, T),
            "tcr_doped_si_per_k", "doped_si_tcr", "+/-50 %", "250-500 K", scale=1e3)
        for fam in HEATER_FAMILIES:
            spec = _coeffs("heater_tcr_family")[fam]
            add(f"Heater TCR, family {fam}", f"TCR_{fam}", "1e-3/K", heater_tcr_per_k(fam),
                f"heater_tcr_per_k('{fam}')", "heater_tcr_family",
                f"{spec['range'][0] * 1e3:g}-{spec['range'][1] * 1e3:g}e-3", "273-400 K",
                scale=1e3, src=spec["source"], prov=spec["provenance"])
        add("Ge PD responsivity limit (eta = 1)", "R_max", "A/W", ge_pd_responsivity_limit_a_per_w(lam_m),
            "ge_pd_responsivity_limit_a_per_w", "ge_pd_responsivity", "G25 measured 0.88-1.04", "-")
        add("Ge PD dark current, ratio to 25 C (Ea 0.37 eV)", "I_d/I_d0", "1", ge_pd_dark_current_a(1.0, T),
            "ge_pd_dark_current_a", "ge_pd_dark_current", "Ea 0.35-0.38 eV (stress 0.5)", "25-85 C data")
    return rows


# markdown rendering of `material_table`.
def material_table_markdown(lam_m: float = LAM_REF_M, temps_k=(300.0, 375.0)) -> str:
    rows = material_table(lam_m, temps_k)
    head = ["Property", "Symbol", "Unit"] + [f"{t:g} K" for t in temps_k] + ["Uncertainty", "Valid range",
                                                                              "Provenance", "Function"]
    out = [f"Materials model `{MODEL_ID}` at {lam_m * 1e9:.0f} nm (sha256 {data_sha256()[:12]}).", "",
           "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        vals = [f"{v:.5g}" for v in r["values"]]
        out.append("| " + " | ".join([r["property"], r["symbol"], r["unit"], *vals, r["uncertainty"],
                                      r["valid_range"], r["provenance"], f"`{r['function']}`"]) + " |")
    return "\n".join(out) + "\n"
