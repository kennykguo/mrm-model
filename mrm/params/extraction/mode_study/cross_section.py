# Build and write the optical input table for one waveguide cross-section.
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from mrm.params.extraction import common
from mrm.params.extraction.mode_study.extractor import Extractor
from mrm.params.extraction.mode_study.mesh_checks import (
    solver_reference_radius,
    validation_mesh_convergence,
    validation_production_mesh_bias,
    validation_tidy3d_crosscheck_uncertainty,
)
from mrm.params.extraction.mode_study.properties import (
    validation_decea_comparison,
    validation_mode_families,
    physics_fractions_block,
    physics_index_weight_block,
    physics_jacobian_block,
    physics_wavelength_sweep,
    physics_radiation_loss,
    physics_slab_sweep,
    physics_thermal_sweep,
    validation_tidy3d_block,
)
from mrm.params.extraction.mode_study.settings import (
    R_REF_RULE,
    R_REF_RULE_DECEA,
    SCHEMA,
    Settings,
)


# solve one cross-section, save the modes JSON and sidecar, and return the data.
# first choose the radius from the design FSR, or use the printed de Cea radius.
# at that fixed radius, solve wavelength and temperature sweeps, material weights, mode fractions, mesh convergence, and radiation loss.
# record numerical errors separately from material and geometry uncertainty.
# normal cross-sections also get a Tidy3D comparison, geometry derivatives, parasitic-mode checks, and an alternative radius.
# the de Cea case instead compares the model with the published ring.
def io_extract_cross_section(
    xs: common.XSec,  # xs = cross-section (mixed units) - waveguide geometry, claddings and design wavelength - type common.XSec
    st: Settings,  # st = settings (mixed units) - mesh scales, sweep grids, steps and optional blocks - type Settings
    out_dir: Path,  # out_dir = directory (1) - output directory of the modes artefact - type Path
) -> (
    dict  # return = result (mixed units) - the modes_<xsec> data record that was written - type dict
):
    from mrm import materials
    t_start = time.time()
    extractor = Extractor(xs, st)
    common.io_log_progress(f"=== {xs.name}: {xs.packing_artefact_record()}")
    # design wavelength converted from um to nm.
    lam0_nm = xs.lam0_um * 1e3
    is_decea = xs.name == "decea2019"

    # 1.
    # straight
    # solve the straight mode, its n_eff and n_g, and its record.
    straight_mode = extractor.solver_mode()
    n_s, ng_s, ng_s_err = extractor.physics_group_index(rich=True)
    straight = {"n_eff": n_s, "n_g": ng_s, "dneff_dt_per_k": extractor.physics_thermo_optic_slope(), **physics_fractions_block(straight_mode, xs),
                "index_weights": physics_index_weight_block(extractor, None)}
    common.io_log_progress(f"straight: n_eff {n_s:.6f} n_g {ng_s:.5f}")

    # 2.
    # r_ref
    # the de Cea ring has a printed radius.
    if is_decea:
        # centreline = printed 10 um outer radius - half the width, with the width converted from nm to um.
        r_ref_info = {"r_ref_um": 10.0 - xs.width_nm * 5e-4, "note": "centreline of the printed 10 um outer radius"}
    else:
        # every other cross-section takes the radius that matches the design FSR.
        r_ref_info = solver_reference_radius(extractor)
    R = r_ref_info["r_ref_um"]
    common.io_log_progress(f"r_ref = {R:.5f} um")

    # 3.
    # bent at r_ref, T_ref
    # solve the bent mode and its wavelength sweep at r_ref.
    bent_mode = extractor.solver_mode(R=R)
    n_b, ng_b, ng_b_err = extractor.physics_group_index(R=R, rich=True)
    lam_sweep = physics_wavelength_sweep(extractor, R)
    # c is the quadratic n_eff(lambda) fit about lambda0.
    c = lam_sweep["poly2"]
    ngd = ng_b
    dng_dl = None
    # dn_g/dlambda from the local second difference (more accurate than the global fit) -
    # n_g = n - lambda dn/dlambda, so dn_g/dlambda = -lambda d2n/dlambda2 (per nm)
    h = 0.005
    n_minus, n_centre, n_plus = (extractor.physics_effective_index(lam=xs.lam0_um - h, R=R), n_b, extractor.physics_effective_index(lam=xs.lam0_um + h, R=R))
    d2 = (n_plus - 2 * n_centre + n_minus) / (h * 1e3) ** 2                 # per nm^2
    dng_dl = -xs.lam0_um * 1e3 * d2
    # thermal sweep, material index weights and mode fractions of the bent mode.
    thermal = physics_thermal_sweep(extractor, R)
    weights = physics_index_weight_block(extractor, R)
    fractions = physics_fractions_block(bent_mode, xs)
    # n_g from the fit = c0 - lambda0 c1, dn_g/dlambda from the fit = -2 lambda0 c2, and FSR = c / (n_g 2 pi R) in THz and lambda^2 / (n_g 2 pi R) in nm.
    result = {"schema": SCHEMA, "xsec": xs.packing_artefact_record(), "r_ref_um": R, "lambda0_nm": lam0_nm, "t_ref_c": common.T_REF_C,
           "n_eff": n_b, "n_eff_poly_lambda": c, "n_eff_poly_note": "n_eff_bent(lambda) = c0 + c1*(lam-lam0) + "
           "c2*(lam-lam0)^2, lam in nm, at t_ref_c, referenced to r_ref_um",
           "n_g": ng_b, "n_g_from_poly": c[0] - lam0_nm * c[1], "dn_g_dlambda_per_nm": dng_dl,
           "dn_g_dlambda_from_poly_per_nm": -2.0 * lam0_nm * c[2],
           "fsr_thz": common.C0 / (ng_b * 2 * math.pi * R * 1e-6) / 1e12,
           "fsr_nm": (xs.lam0_um * 1e-6) ** 2 / (ng_b * 2 * math.pi * R * 1e-6) * 1e9}
    # temperature series of n_eff, n_g, dn_eff/dT and the n_eff(lambda, T) table.
    t_rows = thermal["rows"]
    result["n_eff_t"] = {"t_c": [r["t_c"] for r in t_rows], "value": [r["n_eff"] for r in t_rows]}
    result["n_g_t"] = {"t_c": [r["t_c"] for r in t_rows], "value": [r["n_g"] for r in t_rows]}
    result["dneff_dt_per_k"] = {"t_c": [r["t_c"] for r in t_rows], "value": [r["dneff_dt_per_k"] for r in t_rows]}
    result["n_eff_table"] = {**thermal["table"],
                          "note": "bent TE0 n_eff(lambda, T) at r_ref (rows: lambda_nm, columns: t_c)"}
    # alpha_L and dlambda/dT series, with and without expansion.
    result["alpha_l_per_k"] = {"t_c": [r["t_c"] for r in t_rows], "value": [r["alpha_l_per_k"] for r in t_rows],
                            "model": "Si, Okada & Tokumaru 1984, substrate-clamped (mrm.materials.physics_silicon_expansion_coefficient)"}
    result["dlambda_dt_pm_per_k"] = {"t_c": [r["t_c"] for r in t_rows],
                                  "value": [r["dlambda_dt_pm_per_k"] for r in t_rows],
                                  "formula": "(lam/n_g)*(dneff/dT + n_eff*alpha_L) at lambda0 (a locked ring's "
                                             "resonance sits at its line)"}
    result["dlambda_dt_thermo_optic_only_pm_per_k"] = {
        "t_c": [r["t_c"] for r in t_rows], "value": [r["dlambda_dt_thermo_optic_only_pm_per_k"] for r in t_rows]}
    # beta of the temperature shape s(T) = s0 (1 + beta (T - T0)) of dlambda/dT, about 25 C and about 105 C.
    # the preset's ring.thermal.dlambda_dt_beta_per_k uses it as the alternative tangent_25 - the runtime applies beta
    # only when fidelity.thermo_optic_order = 2 (the default)
    t_c = np.array(result["dlambda_dt_pm_per_k"]["t_c"])
    slope_pm = np.array(result["dlambda_dt_pm_per_k"]["value"])
    # a slope needs at least two temperatures.
    if len(t_c) >= 2:
        # fit dlambda/dT with a polynomial of degree up to two, then beta = (ds/dT) / s at each T0.
        p = np.polyfit(t_c, slope_pm, min(2, len(t_c) - 1))
        dslope_dt = np.polyder(p)
        result["dlambda_dt_beta_per_k"] = {
            "t0_c": [25.0, 105.0],
            "value": [float(np.polyval(dslope_dt, t0) / np.polyval(p, t0)) for t0 in (25.0, 105.0)],
            "fit": "quadratic in T over the table"}
    # uncertainty of dlambda/dT from the Si dn/dT spread (materials)
    # w_si is the index weight dn_eff/dn_Si, and sigma = (lam/n_g) * w_si * sigma(dn_Si/dT) in pm/K.
    w_si = weights["fd"]["si"]
    result["dlambda_dt_material_sigma_pm_per_k"] = {
        "t_c": [r["t_c"] for r in t_rows],
        "value": [xs.lam0_um * 1e3 / r["n_g"] * w_si * r["sigma_dn_si_dt_per_k"] * 1e3 for r in t_rows],
        "note": "(lam/n_g) * dn_eff/dn_Si * sigma(dn_Si/dT); geometry uncertainty enters via the Jacobian"}
    # copy the index weights and their identity check.
    result["index_weights"] = {k: v for k, v in weights["fd"].items()}
    result["index_weight_check"] = {"sum_ng_i_w_i": weights["sum_ng_i_w_i"], "n_g": weights["n_g"],
                                 "residual": weights["identity_residual"], "perturbation": weights["perturbation"],
                                 "n_g_material": weights["n_g_material"]}
    # copy the power, energy, area, TE and centroid fractions.
    result["power_fraction"] = fractions["power_fraction"]
    result["energy_fraction"] = fractions["energy_fraction"]
    result["mode_area_um2"] = fractions["mode_area_um2"]
    result["te_fraction"] = fractions["te_fraction"]
    result["power_centroid_x_um"] = fractions["power_centroid_x_um"]
    # the straight record and the material indices at the reference point.
    result["straight"] = straight
    result["materials_at_ref"] = {"n": common.physics_material_indices(xs, xs.lam0_um, extractor.t_ref_k),
                               "n_g": common.physics_material_group_indices(xs, xs.lam0_um, extractor.t_ref_k),
                               "dn_dt": common.physics_material_thermo_optic_slopes(xs, xs.lam0_um, extractor.t_ref_k)}
    # the alternative Si index level - the Li 1980 level instead of the Frey/Franta level (they differ by about 4.1e-3 in n_Si) - the result is the resonance shift that this choice makes
    n_li = extractor.physics_effective_index(R=R, si_level="li")
    result["si_level_alternative"] = {"n_eff_li_level": n_li, "delta_n_eff": n_li - n_b,
                                   "delta_lambda_res_nm": lam0_nm / ng_b * (n_li - n_b)}
    common.io_log_progress(f"bent: n_eff {n_b:.6f} n_g {ng_b:.5f} "
               f"dl/dT(25C) {t_rows[min(1, len(t_rows) - 1)]['dlambda_dt_pm_per_k']:.3f}")

    validation = {}
    # 4.
    # mesh convergence at r_ref
    conv = validation_mesh_convergence(extractor, R)
    validation["mesh_convergence"] = conv
    result["discretization_error"] = {k: conv[k]["err"] for k in ("n_eff_bent", "n_g_bent", "dneff_dt_bent",
        "w_si_pert")}
    validation["production_mesh_bias"] = validation_production_mesh_bias(conv, st.mesh_scale, lam0_nm, ng_b)

    # 5.
    # radiation loss at r_ref (TE0)
    # the PML solve is optional.
    if st.pml:
        rad_loss = physics_radiation_loss(extractor, R)
        result["alpha_rad_db_per_cm"] = rad_loss.get("alpha_rad_db_per_cm")
        result["alpha_rad"] = rad_loss
        rad_loss["second_method"] = ("Tidy3D's local mode solver with bend_radius and PML returned only PML modes "
                                     "for this geometry (graded and uniform grids, 12-60 PML cells; tested), so the "
                                     "FEM-PML is validated instead against the exact complex-frequency (Hankel) "
                                     "solution of a 2-D ring in modes_study_bend.json (Q_rad within 0.2 % for Q_rad "
                                     "> 2e4).")
        # Q_rad is defined only for a positive radiation loss.
        if rad_loss.get("alpha_rad_db_per_cm") is not None and rad_loss["alpha_rad_db_per_cm"] > 0:
            # Q_rad = 2 pi n_g / (lambda alpha), with alpha in 1/m from dB/cm
            rad_loss["q_rad"] = 2 * math.pi * ng_b / (xs.lam0_um * 1e-6 * rad_loss["alpha_rad_db_per_cm"] * 100
                                                      * math.log(10) / 10)
    # 6.
    # Tidy3D cross-check of n_eff at the same r_ref
    if st.tidy3d and not is_decea:
        fem_iso = extractor.physics_effective_index(R=R, form="isotropic")
        # a failed Tidy3D run is recorded instead of stopping the extraction.
        try:
            result["crosscheck"] = validation_tidy3d_block(extractor, R, n_b, n_s, fem_iso)
        except Exception as e:
            # store the first 400 characters of the error.
            result["crosscheck"] = {"error": repr(e)[:400]}
    else:
        # without Tidy3D, record the FEM values only.
        result["crosscheck"] = {"femwell_n_eff": n_b, "femwell_isotropic_n_eff": extractor.physics_effective_index(R=R, form="isotropic"),
                             "tidy3d_n_eff": None, "same_r_ref": True, "note": "tidy3d skipped"}
    # 7.
    # geometry Jacobian (and, for a rib, the slab sweep)
    if not is_decea:
        result["jacobian"] = physics_jacobian_block(extractor, R, {"n_g": ng_b})
        # the slab sweep runs for a rib in full runs with the PML.
        if xs.validation_is_rib and st.pml and not st.quick:
            result["slab_sweep"] = physics_slab_sweep(extractor, R)
    # 8.
    # the parasitic mode families TM0 and TE1
    if st.families and not is_decea:
        # solve TM0 and TE1 at r_ref.
        result["mode_families"] = validation_mode_families(extractor, R)
    # 9.
    # a second radius, settings.alt_radius_um (by default the 7.5 um GF PDK radius)
    if not is_decea and st.alt_radius_um:
        # n_eff, n_g and dn_eff/dT at the second radius.
        r_alt = st.alt_radius_um
        n_a, ng_a, _ = extractor.physics_group_index(R=r_alt)
        dndt_a = extractor.physics_thermo_optic_slope(R=r_alt)
        alpha_l = float(materials.physics_silicon_expansion_coefficient(extractor.t_ref_k))
        # dlambda/dT = (lam/n_g)(dn_eff/dT + n_eff alpha_L) in pm/K, and the FSR in THz and nm.
        alt_block = {"r_um": r_alt, "n_eff": n_a, "n_g": ng_a, "dneff_dt_per_k": dndt_a,
                     "dlambda_dt_pm_per_k": xs.lam0_um * 1e3 / ng_a * (dndt_a + n_a * alpha_l) * 1e3,
                     "fsr_thz": common.C0 / (ng_a * 2 * math.pi * r_alt * 1e-6) / 1e12,
                     "fsr_nm": (xs.lam0_um * 1e-6) ** 2 / (ng_a * 2 * math.pi * r_alt * 1e-6) * 1e9,
                     "n_eff_isotropic": extractor.physics_effective_index(R=r_alt, form="isotropic")}
        # radiation loss at the second radius when the PML is on.
        if st.pml:
            alt_block["alpha_rad_db_per_cm"] = physics_radiation_loss(extractor, r_alt, full=False).get("alpha_rad_db_per_cm")
        result["alt_radius"] = alt_block
    # 10.
    # VAL-7 - the comparison with de Cea 2019
    if is_decea:
        # compare with the published ring.
        result["replication"] = validation_decea_comparison(extractor, R, n_b, ng_b, weights, fractions)
    # record the solver, then the sidecar of inputs, mesh, validation and assumptions.
    result["solver"] = {"primary": "FEM, exact bend transform (mrm.params.extraction.common.FemProblem; femwell mesh and "
                                "formulation, scikit-fem)", "nsolves": extractor.nsolves,
                     "solve_seconds": round(extractor.solve_seconds, 1)}
    # the r_ref rule is the printed-radius rule for de Cea and the FSR rule otherwise.
    sidecar = {"schema": SCHEMA, "xsec": xs.name,
               "inputs": {"geometry": common.packing_geometry_input(xs), "materials": common.packing_materials_input(),
                          "film_nm": xs.film_nm, "lambda0_nm": lam0_nm, "t_ref_c": common.T_REF_C,
                          "fsr_design_thz": common.FSR_DESIGN_HZ / 1e12, "r_ref_rule": R_REF_RULE_DECEA if is_decea
                          else R_REF_RULE, "settings": {k: v for k, v in st.__dict__.items()}},
               "mesh": {"production": common.MeshSpec(scale=st.mesh_scale).packing_artefact_record(),
                        "window_bent": extractor.assembly_window(bent=True).packing_artefact_record(),
                        "elements": "2nd-order Nedelec (transverse) x 2nd-order Lagrange (longitudinal)"},
               "validation": {**validation,
                              "index_weight_identity_residual": weights["identity_residual"],
                              "crosscheck_delta_tidy3d": result.get("crosscheck", {}).get("delta"),
                              "crosscheck_tidy3d_uncertainty": validation_tidy3d_crosscheck_uncertainty(
                                  result.get("crosscheck"), lam0_nm, ng_b, conv["n_eff_bent"]["f0"]),
                              "bend_formulation": "exact transform; see modes_study_bend.json"},
               "assumptions": {
                   "substrate": "omitted: the 2 um BOX makes substrate leakage negligible (decay "
                                "exp(-2 k0 sqrt(n_eff^2 - n_ox^2) * 2 um) < 1e-14)",
                   "expansion": "ring length follows the substrate-clamped Si alpha_L; the change of the cross-section "
                                "(width, film) with temperature and stress-optic terms are neglected (< 0.5 % of "
                                "dn_eff/dT, estimated from the Jacobian x alpha_Si x dimensions)",
                   "doping": "undoped Si; the plant adds the junction response at its operating bias",
                   "geometry": xs.provenance},
               "runtime_s": round(time.time() - t_start, 1)}
    # write modes_<xsec> and its sidecar.
    name = f"modes_{xs.name}"
    p, sp = common.io_write_artefact(name, result, sidecar, out_dir=out_dir)
    common.io_log_progress(f"wrote {p} ({time.time() - t_start:.0f} s, {extractor.nsolves} solves)")
    return result
