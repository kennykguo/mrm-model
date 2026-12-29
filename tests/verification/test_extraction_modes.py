"""Checks the mode and coupler extraction (mrm.params.extraction.modes, mrm.params.extraction.coupling) and its artefacts.

Read this first
---------------
The mode extraction solves the waveguide mode of each cross-section (femwell FEM, cross-checked with Tidy3D and,
for the bend, Meep) and writes modes_<xsec>.json: n_eff(lambda), n_g, the thermo-optic tables, the index weights
and the Jacobian against geometry. The coupler extraction writes coupling_<xsec>.json: the power coupling kappa^2
per pass against gap and wavelength, and the design gaps. The fast tests load the committed artefacts in
mrm/data/extracted/ and check their identities, schema and the solver cross-checks recorded in them. Solver re-runs
are marked slow.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import pytest

from mrm.params.extraction import common

DATA = common.DATA_DIR
XSECS_MODES = ("rib160", "rib200", "strip400x200")
XSECS_COUPLING = ("rib160", "rib200", "strip400x200")
LIGHTMATTER_XSECS = ("rib160", "rib200")


def test_optical_mesh_error_uses_distinct_finite_levels():
    """A failed mode solve supplies no error bound. Three valid unequal spacings recover a known quadratic limit."""
    h = np.array([4.0, 1.0, 2.5])
    result = common.validation_richardson_extrapolation(h, 3 + 0.25 * h**2)
    assert result["p"] == pytest.approx(2)
    assert result["f0"] == pytest.approx(3)
    assert result["err"] == pytest.approx(0.25)
    for mesh, values, order in ((h, [1, 2, np.nan], None), ([1, 1], [2, 3], 2), ([1], [2], 2),
                                ([0, 1], [2, 3], 2), ([1, 2], [3], None), ([1, 2], [3, 4], np.inf)):
        with pytest.raises(ValueError):
            common.validation_richardson_extrapolation(mesh, values, order)


def _q_loaded_ok(q):
    """True if the loaded Q q sits near the published 3500-4200 window (3400-4300 accepted)."""
    return 3400.0 <= q <= 4300.0


def _load_artefact(name):
    """(artefact dict, sidecar dict, artefact path) of <name>.json; skips the test if it is not generated."""
    path = DATA / f"{name}.json"
    side = DATA / f"{name}.sidecar.json"
    if not path.exists() or not side.exists():
        pytest.skip(f"artefact {name} not generated yet")
    return json.loads(path.read_text()), json.loads(side.read_text()), path


# -------------------------------------------------------------------------------------------------------- modes: schema

@pytest.mark.parametrize("xs", XSECS_MODES + ("decea2019",))
def test_modes_sidecar_sha256_and_schema(xs):
    d, side, path = _load_artefact(f"modes_{xs}")
    assert side["schema"] == "modes/1" and d["schema"] == "modes/1"
    assert side["sha256"] == common.io_sha256_file(path)
    for k in ("inputs", "tool_versions", "mesh", "validation", "created_utc"):
        assert k in side, k
    assert side["inputs"]["materials"]["schema"] == "materials/1"
    from mrm import materials
    assert side["inputs"]["materials"]["sha256"] == materials.io_material_digest(), "materials changed since the extraction"


@pytest.mark.parametrize("xs", XSECS_MODES)
def test_modes_contract_fields(xs):
    """Every field of the modes/1 contract (docs/reference/ARCHITECTURE.md, "Waveguide modes")."""
    d, _, _ = _load_artefact(f"modes_{xs}")
    for k in ("width_nm", "film_nm", "slab_nm", "sidewall_deg", "clad"):
        assert k in d["xsec"], k
    for k in ("r_ref_um", "lambda0_nm", "t_ref_c", "n_eff_poly_lambda", "n_g", "dn_g_dlambda_per_nm",
              "dneff_dt_per_k", "alpha_l_per_k", "dlambda_dt_pm_per_k", "index_weights", "power_fraction",
              "mode_area_um2", "alpha_rad_db_per_cm", "jacobian", "crosscheck", "mode_families", "alt_radius"):
        assert k in d, k
    assert len(d["n_eff_poly_lambda"]) == 3
    for k in ("dneff_dt_per_k", "alpha_l_per_k", "dlambda_dt_pm_per_k"):
        assert d[k]["t_c"] == [0.0, 25.0, 50.0, 75.0, 105.0, 125.0]
        assert len(d[k]["value"]) == 6
    for k in ("tidy3d_n_eff", "femwell_n_eff", "delta", "same_r_ref"):
        assert k in d["crosscheck"], k
    assert d["crosscheck"]["same_r_ref"] is True
    assert set(d["index_weights"]) >= {"si", "box", "clad"}


# ---------------------------------------------------------------------------------------------------- modes: identities

@pytest.mark.parametrize("xs", XSECS_MODES + ("decea2019",))
def test_index_weight_identity(xs):
    """The index-weight identity: sum_i n_g,i dn_eff/dn_i = n_g to 1e-4."""
    d, _, _ = _load_artefact(f"modes_{xs}")
    chk = d["index_weight_check"]
    s = sum(chk["n_g_material"][k] * d["index_weights"][k] for k in d["index_weights"])
    assert abs(s - chk["n_g"]) < 1e-4
    assert abs(s - chk["sum_ng_i_w_i"]) < 1e-12
    # the first-order perturbation integral agrees with the finite differences
    for k in ("si", "box", "clad"):
        assert abs(chk["perturbation"][k] - d["index_weights"][k]) < 2e-4, k


@pytest.mark.parametrize("xs", XSECS_MODES + ("decea2019",))
def test_dlambda_dt_formula(xs):
    """dlambda/dT = (lambda/n_g) (dn_eff/dT + n_eff alpha_L) (relation R1, the thermo-optic law) is reproduced from
    the stored tables."""
    d, _, _ = _load_artefact(f"modes_{xs}")
    lam = d["lambda0_nm"]
    for i, tc in enumerate(d["dlambda_dt_pm_per_k"]["t_c"]):
        ng = d["n_g_t"]["value"][i]
        ne = d["n_eff_t"]["value"][i]
        v = lam / ng * (d["dneff_dt_per_k"]["value"][i] + ne * d["alpha_l_per_k"]["value"][i]) * 1e3
        assert v == pytest.approx(d["dlambda_dt_pm_per_k"]["value"][i], rel=1e-12)
        from mrm import materials
        assert d["alpha_l_per_k"]["value"][i] == pytest.approx(materials.physics_silicon_expansion_coefficient(tc + 273.15), rel=1e-12)


@pytest.mark.parametrize("xs", XSECS_MODES)
def test_dlambda_dt_below_materials_ceiling_and_rising(xs):
    """H_solver lies below the all-silicon materials ceiling (docs/research/02_MATERIALS.md, "What the material data
    imply for the ring's thermal shift") and rises with T (+10-20 %)."""
    from mrm import materials
    d, _, _ = _load_artefact(f"modes_{xs}")
    v = np.array(d["dlambda_dt_pm_per_k"]["value"])
    for tc, s in zip(d["dlambda_dt_pm_per_k"]["t_c"], v):
        ceil = materials.physics_ring_thermal_shift_ceiling(1.31e-6, tc + 273.15, neff_over_ng="all_si")[0]
        assert s < ceil
    assert np.all(np.diff(v) > 0)
    assert 1.08 < v[-1] / v[0] < 1.25
    assert 55.0 < v[1] < 75.0          # 25 C


@pytest.mark.parametrize("xs", XSECS_MODES)
def test_perturbation_dndt_matches_resolve(xs):
    """First-order perturbation against a re-solve: lambda sum_i w_i dn_i/dT / n_g vs the re-solved value, < 2 %."""
    d, _, _ = _load_artefact(f"modes_{xs}")
    w = d["index_weights"]
    dn = d["materials_at_ref"]["dn_dt"]
    pert = sum(w[k] * dn[k] for k in w)
    i25 = d["dneff_dt_per_k"]["t_c"].index(25.0)
    assert pert == pytest.approx(d["dneff_dt_per_k"]["value"][i25], rel=0.02)


@pytest.mark.parametrize("xs", XSECS_MODES)
def test_r_ref_gives_design_fsr(xs):
    d, _, _ = _load_artefact(f"modes_{xs}")
    fsr = common.C0 / (d["n_g"] * 2 * math.pi * d["r_ref_um"] * 1e-6)
    assert fsr == pytest.approx(1.8e12, rel=2e-4)
    assert 5.5 < d["r_ref_um"] < 7.5


@pytest.mark.parametrize("xs", XSECS_MODES)
def test_polynomial_consistent(xs):
    d, _, _ = _load_artefact(f"modes_{xs}")
    c0, c1, c2 = d["n_eff_poly_lambda"]
    assert c0 == pytest.approx(d["n_eff"], abs=1e-5)
    assert c0 - d["lambda0_nm"] * c1 == pytest.approx(d["n_g"], abs=2e-3)
    assert -2 * d["lambda0_nm"] * c2 == pytest.approx(d["dn_g_dlambda_per_nm"], abs=2e-4)
    assert d["n_eff_table"]["lambda_nm"][2] == 1310.0


@pytest.mark.parametrize("xs", XSECS_MODES + ("decea2019",))
def test_fractions_sum_to_one(xs):
    d, _, _ = _load_artefact(f"modes_{xs}")
    pf = d["power_fraction"]
    assert pf["si"] + pf["box"] + pf["clad"] + pf.get("air", 0.0) == pytest.approx(1.0, abs=2e-3)
    ef = d["energy_fraction"]
    assert ef["si"] + ef["box"] + ef["clad"] + ef.get("air", 0.0) == pytest.approx(1.0, abs=2e-3)
    assert 0.03 < d["mode_area_um2"] < 1.0 or xs == "decea2019"


@pytest.mark.parametrize("xs", XSECS_MODES)
def test_mesh_convergence_recorded(xs):
    """At least three refinements with a Richardson error estimate; the production values are converged enough."""
    d, side, _ = _load_artefact(f"modes_{xs}")
    conv = side["validation"]["mesh_convergence"]
    assert len(conv["rows"]) >= 3
    err = d["discretization_error"]
    assert err["n_eff_bent"] < 3e-4          # < 0.1 nm of resonance
    assert err["n_g_bent"] < 1e-3
    i25 = d["dneff_dt_per_k"]["t_c"].index(25.0)
    assert err["dneff_dt_bent"] < 1e-3 * d["dneff_dt_per_k"]["value"][i25]


@pytest.mark.parametrize("xs", XSECS_MODES + ("decea2019",))
def test_production_mesh_bias(xs):
    """discretization_error is the error of the FINEST level; the reported values come from the coarser production
    mesh. The sidecar records their bias f(production) - f0, recomputed here from the stored series, and it must stay
    small against the geometry uncertainty (< 0.1 nm of resonance, < 1e-3 in n_g)."""
    from mrm.params.extraction import modes
    d, side, _ = _load_artefact(f"modes_{xs}")
    conv = side["validation"]["mesh_convergence"]
    rec = side["validation"]["production_mesh_bias"]
    again = modes.validation_production_mesh_bias(conv, side["inputs"]["settings"]["mesh_scale"], d["lambda0_nm"], d["n_g"])
    assert json.loads(json.dumps(again)) == rec
    q = rec["quantities"]
    assert q["n_eff_bent"]["production_value"] == pytest.approx(d["n_eff"], abs=1e-12)
    assert abs(rec["lambda_res_bias_nm"]) < 0.1
    assert abs(q["n_eff_bent"]["bias"]) < 3e-4
    assert abs(q["n_g_bent"]["bias"]) < 1e-3
    assert abs(q["w_si_pert"]["bias"]) < 1e-3
    i25 = d["dneff_dt_per_k"]["t_c"].index(25.0)
    assert abs(q["dneff_dt_bent"]["bias"]) < 1e-3 * d["dneff_dt_per_k"]["value"][i25]


@pytest.mark.parametrize("name", [f"modes_{x}" for x in XSECS_MODES + ("decea2019",)]
                         + [f"coupling_{x}" for x in XSECS_COUPLING] + ["modes_study_bend"])
def test_sidecar_provenance_words(name):
    """The runtime loader labels values from these artefacts solver(assumed-geometry, literature-materials) (the
    junction sidecar convention), so they rank as 'assumed' in the provenance order."""
    from mrm.params.config import PROVENANCE_RANK, helper_evidence_rank, io_read_solver_value
    _, side, _ = _load_artefact(name)
    assert side["inputs"]["geometry"]["provenance"] == "assumed"
    assert isinstance(side["inputs"]["geometry"]["provenance_by_field"], dict)
    assert side["inputs"]["materials"]["provenance"] == "literature"
    _, info = io_read_solver_value(f"extracted/{name}.json:schema", None, DATA.parent)
    assert "assumed-geometry" in info["provenance"] and "literature-materials" in info["provenance"]
    assert helper_evidence_rank(info["provenance"]) == PROVENANCE_RANK.index("assumed")


@pytest.mark.parametrize("name", [f"modes_{x}" for x in XSECS_MODES + ("decea2019",)]
                         + [f"coupling_{x}" for x in XSECS_COUPLING])
def test_memory_record(name):
    """mesh.memory records the cap each run used, its peak RSS and a re-run command under the 6 GB heavy cap."""
    _, side, _ = _load_artefact(name)
    mem = side["mesh"].get("memory")
    if mem is None:
        # the extraction code does not write this record (it comes from the 3 GB-era run logs); a re-extracted
        # artefact has none
        pytest.skip(f"{name}: no mesh.memory record (re-extracted after the 3 GB-cap runs)")
    assert mem["cap_gb"] in (3.0, 6.0)
    assert mem["peak_rss_gb"] is None or 0.0 < mem["peak_rss_gb"] < mem["cap_gb"]
    assert "--heavy" in mem["rerun_command"] and "--limit-gb" not in mem["rerun_command"]
    est = mem.get("estimate")
    if est and name in ("modes_rib160", "modes_rib200"):
        assert not est["fits_3gb"] and est["fits_6gb"]


@pytest.mark.parametrize("xs", XSECS_MODES)
def test_tidy3d_crosscheck_uncertainty_recorded(xs):
    """The n_eff cross-check is only as sharp as Tidy3D's own extrapolation: the sidecar records it (recomputed
    here from the stored crosscheck block), and |delta| lies inside the conservative bound |finest - f0|."""
    from mrm.params.extraction import modes
    d, side, _ = _load_artefact(f"modes_{xs}")
    rec = side["validation"]["crosscheck_tidy3d_uncertainty"]
    fem_f0 = side["validation"]["mesh_convergence"]["n_eff_bent"]["f0"]
    again = modes.validation_tidy3d_crosscheck_uncertainty(d["crosscheck"], d["lambda0_nm"], d["n_g"], fem_f0)
    assert json.loads(json.dumps(again)) == rec
    assert rec["delta_fitted_order"] == pytest.approx(d["crosscheck"]["delta"], abs=1e-15)
    assert abs(rec["delta_fitted_order"]) < abs(rec["tidy3d_finest_minus_f0"])
    assert rec["delta_range"][0] <= rec["delta_first_order"] <= rec["delta_range"][1]
    assert abs(rec["bend_shift_rel_diff"]) < 0.02
    # Tidy3D converges at about first order here, so the limit rests on the extrapolation
    assert 0.9 < rec["tidy3d_order_p"] < 1.3


def test_unranged_assumptions_labelled():
    """Every assumed geometry value either has a range (ranges_nm) or is listed in ranges_not_assigned."""
    for name in [f"modes_{x}" for x in XSECS_MODES + ("decea2019",)] + [f"coupling_{x}" for x in XSECS_COUPLING]:
        _, side, _ = _load_artefact(name)
        g = side["inputs"]["geometry"]
        assert g["ranges_not_assigned"] == common.packing_unranged_assumptions(common.XSECS[g["name"]]), name
        assert "sidewall_deg" in g["ranges_not_assigned"] and "clad" in g["ranges_not_assigned"], name
        for k, v in g["provenance_by_field"].items():
            if k != "note" and str(v).startswith("assumed"):
                assert k in g["ranges_nm"] or k in g["ranges_not_assigned"], (name, k)


def test_cli_rejects_production_scale_outside_convergence_series(tmp_path):
    """production_mesh_bias needs the production level in the series: the CLI refuses before any solve."""
    from mrm.params.extraction import modes
    with pytest.raises(SystemExit):
        modes.io_modes_command(["--quick", "--study", "no", "--xsec", "strip400x200", "--mesh-scale", "1.0", "--out",
                    str(tmp_path)])
    with pytest.raises(SystemExit):
        modes.io_modes_command(["--study", "no", "--xsec", "rib160", "--mesh-scale", "1.0", "--conv-scales", "2.0", "1.5",
                    "--out", str(tmp_path)])
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("xs", XSECS_MODES)
def test_tidy3d_crosscheck(xs):
    """Tidy3D local solver (converged by Richardson) agrees at the same r_ref; bend shifts agree."""
    d, _, _ = _load_artefact(f"modes_{xs}")
    cc = d["crosscheck"]
    assert abs(cc["delta"]) < 1e-3
    shift_t = cc["tidy3d_bend_shift"][-1]
    assert cc["femwell_exact_bend_shift"] == pytest.approx(shift_t, rel=0.1, abs=3e-5)
    # femwell's isotropic map overestimates the shift
    assert cc["femwell_isotropic_bend_shift"] > 1.5 * cc["femwell_exact_bend_shift"]


@pytest.mark.parametrize("xs", XSECS_MODES)
def test_jacobian_names_match_realize(xs):
    from mrm.params.realize import JACOBIAN_TARGETS, _JACOBIAN_INPUT_DIMS
    d, _, _ = _load_artefact(f"modes_{xs}")
    jac = d["jacobian"]
    assert all(n in _JACOBIAN_INPUT_DIMS for n in jac["d"])
    for out, coeffs in jac["of"].items():
        assert out in JACOBIAN_TARGETS, out
        assert len(coeffs) == len(jac["d"])
    lam_w = jac["of"]["lambda_res_nm_per_nm"][jac["d"].index("width_nm")]
    lam_t = jac["of"]["lambda_res_nm_per_nm"][jac["d"].index("film_nm")]
    # nm of resonance per nm of geometry (docs/research/06_TEXTBOOK_AUDIT.md, lab experiment 08)
    assert 0.2 < lam_w < 1.5 and 0.5 < lam_t < 4.0
    # lambda_res Jacobian = (lambda0/n_g) * n_eff Jacobian
    for a, b in zip(jac["of"]["lambda_res_nm_per_nm"], jac["of"]["n_eff_per_nm"]):
        assert a == pytest.approx(d["lambda0_nm"] / d["n_g"] * b, rel=1e-9)


@pytest.mark.parametrize("xs", LIGHTMATTER_XSECS)
def test_rib_radiation_loss_and_pml_convergence(xs):
    d, _, _ = _load_artefact(f"modes_{xs}")
    rl = d["alpha_rad"]
    assert d["alpha_rad_db_per_cm"] >= 0.0
    assert rl["alpha_rad_rel_spread"] is None or rl["alpha_rad_rel_spread"] < 0.1


@pytest.mark.parametrize("xs", XSECS_MODES)
def test_mode_families_reported(xs):
    d, _, _ = _load_artefact(f"modes_{xs}")
    for fam in ("TM0", "TE1"):
        b = d["mode_families"][fam]
        assert "guided_straight" in b and "guided_bent" in b


def test_bend_study_settles_formulation():
    d, side, path = _load_artefact("modes_study_bend")
    assert side["sha256"] == common.io_sha256_file(path)
    v = d["verdict"]
    assert v["exact_transform_max_abs_error_vs_bessel"] < 1e-6
    assert v["isotropic_map_max_abs_error_vs_bessel"] > 1e-3
    rows = d["strip_bend_shift"] + d.get("rib_bend_shift", [])
    assert sum("tidy3d_shift" in r for r in rows) >= 2
    for r in rows:
        if "tidy3d_shift" in r:
            assert r["exact_shift"] == pytest.approx(r["tidy3d_shift"], rel=0.1, abs=3e-5)
            assert r["isotropic_shift"] > 1.5 * r["tidy3d_shift"]
    # the PML radiation loss matches the exact complex-frequency (Hankel) solution of a 2-D ring
    assert v["pml_vs_hankel_max_rel_err_q"] < 0.005


def test_meep_rows_match_the_entire_ring():
    """Only FDTD rows for the same cross-section, radius, mode number and materials can check the FEM resonance."""
    from mrm.params.extraction.mode_study.bend_checks import validation_matching_ring_rows

    case = {"R": 3.0, "m": 36, "W": 0.4, "H": 0.2, "nsi": 3.5, "nox": 1.45}
    same = {"params": case}
    rows = [same, {"params": {}}, {"params": {**case, "H": None}}]
    rows.extend({"params": {**case, key: value * 1.03}} for key, value in case.items())
    assert validation_matching_ring_rows(rows, 3.0, 36, 3.5, 1.45) == [same]


def test_bend_study_meep_and_scaling():
    """Cylindrical Meep (stored runs, Richardson) lands on the exact-transform prediction, not on the isotropic one,
    and the isotropic map's excess bend shift scales as 1/R^2."""
    d, side, _ = _load_artefact("modes_study_bend")
    m = d["meep_cylindrical"]
    mv = m["verdict"]
    assert mv["exact_inside_extrapolation_range"] and not mv["isotropic_inside_extrapolation_range"]
    assert abs(mv["distance_to_isotropic_nm"]) > 5 * mv["extrapolation_uncertainty_nm"]
    assert 0.8 < mv["observed_order"] < 1.2                              # first order, as expected for Meep here
    lam_avg = m["series"]["averaging"]["lam_um"]
    assert all(a < b for a, b in zip(lam_avg, lam_avg[1:]))             # monotone with averaging (finest first)
    # the recorded FEM predictions agree with the 1/R^2-scaled excess shift of the production artefact
    assert abs(m["fem_pred_difference_consistency"]["rel_diff_vs_recorded"]) < 0.05
    sc = d["bend_shift_scaling"]
    assert sc["ratio"] == pytest.approx(sc["ratio_if_1_over_r2"], rel=0.01)
    assert 3.0 < sc["isotropic_over_exact_shift_7p5"] < 4.5
    # every input of an assembled study is named with its sha256
    if d.get("assembled_from_existing_results"):
        for name, src in side["inputs"]["sources"].items():
            assert len(src["sha256"]) == 64, name
        for x in ("strip400x200", "rib160", "rib200"):
            assert side["inputs"]["sources"][f"modes_{x}"]["sha256"] == common.io_sha256_file(DATA / f"modes_{x}.json")


def test_bend_study_meep_order_sensitivity():
    """The verdict's +-0.23 nm omits the order uncertainty. Free-order fits of every consecutive triple give the
    wider range (recomputed here); the exact prediction stays inside it and needs an order inside the observed
    range, the isotropic one needs an order outside it."""
    from mrm.params.extraction import modes
    d, side, _ = _load_artefact("modes_study_bend")
    m = d["meep_cylindrical"]
    rec = side["validation"]["meep_order_sensitivity"]
    again = modes.validation_meep_order_sensitivity(m["series"]["averaging"], m["fem_pred_lambda_um"])
    assert json.loads(json.dumps(again)) == rec
    assert rec["half_range_nm"] > m["verdict"]["extrapolation_uncertainty_nm"]
    assert rec["inside_f0_range"]["exact"] and not rec["inside_f0_range"]["isotropic"]
    assert rec["order_needed_inside_observed_range"]["exact"]
    assert not rec["order_needed_inside_observed_range"]["isotropic"]


def test_decea_replication_reported():
    d, _, _ = _load_artefact("modes_decea2019")
    rep = d["replication"]
    assert rep["printed"]["n_g"] == 2.73 and rep["printed"]["gamma_ring"] == 0.6515
    assert set(rep["thickness_sweep"]) >= {"80.0", "100.0", "120.0"}


# ------------------------------------------------------------------------------------------------------------- coupling

@pytest.mark.parametrize("xs", XSECS_COUPLING)
def test_coupling_artefact(xs):
    d, side, path = _load_artefact(f"coupling_{xs}")
    assert d["schema"] == side["schema"] == "coupling/1"
    assert side["sha256"] == common.io_sha256_file(path)
    m, _, _ = _load_artefact(f"modes_{xs}")
    assert d["r_ref_um"] == pytest.approx(m["r_ref_um"], rel=1e-12)
    for cp in ("through", "drop"):
        for k in ("gap_nm", "kappa2_per_pass", "dln_kappa2_dlambda_per_nm", "dln_kappa2_dgap_per_nm",
                  "coupler_phase_rad"):
            assert k in d[cp], (cp, k)
        assert d[cp]["dln_kappa2_dgap_per_nm"] < 0
        assert d[cp]["dln_kappa2_dlambda_per_nm"] > 0
        assert abs(d[cp]["power_out_over_in"] - 1.0) < 0.01


@pytest.mark.parametrize("xs", XSECS_COUPLING)
def test_coupling_table_monotone(xs):
    d, _, _ = _load_artefact(f"coupling_{xs}")
    tab = d["kappa2_table"]
    k2 = np.array(tab["kappa2"])
    assert k2.shape == (len(tab["lambda_nm"]), len(tab["gap_nm"]))
    assert np.all(k2 > 0) and np.all(k2 < 1)
    assert np.all(np.diff(k2, axis=1) < 0)          # weaker with gap
    assert np.all(np.diff(k2, axis=0) > 0)          # stronger at longer wavelength


@pytest.mark.parametrize("xs", XSECS_COUPLING)
def test_coupling_design_consistent(xs):
    from mrm.params.extraction.coupling import physics_power_coupling_for_q
    d, _, _ = _load_artefact(f"coupling_{xs}")
    des = d["design"]
    lam = d["lambda0_nm"] * 1e-3
    fsr = d["fsr_design_thz"] * 1e12
    crit = des["critical"]
    assert crit["kappa2"] == pytest.approx(physics_power_coupling_for_q(crit["q_e"], lam, fsr), rel=1e-12)
    assert d["through"]["kappa2_per_pass"] == pytest.approx(crit["kappa2"], rel=0.02)
    # mirror (same Q_L and notch depth): the over-coupled branch needs a smaller gap than the under-coupled one
    assert des["over"]["nominal"]["gap_nm"] < des["under"]["nominal"]["gap_nm"]
    assert des["over"]["nominal"]["kappa2"] > des["under"]["nominal"]["kappa2"]
    assert _q_loaded_ok(des["critical"]["q_loaded"])
    # drop prior: higher kappa_d/kappa -> smaller gap; drop weaker than through
    dr = des["drop"]
    assert dr["high"]["gap_nm"] < dr["nominal"]["gap_nm"] < dr["low"]["gap_nm"]
    assert d["drop"]["kappa2_per_pass"] < d["through"]["kappa2_per_pass"]


@pytest.mark.parametrize("xs", XSECS_COUPLING)
def test_coupling_jacobian_names(xs):
    from mrm.params.realize import JACOBIAN_TARGETS, _JACOBIAN_INPUT_DIMS
    d, _, _ = _load_artefact(f"coupling_{xs}")
    jac = d["jacobian"]
    assert all(n in _JACOBIAN_INPUT_DIMS for n in jac["d"])
    for out, coeffs in jac["of"].items():
        assert out in JACOBIAN_TARGETS
        assert len(coeffs) == len(jac["d"])
    i = jac["d"].index("gap_through_nm")
    assert jac["of"]["ln_kappa2_through_per_nm"][i] == pytest.approx(d["through"]["dln_kappa2_dgap_per_nm"])


def test_overlap_reports_the_grid_ring_power_at_z0():
    """The overlap solver's ring_self_power_z0_grid is the ring's own power integrated on the grid at the plane nearest
    z = 0. It is not None, and it is not the 1.0 that the P matrix assumes: a ring sample scaled to 0.81 of unit
    power gives about 0.81. No FEM solve: two Gaussian TE fields on the 2-D (y-uniform) coupler grid."""
    from mrm.params.extraction.coupler_fields import CouplerGeom, Sampled, physics_coupling_from_field_overlap
    lam_um, n_eff, radius_um, width_um, gap_um = 1.31, 2.5, 5.0, 0.4, 0.2
    beta = 2 * math.pi * n_eff / lam_um                                # 1/um
    nmat = {"si": 3.48, "clad": 1.44, "box": 1.44, "air": 1.0}
    geom = CouplerGeom(common.XSec("2d", width_nm=400.0, film_nm=220.0, slab_nm=0.0), radius_um, width_um, width_um,
                       nmat, (-0.11, 0.11), two_d=True)

    def gaussian_te(kind, u, power):
        """E_y Gaussian in u, H_1 = -n_eff E_y: power (per unit height) 1/2 n_eff int |E_y|^2 du = ``power``."""
        e_y = np.exp(-(u / 0.15) ** 2)
        e_y = e_y * math.sqrt(power / (0.5 * n_eff * np.sum(e_y ** 2) * (u[1] - u[0])))
        zero = np.zeros((1, len(u)), dtype=complex)
        e_y = e_y[None, :].astype(complex)
        eps = (geom.physics_bus_permittivity if kind == "bus" else geom.physics_ring_permittivity_local)(u[None, :], np.zeros((1, len(u))))
        return Sampled(kind, u, np.array([0.0]), (zero, e_y, zero), (-n_eff * e_y, zero, zero), beta,
                       radius_um if kind == "ring" else None, eps, complex(n_eff), power, 1.0)

    bus = gaussian_te("bus", np.arange(-2.0 + 0.005, 2.0, 0.01), 1.0)
    ring = gaussian_te("ring", np.arange(-0.7 + 0.0025, 2.4, 0.005), 0.81)
    out = physics_coupling_from_field_overlap(bus, ring, geom, gap_um, return_profile=True)
    near_z0 = min(out["profile"], key=lambda row: abs(row["z"]))
    assert out["ring_self_power_z0_grid"] == pytest.approx(near_z0["Prr"].real, rel=1e-12)
    assert out["ring_self_power_z0_grid"] == pytest.approx(0.81, rel=0.02)


# ------------------------------------------------------------------------------------------------- slow: solver re-runs

@pytest.mark.slow
def test_solver_reproduces_femwell_and_bessel():
    """The FEM with formulation='isotropic' equals femwell.compute_modes(radius=R); 'exact' matches the analytic
    2-D Bessel eigenvalue."""
    from skfem import Basis, ElementTriP0
    from femwell.maxwell.waveguide import compute_modes
    from mrm.params.extraction import modes
    xs = common.XSECS["strip400x200"]
    n = common.physics_material_indices(xs, 1.31, 298.15)
    dom = common.Domain(-1.5, 2.5, -1.0, 1.0)
    mesh = common.assembly_mesh(xs, dom, common.MeshSpec(scale=3.0))
    fem = common.FemProblem(mesh)
    mi = common.helper_pick_mode(fem.solver_modes(n, 1.31, radius_um=7.5, formulation="isotropic", num_modes=2), "TE0")
    b0 = Basis(mesh, ElementTriP0())
    eps = b0.zeros() + n["clad"] ** 2
    eps[b0.get_dofs(elements="box")] = n["box"] ** 2
    eps[b0.get_dofs(elements="core")] = n["si"] ** 2
    femwell_modes = compute_modes(b0, eps, wavelength=1.31, num_modes=2, order=2, radius=7.5)
    te = max([m for m in femwell_modes if m.te_fraction > 0.5], key=lambda m: m.n_eff.real)
    assert np.real(mi.n_eff) == pytest.approx(np.real(te.n_eff), abs=1e-10)
    bb = modes.validation_bessel_benchmark(modes.Settings.assembly_quick_settings())
    for r in bb["rows"]:
        if r["h_nm"] == 10.0:
            assert abs(r["err_exact"]) < 1e-6
            assert abs(r["err_isotropic"]) > 1e-3


@pytest.mark.slow
def test_modes_quick_rerun(tmp_path):
    r = subprocess.run([sys.executable, "-m", "mrm.params.extraction.modes", "--quick", "--study", "no", "--xsec",
                        "strip400x200", "--out", str(tmp_path)], capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads((tmp_path / "modes_strip400x200.json").read_text())
    chk = d["index_weight_check"]
    assert abs(chk["residual"]) < 1e-4
    assert common.C0 / (d["n_g"] * 2 * math.pi * d["r_ref_um"] * 1e-6) == pytest.approx(1.8e12, rel=2e-4)
    committed = DATA / "modes_strip400x200.json"
    if committed.exists():
        c = json.loads(committed.read_text())
        assert d["n_g"] == pytest.approx(c["n_g"], abs=2e-3)          # coarse mesh vs production
        assert d["r_ref_um"] == pytest.approx(c["r_ref_um"], rel=1e-3)


@pytest.mark.slow
def test_coupling_quick_rerun(tmp_path):
    r = subprocess.run([sys.executable, "-m", "mrm.params.extraction.coupling", "--quick", "--xsec", "rib160", "--out",
                        str(tmp_path)], capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads((tmp_path / "coupling_rib160.json").read_text())
    k2 = d["kappa2_vs_gap_lambda0"]["kappa2"]
    assert all(a > b for a, b in zip(k2, k2[1:]))
    assert all(abs(p - 1) < 0.01 for p in d["kappa2_vs_gap_lambda0"]["power_out_over_in"])
