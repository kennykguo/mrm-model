# Attach validation and scaling results to the saved response models.
from __future__ import annotations

import datetime
import json
import pathlib

from mrm.params.extraction.heat_study.artifacts import (
    _helper_jsonable, io_artefact_paths, physics_dlambda_dt_hypotheses, physics_rom_dc_scale, io_update_sidecar,
)
from mrm.params.extraction.heat_study.bank_check import packing_superposition_record
from mrm.params.extraction.heat_study.convergence import validation_conservative_mesh_bound
from mrm.params.extraction.heat_study.device import FAMILIES, FILMS
from mrm.params.extraction.heat_study.extraction import TAUS_NOTE
from mrm.params.extraction.heat_study.imec import io_write_val8_sidecar
from mrm.params.extraction.heat_study.settings import RunOptions
from mrm.params.extraction.heat_study.uncertainty import packing_assumption_ranges


# propagate stage (no solver)
# rom_dc_scale per dlambda/dT hypothesis for every lightmatter_2025_consistency variant - (FSR/P_FSR) / (Z * dlambda/dT).
# lightmatter_2025 - the stored lightmatter_2025_consistency record.
# hyp - the hypotheses of `physics_dlambda_dt_hypotheses`.
def physics_lightmatter_2025_rom_dc_scales(
    lightmatter_2025: dict,  # lightmatter_2025 = lightmatter_2025 record (mixed units) - stored lightmatter_2025_consistency record with efficiency_nm_per_mw and variants - type dict
    hyp: dict,  # hyp = hypotheses (pm/K) - dlambda/dT records with pm_per_k, keyed by name - type dict
) -> (
    list  # return = scales (1) - rom_dc_scale by hypothesis name for each variant - type list of dicts
):
    eff = float(lightmatter_2025["efficiency_nm_per_mw"])
    # rom_dc_scale = efficiency / (dlambda/dT) / Z, with nm/mW converted to pm/mW and Z in K/mW.
    return [{h: eff * 1e3 / hv["pm_per_k"] / v["z_heater_ring_k_per_mw"] for h, hv in hyp.items()}
            for v in lightmatter_2025["variants"]]


# select stored analytic-check records with relative disagreement above rel.
# also give |H_analytic| relative to the self response.
# use self DC when present, otherwise the largest sampled self response, as in the Robin check.
# this separates large relative error on a tiny response from a large absolute discrepancy.
# fem_mesh_change is absent for one-level runs.
def validation_analytic_disagreements(
    ca: dict,  # ca = analytic check (mixed units) - stored crosscheck_analytic record with per-case results - type dict
    rel: float = 0.01,  # rel = threshold (1) - relative disagreement above which a record is listed - type float scalar
) -> (
    dict  # return = disagreements (mixed units) - listed records, their count, largest error of the self DC and a note - type dict
):
    out = []
    # scan every analytic case.
    for case, r in ca["results"].items():
        recs = r.get("records", [])
        # the self DC response, or the largest sampled self response when DC is absent.
        self_dc = next((abs(complex(*x["analytic_k_per_w"])) for x in recs if x["pair"] == "self" and x["f_hz"] == 0.0),
                       None) or max(abs(complex(*x["analytic_k_per_w"])) for x in recs if x["pair"] == "self")
        # keep the records above the relative threshold.
        for x in recs:
            if abs(x["rel_err"]) > rel:
                # list the response relative to the self DC beside the relative error.
                out.append({"case": case, "pair": x["pair"], "f_hz": x["f_hz"], "rel_err": x["rel_err"],
                            "response_of_self_dc": abs(complex(*x["analytic_k_per_w"])) / self_dc,
                            "err_of_self_dc": x["rel_err_of_self_dc"], "fem_mesh_change": x.get("fem_mesh_change")})
    big = [x for x in out if x["response_of_self_dc"] >= 1e-5]
    # the largest absolute error as a fraction of the self DC.
    emax = max((abs(x["err_of_self_dc"]) for x in out), default=0.0)
    mesh_note = "each available mesh change is listed beside the corresponding disagreement"
    # Describe a mesh change as far smaller only if every listed comparison above the response floor is at least tenfold apart.
    if big and all(x["fem_mesh_change"] is not None and
                   abs(x["fem_mesh_change"]) <= 0.1 * abs(x["rel_err"]) for x in big):
        mesh_note = "the FEM mesh change there is listed and is far smaller than the disagreement"
    # A one-level run has no refinement measurement from which to judge the size of its mesh error.
    elif big and all(x["fem_mesh_change"] is None for x in big):
        mesh_note = "no mesh change was measured at these points"
    return {"threshold_rel": rel, "n": len(out), "records": out, "max_err_of_self_dc": emax,
            "note": f"every point listed has an absolute error <= {emax:.3g} of the self DC; points whose response is "
                    f">= 1e-5 of the self DC: {sorted({(x['pair'], x['f_hz']) for x in big})} (cause, Hankel "
                    f"quadrature or FEM, not separated; {mesh_note})"}


# Bookkeeping derived from numbers that a sidecar already holds (no solver. used by --stage propagate).
# fill mesh.convergence.conservative_bound, inputs.assumption_ranges, and rom.taus_note.
# record analytic mismatches in stages.crosscheck_analytic.disagreements_above_1pct.
# recompute lightmatter_2025_consistency rom_dc_scale for each current dlambda/dT hypothesis.
# use the same hypothesis set as physics_rom_dc_scale.
# Changes `d` in place and returns it.
def packing_derived_sidecar_fields(
    d: dict,  # d = sidecar (mixed units) - parsed sidecar to update in place - type dict
    family: str,  # family = heater family (1) - heater-family hypothesis of the sidecar - type str
    film_nm: float,  # film_nm = t_film (nm) - Si film thickness of the sidecar - type float scalar
) -> (
    dict  # return = sidecar (mixed units) - the same dict with the derived fields filled - type dict
):
    conv = (d.get("mesh") or {}).get("convergence")
    # the conservative bound needs Richardson estimates from at least three levels.
    if conv and conv.get("richardson") and len(conv.get("levels", [])) >= 3:
        conv["conservative_bound"] = validation_conservative_mesh_bound(conv)
    d.setdefault("inputs", {})["assumption_ranges"] = packing_assumption_ranges(family, film_nm)
    # only a sidecar with a ROM record carries the taus note.
    if "rom" in d:
        d["rom"]["taus_note"] = TAUS_NOTE
    ca = (d.get("stages") or {}).get("crosscheck_analytic") or {}
    # list analytic disagreements when the analytic stage has results.
    if ca.get("results"):
        ca["disagreements_above_1pct"] = validation_analytic_disagreements(ca)
    lightmatter_2025 = ((d.get("stages") or {}).get("uncertainty") or {}).get("lightmatter_2025_consistency")
    # re-evaluate the lightmatter_2025 scales when the uncertainty stage stored its variants.
    if lightmatter_2025 and lightmatter_2025.get("variants"):
        hyp = physics_dlambda_dt_hypotheses(film_nm)
        # attach each variant's scales by hypothesis.
        for v, sc in zip(lightmatter_2025["variants"], physics_lightmatter_2025_rom_dc_scales(lightmatter_2025, hyp)):
            v["rom_dc_scale_by_hypothesis"] = sc
        lightmatter_2025["dlambda_dt_hypotheses"] = hyp
        lightmatter_2025["hypotheses_note"] = ("rom_dc_scale_by_hypothesis re-evaluated by --stage propagate from the stored "
                                  "z_heater_ring_k_per_mw with the hypotheses above (the same set as rom_dc_scale)")
    return d


# refresh sidecar diagnostics from stored numbers without running a solver.
# rewrite the VAL-8 sidecar, refresh rom_dc_scale with available optical-mode artefacts, and add packing_derived_sidecar_fields bookkeeping.
# copy the default family's analytic and 3-D bank records into the other sidecars.
# the default reference is inring_noundercut with a 160 nm film.
def io_stage_propagate(
    fams: list,  # fams = families (1) - heater-family names from the command line, unused because every family is refreshed - type list of str
    films: list,  # films = t_film (nm) - film thicknesses from the command line, unused because every film is refreshed - type list of int
    opts: RunOptions,  # opts = settings (mixed units) - study settings, unused by this stage - type RunOptions
    out: pathlib.Path,  # out = directory (1) - artefact directory - type pathlib.Path
) -> (
    dict  # return = result (mixed units) - number of propagated sidecars and the superposition record - type dict
):
    # the VAL-8 sidecar lives beside the artefacts.
    v8 = pathlib.Path(out) / "thermal_val8_imec.json"
    # rewrite it only when it exists.
    if v8.exists():
        io_write_val8_sidecar(v8)
    # refresh the rom_dc_scale diagnostic with whatever modes artefacts exist now (H_solver from modes_rib<film>)
    for fam in FAMILIES:
        # visit every film of this family.
        for film in FILMS:
            _, js = io_artefact_paths(fam, film, out)
            # only existing sidecars are refreshed.
            if js.exists():
                d = json.loads(js.read_text())
                # Z in K/W from the stored K/mW summary value.
                z = d["summary"]["z_heater_ring_k_per_mw"] * 1e3
                io_update_sidecar(fam, film, "top", {"rom_dc_scale": physics_rom_dc_scale(z, film)}, out)
                # reread the updated sidecar and add the derived bookkeeping.
                d = json.loads(js.read_text())
                packing_derived_sidecar_fields(d, fam, film)
                d["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                js.write_text(json.dumps(_helper_jsonable(d), indent=1))
    _, js0 = io_artefact_paths("inring_noundercut", 160, out)
    # without the default reference sidecar there is nothing to copy.
    if not js0.exists():
        return {"propagated": 0}
    d0 = json.loads(js0.read_text())
    st0 = d0.get("stages", {})
    sup = None
    # rebuild the superposition record from a stored 3-D bank result when present.
    if "max_step_err_frac_all" in (st0.get("crosscheck_3d", {}).get("bank") or {}):
        sup = packing_superposition_record(st0["crosscheck_3d"])
        io_update_sidecar("inring_noundercut", 160, "validation", sup, out)
    elif d0.get("validation", {}).get("superposition_rel_err") is not None:
        # otherwise copy the superposition keys already stored in the reference validation.
        sup = {k: d0["validation"][k] for k in ("superposition_rel_err", "superposition_note", "superposition_target",
                                                "superposition_pass") if k in d0["validation"]}
    n = 0
    # copy the reference records into every other family and film.
    for fam in FAMILIES:
        for film in FILMS:
            # the reference sidecar already holds its own records.
            if (fam, film) == ("inring_noundercut", 160):
                continue
            if "crosscheck_analytic" in st0:      # a machinery check (family independent) - a reference + key numbers
                ca = st0["crosscheck_analytic"]
                n += io_update_sidecar(fam, film, "crosscheck_analytic", {
                    "see": "thermal_rom_inring_noundercut_160.json", "method": ca.get("method"),
                    "max_err_of_self_dc": {c: r.get("max_err_of_self_dc") for c, r in ca.get("results", {}).items()},
                    "note": "FEM machinery vs the exact layered solution, run once on the default stack"}, out)
            # the 3-D bank ran on the default family only, so the others point to it.
            if "crosscheck_3d" in st0:
                io_update_sidecar(fam, film, "crosscheck_3d", {"see": "thermal_rom_inring_noundercut_160.json",
                                                             "note": "3-D bank run on the default family only"}, out)
            # copy the superposition record when one was found.
            if sup is not None:
                io_update_sidecar(fam, film, "validation", sup, out)
    return {"propagated": n, "superposition": sup}
