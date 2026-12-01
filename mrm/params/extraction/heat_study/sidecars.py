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
from mrm.params.extraction.heat_study.uncertainty import packing_assumption_ranges


# propagate stage (no solver)
# rom_dc_scale per dlambda/dT hypothesis for every g25_consistency variant - (FSR/P_FSR) / (Z * dlambda/dT).
# g25 - the stored g25_consistency record.
# hyp - the hypotheses of `physics_dlambda_dt_hypotheses`.
def physics_g25_rom_dc_scales(
    g25: dict,
    hyp: dict,
) -> list:
    eff = float(g25["efficiency_nm_per_mw"])
    return [{h: eff * 1e3 / hv["pm_per_k"] / v["z_heater_ring_k_per_mw"] for h, hv in hyp.items()}
            for v in g25["variants"]]


# select stored analytic-check records with relative disagreement above rel.
# also give |H_analytic| relative to the self response.
# use self DC when present, otherwise the largest sampled self response, as in the Robin check.
# this separates large relative error on a tiny response from a large absolute discrepancy.
# fem_mesh_change is absent for one-level runs.
def validation_analytic_disagreements(
    ca: dict,
    rel: float = 0.01,
) -> dict:
    out = []
    for case, r in ca["results"].items():
        recs = r.get("records", [])
        self_dc = next((abs(complex(*x["analytic_k_per_w"])) for x in recs if x["pair"] == "self" and x["f_hz"] == 0.0),
                       None) or max(abs(complex(*x["analytic_k_per_w"])) for x in recs if x["pair"] == "self")
        for x in recs:
            if abs(x["rel_err"]) > rel:
                out.append({"case": case, "pair": x["pair"], "f_hz": x["f_hz"], "rel_err": x["rel_err"],
                            "response_of_self_dc": abs(complex(*x["analytic_k_per_w"])) / self_dc,
                            "err_of_self_dc": x["rel_err_of_self_dc"], "fem_mesh_change": x.get("fem_mesh_change")})
    big = [x for x in out if x["response_of_self_dc"] >= 1e-5]
    emax = max((abs(x["err_of_self_dc"]) for x in out), default=0.0)
    return {"threshold_rel": rel, "n": len(out), "records": out, "max_err_of_self_dc": emax,
            "note": f"every point listed has an absolute error <= {emax:.3g} of the self DC; points whose response is "
                    f">= 1e-5 of the self DC: {sorted({(x['pair'], x['f_hz']) for x in big})} (cause, Hankel "
                    "quadrature or FEM, not separated; the FEM mesh change there is listed and is far smaller than "
                    "the disagreement)"}


# Bookkeeping derived from numbers that a sidecar already holds (no solver. used by --stage propagate).
# fill mesh.convergence.conservative_bound, inputs.assumption_ranges, and rom.taus_note.
# record analytic mismatches in stages.crosscheck_analytic.disagreements_above_1pct.
# recompute g25_consistency rom_dc_scale for each current dlambda/dT hypothesis.
# use the same hypothesis set as physics_rom_dc_scale.
# Changes `d` in place and returns it.
def packing_derived_sidecar_fields(
    d: dict,
    family: str,
    film_nm: float,
) -> dict:
    conv = (d.get("mesh") or {}).get("convergence")
    if conv and conv.get("richardson") and len(conv.get("levels", [])) >= 3:
        conv["conservative_bound"] = validation_conservative_mesh_bound(conv)
    d.setdefault("inputs", {})["assumption_ranges"] = packing_assumption_ranges(family, film_nm)
    if "rom" in d:
        d["rom"]["taus_note"] = TAUS_NOTE
    ca = (d.get("stages") or {}).get("crosscheck_analytic") or {}
    if ca.get("results"):
        ca["disagreements_above_1pct"] = validation_analytic_disagreements(ca)
    g25 = ((d.get("stages") or {}).get("uncertainty") or {}).get("g25_consistency")
    if g25 and g25.get("variants"):
        hyp = physics_dlambda_dt_hypotheses(film_nm)
        for v, sc in zip(g25["variants"], physics_g25_rom_dc_scales(g25, hyp)):
            v["rom_dc_scale_by_hypothesis"] = sc
        g25["dlambda_dt_hypotheses"] = hyp
        g25["hypotheses_note"] = ("rom_dc_scale_by_hypothesis re-evaluated by --stage propagate from the stored "
                                  "z_heater_ring_k_per_mw with the hypotheses above (the same set as rom_dc_scale)")
    return d


# refresh sidecar diagnostics from stored numbers without running a solver.
# rewrite the VAL-8 sidecar, refresh rom_dc_scale with available optical-mode artefacts, and add packing_derived_sidecar_fields bookkeeping.
# copy the default family's analytic and 3-D bank records into the other sidecars.
# the default reference is inring_noundercut with a 160 nm film.
def io_stage_propagate(
    fams,
    films,
    opts,
    out,
) -> dict:
    v8 = pathlib.Path(out) / "thermal_val8_imec.json"
    if v8.exists():
        io_write_val8_sidecar(v8)
    # refresh the rom_dc_scale diagnostic with whatever modes artefacts exist now (H_solver from modes_rib<film>)
    for fam in FAMILIES:
        for film in FILMS:
            _, js = io_artefact_paths(fam, film, out)
            if js.exists():
                d = json.loads(js.read_text())
                z = d["summary"]["z_heater_ring_k_per_mw"] * 1e3
                io_update_sidecar(fam, film, "top", {"rom_dc_scale": physics_rom_dc_scale(z, film)}, out)
                d = json.loads(js.read_text())
                packing_derived_sidecar_fields(d, fam, film)
                d["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                js.write_text(json.dumps(_helper_jsonable(d), indent=1))
    _, js0 = io_artefact_paths("inring_noundercut", 160, out)
    if not js0.exists():
        return {"propagated": 0}
    d0 = json.loads(js0.read_text())
    st0 = d0.get("stages", {})
    sup = None
    if "max_step_err_frac_all" in (st0.get("crosscheck_3d", {}).get("bank") or {}):
        sup = packing_superposition_record(st0["crosscheck_3d"])
        io_update_sidecar("inring_noundercut", 160, "validation", sup, out)
    elif d0.get("validation", {}).get("superposition_rel_err") is not None:
        sup = {k: d0["validation"][k] for k in ("superposition_rel_err", "superposition_note", "superposition_target",
                                                "superposition_pass") if k in d0["validation"]}
    n = 0
    for fam in FAMILIES:
        for film in FILMS:
            if (fam, film) == ("inring_noundercut", 160):
                continue
            if "crosscheck_analytic" in st0:      # a machinery check (family independent) - a reference + key numbers
                ca = st0["crosscheck_analytic"]
                n += io_update_sidecar(fam, film, "crosscheck_analytic", {
                    "see": "thermal_rom_inring_noundercut_160.json", "method": ca.get("method"),
                    "max_err_of_self_dc": {c: r.get("max_err_of_self_dc") for c, r in ca.get("results", {}).items()},
                    "note": "FEM machinery vs the exact layered solution, run once on the default stack"}, out)
            if "crosscheck_3d" in st0:
                io_update_sidecar(fam, film, "crosscheck_3d", {"see": "thermal_rom_inring_noundercut_160.json",
                                                             "note": "3-D bank run on the default family only"}, out)
            if sup is not None:
                io_update_sidecar(fam, film, "validation", sup, out)
    return {"propagated": n, "superposition": sup}
