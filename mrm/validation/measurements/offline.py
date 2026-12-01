# Compare saved optical-mode and thermal-solver results with published targets.
from __future__ import annotations

import json
from collections.abc import Mapping
from mrm.validation import targets_io

from mrm.validation.measurements.inputs import ReplicaResult, _assembly_blocked_result, _helper_replica_args, _helper_target_unit


# Replicas - third-party pipeline replications (read the extraction artefacts)
# the extraction artefact `mrm/data/extracted/<name>` as a dict, or None while it is not extracted.
def _io_load_artefact(name: str) -> dict | None:
    p = targets_io.PACKAGE_DIR / "data" / "extracted" / name
    if not p.exists():
        return None
    return json.loads(p.read_text())


# VAL-7a/b - read the mode solve for the de Cea et al. 2019 cross-section.
# read modes_decea2019.json from mrm.params.extraction.modes with xsec decea2019.
# output='n_g' returns group
# index at the 10 um outer radius used for the published FSR.
# output='confinement_poynting_si' returns
# the Si energy fraction for VAL-7b.
# the Robinson index sensitivity dn_eff/dn_Si is a variant because the extraction interprets the paper's Gamma that way.
# return a blocked result if the extraction is absent.
def physics_mode_solve_published_geometry(
    plant=None,
    target=None,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)
    unit = _helper_target_unit(target, "1")
    d = _io_load_artefact("modes_decea2019.json")
    if d is None or "replication" not in d:
        return _assembly_blocked_result("mode_solve_published_geometry", target, unit,
                        "modes_decea2019.json (mrm.params.extraction.modes --xsec decea2019) is not extracted yet",
                        paper=a.get("paper"))
    mn = d["replication"]["model_nominal"]
    output = a.get("output", "n_g")
    if output == "n_g":
        val, var = mn["n_g_outer"], {"n_g_centreline": mn["n_g_centreline"]}
    else:
        val, var = mn["energy_fraction_si"], {"gamma_robinson_dn_eff_dn_si": mn["gamma_robinson"]}
    out = ReplicaResult("mode_solve_published_geometry", float(val), unit, target_id=getattr(target, "id", None),
                        variants={k: float(v) for k, v in var.items()},
                        detail={"thickness_sweep": d["replication"].get("thickness_sweep")})
    out.conditions = {"artefact": "modes_decea2019.json", "paper": "DEC19", "output": output}
    if output != "n_g":
        out.notes.append("VAL-7b definition conflict: the frozen target asks for an energy/power fraction; the "
                         "extraction reads de Cea's Gamma as Robinson's dn_eff/dn_Si (variant)")
    return out


# VAL-7c - read the self-heating time constant of the de Cea 2019 device in us.
# thermal_val7_decea.json supplies tau_us for absorption in the waveguide core.
# return a blocked result while that extraction is absent.
# the thermal_fem pipeline currently defines only the imec VAL-8 stack.
def physics_self_heating_time_constant(
    plant=None,
    target=None,
    **kw,
) -> ReplicaResult:
    unit = _helper_target_unit(target, "us")
    d = _io_load_artefact("thermal_val7_decea.json")
    if d is None:
        return _assembly_blocked_result("self_heating_time_constant", target, unit,
                        "no de Cea thermal stack in mrm/params/extraction/thermal_fem.py and no thermal_val7_decea.json",
                        paper="DEC19")
    out = ReplicaResult("self_heating_time_constant", float(d["tau_us"]), unit, target_id=getattr(target, "id", None))
    out.conditions = {"artefact": "thermal_val7_decea.json"}
    return out


_VAL8_TARGET_IDS = {("heater_resistor", None): "VAL-8a", ("ring_mode_weighted", None): "VAL-8b",
              (None, "none"): "VAL-8c", (None, "full"): "VAL-8d"}


# VAL-8a-e - read thermal-step predictions for the published imec stack.
# read comparison[target id].predicted from thermal_val8_imec.json, produced by python -m mrm.params.extraction.thermal_fem --stage val8.
# Without a target, output, observer and undercut
# select the entry through _VAL8_TARGET_IDS.
# return a blocked result when an entry is absent.
def physics_thermal_step_published_stack(
    plant=None,
    target=None,
    **kw,
) -> ReplicaResult:
    a = _helper_replica_args(target, kw)
    tid = getattr(target, "id", None)
    unit = _helper_target_unit(target, "us")
    d = _io_load_artefact("thermal_val8_imec.json")
    if d is None:
        return _assembly_blocked_result("thermal_step_published_stack", target, unit,
                        "thermal_val8_imec.json (python -m mrm.params.extraction.thermal_fem --stage val8) is not "
                        "extracted yet", paper=a.get("paper"))
    if tid is None:
        out_ = a.get("output")
        if out_ == "foster_poles":
            tid = "VAL-8e"
        elif out_ == "dc_efficiency_pm_per_mw":
            tid = _VAL8_TARGET_IDS[(None, a.get("undercut", "none"))]
        else:
            tid = _VAL8_TARGET_IDS[(a.get("observer", "ring_mode_weighted"), None)]
    comp = (d.get("comparison") or {}).get(tid)
    if comp is None:
        return _assembly_blocked_result("thermal_step_published_stack", target, unit, f"thermal_val8_imec.json has no {tid} entry")
    pred = comp["predicted"]
    if tid == "VAL-8e" and isinstance(pred, Mapping) and "tau_us" in pred:
        taus = list(pred["tau_us"])
        shares = next((pred[k] for k in ("share_frac", "share", "shares") if pred.get(k) is not None), None)
        if shares is None or len(taus) != 2 or len(shares) != 2:
            return _assembly_blocked_result("thermal_step_published_stack", target, unit,
                            f"thermal_val8_imec.json VAL-8e predicted has no two-pole tau_us/share pair: {pred!r}")
        pred = {"tau1_us": float(taus[0]), "tau2_us": float(taus[1]), "share1_frac": float(shares[0]),
                "share2_frac": float(shares[1])}
    out = ReplicaResult("thermal_step_published_stack", pred, unit, target_id=tid,
                        detail={"artefact_comparison": comp})
    out.conditions = {"artefact": "thermal_val8_imec.json", "materials": d.get("nominal", {}).get("materials")}
    return out
