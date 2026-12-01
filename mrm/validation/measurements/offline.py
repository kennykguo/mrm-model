# Compare saved optical-mode and thermal-solver results with published targets.
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any
from mrm.validation import targets_io

from mrm.validation.measurements.inputs import ReplicaResult, _assembly_blocked_result, _helper_replica_args, _helper_target_unit


# Replicas - third-party pipeline replications (read the extraction artefacts)
# the extraction artefact `mrm/data/extracted/<name>` as a dict, or None while it is not extracted.
def _io_load_artefact(
    name: str,  # name = file (1) - file name of the extraction artefact under mrm/data/extracted - type str scalar
) -> dict | None:  # return = artefact (artefact units) - parsed JSON contents, or None while it is not extracted - type dict | None
    # p is the artefact path under the package data directory.
    p = targets_io.PACKAGE_DIR / "data" / "extracted" / name
    # an artefact that is not extracted yet is reported as absent.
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
    plant: Any = None,  # plant = device (mixed units) - preset, Config or realized bank, unused because the value comes from an extraction artefact - type Any
    target: targets_io.Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = prediction (1) - group index or Si energy fraction with its variant, or a blocked result - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    unit = _helper_target_unit(target, "1")
    # d is the parsed extraction artefact, or None while it is absent.
    d = _io_load_artefact("modes_decea2019.json")
    # return a blocked result if the extraction is absent.
    if d is None or "replication" not in d:
        return _assembly_blocked_result("mode_solve_published_geometry", target, unit,
                        "modes_decea2019.json (mrm.params.extraction.modes --xsec decea2019) is not extracted yet",
                        paper=a.get("paper"))
    mn = d["replication"]["model_nominal"]
    output = a.get("output", "n_g")
    # output='n_g' returns the group index at the outer radius, with the centreline index as a variant.
    if output == "n_g":
        val, var = mn["n_g_outer"], {"n_g_centreline": mn["n_g_centreline"]}
    else:
        # other outputs return the Si energy fraction, with the Robinson dn_eff/dn_Si reading as a variant.
        val, var = mn["energy_fraction_si"], {"gamma_robinson_dn_eff_dn_si": mn["gamma_robinson"]}
    out = ReplicaResult("mode_solve_published_geometry", float(val), unit, target_id=getattr(target, "id", None),
                        variants={k: float(v) for k, v in var.items()},
                        detail={"thickness_sweep": d["replication"].get("thickness_sweep")})
    out.conditions = {"artefact": "modes_decea2019.json", "paper": "DEC19", "output": output}
    # the VAL-7b target and the extraction read Gamma differently, so the result records the conflict.
    if output != "n_g":
        out.notes.append("VAL-7b definition conflict: the frozen target asks for an energy/power fraction; the "
                         "extraction reads de Cea's Gamma as Robinson's dn_eff/dn_Si (variant)")
    return out


# VAL-7c - read the self-heating time constant of the de Cea 2019 device in us.
# thermal_val7_decea.json supplies tau_us for absorption in the waveguide core.
# return a blocked result while that extraction is absent.
# the thermal_fem pipeline currently defines only the imec VAL-8 stack.
def physics_self_heating_time_constant(
    plant: Any = None,  # plant = device (mixed units) - preset, Config or realized bank, unused because the value comes from an extraction artefact - type Any
    target: targets_io.Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = prediction (us) - self-heating time constant, or a blocked result - type ReplicaResult
    unit = _helper_target_unit(target, "us")
    # d is the parsed extraction artefact, or None while it is absent.
    d = _io_load_artefact("thermal_val7_decea.json")
    # return a blocked result while that extraction is absent.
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
    plant: Any = None,  # plant = device (mixed units) - preset, Config or realized bank, unused because the value comes from an extraction artefact - type Any
    target: targets_io.Target | None = None,  # target = measurement (target units) - registered protocol, measurement conditions and published tolerance, or None - type Target | None
    **kw: Any,  # kw = conditions (protocol units) - explicit conditions passed to the named measurement - type Any
) -> ReplicaResult:  # return = prediction (target units) - predicted thermal-step entry of the selected target, or a blocked result - type ReplicaResult
    # a is the target's replica arguments merged with the caller's keywords.
    a = _helper_replica_args(target, kw)
    tid = getattr(target, "id", None)
    unit = _helper_target_unit(target, "us")
    # d is the parsed extraction artefact, or None while it is absent.
    d = _io_load_artefact("thermal_val8_imec.json")
    # return a blocked result while the extraction is absent.
    if d is None:
        return _assembly_blocked_result("thermal_step_published_stack", target, unit,
                        "thermal_val8_imec.json (python -m mrm.params.extraction.thermal_fem --stage val8) is not "
                        "extracted yet", paper=a.get("paper"))
    # without a target, output, observer and undercut select the entry through _VAL8_TARGET_IDS.
    if tid is None:
        out_ = a.get("output")
        # the Foster poles are the VAL-8e entry.
        if out_ == "foster_poles":
            tid = "VAL-8e"
        # the DC efficiency entry is selected by the undercut.
        elif out_ == "dc_efficiency_pm_per_mw":
            tid = _VAL8_TARGET_IDS[(None, a.get("undercut", "none"))]
        else:
            # any other output is selected by the observer.
            tid = _VAL8_TARGET_IDS[(a.get("observer", "ring_mode_weighted"), None)]
    comp = (d.get("comparison") or {}).get(tid)
    # return a blocked result when an entry is absent.
    if comp is None:
        return _assembly_blocked_result("thermal_step_published_stack", target, unit, f"thermal_val8_imec.json has no {tid} entry")
    pred = comp["predicted"]
    # VAL-8e reports two thermal poles as time constants with their shares.
    if tid == "VAL-8e" and isinstance(pred, Mapping) and "tau_us" in pred:
        taus = list(pred["tau_us"])
        shares = next((pred[k] for k in ("share_frac", "share", "shares") if pred.get(k) is not None), None)
        # the comparison needs exactly two time constants and two shares.
        if shares is None or len(taus) != 2 or len(shares) != 2:
            return _assembly_blocked_result("thermal_step_published_stack", target, unit,
                            f"thermal_val8_imec.json VAL-8e predicted has no two-pole tau_us/share pair: {pred!r}")
        pred = {"tau1_us": float(taus[0]), "tau2_us": float(taus[1]), "share1_frac": float(shares[0]),
                "share2_frac": float(shares[1])}
    out = ReplicaResult("thermal_step_published_stack", pred, unit, target_id=tid,
                        detail={"artefact_comparison": comp})
    out.conditions = {"artefact": "thermal_val8_imec.json", "materials": d.get("nominal", {}).get("materials")}
    return out
