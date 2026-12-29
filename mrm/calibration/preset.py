# turn calibration decisions into bank and bench child presets.
# `assembly_bank_preset` builds lightmatter_2026_eight_ring_transmitter_calibrated from a saved fit record.
# `io_write_bank_preset` writes it and verifies that it loads.
# changed leaves retain target IDs, residuals, profile intervals, and the reason for their provenance.
# a fitted value can keep its previous provenance when calibration rules fail.
# alternative hypotheses retain their fitted values and selection rules.
# coupling regime follows the extinction mechanism because those choices are tied by the fits.
# they must not be drawn as independent uncertainties.
# `assembly_bench_preset` applies only device decisions to the LIGHTMATTER_2025 bench.
# system leaves belong to LIGHTMATTER_2026.
# the bench uses its own child preset because combining two inheritance chains with the same parent can overwrite leaves.
from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from mrm.calibration import groups as fit_groups
from mrm.calibration.files import io_publish_fit_file
from mrm.params import config
from mrm.params.configuration.definitions import PACKAGE_DIR
from mrm.calibration.core import io_calibration_targets, packing_fit_value

__all__ = ["PRESET_NAME", "PRESET_PATH", "io_write_bank_preset", "assembly_bank_preset",
           "assembly_fitted_bench", "BENCH_PRESET_NAME", "BENCH_PRESET_PATH", "assembly_bench_preset", "io_write_bench_preset"]

PRESET_NAME = "lightmatter_2026_eight_ring_transmitter_calibrated"


PRESET_PATH = config.PRESET_DIR / f"{PRESET_NAME}.yaml"
# the calibrated LIGHTMATTER_2025 bench (the report's LIGHTMATTER_2025 companion of lightmatter_2026_eight_ring_transmitter_calibrated)
BENCH_PRESET_NAME = "lightmatter_2025_single_ring_test_device_calibrated"
BENCH_PRESET_PATH = config.PRESET_DIR / f"{BENCH_PRESET_NAME}.yaml"

# pseudo-paths of the pipeline that map onto variation entries (a scale on the entry's sigmas)
_VARIATION_PSEUDO_PATHS = {"variation.geometry.ring_sigma_scale", "variation.laser.line_offset_ghz.sigma_scale"}


# lightmatter_2026_eight_ring_transmitter_calibrated.yaml
# write the calibrated preset (YAML with a header comment) and check that it loads.
def io_write_bank_preset(
    results: Mapping[str, Any],  # results = fit (mixed units) - selected fit record with group decisions and device evidence - type Mapping[str, Any]
    path: str | Path = PRESET_PATH,  # path = file (1) - destination for the LIGHTMATTER_2026 bank child preset - type str | Path
) -> (
    Path  # return = file (1) - validated LIGHTMATTER_2026 bank child written from this fit - type Path
):
    # The public LIGHTMATTER_2026 child passes the same loader checks as a hand-written device.
    return _io_publish_fitted_device(path, *assembly_bank_preset(results))


# Check inherited fields in the destination directory before replacing a user's current device.
def _io_publish_fitted_device(
    path: str | Path,  # path = device (1) - intended YAML file, next to any locally defined parent presets - type str | Path
    document: dict,  # document = child (mixed units) - fitted device fields and the preset to inherit - type dict
    header: list[str],  # header = notes (1) - fit identity and rules printed before the YAML fields - type list[str]
) -> Path:  # return = file (1) - completed calibrated preset readable by the normal device loader - type Path
    destination = Path(path).resolve()
    # A local child of a named preset would inherit itself if it took its parent's filename.
    if destination.name == f"{document['extends']}.yaml":
        raise ValueError(f"{destination}: a fitted device must have a different filename from its parent")
    # Write the fit provenance as YAML comments followed by the materialized fields.
    text = "\n".join("# " + line for line in header) + "\n" + yaml.safe_dump(
        document, sort_keys=False, width=118, allow_unicode=False)

    return io_publish_fit_file(path, text, _validation_check_inheritance)


# Load from the temporary sibling so references resolve exactly as they will at the destination.
def _validation_check_inheritance(
    candidate: Path,  # candidate = staged_file (1) - complete calibrated device under a temporary sibling name - type Path
    destination: Path,  # destination = file (1) - resolved target that would replace an existing user file - type Path
) -> None:  # return = None - require a loadable child that preserves the inputs it extends - type None
    device = config.io_load_device(candidate)
    # The loader records package files relative to the repository and external files by absolute path.
    root = PACKAGE_DIR.parent.parent
    # Replacing an inherited file would make the installed child depend on itself.
    if any((root / parent).resolve() == destination for parent in device.files[:-1]):
        # Preserve the source measurement preset and report the conflicting destination.
        raise ValueError(f"{destination}: writing this device would replace one of its parents")



# the calibrated preset as a mapping, plus the header comment lines.
# `results` — the fit record (the dict of `mrm.calibration.pipeline.io_load_fit_record`).
def assembly_bank_preset(
    results: Mapping[str, Any],  # results = fit (mixed units) - selected fit record with group decisions and device evidence - type Mapping[str, Any]
) -> tuple[
    dict,  # return[0] = device (mixed units) - child preset containing fitted physical values and their evidence - type dict
    list[str],  # return[1] = header (1) - notes identifying the fit record and decision rules - type list[str]
]:
    lightmatter_2026_raw = _io_original_bank()
    target_meta = _io_target_sources()
    doc: dict = {"extends": "lightmatter_2026_eight_ring_transmitter"}
    groups = results["groups"]
    created = results.get("created_utc") or "unknown date"
    # Keep the source generation beside the fitted child name so LIGHTMATTER_2025 evidence remains identifiable.
    doc["meta"] = {
        "name": PRESET_NAME, "kind": "preset",
        "description": "LIGHTMATTER_2026 with the physical parameters selected by this calibration record.",
        "generation_mix": lightmatter_2026_raw.get("meta", {}).get("generation_mix", "") + (
            f" Fit record dated {created}. Groups in this record include {', '.join(groups)}. "
            "Each changed parameter identifies its measurement and source generation."),
    }
    # Physical distributions and named alternatives enter different sections of a device preset.
    variation: dict = {}
    uncertainty: dict = {}
    selections: dict = {}           # uncertainty entry -> choice -> {leaf path: alternative name}
    # Each measurement group contributes only the fields for which it produced a decision.
    for group in groups.values():
        # A group can change several parameters sharing the same fitted measurements.
        for decision in group["decisions"]:
            path = decision["path"]
            # A population scale changes a distribution's spread instead of a single physical value.
            if path in _VARIATION_PSEUDO_PATHS:
                # An unsupported fit can report spread estimates without changing the original distribution.
                if not decision.get("write_value", True):
                    # Retain the parent's spread when the decision only documents a model miss.
                    continue
                _assembly_fitted_variation(variation, lightmatter_2026_raw, decision)
                # The fitted scale has already been applied to its distribution.
                continue
            lightmatter_2026_leaf = _helper_preset_value(lightmatter_2026_raw, path)
            # A parameter representing only the measurement process has no physical device field.
            if lightmatter_2026_leaf is None:
                # Leave a measurement nuisance or missing leaf in the fit record.
                continue
            # Use the target's first source for a measured field and a model source when the decision has no target.
            generation, source = target_meta.get(decision["targets"][0], ("none",
                "VAL-TARGETS")) if decision["targets"] else ("none", "D07")
            leaf: dict = {}
            # Some decisions carry only alternative values or a wider range.
            if decision.get("write_value", True) and decision["value"] is not None:
                leaf["value"] = _helper_round_estimate(float(decision["value"]))
                # A measurement-constrained estimate takes its evidence from the fitting target.
                if decision["provenance"] == "calibrated":
                    leaf.update(provenance="calibrated", generation=generation, source=source)
                else:
                    # A weakly constrained fit keeps the parent's declared evidence category and source.
                    leaf.update(provenance=lightmatter_2026_leaf.get("provenance", decision["provenance"]),
                                generation=lightmatter_2026_leaf.get("generation", generation), source=lightmatter_2026_leaf.get("source",
                                    source))
            else:
                leaf["value"] = lightmatter_2026_leaf.get("value")          # unchanged (needed for a leaf mapping)
            leaf["note"] = decision["note"]
            leaf["targets"] = list(decision["targets"])
            leaf["residual"] = _packing_leaf_residuals(decision["residual"])
            leaf["identifiable"] = _packing_leaf_range(decision["identifiable"], decision["hypothesis"])
            # The child restates a physical range only when the measurement fit required one.
            if decision.get("range"):
                leaf["range"] = [float(x) for x in decision["range"]]
            # Conditional physical values belong under the leaf whose nominal value they replace.
            if decision.get("alternatives"):
                alts = {}
                # Each named alternative carries its own fitted number and rationale.
                for an, a in decision["alternatives"].items():
                    alternative = {"value": _helper_round_estimate(float(a["value"])), "provenance": a.get("provenance", "assumed"),
                           "note": a.get("note", "")}
                    # A calibrated alternative needs the generation and citation of its measurements.
                    if alternative["provenance"] == "calibrated":
                        alternative.update(generation=generation, source=source)
                    alts[an] = alternative
                    sel = a.get("select")
                    if sel:
                        # a world of an uncertainty entry selects this alternative (e.g. thermo_optic=H86 its own heater leaves) - restate the parent's entry with the selection added
                        entry_selections = selections.setdefault(sel["entry"], {})
                        entry_selections.setdefault(sel["choice"], {})[path] = an
                leaf["alternatives"] = alts
            if path == fit_groups.LEAF_COUPLER_DISPERSION and "cal_dispersion" in (decision.get("alternatives") or {}):
                # the nominal world must be the config as written - the calibrated dispersion becomes the leaf value and the solver value an alternative that the loss-mechanism worlds select
                cal = decision["alternatives"]["cal_dispersion"]
                leaf["value"] = _helper_round_estimate(float(cal["value"]))
                # A sufficiently constrained dispersion estimate can cite the target as its calibration.
                if cal.get("provenance") == "calibrated":
                    leaf.update(provenance="calibrated", generation=generation, source=source)
                else:
                    # Without a narrow accepted interval the fitted dispersion is an assumption for this world.
                    leaf.update(provenance="assumed", generation=generation, source=source)
                leaf["alternatives"] = {"solver": {
                    "value": lightmatter_2026_leaf.get("value"), "provenance": lightmatter_2026_leaf.get("provenance"),
                    "generation": lightmatter_2026_leaf.get("generation"), "source": lightmatter_2026_leaf.get("source"),
                    "note": "the coupler artefact's dispersion (the lightmatter_2026_eight_ring_transmitter value), selected by the loss-mechanism "
                            "worlds of uncertainty.er_mechanism"}}
                # a child's uncertainty entry replaces the parent's - restate its provenance, generation and source
                unc_entry = (lightmatter_2026_raw.get("uncertainty") or {}).get("er_mechanism") or {}
                uncertainty["er_mechanism"] = {"kind": "hypothesis", "nominal": "dispersion",
                                               "choices": {"dispersion": {}},
                                               **{k: unc_entry[k] for k in ("provenance", "generation", "source")
                                                  if k in unc_entry}}
            _packing_preset_value(doc, path, leaf)
    if "er_mechanism" in uncertainty:
        # each loss mechanism selects its own coefficient, the solver dispersion and its own branch alpha_other
        coupling_alts = set((_helper_preset_value(doc, fit_groups.LEAF_ALPHA_OTHER) or {}).get("alternatives", {}))
        er_choices = uncertainty["er_mechanism"]["choices"]
        # A loss mechanism needs the loss coefficient and physical coupling branch fitted together.
        for mech, leaf_path in (("ring_t_loss", fit_groups.LEAF_DLN_ALPHA_DT_RING),
                                ("heater_t_loss", fit_groups.LEAF_DLN_ALPHA_DT_HEATER)):
            er_choices[mech] = {leaf_path: mech, fit_groups.LEAF_COUPLER_DISPERSION: "solver"}
            # Some records supply a separate loss budget at the mirrored coupling solution.
            if f"cal_{mech}_branch" in coupling_alts:
                er_choices[mech][fit_groups.LEAF_ALPHA_OTHER] = f"cal_{mech}_branch"
        uncertainty["er_mechanism"]["note"] = (
            "Extinction-droop mechanism, calibrated on CAL-1/CAL-2: 'dispersion' (nominal) is the coupler dispersion "
            "fitted with the under-coupled branch (the leaf value); the loss mechanisms select the solver dispersion "
            "(alternative 'solver') and fit only on the over-coupled branch (the mirror solution), so each selects its "
            "own coefficient AND its own alpha_other (cal_<mechanism>_branch, Q_L at the nominal): the branch is tied "
            "to the mechanism, so this entry is the joint (mechanism, regime) hypothesis and "
            "uncertainty.coupling_regime is its label (follows: er_mechanism). Likelihood ratios: "
            "docs/how-to/REFIT-A-DEVICE.md")
    worlds = ((groups.get("coupling_er") or {}).get("extra") or {}).get("composed_worlds") or {}
    # A parent that labels cold coupling regime needs that label to follow the selected extinction fit.
    if "er_mechanism" in uncertainty and (lightmatter_2026_raw.get("uncertainty") or {}).get("coupling_regime") is not None:
        uncertainty["coupling_regime"] = _assembly_coupling_label(lightmatter_2026_raw, groups["coupling_er"], worlds,
                                                                uncertainty["er_mechanism"])
    # Rebuild each changed uncertainty entry once, collecting all linked physical parameters.
    for entry, choices in selections.items():
        unc_entry = copy.deepcopy(uncertainty.get(entry) or (lightmatter_2026_raw.get("uncertainty") or {}).get(entry))
        # A fitted selection can only refer to a declared distribution or hypothesis.
        if unc_entry is None:
            # Guessing a missing entry would invent a new axis of device variation.
            raise ValueError(f"uncertainty.{entry} is not in lightmatter_2026_eight_ring_transmitter: cannot select calibrated alternatives in it")
        # The selected calibrated leaves augment a particular physical choice of this uncertainty.
        for choice, sel in choices.items():
            # Check the original name so an incorrectly labelled fit cannot silently create a world.
            if choice not in unc_entry["choices"]:
                # Report the exact undefined choice to identify the conflicting fit record.
                raise ValueError(f"uncertainty.{entry} has no choice {choice!r}")
            unc_entry["choices"][choice] = {**(unc_entry["choices"][choice] or {}), **sel}
        selected_paths = ", ".join(sorted({p for v in choices.values() for p in v}))
        # Append the affected paths so the reader can identify which fitted numbers the choice changes.
        unc_entry["note"] = (str(unc_entry.get("note", "")) + f" [lightmatter_2026_eight_ring_transmitter_calibrated: the calibration adds its own leaves "
                             f"to {', '.join(sorted(choices))} ({selected_paths}), refitted in that world]")
        uncertainty[entry] = unc_entry
    # Omit an empty uncertainty section so the parent declarations continue to apply.
    if uncertainty:
        doc["uncertainty"] = uncertainty
    # Add distributions only when the decisions changed a physical population spread.
    if variation:
        doc["variation"] = variation
    # Keep the fitting rules with the device when the YAML is written or shared.
    header = _helper_fit_header(results)
    return (
        doc,
        header,
    )


# label each extinction-mechanism world with its fitted cold coupling branch.
# the nominal dispersion fit is under-coupled.
# the loss mechanisms fit on the over-coupled branch.
# crossed combinations miss target tolerance, so regime follows er_mechanism through a label entry instead of an independent draw.
# pinning a regime selects compatible mechanisms.
# the label describes the nominal Q_L state.
# later Q_L variation can cross critical coupling.
def _assembly_coupling_label(
    raw: dict,  # raw = original (mixed units) - LIGHTMATTER_2026 preset fields and uncertainty declarations before calibration - type dict
    g: Mapping[str, Any],  # g = fit_group (mixed units) - optical coupling estimates, selected hypothesis and measurement diagnostics - type Mapping[str, Any]
    worlds: Mapping[str, Any],  # worlds = alternatives (mixed units) - conditional fits for the different extinction mechanisms and coupling branches - type Mapping[str, Any]
    er: dict,  # er = mechanisms (1) - named extinction-mechanism choices and nominal selection - type dict
) -> (
    dict  # return = labels (1) - cold coupling regime belonging to each fitted extinction mechanism - type dict
):
    branch_of = {}
    nominal = g.get("nominal")
    # Recover the measured cold branch of each compatible extinction mechanism.
    for mech in er["choices"]:
        # The nominal branch comes from its free fit. Other branches come from fits conditional on shared settings.
        rec = (g["fits"].get(nominal) if mech == er.get("nominal") else worlds.get(f"er_mechanism={mech}")) or {}
        b = (rec.get("derived") or {}).get("branch_at_0v")
        # The uncertainty label must name a supported cold coupling branch.
        if b not in ("under", "over"):
            # An unknown branch cannot identify a physically consistent combination of world choices.
            raise ValueError(f"coupling_er: the record gives no cold 0 V branch for er_mechanism={mech} "
                             f"(derived.branch_at_0v {b!r}); cannot label its coupling regime")
        branch_of[mech] = b
    labels = [c for c in ("under", "over") if c in branch_of.values()]
    lightmatter_2026_regime = copy.deepcopy((raw.get("uncertainty") or {}).get("coupling_regime")) or {}
    out = {"kind": "hypothesis", "follows": "er_mechanism", "map": dict(branch_of), "choices": {c: {} for c in labels},
           "nominal": branch_of[er["nominal"]]}
    # Retain the original citation for the coupling-regime label in the child device.
    out.update({k: lightmatter_2026_regime[k] for k in ("provenance", "generation", "source") if k in lightmatter_2026_regime})
    over = worlds.get("coupling_regime=over") or {}
    over_derived = over.get("derived") or {}
    # A reported mirror solution can be compared with the accepted world only when such a fit exists.
    over_within_tol = all(t.get("within_tolerance") for t in (over.get("targets") or {}).values()) if over else None
    x0 = {m: (worlds.get(f"er_mechanism={m}") or {}).get("derived", {}).get("x0_cold_0v") for m in branch_of}
    x0[er["nominal"]] = ((g["fits"].get(nominal) or {}).get("derived") or {}).get("x0_cold_0v")
    # Show the inferred branch and measured tolerance of each available fit beside its selection rule.
    out["note"] = (
        "Coupling regime: under | over coupled at the 27.9 dB LIGHTMATTER_2025 notch. In the calibrated presets the regime is the "
        "second axis of the joint hypothesis uncertainty.er_mechanism (a label entry: follows er_mechanism, never "
        "drawn): the CAL-1/CAL-2 fit lands each extinction mechanism on one branch of the cold 0 V state (the LIGHTMATTER_2025 "
        "bench ring, x0 = kappa_e / (kappa_i + kappa_d) of the record), "
        + ", ".join(f"{m} {b}" + (f" (x0 {_helper_round_estimate(float(x0[m]), 4)})" if x0.get(m) is not None else "")
                    for m, b in branch_of.items())
        + ", and the crossed worlds miss the CAL-2 tolerance (archive/docs/handoff/calibration.md section 4.2). Pinning the label "
        "selects the mechanisms that give it (lightmatter_2026_eight_ring_transmitter_overcoupled: the loss mechanisms; lightmatter_2026_eight_ring_transmitter_low_absorption, lightmatter_2026_eight_ring_transmitter_strong_optical_self_heating: "
        "dispersion). The label holds at the nominal Q_L; a q_loaded draw can move a world across critical coupling "
        "(see uncertainty.q_loaded)."
        + (f" lightmatter_2026_eight_ring_transmitter's independent 'over' choice (alpha_other alternative 'over', the dispersion fit on the over branch) "
           f"is not a world here: chi2 {_helper_round_estimate(float(over['chi2']), 3)} against "
           f"{_helper_round_estimate(float(over['nominal_chi2']), 3)} for the nominal world, "
           + ("within" if over_within_tol else "outside") + " the CAL-2 tolerance, and it lands "
           + (f"{over_derived['branch_at_0v']}-coupled at 0 V (x0 {_helper_round_estimate(float(over_derived['x0_cold_0v']), 4)})"
              if over_derived.get("branch_at_0v") else "on an unknown branch")
           + "; the leaf alternative keeps its value" if over else ""))
    return out


# write the variation entry of a pseudo-path decision `d` (a scale on the entry's sigmas) into `variation`.
# `raw` — the lightmatter_2026_eight_ring_transmitter preset mapping.
def _assembly_fitted_variation(
    variation: dict,  # variation = variations (mixed units) - destination for distributions changed by this population fit - type dict
    raw: dict,  # raw = original (mixed units) - LIGHTMATTER_2026 preset fields and uncertainty declarations before calibration - type dict
    d: Mapping[str, Any],  # d = record (mixed units) - stored parameter estimates, settings or profile diagnostics - type Mapping[str, Any]
) -> (
    None  # return = None - update the child distribution that contains the fitted population scale - type None
):
    scale = float(d["value"])
    raw_variation = raw.get("variation", {})
    # A geometry spread changes ring-to-ring width and thickness while retaining shared die variation.
    if d["path"] == "variation.geometry.ring_sigma_scale":
        geometry = raw_variation.get("geometry", {})
        # a child's variation entry replaces each top key of the parent's (a shallow update) - restate the whole width / thickness mappings, or their die sigmas would be lost
        variation["geometry"] = {
            "width": {**geometry["width"], "ring_sigma_nm": _helper_round_estimate(float(geometry["width"]["ring_sigma_nm"]) * scale)},
            "thickness": {**geometry["thickness"],
                          "ring_sigma_nm": _helper_round_estimate(float(geometry["thickness"]["ring_sigma_nm"]) * scale)},
            "provenance": d["provenance"] if d["provenance"] == "calibrated" else geometry.get("provenance", "assumed"),
            "note": f"per-ring sigmas x{_helper_round_estimate(scale, 4)} ({', '.join(d['targets'])}): {d['note']}"}
    else:
        # The laser fit scales the scatter of the line-frequency population.
        line_entry = raw_variation.get("laser.line_offset_ghz", {})
        # Scale both the die-wide and line-specific standard deviations, preserving the evidence for the original distribution.
        variation["laser.line_offset_ghz"] = {
            "die_sigma": _helper_round_estimate(float(line_entry["die_sigma"]) * scale),
            "line_sigma": _helper_round_estimate(float(line_entry["line_sigma"]) * scale),
            "provenance": "calibrated" if d["provenance"] == "calibrated" else line_entry.get("provenance", "inferred"),
            "generation": line_entry.get("generation", "Guide"), "source": line_entry.get("source", "YOLE"),
            "note": f"die and line sigma x{_helper_round_estimate(scale, 4)} ({', '.join(d['targets'])}): {d['note']}"}


# the header comment lines of lightmatter_2026_eight_ring_transmitter_calibrated.yaml.
def _helper_fit_header(
    results: Mapping[str, Any],  # results = fit (mixed units) - selected fit record with group decisions and device evidence - type Mapping[str, Any]
) -> (
    list[str]  # return = header (1) - lines explaining the source and evidence rules of the generated device - type list[str]
):
    # Identify the actual measurement groups and any carried estimates in this particular record.
    return [
        f"Built from the fit record dated {results.get('created_utc', 'unknown')} "
        f"at revision {results.get('git_commit') or 'unknown'}.",
        "Groups present in this record: " + ", ".join(results["groups"]) + ".",
        *results.get("notes", []),
        "A calibrated field must fit the measurements within tolerance. Its 95% profile across supported "
        "hypotheses must be one closed interval spanning at most half its declared prior.",
        "Read each changed field for the fitted value, measurement targets and conditions.",
        "To rebuild both devices from a saved record, use mrm calibrate --write-preset-only --out PATH.",
        "The experimental evidence and limits are in docs/how-to/REFIT-A-DEVICE.md.",
    ]



# lightmatter_2025_single_ring_test_device_calibrated.yaml
# write the calibrated LIGHTMATTER_2025 bench preset (`assembly_bench_preset`) and check that it loads.
def io_write_bench_preset(
    results: Mapping[str, Any],  # results = fit (mixed units) - selected fit record with group decisions and device evidence - type Mapping[str, Any]
    path: str | Path | None = None,  # path = file (1) - LIGHTMATTER_2025 bench destination, or None to use its package preset - type str | Path | None
) -> (
    Path  # return = file (1) - validated LIGHTMATTER_2025 bench child with only shared device updates - type Path
):
    # An explicit output file lets a calibration check use an isolated LIGHTMATTER_2025 device.
    destination = BENCH_PRESET_PATH if path is None else path
    return _io_publish_fitted_device(destination, *assembly_bench_preset(results))


# return the calibrated LIGHTMATTER_2025 bench mapping and header comment lines.
# copy device leaves and their uncertainty choices from the bank child preset.
# keep bench generation settings and omit LIGHTMATTER_2026 system leaves.
# alternatives remain available, so named corners and thermo-optic worlds select calibrated values.
# raise if the bench already restates a copied leaf or uncertainty entry.
def assembly_bench_preset(
    results: Mapping[str, Any],  # results = fit (mixed units) - selected fit record with group decisions and device evidence - type Mapping[str, Any]
) -> tuple[
    dict,  # return[0] = device (mixed units) - child preset containing fitted physical values and their evidence - type dict
    list[str],  # return[1] = header (1) - notes identifying the fit record and decision rules - type list[str]
]:
    doc, _ = assembly_bank_preset(results)
    # Read the bench's own LIGHTMATTER_2025 inputs before transferring the chip-level decisions.
    bench_raw = config.io_read_yaml((config.PRESET_DIR / f"{fit_groups.BENCH}.yaml").read_text())
    device_paths = [d["path"] for g in results["groups"].values() for d in g["decisions"]
                    if d.get("scope") == "device"]
    out: dict = {"extends": fit_groups.BENCH, "meta": {
        "name": BENCH_PRESET_NAME, "kind": "preset",
        "description": ("lightmatter_2025_single_ring_test_device with the device leaves of lightmatter_2026_eight_ring_transmitter_calibrated (the calibrated LIGHTMATTER_2025 bench: the "
                        "plant of the LIGHTMATTER_2025 calibration targets after the fit)"),
        "generation_mix": str((bench_raw.get("meta") or {}).get("generation_mix", "")).strip() + (
            " Calibrated device leaves (mrm.calibration, " + str(results.get("created_utc")) + "): Q_L, coupling "
            "and extinction mechanism, heater P_FSR / R / droop, offset, junction efficiency, R_s, as in "
            "lightmatter_2026_eight_ring_transmitter_calibrated.")}}
    # Only parameters classified as shared device physics belong in both chip generations.
    for path in device_paths:
        leaf = _helper_preset_value(doc, path)
        # A decision can describe a measurement nuisance with no corresponding device field.
        if leaf is None:
            # The nuisance remains available in the fit record.
            continue
        # A LIGHTMATTER_2025-specific field has its own evidence that the LIGHTMATTER_2026 child cannot silently replace.
        if _helper_preset_value(bench_raw, path) is not None:
            # Identify the restated field so the conflicting device evidence can be resolved.
            raise ValueError(f"{fit_groups.BENCH} restates {path}: the calibrated bench cannot take lightmatter_2026_eight_ring_transmitter_calibrated's "
                             f"leaf")
        _packing_preset_value(out, path, copy.deepcopy(leaf))
    uncertainty = copy.deepcopy(doc.get("uncertainty") or {})
    # Check whether both children would define the same complete uncertainty entry.
    conflicts = sorted(set(uncertainty) & set(bench_raw.get("uncertainty") or {}))
    # An overlapping entry could discard part of the bench's original distribution.
    if conflicts:
        # Report all conflicting entries before a bench preset is written.
        raise ValueError(f"{fit_groups.BENCH} restates uncertainty entries {conflicts} that lightmatter_2026_eight_ring_transmitter_calibrated restates too")
    # Write uncertainty selections only where calibration added shared device alternatives.
    if uncertainty:
        out["uncertainty"] = uncertainty
    header = [f"LIGHTMATTER_2025 bench with shared physical estimates from {PRESET_NAME}.", *_helper_fit_header(results)]
    return (
        out,
        header,
    )


# Configs for the replicas
# `lightmatter_2025_single_ring_test_device` with the calibrated device leaves (and the plausible ranges that the calibration widened).
def assembly_fitted_bench(
    results: Mapping[str, Any],  # results = fit (mixed units) - selected fit record with group decisions and device evidence - type Mapping[str, Any]
) -> (
    config.Config  # return = bench (mixed units) - LIGHTMATTER_2025 device using the unrounded shared parameters from this fit - type config.Config
):
    context = fit_groups.Context(device=dict(results.get("context", {}).get("device", {})),
                             ranges={k: list(v) for k, v in results.get("context", {}).get("ranges", {}).items()})
    config = context.assembly_device(fit_groups.BENCH)
    config._calibration_context = context          # keeps the scratch directory of the widened child alive
    return config


# Mapping helpers
# `x` rounded to `sig` significant digits (also inside lists and dicts). 0 and non-finite values as they are.
def _helper_round_estimate(
    x: Any,  # x = estimate (field units) - finite numerical value to display or nested container to round - type Any
    sig: int = 6,  # sig = precision (digits) - number of significant digits to keep in the written estimate - type int scalar
) -> (
    Any  # return = rounded (field units) - same structure with finite estimates at the requested precision - type Any
):
    # Rounding is defined for finite nonzero estimates. Zero and missing values retain their meaning.
    if isinstance(x, float) and math.isfinite(x) and x != 0.0:
        # Significant-digit formatting gives the same relative precision for small and large physical values.
        return float(f"{x:.{sig}g}")
    # Preserve the order of parameter limits and sampled points when reducing display precision.
    if isinstance(x, list):
        # Round individual estimates at each level of the list.
        return [_helper_round_estimate(v, sig) for v in x]
    # Each named estimate in a record uses the same precision rule.
    if isinstance(x, dict):
        # Preserve the parameter names while rounding their values.
        return {k: _helper_round_estimate(v, sig) for k, v in x.items()}
    return x


# the lightmatter_2026_eight_ring_transmitter preset file as a mapping (as written, no inheritance resolved).
def _io_original_bank(
) -> (
    dict  # return = bank (mixed units) - original LIGHTMATTER_2026 preset with unmodified source and uncertainty records - type dict
):
    # The unreduced parent is needed to retain source, range and alternative metadata.
    return config.io_read_yaml((config.PRESET_DIR / "lightmatter_2026_eight_ring_transmitter.yaml").read_text())


# the node at dotted `path` of a nested mapping, or None.
def _helper_preset_value(
    tree: dict,  # tree = preset (mixed units) - nested YAML fields describing a device - type dict
    path: str,  # path = key (1) - dotted path in the nested device definition - type str scalar
) -> (
    Any  # return = value (field units) - field at the requested path or None when the tree has no such field - type Any
):
    node: Any = tree
    # Each dotted component identifies one level in the original YAML device.
    for k in path.split("."):
        # A missing field or scalar parent ends this lookup.
        if not isinstance(node, dict) or k not in node:
            # There is no device leaf at the requested path.
            return None
        node = node[k]
    return node


# set the node at dotted `path` of a nested mapping (making the parents).
def _packing_preset_value(
    tree: dict,  # tree = preset (mixed units) - nested YAML fields describing a device - type dict
    path: str,  # path = key (1) - dotted path in the nested device definition - type str scalar
    value: Any,  # value = field (mixed units) - value or parameter record to place under the dotted device path - type Any
) -> (
    None  # return = None - insert the supplied field in the child device definition - type None
):
    keys = path.split(".")
    node = tree
    # Create only intermediate dictionaries required to place this parameter record.
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


# (generation, first source key) of every calibration target.
def _io_target_sources(
) -> (
    dict[str, tuple[str, str]]  # return = sources (1) - generation and source key for each calibration measurement - type dict[str, tuple[str, str]]
):
    # Use the target's primary citation when supplied, otherwise cite the measurement register.
    return {t.id: (t.generation, t.source[0] if t.source else "VAL-TARGETS") for t in io_calibration_targets().values()}


# the `residual` block of a leaf — per target, max |residual| (target unit), z_max and the tolerance verdict.
def _packing_leaf_residuals(
    res: Mapping[str, Any],  # res = residuals (target units) - measurement departures and tolerance verdicts keyed by target - type Mapping[str, Any]
) -> (
    dict  # return = evidence (target units) - per-target largest departure, standardized error and tolerance verdict - type dict
):
    block = {}
    # Keep departures in the target's units beside their standardized errors and tolerance verdicts.
    for target_id, residual in res.items():
        block[target_id] = {"max_abs": _helper_round_estimate(residual.get("max_abs_residual")),
            "z_max": _helper_round_estimate(residual.get("z_max"), 3),
                    "tolerance": residual.get("tolerance_level")}
    return block


# the `identifiable` block of a leaf — the profile interval, the prior, the half-prior verdict and the rule.
def _packing_leaf_range(
    ident: Mapping[str, Any],  # ident = range_evidence (parameter units) - confidence bounds, prior and outcome of the identifiability rule - type Mapping[str, Any]
    hypothesis: str,  # hypothesis = hypothesis (1) - physical or measurement assumptions under which the estimate was obtained - type str scalar
) -> (
    dict  # return = evidence (parameter units) - profile interval, prior and hypothesis behind this decision - type dict
):
    keys = ("profile_95", "prior", "width_frac", "open", "components", "unique", "calibrated")
    out = {k: _helper_round_estimate(packing_fit_value(ident.get(k)), 5) for k in keys if k in ident}
    out["hypothesis"] = hypothesis
    out["rule"] = ident.get("rule")
    return out
