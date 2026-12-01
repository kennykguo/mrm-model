# load declared targets, check their separation, and score replica predictions.
# the target files have four roles — calibration values may be fitted, validation values are held out, bounds are necessary operating conditions, and excluded values are neither fitted nor scored.
# `io_load_all` checks all four.
# calibration code must use `io_load_calibration_targets` only.
# held-out files have frozen hashes in docs/VALIDATION.md.
# the isolation scan checks for accidental routes from calibration code to held-out data.
# this is a static guard, not a security sandbox.
# see targets/README.md for fields.
# `validation_score_prediction` applies the target's declared tolerance in the source's printed unit.
# sigma describes measurement uncertainty and supplies z scores.
# it does not replace the acceptance tolerance.
# non-active entries can be evaluated without counting toward the scored result.
# `physics_to_si` is available for replica calculations.
# it handles linear scales, absolute degC, logarithmic power ratios, and dBm separately.
# run `python -m mrm.validation.targets_io check` to check the files and split.
# `header` prints a new hash block and is used only for an intentional re-freeze.
from __future__ import annotations

import hashlib
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from mrm.validation.target_measurements.scoring import (
    validation_score_prediction,
    physics_rectified_sine,
)
from mrm.validation.target_measurements.isolation import CALIBRATION_DIR, validation_calibration_isolation
from mrm.validation.target_measurements.types import (
    PURPOSE_FIELD,
    Evaluation,
    ExcludedItem,
    Target,
    _validation_is_number,
)
from mrm.validation.target_measurements.units import (
    _LN10_OVER_10,
    _SPECIAL_UNITS,
    _TOKEN_RE,
    _UNIT_FACTORS,
    TargetSchemaError,
    helper_parse_unit,
    physics_to_si,
    physics_unit_factor,
)

__all__ = [
    'CALIBRATION_DIR',
    'CONDITION_KEYS',
    'DOC_VALIDATION',
    'EXCLUDED_CATEGORIES',
    'Evaluation',
    'ExcludedItem',
    'FROZEN_BEGIN',
    'FROZEN_END',
    'FROZEN_ROLES',
    'GENERATIONS',
    'HEATER_CONDITION_KEYS',
    'HELD_OUT_ROLES',
    'ID_PATTERN',
    'ID_PREFIX',
    'KINDS',
    'LOOPS',
    'OPTIONAL_EXCLUDED_FIELDS',
    'OPTIONAL_TARGET_FIELDS',
    'PACKAGE_DIR',
    'PORTS',
    'PROVENANCE_WORDS',
    'PURPOSE_FIELD',
    'READOFF_KEYS',
    'REPLICA_NAMES',
    'REPO_DIR',
    'REQUIRED_CONDITION_KEYS',
    'REQUIRED_EXCLUDED_FIELDS',
    'REQUIRED_TARGET_FIELDS',
    'ROLES',
    'SCHEMA_ID',
    'SOURCES_YAML',
    'STATUSES',
    'TARGETS_DIR',
    'TARGET_ROLES',
    'TOLERANCE_KEYS',
    'TOLERANCE_KINDS',
    'T_REFERENCES',
    'Target',
    'TargetSchemaError',
    '_LN10_OVER_10',
    '_SPECIAL_UNITS',
    '_TOKEN_RE',
    '_UNIT_FACTORS',
    '_validation_is_number',
    'validation_score_prediction',
    'io_file_sha256',
    'io_frozen_header_block',
    'validation_header_errors',
    'validation_calibration_isolation',
    'io_load_all',
    'io_load_calibration_targets',
    'io_load_excluded',
    'io_load_targets',
    'io_run_targets_command',
    'helper_parse_unit',
    'io_read_frozen_header',
    'io_read_raw',
    'physics_rectified_sine',
    'validation_schema_errors',
    'validation_split_errors',
    'io_targets_path',
    'physics_to_si',
    'physics_unit_factor',
]


# locations
PACKAGE_DIR = Path(__file__).resolve().parents[1]          # .../mrm
REPO_DIR = PACKAGE_DIR.parent                              # repository root
TARGETS_DIR = Path(__file__).resolve().parent / "targets"
DOC_VALIDATION = REPO_DIR / "docs" / "VALIDATION.md"
SOURCES_YAML = PACKAGE_DIR / "params" / "sources.yaml"

# closed sets
SCHEMA_ID = "mrm.validation.targets/1"              # the ``schema:`` value of every target file
ROLES = ("calibration", "validation", "bounds", "excluded")     # one file per role - <role>.yaml
TARGET_ROLES = ("calibration", "validation", "bounds")          # files whose entries are Targets
HELD_OUT_ROLES = ("validation", "bounds")                       # files that mrm/calibration must never read
FROZEN_ROLES = HELD_OUT_ROLES                     # files whose sha256 is in the docs/VALIDATION.md header
ID_PREFIX = {"calibration": "CAL-", "validation": "VAL-", "bounds": "BND-", "excluded": "EXC-"}
ID_PATTERN = re.compile(r"^(CAL|VAL|BND|EXC)-(\d+)([a-z]?)$")   # for example CAL-3a - prefix, number, sub-letter

# Provenance words, ranked from strongest to weakest (docs/ARCHITECTURE.md, 'Record where every number came from'), then derived, override and private.
# GENERATIONS - the product generation or source family of a number.
PROVENANCE_WORDS = ("printed", "read-off", "calibrated", "inferred", "solver", "literature", "assumed",
                    "derived", "override", "private")
GENERATIONS = ("G25", "G26", "EVK100", "L20", "M1000", "Guide", "OCP", "OCI", "GF", "PAT", "none")
STATUSES = ("active", "deferred", "unverified", "cross_check")
KINDS = ("scalar", "interval", "curve", "set", "parametric", "contour_offsets", "inequality", "band")
TOLERANCE_KINDS = ("abs", "rel", "interval", "inequality", "band", "rms_abs", "contour_asymmetry", "none",
                   "pending")
EXCLUDED_CATEGORIES = ("excluded", "closure_only", "hypothesis_only", "scenario_input", "prior_only",
                       "not_a_limit", "controller_specific")
# the measurement conditions an entry may state (temperature, drive, bias, optical power, port, loop, ...).
CONDITION_KEYS = frozenset({
    "t_c", "t_reference", "heater_v", "heater_code", "bias_v", "p_in_dbm", "port", "loop", "detuning",
    "lambda_nm", "window_s", "period_s", "grid",
})
# every target entry states the temperature (t_c), the heater drive (heater_v or heater_code), the bias, the input power and the port.
# null means "not printed" or "not applicable", but the key must be present, so that a missing condition is a decision, not an omission.
REQUIRED_CONDITION_KEYS = ("t_c", "bias_v", "p_in_dbm", "port")
HEATER_CONDITION_KEYS = ("heater_v", "heater_code")
# a target read off a figure (provenance read-off) records who digitized it, the image, the method and the crop.
# "not recorded" is an allowed, honest value.
READOFF_KEYS = ("by", "image", "method", "crop")
PORTS = ("through", "drop", "output", "none")
LOOPS = ("open", "closed", "none")
T_REFERENCES = ("stage", "tec", "ring", "on_die_sensor", "aggressor_trajectory", "unknown")

# the replica protocol functions that mrm/validation/replicas.py must provide, one per published measurement protocol.
# each takes the plant configuration and a Target and returns a prediction shaped like Target.value, in Target.unit (see validation_score_prediction()).
REPLICA_NAMES = (
    "notch_er_vs_heater_v", "loaded_q_from_3db_width", "tuning_range_at_v", "relOMA_map",
    "monitor_current_at_lock", "stabilizer_code_vs_T", "apparent_shift_fixed_code", "bistability_sweep",
    "heater_power_per_fsr", "resonance_vs_heater_v", "resonance_shift_vs_bias", "cold_resonance_offset",
    "eo_bandwidth_at_bias", "pd_responsivity", "laser_line_statistics", "aggressor_trajectory",
    "mode_solve_published_geometry", "self_heating_time_constant", "thermal_step_published_stack",
    "adjacent_order_penalty", "order_hop_margin", "aggressor_feasibility",
)

REQUIRED_TARGET_FIELDS = ("id", "quantity", "description", "kind", "value", "unit", "sigma", "conditions",
                          "generation", "source", "locator", "provenance", "replica", "tolerance",
                          "tolerance_basis", "data_points", "status", "verification")


REQUIRED_EXCLUDED_FIELDS = ("id", "quantity", "value", "unit", "generation", "source", "locator", "provenance",
                            "category", "origin", "reason", "data_points")
# Closed field sets - a misspelt optional field (`use:` for `uses:`, `blocked-by:`) would otherwise be ignored silently and drop a split check.
OPTIONAL_TARGET_FIELDS = ("components", "population", "conditions_note", "readoff", "rechecked", "replica_args",
                          "replica_args_note", "fit", "identifies", "tests", "bounds", "uses", "blocked_by",
                          "absolute_positions_nm", "inputs_needed", "caveats")
OPTIONAL_EXCLUDED_FIELDS = ("used_in", "description", "readoff")
# Allowed keys per tolerance kind (required ones first) - an unknown key such as `hardvalue` is an error.
TOLERANCE_KEYS = {
    "abs": ("value",), "rel": ("value",), "rms_abs": ("value",), "interval": ("lo", "hi"),
    "inequality": ("op", "value", "hard_value"), "band": ("lo", "hi", "slack", "either_sign"),
    "contour_asymmetry": ("abs", "require"), "none": (), "pending": (),
}
# the required keys per tolerance kind (the leading keys of TOLERANCE_KEYS).
_REQUIRED_TOLERANCE_KEYS = {
    "abs": ("value",), "rel": ("value",), "rms_abs": ("value",), "interval": ("lo", "hi"),
    "inequality": ("op", "value"), "band": ("lo", "hi", "slack"), "contour_asymmetry": ("abs", "require"),
    "none": (), "pending": (),
}


# reading
# path of the YAML file of one role ("calibration", "validation", "bounds", "excluded").
def io_targets_path(
    role: str,
    root: Path | None = None,
) -> Path:
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}; expected one of {ROLES}")
    return (Path(root) if root is not None else TARGETS_DIR) / f"{role}.yaml"


# parse one target file with `yaml.safe_load` and return the document mapping.
def io_read_raw(
    role: str,
    root: Path | None = None,
) -> dict[str, Any]:
    with io_targets_path(role, root).open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    if not isinstance(doc, dict):
        raise TargetSchemaError(f"{role}.yaml: top level must be a mapping")
    return doc


# a YAML string-or-list field as a tuple of strings (None -> ()).
def _helper_as_tuple(x: Any) -> tuple[str, ...]:
    if x is None:
        return ()
    if isinstance(x, str):
        return (x,)
    return tuple(str(v) for v in x)


# flatten the numeric leaves of a value or sigma (scalars, lists, mappings).
def _helper_numbers(x: Any) -> list[float]:
    if _validation_is_number(x):
        return [float(x)]
    if isinstance(x, Mapping):
        out: list[float] = []
        for v in x.values():
            out.extend(_helper_numbers(v))
        return out
    if isinstance(x, (list, tuple)):
        out = []
        for v in x:
            out.extend(_helper_numbers(v))
        return out
    return []


# errors in the shape of `value` (and `sigma`) for the entry kind.
# only a deferred entry may omit value.
def _validation_value_shape(
    tid: str,
    kind: str,
    value: Any,
    sigma: Any,
    status: str,
) -> list[str]:
    errors: list[str] = []
    if value is None:
        if status != "deferred":
            errors.append(f"{tid}: value is null but status is {status!r} (only deferred entries may omit it)")
        return errors
    if kind in ("scalar", "inequality"):
        if not _validation_is_number(value):
            errors.append(f"{tid}: kind {kind} needs a numeric value")
    elif kind in ("interval", "band"):
        if not (isinstance(value, list) and len(value) == 2 and all(_validation_is_number(v) for v in value)
                and value[0] <= value[1]):
            errors.append(f"{tid}: kind {kind} needs value [lo, hi] with lo <= hi")
    elif kind == "curve":
        if not isinstance(value, Mapping) or not {"x", "y", "x_name", "x_unit"} <= set(value):
            errors.append(f"{tid}: curve needs value {{x_name, x_unit, x, y}}")
        else:
            x, y = value["x"], value["y"]
            if not (isinstance(x, list) and isinstance(y, list) and len(x) == len(y) and len(x) > 0):
                errors.append(f"{tid}: curve x and y must be equal-length non-empty lists")
            elif not all(_validation_is_number(v) for v in x + y):
                errors.append(f"{tid}: curve x and y must be numeric")
            elif any(b <= a for a, b in zip(x, x[1:])):
                errors.append(f"{tid}: curve x must be strictly increasing")
            if isinstance(sigma, list) and isinstance(y, list) and len(sigma) != len(y):
                errors.append(f"{tid}: curve sigma list must match y")
    elif kind == "set":
        if not isinstance(value, Mapping) or not all(_validation_is_number(v) for v in value.values()):
            errors.append(f"{tid}: set needs a mapping of named numbers")
        if isinstance(sigma, Mapping) and isinstance(value, Mapping) and set(sigma) != set(value):
            errors.append(f"{tid}: set sigma keys must match value keys")
    elif kind == "parametric":
        if not isinstance(value, Mapping) or "form" not in value or "params" not in value:
            errors.append(f"{tid}: parametric needs value {{form, params}}")
        elif value["form"] != "rectified_sine":
            errors.append(f"{tid}: unknown parametric form {value['form']!r}")
        elif not {"t_max_c", "delta_t_k", "period_s"} <= set(value["params"]):
            errors.append(f"{tid}: rectified_sine needs params t_max_c, delta_t_k, period_s")
    elif kind == "contour_offsets":
        keys = ("levels_db", "below_peak_k", "above_peak_k")
        ok = (isinstance(value, Mapping) and set(keys) <= set(value)
              and all(isinstance(value[k], list) and value[k] and all(_validation_is_number(v) for v in value[k]) for k in keys)
              and len(value["levels_db"]) == len(value["below_peak_k"]) == len(value["above_peak_k"]))
        if not ok:
            errors.append(f"{tid}: contour_offsets needs equal-length numeric levels_db, below_peak_k, above_peak_k")
    return errors


# errors in one tolerance mapping — kind, required and unknown keys, numeric values, ordering and sign rules.
def _validation_tolerance(
    tid: str,
    tol: Any,
    status: str,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(tol, Mapping) or tol.get("kind") not in TOLERANCE_KINDS:
        return [f"{tid}: tolerance must be a mapping with kind in {TOLERANCE_KINDS}"]
    kind = tol["kind"]
    for key in _REQUIRED_TOLERANCE_KEYS[kind]:
        if key not in tol:
            errors.append(f"{tid}: tolerance kind {kind} needs {key!r}")
    unknown = sorted(set(tol) - {"kind"} - set(TOLERANCE_KEYS[kind]))
    if unknown:
        errors.append(f"{tid}: tolerance kind {kind} does not take {unknown}")
    for key in ("value", "lo", "hi", "slack", "abs", "hard_value"):
        if key in tol and key != "require" and not _validation_is_number(tol[key]):
            errors.append(f"{tid}: tolerance {key} must be numeric")
    if kind in ("abs", "rel", "rms_abs") and _validation_is_number(tol.get("value")) and tol["value"] <= 0:
        errors.append(f"{tid}: tolerance value must be positive")
    if kind in ("interval", "band") and _validation_is_number(tol.get("lo")) and _validation_is_number(tol.get("hi")) and tol["lo"] > tol["hi"]:
        errors.append(f"{tid}: tolerance lo must not exceed hi")
    if kind == "band" and _validation_is_number(tol.get("slack")) and tol["slack"] < 0:
        errors.append(f"{tid}: band slack must be non-negative")
    if "either_sign" in tol and (kind != "band" or not isinstance(tol["either_sign"], bool)):
        errors.append(f"{tid}: either_sign is a boolean allowed only for kind band")
    if kind == "inequality" and tol.get("op") not in (">=", "<="):
        errors.append(f"{tid}: inequality op must be '>=' or '<='")
    if kind == "inequality" and "hard_value" in tol and _validation_is_number(tol.get("value")) and _validation_is_number(tol["hard_value"]):
        worse_ok = tol["hard_value"] <= tol["value"] if tol.get("op") == ">=" else tol["hard_value"] >= tol["value"]
        if not worse_ok:
            errors.append(f"{tid}: hard_value must be on the failing side of value")
    if kind == "contour_asymmetry" and tol.get("require") not in ("cold_side_wider", "hot_side_wider"):
        errors.append(f"{tid}: contour_asymmetry require must be cold_side_wider or hot_side_wider")
    if kind == "pending" and status != "deferred":
        errors.append(f"{tid}: tolerance 'pending' is allowed only for deferred entries")
    return errors


# a quantity name that ends in a unit token must end in its own unit (the unit-suffix grammar).
def _validation_quantity_unit_errors(
    tid: str,
    quantity: str,
    unit: str,
) -> list[str]:
    if unit in ("1", "mixed", "none") or quantity.endswith("_" + unit):
        return []
    last = quantity.rsplit("_", 1)[-1]
    if last in _UNIT_FACTORS or last in _SPECIAL_UNITS:
        return [f"{tid}: quantity {quantity!r} ends in unit token {last!r} but unit is {unit!r}"]
    return []


# check one parsed target file against the schema.
# returns a list of messages (empty when valid).
def validation_schema_errors(
    role: str,
    doc: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    if doc.get("schema") != SCHEMA_ID:
        errors.append(f"{role}: schema must be {SCHEMA_ID!r}")
    if doc.get("role") != role:
        errors.append(f"{role}: role field is {doc.get('role')!r}")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(doc.get("frozen_on", ""))):
        errors.append(f"{role}: frozen_on must be an ISO date string")
    list_key = "excluded" if role == "excluded" else "targets"
    entries = doc.get(list_key)
    if not isinstance(entries, list) or not entries:
        return errors + [f"{role}: {list_key} must be a non-empty list"]
    seen: set[str] = set()
    for i, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            errors.append(f"{role}[{i}]: entry must be a mapping")
            continue
        target_id = str(entry.get("id", f"{role}[{i}]"))
        required = REQUIRED_EXCLUDED_FIELDS if role == "excluded" else REQUIRED_TARGET_FIELDS
        for f in required:
            if f not in entry:
                errors.append(f"{target_id}: missing field {f!r}")
        known = set(required) | set(OPTIONAL_EXCLUDED_FIELDS if role == "excluded" else OPTIONAL_TARGET_FIELDS)
        unknown_fields = sorted(set(entry) - known)
        if unknown_fields:
            errors.append(f"{target_id}: unknown fields {unknown_fields} (misspelt?)")
        if not ID_PATTERN.match(target_id) or not target_id.startswith(ID_PREFIX[role]):
            errors.append(f"{target_id}: id must look like {ID_PREFIX[role]}<n>[a-z]")
        if target_id in seen:
            errors.append(f"{target_id}: duplicate id")
        seen.add(target_id)
        if entry.get("provenance") not in PROVENANCE_WORDS:
            errors.append(f"{target_id}: provenance {entry.get('provenance')!r} not in {PROVENANCE_WORDS}")
        if entry.get("generation") not in GENERATIONS:
            errors.append(f"{target_id}: generation {entry.get('generation')!r} not in {GENERATIONS}")
        if not _helper_as_tuple(entry.get("source")):
            errors.append(f"{target_id}: source must name at least one source key")
        unit = entry.get("unit")
        try:
            helper_parse_unit(unit)
        except ValueError as exc:
            errors.append(f"{target_id}: {exc}")
        data_points = entry.get("data_points")
        if not isinstance(data_points, list) or not all(isinstance(d, str) and "/" in d for d in data_points):
            errors.append(f"{target_id}: data_points must be a list of 'dataset/item' strings")
        elif len(set(data_points)) != len(data_points):
            errors.append(f"{target_id}: duplicate data_points")
        if role == "excluded":
            if entry.get("category") not in EXCLUDED_CATEGORIES:
                errors.append(f"{target_id}: category {entry.get('category')!r} not in {EXCLUDED_CATEGORIES}")
            if not str(entry.get("reason", "")).strip():
                errors.append(f"{target_id}: reason must not be empty")
            continue
        # calibration / validation / bounds entries
        if PURPOSE_FIELD[role] not in entry:
            errors.append(f"{target_id}: missing field {PURPOSE_FIELD[role]!r}")
        status = entry.get("status")
        if status not in STATUSES:
            errors.append(f"{target_id}: status {status!r} not in {STATUSES}")
        kind = entry.get("kind")
        if kind not in KINDS:
            errors.append(f"{target_id}: kind {kind!r} not in {KINDS}")
        else:
            errors.extend(_validation_value_shape(target_id, kind, entry.get("value"), entry.get("sigma"), str(status)))
        if isinstance(unit, str):
            errors.extend(_validation_quantity_unit_errors(target_id, str(entry.get("quantity", "")), unit))
        if unit == "none":
            errors.append(f"{target_id}: unit 'none' is allowed only in excluded.yaml")
        if unit == "mixed":
            val = entry.get("value")
            if kind != "set" or not isinstance(val, Mapping):
                errors.append(f"{target_id}: unit 'mixed' is allowed only for kind set")
            else:
                for key in val:
                    last = str(key).rsplit("_", 1)[-1]
                    if last not in _UNIT_FACTORS and last not in _SPECIAL_UNITS:
                        errors.append(f"{target_id}: with unit 'mixed' every key must end in a unit token ({key!r})")
        sigma = entry.get("sigma")
        if sigma is not None and (not _helper_numbers(sigma) or any(s < 0 for s in _helper_numbers(sigma))):
            errors.append(f"{target_id}: sigma must be null or non-negative numbers")
        conditions = entry.get("conditions")
        if not isinstance(conditions, Mapping):
            errors.append(f"{target_id}: conditions must be a mapping")
        else:
            bad = set(conditions) - CONDITION_KEYS
            if bad:
                errors.append(f"{target_id}: unknown condition keys {sorted(bad)}")
            if "port" in conditions and conditions["port"] not in PORTS:
                errors.append(f"{target_id}: port {conditions['port']!r} not in {PORTS}")
            if "loop" in conditions and conditions["loop"] not in LOOPS:
                errors.append(f"{target_id}: loop {conditions['loop']!r} not in {LOOPS}")
            if "t_reference" in conditions and conditions["t_reference"] not in T_REFERENCES:
                errors.append(f"{target_id}: t_reference {conditions['t_reference']!r} not in {T_REFERENCES}")
            missing = [k for k in REQUIRED_CONDITION_KEYS if k not in conditions]
            if not any(k in conditions for k in HEATER_CONDITION_KEYS):
                missing.append("heater_v|heater_code")
            if missing:
                errors.append(f"{target_id}: conditions lack {missing} (use null when not printed)")
        if entry.get("provenance") == "read-off":
            readoff = entry.get("readoff")
            if not isinstance(readoff, Mapping) or any(not str(readoff.get(k, "")).strip() for k in READOFF_KEYS):
                errors.append(f"{target_id}: a read-off entry needs readoff {{{', '.join(READOFF_KEYS)}}} (who digitized "
                            "it, the image, the method and the crop)")
        if entry.get("replica") not in REPLICA_NAMES:
            errors.append(f"{target_id}: replica {entry.get('replica')!r} not in REPLICA_NAMES")
        if not isinstance(entry.get("replica_args", {}), Mapping):
            errors.append(f"{target_id}: replica_args must be a mapping")
        errors.extend(_validation_tolerance(target_id, entry.get("tolerance"), str(status)))
        if role == "bounds" and kind not in ("inequality", "band"):
            errors.append(f"{target_id}: a bound must be of kind inequality or band")
        if status == "deferred" and not entry.get("blocked_by"):
            errors.append(f"{target_id}: a deferred entry must list blocked_by")
        if role == "calibration" and status == "cross_check":
            errors.append(f"{target_id}: cross_check entries belong in validation.yaml")
        if not isinstance(entry.get("rechecked", True), bool):
            errors.append(f"{target_id}: rechecked must be true or false")
    return errors


# a `Target` from one YAML entry of a target file.
def _assembly_target_from_entry(
    role: str,
    e: Mapping[str, Any],
) -> Target:
    return Target(
        id=str(e["id"]), role=role, quantity=str(e["quantity"]), description=str(e["description"]),
        kind=str(e["kind"]), value=e["value"], unit=str(e["unit"]), sigma=e.get("sigma"),
        conditions=dict(e.get("conditions") or {}), generation=str(e["generation"]),
        source=_helper_as_tuple(e["source"]), locator=str(e["locator"]), provenance=str(e["provenance"]),
        replica=str(e["replica"]), replica_args=dict(e.get("replica_args") or {}),
        tolerance=dict(e["tolerance"]), status=str(e["status"]), data_points=_helper_as_tuple(e["data_points"]),
        uses=_helper_as_tuple(e.get("uses")), rechecked=e.get("rechecked"), raw=dict(e),
    )


# load the entries of one target file ("calibration", "validation" or "bounds").
# with `check` the file is validated with `validation_schema_errors` and a `TargetSchemaError` lists every problem.
# Code under `mrm/calibration` must call this only with `role="calibration"` (or use `io_load_calibration_targets`).
# the isolation test enforces that statically.
def io_load_targets(
    role: str,
    *,
    root: Path | None = None,
    check: bool = True,
) -> tuple[Target, ...]:
    if role not in TARGET_ROLES:
        raise ValueError(f"load_targets: role must be one of {TARGET_ROLES}, got {role!r}")
    doc = io_read_raw(role, root)
    if check:
        errs = validation_schema_errors(role, doc)
        if errs:
            raise TargetSchemaError(f"{role}.yaml:\n  " + "\n  ".join(errs))
    return tuple(_assembly_target_from_entry(role, e) for e in doc["targets"])


# the calibration targets — the only target file that mrm/calibration may read.
# `active_only` drops entries whose status is not "active" (for example CAL-12d, unverified).
def io_load_calibration_targets(
    root: Path | None = None,
    *,
    active_only: bool = False,
) -> tuple[Target, ...]:
    targets = io_load_targets("calibration", root=root)
    return tuple(t for t in targets if t.status == "active") if active_only else targets


# load excluded.yaml (published numbers that are neither fitted nor scored, with reasons).
def io_load_excluded(
    root: Path | None = None,
    *,
    check: bool = True,
) -> tuple[ExcludedItem, ...]:
    doc = io_read_raw("excluded", root)
    if check:
        errs = validation_schema_errors("excluded", doc)
        if errs:
            raise TargetSchemaError("excluded.yaml:\n  " + "\n  ".join(errs))
    return tuple(
        ExcludedItem(id=str(e["id"]), quantity=str(e["quantity"]), value=e["value"], unit=str(e["unit"]),
                     generation=str(e["generation"]), source=_helper_as_tuple(e["source"]), locator=str(e["locator"]),
                     provenance=str(e["provenance"]), category=str(e["category"]), origin=str(e["origin"]),
                     reason=str(e["reason"]), data_points=_helper_as_tuple(e["data_points"]), raw=dict(e))
        for e in doc["excluded"])


# load all four files (for the report and the tests. never for mrm/calibration).
# with `check` the cross-file split rules of `validation_split_errors` are enforced as well.
def io_load_all(
    root: Path | None = None,
    *,
    check: bool = True,
) -> dict[str, tuple]:
    out: dict[str, tuple] = {r: io_load_targets(r, root=root, check=check) for r in TARGET_ROLES}
    out["excluded"] = io_load_excluded(root, check=check)
    if check:
        errs = validation_split_errors(out)
        if errs:
            raise TargetSchemaError("target split:\n  " + "\n  ".join(errs))
    return out


# errors against the cross-file rules of the split (empty when the split is clean).
# 1.
# Ids are unique across all four files.
# 2.
# no data point of a calibration entry is tested by a validation or bound entry (deferred entries are exempt, but must list the calibration ids that block them in `blocked_by`).
# 3.
# no excluded data point appears in any other file.
# 4.
# `uses` and `blocked_by` name existing calibration ids.
def validation_split_errors(sets: Mapping[str, Sequence[Any]]) -> list[str]:
    errs: list[str] = []
    ids: dict[str, str] = {}
    for role in ROLES:
        for t in sets.get(role, ()):
            if t.id in ids:
                errs.append(f"{t.id}: id appears in both {ids[t.id]} and {role}")
            ids[t.id] = role
    cal = {t.id: t for t in sets.get("calibration", ())}
    cal_points: dict[str, str] = {}
    for t in cal.values():
        for d in t.data_points:
            cal_points.setdefault(d, t.id)
    for role in HELD_OUT_ROLES:
        for t in sets.get(role, ()):
            blocked = _helper_as_tuple(t.raw.get("blocked_by"))
            for d in t.data_points:
                if d in cal_points:
                    if t.status == "deferred":
                        if cal_points[d] not in blocked:
                            errs.append(f"{t.id}: shares {d} with {cal_points[d]}, which is not in blocked_by")
                    else:
                        errs.append(f"{t.id}: data point {d} is also calibration data ({cal_points[d]})")
            for u in t.uses + blocked:
                if u not in cal:
                    errs.append(f"{t.id}: uses/blocked_by {u!r} is not a calibration id")
    for t in cal.values():
        for u in t.uses:
            if u not in cal:
                errs.append(f"{t.id}: uses {u!r} is not a calibration id")
    other_points: dict[str, str] = {}
    for role in TARGET_ROLES:
        for t in sets.get(role, ()):
            for d in t.data_points:
                other_points.setdefault(d, t.id)
    seen_exc: dict[str, str] = {}
    for x in sets.get("excluded", ()):
        for d in x.data_points:
            if d in other_points:
                errs.append(f"{x.id}: excluded data point {d} is used by {other_points[d]}")
            if d in seen_exc:
                errs.append(f"{x.id}: data point {d} also excluded by {seen_exc[d]}")
            seen_exc[d] = x.id
    return errs


# freezing
FROZEN_BEGIN = "<!-- frozen-targets:begin"
FROZEN_END = "<!-- frozen-targets:end -->"
# one table row of the frozen-targets block - | <file> | `<sha256>` | <ISO date> |
_HEADER_ROW = re.compile(r"^\|\s*(\S+?)\s*\|\s*`?([0-9a-f]{64})`?\s*\|\s*(\d{4}-\d{2}-\d{2})\s*\|\s*$")


# sha256 (hex) of the bytes of one target file, with CRLF line ends normalized to LF.
# Any other byte change, a comment included, is a re-freeze.
# the CRLF normalization only keeps a checkout with `core.autocrlf` (Windows) from reporting a false change.
# for an LF file the hash equals the raw-byte hash.
def io_file_sha256(
    role: str,
    root: Path | None = None,
) -> str:
    return hashlib.sha256(io_targets_path(role, root).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# the machine-readable header block of docs/VALIDATION.md for the held-out files, frozen on `date`.
def io_frozen_header_block(
    date: str,
    root: Path | None = None,
) -> str:
    lines = [
        f"{FROZEN_BEGIN} (owned by the target split; the report generator must copy this block verbatim) -->",
        "| file | sha256 | frozen on |",
        "|---|---|---|",
    ]
    for role in FROZEN_ROLES:
        lines.append(f"| mrm/validation/targets/{role}.yaml | `{io_file_sha256(role, root)}` | {date} |")
    lines.append(FROZEN_END)
    return "\n".join(lines)


# parse the frozen-targets block of docs/VALIDATION.md — {file basename — (sha256, date)}.
def io_read_frozen_header(path: Path | None = None) -> dict[str, tuple[str, str]]:
    text = (Path(path) if path is not None else DOC_VALIDATION).read_text(encoding="utf-8")
    start = text.find(FROZEN_BEGIN)
    end = text.find(FROZEN_END)
    if start < 0 or end < 0 or end < start:
        raise TargetSchemaError("docs/VALIDATION.md has no frozen-targets block")
    out: dict[str, tuple[str, str]] = {}
    for line in text[start:end].splitlines():
        m = _HEADER_ROW.match(line.strip())
        if m:
            out[Path(m.group(1)).name] = (m.group(2), m.group(3))
    return out


# compare the sha256 of the frozen files with the header of docs/VALIDATION.md.
def validation_header_errors(
    doc_path: Path | None = None,
    root: Path | None = None,
) -> list[str]:
    try:
        header = io_read_frozen_header(doc_path)
    except (OSError, TargetSchemaError) as exc:
        return [str(exc)]
    errs = []
    for role in FROZEN_ROLES:
        name = f"{role}.yaml"
        if name not in header:
            errs.append(f"docs/VALIDATION.md header has no row for {name}")
            continue
        actual = io_file_sha256(role, root)
        if header[name][0] != actual:
            errs.append(f"{name}: sha256 {actual} differs from the frozen {header[name][0]} "
                        f"({header[name][1]}); a change to a held-out file is a re-freeze (README.md)")
    return errs


# CLI
# `check` — schema, split, frozen hashes and isolation scan (exit 1 on any error).
# `header [date]` — print the frozen-targets block for docs/VALIDATION.md (a re-freeze. see README.md).
def io_run_targets_command(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "check"
    if cmd == "header":
        date = args[1] if len(args) > 1 else None
        if date is None:
            date = str(io_read_raw("validation").get("frozen_on"))
        print(io_frozen_header_block(date))
        return 0
    if cmd != "check":
        print('``check`` — schema, split, frozen hashes and isolation scan (exit 1 on any error).\n    ``header [date]`` — print the frozen-targets block for docs/VALIDATION.md (a re-freeze. see README.md).')
        return 2
    errs: list[str] = []
    for role in ROLES:
        errs.extend(validation_schema_errors(role, io_read_raw(role)))
    if not errs:
        errs.extend(validation_split_errors(io_load_all(check=False)))
    errs.extend(validation_header_errors())
    errs.extend(validation_calibration_isolation())
    for e in errs:
        print("ERROR", e)
    if not errs:
        counts = {r: len(v) for r, v in io_load_all().items()}
        print("targets OK:", ", ".join(f"{k} {v}" for k, v in counts.items()))
    return 1 if errs else 0


if __name__ == "__main__":
    raise SystemExit(io_run_targets_command())
