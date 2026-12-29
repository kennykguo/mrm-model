# load declared targets, check their separation, and score replica predictions.
# the target files have four roles — calibration values may be fitted, validation values are held out, bounds are necessary operating conditions, and excluded values are neither fitted nor scored.
# `io_load_all` checks all four.
# calibration code must use `io_load_calibration_targets` only.
# held-out files have frozen hashes in docs/results/HARDWARE-COMPARISON.md.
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
from mrm.validation.target_measurements.entry_checks import (
    TOLERANCE_KEYS,
    TOLERANCE_KINDS,
    _helper_numbers,
    _validation_quantity_unit_errors,
    _validation_tolerance,
    _validation_value_shape,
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
DOC_VALIDATION = REPO_DIR / "docs/results/HARDWARE-COMPARISON.md"
SOURCES_YAML = PACKAGE_DIR / "params" / "sources.yaml"

# closed sets
SCHEMA_ID = "mrm.validation.targets/1"              # the ``schema:`` value of every target file
ROLES = ("calibration", "validation", "bounds", "excluded")     # one file per role - <role>.yaml
TARGET_ROLES = ("calibration", "validation", "bounds")          # files whose entries are Targets
HELD_OUT_ROLES = ("validation", "bounds")                       # files that mrm/calibration must never read
FROZEN_ROLES = HELD_OUT_ROLES                     # files whose sha256 is in the docs/results/HARDWARE-COMPARISON.md header
ID_PREFIX = {"calibration": "CAL-", "validation": "VAL-", "bounds": "BND-", "excluded": "EXC-"}
ID_PATTERN = re.compile(r"^(CAL|VAL|BND|EXC)-(\d+)([a-z]?)$")   # for example CAL-3a - prefix, number, sub-letter

# Provenance words, ranked from strongest to weakest (docs/reference/ARCHITECTURE.md, 'Units, naming, provenance'), then derived, override and private.
# GENERATIONS - the product generation or source family of a number.
PROVENANCE_WORDS = ("printed", "read-off", "calibrated", "inferred", "solver", "literature", "assumed",
                    "derived", "override", "private")
GENERATIONS = ("LIGHTMATTER_2025", "LIGHTMATTER_2026", "EVK100", "L20", "M1000", "Guide", "OCP", "OCI", "GF", "PAT", "none")
STATUSES = ("active", "deferred", "unverified", "cross_check")
KINDS = ("scalar", "interval", "curve", "set", "parametric", "contour_offsets", "inequality", "band")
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


# reading
# path of the YAML file of one role ("calibration", "validation", "bounds", "excluded").
def io_targets_path(
    role: str,  # role = role (1) - target file role, one of ROLES - type str
    root: Path | None = None,  # root = folder (1) - directory holding the target files, or None for the package targets folder - type Path or None
) -> Path:  # return = path (1) - YAML file of the role - type Path
    # an unknown role has no target file.
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}; expected one of {ROLES}")
    # without root, the role file is read from the package targets folder.
    return (Path(root) if root is not None else TARGETS_DIR) / f"{role}.yaml"


# parse one target file with `yaml.safe_load` and return the document mapping.
def io_read_raw(
    role: str,  # role = role (1) - file role, one of ROLES - type str
    root: Path | None = None,  # root = folder (1) - directory holding the target files, or None for the package targets folder - type Path or None
) -> dict[str, Any]:  # return = document (1) - top-level mapping of the YAML file - type dict[str, Any]
    # safe_load builds plain data and does not construct arbitrary Python objects from the file.
    with io_targets_path(role, root).open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    # every target file is a mapping of its schema, role, freeze date and entries.
    if not isinstance(doc, dict):
        raise TargetSchemaError(f"{role}.yaml: top level must be a mapping")
    return doc


# a YAML string-or-list field as a tuple of strings (None -> ()).
def _helper_as_tuple(
    x: Any,  # x = field (1) - YAML string, list of strings or None - type str, list or None
) -> tuple[str, ...]:  # return = items (1) - field items as strings, empty for None - type tuple[str, ...]
    # an absent field has no items.
    if x is None:
        return ()
    # a single string is one item, not a sequence of characters.
    if isinstance(x, str):
        return (x,)
    return tuple(str(v) for v in x)


# check one parsed target file against the schema.
# returns a list of messages (empty when valid).
def validation_schema_errors(
    role: str,  # role = role (1) - file role, one of ROLES - type str
    doc: Mapping[str, Any],  # doc = document (1) - parsed YAML mapping of the file - type Mapping[str, Any]
) -> list[str]:  # return = errors (1) - one message per schema problem, empty when valid - type list[str]
    errors: list[str] = []
    # every target file declares the schema id whose rules are checked here.
    if doc.get("schema") != SCHEMA_ID:
        errors.append(f"{role}: schema must be {SCHEMA_ID!r}")
    # the role field must agree with the file being read.
    if doc.get("role") != role:
        errors.append(f"{role}: role field is {doc.get('role')!r}")
    # frozen_on records the freeze date as an ISO date.
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(doc.get("frozen_on", ""))):
        errors.append(f"{role}: frozen_on must be an ISO date string")
    # excluded.yaml lists its entries under excluded, and the target files list theirs under targets.
    list_key = "excluded" if role == "excluded" else "targets"
    entries = doc.get(list_key)
    # a file without entries has nothing to check, so the per-entry rules are skipped.
    if not isinstance(entries, list) or not entries:
        return errors + [f"{role}: {list_key} must be a non-empty list"]
    seen: set[str] = set()
    # check each entry and collect every problem rather than stopping at the first.
    for i, entry in enumerate(entries):
        # a non-mapping entry has no fields to check.
        if not isinstance(entry, Mapping):
            errors.append(f"{role}[{i}]: entry must be a mapping")
            # the remaining field rules need a mapping, so move to the next entry.
            continue
        target_id = str(entry.get("id", f"{role}[{i}]"))
        # excluded entries have their own required fields.
        required = REQUIRED_EXCLUDED_FIELDS if role == "excluded" else REQUIRED_TARGET_FIELDS
        for f in required:
            # every required field must be present, even when its value is null.
            if f not in entry:
                errors.append(f"{target_id}: missing field {f!r}")
        # the allowed fields are the required ones plus the role's optional ones.
        known = set(required) | set(OPTIONAL_EXCLUDED_FIELDS if role == "excluded" else OPTIONAL_TARGET_FIELDS)
        unknown_fields = sorted(set(entry) - known)
        # a misspelt field would otherwise be ignored silently and drop a split check.
        if unknown_fields:
            errors.append(f"{target_id}: unknown fields {unknown_fields} (misspelt?)")
        # ids follow the role's prefix, a number and an optional sub-letter, such as CAL-3a.
        if not ID_PATTERN.match(target_id) or not target_id.startswith(ID_PREFIX[role]):
            errors.append(f"{target_id}: id must look like {ID_PREFIX[role]}<n>[a-z]")
        # ids must be unique within the file.
        if target_id in seen:
            errors.append(f"{target_id}: duplicate id")
        seen.add(target_id)
        # provenance must use one of the ranked provenance words.
        if entry.get("provenance") not in PROVENANCE_WORDS:
            errors.append(f"{target_id}: provenance {entry.get('provenance')!r} not in {PROVENANCE_WORDS}")
        # generation must be one of the known product generations or source families.
        if entry.get("generation") not in GENERATIONS:
            errors.append(f"{target_id}: generation {entry.get('generation')!r} not in {GENERATIONS}")
        # every entry names at least one key of mrm/params/sources.yaml.
        if not _helper_as_tuple(entry.get("source")):
            errors.append(f"{target_id}: source must name at least one source key")
        unit = entry.get("unit")
        # the unit must parse in the key-suffix grammar.
        try:
            helper_parse_unit(unit)
        except ValueError as exc:
            # a parse error becomes a schema message for this entry.
            errors.append(f"{target_id}: {exc}")
        data_points = entry.get("data_points")
        # data_points are dataset/item identifiers used for the overlap rule.
        if not isinstance(data_points, list) or not all(isinstance(d, str) and "/" in d for d in data_points):
            errors.append(f"{target_id}: data_points must be a list of 'dataset/item' strings")
        # each published datum appears once in an entry's data_points.
        elif len(set(data_points)) != len(data_points):
            errors.append(f"{target_id}: duplicate data_points")
        if role == "excluded":
            # an excluded entry needs a known category.
            if entry.get("category") not in EXCLUDED_CATEGORIES:
                errors.append(f"{target_id}: category {entry.get('category')!r} not in {EXCLUDED_CATEGORIES}")
            # every excluded number records why it is neither fitted nor scored.
            if not str(entry.get("reason", "")).strip():
                errors.append(f"{target_id}: reason must not be empty")
            # the remaining rules apply only to calibration, validation and bound entries.
            continue
        # calibration / validation / bounds entries
        if PURPOSE_FIELD[role] not in entry:
            errors.append(f"{target_id}: missing field {PURPOSE_FIELD[role]!r}")
        status = entry.get("status")
        # the status decides whether a comparison is scored.
        if status not in STATUSES:
            errors.append(f"{target_id}: status {status!r} not in {STATUSES}")
        kind = entry.get("kind")
        # the kind decides which value shape the entry needs.
        if kind not in KINDS:
            errors.append(f"{target_id}: kind {kind!r} not in {KINDS}")
        else:
            # a known kind has its value and sigma checked against that shape.
            errors.extend(_validation_value_shape(target_id, kind, entry.get("value"), entry.get("sigma"), str(status)))
        # a quantity name that ends in a unit token must end in the entry's own unit.
        if isinstance(unit, str):
            errors.extend(_validation_quantity_unit_errors(target_id, str(entry.get("quantity", "")), unit))
        # none is a unit value allowed only in excluded.yaml.
        if unit == "none":
            errors.append(f"{target_id}: unit 'none' is allowed only in excluded.yaml")
        if unit == "mixed":
            # mixed is allowed only for a set whose keys end in their own units.
            val = entry.get("value")
            # a mixed unit needs a set mapping whose keys carry the units.
            if kind != "set" or not isinstance(val, Mapping):
                errors.append(f"{target_id}: unit 'mixed' is allowed only for kind set")
            else:
                # each key must end in a unit token.
                for key in val:
                    last = str(key).rsplit("_", 1)[-1]
                    # a key without a unit suffix leaves the unit of its value unknown.
                    if last not in _UNIT_FACTORS and last not in _SPECIAL_UNITS:
                        errors.append(f"{target_id}: with unit 'mixed' every key must end in a unit token ({key!r})")
        sigma = entry.get("sigma")
        # sigma is null or non-negative standard deviations in the entry's unit.
        if sigma is not None and (not _helper_numbers(sigma) or any(s < 0 for s in _helper_numbers(sigma))):
            errors.append(f"{target_id}: sigma must be null or non-negative numbers")
        conditions = entry.get("conditions")
        # conditions must be a mapping of condition keys.
        if not isinstance(conditions, Mapping):
            errors.append(f"{target_id}: conditions must be a mapping")
        else:
            # only the known measurement condition keys may appear.
            bad = set(conditions) - CONDITION_KEYS
            # a key outside CONDITION_KEYS names no known measurement condition.
            if bad:
                errors.append(f"{target_id}: unknown condition keys {sorted(bad)}")
            # port must be one of the known optical ports.
            if "port" in conditions and conditions["port"] not in PORTS:
                errors.append(f"{target_id}: port {conditions['port']!r} not in {PORTS}")
            # loop states whether the control loop was open or closed.
            if "loop" in conditions and conditions["loop"] not in LOOPS:
                errors.append(f"{target_id}: loop {conditions['loop']!r} not in {LOOPS}")
            # t_reference states where the temperature was measured.
            if "t_reference" in conditions and conditions["t_reference"] not in T_REFERENCES:
                errors.append(f"{target_id}: t_reference {conditions['t_reference']!r} not in {T_REFERENCES}")
            missing = [k for k in REQUIRED_CONDITION_KEYS if k not in conditions]
            # the heater drive is stated as either heater_v or heater_code.
            if not any(k in conditions for k in HEATER_CONDITION_KEYS):
                missing.append("heater_v|heater_code")
            # a missing condition must be stated as null so that its absence is a decision, not an omission.
            if missing:
                errors.append(f"{target_id}: conditions lack {missing} (use null when not printed)")
        if entry.get("provenance") == "read-off":
            # a read-off entry records who digitized it, the image, the method and the crop.
            readoff = entry.get("readoff")
            # not recorded is an allowed value, but each readoff field must be non-empty.
            if not isinstance(readoff, Mapping) or any(not str(readoff.get(k, "")).strip() for k in READOFF_KEYS):
                errors.append(f"{target_id}: a read-off entry needs readoff {{{', '.join(READOFF_KEYS)}}} (who digitized "
                            "it, the image, the method and the crop)")
        # the replica must be one of the protocol functions in replicas.py.
        if entry.get("replica") not in REPLICA_NAMES:
            errors.append(f"{target_id}: replica {entry.get('replica')!r} not in REPLICA_NAMES")
        # replica_args holds the arguments of the replica as a mapping.
        if not isinstance(entry.get("replica_args", {}), Mapping):
            errors.append(f"{target_id}: replica_args must be a mapping")
        errors.extend(_validation_tolerance(target_id, entry.get("tolerance"), str(status)))
        # a bound is a necessary condition, expressed as an inequality or a band.
        if role == "bounds" and kind not in ("inequality", "band"):
            errors.append(f"{target_id}: a bound must be of kind inequality or band")
        # a deferred entry must name the calibration ids whose data it shares.
        if status == "deferred" and not entry.get("blocked_by"):
            errors.append(f"{target_id}: a deferred entry must list blocked_by")
        # a cross_check compares solver against solver, so it belongs with the reported validation entries.
        if role == "calibration" and status == "cross_check":
            errors.append(f"{target_id}: cross_check entries belong in validation.yaml")
        # rechecked records whether the research re-read the source, so it is a boolean.
        if not isinstance(entry.get("rechecked", True), bool):
            errors.append(f"{target_id}: rechecked must be true or false")
    return errors


# a `Target` from one YAML entry of a target file.
def _assembly_target_from_entry(
    role: str,  # role = role (1) - file role of the entry - type str
    e: Mapping[str, Any],  # e = entry (1) - one YAML entry of a target file - type Mapping[str, Any]
) -> Target:  # return = target (1) - immutable record of the entry - type Target
    # copy every field into the record, with absent optional fields empty or None and raw keeping the full mapping.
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
    role: str,  # role = role (1) - target file role, one of TARGET_ROLES - type str
    *,
    root: Path | None = None,  # root = folder (1) - directory holding the target files, or None for the package targets folder - type Path or None
    check: bool = True,  # check = check (1) - whether to validate the file against the schema first - type bool
) -> tuple[Target, ...]:  # return = targets (1) - entries of the file in file order - type tuple[Target, ...]
    # only calibration, validation and bounds files hold Target entries.
    if role not in TARGET_ROLES:
        raise ValueError(f"load_targets: role must be one of {TARGET_ROLES}, got {role!r}")
    doc = io_read_raw(role, root)
    if check:
        # with check, every schema problem is collected before any entry is built.
        errs = validation_schema_errors(role, doc)
        # a schema error stops the load and lists every problem.
        if errs:
            raise TargetSchemaError(f"{role}.yaml:\n  " + "\n  ".join(errs))
    return tuple(_assembly_target_from_entry(role, e) for e in doc["targets"])


# the calibration targets — the only target file that mrm/calibration may read.
# `active_only` drops entries whose status is not "active" (for example CAL-12d, unverified).
def io_load_calibration_targets(
    root: Path | None = None,  # root = folder (1) - directory holding the target files, or None for the package targets folder - type Path or None
    *,
    active_only: bool = False,  # active_only = active only (1) - whether to drop entries whose status is not active - type bool
) -> tuple[Target, ...]:  # return = targets (1) - calibration entries in file order - type tuple[Target, ...]
    targets = io_load_targets("calibration", root=root)
    # active_only removes deferred, unverified and cross_check entries.
    return tuple(t for t in targets if t.status == "active") if active_only else targets


# load excluded.yaml (published numbers that are neither fitted nor scored, with reasons).
def io_load_excluded(
    root: Path | None = None,  # root = folder (1) - directory holding the target files, or None for the package targets folder - type Path or None
    *,
    check: bool = True,  # check = check (1) - whether to validate the file against the schema first - type bool
) -> tuple[ExcludedItem, ...]:  # return = excluded (1) - excluded entries in file order - type tuple[ExcludedItem, ...]
    doc = io_read_raw("excluded", root)
    if check:
        # with check, every schema problem is collected before any entry is built.
        errs = validation_schema_errors("excluded", doc)
        # a schema error stops the load and lists every problem.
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
    root: Path | None = None,  # root = folder (1) - directory holding the target files, or None for the package targets folder - type Path or None
    *,
    check: bool = True,  # check = check (1) - whether to validate each file and the cross-file split - type bool
) -> dict[str, tuple]:  # return = sets (1) - entries keyed by role for all four roles - type dict[str, tuple]
    out: dict[str, tuple] = {r: io_load_targets(r, root=root, check=check) for r in TARGET_ROLES}
    out["excluded"] = io_load_excluded(root, check=check)
    if check:
        # with check, the cross-file split rules are enforced as well.
        errs = validation_split_errors(out)
        # a split error stops the load and lists every problem.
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
def validation_split_errors(
    sets: Mapping[str, Sequence[Any]],  # sets = entries (1) - loaded entries keyed by role - type Mapping[str, Sequence[Any]]
) -> list[str]:  # return = errors (1) - one message per broken split rule, empty when the split is clean - type list[str]
    errs: list[str] = []
    ids: dict[str, str] = {}
    for role in ROLES:
        # rule 1 - ids are unique across all four files.
        for t in sets.get(role, ()):
            # an id already recorded breaks the uniqueness rule.
            if t.id in ids:
                errs.append(f"{t.id}: id appears in both {ids[t.id]} and {role}")
            ids[t.id] = role
    cal = {t.id: t for t in sets.get("calibration", ())}
    cal_points: dict[str, str] = {}
    for t in cal.values():
        # record the first calibration entry that uses each data point.
        for d in t.data_points:
            cal_points.setdefault(d, t.id)
    for role in HELD_OUT_ROLES:
        # rule 2 - held-out entries must not test calibration data points.
        for t in sets.get(role, ()):
            blocked = _helper_as_tuple(t.raw.get("blocked_by"))
            for d in t.data_points:
                # a shared data point is allowed only for a deferred entry blocked by that calibration id.
                if d in cal_points:
                    # a deferred entry may share data with the calibration ids it lists in blocked_by.
                    if t.status == "deferred":
                        # a shared point whose calibration id is not listed breaks rule 2.
                        if cal_points[d] not in blocked:
                            errs.append(f"{t.id}: shares {d} with {cal_points[d]}, which is not in blocked_by")
                    else:
                        # an active, unverified or cross_check entry may not test calibration data.
                        errs.append(f"{t.id}: data point {d} is also calibration data ({cal_points[d]})")
            for u in t.uses + blocked:
                # rule 4 - every id in uses and blocked_by must be a calibration id.
                if u not in cal:
                    errs.append(f"{t.id}: uses/blocked_by {u!r} is not a calibration id")
    for t in cal.values():
        # rule 4 also applies to the uses of calibration entries.
        for u in t.uses:
            # a uses id outside calibration.yaml breaks rule 4.
            if u not in cal:
                errs.append(f"{t.id}: uses {u!r} is not a calibration id")
    other_points: dict[str, str] = {}
    for role in TARGET_ROLES:
        # rule 3 checks excluded points against every fitted or tested entry.
        for t in sets.get(role, ()):
            # record the first entry that uses each data point.
            for d in t.data_points:
                other_points.setdefault(d, t.id)
    seen_exc: dict[str, str] = {}
    for x in sets.get("excluded", ()):
        # rule 3 - no excluded data point appears in any other file.
        for d in x.data_points:
            # an excluded point used by a target entry breaks rule 3.
            if d in other_points:
                errs.append(f"{x.id}: excluded data point {d} is used by {other_points[d]}")
            # each excluded data point has one home in excluded.yaml.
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
    role: str,  # role = role (1) - file role, one of ROLES - type str
    root: Path | None = None,  # root = folder (1) - directory holding the target files, or None for the package targets folder - type Path or None
) -> str:  # return = hash (1) - hex sha256 of the file bytes with CRLF read as LF - type str
    return hashlib.sha256(io_targets_path(role, root).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# the machine-readable header block of docs/results/HARDWARE-COMPARISON.md for the held-out files, frozen on `date`.
def io_frozen_header_block(
    date: str,  # date = date (1) - ISO freeze date written in each row - type str
    root: Path | None = None,  # root = folder (1) - directory holding the target files, or None for the package targets folder - type Path or None
) -> str:  # return = block (1) - Markdown frozen-targets block for docs/results/HARDWARE-COMPARISON.md - type str
    lines = [
        f"{FROZEN_BEGIN} (owned by the target split; the report generator must copy this block verbatim) -->",
        "| file | sha256 | frozen on |",
        "|---|---|---|",
    ]
    # one row per held-out file records its hash and freeze date.
    for role in FROZEN_ROLES:
        lines.append(f"| mrm/validation/targets/{role}.yaml | `{io_file_sha256(role, root)}` | {date} |")
    lines.append(FROZEN_END)
    return "\n".join(lines)


# parse the frozen-targets block of docs/results/HARDWARE-COMPARISON.md — {file basename — (sha256, date)}.
def io_read_frozen_header(
    path: Path | None = None,  # path = document (1) - Markdown file holding the block, or None for docs/results/HARDWARE-COMPARISON.md - type Path or None
) -> dict[str, tuple[str, str]]:  # return = header (1) - sha256 and freeze date keyed by file basename - type dict[str, tuple[str, str]]
    # without a path, read the frozen block of docs/results/HARDWARE-COMPARISON.md.
    text = (Path(path) if path is not None else DOC_VALIDATION).read_text(encoding="utf-8")
    start = text.find(FROZEN_BEGIN)
    end = text.find(FROZEN_END)
    # the block must exist with its begin marker before its end marker.
    if start < 0 or end < 0 or end < start:
        raise TargetSchemaError("docs/results/HARDWARE-COMPARISON.md has no frozen-targets block")
    out: dict[str, tuple[str, str]] = {}
    # the hashes are table rows between the two markers.
    for line in text[start:end].splitlines():
        m = _HEADER_ROW.match(line.strip())
        # header and separator lines do not match the row pattern and are skipped.
        if m:
            out[Path(m.group(1)).name] = (m.group(2), m.group(3))
    return out


# compare the sha256 of the frozen files with the header of docs/results/HARDWARE-COMPARISON.md.
def validation_header_errors(
    doc_path: Path | None = None,  # doc_path = document (1) - Markdown file holding the frozen block, or None for docs/results/HARDWARE-COMPARISON.md - type Path or None
    root: Path | None = None,  # root = folder (1) - directory holding the target files, or None for the package targets folder - type Path or None
) -> list[str]:  # return = errors (1) - one message per missing row or changed hash, empty when the frozen files match - type list[str]
    # a missing document or block is the only error to report.
    try:
        header = io_read_frozen_header(doc_path)
    except (OSError, TargetSchemaError) as exc:
        # without a readable header there are no hashes to compare.
        return [str(exc)]
    errs = []
    # compare each frozen file with its row.
    for role in FROZEN_ROLES:
        name = f"{role}.yaml"
        # a frozen file without a row cannot be verified.
        if name not in header:
            errs.append(f"docs/results/HARDWARE-COMPARISON.md header has no row for {name}")
            # with no recorded hash there is nothing to compare for this file.
            continue
        actual = io_file_sha256(role, root)
        # any byte change other than CRLF line ends is a re-freeze.
        if header[name][0] != actual:
            errs.append(f"{name}: sha256 {actual} differs from the frozen {header[name][0]} "
                        f"({header[name][1]}); a change to a held-out file is a re-freeze (README.md)")
    return errs


# CLI
# `check` — schema, split, frozen hashes and isolation scan (exit 1 on any error).
# `header [date]` — print the frozen-targets block for docs/results/HARDWARE-COMPARISON.md (a re-freeze. see README.md).
def io_run_targets_command(
    argv: Sequence[str] | None = None,  # argv = arguments (1) - command words after the program name, or None for sys.argv - type Sequence[str] or None
) -> int:  # return = exit code (1) - 0 when clean, 1 for any error, 2 for an unknown command - type int
    # without argv, read the words after the program name.
    args = list(sys.argv[1:] if argv is None else argv)
    # with no command, run check.
    cmd = args[0] if args else "check"
    if cmd == "header":
        # header prints a new frozen block for a re-freeze, with an optional date argument.
        date = args[1] if len(args) > 1 else None
        if date is None:
            # without a date, the block uses the frozen_on date of validation.yaml.
            date = str(io_read_raw("validation").get("frozen_on"))
        print(io_frozen_header_block(date))
        # the header command only prints, so it succeeds here.
        return 0
    if cmd != "check":
        # an unknown command prints the usage and exits 2.
        print('``check`` — schema, split, frozen hashes and isolation scan (exit 1 on any error).\n    ``header [date]`` — print the frozen-targets block for docs/results/HARDWARE-COMPARISON.md (a re-freeze. see README.md).')
        # exit code 2 marks an invalid command, separate from failed checks.
        return 2
    errs: list[str] = []
    for role in ROLES:
        # check the schema of every role file first.
        errs.extend(validation_schema_errors(role, io_read_raw(role)))
    # building the entries for the split rules needs every required field, so they run only on schema-valid files.
    if not errs:
        errs.extend(validation_split_errors(io_load_all(check=False)))
    errs.extend(validation_header_errors())
    errs.extend(validation_calibration_isolation())
    # list every error so that all problems can be fixed in one pass.
    for e in errs:
        print("ERROR", e)
    # a clean run reports the entry count of each file.
    if not errs:
        counts = {r: len(v) for r, v in io_load_all().items()}
        print("targets OK:", ", ".join(f"{k} {v}" for k, v in counts.items()))
    # any error makes the command exit 1.
    return 1 if errs else 0


if __name__ == "__main__":
    raise SystemExit(io_run_targets_command())
