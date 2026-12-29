# serve the golden, bridge, and vectors commands registered through mrm.cli.PROVIDERS.
# mrm golden checks fixed-run metric snapshots.
# --update rewrites them and requires a reason.
# mrm bridge exchanges observations/actions with an external controller over the binary lockstep bridge.
# mrm vectors records/replays controller inputs and outputs and exports hex files for hardware tests.
# tests/golden/<preset>__<scenario>.npz stores metrics, not time traces.
# checks detect changes to the plant used to score earlier controller results.
# golden updates require a CHANGELOG entry containing the data hash's first 12 hex digits.
# case definitions and descriptions are serialized too.
# GOLDEN_CASES defines static, aggressor, and compressed-soak runs.
# all use lightmatter_2026_eight_ring_transmitter nominal parameters, seeds zero, one world, oracle lock codes, and settled thermal state.
# static and aggressor cases run open loop, pi_lock_c, and FxpPi.
# the compressed soak runs pi_lock_c only, matching the A4 convergence certificate for that plant, controller, starting state, and world.
# integer/bool metrics and text must match exactly.
# floats use the tight rule in validation_compare_golden.
# non-finite values must match by type/sign, with NaN matching NaN.
# numerical refactors are expected to preserve results.
# even a last-bit change can alter closed-loop ADC decisions and trajectories.
# recorded environment versions help explain differences.
# never update goldens merely to hide a failure.
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

__all__ = ["assembly_register_control_commands", "GOLDEN_FORMAT", "CONFIG_SCENARIO", "GoldenRun", "GoldenCase", "GoldenData",
           "GOLDEN_CASES", "DEFAULT_RUN_KWARGS", "RTOL", "ATOL_SCALE", "io_golden_directory", "io_golden_path", "assembly_golden_case_data",
           "io_save_golden", "io_load_golden", "validation_compare_golden", "validation_check_golden", "io_update_golden", "helper_changelog_line",
           "io_changelog_path", "packing_flat_metrics", "io_data_sha256"]

GOLDEN_FORMAT = "mrm.golden/1"  # the format tag stored in every golden file
RTOL = 1e-9                      # relative tolerance of the float metrics (module comments, "Comparison")
ATOL_SCALE = 1e-12               # absolute tolerance, as a fraction of the reference metric's largest |value|
_A1_PERIOD_S = 0.1307            # mrm.scenarios.library.A1_PERIOD_S (read-off - checked in tests/golden)
_SOAK_CYCLE_S = 20.3 * 60        # mrm.scenarios.library.SOAK_CYCLE_S (read-off - checked in tests/golden)
_SOAK_COMPRESSION = 100.0        # experiments/check-thermal-soak.yaml - validation_compression_rates allows up to ~173 here
# GoldenCase.scenario value - the scenario of the case's config (mrm.scenarios.registry.assembly_scenario_from_config)
CONFIG_SCENARIO = "config"

# run options shared by every golden run (warm start - the oracle lock codes, settled thermal state)
DEFAULT_RUN_KWARGS: dict = {"uncertainty": "nominal", "variation": "off", "seeds": 0, "batch": 1,
                            "heater_code": "locked_steady_state", "settle": True}


# give each golden case its own mutable copy of the shared run settings.
def _assembly_golden_run_options() -> dict:  # return = options (1) - simulation keyword arguments for one case - type dict
    # copy the current defaults so a case can override options independently.
    return dict(DEFAULT_RUN_KWARGS)


# one controller of a case - `label` (key prefix in the file), `controller` (registry name or package.module:Class, None = open loop) and its parameters.
@dataclass(frozen=True)
class GoldenRun:
    label: str
    controller: str | None
    controller_params: dict = field(default_factory=dict)


# define a named golden metric snapshot and its runs.
# name is the file stem.
# preset and overrides create the config.
# scenario='config' uses its scenario section and signal defaults, including nominal ambient/bias.
# a registry scenario name instead uses only scenario_params, without config signal defaults.
# for lightmatter_2026_eight_ring_transmitter, config bias is 1.05 V.
# a registry scenario not driving bias leaves initial DAC code at 1.0 V.
# pending records why a case cannot run.
# list and skip it explicitly rather than dropping it.
@dataclass(frozen=True)
class GoldenCase:
    name: str
    preset: str
    scenario: str
    duration_s: float
    runs: tuple
    scenario_params: dict = field(default_factory=dict)
    overrides: tuple = ()
    run_kwargs: dict = field(default_factory=_assembly_golden_run_options)
    description: str = ""
    pending: str | None = None

    # JSON-serializable definition (stored in the file - a changed definition is reported by the check).
    def packing_case_definition(
        self: GoldenCase,  # self = case (mixed units) - chosen preset, scenario, duration and checks for a saved regression case - type GoldenCase
    ) -> dict:  # return = definition (mixed units) - case fields with runs and overrides as JSON-ready lists - type dict
        d = asdict(self)
        # run entries can already be plain dictionaries.
        d["runs"] = [asdict(r) if not isinstance(r, dict) else r for r in self.runs]
        d["overrides"] = list(self.overrides)
        return d


# the three controllers of the static and aggressor cases
_GOLDEN_RUNS = (GoldenRun("open_loop", None), GoldenRun("pi_lock_c", "pi_lock_c"),
                GoldenRun("fxp_pi", "mrm.control.fxp:FxpPi"))

# the definition of each case (descriptions included) is stored in its golden file, and the golden tests compare
# the two - change a case only with ``mrm golden --update``.
GOLDEN_CASES: dict[str, GoldenCase] = {
    "lightmatter_2026_eight_ring_transmitter__static": GoldenCase(
        name="lightmatter_2026_eight_ring_transmitter__static", preset="lightmatter_2026_eight_ring_transmitter", scenario="static", duration_s=20e-3, runs=_GOLDEN_RUNS,
        description="static lock: lightmatter_2026_eight_ring_transmitter nominal world, 25 degC, settled warm start at the locked-steady-state lock "
                    "codes"),
    "lightmatter_2026_eight_ring_transmitter__a1_slide10_aggressor": GoldenCase(
        name="lightmatter_2026_eight_ring_transmitter__a1_slide10_aggressor", preset="lightmatter_2026_eight_ring_transmitter", scenario="a1_slide10_aggressor",
        scenario_params={"phase_s": _A1_PERIOD_S / 2}, duration_s=_A1_PERIOD_S, runs=_GOLDEN_RUNS,
        description="the fast aggressor (07 D6): A1 slide-10 at the lightmatter_2026_eight_ring_transmitter default site, one period from the cool "
                    "minimum, settled warm start"),
    # run compression 100 from experiments/check-thermal-soak.yaml.
    # the certificate validates pi_lock_c on this plant, start, and world.
    # other controllers have no convergence certificate for this case.
    # the overrides reproduce the A4 config, start, worlds, and scenario.
    # controller.name records the selected controller, which the run passes directly.
    # at certificate creation, the plant and scenario fingerprints matched 8e979786... and 79d9c265....
    "lightmatter_2026_eight_ring_transmitter__soak_compressed": GoldenCase(
        name="lightmatter_2026_eight_ring_transmitter__soak_compressed", preset="lightmatter_2026_eight_ring_transmitter", scenario=CONFIG_SCENARIO,
        duration_s=_SOAK_CYCLE_S / _SOAK_COMPRESSION, runs=(GoldenRun("pi_lock_c", "pi_lock_c"),),
        overrides=("controller.name=pi_lock_c", "scenario.name=soak",
                   f"scenario.time_compression={_SOAK_COMPRESSION}", "sim.substep_policy=auto"),
        run_kwargs=dict(DEFAULT_RUN_KWARGS, score_from_s=0.005),
        description="the compressed soak (07 P0-10): one 20.3 min soak cycle 33 -> 108 -> 33 degC at time "
                    "compression 100 (12.18 s), auto substeps, settled warm start, pi_lock_c scored from 5 ms; the "
                    "c = 100 case of the A4 convergence experiment, which validated compression 100"),
}


# the content of a golden file - numeric metric arrays, text settings and metadata.
@dataclass
class GoldenData:
    arrays: dict
    text: dict
    meta: dict


# paths
# the repository root (the directory above the mrm package).
def _io_repository_root() -> Path:  # return = directory (1) - parent directory of the installed mrm package - type Path
    import mrm
    return Path(mrm.__file__).resolve().parents[1]


# `$MRM_GOLDEN_DIR` or `<repo>/tests/golden`.
def io_golden_directory() -> Path:  # return = directory (1) - golden directory from the environment or the repository - type Path
    env = os.environ.get("MRM_GOLDEN_DIR")
    # the environment variable overrides the repository golden directory.
    return Path(env) if env else _io_repository_root() / "tests" / "golden"


# the file of golden case `name` - `<directory or io_golden_directory()>/<name>.npz`.
def io_golden_path(
    name: str,  # name = case (1) - golden case name used as the file stem - type str
    directory: Path | str | None = None,  # directory = folder (1) - golden directory, or None for io_golden_directory() - type Path | str | None
) -> Path:  # return = file (1) - npz file of the case in the golden directory - type Path
    # the case name is the file stem inside the golden directory.
    return Path(directory or io_golden_directory()) / f"{name}.npz"


# docs/reference/CHANGELOG.md of the repository.
def io_changelog_path() -> Path:  # return = file (1) - changelog that records golden data hashes - type Path
    # the changelog lives under docs at the repository root.
    return _io_repository_root() / "docs/reference/CHANGELOG.md"


# data
# (numeric arrays, text values) of a nested metrics dict, keys joined with '/'.
def packing_flat_metrics(
    m: Mapping[str, Any],  # m = metrics (mixed units) - nested metrics mapping of one run - type Mapping[str, Any]
    prefix: str = "",  # prefix = key (1) - path prefix placed before every nested key - type str
) -> tuple[
    dict,  # return[0] = arrays (mixed units) - contiguous numeric arrays keyed by flattened metric path - type dict
    dict,  # return[1] = text (1) - None values, strings and JSON-encoded string or object arrays keyed by flattened metric path - type dict
]:
    arrays, text = {}, {}
    # flatten each entry under its prefixed key.
    for k, v in m.items():
        key = f"{prefix}{k}"
        # nested mappings recurse with this key as their prefix.
        if isinstance(v, Mapping):
            # a slash separates nested key levels.
            a, t = packing_flat_metrics(v, key + "/")
            arrays.update(a)
            text.update(t)
        # None and strings are stored as text.
        elif v is None or isinstance(v, str):
            text[key] = v
        else:
            # other values become arrays.
            a = np.asarray(v)
            # string and object arrays are stored as JSON text.
            if a.dtype.kind in "OUS":
                text[key] = json.dumps(a.tolist())
            else:
                # numeric arrays are stored as contiguous arrays.
                arrays[key] = np.ascontiguousarray(a)
    return (
        arrays,
        text,
    )


# sha256 over the sorted metric arrays (name, dtype, shape, bytes) and the text settings.
def io_data_sha256(
    arrays: Mapping[str, np.ndarray],  # arrays = metrics (mixed units) - numeric metric arrays of any shape keyed by flattened name - type Mapping[str, np.ndarray]
    text: Mapping[str, Any],  # text = settings (1) - text values keyed by flattened name - type Mapping[str, Any]
) -> str:  # return = digest (1) - hexadecimal SHA-256 over the sorted arrays and the text - type str
    digest = hashlib.sha256()
    # hash each array's name, dtype, shape and bytes in sorted key order.
    for k in sorted(arrays):
        metric_array = np.ascontiguousarray(arrays[k])
        digest.update(f"{k}|{metric_array.dtype.str}|{metric_array.shape}|".encode())
        digest.update(metric_array.tobytes())
    digest.update(json.dumps(dict(text), sort_keys=True).encode())
    return digest.hexdigest()


# the versions and platform that a golden run records (to tell a last-bit change from a plant change).
def _helper_environment_versions() -> dict:  # return = versions (1) - Python, NumPy, numba and llvmlite versions with machine and system - type dict
    import numba
    import llvmlite
    return {"python": platform.python_version(), "numpy": np.__version__, "numba": numba.__version__,
            "llvmlite": llvmlite.__version__, "machine": platform.machine(), "system": platform.system()}


# run each case controller and collect labelled metrics and provenance.
# keys use <run label>/<metric>.
# preserve config, scenario, and spec fingerprints, tick count, controller identity, aggressor calibration, settling report, environment, data hash, and tolerances.
# static uses 20 ms of fixed 1 us ticks.
# A1 runs one 130.7 ms period from the cool minimum, with its hot cusp at 65.35 ms and engine-calibrated aggressor power.
# the A4 soak compresses one 20.3-minute 33→108→33 degC cycle by 100 to 12.18 s, with auto substeps and scoring from 5 ms.
# its certificate compares compression 1, 10, and 100 for detuning, wrong-line and FSR-hop events, heater range, and integrated errors.
# other controllers lack that certificate.
# see experiments/check-thermal-soak.yaml and archive/docs/handoff/experiments.md.
def assembly_golden_case_data(
    case: GoldenCase,  # case = case (mixed units) - golden case definition to run - type GoldenCase
    *,
    progress: Callable[[str], None] | None = None,  # progress = reporter (1) - callback for one progress line per run, or None - type Callable[[str], None] | None
) -> GoldenData:  # return = data (mixed units) - labelled metric arrays, text and provenance of every run - type GoldenData
    # a pending case cannot run, and its record states why.
    if case.pending:
        raise RuntimeError(f"golden case {case.name} is pending: {case.pending}")
    from mrm import params
    from mrm.control import registry
    from mrm.scenarios import registry as scenario_registry
    from mrm.sim import runner
    # suppress user warnings while the device configuration is loaded.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        overrides = list(case.overrides)
        # All three historical runs used zero splitting. Pin that device property independently of future preset revisions.
        if case.name in {"lightmatter_2026_eight_ring_transmitter__static", "lightmatter_2026_eight_ring_transmitter__a1_slide10_aggressor", "lightmatter_2026_eight_ring_transmitter__soak_compressed"}:
            overrides.insert(0, "ring.optics.backscatter_splitting_ghz=0")
        policy = "fixed"
        # The soak's original file records this numerical schedule in the old configuration format.
        if case.name == "lightmatter_2026_eight_ring_transmitter__soak_compressed" and "sim.substep_policy=auto" in overrides:
            overrides.remove("sim.substep_policy=auto")
            policy = "auto"
        cfg = params.io_load_device(case.preset, overrides=overrides or None)
    arrays: dict = {}
    text: dict = {}
    runs_meta = {}
    # run each controller of the case and collect its metrics under its label.
    for run_definition in case.runs:
        start_time = time.perf_counter()
        # the config scenario takes its parameters from the overrides.
        if case.scenario == CONFIG_SCENARIO:
            # scenario_params cannot be combined with the configured scenario.
            if case.scenario_params:
                raise ValueError(f"golden case {case.name}: scenario 'config' takes its parameters from the "
                                 f"overrides (scenario.params.<p>), not scenario_params")
            scenario = scenario_registry.assembly_scenario_from_config(cfg)
        else:
            # a registry scenario is built from its name and scenario_params.
            scenario = scenario_registry.assembly_named_scenario(case.scenario, **dict(case.scenario_params))
        # a run without a controller is the open-loop run.
        controller = None if run_definition.controller is None else registry.assembly_controller(run_definition.controller,
            dict(run_definition.controller_params))
        # suppress user warnings during the simulation.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            # Reproduce the reference recording with its original integration schedule.
            result = runner._physics_run_with_step_policy(policy, cfg, controller, scenario, duration_s=case.duration_s, **case.run_kwargs)
        # flatten this run's metrics under its label.
        a, t = packing_flat_metrics(result.metrics, f"{run_definition.label}/")
        arrays.update(a)
        text.update(t)
        # record the provenance of this run from its manifest and its wall time.
        manifest_inputs = result.manifest_inputs
        runs_meta[run_definition.label] = {"config_fingerprint": manifest_inputs.get("config_fingerprint"),
                              "scenario_fingerprint": manifest_inputs.get("scenario_fingerprint"),
                              "spec_fingerprint": manifest_inputs.get("spec_fingerprint"),
                                  "n_ticks": manifest_inputs.get("n_ticks"),
                              "controller": manifest_inputs.get("controller"),
                                  "controller_path": manifest_inputs.get("controller_path"),
                              "aggressor_calibration": _helper_jsonable(manifest_inputs.get("aggressor_calibration")),
                              "settle": _helper_jsonable((manifest_inputs.get("warm_start") or {}).get("settle")),
                              "wall_s": round(time.perf_counter() - start_time, 3)}
        # report each completed run when a reporter is given.
        if progress:
            # the elapsed wall time is measured from the start of this run.
            progress(f"{case.name}/{run_definition.label}: {time.perf_counter() - start_time:.1f} s")
    meta = {"format": GOLDEN_FORMAT, "case": case.packing_case_definition(), "runs": runs_meta, "environment": _helper_environment_versions(),
            "data_sha256": io_data_sha256(arrays, text), "tolerance": {"rtol": RTOL, "atol_scale": ATOL_SCALE}}
    return GoldenData(arrays=arrays, text=text, meta=meta)


# convert values outside the JSON encoder's native types into golden-file metadata.
def _packing_json_fallback(
    value: object,  # value = item (mixed units) - metadata value rejected by the standard encoder - type object
) -> object:  # return = encoded (mixed units) - nested scalars, native scalar, or printable representation - type object
    # preserve array dimensions as nested lists and zero-dimensional arrays as scalars.
    if isinstance(value, np.ndarray):
        return value.tolist()
    # NumPy scalars expose their native equivalent through item().
    if isinstance(value, np.generic):
        return value.item()
    # retain a printable record for metadata objects without a JSON representation.
    return repr(value)


# normalize nested metadata to the types recovered when a golden file is read.
def _helper_jsonable(
    x: object,  # x = input (mixed units) - metadata tree before JSON serialization - type object
) -> object:  # return = metadata (mixed units) - values in their decoded JSON representation - type object
    # decoding the encoded tree also normalizes tuple values and numeric dictionary keys.
    return json.loads(json.dumps(x, default=_packing_json_fallback))


# write a golden file (metrics arrays + `__text__` + `__meta__` JSON).
# `reason` is recorded.
def io_save_golden(
    path: Path | str,  # path = file (1) - golden file to write - type Path | str
    data: GoldenData,  # data = data (mixed units) - metric arrays, text and metadata to store - type GoldenData
    *,
    reason: str,  # reason = reason (1) - why the file changes, recorded in its metadata - type str
) -> Path:  # return = file (1) - path of the written file - type Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    # record the reason and the UTC creation time with the metadata.
    meta = dict(data.meta, reason=str(reason),
                created_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    # prefix metric arrays with m: and store the text and metadata as JSON strings.
    payload = {f"m:{k}": v for k, v in data.arrays.items()}
    payload["__text__"] = np.array(json.dumps(data.text, sort_keys=True))
    payload["__meta__"] = np.array(json.dumps(meta, sort_keys=True))
    np.savez_compressed(p, **payload)
    return p


# read a golden file - checks the format and the data hash.
def io_load_golden(
    path: Path | str,  # path = file (1) - golden file to read - type Path | str
) -> GoldenData:  # return = data (mixed units) - stored metric arrays, text and metadata - type GoldenData
    p = Path(path)
    # read the metadata, the text and the m:-prefixed metric arrays.
    with np.load(p, allow_pickle=False) as z:
        meta = json.loads(str(z["__meta__"]))
        text = json.loads(str(z["__text__"]))
        arrays = {k[2:]: np.array(z[k]) for k in z.files if k.startswith("m:")}
    # only files in GOLDEN_FORMAT can be compared.
    if meta.get("format") != GOLDEN_FORMAT:
        raise ValueError(f"{p}: format {meta.get('format')!r}, expected {GOLDEN_FORMAT!r}")
    # a hash mismatch means the stored arrays changed after the file was written.
    if io_data_sha256(arrays, text) != meta.get("data_sha256"):
        raise ValueError(f"{p}: the metric arrays do not match the recorded data_sha256 (edited by hand?); "
                         f"regenerate with `mrm golden --update`")
    return GoldenData(arrays=arrays, text=text, meta=meta)


# return differences between new and reference metrics.
# an empty list means agreement.
# require matching keys/shapes.
# compare integer/bool arrays and text exactly.
# for finite floats require abs(a-b)<=rtol*max(abs(a), abs(b))+atol_scale*max(abs(finite_reference)).
# defaults are rtol=1e-9 and atol_scale=1e-12.
# matching NaNs and equal signed infinities pass.
# finite-to-infinite or opposite-infinity changes fail.
# when data differs, also report changed case, fingerprints, and environment to help diagnose the cause.
def validation_compare_golden(
    ref: GoldenData,  # ref = reference (mixed units) - data read from the golden file - type GoldenData
    new: GoldenData,  # new = run (mixed units) - data from the current run - type GoldenData
    *,
    rtol: float = RTOL,  # rtol = tolerance (1) - relative tolerance for finite float metrics - type float
    atol_scale: float = ATOL_SCALE,  # atol_scale = tolerance (1) - absolute tolerance as a fraction of the largest finite reference magnitude of a metric - type float
) -> list[str]:  # return = differences (1) - one line per difference followed by diagnostic notes, empty when the data agree - type list[str]
    out: list[str] = []
    # compare every metric present in either file.
    for k in sorted(set(ref.arrays) | set(new.arrays)):
        # a metric missing from the new run is a difference.
        if k not in new.arrays:
            out.append(f"{k}: missing from the new run")
            # the missing metric has nothing to compare against.
            continue
        # a metric absent from the golden file is a difference.
        if k not in ref.arrays:
            out.append(f"{k}: new metric (not in the golden file)")
            # the new metric has no reference to compare against.
            continue
        reference, current = ref.arrays[k], new.arrays[k]
        # a shape change is a difference.
        if reference.shape != current.shape:
            out.append(f"{k}: shape {reference.shape} -> {current.shape}")
            # arrays of different shape cannot be compared element by element.
            continue
        # integer and boolean metrics must match exactly.
        if reference.dtype.kind in "biu" and current.dtype.kind in "biu":
            bad = reference != current
            # report only when some element differs.
            if bad.any():
                # report the number of differing elements and the first of them.
                i = tuple(int(x) for x in np.argwhere(bad)[0])
                out.append(f"{k}: {int(bad.sum())} of {reference.size} differ, first {list(i)}: {reference[i].item()} -> "
                           f"{current[i].item()}")
            # integer and boolean metrics need no tolerance check.
            continue
        # compare other metrics as float64 under the tolerance rule.
        reference_float, current_float = reference.astype(np.float64), current.astype(np.float64)
        both_nan = np.isnan(reference_float) & np.isnan(current_float)
        reference_finite = np.isfinite(reference_float)
        both_finite = reference_finite & np.isfinite(current_float)
        # the absolute tolerance scales with the largest finite reference magnitude, or zero when none is finite.
        scale = float(np.max(np.abs(reference_float[reference_finite]))) if reference_finite.any() else 0.0
        # suppress invalid and overflow warnings from non-finite values in these comparisons.
        with np.errstate(invalid="ignore", over="ignore"):
            # tolerance = rtol*max(|a|, |b|) + atol_scale*scale for each element.
            tolerance = rtol * np.maximum(np.abs(reference_float), np.abs(current_float)) + atol_scale * scale
            # non-finite values match only exactly (NaN = NaN, +inf = +inf) - a tolerance scaled by an infinity
            # would accept finite -> inf and -inf -> +inf
            ok = both_nan | (reference_float == current_float) | (both_finite & (np.abs(reference_float - current_float) <= tolerance))
        # report only when some element fails the tolerance rule.
        if not ok.all():
            i = tuple(int(x) for x in np.argwhere(~ok)[0])
            # suppress invalid and overflow warnings from non-finite differences.
            with np.errstate(invalid="ignore", over="ignore"):
                # absolute differences of the failing elements.
                d = np.abs(reference_float - current_float)[~ok]
                # A NaN mismatch has no numerical distance. Report NaN when every failed comparison has that form.
                largest_difference = np.nanmax(d) if np.isfinite(d).any() or np.isinf(d).any() else d.max()
            # report the number of failures, the first failing element and the largest difference.
            out.append(f"{k}: {int((~ok).sum())} of {reference.size} differ, first {list(i)}: {reference_float[i]!r} -> {current_float[i]!r} "
                       f"(largest |diff| {largest_difference!r})")
    # text values must match exactly.
    for k in sorted(set(ref.text) | set(new.text)):
        # any changed or missing text value is a difference.
        if ref.text.get(k) != new.text.get(k):
            out.append(f"{k}: {ref.text.get(k)!r} -> {new.text.get(k)!r}")
    # add diagnostic notes only when the data differ.
    if out:
        info = []
        # note a changed case definition.
        if ref.meta.get("case") != new.meta.get("case"):
            info.append("note: the case definition changed since the golden file was written")
        # compare the recorded fingerprints of each reference run.
        for label, reference_run in (ref.meta.get("runs") or {}).items():
            current_run = (new.meta.get("runs") or {}).get(label, {})
            # the config, scenario and spec fingerprints identify the inputs of each run.
            for key in ("config_fingerprint", "scenario_fingerprint", "spec_fingerprint"):
                # a changed fingerprint is reported as a note.
                if reference_run.get(key) != current_run.get(key):
                    info.append(f"note: {label} {key} {reference_run.get(key)} -> {current_run.get(key)}")
        # note a changed environment, after which a closed loop can follow another trajectory.
        if ref.meta.get("environment") != new.meta.get("environment"):
            info.append(f"note: environment {ref.meta.get('environment')} -> {new.meta.get('environment')} "
                        f"(a closed loop can follow another trajectory after a last-bit change)")
        out += info
    return out


# the CHANGELOG line that must accompany a golden update (contains the 12-digit data hash).
def helper_changelog_line(
    name: str,  # name = case (1) - golden case name - type str
    data: GoldenData,  # data = data (mixed units) - recomputed case data whose metadata holds the data hash - type GoldenData
    reason: str,  # reason = reason (1) - why the golden file changed - type str
) -> str:  # return = line (1) - CHANGELOG entry with the first 12 digits of the data hash - type str
    return (f"- golden: tests/golden/{name}.npz updated (data sha256 {data.meta['data_sha256'][:12]}): "
            f"{reason}")


# the golden cases named in `names` (every case when empty) - KeyError for an unknown name.
def _helper_select_cases(
    names: Sequence[str] | None,  # names = cases (1) - golden case names, or None or empty for every case - type Sequence[str] | None
) -> list[GoldenCase]:  # return = cases (mixed units) - selected case definitions in the requested order - type list[GoldenCase]
    # no names selects every case.
    if not names:
        return list(GOLDEN_CASES.values())
    bad = [n for n in names if n not in GOLDEN_CASES]
    # report every unknown name together with the known names.
    if bad:
        raise KeyError(f"unknown golden case(s) {bad}; known: {sorted(GOLDEN_CASES)}")
    return [GOLDEN_CASES[n] for n in names]


# run the cases and compare them with their files - {case - differences (empty = equal) | 'pending: ...' | 'missing: ...'}.
def validation_check_golden(
    names: Sequence[str] | None = None,  # names = cases (1) - case names to check, or None for every case - type Sequence[str] | None
    directory: Path | str | None = None,  # directory = folder (1) - golden directory, or None for io_golden_directory() - type Path | str | None
    *,
    progress: Callable[[str], None] | None = None,  # progress = reporter (1) - callback for one progress line per run, or None - type Callable[[str], None] | None
) -> dict[str, list[str] | str]:  # return = results (1) - per case its list of differences, empty when equal, or a pending or missing message - type dict[str, list[str] | str]
    # each case maps to its differences or to a status message.
    out: dict[str, list[str] | str] = {}
    # run and compare each selected case.
    for case in _helper_select_cases(names):
        # a pending case is listed with its reason instead of being run.
        if case.pending:
            out[case.name] = f"pending: {case.pending}"
            # a pending case has nothing to compare.
            continue
        p = io_golden_path(case.name, directory)
        # a missing file is reported with the command that creates it.
        if not p.exists():
            out[case.name] = f"missing: {p} (create it with `mrm golden --update --case {case.name} --reason ...`)"
            # a case without a file has no reference to compare against.
            continue
        out[case.name] = validation_compare_golden(io_load_golden(p), assembly_golden_case_data(case, progress=progress))
    return out


# recompute selected golden files and return CHANGELOG lines for changed metric data.
# None selects all non-pending cases.
# an explicitly selected pending case raises.
# require a nonempty reason.
# unchanged data needs no new CHANGELOG line.
# if only case metadata changed, rewrite its definition while retaining the existing data hash.
def io_update_golden(
    names: Sequence[str] | None,  # names = cases (1) - case names to update, or None for every non-pending case - type Sequence[str] | None
    reason: str,  # reason = reason (1) - nonempty explanation recorded in the file and the CHANGELOG line - type str
    directory: Path | str | None = None,  # directory = folder (1) - golden directory, or None for io_golden_directory() - type Path | str | None
    *,
    progress: Callable[[str], None] | None = None,  # progress = reporter (1) - callback for progress lines, or None - type Callable[[str], None] | None
) -> list[str]:  # return = lines (1) - CHANGELOG lines for the cases whose metric data changed - type list[str]
    # every golden update needs a nonempty reason.
    if not reason or not reason.strip():
        raise ValueError("a golden update needs a reason (it goes into the file and the CHANGELOG line)")
    lines = []
    # recompute each selected case.
    for case in _helper_select_cases(names):
        # pending cases cannot be recomputed.
        if case.pending:
            # a pending case selected by name is an error.
            if names:
                raise RuntimeError(f"golden case {case.name} is pending: {case.pending}")
            # a pending case reached through the default selection is skipped.
            continue
        p = io_golden_path(case.name, directory)
        # a missing file has no previous data.
        old = io_load_golden(p) if p.exists() else None
        data = assembly_golden_case_data(case, progress=progress)
        # unchanged metric data needs no new CHANGELOG line.
        if old is not None and old.meta.get("data_sha256") == data.meta["data_sha256"]:
            # a changed case definition is rewritten while the data hash stays the same.
            if old.meta.get("case") != json.loads(json.dumps(data.meta.get("case"))):
                # same metrics, new case definition (e.g. a description) - rewrite the metadata - the CHANGELOG already names this data hash, so no new line is needed
                io_save_golden(p, data, reason=f"{old.meta.get('reason', '')} [definition updated: {reason}]")
                # report the definition update when a reporter is given.
                if progress:
                    progress(f"{case.name}: data unchanged, case definition updated in the file")
            # otherwise report that the case is unchanged.
            elif progress:
                progress(f"{case.name}: unchanged (data sha256 {data.meta['data_sha256'][:12]})")
            # the metric data are unchanged, so no CHANGELOG line is added.
            continue
        # changed or new data are written and need a CHANGELOG line.
        io_save_golden(p, data, reason=reason)
        lines.append(helper_changelog_line(case.name, data, reason))
    return lines


# commands
# the arguments of `mrm golden`.
def _assembly_golden_options(
    ap: argparse.ArgumentParser,  # ap = parser (1) - parser of the mrm golden subcommand - type argparse.ArgumentParser
) -> None:  # return = None - declare the mrm golden options - type None
    ap.add_argument("--update", action="store_true", help="recompute and rewrite the golden files")
    ap.add_argument("--reason", default=None, help="why the golden files change (required with --update)")
    ap.add_argument("--case", action="append", default=None, help="limit to these cases (repeatable)")
    ap.add_argument("--list", action="store_true", help="list the cases and exit")
    ap.add_argument("--dir", default=None, help="golden directory (default tests/golden or $MRM_GOLDEN_DIR)")


# report completed golden runs immediately while leaving stdout available for results.
def _io_golden_progress(
    message: str,  # message = progress (1) - completed case and elapsed run time - type str
) -> None:  # return = None - write and flush one progress line on standard error - type None
    print(message, file=sys.stderr, flush=True)


# `mrm golden` - list, update or check the cases - exit code 1 when a case differs or a file is missing.
def _io_golden_command(
    args: argparse.Namespace,  # args = options (1) - parsed mrm golden options - type argparse.Namespace
) -> int:  # return = status (1) - 0 when no case differs, 1 for a difference or missing file, 2 for an update without a reason - type int
    # --list prints each case with its file or its pending state.
    if args.list:
        # show each case's description, run labels and file.
        for c in GOLDEN_CASES.values():
            # a pending case shows its reason instead of a file path.
            state = f"PENDING ({c.pending})" if c.pending else str(io_golden_path(c.name, args.dir))
            print(f"{c.name}: {c.description} [{', '.join(r.label for r in c.runs)}] -> {state}")
        # listing runs no case and succeeds.
        return 0
    # --update recomputes the files and prints the required CHANGELOG lines.
    if args.update:
        # an update without a reason is a usage error.
        if not args.reason:
            print("mrm golden --update needs --reason \"...\" (it is recorded with the CHANGELOG line)",
                  file=sys.stderr)
            # exit status 2 marks the usage error.
            return 2
        lines = io_update_golden(args.case, args.reason, args.dir, progress=_io_golden_progress)
        # changed data must be recorded in docs/reference/CHANGELOG.md.
        if lines:
            print("Add these lines to docs/reference/CHANGELOG.md (tests/golden/test_golden.py checks for the hashes):")
            print("\n".join(lines))
        else:
            # no case produced new metric data.
            print("golden files unchanged")
        # an update reports success after writing, without comparing.
        return 0
    # otherwise compare every selected case with its file.
    res = validation_check_golden(args.case, args.dir, progress=_io_golden_progress)
    bad = 0
    # print one status line per case and count the failures.
    for name, r in res.items():
        # a status message reports a pending or missing case, and only a missing file fails.
        if isinstance(r, str):
            print(f"{name}: {r}")
            bad += r.startswith("missing")
        # a nonempty difference list fails the check.
        elif r:
            bad += 1
            print(f"{name}: DIFFERS ({len(r)} lines)")
            # show at most the first 40 difference lines.
            for line in r[:40]:
                print("   ", line)
        else:
            # an empty difference list means the case matches.
            print(f"{name}: matches")
    # any failure gives exit status 1.
    return 1 if bad else 0


# the arguments of `mrm bridge` (defined by mrm.sim.bridge).
def _assembly_bridge_options(
    ap: argparse.ArgumentParser,  # ap = parser (1) - parser of the mrm bridge subcommand - type argparse.ArgumentParser
) -> None:  # return = None - declare the options defined by mrm.sim.bridge - type None
    from mrm.sim import bridge
    bridge.assembly_bridge_arguments(ap)


# `mrm bridge` - run mrm.sim.bridge's command.
def _io_bridge_command(
    args: argparse.Namespace,  # args = options (1) - parsed mrm bridge options - type argparse.Namespace
) -> int:  # return = status (1) - exit status of the bridge command - type int
    from mrm.sim import bridge
    return bridge.io_run_bridge_command(args)


# the subcommands of `mrm vectors` - record, replay, hex.
def _assembly_vectors_options(
    ap: argparse.ArgumentParser,  # ap = parser (1) - parser of the mrm vectors subcommand - type argparse.ArgumentParser
) -> None:  # return = None - declare the record, replay and hex subcommands - type None
    # record, replay and hex are required subcommands.
    sub = ap.add_subparsers(dest="vectors_cmd", required=True)
    # record runs a controller on the engine with a preset and scenario.
    record_parser = sub.add_parser("record", help="run a controller on the engine and write its golden vectors")
    record_parser.add_argument("--preset", default="lightmatter_2026_eight_ring_transmitter")
    record_parser.add_argument("--override", action="append", default=[])
    record_parser.add_argument("--scenario", default="static")
    record_parser.add_argument("--scenario-params", default=None, help="JSON keyword arguments of the scenario builder")
    # the recorded controller, its parameters, the run length and the seeds.
    record_parser.add_argument("--controller", default="mrm.control.fxp:FxpPi",
        help="registry name or package.module:Class")
    record_parser.add_argument("--params", default=None, help="JSON controller parameters")
    record_parser.add_argument("--duration-s", type=float, default=2e-3)
    record_parser.add_argument("--seeds", type=int, default=0)
    # the starting state and the output stem.
    record_parser.add_argument("--cold", action="store_true",
        help="start cold (default: settled warm start at the lock)")
    record_parser.add_argument("--out", required=True, help="output stem (writes STEM.npz, STEM.*.hex, STEM.layout.vh)")
    # replay feeds recorded observations through a compiled controller.
    replay_parser = sub.add_parser("replay", help="replay recorded observations through a compiled controller (ABI)")
    replay_parser.add_argument("vectors", help="a .npz written by record")
    replay_parser.add_argument("--controller", default="mrm.control.fxp:FxpPi")
    replay_parser.add_argument("--params", default=None)
    # hex rewrites the .hex and .vh files of a recording.
    hex_parser = sub.add_parser("hex", help="(re)write the .hex and .vh files of a .npz")
    hex_parser.add_argument("vectors")
    hex_parser.add_argument("--out", default=None, help="output stem (default: next to the .npz)")


# `mrm vectors record | replay | hex`.
def _io_vectors_command(
    args: argparse.Namespace,  # args = options (1) - parsed mrm vectors options including the subcommand - type argparse.Namespace
) -> int:  # return = status (1) - 0 on success, 1 for replay mismatches, 2 for an unusable controller or recording - type int
    from mrm.control import registry
    from mrm.sim import vectors
    # record runs the engine with the controller and writes the vectors.
    if args.vectors_cmd == "record":
        from mrm import params
        from mrm.scenarios import registry as scenario_registry
        # suppress user warnings while the device configuration is loaded.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            cfg = params.io_load_device(args.preset, overrides=list(args.override) or None)
        # scenario parameters are optional JSON keyword arguments.
        scenario = scenario_registry.assembly_named_scenario(args.scenario, **(json.loads(args.scenario_params) if args.scenario_params
                                                    else {}))
        # controller parameters are optional JSON.
        controller = registry.assembly_controller(args.controller, json.loads(args.params) if args.params else {})
        run_options = dict(uncertainty="nominal", variation="off", seeds=args.seeds)
        # the default start is the settled warm start at the lock codes.
        if not args.cold:
            run_options.update(heater_code="locked_steady_state", settle=True)
        # run the engine and write the vectors with the run's inputs as metadata.
        recorded_run = vectors.io_run_recorded(cfg, controller, scenario, duration_s=args.duration_s, **run_options)
        paths = vectors.io_save_vectors(recorded_run, args.out, meta={"preset": args.preset, "overrides": args.override,
                                                           "scenario_params": args.scenario_params})
        print(json.dumps({k: str(v) for k, v in paths.items()}, indent=1))
        # a completed recording exits with status 0.
        return 0
    # replay checks a compiled controller against recorded vectors.
    if args.vectors_cmd == "replay":
        recorded_vectors = vectors.io_load_vectors(args.vectors)
        # controller parameters are optional JSON.
        controller = registry.assembly_controller(args.controller, json.loads(args.params) if args.params else {})
        # replay needs a CompiledController and spec arrays from a compiled recording.
        if not hasattr(controller, "init_fn") or recorded_vectors.spec_i64 is None:
            print("mrm vectors replay needs a CompiledController and vectors recorded from one (spec arrays)",
                  file=sys.stderr)
            # exit status 2 marks an unusable controller or recording.
            return 2
        replay_result = vectors.validation_replay_compiled_abi(controller.init_fn, controller.step_fn, recorded_vectors,
            spec_i64=_packing_spec_i64_with_params(controller, recorded_vectors),
                                 spec_f64=recorded_vectors.spec_f64)
        # report the mismatch count, and the first mismatch when there is one.
        print(f"{recorded_vectors.helper_record_count} records x {recorded_vectors.helper_world_count} worlds: {replay_result.mismatches} mismatches"
              + (f"; first {replay_result.first}" if replay_result.first else ""))
        # any mismatch gives exit status 1.
        return 0 if replay_result.validation_replay_matched else 1
    # hex rewrites the .hex and .vh files of a saved recording.
    recorded_vectors = vectors.io_load_vectors(args.vectors)
    stem = args.out or str(Path(args.vectors).with_suffix(""))
    paths = vectors.io_save_vectors(recorded_vectors, stem)
    print(json.dumps({k: str(v) for k, v in paths.items()}, indent=1))
    return 0


# copy recorded spec_i64 and replace only its user integers with ctrl.params_i64.
# require the same parameter count.
# this replays recorded observations with another parameter set of the same compiled controller.
def _packing_spec_i64_with_params(
    ctrl: Any,  # ctrl = controller (1) - compiled controller whose params_i64 replace the recorded integer settings - type Any
    vec: Any,  # vec = recording (mixed units) - loaded vectors holding the recorded spec_i64 - type Any
) -> np.ndarray:  # return = spec_i64 (mixed units) - copy of the recorded header and tables with the controller's integer settings, same length as the recording - type int64 np.ndarray
    spec_ints = np.array(vec.spec_i64, dtype=np.int64, copy=True)
    from mrm.control.api import SPEC_I_N_USER, SPEC_I_USER
    start, parameter_count = int(spec_ints[SPEC_I_USER]), int(spec_ints[SPEC_I_N_USER])
    user = np.asarray(ctrl.params_i64, dtype=np.int64)
    # the replacement must have the recorded number of integer settings.
    if user.size != parameter_count:
        raise ValueError(f"controller has {user.size} integer parameters, the recording {parameter_count}")
    # overwrite only the integer settings range of the copy.
    spec_ints[start:start + parameter_count] = user
    return spec_ints


# `mrm golden`, `mrm bridge`, `mrm vectors` (mrm.cli provider).
def assembly_register_control_commands(
    register: Callable,  # register = registrar (1) - mrm.cli callback taking a name, help text, options builder and command - type Callable
) -> None:  # return = None - register the golden, bridge and vectors commands - type None
    register("golden", "check or update the golden traces (tests/golden)", _assembly_golden_options, _io_golden_command)
    register("bridge", "binary lockstep bridge: serve a controller, generate the C header", _assembly_bridge_options,
             _io_bridge_command)
    register("vectors", "golden vectors: record, replay, hex", _assembly_vectors_options, _io_vectors_command)
