# Allowed experiment kinds, command options and their input checks.
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from mrm.params.schema import ENUM_ALIASES

# constants
# first line of controller reports - thermal dynamics remain assumed until Lightmatter answers Q1, the heater
# step-response question in local/QUESTIONS_FOR_LIGHTMATTER.md.
Q1_CAVEAT = ("Performance is conditional on the assumed thermal dynamics (heater, crosstalk and aggressor poles) "
             "until Q1 (the heater step response at the lock point, question 1 of local/QUESTIONS_FOR_LIGHTMATTER.md) "
             "is answered.")


# experiment kinds (experiment.kind)
KINDS = ("run", "sweep", "mc", "compare", "robust", "acceptance", "locked_steady_state")


# accepted kind aliases - {old: new}, mapped by the loader through mrm.params.schema.ENUM_ALIASES
KIND_ALIASES = dict(ENUM_ALIASES["experiment.kind"])


# map an old kind prefix to its current name in a case label or `cases` selector.
# for example, 'quasi_static/corner/x' becomes 'locked_steady_state/corner/x'.
# keep other labels unchanged.
def helper_current_case_label(
    label: str,  # label = case (1) - stored case name, possibly followed by a corner path - type str scalar
) -> str:  # return = case_now (1) - name used to match the case in current reports - type str scalar
    # Only the first path segment identifies the experiment kind. A corner keeps its own name.
    kind, separator, suffix = str(label).partition("/")
    return KIND_ALIASES.get(kind, kind) + separator + suffix


# start states (see EXTENSION_KEYS['start'])
STARTS = ("cold", "cold_settled", "warm")


# the named corners of compare and robust - thin ``extends:`` files of mrm/params/presets that select alternatives.
# lightmatter_2026_eight_ring_transmitter_temperature_controlled_package selects uncertainty.thermal.stack = side_by_side_tec_held (the TEC-held package of the FEM ROM).
NAMED_CORNERS = ("lightmatter_2026_eight_ring_transmitter_slow_heat_response", "lightmatter_2026_eight_ring_transmitter_fast_heat_response", "lightmatter_2026_eight_ring_transmitter_undercut_heater", "lightmatter_2026_eight_ring_transmitter_thermal_shift_86_pm_per_kelvin", "lightmatter_2026_eight_ring_transmitter_sensor_reads_80_percent_of_ring_temperature_rise",
                 "lightmatter_2026_eight_ring_transmitter_overcoupled", "lightmatter_2026_eight_ring_transmitter_heater_dependent_optical_loss", "lightmatter_2026_eight_ring_transmitter_strong_optical_self_heating", "lightmatter_2026_eight_ring_transmitter_low_absorption", "lightmatter_2026_eight_ring_transmitter_resonance_spacing_1_47_thz",
                 "lightmatter_2026_eight_ring_transmitter_resonance_spacing_1_53_thz", "lightmatter_2026_eight_ring_transmitter_textbook_heat_response", "lightmatter_2026_eight_ring_transmitter_temperature_controlled_package")


# primary world metrics used to rank controllers - lower is better
RANK_METRICS = ("oma_penalty_db_worst", "excursion_count", "excursion_max_s", "wrong_line_rings", "time_to_lock_s")


# rankable world_summary metrics - lower is better. Report relOMA separately because higher is better.
RANKABLE = ("oma_penalty_db_worst", "oma_penalty_db_mean", "excursion_count", "excursion_max_s", "time_unlocked_s",
            "wrong_line_rings", "wrong_line_events", "unlocked_rings", "max_abs_lock_error_pm", "rms_lock_error_pm",
            "fsr_hop_events", "ber_mean_worst", "heater_sat_s", "heater_low_rail_s", "time_to_lock_s",
            "monitor_dev_ua_max")


# measured speed and memory used by estimate - 8-core M2 on AC power with a warm numba cache, lightmatter_2026_eight_ring_transmitter, histogram
# off/on. See archive/docs/handoff/perf.md, section 8.5, and archive/docs/engine_reference.md, section 9.
PERF_REFERENCE = {
    "source": "archive/docs/handoff/perf.md section 8.5 (round 2, 2026-10-10) and archive/docs/engine_reference.md sections 5 and 9",
    "us_per_tick_b1_fixed": 9.3,          # B = 1, fixed 1 us tick - 9.1-9.4 us
    "us_per_world_tick_parallel": 2.1,    # B = 64, 8 threads - 2.0-2.3 us per world-tick
    "python_us_per_edge": 300.0,          # Python controller path - ~100-300 us per edge (docs/reference/HOW-A-RUN-WORKS.md 5 - pi_lock ~0.3 ms measured from the scorecard) - controller dependent - wdm_supervisor at B = 8 measured ~2 ms per edge (acceptance B5)
    "python_us_per_edge_per_world": 2.0,  # assumed growth of the per-edge cost with B (observation packing)
    "setup_s": 1.0,                       # realize + Plant build + settle (measured 0.6-1.7 s for B = 1..64)
    "locked_steady_state_s_per_point_world": 0.012,  # runner.solver_locked_steady_state, measured - 144 points of lightmatter_2026_eight_ring_transmitter in 1.7 s (A7)
    "cold_compile_s": 110.0,              # empty numba cache - 104-110 s, peak RSS 2.0-2.3 GB
    "cold_compile_gb": 2.3,
    "ram_base_gb": 0.24,                  # measured - B = 1 run 0.24 GB peak RSS
    "ram_mb_per_world": 1.55,             # measured - B = 512 1.03 GB (histogram off)
    "ram_mb_per_world_histogram": 2.1,    # measured - B = 128 with the histogram 0.70 GB
}


# an experiment file or option is invalid, or an experiment cannot run as asked.
class ExperimentError(ValueError):
    pass


# extension keys
# describe one `experiment.<name>` option for strict validation.
# mrm/params/schema_catalog.py also defines the key and must use the same default.
@dataclass(frozen=True)
class OptionKey:
    name: str
    type: str                 # bool | int | float | str | enum | list | map
    default: Any = None
    doc: str = ""
    enum: tuple = ()


EXTENSION_KEYS: tuple[OptionKey, ...] = (
    OptionKey("start", "enum", None,
              "how the plant starts: 'cold' = heaters at code_min, reset protocol sim.reset_protocol (lightmatter_2026_eight_ring_transmitter: "
              "laser_ramp), cold thermal lags (a power-up); 'cold_settled' = heaters at code_min, thermal state "
              "settled from the cold branch, lasers on at t = 0 (branch_low); 'warm' = the oracle lock codes of "
              "runner.solver_locked_steady_state with the thermal state settled on the hot branch (a steady lock; "
              "runner heater_code='locked_steady_state_reachable', settle=True, reset_protocol='branch_high': a ring "
              "that its heater-up order cannot lock is moved to the next, bluer order, so sampled worlds differ from "
              "heater_code='locked_steady_state'). Default: the scenario's ResetSpec (warm_start -> warm, cold_start "
              "-> cold), else cold", STARTS),
    OptionKey("record", "list", None,
              "Truth records for trace.h5: strings 'field@decimation:reducer' (decimation in ticks or 'auto'; "
              "reducer mean | min | max | last | envelope) or {channel, decimation, reducer} maps; [] records "
              "nothing. Default: kind run -> the standard trace channels; every other kind -> nothing (metrics only)"),
    OptionKey("corners", "list", None,
              "named corners: corner preset names, corner files given by path (copied into inputs/) or {name, "
              "alts: {path: alternative}} maps; their alts are part of the experiment hash. Default: compare and "
              "robust -> NAMED_CORNERS; other kinds -> none"),
    OptionKey("n_threads", "int", None, "kernel worker threads (default os.cpu_count())"),
    OptionKey("self_reference", "map", None,
              "{duration_s (default 0.02), window_s (default 0.005)}: a steady pre-run of the same worlds, "
              "controller and start under the static scenario with the main scenario's signal defaults (ambient, "
              "bias) gives each ring's own operating point (median detuning over the last window_s) and monitor "
              "current; the main run judges the lock about it (metrics.lock_reference = target) and adds the "
              "monitor-error metrics. Not allowed for scenarios that drive the base temperature with a component "
              "(soak, cold_start, reloma_plane)"),
    OptionKey("acceptance", "list", None,
              "criteria {id, metric, op, value, reduce, rings, cases, source, note}: metric a name of the metrics "
              "dict, 'world.<name>', 'time_above_s.<thr>', a world_summary name or a derived metric; op <= < >= > "
              "== != band band_either_sign; reduce over rings max | min | sum | mean | all | any | none (default "
              "max); cases 'all' (default) or case labels (exact, or a prefix ending in '/' or '*')"),
    OptionKey("convergence_certificate", "str", None,
              "a run directory (or its convergence.json) whose convergence certificate covers this compressed "
              "scenario, plant and code (mrm.sim.manifest.io_engine_fingerprint); without it a compressed run performs "
              "the convergence experiment first. The path is recorded as given; a rerun takes the certificate from "
              "its own convergence.json"),
    OptionKey("compression_factors", "list", (1.0, 10.0, 100.0),
              "time-compression factors of the convergence experiment (default 1, 10, 100)"),
    OptionKey("histogram", "bool", False, "detuning histogram accumulators (~2.1 MB per world)"),
    OptionKey("oracle", "bool", True, "the in-kernel oracle (OMA penalty; needed by lock_reference oracle)"),
    OptionKey("p_in_w", "float", None,
              "locked_steady_state: power per line at the chip in W (default the plant's own; BND-4 is stated at 1 mW "
              "into the MRM)"),
    OptionKey("max_worlds_per_plant", "int", 512,
              "largest B in one Plant (~1.55 MB per world); sample-mode Monte Carlo runs in chunks whose seed bases "
              "start at the chunk's first world, so every world is the one it would be in a single Plant; lhs needs "
              "every world in one Plant"),
    OptionKey("rank_metrics", "list", None, "compare: world-level metrics to rank by (default RANK_METRICS)"),
    OptionKey("score_from_s", "float", None,
              "the metrics accumulate from this time on (runner option score_from_s): a controller's start-up "
              "(pi_lock maps the peak through the resonance in its first ~3 ms) is left out of every metric of the "
              "main and convergence runs; traces still cover the whole run. Default 0 (score everything)"),
)


_EXTENSION_BY_NAME = {k.name: k for k in EXTENSION_KEYS}


# Identify runner options that the physical parameter loader would reject.
def _helper_external_option(
    name: str,  # name = key (1) - first segment below experiment in the setup file - type str scalar
) -> bool:  # return = separate (1) - whether only the runner can read this setting - type bool scalar
    from mrm.params import schema

    # Known schema keys and open subtrees stay with the loader so its normal validation still runs.
    path = f"experiment.{name}"
    return name in _EXTENSION_BY_NAME and schema.SCHEMA.get(path) is None and not schema.helper_is_open_field(path)


# Catch misspelled settings while the file name or override is still available for the error.
def _validation_experiment_key(
    name: str,  # name = key (1) - first path segment under experiment - type str scalar
    where: str,  # where = source (1) - file or override that provided the name - type str scalar
) -> None:  # return = None - raise ExperimentError with the location for an unknown key - type None
    import difflib
    from mrm.params import schema

    path = f"experiment.{name}"
    # The parent of a declared setting is also a valid YAML section.
    if name in _EXTENSION_BY_NAME or schema.SCHEMA.get(path) is not None or schema.helper_is_open_field(path) or any(
        key.startswith(path + ".") for key in schema.SCHEMA
    ):
        return
    # Offer a plausible spelling from either schema. Show all known options when none is close.
    known = sorted({key.split(".")[1] for key in schema.SCHEMA if key.startswith("experiment.")} | set(_EXTENSION_BY_NAME))
    near = difflib.get_close_matches(name, known, n=1)
    # A suggested replacement is shorter than the full list when one spelling is close.
    hint = f" (did you mean {near[0]!r}?)" if near else f"; known: {known}"
    raise ExperimentError(f"{where}: unknown key {path}{hint}")


# Each pair gives the accepted Python inputs and the representation the runner stores.
_OPTION_TYPES = {
    "bool": ((bool, np.bool_), bool),
    "int": ((int, np.integer), int),
    "float": ((int, float, np.integer, np.floating), float),
    "str": ((str, Path), str),
    "list": ((list, tuple), list),
    "map": ((Mapping,), dict),
}


# Validate and copy one option before storing it in the resolved experiment.
def _validation_option_value(
    option: OptionKey,  # option = rule (1) - name, type and permitted choices for this runner option - type OptionKey
    value: Any,  # value = input (1) - value read from YAML or supplied by the Python caller - type Python object
) -> Any:  # return = setting (1) - validated value in the representation the runner expects - type Python object
    # A missing optional setting leaves the decision to the experiment's defaults.
    if value is None:
        return None
    # Enumerated choices can have different storage types. Membership defines validity.
    if option.type == "enum":
        # List the choices at the error site so the setup can be corrected there.
        if value not in option.enum:
            raise ExperimentError(f"experiment.{option.name}: {value!r} is not one of {list(option.enum)}")
        # Preserve the chosen value exactly as declared.
        return value
    # An unrecognized rule is a schema error independent of the user's value.
    if option.type not in _OPTION_TYPES:
        raise ExperimentError(f"experiment.{option.name}: unknown option type {option.type!r}")
    accepted, convert = _OPTION_TYPES[option.type]
    boolean_number = isinstance(value, bool) and option.type in ("int", "float")
    # Python accepts booleans as numbers. A true flag must never silently become one tick or one world.
    if boolean_number or not isinstance(value, accepted):
        raise ExperimentError(f"experiment.{option.name}: expected {option.type}, got {value!r}")
    # Convert NumPy scalars and paths, and give each experiment its own outer list or dict.
    return convert(value)
