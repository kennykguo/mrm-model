# Allowed experiment kinds, command options and their input checks.
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

#: First line of every controller report (07 4.8): the thermal dynamics are assumed until Lightmatter answers Q1.
Q1_CAVEAT = ("Performance is conditional on the assumed thermal dynamics (heater, crosstalk and aggressor poles) "
             "until Q1 (the heater step response at the lock point, 07 section 5) is answered.")


KINDS = ("run", "sweep", "mc", "compare", "robust", "acceptance", "quasi_static")


#: start states (see EXTENSION_KEYS['start'])
STARTS = ("cold", "cold_settled", "warm")


#: the corner presets 07 section 4.8 names (thin extends: files of mrm/params/presets that select alternatives), and
#: g26_tec_package (uncertainty.thermal.stack = side_by_side_tec_held: the FEM ROM's TEC-held package; physics_thermal
#: review 2026-10-16, docs/CHANGELOG.md)
NAMED_CORNERS = ("g26_slow_thermal", "g26_fast_thermal", "g26_undercut", "g26_h86", "g26_h86_sensor",
                 "g26_overcoupled", "g26_heater_loss", "g26_hot_selfheat", "g26_low_eta", "g26_fsr_window_a",
                 "g26_fsr_edge", "g26_textbook_thermal", "g26_tec_package")


#: world-level metrics a compare ranks the controllers by (lower is better); 07 4.8 primary metrics
RANK_METRICS = ("oma_penalty_db_worst", "excursion_count", "excursion_max_s", "wrong_line_rings", "time_to_lock_s")


#: world_summary metrics a ranking may use (lower is better; relOMA, where higher is better, is reported only)
RANKABLE = ("oma_penalty_db_worst", "oma_penalty_db_mean", "excursion_count", "excursion_max_s", "time_unlocked_s",
            "wrong_line_rings", "wrong_line_events", "unlocked_rings", "max_abs_lock_error_pm", "rms_lock_error_pm",
            "fsr_hop_events", "ber_mean_worst", "heater_sat_s", "heater_low_rail_s", "time_to_lock_s",
            "monitor_dev_ua_max")


#: Measured engine speed used by :func:`estimate` (docs/handoff/perf.md section 8.5, 8-core M2 on AC power, warm
#: numba cache; docs/ENGINE.md section 9) and the memory model (measured for this module, g26, histogram off/on).
PERF_REFERENCE = {
    "source": "docs/handoff/perf.md section 8.5 (round 2, 2026-10-10) and docs/ENGINE.md sections 5 and 9",
    "us_per_tick_b1_fixed": 9.3,          # B = 1, fixed 1 us tick: 9.1-9.4 us
    "us_per_world_tick_parallel": 2.1,    # B = 64, 8 threads: 2.0-2.3 us per world-tick
    "auto_factor_b1_10khz": 2.95 / 9.3,   # B = 1, auto policy, 10 kHz controller: 2.9-3.0 us per tick
    "auto_factor_b1_100khz": 4.9 / 9.3,   # B = 1, auto policy, 100 kHz controller: 4.8-5.1 us per tick
    "auto_factor_parallel": 1.9 / 2.1,    # B = 64, auto: 1.9 us per world-tick
    "auto_factor_b1_100khz_ramp": 6.5 / 9.3,  # measured here: B = 1, auto, 100 kHz pi_lock_c, soak ramp (A4
                                          # convergence: 1.218e9 ticks in 7905 s, load 2-3)
    "python_us_per_edge": 300.0,          # Python controller path: ~100-300 us per edge (ENGINE.md 5; pi_lock ~0.3 ms
                                          # measured from the scorecard); controller dependent: wdm_supervisor at
                                          # B = 8 measured ~2 ms per edge (acceptance B5)
    "python_us_per_edge_per_world": 2.0,  # assumed growth of the per-edge cost with B (observation packing)
    "setup_s": 1.0,                       # realize + Plant build + settle (measured 0.6-1.7 s for B = 1..64)
    "quasi_static_s_per_point_world": 0.012,  # runner.quasi_static, measured: 144 points of g26 in 1.7 s (A7)
    "cold_compile_s": 110.0,              # empty numba cache: 104-110 s, peak RSS 2.0-2.3 GB
    "cold_compile_gb": 2.3,
    "ram_base_gb": 0.24,                  # measured: B = 1 run 0.24 GB peak RSS
    "ram_mb_per_world": 1.55,             # measured: B = 512 1.03 GB (histogram off)
    "ram_mb_per_world_histogram": 2.1,    # measured: B = 128 with the histogram 0.70 GB
}


class ExperimentError(ValueError):
    """An experiment file or option is invalid, or an experiment cannot run as asked."""


# ================================================================================================ extension schema
@dataclass(frozen=True)
class OptionKey:
    """One experiment-layer key ``experiment.<name>``: this module's strict validation of it (the key is also in
    mrm/params/schema.py since 2026-10-10, with the same default)."""
    name: str
    type: str                 # bool | int | float | str | enum | list | map
    default: Any = None
    doc: str = ""
    enum: tuple = ()


EXTENSION_KEYS: tuple[OptionKey, ...] = (
    OptionKey("start", "enum", None,
              "how the plant starts: 'cold' = heaters at code_min, reset protocol sim.reset_protocol (g26: "
              "laser_ramp), cold thermal lags (a power-up); 'cold_settled' = heaters at code_min, thermal state "
              "settled from the cold branch, lasers on at t = 0 (branch_low); 'warm' = the quasi-static oracle lock "
              "codes with the thermal state settled on the hot branch (a steady lock; runner heater_code="
              "'quasi_static_reachable', settle=True, reset_protocol='branch_high': a ring that its heater-up order "
              "cannot lock is moved to the next, bluer order, so sampled worlds differ from heater_code="
              "'quasi_static'). Default: the scenario's ResetSpec (warm_start -> warm, cold_start -> cold), else "
              "cold", STARTS),
    OptionKey("record", "list", None,
              "Truth records for trace.h5: strings 'field@decimation:reducer' (decimation in ticks or 'auto'; "
              "reducer mean | min | max | last | envelope) or {channel, decimation, reducer} maps; [] records "
              "nothing. Default: kind run -> default_records(); every other kind -> nothing (metrics only)"),
    OptionKey("corners", "list", None,
              "named corners: corner preset names, corner files given by path (copied into inputs/) or {name, "
              "alts: {path: alternative}} maps; their alts are part of the experiment hash. Default: compare and "
              "robust -> NAMED_CORNERS (07 4.8); other kinds -> none"),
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
              "a run directory (or its convergence.json) whose 07 P0-10 certificate covers this compressed "
              "scenario, plant and code (mrm.sim.manifest.code_fingerprint); without it a compressed run performs "
              "the convergence experiment first. The path is recorded as given; a rerun takes the certificate from "
              "its own convergence.json"),
    OptionKey("compression_factors", "list", (1.0, 10.0, 100.0),
              "time-compression factors of the convergence experiment (07 P0-10: 1, 10, 100)"),
    OptionKey("histogram", "bool", False, "detuning histogram accumulators (07 P0-8; ~2.1 MB per world)"),
    OptionKey("oracle", "bool", True, "the in-kernel oracle (OMA penalty; needed by lock_reference oracle)"),
    OptionKey("p_in_w", "float", None,
              "quasi_static: power per line at the chip in W (default the plant's own; BND-4 is stated at 1 mW "
              "into the MRM)"),
    OptionKey("max_worlds_per_plant", "int", 512,
              "largest B in one Plant (~1.55 MB per world); sample-mode Monte Carlo runs in chunks with advanced "
              "seed bases (the same worlds, 07 P1-13); lhs needs every world in one Plant"),
    OptionKey("rank_metrics", "list", None, "compare: world-level metrics to rank by (default RANK_METRICS)"),
    OptionKey("score_from_s", "float", None,
              "the metrics accumulate from this time on (runner option score_from_s): a controller's start-up "
              "(pi_lock maps the peak through the resonance in its first ~3 ms) is left out of every metric of the "
              "main and convergence runs; traces still cover the whole run. Default 0 (score everything)"),
)


_EXT = {k.name: k for k in EXTENSION_KEYS}


def _is_extension(name: str) -> bool:
    """True when ``experiment.<name>`` is one of this module's keys and mrm.params does not know it yet."""
    from mrm.params import schema as sch
    path = f"experiment.{name}"
    return name in _EXT and sch.lookup(path) is None and not sch.is_open(path)


def _check_experiment_key(name: str, where: str) -> None:
    """Raise for ``experiment.<name>`` that neither mrm.params nor this module knows, with a did-you-mean over
    both key sets."""
    import difflib

    from mrm.params import schema as sch
    path = f"experiment.{name}"
    if name in _EXT or sch.lookup(path) is not None or sch.is_open(path) or any(
            k.startswith(path + ".") for k in sch.SCHEMA):
        return
    known = sorted({k.split(".")[1] for k in sch.SCHEMA if k.startswith("experiment.")} | set(_EXT))
    near = difflib.get_close_matches(name, known, n=2)
    raise ExperimentError(f"{where}: unknown key experiment.{name}" + (f" (did you mean {near[0]!r}?)" if near else
                                                                        f"; known: {known}"))


def _check_option(k: OptionKey, v: Any) -> Any:
    """Validate one extension value against its OptionKey (strict); returns the normalized value."""
    if v is None:
        return None
    t = k.type
    bad = ExperimentError(f"experiment.{k.name}: expected {t}, got {v!r}")
    if t == "bool":
        if not isinstance(v, (bool, np.bool_)):
            raise bad
        return bool(v)
    if t == "int":
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise bad
        return int(v)
    if t == "float":
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise bad
        return float(v)
    if t == "str":
        if not isinstance(v, (str, Path)):
            raise bad
        return str(v)
    if t == "enum":
        if v not in k.enum:
            raise ExperimentError(f"experiment.{k.name}: {v!r} is not one of {list(k.enum)}")
        return v
    if t == "list":
        if isinstance(v, (str, bytes)) or not isinstance(v, (list, tuple)):
            raise bad
        return list(v)
    if t == "map":
        if not isinstance(v, Mapping):
            raise bad
        return dict(v)
    raise ExperimentError(f"experiment.{k.name}: unknown option type {t!r}")  # pragma: no cover
