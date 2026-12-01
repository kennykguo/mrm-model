# Choose the worlds and parameters for each case and run one case against the plant.
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from mrm.sim.experiments.configuration import (
    Experiment,
    _corners,
    _corners_from_names,
    _override_str,
)
from mrm.sim.experiments.recording import assembly_standard_records, assembly_experiment_records
from mrm.sim.experiments.settings import (
    KINDS,
    NAMED_CORNERS,
    STARTS,
    ExperimentError,
)
from mrm.sim.metrics import RecordSpec


# cases
# one runner call of an experiment (also what `estimate` costs).
@dataclass
class Case:
    label: str
    controller: dict | None = None            # {name, params, overrides, alts, start, label}
    overrides: tuple = ()
    alts: dict = field(default_factory=dict)
    batch: int = 1
    seeds: dict | None = None
    uncertainty: str = "nominal"
    variation: str = "off"
    scenario: Any = None                      # None - the config's scenario section - or a Scenario
    duration_s: float = 0.0
    record: list | None = None                # RecordSpec list or None (resolved at execution when 'default')
    record_default: bool = False
    start: str = "cold"
    self_reference: dict | None = None
    group: str = ""
    meta: dict = field(default_factory=dict)


# Outcome of one case - the streaming ring metrics (plus derived metrics), traces, final Truth fields, the runner's manifest inputs, warnings and wall time.
@dataclass
class CaseResult:
    label: str
    metrics: dict
    trace: dict | None
    truth_final: dict
    manifest_inputs: dict
    wall_s: float
    warnings: list
    reference: dict | None = None
    group: str = ""
    meta: dict = field(default_factory=dict)


# What `run` returns.
# summary holds the kind-specific reduction also saved in metrics.json.
# report holds the text report.
# passed is the acceptance or robust criteria outcome, or None when no criteria apply.
# status is ok, failed for unmet criteria, or refused for unvalidated compression.
# run_dir is the saved directory, or None when no run is written.
@dataclass
class ExperimentResult:
    kind: str
    name: str
    experiment_hash: str
    cases: dict
    summary: dict
    report: str
    passed: bool | None
    status: str
    run_dir: Path | None
    wall_s: float
    manifest: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    # the metrics of the main case (kind run) or of the only case - else {label: metrics}.
    @property
    def metrics(self) -> dict:
        if "main" in self.cases:
            return self.cases["main"].metrics
        if len(self.cases) == 1:
            return next(iter(self.cases.values())).metrics
        return {k: v.metrics for k, v in self.cases.items()}


# a controller entry {name, params, overrides, alts, start, label} from a name or a mapping (checked).
def _controller_entry(e) -> dict:
    if isinstance(e, str):
        return {"name": e, "params": {}, "overrides": [], "alts": {}, "start": None, "label": e}
    if not isinstance(e, Mapping) or "name" not in e:
        raise ExperimentError(f"controller entry {e!r}: a name or {{name, params, overrides, alts, start, label}}")
    bad = set(e) - {"name", "params", "overrides", "alts", "start", "label"}
    if bad:
        raise ExperimentError(f"controller entry {e.get('name')}: unknown keys {sorted(bad)}")
    st = e.get("start")
    if st is not None and st not in STARTS:
        raise ExperimentError(f"controller entry {e['name']}: start {st!r} not in {STARTS}")
    ov = e.get("overrides") or []
    if isinstance(ov, Mapping):
        ov = [f"{k}={v}" for k, v in ov.items()]
    return {"name": str(e["name"]), "params": dict(e.get("params") or {}), "overrides": [str(x) for x in ov],
            "alts": dict(e.get("alts") or {}), "start": st, "label": str(e.get("label", e["name"]))}


# build a controller entry from this Config's controller section.
# rebuild entries marked `from_config` from each case's Config so sweeps over controller.name and controller.params.<p> reach the controller.
def _controller_from_cfg(cfg) -> dict | None:
    name = cfg.helper_device_value("controller.name")
    if not name:
        return None
    prm = cfg.helper_device_value("controller.params", {})
    if not isinstance(prm, Mapping):
        raise ExperimentError("controller.params must be a mapping of controller options")
    return {"name": str(name), "params": prm, "overrides": [], "alts": {}, "start": None, "label": str(name),
            "from_config": True}


# the entry of the experiment's `controller` section (None - open loop).
def _main_controller(exp: Experiment) -> dict | None:
    return _controller_from_cfg(exp.cfg)


# choose the case start state.
# use the controller entry first, then experiment.start, then the scenario's ResetSpec.
# a warm ResetSpec selects warm.
# Any other ResetSpec, or no setting, selects cold.
def _start_of(exp: Experiment, entry: dict | None, sc) -> str:
    if entry is not None and entry.get("start"):
        return entry["start"]
    s = exp.options.get("start")
    if s:
        return s
    rs = getattr(sc, "reset", None)
    if rs is not None:
        return "warm" if rs.start == "warm" else "cold"
    return "cold"


# the runner options of a start state (STARTS).
def _start_kwargs(start: str) -> dict:
    if start == "warm":
        # the oracle lock codes of solve_locked_steady_state, with a ring that its heater-up order cannot lock (negative heater power) moved to the next, bluer order (the codes are identical when every ring has one, for example in the nominal g26 world)
        return {"heater_code": "locked_steady_state_reachable", "settle": True, "reset_protocol": "branch_high"}
    if start == "cold_settled":
        return {"settle": True, "reset_protocol": "branch_low"}
    return {}


# Plant ticks per controller period (1 without a controller rate).
def _period_ticks(cfg) -> int:
    dt = float(cfg.helper_device_value("sim.dt_plant_s"))
    rate = cfg.helper_device_value("controller_interface.update_rate_hz")
    return max(1, int(round(1.0 / (float(rate) * dt)))) if rate else 1


# the Scenario of a config's scenario section.
def _scenario(cfg):
    from mrm.scenarios import registry as scenario_registry
    return scenario_registry.assembly_scenario_from_config(cfg)


# True when a component of the scenario sets the base temperature (absolute thermal.t_base_k).
def _drives_base_temperature(sc) -> bool:
    return any(c.signal in ("thermal.t_base_k",) and getattr(c, "absolute", False) for c in sc.helper_all_disturbances)


# the static scenario with the main scenario's signal defaults (ambient, bias, transition density).
def _self_ref_scenario(sc):
    from mrm.scenarios import library
    if _drives_base_temperature(sc):
        raise ExperimentError(f"experiment.self_reference: scenario {sc.name!r} drives the base temperature with "
                              f"a component (its operating point at t = 0 is not a static one); use "
                              f"metrics.lock_reference oracle or line")
    return library.assembly_static().assembly_scenario_variant(defaults=dict(sc.defaults), reset=sc.reset)


# the controller object of an entry (None - open loop).
def _make_controller(entry: dict | None):
    if entry is None:
        return None
    from mrm.control import registry
    return registry.create(entry["name"], dict(entry.get("params") or {}))


# the final Truth as a dict of arrays (for trace.h5).
def _truth_dict(t) -> dict:
    out = {k: np.asarray(v) for k, v in (t.fields or {}).items()}
    for k in ("p_chip_w", "p_out_w", "lam_m", "t_obs"):
        v = getattr(t, k, None)
        if v is not None:
            out[k] = np.asarray(v)
    out["tick"] = np.asarray(t.tick)
    return out


# choose a monitor-envelope window length in plant ticks.
# scoring starts at sf_ticks and the run ends at n_ticks.
# a window must start at the scoring boundary to avoid mixing unscored startup into its extremes.
# a window must end at the run boundary to include the last ticks.
# the greatest common divisor of the two boundaries satisfies both with the fewest windows.
# use that divisor if it gives at most max_windows windows.
# Otherwise choose the smallest divisor of sf_ticks at or above the minimum window length.
# this can leave an incomplete final window unrecorded.
# if no divisor is possible, use the minimum length and discard the window that crosses the scoring boundary.
def _monitor_decimation(n_ticks: int, sf_ticks: int, max_windows: int = 10_000) -> int:
    total_ticks, score_start_tick = int(n_ticks), int(sf_ticks)
    min_window_ticks = max(1, -(-total_ticks // max_windows))
    aligned_window_ticks = math.gcd(total_ticks, score_start_tick) if score_start_tick > 0 else total_ticks
    if aligned_window_ticks >= min_window_ticks:
        return aligned_window_ticks
    if score_start_tick >= min_window_ticks:
        return min(window_ticks for window_ticks in range(min_window_ticks, score_start_tick + 1)
                   if score_start_tick % window_ticks == 0)
    return min_window_ticks


# the runner options that come from the extension keys (threads, histogram, oracle).
def _runner_kwargs(exp: Experiment) -> dict:
    return {"n_threads": exp.n_threads, "histogram": bool(exp.option("histogram")), "oracle": bool(exp.option(
        "oracle"))}


# run one case and its optional self-reference pre-run.
# the pre-run measures each ring's steady detuning in pm and monitor current in A under static conditions.
# start the main run again with the same worlds, controller and start settings.
# use the measured detuning as its lock target.
# Monitor min/max windows then give current errors relative to that operating point.
# a side-of-fringe lock has a deliberate offset from the line and oracle.
# this reference measures loop dynamics around that offset.
# return metrics, traces, final Truth, provenance, warnings and wall time in s.
def _execute(exp: Experiment, case: Case, log: Callable = None) -> CaseResult:
    from mrm.sim import runner
    t0 = time.perf_counter()
    # rebuild a from_config controller from this case so controller.params sweeps take effect
    cfg, entry, ov, alts = _case_config(exp, case)
    sc = case.scenario if case.scenario is not None else _scenario(cfg)
    start_kw = _start_kwargs(case.start)
    seeds = case.seeds if case.seeds is not None else exp.seeds
    n_ticks = int(round(case.duration_s / float(cfg.helper_device_value("sim.dt_plant_s"))))
    record = case.record
    if case.record_default:
        record = assembly_standard_records(n_ticks, _period_ticks(cfg))
    ref = None
    metrics_kw: dict = {}
    caught: list[str] = []
    runner_kw = _runner_kwargs(exp)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        if case.self_reference is not None:
            ref_opts = dict(case.self_reference)
            dur = float(ref_opts.get("duration_s", 0.02))
            win = float(ref_opts.get("window_s", 0.005))
            dt_s = float(cfg.helper_device_value("sim.dt_plant_s"))
            period = _period_ticks(cfg)
            # keep about 10 mean samples in the reference window, each spanning whole controller periods
            ref_dec = max(period, period * int(round(win / dt_s / 10.0 / period)))
            rec = [RecordSpec("detuning_m", ref_dec, "mean"), RecordSpec("i_monitor_a", ref_dec, "mean")]
            pre_run = runner.run(cfg, _make_controller(entry), _self_ref_scenario(sc), duration_s=dur,
                                 batch=case.batch, seeds=seeds, record=rec, uncertainty=case.uncertainty,
                                 variation=case.variation, **start_kw, **runner_kw)
            pre_trace = pre_run.trace
            t_end = np.asarray(pre_trace[rec[0].packing_record_key]["t_s"])            # window end times in s
            # include only complete windows inside the final window_s of the pre-run
            in_window = ((t_end - ref_dec * dt_s) >= (t_end[-1] - win) - 0.5 * dt_s if t_end.size
                         else np.zeros(0, bool))
            if not np.any(in_window):
                raise ExperimentError(f"experiment.self_reference: no complete {ref_dec}-tick window inside the last "
                                      f"window_s = {win} s of the {dur} s pre-run")
            d_ref = np.median(np.asarray(pre_trace[rec[0].packing_record_key]["value"])[in_window], axis=0) * 1e12    # (B, N) pm
            i_ref = np.median(np.asarray(pre_trace[rec[1].packing_record_key]["value"])[in_window], axis=0)           # (B, N) A
            ref = {"d_ref_pm": d_ref, "i_monitor_ref_a": i_ref, "duration_s": dur, "window_s": win,
                   "wall_s": pre_run.wall_s, "n_windows": int(np.sum(in_window))}
            metrics_kw = {"lock_reference": "target", "lock_target_pm": d_ref}
            # align monitor-envelope windows with the scoring boundaries when possible.
            # Taking min/max over these window extremes preserves the exact extremes of all recorded ticks.
            sf_ticks = int(round(float(exp.option("score_from_s") or 0.0) / dt_s))
            mon_dec = _monitor_decimation(n_ticks, sf_ticks)
            mon = [RecordSpec("i_monitor_a", mon_dec, "min"), RecordSpec("i_monitor_a", mon_dec, "max")]
            have = {r.packing_record_key for r in (record or [])}
            record = list(record or []) + [r for r in mon if r.packing_record_key not in have]
        score_from_s = exp.option("score_from_s")
        res = runner.run(cfg, _make_controller(entry), sc, duration_s=case.duration_s, batch=case.batch,
                         seeds=seeds, record=record or None, metrics=metrics_kw or None,
                         uncertainty=case.uncertainty, variation=case.variation,
                         **({"score_from_s": score_from_s} if score_from_s else {}), **start_kw, **runner_kw)
    for w in wl:
        msg = f"{w.category.__name__}: {w.message}"
        if msg not in caught:
            caught.append(msg)
    metrics = dict(res.metrics)
    ws_info = (res.manifest_inputs.get("warm_start") or {})
    if ws_info.get("no_code") is not None:
        metrics["warm_start_no_code"] = np.asarray(ws_info["no_code"], bool)
    if ws_info.get("supply_limited") is not None:
        metrics["warm_start_supply_limited"] = np.asarray(ws_info["supply_limited"], bool)            # (B,)
    if ws_info.get("order_hopped") is not None:
        metrics["warm_start_order_hopped"] = np.asarray(ws_info["order_hopped"], bool)
    if ref is not None and res.trace:
        t_w = np.asarray(res.trace[mon[0].packing_record_key]["t_s"])
        keep = (t_w - mon_dec * dt_s) >= float(exp.option("score_from_s") or 0.0) - 0.5 * dt_s   # windows after it
        lo = np.asarray(res.trace[mon[0].packing_record_key]["value"])[keep]
        hi = np.asarray(res.trace[mon[1].packing_record_key]["value"])[keep]
        iref = ref["i_monitor_ref_a"]
        with np.errstate(divide="ignore", invalid="ignore"):
            metrics["monitor_error_pct_min"] = ((lo.min(axis=0) - iref) / iref * 100.0 if lo.size
                                                else np.full_like(iref, np.nan))
            metrics["monitor_error_pct_max"] = ((hi.max(axis=0) - iref) / iref * 100.0 if hi.size
                                                else np.full_like(iref, np.nan))
            metrics["monitor_dev_ua_max"] = (np.maximum(np.abs(hi.max(axis=0) - iref), np.abs(lo.min(axis=0) - iref))
                                             * 1e6 if lo.size else np.full_like(iref, np.nan))
    wall = time.perf_counter() - t0
    manifest_inputs = dict(res.manifest_inputs)
    manifest_inputs["start"] = case.start
    manifest_inputs["controller_entry"] = entry
    manifest_inputs["overrides"] = ov
    manifest_inputs["alts"] = alts
    manifest_inputs["case_config_hash"] = cfg.helper_device_fingerprint()
    if log:
        log(f"  {case.label}: B = {case.batch}, {case.duration_s:g} s simulated, {wall:.1f} s wall")
    return CaseResult(label=case.label, metrics=metrics, trace=res.trace, truth_final=_truth_dict(res.truth_final),
                      manifest_inputs=manifest_inputs, wall_s=wall, warnings=caught, reference=ref, group=case.group,
                      meta=dict(case.meta))


# planning
# experiment.duration_s, else the scenario's duration (compressed, whole ticks).
def _duration(exp: Experiment, sc=None) -> float:
    d = exp.duration_s
    if d is not None:
        return d
    if sc is not None and getattr(sc, "duration_s", None):
        dt = float(exp.cfg.helper_device_value("sim.dt_plant_s"))
        return round(float(sc.duration_s) / float(sc.time_compression) / dt) * dt
    raise ExperimentError("experiment.duration_s is required (the scenario declares no duration)")


# (uncertainty, variation) of a case - the experiment's own values when the file or --set gives them, else the kind's defaults.
def _uncertainty_variation(exp: Experiment, *, default_unc: str, default_var: str) -> tuple[str, str]:
    u = exp.get("experiment.uncertainty") if exp.given("experiment.uncertainty") else default_unc
    v = exp.get("experiment.variation") if exp.given("experiment.variation") else default_var
    return str(u), str(v)


# build the cases for this experiment kind without running the engine.
# `run` has one main case with batch worlds and default Truth records.
# `sweep` follows the Cartesian product of grid axes.
# `mc` chunks sample-mode worlds at max_worlds_per_plant and offsets all seeds by the first world.
# a Latin-hypercube design must stay in one Plant because its samples depend on the total world count.
# `compare` uses each controller on a nominal world, named corners and n_mc worlds.
# `robust` uses the same sets for one controller.
# both default to NAMED_CORNERS and 256 Latin-hypercube worlds.
# `acceptance` uses a main case with batch worlds, then only the corners and n_mc worlds requested.
# these kinds default to metrics only.
# return no cases for locked_steady_state because its handler uses a static grid.
# `assembly_single_run` adds convergence cases when compression needs validation.
# `estimate` includes their cost separately.
def _plan(exp: Experiment) -> list[Case]:
    kind = exp.kind
    if kind not in KINDS:
        raise ExperimentError(f"experiment.kind {kind!r} not in {KINDS}")
    cfg = exp.cfg
    sc = _scenario(cfg)
    if kind == "locked_steady_state":
        return []
    ctrl = _main_controller(exp)
    sref = exp.option("self_reference")
    if kind == "run":
        u, v = _uncertainty_variation(exp, default_unc=str(exp.get("experiment.uncertainty")),
                                      default_var=str(exp.get("experiment.variation")))
        rec = exp.option("record")
        n_ticks = int(round(_duration(exp, sc) / float(cfg.helper_device_value("sim.dt_plant_s"))))
        return [Case("main", controller=ctrl, batch=exp.batch, uncertainty=u, variation=v,
                     duration_s=_duration(exp, sc), record=None if rec is None else assembly_experiment_records(
                         rec, n_ticks=n_ticks, period_ticks=_period_ticks(cfg)),
                     record_default=rec is None, start=_start_of(exp, ctrl, sc), self_reference=sref)]
    dur = _duration(exp, sc)
    n_ticks = int(round(dur / float(cfg.helper_device_value("sim.dt_plant_s"))))
    rec_opt = exp.option("record")
    rec = assembly_experiment_records(rec_opt, n_ticks=n_ticks, period_ticks=_period_ticks(cfg)) if rec_opt else None
    if kind == "sweep":
        cases = []
        for i, (assign, ov, alts, centry) in enumerate(_grid_points(exp)):
            c = centry if centry is not None else ctrl
            u, v = _uncertainty_variation(exp, default_unc=str(exp.get("experiment.uncertainty")),
                                          default_var=str(exp.get("experiment.variation")))
            cases.append(Case(f"point_{i:03d}", controller=c, overrides=tuple(ov), alts=alts, batch=exp.batch,
                              uncertainty=u, variation=v, duration_s=dur, record=rec,
                              start=_start_of(exp, c, sc), self_reference=sref, group="sweep",
                              meta={"assignment": assign}))
        return cases
    if kind == "mc":
        n = exp.n_mc or exp.batch
        u, v = _uncertainty_variation(exp, default_unc=str(exp.get("experiment.uncertainty")),
                                      default_var=str(exp.get("experiment.variation")))
        if u == "nominal":
            raise ExperimentError("experiment.kind mc needs experiment.uncertainty sample or lhs")
        cap = int(exp.option("max_worlds_per_plant"))
        if u == "lhs" and n > cap:
            raise ExperimentError(f"a Latin hypercube of {n} worlds must run in one Plant (the design depends on "
                                  f"B); raise experiment.max_worlds_per_plant above {cap} or use fewer worlds")
        cases = []
        for j, b0 in enumerate(range(0, n, cap)):
            B = min(cap, n - b0)
            sd = {k: v0 + b0 for k, v0 in exp.seeds.items()}
            cases.append(Case(f"worlds_{j:02d}" if n > cap else "worlds", controller=ctrl, batch=B, seeds=sd,
                              uncertainty=u, variation=v, duration_s=dur, record=rec,
                              start=_start_of(exp, ctrl, sc), self_reference=sref, group="mc",
                              meta={"first_world": b0}))
        return cases
    if kind in ("compare", "robust", "acceptance"):
        if kind == "compare":
            ents = exp.get("experiment.controllers")
            entries = [_controller_entry(e) for e in (ents or [])]
            if not entries:
                if ctrl is None:
                    raise ExperimentError("compare needs experiment.controllers (or a controller)")
                entries = [ctrl]
            labels = [e["label"] for e in entries]
            if len(set(labels)) != len(labels):
                raise ExperimentError(f"compare: duplicate controller labels {labels}; set label: on the entries")
        else:
            if ctrl is None and kind == "robust":
                raise ExperimentError("robust needs a controller section")
            entries = [ctrl]
        corners = _corners(exp, NAMED_CORNERS if kind in ("compare", "robust") else ())
        n_mc = exp.n_mc if exp.n_mc is not None else (256 if kind in ("compare", "robust") else 0)
        cases = []
        for e in entries:
            lab = e["label"] if e is not None else "open_loop"
            st = _start_of(exp, e, sc)
            if kind == "acceptance":
                u, v = _uncertainty_variation(exp, default_unc="nominal", default_var="off")
                cases.append(Case("main" if len(entries) == 1 else f"{lab}/main", controller=e, batch=exp.batch,
                                  uncertainty=u, variation=v, duration_s=dur, record=rec, start=st,
                                  self_reference=sref, group=lab, meta={"set": "main"}))
            else:
                cases.append(Case(f"{lab}/nominal", controller=e, batch=1, uncertainty="nominal", variation="off",
                                  duration_s=dur, record=rec, start=st, self_reference=sref, group=lab,
                                  meta={"set": "nominal"}))
            for cn, calts in corners:
                cases.append(Case(f"{lab}/corner/{cn}", controller=e, alts=calts, batch=1, uncertainty="nominal",
                                  variation="off", duration_s=dur, record=rec, start=st, self_reference=sref,
                                  group=lab, meta={"set": "corner", "corner": cn}))
            if n_mc:
                u, v = _uncertainty_variation(exp, default_unc="lhs", default_var=str(exp.get("experiment.variation")))
                if kind == "acceptance" and not exp.given("experiment.uncertainty"):
                    u = "lhs"
                if u == "nominal":
                    raise ExperimentError(f"{kind}: n_mc worlds need experiment.uncertainty lhs or sample")
                cases.append(Case(f"{lab}/worlds", controller=e, batch=int(n_mc), uncertainty=u, variation=v,
                                  duration_s=dur, record=None, start=st, self_reference=sref, group=lab,
                                  meta={"set": "worlds"}))
        return cases
    raise ExperimentError(f"unhandled kind {kind}")  # pragma: no cover


# build the sweep grid's Cartesian product in grid-key order.
# ordinary keys set config paths in config units.
# `alt:<path>` selects a leaf alternative or uncertainty entry.
# `corner` merges a corner's alternatives.
# `controller` selects a controller entry.
# return one (assignment, overrides, alts, controller entry) tuple per point.
def _grid_points(exp: Experiment) -> list[tuple[dict, list[str], dict, dict | None]]:
    grid = exp.grid
    if not grid:
        raise ExperimentError("experiment.kind sweep needs experiment.grid {key: [values]}")
    keys = list(grid)
    axis_values = []
    for k in keys:
        v = grid[k]
        if not isinstance(v, (list, tuple)) or not v:
            raise ExperimentError(f"experiment.grid.{k}: a non-empty list of values")
        axis_values.append(list(v))
    points = []
    for combo in itertools.product(*axis_values):
        overrides, alts, controller_entry = [], {}, None
        assignment = {}
        for k, v in zip(keys, combo):
            assignment[k] = v
            if k == "corner":
                alts.update(_corners_from_names([v], exp)[0][1])
            elif k == "controller":
                controller_entry = _controller_entry(v)
            elif k.startswith("alt:"):
                alts[k[4:]] = str(v)
            else:
                overrides.append(_override_str(k, v))
        points.append((assignment, overrides, alts, controller_entry))
    return points


# compression convergence
# hash the config, start state, world definitions and scoring settings covered by a certificate.
# omit the experiment section and scenario.time_compression.
# this lets one certificate cover another duration or compression factor with the same plant, controller and scenario.
# `worlds` holds batch, uncertainty, variation, seeds and score_from_s.
# a nominal-world certificate cannot cover sampled worlds.
def plant_fingerprint(cfg, start: str, worlds: Mapping | None = None) -> str:
    from mrm.sim.manifest import packing_json_value
    tree = copy.deepcopy(cfg.packing_device_tree())
    tree.pop("experiment", None)
    if isinstance(tree.get("scenario"), dict):
        tree["scenario"].pop("time_compression", None)
    blob = json.dumps({"tree": tree, "start": start, "worlds": packing_json_value(dict(worlds or {}))}, sort_keys=True,
                      default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


# the world-defining settings of a case (plant_fingerprint `worlds`).
def _worlds_of(exp: Experiment, case: Case) -> dict:
    return {"batch": int(case.batch), "uncertainty": case.uncertainty, "variation": case.variation,
            "seeds": dict(case.seeds if case.seeds is not None else exp.seeds),
            "score_from_s": float(exp.option("score_from_s") or 0.0)}


# a ConvergenceCertificate from a run directory or its convergence.json (a relative path is relative to the working directory).
def load_certificate(path: str | Path):
    from mrm.scenarios import ConvergenceCertificate
    p = Path(path)
    if p.is_dir():
        p = p / "convergence.json"
    if not p.exists():
        raise ExperimentError(f"no convergence certificate at {p}")
    with open(p) as f:
        d = json.load(f)
    cert = d.get("certificate")
    if not cert:
        raise ExperimentError(f"{p}: the convergence experiment did not produce a certificate (it failed)")
    return ConvergenceCertificate.assembly_recorded_certificate(cert)


# resolve one case's Config, controller entry, overrides and alternatives.
# apply the case's overrides first and the controller entry's overrides second.
# Rebuild a `from_config` controller from the resolved Config so controller parameter sweeps take effect.
# return all four values.
def _case_config(exp: Experiment, case: Case):
    entry = case.controller
    overrides = list(case.overrides) + (list(entry.get("overrides", [])) if entry else [])
    alts = dict(case.alts)
    if entry:
        alts.update(entry.get("alts") or {})
    cfg = exp.config(tuple(overrides), alts)
    if entry is not None and entry.get("from_config"):
        entry = _controller_from_cfg(cfg)
    return cfg, entry, overrides, alts
