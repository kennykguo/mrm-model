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
    _ov_str,
)
from mrm.sim.experiments.scoring import (
    default_records,
    parse_records,
)
from mrm.sim.experiments.settings import (
    KINDS,
    NAMED_CORNERS,
    STARTS,
    ExperimentError,
)
from mrm.sim.metrics import RecordSpec


# ================================================================================================ cases
@dataclass
class Case:
    """One runner call of an experiment (also what :func:`estimate` costs)."""
    label: str
    controller: dict | None = None            # {name, params, overrides, alts, start, label}
    overrides: tuple = ()
    alts: dict = field(default_factory=dict)
    batch: int = 1
    seeds: dict | None = None
    uncertainty: str = "nominal"
    variation: str = "off"
    scenario: Any = None                      # None: the config's scenario section; or a Scenario
    duration_s: float = 0.0
    record: list | None = None                # RecordSpec list or None (resolved at execution when 'default')
    record_default: bool = False
    start: str = "cold"
    self_reference: dict | None = None
    group: str = ""
    meta: dict = field(default_factory=dict)


@dataclass
class CaseResult:
    """Outcome of one case: the summarize() metrics (plus derived metrics), traces, final Truth fields, the
    runner's manifest inputs, warnings and wall time."""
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


@dataclass
class ExperimentResult:
    """What :func:`run` returns. ``summary``: the kind-specific reduction (also in metrics.json); ``report``: the
    text report; ``passed``: acceptance / robust criteria outcome (None when the kind has none); ``status``: 'ok',
    'failed' (criteria) or 'refused' (an unvalidated compression); ``run_dir``: the run directory (None when not
    written)."""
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

    @property
    def metrics(self) -> dict:
        """The metrics of the main case (kind run) or of the only case; else {label: metrics}."""
        if "main" in self.cases:
            return self.cases["main"].metrics
        if len(self.cases) == 1:
            return next(iter(self.cases.values())).metrics
        return {k: v.metrics for k, v in self.cases.items()}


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


def _controller_from_cfg(cfg) -> dict | None:
    """The ``controller`` section of a Config as an entry (``from_config``: rebuilt from each case's own Config, so a
    sweep over ``controller.params.<p>`` or ``controller.name`` reaches the controller)."""
    name = cfg.get("controller.name")
    if not name:
        return None
    from mrm.scenarios.registry import unflatten
    p = cfg.open_values.get("controller.params")
    prm = dict(p) if isinstance(p, Mapping) else {}
    flat = {k[len("controller.params."):]: v for k, v in cfg.open_values.items()
            if k.startswith("controller.params.")}
    prm.update(unflatten(flat))
    return {"name": str(name), "params": prm, "overrides": [], "alts": {}, "start": None, "label": str(name),
            "from_config": True}


def _main_controller(exp: Experiment) -> dict | None:
    return _controller_from_cfg(exp.cfg)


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


def _start_kwargs(start: str) -> dict:
    if start == "warm":
        # the quasi-static oracle lock codes, a ring that its heater-up order cannot lock (negative heater power)
        # moved to the next, bluer order (integrator 2026-10-10; identical codes when every ring has one, e.g. the
        # nominal g26 world)
        return {"heater_code": "quasi_static_reachable", "settle": True, "reset_protocol": "branch_high"}
    if start == "cold_settled":
        return {"settle": True, "reset_protocol": "branch_low"}
    return {}


def _period_ticks(cfg) -> int:
    dt = float(cfg.get("sim.dt_plant_s"))
    rate = cfg.get("controller_interface.update_rate_hz")
    return max(1, int(round(1.0 / (float(rate) * dt)))) if rate else 1


def _scenario(cfg):
    from mrm.scenarios import registry as scen_registry
    return scen_registry.from_config(cfg)


def _drives_base_temperature(sc) -> bool:
    return any(c.signal in ("thermal.t_base_k",) and getattr(c, "absolute", False) for c in sc.all_components)


def _self_ref_scenario(sc):
    """The static scenario with the main scenario's signal defaults (ambient, bias, transition density)."""
    from mrm.scenarios import library as lib
    if _drives_base_temperature(sc):
        raise ExperimentError(f"experiment.self_reference: scenario {sc.name!r} drives the base temperature with "
                              f"a component (its operating point at t = 0 is not a static one); use "
                              f"metrics.lock_reference oracle or line")
    return lib.static().replace(defaults=dict(sc.defaults), reset=sc.reset)


def _make_controller(entry: dict | None):
    if entry is None:
        return None
    from mrm.control import registry
    return registry.create(entry["name"], dict(entry.get("params") or {}))


def _truth_dict(t) -> dict:
    out = {k: np.asarray(v) for k, v in (t.fields or {}).items()}
    for k in ("p_chip_w", "p_out_w", "lam_m", "t_obs"):
        v = getattr(t, k, None)
        if v is not None:
            out[k] = np.asarray(v)
    out["tick"] = np.asarray(t.tick)
    return out


def _monitor_decimation(n_ticks: int, sf_ticks: int, max_windows: int = 10_000) -> int:
    """Window length (ticks) of the monitor min / max record of a self-referenced run.

    The windows must start at the scoring start ``sf_ticks`` (a window that straddles it would mix the unscored
    start-up into the extremes) and should end at ``n_ticks`` (the record keeps complete windows only, so a remainder
    would leave the last ticks unjudged). The largest common divisor g = gcd(n_ticks, sf_ticks) does both with the
    fewest windows; it is used when it keeps <= max_windows windows. Otherwise the smallest divisor of sf_ticks that
    keeps <= max_windows windows (the last n_ticks mod d ticks are then not covered), else that minimum length (the
    window holding the scoring start is dropped)."""
    n, sf = int(n_ticks), int(sf_ticks)
    lo = max(1, -(-n // max_windows))
    g = math.gcd(n, sf) if sf > 0 else n
    if g >= lo:
        return g
    if sf >= lo:
        return min(d for d in range(lo, sf + 1) if sf % d == 0)
    return lo


def _runner_kwargs(exp: Experiment) -> dict:
    return {"n_threads": exp.n_threads, "histogram": bool(exp.option("histogram")), "oracle": bool(exp.option(
        "oracle"))}


def _execute(exp: Experiment, case: Case, log: Callable = None) -> CaseResult:
    """Run one case (and its self-reference pre-run) on the engine."""
    from mrm.sim import runner
    t0 = time.perf_counter()
    # the case's own Config and controller (a from_config entry is rebuilt from it: sweeps over controller.params)
    cfg, entry, ov, alts = _case_config(exp, case)
    sc = case.scenario if case.scenario is not None else _scenario(cfg)
    start_kw = _start_kwargs(case.start)
    seeds = case.seeds if case.seeds is not None else exp.seeds
    n_ticks = int(round(case.duration_s / float(cfg.get("sim.dt_plant_s"))))
    record = case.record
    if case.record_default:
        record = default_records(n_ticks, _period_ticks(cfg))
    ref = None
    metrics_kw: dict = {}
    caught: list[str] = []
    rkw = _runner_kwargs(exp)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        if case.self_reference is not None:
            sr = dict(case.self_reference)
            dur = float(sr.get("duration_s", 0.02))
            win = float(sr.get("window_s", 0.005))
            dt_s = float(cfg.get("sim.dt_plant_s"))
            per = _period_ticks(cfg)
            # ~10 window means inside the reference window (whole controller periods): bounded memory at any B
            dec = max(per, per * int(round(win / dt_s / 10.0 / per)))
            rec = [RecordSpec("detuning_m", dec, "mean"), RecordSpec("i_monitor_a", dec, "mean")]
            pre = runner.run(cfg, _make_controller(entry), _self_ref_scenario(sc), duration_s=dur,
                             batch=case.batch, seeds=seeds, record=rec, uncertainty=case.uncertainty,
                             variation=case.variation, **start_kw, **rkw)
            tr = pre.trace
            t = np.asarray(tr[rec[0].key]["t_s"])                  # window END times
            # the windows that lie inside the last window_s of the pre-run (start >= end - window_s)
            sel = (t - dec * dt_s) >= (t[-1] - win) - 0.5 * dt_s if t.size else np.zeros(0, bool)
            if not np.any(sel):
                raise ExperimentError(f"experiment.self_reference: no complete {dec}-tick window inside the last "
                                      f"window_s = {win} s of the {dur} s pre-run")
            d_ref = np.median(np.asarray(tr[rec[0].key]["value"])[sel], axis=0) * 1e12      # (B, N) pm
            i_ref = np.median(np.asarray(tr[rec[1].key]["value"])[sel], axis=0)             # (B, N) A
            ref = {"d_ref_pm": d_ref, "i_monitor_ref_a": i_ref, "duration_s": dur, "window_s": win,
                   "wall_s": pre.wall_s, "n_windows": int(np.sum(sel))}
            metrics_kw = {"lock_reference": "target", "lock_target_pm": d_ref}
            # monitor envelope for the monitor-error metrics: windows aligned on the scoring start and on the end
            # of the run (the min / max of window extremes is exact at any decimation), at most ~10 000 windows
            sf_ticks = int(round(float(exp.option("score_from_s") or 0.0) / dt_s))
            dmon = _monitor_decimation(n_ticks, sf_ticks)
            mon = [RecordSpec("i_monitor_a", dmon, "min"), RecordSpec("i_monitor_a", dmon, "max")]
            have = {r.key for r in (record or [])}
            record = list(record or []) + [r for r in mon if r.key not in have]
        sf = exp.option("score_from_s")
        res = runner.run(cfg, _make_controller(entry), sc, duration_s=case.duration_s, batch=case.batch,
                         seeds=seeds, record=record or None, metrics=metrics_kw or None,
                         uncertainty=case.uncertainty, variation=case.variation,
                         **({"score_from_s": sf} if sf else {}), **start_kw, **rkw)
    for w in wl:
        msg = f"{w.category.__name__}: {w.message}"
        if msg not in caught:
            caught.append(msg)
    m = dict(res.metrics)
    ws_info = (res.manifest_inputs.get("warm_start") or {})
    if ws_info.get("no_code") is not None:
        m["warm_start_no_code"] = np.asarray(ws_info["no_code"], bool)
    if ws_info.get("supply_limited") is not None:
        m["warm_start_supply_limited"] = np.asarray(ws_info["supply_limited"], bool)            # (B,)
    if ws_info.get("order_hopped") is not None:
        m["warm_start_order_hopped"] = np.asarray(ws_info["order_hopped"], bool)
    if ref is not None and res.trace:
        t_w = np.asarray(res.trace[mon[0].key]["t_s"])
        keep = (t_w - dmon * dt_s) >= float(exp.option("score_from_s") or 0.0) - 0.5 * dt_s   # windows after it
        lo = np.asarray(res.trace[mon[0].key]["value"])[keep]
        hi = np.asarray(res.trace[mon[1].key]["value"])[keep]
        iref = ref["i_monitor_ref_a"]
        with np.errstate(divide="ignore", invalid="ignore"):
            m["monitor_error_pct_min"] = (lo.min(axis=0) - iref) / iref * 100.0 if lo.size else np.full_like(iref,
                                                                                                         np.nan)
            m["monitor_error_pct_max"] = (hi.max(axis=0) - iref) / iref * 100.0 if hi.size else np.full_like(iref,
                                                                                                         np.nan)
            m["monitor_dev_ua_max"] = (np.maximum(np.abs(hi.max(axis=0) - iref), np.abs(lo.min(axis=0) - iref))
                                       * 1e6 if lo.size else np.full_like(iref, np.nan))
    wall = time.perf_counter() - t0
    mi = dict(res.manifest_inputs)
    mi["start"] = case.start
    mi["controller_entry"] = entry
    mi["overrides"] = ov
    mi["alts"] = alts
    mi["case_config_hash"] = cfg.hash()
    if log:
        log(f"  {case.label}: B = {case.batch}, {case.duration_s:g} s simulated, {wall:.1f} s wall")
    return CaseResult(label=case.label, metrics=m, trace=res.trace, truth_final=_truth_dict(res.truth_final),
                      manifest_inputs=mi, wall_s=wall, warnings=caught, reference=ref, group=case.group,
                      meta=dict(case.meta))


# ================================================================================================ planning
def _duration(exp: Experiment, sc=None) -> float:
    d = exp.duration_s
    if d is not None:
        return d
    if sc is not None and getattr(sc, "duration_s", None):
        dt = float(exp.cfg.get("sim.dt_plant_s"))
        return round(float(sc.duration_s) / float(sc.time_compression) / dt) * dt
    raise ExperimentError("experiment.duration_s is required (the scenario declares no duration)")


def _unc_var(exp: Experiment, *, default_unc: str, default_var: str) -> tuple[str, str]:
    u = exp.get("experiment.uncertainty") if exp.given("experiment.uncertainty") else default_unc
    v = exp.get("experiment.variation") if exp.given("experiment.variation") else default_var
    return str(u), str(v)


def _plan(exp: Experiment) -> list[Case]:
    """The cases an experiment runs (kind-specific; the convergence cases of a compressed run are added by
    _kind_run itself and costed by :func:`estimate`)."""
    kind = exp.kind
    if kind not in KINDS:
        raise ExperimentError(f"experiment.kind {kind!r} not in {KINDS}")
    cfg = exp.cfg
    sc = _scenario(cfg)
    if kind == "quasi_static":
        return []
    ctrl = _main_controller(exp)
    sref = exp.option("self_reference")
    if kind == "run":
        u, v = _unc_var(exp, default_unc=str(exp.get("experiment.uncertainty")),
                        default_var=str(exp.get("experiment.variation")))
        rec = exp.option("record")
        n_ticks = int(round(_duration(exp, sc) / float(cfg.get("sim.dt_plant_s"))))
        return [Case("main", controller=ctrl, batch=exp.batch, uncertainty=u, variation=v,
                     duration_s=_duration(exp, sc), record=None if rec is None else parse_records(
                         rec, n_ticks=n_ticks, period_ticks=_period_ticks(cfg)),
                     record_default=rec is None, start=_start_of(exp, ctrl, sc), self_reference=sref)]
    dur = _duration(exp, sc)
    n_ticks = int(round(dur / float(cfg.get("sim.dt_plant_s"))))
    rec_opt = exp.option("record")
    rec = parse_records(rec_opt, n_ticks=n_ticks, period_ticks=_period_ticks(cfg)) if rec_opt else None
    if kind == "sweep":
        cases = []
        for i, (assign, ov, alts, centry) in enumerate(_grid_points(exp)):
            c = centry if centry is not None else ctrl
            u, v = _unc_var(exp, default_unc=str(exp.get("experiment.uncertainty")),
                            default_var=str(exp.get("experiment.variation")))
            cases.append(Case(f"point_{i:03d}", controller=c, overrides=tuple(ov), alts=alts, batch=exp.batch,
                              uncertainty=u, variation=v, duration_s=dur, record=rec,
                              start=_start_of(exp, c, sc), self_reference=sref, group="sweep",
                              meta={"assignment": assign}))
        return cases
    if kind == "mc":
        n = exp.n_mc or exp.batch
        u, v = _unc_var(exp, default_unc=str(exp.get("experiment.uncertainty")),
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
                u, v = _unc_var(exp, default_unc="nominal", default_var="off")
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
                u, v = _unc_var(exp, default_unc="lhs", default_var=str(exp.get("experiment.variation")))
                if kind == "acceptance" and not exp.given("experiment.uncertainty"):
                    u = "lhs"
                if u == "nominal":
                    raise ExperimentError(f"{kind}: n_mc worlds need experiment.uncertainty lhs or sample")
                cases.append(Case(f"{lab}/worlds", controller=e, batch=int(n_mc), uncertainty=u, variation=v,
                                  duration_s=dur, record=None, start=st, self_reference=sref, group=lab,
                                  meta={"set": "worlds"}))
        return cases
    raise ExperimentError(f"unhandled kind {kind}")  # pragma: no cover


def _grid_points(exp: Experiment) -> list[tuple[dict, list[str], dict, dict | None]]:
    """[(assignment, overrides, alts, controller entry)] for every point of the sweep grid (Cartesian product, in
    the order of the grid keys)."""
    grid = exp.grid
    if not grid:
        raise ExperimentError("experiment.kind sweep needs experiment.grid {key: [values]}")
    keys = list(grid)
    vals = []
    for k in keys:
        v = grid[k]
        if not isinstance(v, (list, tuple)) or not v:
            raise ExperimentError(f"experiment.grid.{k}: a non-empty list of values")
        vals.append(list(v))
    pts = []
    for combo in itertools.product(*vals):
        ov, alts, centry = [], {}, None
        assign = {}
        for k, v in zip(keys, combo):
            assign[k] = v
            if k == "corner":
                alts.update(_corners_from_names([v], exp)[0][1])
            elif k == "controller":
                centry = _controller_entry(v)
            elif k.startswith("alt:"):
                alts[k[4:]] = str(v)
            else:
                ov.append(_ov_str(k, v))
        pts.append((assign, ov, alts, centry))
    return pts


# ================================================================================================ convergence
def plant_fingerprint(cfg, start: str, worlds: Mapping | None = None) -> str:
    """Fingerprint of everything a compression convergence certificate covers (07 P0-10): the resolved config
    without the ``experiment`` section and without ``scenario.time_compression`` (so the certificate of one
    experiment holds for another of the same plant, controller and scenario, e.g. another duration), plus the start
    state and ``worlds``: what defines the worlds the convergence was shown on and how they were scored ({batch,
    uncertainty, variation, seeds, score_from_s}; a certificate shown on the nominal world does not cover sampled
    worlds)."""
    from mrm.sim.manifest import to_jsonable
    tree = copy.deepcopy(cfg.resolved_tree())
    tree.pop("experiment", None)
    if isinstance(tree.get("scenario"), dict):
        tree["scenario"].pop("time_compression", None)
    blob = json.dumps({"tree": tree, "start": start, "worlds": to_jsonable(dict(worlds or {}))}, sort_keys=True,
                      default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _worlds_of(exp: Experiment, case: Case) -> dict:
    """The world-defining settings of a case (plant_fingerprint ``worlds``)."""
    return {"batch": int(case.batch), "uncertainty": case.uncertainty, "variation": case.variation,
            "seeds": dict(case.seeds if case.seeds is not None else exp.seeds),
            "score_from_s": float(exp.option("score_from_s") or 0.0)}


def load_certificate(path: str | Path):
    """A ConvergenceCertificate from a run directory or its convergence.json (a relative path is relative to the
    working directory)."""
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
    return ConvergenceCertificate.from_dict(cert)


def _case_config(exp: Experiment, case: Case):
    """(Config, controller entry) of one case: the experiment config with the case's and its controller entry's
    overrides and alternatives; a from_config entry is rebuilt from that Config (sweeps over controller.params)."""
    entry = case.controller
    ov = list(case.overrides) + (list(entry.get("overrides", [])) if entry else [])
    alts = dict(case.alts)
    if entry:
        alts.update(entry.get("alts") or {})
    cfg = exp.config(tuple(ov), alts)
    if entry is not None and entry.get("from_config"):
        entry = _controller_from_cfg(cfg)
    return cfg, entry, ov, alts
