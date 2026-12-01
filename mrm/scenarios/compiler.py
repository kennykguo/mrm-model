# Convert a scenario in seconds and physical units into arrays for the tick evaluator.
from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from mrm.core import rng

from .wavelength import physics_frequency_shift_hz
from mrm.units import C0
from .components import Component, _packing_world_values
from .compression import check_time_compression, component_max_rate
from .definition import Scenario
from .frames import ScenarioArrays
from .signals import (
    CF_AMP,
    CF_BURST_OFF,
    CF_BURST_ON,
    CF_BURST_PHASE,
    CF_HSMOOTH,
    CF_OFFSET,
    CF_P0,
    CF_PERIOD,
    CF_PHASE,
    CF_T0,
    CF_T1,
    CI_CACHE_OFF,
    CI_DIST,
    CI_E_HI,
    CI_E_LO,
    CI_FLAGS,
    CI_KIND,
    CI_MAP,
    CI_SIGNAL,
    CI_SLOT,
    CI_TAB_LEN,
    CI_TAB_OFF,
    DISTS,
    FL_ABSOLUTE,
    FL_COMMON,
    FL_HOLD_AFTER,
    FL_HOLD_BEFORE,
    FL_LINEAR,
    FL_PER_ELEMENT,
    FL_PERIODIC,
    FL_SLOW,
    KINDS,
    MAPS,
    NCF,
    NCI,
    NSF,
    NSI,
    SF_HI,
    SF_LO,
    SI_C0,
    SI_CLIP,
    SI_NC,
    SI_OFF,
    SI_WIDTH,
    SIGNAL_BY_NAME,
    SIGNALS,
    ScenarioError,
)


# split element indices into contiguous runs as [(lo, hi, positions_in_idx)].
# hi is exclusive.
def _element_runs(idx: Sequence[int]) -> list[tuple[int, int, list[int]]]:
    positions_by_element = sorted(range(len(idx)), key=lambda i: idx[i])
    runs: list[tuple[int, int, list[int]]] = []
    for position in positions_by_element:
        e = idx[position]
        if runs and runs[-1][1] == e:
            lo, hi, positions = runs[-1]
            runs[-1] = (lo, hi + 1, positions + [position])
        elif runs and runs[-1][1] > e:
            raise ScenarioError(f"element {e} listed twice")
        else:
            runs.append((e, e + 1, [position]))
    return runs


# snap tolerance in ticks, plus 1e-12 relative. this puts user edges on their intended whole tick.
# for example, 0.1 s at dt = 1 us gives 99999.99999999999 ticks in float. the tolerance is a design choice.
_SNAP_TICKS = 1e-6


# convert seconds to float plant ticks.
# snap near whole ticks using _SNAP_TICKS.
def _to_ticks(v_s: float, dt_s: float) -> float:
    time_s = float(v_s)
    if not math.isfinite(time_s):
        return time_s
    ticks = time_s / dt_s
    nearest_tick = round(ticks)
    return float(nearest_tick) if abs(ticks - nearest_tick) <= _SNAP_TICKS + 1e-12 * abs(ticks) else ticks


# convert an array of seconds to ticks with the same snap rule as _to_ticks.
def _to_ticks_array(v_s: np.ndarray, dt_s: float) -> np.ndarray:
    ticks = np.asarray(v_s, dtype=np.float64) / dt_s
    nearest_ticks = np.round(ticks)
    return np.where(np.abs(ticks - nearest_ticks) <= _SNAP_TICKS + 1e-12 * np.abs(ticks), nearest_ticks, ticks)


# Table values as (rows, E, n) - (n,) -> (1, 1, n) - (Bs, n) -> (Bs, 1, n) - (Bs, E, n) unchanged.
def _as_rows_elements(tv: np.ndarray) -> np.ndarray:
    if tv.ndim == 1:
        return tv[None, None, :]
    if tv.ndim == 2:
        return tv[:, None, :]
    if tv.ndim == 3:
        return tv
    raise ScenarioError(f"table values must be (n,), (Bs, n) or (Bs, E, n), got shape {tv.shape}")


# a per-element table must have one row per element that the component covers.
def _check_element_rows(c: Component, tv: np.ndarray, idx: list[int]) -> None:
    if tv.shape[1] != len(idx):
        raise ScenarioError(f"{c.label or c.kind}: per-element table has {tv.shape[1]} rows but the component "
                            f"covers {len(idx)} elements")


# Upper bound of |d2 value / dx2| of a curved component (signal units per s^2 on its time axis) - 0 if straight.
# bounds of the raw value r (time axis in s) -
# rect_sine - |r'| <= pi/P, |r''| <= (pi/P)^2, r in [0, 1]
# sine - |r'| <= 2 pi/P, |r''| <= (2 pi/P)^2, r in [-1, 1]
# smooth_step - |r'| <= pi/(2D), |r''| <= (pi/D)^2 / 2, r in [0, 1]
# with the bernoulli_td map m(r) = 2 r (1 - r) - m'' = 2 r'' (1 - 2 r) - 4 r'^2, so
# |m''| <= 2 |r''| max|1 - 2 r| + 4 r'^2.
# Below, c1 = max |r'|, c2 = max |r''| and m12 = max |1 - 2 r|.
def _smooth_curvature(c: Component, amp_max: float) -> float:
    if c.kind == "wavelength_sweep":
        rise, _, fall, start, change = c.params
        shortest = min(start, start + change)
        # The fastest ramp has the largest curvature of c/lambda, attained at the shortest wavelength.
        speed = abs(change) / min(t for t in (rise, fall) if t > 0)
        return amp_max * 2.0 * C0 * speed ** 2 / shortest ** 3
    if c.kind == "rect_sine":
        c1, c2, m12 = math.pi / c.period_s, (math.pi / c.period_s) ** 2, 1.0
    elif c.kind == "sine":
        c1, c2, m12 = 2.0 * math.pi / c.period_s, (2.0 * math.pi / c.period_s) ** 2, 3.0
    elif c.kind == "smooth_step":
        c1, c2, m12 = math.pi / (2.0 * c.params[0]), 0.5 * (math.pi / c.params[0]) ** 2, 1.0
    elif c.map == "bernoulli_td" and c.kind in ("trapezoid", "pwl") or (c.kind == "sampled" and c.linear
                                                                         and c.map == "bernoulli_td"):
        # linear segments (r'' = 0) become parabolas under the map - |m''| = 4 r'^2 with r' the steepest segment
        c1 = component_max_rate(dataclasses.replace(c, amp=1.0, map="identity"))
        return amp_max * 4.0 * c1 * c1
    else:
        return 0.0
    if c.map == "bernoulli_td":
        return amp_max * (2.0 * c2 * m12 + 4.0 * c1 * c1)
    return amp_max * c2


# Range of the raw generator value after the map (before amp and offset) while the component is active.
def _raw_range(c: Component) -> tuple[float, float]:
    k = c.kind
    p = c.params
    if k == "const":
        lo, hi = 1.0, 1.0
    elif k == "wavelength_sweep":
        end = physics_frequency_shift_hz(p[3], p[4])
        lo, hi = min(0.0, end), max(0.0, end)
    elif k in ("trapezoid", "rect_sine", "smooth_step"):
        lo, hi = 0.0, 1.0
    elif k == "sine":
        lo, hi = -1.0, 1.0
    elif k in ("pwl", "sampled"):
        v = np.asarray(c.table_v, dtype=np.float64)
        lo, hi = (float(np.nanmin(v)), float(np.nanmax(v))) if v.size and np.any(~np.isnan(v)) else (0.0, 0.0)
    elif k == "random_walk":
        lo, hi = (0.0, 0.0) if (p[1] == 0.0 and p[2] == 0.0) else (-math.inf, math.inf)
    elif k == "random_levels":
        if c.dist == "uniform":
            lo, hi = min(p[1], p[2]), max(p[1], p[2])
        elif c.dist == "normal":
            lo, hi = (p[1], p[1]) if p[2] == 0.0 else (-math.inf, math.inf)
        else:
            v = np.asarray(c.table_v, dtype=np.float64)
            lo, hi = float(np.min(v)), float(np.max(v))
        lo, hi = max(lo, p[3]), min(hi, p[4])
    else:
        lo, hi = -math.inf, math.inf
    if c.map == "bernoulli_td":                              # m(r) = 2 r (1 - r) - concave, peak 0.5 at r = 0.5
        if math.isfinite(lo) and math.isfinite(hi):
            lo, hi = min(2.0 * lo * (1.0 - lo), 2.0 * hi * (1.0 - hi)), \
                (0.5 if lo <= 0.5 <= hi else max(2.0 * lo * (1.0 - lo), 2.0 * hi * (1.0 - hi)))
        else:
            lo, hi = -math.inf, 0.5
    return lo, hi


# [min, max] of a component's contribution over all worlds, 0 included (inactive outside its window or in a burst gap).
# a superset of the reachable values - used only to decide SI_CLIP.
def _component_value_range(c: Component, amp: np.ndarray, off: np.ndarray) -> tuple[float, float]:
    rlo, rhi = _raw_range(c)
    vals = [0.0]
    for a, o in zip(np.atleast_1d(amp), np.atleast_1d(off)):
        for r in (rlo, rhi):
            if a == 0.0:
                vals.append(float(o))
            elif math.isfinite(r):
                vals.append(float(o + a * r))
            else:
                vals.append(math.copysign(math.inf, a * r))
    return min(vals), max(vals)


# Scenario.assembly_scenario_arrays - build the ScenarioArrays for plant tick dt_s (arguments as there).
def _compile_scenario(sc: Scenario, *, dt_s: float, n_rings: int, n_lines: int, batch: int, seed: int,
                      aggressor_sites: Sequence[str] | None, check_compression: bool) -> ScenarioArrays:
    if not (dt_s > 0 and math.isfinite(dt_s)):
        raise ScenarioError(f"dt_s must be a positive finite number, got {dt_s}")
    if n_rings < 1 or n_lines < 1 or batch < 1:
        raise ScenarioError("n_rings, n_lines and batch must be >= 1")
    pend = sc.helper_uncalibrated_sites
    if pend:
        raise ScenarioError(f"scenario {sc.name!r}: aggressor(s) {list(pend)} have a target but no power waveform; "
                            f"run mrm.scenarios.calibrate.calibrate_scenario with the plant's thermal response "
                            f"first (the power is calibrated so that the victim ring follows the target)")
    sites = tuple(aggressor_sites) if aggressor_sites is not None else sc.helper_heater_sites
    for s in sc.helper_heater_sites:
        if s not in sites:
            raise ScenarioError(f"aggressor site {s!r} is not among the engine's aggressor sites {list(sites)}")
    widths = {"die": 1, "ring": n_rings, "line": n_lines, "aggressor": len(sites)}

    # signal layout (fixed order of SIGNALS)
    layout: dict[str, tuple[int, int]] = {}
    off = 0
    for s in SIGNALS:
        w = widths[s.level]
        layout[s.name] = (off, w)
        off += w
    n_out = off

    # defaults
    elem_default = np.zeros(n_out)
    for s in SIGNALS:
        o, w = layout[s.name]
        v = sc.defaults.get(s.name, s.default)
        a = np.asarray(v, dtype=np.float64)
        if a.ndim == 0:
            elem_default[o:o + w] = float(a)
        elif a.shape == (w,):
            elem_default[o:o + w] = a
        else:
            raise ScenarioError(f"default of {s.name} must be a scalar or ({w},), got shape {a.shape}")

    # component entries split into contiguous element runs
    entries: list[tuple[Component, int, int, list[int]]] = []
    idx_of: dict[int, list[int]] = {}
    for c in sc.helper_all_disturbances:
        spec = c.helper_signal_spec
        w = widths[spec.level]
        if c.site is not None:
            idx = [sites.index(c.site)]
        elif c.elements is None:
            idx = list(range(w))
        else:
            idx = [int(e) for e in c.elements]
        if not idx:
            continue
        idx_of[id(c)] = idx
        bad = [e for e in idx if not 0 <= e < w]
        if bad:
            raise ScenarioError(f"{c.label or c.kind} on {c.signal}: elements {bad} out of range 0..{w - 1}")
        for lo, hi, pos in _element_runs(idx):
            entries.append((c, lo, hi, pos))
    entries.sort(key=lambda t: SIGNAL_BY_NAME[t[0].signal].id)

    # absolute components replace element defaults.
    # two absolute components on one element are an error.
    abs_owner: dict[tuple[str, int], Component] = {}
    for c, lo, hi, _ in entries:
        if not c.absolute:
            continue
        o, _w = layout[c.signal]
        for e in range(lo, hi):
            k = (c.signal, e)
            if k in abs_owner and abs_owner[k] is not c:
                raise ScenarioError(f"{c.signal}[{e}] is set absolutely by both {abs_owner[k].label or 'a component'!r}"
                                    f" and {c.label or c.kind!r}; one absolute definition per element")
            abs_owner[k] = c
            elem_default[o + e] = 0.0

    # an additive component would retain a NaN default.
    # require an absolute value or a finite default.
    for c, lo, hi, _ in entries:
        if c.absolute:
            continue
        o, _w = layout[c.signal]
        nan_el = [e for e in range(lo, hi) if math.isnan(elem_default[o + e])]
        if nan_el:
            raise ScenarioError(f"{c.label or c.kind} adds to {c.signal}{nan_el}, whose default is NaN (not driven); "
                                f"make it absolute or set the signal default (e.g. scenario.bias_v)")

    # duplicate random draws on one signal (same stream and slot, different components) are almost always a bug
    seen_slots: dict[tuple[str, str, int], Component] = {}
    for c, _lo, _hi, _ in entries:
        if c.helper_uses_random_draws:
            k = (c.signal, c.stream, c.helper_draw_slot)
            if k in seen_slots and seen_slots[k] is not c:
                raise ScenarioError(f"components {seen_slots[k].label or seen_slots[k].kind!r} and "
                                    f"{c.label or c.kind!r} on {c.signal} share stream {c.stream} and slot {c.helper_draw_slot} "
                                    f"(identical draws): give them different labels or links")
            seen_slots[k] = c

    # per-world rows - bs = 1 when every component is shared by all worlds, else B
    world_counts = [c.helper_world_count() for c, *_ in entries]
    for n in world_counts:
        if n not in (1, batch):
            raise ScenarioError(f"per-world arrays have {n} rows but the batch is {batch}")
    bs = batch if any(n == batch for n in world_counts) and batch > 1 else 1

    C = len(entries)                        # number of component entries (one per contiguous element run)
    comp_i64 = np.zeros((C, NCI), dtype=np.int64)
    comp_f64 = np.zeros((bs, C, NCF), dtype=np.float64)
    tables: list[np.ndarray] = []           # each (bs, len)
    tab_off = 0
    cache_off = 0
    sig_i64 = np.zeros((len(SIGNALS), NSI), dtype=np.int64)
    sig_f64 = np.zeros((len(SIGNALS), NSF), dtype=np.float64)
    for s in SIGNALS:
        o, w = layout[s.name]
        sig_i64[s.id, SI_OFF] = o
        sig_i64[s.id, SI_WIDTH] = w
        sig_f64[s.id, SF_LO] = s.lo
        sig_f64[s.id, SF_HI] = s.hi

    def tile(a: np.ndarray) -> np.ndarray:            # (n_rows, ...) -> (bs, ...)
        return np.broadcast_to(a, (bs,) + a.shape[1:]) if a.shape[0] == 1 else a

    # divide foh_tol among curved components because their errors from a straight line can add.
    n_smooth: dict[str, int] = {}
    for c, *_r in entries:
        if _smooth_curvature(c, 1.0) > 0.0:
            n_smooth[c.signal] = n_smooth.get(c.signal, 0) + 1
    # reachable value range per output element (for SI_CLIP) - default (0 under an absolute component) + components
    v_lo = np.nan_to_num(elem_default.copy(), nan=0.0)
    v_hi = v_lo.copy()

    # one row of comp_i64 / comp_f64 per entry
    for ci, (c, lo, hi, pos) in enumerate(entries):
        spec = c.helper_signal_spec
        sid = spec.id
        if sig_i64[sid, SI_NC] == 0:
            sig_i64[sid, SI_C0] = ci
        sig_i64[sid, SI_NC] += 1
        flags = 0
        flags |= FL_SLOW if c.slow else 0
        flags |= FL_ABSOLUTE if c.absolute else 0
        flags |= FL_COMMON if c.common else 0
        flags |= FL_HOLD_BEFORE if c.hold_before else 0
        flags |= FL_HOLD_AFTER if c.hold_after else 0
        flags |= FL_PERIODIC if c.periodic else 0
        flags |= FL_LINEAR if c.linear else 0
        comp_i64[ci, CI_KIND] = KINDS.index(c.kind)
        comp_i64[ci, CI_SIGNAL] = sid
        comp_i64[ci, CI_E_LO] = lo
        comp_i64[ci, CI_E_HI] = hi
        comp_i64[ci, CI_MAP] = MAPS.index(c.map)
        comp_i64[ci, CI_DIST] = DISTS.index(c.dist)
        comp_i64[ci, CI_SLOT] = c.helper_draw_slot
        # tables (times in ticks, values in signal units), appended side by side to tab_f64
        tab = None
        if c.kind == "pwl":
            tt = np.asarray(c.table_t, dtype=np.float64)
            n = tt.size
            tv = _as_rows_elements(np.asarray(c.table_v, dtype=np.float64))                  # (rows, E, n)
            if tv.shape[-1] != n:
                raise ScenarioError(f"{c.label or 'pwl'}: table_v has {tv.shape[-1]} points, table_t {n}")
            if tv.shape[1] > 1:
                _check_element_rows(c, tv, idx_of[id(c)])
                tv = tv[:, pos, :]
                flags |= FL_PER_ELEMENT
            tv = tile(tv)
            tab = np.concatenate([np.broadcast_to(_to_ticks_array(tt, dt_s), (bs, n)), tv.reshape(bs, -1)], axis=1)
            comp_i64[ci, CI_TAB_LEN] = n
        elif c.kind == "sampled":
            tv = _as_rows_elements(np.asarray(c.table_v, dtype=np.float64))
            n = tv.shape[-1]
            if n < 1:
                raise ScenarioError(f"{c.label or 'sampled'}: empty table")
            if tv.shape[1] > 1:
                _check_element_rows(c, tv, idx_of[id(c)])
                tv = tv[:, pos, :]
                flags |= FL_PER_ELEMENT
            tab = tile(tv).reshape(bs, -1)
            comp_i64[ci, CI_TAB_LEN] = n
        elif c.kind == "random_levels" and c.dist == "choice":
            tv = np.asarray(c.table_v, dtype=np.float64).ravel()
            tab = np.broadcast_to(tv, (bs, tv.size))
            comp_i64[ci, CI_TAB_LEN] = tv.size
        if tab is not None:
            comp_i64[ci, CI_TAB_OFF] = tab_off
            tables.append(np.ascontiguousarray(tab))
            tab_off += tab.shape[1]
        if c.kind == "random_walk":
            comp_i64[ci, CI_CACHE_OFF] = cache_off
            cache_off += 3 * (1 if c.common else hi - lo)
        elif c.kind == "random_levels":
            comp_i64[ci, CI_CACHE_OFF] = cache_off
            cache_off += 2 * (1 if c.common else hi - lo)
        comp_i64[ci, CI_FLAGS] = flags
        # floats (times converted to ticks)
        amp = tile(_packing_world_values(c.amp, "amp")[:, None])[:, 0]
        offset = tile(_packing_world_values(c.offset, "offset")[:, None])[:, 0]
        to_ticks = lambda v: _to_ticks(v, dt_s)              # noqa: E731  seconds -> ticks, snapped to the grid
        comp_f64[:, ci, CF_T0] = to_ticks(c.t0_s)
        comp_f64[:, ci, CF_T1] = to_ticks(c.t1_s)
        comp_f64[:, ci, CF_AMP] = amp
        comp_f64[:, ci, CF_OFFSET] = offset
        comp_f64[:, ci, CF_PERIOD] = to_ticks(c.period_s)
        comp_f64[:, ci, CF_PHASE] = to_ticks(c.phase_s)
        kind_params = list(c.params)
        if c.kind in ("trapezoid", "wavelength_sweep"):
            kind_params[0], kind_params[1], kind_params[2] = (to_ticks(kind_params[0]), to_ticks(kind_params[1]),
                                                              to_ticks(kind_params[2]))
            excess = kind_params[0] + kind_params[1] + kind_params[2] - to_ticks(c.period_s)
            if excess > 0:                                   # snapping pushed the sum past the period
                kind_params[2] = max(0.0, kind_params[2] - excess)
        elif c.kind == "smooth_step":
            kind_params[0] = to_ticks(kind_params[0])
        elif c.kind == "random_walk":
            # (knot in ticks, sd per knot = sigma * sqrt(knot_s), mean step per knot = drift * knot_s)
            knot = to_ticks(kind_params[0])
            kind_params = [knot, kind_params[1] * math.sqrt(knot * dt_s), kind_params[2] * knot * dt_s, 0.0, 0.0]
        elif c.kind in ("random_levels", "sampled"):
            kind_params[0] = to_ticks(kind_params[0])
        for k in range(5):
            comp_f64[:, ci, CF_P0 + k] = kind_params[k]
        comp_f64[:, ci, CF_BURST_ON] = to_ticks(c.burst_on_s)
        comp_f64[:, ci, CF_BURST_OFF] = to_ticks(c.burst_off_s)
        comp_f64[:, ci, CF_BURST_PHASE] = to_ticks(c.burst_phase_s)
        # CF_HSMOOTH limits the error from a straight line.
        # kappa bounds |f''| in signal units per s^2.
        # over h seconds, the error is at most kappa h^2 / 8.
        # use this component's share of foh_tol as tol.
        kappa = _smooth_curvature(c, float(np.max(np.abs(amp))))
        tol = spec.foh_tol / max(1, n_smooth.get(c.signal, 1))
        comp_f64[:, ci, CF_HSMOOTH] = math.sqrt(8.0 * tol / kappa) / dt_s if kappa > 0 else math.inf
        val_lo, val_hi = _component_value_range(c, np.asarray(amp), np.asarray(offset))
        sig_off = layout[c.signal][0]
        v_lo[sig_off + lo:sig_off + hi] += val_lo
        v_hi[sig_off + lo:sig_off + hi] += val_hi
        # aliasing guard - require at least 4 ticks per fast period.
        # this is a design choice.
        if c.kind in ("sine", "rect_sine", "trapezoid", "wavelength_sweep") and not c.slow and c.period_s < 4 * dt_s:
            warnings.warn(f"{c.label or c.kind} on {c.signal}: period {c.period_s} s is below 4 plant ticks "
                          f"({dt_s} s); it aliases on the tick grid", RuntimeWarning, stacklevel=3)

    # SI_CLIP marks signals whose reachable range passes a finite clip limit.
    for s in SIGNALS:
        o, w = layout[s.name]
        if w == 0 or sig_i64[s.id, SI_NC] == 0:
            continue
        with np.errstate(invalid="ignore"):
            span = max(1.0, float(np.nanmax(np.abs(np.concatenate([v_lo[o:o + w], v_hi[o:o + w]])))))
        eps = 1e-12 * span if math.isfinite(span) else 0.0
        if np.any(v_lo[o:o + w] < s.lo - eps) or np.any(v_hi[o:o + w] > s.hi + eps):
            sig_i64[s.id, SI_CLIP] = 1

    tab_f64 = np.concatenate(tables, axis=1) if tables else np.zeros((bs, 0))
    # counter-RNG keys - one per batch element and component, from the batch seed and the component's stream
    seeds = rng.assembly_world_seeds(seed, batch)
    keys = np.zeros((batch, C), dtype=np.uint64)
    for ci, (c, *_r) in enumerate(entries):
        sid = rng.helper_stream_id(c.stream)
        for b in range(batch):
            keys[b, ci] = rng.helper_world_stream_key(np.int64(seeds[b]), np.int64(sid))
    cache0 = np.zeros((batch, cache_off), dtype=np.float64)
    for ci, (c, lo, hi, _) in enumerate(entries):
        if c.helper_uses_random_draws:
            o = comp_i64[ci, CI_CACHE_OFF]
            w = 3 if c.kind == "random_walk" else 2
            for e in range(1 if c.common else hi - lo):
                cache0[:, o + w * e] = -1.0                  # no cached knot / interval

    rep: dict[str, Any] = {}
    if check_compression:
        rep = check_time_compression(sc)
    return ScenarioArrays(
        sig_i64=sig_i64, sig_f64=sig_f64, elem_default=elem_default, comp_i64=comp_i64,
        comp_f64=np.ascontiguousarray(comp_f64), tab_f64=np.ascontiguousarray(tab_f64), keys=keys, cache0=cache0,
        compression=float(sc.time_compression), dt_s=dt_s, batch=batch, n_rings=n_rings, n_lines=n_lines,
        aggressor_sites=sites, layout=layout, n_out=n_out, drives=sc.helper_owned_actuators, offsets=sc.helper_offset_actuators, reset=sc.reset,
        fingerprint=sc.helper_scenario_fingerprint(), component_labels=tuple(c.label or c.kind for c, *_ in entries),
        compression_report=rep)
