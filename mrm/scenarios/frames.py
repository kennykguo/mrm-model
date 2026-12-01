# Evaluate compiled scenarios and replay previously sampled disturbance signals.
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .components import Component, ResetSpec
from .evaluation import scen_eval, scen_next_break_b, scen_render
from .signals import SI_CLIP, SI_NC, SIGNAL_BY_NAME, SIGNALS, ScenarioError, helper_signal_index


# hold the arrays used by the scenario kernels.
# one batch output row contains V = n_out values, grouped in SIGNALS order.
# layout maps each name to (offset, width).
# S is the number of signals.
# C is the number of compiled component entries.
# Bs is 1 for shared parameters or B for per-world parameters.
# NT is the total table width.
# NK is the cache width.
# sig_i64 (S, NSI) - output offset, width, first component, component count and clip flag, in SI_* columns.
# sig_f64 (S, NSF) - lower and upper clip limits in signal units.
# elem_default (V,) - output defaults, with 0 on elements covered by an absolute component.
# comp_i64 (C, NCI), comp_f64 (Bs, C, NCF) - component rows in CI_* and CF_* columns.
# tab_f64 (Bs, NT) - pwl, sampled and choice tables stored side by side.
# keys (B, C) uint64 - random key per batch row and component.
# cache0 (B, NK) - initial random-walk and random-level cache.
# copy it with new_cache for each run.
# compression - scenario.time_compression.
# dt_s - plant tick in s used to convert all stored times to ticks.
@dataclass(eq=False)
class ScenarioArrays:
    sig_i64: np.ndarray
    sig_f64: np.ndarray
    elem_default: np.ndarray
    comp_i64: np.ndarray
    comp_f64: np.ndarray
    tab_f64: np.ndarray
    keys: np.ndarray
    cache0: np.ndarray
    compression: float
    dt_s: float
    batch: int
    n_rings: int
    n_lines: int
    aggressor_sites: tuple[str, ...]
    layout: dict[str, tuple[int, int]]
    n_out: int
    drives: tuple[str, ...]
    offsets: tuple[str, ...]
    reset: ResetSpec | None
    fingerprint: str
    component_labels: tuple[str, ...]
    compression_report: Mapping[str, Any] = field(default_factory=dict)

    # a fresh random-walk / random-level cache (B, NK) for one run (results never depend on it).
    def new_cache(self) -> np.ndarray:
        return self.cache0.copy()

    # (B, V) output rows pre-filled with elem_default (what scen_init_b writes).
    def new_out(self) -> np.ndarray:
        return np.broadcast_to(self.elem_default, (self.batch, self.n_out)).copy()

    # Signals with components (the ones scen_eval_b evaluates - the others are constant defaults).
    @property
    def active_signals(self) -> tuple[str, ...]:
        return tuple(s.name for s in SIGNALS if self.sig_i64[s.id, SI_NC] > 0)

    # Signals whose components may reach past a clip limit (SI_CLIP) - scen_next_break_b steps them per tick.
    @property
    def clipped_signals(self) -> tuple[str, ...]:
        return tuple(s.name for s in SIGNALS if self.sig_i64[s.id, SI_CLIP] != 0)

    # return the scen_eval arguments after tick, through cache, in their required order.
    # time fields are in ticks of dt_s.
    # the engine must use the same dt_s.
    # create a fresh cache when cache is None.
    def kernel_args(self, cache: np.ndarray | None = None) -> tuple:
        return (self.compression, self.sig_i64, self.sig_f64, self.elem_default, self.comp_i64, self.comp_f64,
                self.tab_f64, self.keys, self.new_cache() if cache is None else cache)

    # (comp_f64_b, tab_b) of batch element b (shared row when Bs = 1).
    def row(self, b: int) -> tuple[np.ndarray, np.ndarray]:
        bb = b if self.comp_f64.shape[0] > 1 else 0
        return self.comp_f64[bb], self.tab_f64[bb]

    # every signal at one tick as {name: (B, width)} (Python convenience).
    def evaluate(self, tick: int, cache: np.ndarray | None = None) -> dict[str, np.ndarray]:
        out = np.zeros((self.batch, self.n_out))
        cache = self.new_cache() if cache is None else cache
        scen_eval(np.int64(tick), self.compression, self.sig_i64, self.sig_f64, self.elem_default, self.comp_i64,
                  self.comp_f64, self.tab_f64, self.keys, cache, out)
        return {name: out[:, o:o + w].copy() for name, (o, w) in self.layout.items()}

    # scen_next_break_b for one signal and batch element.
    def next_break(self, signal: str, tick: int, b: int = 0) -> int:
        component_row, table_row = self.row(b)
        return int(scen_next_break_b(np.int64(helper_signal_index(signal)), np.int64(tick), self.compression, self.sig_i64,
                                     self.comp_i64, component_row, table_row))

    # evaluate on ticks tick0 + i*stride (i < n_ticks), or on explicit `ticks` - returns a DisturbanceFrame.
    def render(self, *, n_ticks: int | None = None, ticks=None, stride_ticks: int = 1, tick0: int = 0,
               signals: Sequence[str] | None = None) -> "DisturbanceFrame":
        if ticks is None:
            if n_ticks is None:
                raise ScenarioError("render needs n_ticks or ticks")
            ticks = int(tick0) + int(stride_ticks) * np.arange(int(n_ticks), dtype=np.int64)
            stride = int(stride_ticks)
        else:
            ticks = np.asarray(ticks, dtype=np.int64)
            d = np.diff(ticks)
            stride = int(d[0]) if d.size and np.all(d == d[0]) and d[0] > 0 else 0
        if np.any(ticks < 0):
            raise ScenarioError("ticks must be >= 0")
        out = np.zeros((ticks.size, self.batch, self.n_out))
        scen_render(ticks, self.compression, self.sig_i64, self.sig_f64, self.elem_default, self.comp_i64,
                    self.comp_f64, self.tab_f64, self.keys, self.new_cache(), out)
        names = list(self.layout) if signals is None else list(signals)
        sig = {n: out[:, :, self.layout[n][0]:self.layout[n][0] + self.layout[n][1]].copy() for n in names}
        return DisturbanceFrame(dt_s=self.dt_s, tick0=int(ticks[0]) if ticks.size else 0, stride_ticks=stride,
                                signals=sig, ticks=ticks.copy(), interp="linear", source=f"render of "
                                f"{self.fingerprint}", provenance="derived", aggressor_sites=self.aggressor_sites)


# DisturbanceFrame - recorded profiles

# hold rendered or recorded signal values on a tick grid for replay.
# signals[name] has shape (T, Bs, K) and dtype float64.
# T is the sample count, Bs is 1 or B, and K is the signal width.
# samples use tick0 + i*stride_ticks unless ticks supplies explicit positions.
# dt_s gives seconds per tick.
# interp - linear interpolation or zero-order hold (zoh) during replay.
# slow - signals recorded on the real time axis that can be time-compressed.
# additive - signals recorded as deltas.
# other values replace the signal default during replay.
# aggressor_sites - names of thermal.aggressor_w columns.
# render fills these names for power replay.
# use to_components or Scenario.from_frame to replay a uniform grid.
# zero-width signals and signals that contain only NaN are omitted.
# other disturbances use parametric generators.
@dataclass(eq=False)
class DisturbanceFrame:
    dt_s: float
    tick0: int
    stride_ticks: int
    signals: dict[str, np.ndarray]
    ticks: np.ndarray | None = None
    interp: str = "linear"
    slow: frozenset = frozenset()
    additive: frozenset = frozenset()
    provenance: str = "read-off"
    source: str = ""
    note: str = ""
    aggressor_sites: tuple[str, ...] = ()

    def __post_init__(self):
        if self.interp not in ("linear", "zoh"):
            raise ScenarioError("interp must be linear or zoh")
        self.signals = dict(self.signals)                  # never mutate the caller's mapping
        self.aggressor_sites = tuple(self.aggressor_sites)
        T = None
        for k, v in self.signals.items():
            helper_signal_index(k)
            a = np.asarray(v, dtype=np.float64)
            if a.ndim == 1:
                a = a[:, None, None]
            elif a.ndim == 2:
                a = a[:, None, :]
            if a.ndim != 3:
                raise ScenarioError(f"frame signal {k}: expected (T, Bs, K), got {a.shape}")
            if T is not None and a.shape[0] != T:
                raise ScenarioError("frame signals must share T")
            T = a.shape[0]
            self.signals[k] = a

    @property
    def n_samples(self) -> int:
        return next(iter(self.signals.values())).shape[0] if self.signals else 0

    # Sample times in s (tick * dt).
    def times_s(self) -> np.ndarray:
        t = self.ticks if self.ticks is not None else self.tick0 + self.stride_ticks * np.arange(self.n_samples)
        return np.asarray(t, dtype=np.float64) * self.dt_s

    # one `sampled` component per signal (per element and per world).
    def to_components(self) -> tuple[Component, ...]:
        if self.stride_ticks <= 0:
            raise ScenarioError("only a uniform tick grid (stride_ticks > 0) can be replayed")
        out = []
        for name, a in self.signals.items():
            spec = SIGNAL_BY_NAME[name]
            if a.shape[2] == 0 or np.all(np.isnan(a)):
                continue
            vals = np.transpose(a, (1, 2, 0))                     # (Bs, K, T)
            kw = dict(params=(self.stride_ticks * self.dt_s,), t0_s=self.tick0 * self.dt_s,
                      linear=self.interp == "linear", hold_before=True, hold_after=True,
                      absolute=name not in self.additive, slow=name in self.slow, provenance=self.provenance,
                      source=self.source, note=self.note or "recorded profile", stream="scenario_frame")
            if spec.level == "aggressor":
                if len(self.aggressor_sites) != a.shape[2]:
                    raise ScenarioError(f"frame has {a.shape[2]} aggressor columns but aggressor_sites "
                                        f"{list(self.aggressor_sites)}; name the sites to replay aggressor power")
                for j, site in enumerate(self.aggressor_sites):
                    out.append(Component(name, "sampled", site=site, table_v=vals[:, j, :],
                                         label=f"frame:{name}:{site}", **kw))
                continue
            out.append(Component(name, "sampled", table_v=vals, common=vals.shape[1] == 1, label=f"frame:{name}",
                                 **kw))
        return tuple(out)
