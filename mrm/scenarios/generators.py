# Build a scenario from pulses, ramps and other waveforms. Each builder returns one component.
from __future__ import annotations

import dataclasses
import math

import numpy as np

from .components import (
    AggressorSpec,
    Component,
    ResetSpec,
    np_rect_sine,
    np_smooth_step,
    np_trapezoid,
)
from .compression import (
    CONVERGENCE_METRICS,
    CONVERGENCE_PER_RING,
    DEFAULT_CONVERGENCE_TOLERANCES,
    ConvergenceCertificate,
    ConvergenceReport,
    assess_convergence,
    check_time_compression,
    component_max_rate,
    convergence_plan,
    require_compression_validated,
)
from .definition import (
    COMPRESSION_RATE_FRACTION,
    FAST_RATE_REF_K_PER_S,
    Scenario,
    stack,
)
from .evaluation import (
    scen_eval,
    scen_eval_b,
    scen_eval_signal_b,
    scen_init_b,
    scen_next_break_b,
    scen_render,
)
from .frames import DisturbanceFrame, ScenarioArrays
from .signals import (
    CF_AMP,
    CF_BURST_OFF,
    CF_BURST_ON,
    CF_BURST_PHASE,
    CF_HSMOOTH,
    CF_OFFSET,
    CF_P0,
    CF_P1,
    CF_P2,
    CF_P3,
    CF_P4,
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
    K_CONST,
    K_PWL,
    K_RANDOM_LEVELS,
    K_RANDOM_WALK,
    K_RECT_SINE,
    K_SAMPLED,
    K_SINE,
    K_SMOOTH_STEP,
    K_TRAPEZOID,
    KINDS,
    LEVELS,
    MAPS,
    NCF,
    NCI,
    NO_BREAK,
    NSF,
    NSI,
    SF_HI,
    SF_LO,
    SI_C0,
    SI_CLIP,
    SI_NC,
    SI_OFF,
    SI_WIDTH,
    SIG_AGGRESSOR_W,
    SIG_BIAS_OFFSET_V,
    SIG_BIAS_V,
    SIG_DRIVER_ENABLE,
    SIG_FAULT_ADC_DROP,
    SIG_FAULT_ADC_SATURATE,
    SIG_FAULT_ADC_STUCK,
    SIG_FAULT_CONTROLLER_RESET,
    SIG_FAULT_DAC_GLITCH_CODES,
    SIG_INPUT_LOSS_DELTA_DB,
    SIG_LASER_DFREQ_HZ,
    SIG_LASER_LINE_ENABLE,
    SIG_LASER_POWER_DELTA_DB,
    SIG_ONES_DENSITY,
    SIG_SWING_SCALE,
    SIG_T_BASE_K,
    SIG_TRANSITION_DENSITY,
    SIG_XPU_RISE_K,
    SIGNAL_BY_NAME,
    SIGNALS,
    CompressionError,
    ScenarioError,
    SignalSpec,
    helper_signal_index,
)

__all__ = [
    # errors
    "ScenarioError", "CompressionError",
    # signal table
    "SignalSpec", "SIGNALS", "SIGNAL_BY_NAME", "helper_signal_index", "LEVELS",
    "SIG_T_BASE_K", "SIG_XPU_RISE_K", "SIG_AGGRESSOR_W", "SIG_LASER_DFREQ_HZ", "SIG_LASER_POWER_DELTA_DB",
    "SIG_LASER_LINE_ENABLE", "SIG_INPUT_LOSS_DELTA_DB", "SIG_ONES_DENSITY", "SIG_TRANSITION_DENSITY",
    "SIG_SWING_SCALE", "SIG_DRIVER_ENABLE", "SIG_BIAS_OFFSET_V", "SIG_BIAS_V", "SIG_FAULT_ADC_DROP",
    "SIG_FAULT_ADC_STUCK", "SIG_FAULT_ADC_SATURATE", "SIG_FAULT_DAC_GLITCH_CODES", "SIG_FAULT_CONTROLLER_RESET",
    # layout constants
    "KINDS", "K_CONST", "K_PWL", "K_TRAPEZOID", "K_RECT_SINE", "K_SINE", "K_SMOOTH_STEP", "K_RANDOM_WALK",
    "K_RANDOM_LEVELS", "K_SAMPLED", "MAPS", "DISTS",
    "CI_KIND", "CI_SIGNAL", "CI_E_LO", "CI_E_HI", "CI_FLAGS", "CI_MAP", "CI_TAB_OFF", "CI_TAB_LEN", "CI_SLOT",
    "CI_CACHE_OFF", "CI_DIST", "NCI",
    "CF_T0", "CF_T1", "CF_AMP", "CF_OFFSET", "CF_PERIOD", "CF_PHASE", "CF_P0", "CF_P1", "CF_P2", "CF_P3", "CF_P4",
    "CF_BURST_ON", "CF_BURST_OFF", "CF_BURST_PHASE", "CF_HSMOOTH", "NCF",
    "SI_OFF", "SI_WIDTH", "SI_C0", "SI_NC", "SI_CLIP", "NSI", "SF_LO", "SF_HI", "NSF",
    "FL_SLOW", "FL_ABSOLUTE", "FL_COMMON", "FL_HOLD_BEFORE", "FL_HOLD_AFTER", "FL_PERIODIC", "FL_LINEAR",
    "FL_PER_ELEMENT", "NO_BREAK",
    # kernels
    "scen_init_b", "scen_eval_b", "scen_eval_signal_b", "scen_next_break_b", "scen_eval", "scen_render",
    # numpy reference shapes (also used by calibrate and the library)
    "np_trapezoid", "np_rect_sine", "np_smooth_step",
    # data model
    "Component", "AggressorSpec", "ResetSpec", "Scenario", "ScenarioArrays", "DisturbanceFrame",
    "const", "step", "pulse", "pwl", "trapezoid", "square", "triangle", "sawtooth", "rect_sine", "sine",
    "smooth_step", "random_walk", "random_levels", "sampled", "with_burst", "stack",
    # time compression
    "FAST_RATE_REF_K_PER_S", "COMPRESSION_RATE_FRACTION", "component_max_rate", "check_time_compression",
    "CONVERGENCE_METRICS", "CONVERGENCE_PER_RING", "DEFAULT_CONVERGENCE_TOLERANCES", "ConvergenceCertificate", "ConvergenceReport",
    "convergence_plan", "assess_convergence", "require_compression_validated",
]


# component builders

# check the extra keyword options of a builder against the Component fields it may pass on - return them.
def _check_options(kw: dict) -> dict:
    allowed = {f.name for f in dataclasses.fields(Component)} - {"signal", "kind", "params", "table_t", "table_v",
                                                                 "amp", "offset", "period_s"}
    bad = set(kw) - allowed
    if bad:
        raise ScenarioError(f"unknown component options {sorted(bad)}; allowed: {sorted(allowed)}")
    return kw


# Constant `value` (scalar or (B,) per world) while active.
def const(signal: str, value, **kw) -> Component:
    return Component(signal, "const", amp=value, **_check_options(kw))


# a step of `delta` at time t_s, held for ever.
def step(signal: str, t_s: float, delta, **kw) -> Component:
    return Component(signal, "const", amp=delta, t0_s=float(t_s), **_check_options(kw))


# `value` on [t0_s, t1_s), 0 elsewhere.
def pulse(signal: str, t0_s: float, t1_s: float, value, **kw) -> Component:
    return Component(signal, "const", amp=value, t0_s=float(t0_s), t1_s=float(t1_s), **_check_options(kw))


# define a piecewise-linear table at times t_s in s, relative to t0_s.
# values has shape (n,), (Bs, n) or (Bs, E, n).
# hold the table ends.
# periodic repeats the table with period_s, which defaults to t_s[-1] - t_s[0].
# a periodic table must start at 0.
def pwl(signal: str, t_s, values, *, amp=1.0, offset=0.0, periodic: bool = False, period_s: float | None = None,
        **kw) -> Component:
    t = np.asarray(t_s, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if periodic:
        period_s = float(period_s if period_s is not None else t[-1] - t[0])
        if abs(t[0]) > 0:
            raise ScenarioError("a periodic pwl table must start at t = 0")
        if not period_s > 0 or t[-1] > period_s * (1 + 1e-12):
            raise ScenarioError(f"a periodic pwl table must end within its period ({t[-1]} > {period_s})")
    per_el = v.ndim == 3                                     # one table row per element
    return Component(signal, "pwl", table_t=t, table_v=v, amp=amp, offset=offset, periodic=periodic,
                     period_s=float(period_s or 0.0),
                     **_check_options(dict(kw, **({"common": False} if per_el else {}))))


# Periodic trapezoid between `offset` and `offset + amp` - rise, high, fall, then low for the rest.
def trapezoid(signal: str, period_s: float, rise_s: float, high_s: float, fall_s: float, *, amp=1.0, offset=0.0,
              **kw) -> Component:
    return Component(signal, "trapezoid", period_s=float(period_s), params=(rise_s, high_s, fall_s), amp=amp,
                     offset=offset, **_check_options(kw))


# Square wave - `offset + amp` for duty*period, then `offset`.
def square(signal: str, period_s: float, duty: float, *, amp=1.0, offset=0.0, **kw) -> Component:
    if not 0.0 <= duty <= 1.0:
        raise ScenarioError("duty must be in [0, 1]")
    return trapezoid(signal, period_s, 0.0, duty * period_s, 0.0, amp=amp, offset=offset, **kw)


# Triangle - up over rise_frac*period, down over the rest (0.5 = symmetric).
def triangle(signal: str, period_s: float, *, amp=1.0, offset=0.0, rise_frac: float = 0.5, **kw) -> Component:
    if not 0.0 < rise_frac < 1.0:
        raise ScenarioError("rise_frac must be in (0, 1)")
    return trapezoid(signal, period_s, rise_frac * period_s, 0.0, (1.0 - rise_frac) * period_s, amp=amp,
                     offset=offset, **kw)


# one-sided sawtooth - up over period - fall_s, down over fall_s (0 = an instantaneous return).
def sawtooth(signal: str, period_s: float, *, fall_s: float = 0.0, amp=1.0, offset=0.0, **kw) -> Component:
    return trapezoid(signal, period_s, period_s - fall_s, 0.0, fall_s, amp=amp, offset=offset, **kw)


# return `offset + amp * |sin(pi x / period)|`, the slide-10 aggressor shape.
# the rectified sine fits the read-off to 0.34 degC rms.
# the parabola fit gives 1.6 degC rms.
# see docs/research/01_lightmatter_public.md, 'Verification log', item 5.
def rect_sine(signal: str, period_s: float, *, amp=1.0, offset=0.0, **kw) -> Component:
    return Component(signal, "rect_sine", period_s=float(period_s), amp=amp, offset=offset, **_check_options(kw))


# `offset + amp * sin(2 pi x / period)`.
def sine(signal: str, period_s: float, *, amp=1.0, offset=0.0, **kw) -> Component:
    return Component(signal, "sine", period_s=float(period_s), amp=amp, offset=offset, **_check_options(kw))


# Raised-cosine step of size `amp` starting at t0_s, complete after duration_s (peak rate pi*amp/(2*D)).
def smooth_step(signal: str, t0_s: float, duration_s: float, *, amp=1.0, **kw) -> Component:
    return Component(signal, "smooth_step", t0_s=float(t0_s), params=(duration_s,), amp=amp, **_check_options(kw))


# Brownian path with drift from the counter RNG, linear between knots every knot_s.
# sigma_per_rt_s - standard deviation per sqrt(s).
# drift_per_s - mean slope per s.
# both are in the units of the raw
# value (signal units when amp = 1).
def random_walk(signal: str, *, knot_s: float, sigma_per_rt_s: float, drift_per_s: float = 0.0, amp=1.0,
                **kw) -> Component:
    return Component(signal, "random_walk", params=(knot_s, sigma_per_rt_s, drift_per_s), amp=amp,
                     **_check_options(kw))


# draw one level per interval from the counter RNG and clip it to [lo, hi].
# uniform uses [a, b].
# normal uses mean a and standard deviation b.
# choice selects from choices.
# interval_s is in s.
# math.inf draws one level for the whole run.
# uses include Sun et al. random ones-density profiles and connector re-mates.
def random_levels(signal: str, *, interval_s: float, dist: str = "uniform", a: float = 0.0, b: float = 1.0,
                  lo: float = -math.inf, hi: float = math.inf, choices=None, amp=1.0, offset=0.0,
                  **kw) -> Component:
    tv = None if choices is None else np.asarray(choices, dtype=np.float64)
    if dist == "choice" and (tv is None or tv.ndim != 1 or tv.size == 0):
        raise ScenarioError("dist='choice' needs a non-empty 1-D choices list")
    return Component(signal, "random_levels", params=(interval_s, a, b, lo, hi), dist=dist, table_v=tv, amp=amp,
                     offset=offset, **_check_options(kw))


# Uniform-grid table - values (n,) | (Bs, n) | (Bs, E, n) at x = i*interval_s (zoh or linear - periodic with period n*interval_s).
def sampled(signal: str, interval_s: float, values, *, periodic: bool = False, linear: bool = True, amp=1.0,
            offset=0.0, **kw) -> Component:
    v = np.asarray(values, dtype=np.float64)
    n = v.shape[-1]
    return Component(signal, "sampled", params=(interval_s,), table_v=v, periodic=periodic, linear=linear,
                     period_s=float(n * interval_s if periodic else 0.0), amp=amp, offset=offset,
                     **_check_options(dict(kw, **({"common": False} if v.ndim == 3 else {}))))


# Gate a component with a burst envelope - on for on_s, off for off_s, repeating (phase relative to t0).
def with_burst(comp: Component, on_s: float, off_s: float, phase_s: float = 0.0) -> Component:
    if on_s <= 0 or off_s < 0:
        raise ScenarioError("burst needs on_s > 0 and off_s >= 0")
    return dataclasses.replace(comp, burst_on_s=float(on_s), burst_off_s=float(off_s), burst_phase_s=float(phase_s))
