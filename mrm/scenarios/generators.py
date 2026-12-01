# Build a scenario from pulses, ramps and other waveforms. Each builder returns one component.
from __future__ import annotations

import dataclasses
import math

import numpy as np
from typing import Any
from numpy.typing import ArrayLike

from .components import (
    AggressorSpec,
    Component,
    ResetSpec,
)
from .profiles import (
    helper_rectified_sine_profile,
    helper_smooth_step_profile,
    helper_trapezoid_profile,
)
from .compression import helper_component_ramp_rate, validation_compression_rates
from .convergence import (
    CONVERGENCE_METRICS,
    CONVERGENCE_PER_RING,
    DEFAULT_CONVERGENCE_TOLERANCES,
    ConvergenceCertificate,
    ConvergenceReport,
    validation_convergence_results,
    assembly_convergence_plan,
    validation_compression_certificate,
)
from .definition import (
    COMPRESSION_RATE_FRACTION,
    FAST_RATE_REF_K_PER_S,
    Scenario,
    assembly_scenario_stack,
)
from .kernels.edges import helper_last_linear_tick
from .evaluation import (
    assembly_batch_disturbances,
    assembly_world_disturbances,
    assembly_signal_values,
    assembly_signal_defaults,
    assembly_disturbance_history,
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
    "assembly_signal_defaults", "assembly_world_disturbances", "assembly_signal_values", "helper_last_linear_tick", "assembly_batch_disturbances", "assembly_disturbance_history",
    # numpy reference shapes (also used by calibrate and the library)
    "helper_trapezoid_profile", "helper_rectified_sine_profile", "helper_smooth_step_profile",
    # data model
    "Component", "AggressorSpec", "ResetSpec", "Scenario", "ScenarioArrays", "DisturbanceFrame",
    "assembly_constant", "assembly_step", "assembly_pulse", "assembly_linear_table", "assembly_trapezoid", "assembly_square", "assembly_triangle", "assembly_sawtooth", "assembly_rectified_sine", "assembly_sine",
    "assembly_smooth_step", "assembly_random_walk", "assembly_random_levels", "assembly_sampled_series", "assembly_burst", "assembly_scenario_stack",
    # time compression
    "FAST_RATE_REF_K_PER_S", "COMPRESSION_RATE_FRACTION", "helper_component_ramp_rate", "validation_compression_rates",
    "CONVERGENCE_METRICS", "CONVERGENCE_PER_RING", "DEFAULT_CONVERGENCE_TOLERANCES", "ConvergenceCertificate", "ConvergenceReport",
    "assembly_convergence_plan", "validation_convergence_results", "validation_compression_certificate",
]


# component builders

# check the extra keyword options of a builder against the Component fields it may pass on - return them.
def _validation_component_options(
    kw: dict,  # kw = options (field units) - element selection, time window, random stream, provenance and other Component fields - type dict
) -> (
    dict  # return = options (field units) - extra settings checked against the supported Component fields - type dict
):
    # The builder supplies the waveform itself. Extra options describe where, when and with what evidence it applies.
    allowed = {f.name for f in dataclasses.fields(Component)} - {"signal", "kind", "params", "table_t", "table_v",
                                                                 "amp", "offset", "period_s"}
    # A keyword outside that set may be a misspelled experiment input.
    bad = set(kw) - allowed
    # Unrecognized options cannot safely be forwarded to the component.
    if bad:
        # Name both the unexpected fields and the accepted choices.
        raise ScenarioError(f"unknown component options {sorted(bad)}; allowed: {sorted(allowed)}")
    return kw


# Constant `value` (scalar or (B,) per world) while active.
def assembly_constant(
    signal: str,  # signal = signal (1) - physical disturbance name from the signal catalog - type str scalar
    value: ArrayLike,  # value = values (signal units) - scalar for all devices or array with shape (worlds,) where worlds counts devices - type ArrayLike
    **kw: Any,  # kw = options (field units) - element selection, time window, random stream, provenance and other Component fields - type Any
) -> (
    Component  # return = component (signal units) - fixed value over the active window - type Component
):
    # The raw constant has level one, so the requested physical value is its amplitude.
    return Component(signal, "const", amp=value, **_validation_component_options(kw))


# a step of `delta` at time t_s, held for ever.
def assembly_step(
    signal: str,  # signal = signal (1) - physical disturbance name from the signal catalog - type str scalar
    t_s: float,  # t_s = onset (s) - time at which the new value starts - type float scalar
    delta: ArrayLike,  # delta = values (signal units) - scalar for all devices or array with shape (worlds,) where worlds counts devices - type ArrayLike
    **kw: Any,  # kw = options (field units) - element selection, time window, random stream, provenance and other Component fields - type Any
) -> (
    Component  # return = component (signal units) - change held from the selected onset onward - type Component
):
    # A constant starting at the edge leaves a permanent change until the scenario ends.
    return Component(signal, "const", amp=delta, t0_s=float(t_s), **_validation_component_options(kw))


# `value` on [t0_s, t1_s), 0 elsewhere.
def assembly_pulse(
    signal: str,  # signal = signal (1) - physical disturbance name from the signal catalog - type str scalar
    t0_s: float,  # t0_s = start (s) - first time at which the disturbance is active - type float scalar
    t1_s: float,  # t1_s = end (s) - exclusive end of the disturbance - type float scalar
    value: ArrayLike,  # value = values (signal units) - scalar for all devices or array with shape (worlds,) where worlds counts devices - type ArrayLike
    **kw: Any,  # kw = options (field units) - element selection, time window, random stream, provenance and other Component fields - type Any
) -> (
    Component  # return = component (signal units) - value active on the half-open pulse interval - type Component
):
    # The same constant on a bounded window switches off exactly at the upper endpoint.
    return Component(signal, "const", amp=value, t0_s=float(t0_s), t1_s=float(t1_s), **_validation_component_options(kw))


# define a piecewise-linear table at times t_s in s, relative to t0_s.
# values has shape (n,), (Bs, n) or (Bs, E, n).
# hold the table ends.
# periodic repeats the table with period_s, which defaults to t_s[-1] - t_s[0].
# a periodic table must start at 0.
def assembly_linear_table(
    signal: str,  # signal = signal (1) - physical disturbance name from the signal catalog - type str scalar
    t_s: ArrayLike,  # t_s = knots (s) - ordered local times, shape (samples,) where samples counts knots, with a repeated time for a vertical edge - type ArrayLike
    values: ArrayLike,  # values = levels (signal units) - time samples, shape (samples,), (worlds, samples) or (worlds, elements, samples) where worlds counts devices and elements counts addressed ring or line positions - type ArrayLike
    *,
    amp: ArrayLike = 1.0,  # amp = gain (1 or signal units) - scale on the raw waveform, scalar or shape (worlds,) where worlds counts devices - type ArrayLike
    offset: ArrayLike = 0.0,  # offset = values (signal units) - scalar for all devices or array with shape (worlds,) where worlds counts devices - type ArrayLike
    periodic: bool = False,  # periodic = repeat (1) - wrap the table after one cycle - type bool scalar
    period_s: float | None = None,  # period_s = period (s) - duration of one repeat cycle - type float | None
    **kw: Any,  # kw = options (field units) - element selection, time window, random stream, provenance and other Component fields - type Any
) -> (
    Component  # return = component (signal units) - linear interpolation across the supplied knots and levels - type Component
):
    t = np.asarray(t_s, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    # A knot table needs a first and a last time before its repeat period can be determined.
    if t.ndim != 1 or not t.size:
        # A scalar or empty time axis cannot define a piecewise-linear disturbance.
        raise ScenarioError("pwl table_t needs a non-empty one-dimensional time axis")
    # A repeating profile must know where the local clock wraps.
    if periodic:
        # The supplied period sets the wrap point. Otherwise the first and last knot delimit a cycle.
        period_s = float(period_s if period_s is not None else t[-1] - t[0])
    per_el = v.ndim == 3                                     # one table row per element
    # One row per element supplies its own values on the same time grid, and must retain that element axis.
    return Component(signal, "pwl", table_t=t, table_v=v, amp=amp, offset=offset, periodic=periodic,
                     period_s=float(period_s or 0.0),
                     **_validation_component_options((kw | {"common": False}) if per_el else kw))


# Periodic trapezoid between `offset` and `offset + amp` - rise, high, fall, then low for the rest.
def assembly_trapezoid(
    signal: str,  # signal = signal (1) - physical disturbance name from the signal catalog - type str scalar
    period_s: float,  # period_s = period (s) - duration of one repeat cycle - type float scalar
    rise_s: float,  # rise_s = rise (s) - time for the waveform to increase to its peak - type float scalar
    high_s: float,  # high_s = plateau (s) - time at the peak before falling - type float scalar
    fall_s: float,  # fall_s = fall (s) - time for the waveform to return to its initial level - type float scalar
    *,
    amp: ArrayLike = 1.0,  # amp = gain (1 or signal units) - scale on the raw waveform, scalar or shape (worlds,) where worlds counts devices - type ArrayLike
    offset: ArrayLike = 0.0,  # offset = values (signal units) - scalar for all devices or array with shape (worlds,) where worlds counts devices - type ArrayLike
    **kw: Any,  # kw = options (field units) - element selection, time window, random stream, provenance and other Component fields - type Any
) -> (
    Component  # return = component (signal units) - periodic rise, high, fall and low segments - type Component
):
    # Rise, plateau and fall occupy the first three slots. The rest of the cycle stays at the low level.
    return Component(signal, "trapezoid", period_s=float(period_s), params=(rise_s, high_s, fall_s), amp=amp,
                     offset=offset, **_validation_component_options(kw))


# Square wave - `offset + amp` for duty*period, then `offset`.
def assembly_square(
    signal: str,  # signal = signal (1) - physical disturbance name from the signal catalog - type str scalar
    period_s: float,  # period_s = period (s) - duration of one repeat cycle - type float scalar
    duty: float,  # duty = duty (1) - fraction of the cycle spent at the high level - type float scalar
    *,
    amp: ArrayLike = 1.0,  # amp = gain (1 or signal units) - scale on the raw waveform, scalar or shape (worlds,) where worlds counts devices - type ArrayLike
    offset: ArrayLike = 0.0,  # offset = values (signal units) - scalar for all devices or array with shape (worlds,) where worlds counts devices - type ArrayLike
    **kw: Any,  # kw = options (field units) - element selection, time window, random stream, provenance and other Component fields - type Any
) -> (
    Component  # return = component (signal units) - two-level periodic drive - type Component
):
    # The high fraction partitions a single cycle between two levels.
    if not 0.0 <= duty <= 1.0:
        # A duty outside zero to one would require a negative phase duration.
        raise ScenarioError("duty must be in [0, 1]")
    # A zero rise and fall give vertical edges, and duty times period sets the high duration.
    return assembly_trapezoid(signal, period_s, 0.0, duty * period_s, 0.0, amp=amp, offset=offset, **kw)


# Triangle - up over rise_frac*period, down over the rest (0.5 = symmetric).
def assembly_triangle(
    signal: str,  # signal = signal (1) - physical disturbance name from the signal catalog - type str scalar
    period_s: float,  # period_s = period (s) - duration of one repeat cycle - type float scalar
    *,
    amp: ArrayLike = 1.0,  # amp = gain (1 or signal units) - scale on the raw waveform, scalar or shape (worlds,) where worlds counts devices - type ArrayLike
    offset: ArrayLike = 0.0,  # offset = values (signal units) - scalar for all devices or array with shape (worlds,) where worlds counts devices - type ArrayLike
    rise_frac: float = 0.5,  # rise_frac = rise (1) - fraction of the cycle taken by the rising ramp - type float scalar
    **kw: Any,  # kw = options (field units) - element selection, time window, random stream, provenance and other Component fields - type Any
) -> (
    Component  # return = component (signal units) - continuous linear rise and fall - type Component
):
    # Both legs require a positive share of the triangle’s cycle.
    if not 0.0 < rise_frac < 1.0:
        # A zero-duration leg would turn the triangle into a sawtooth.
        raise ScenarioError("rise_frac must be in (0, 1)")
    # The two linear durations add to one period with no plateau.
    return assembly_trapezoid(signal, period_s, rise_frac * period_s, 0.0, (1.0 - rise_frac) * period_s, amp=amp,
                     offset=offset, **kw)


# one-sided sawtooth - up over period - fall_s, down over fall_s (0 = an instantaneous return).
def assembly_sawtooth(
    signal: str,  # signal = signal (1) - physical disturbance name from the signal catalog - type str scalar
    period_s: float,  # period_s = period (s) - duration of one repeat cycle - type float scalar
    *,
    fall_s: float = 0.0,  # fall_s = fall (s) - time for the waveform to return to its initial level - type float scalar
    amp: ArrayLike = 1.0,  # amp = gain (1 or signal units) - scale on the raw waveform, scalar or shape (worlds,) where worlds counts devices - type ArrayLike
    offset: ArrayLike = 0.0,  # offset = values (signal units) - scalar for all devices or array with shape (worlds,) where worlds counts devices - type ArrayLike
    **kw: Any,  # kw = options (field units) - element selection, time window, random stream, provenance and other Component fields - type Any
) -> (
    Component  # return = component (signal units) - linear ramp with a selectable reset duration - type Component
):
    # Subtract the fall duration from the period to leave room for the return ramp.
    return assembly_trapezoid(signal, period_s, period_s - fall_s, 0.0, fall_s, amp=amp, offset=offset, **kw)


# return `offset + amp * |sin(pi x / period)|`, the slide-10 aggressor shape.
# the rectified sine fits the read-off to 0.34 degC rms.
# the parabola fit gives 1.6 degC rms.
# see docs/research/01_lightmatter_public.md, 'Verification log', item 5.
def assembly_rectified_sine(
    signal: str,  # signal = signal (1) - physical disturbance name from the signal catalog - type str scalar
    period_s: float,  # period_s = period (s) - duration of one repeat cycle - type float scalar
    *,
    amp: ArrayLike = 1.0,  # amp = gain (1 or signal units) - scale on the raw waveform, scalar or shape (worlds,) where worlds counts devices - type ArrayLike
    offset: ArrayLike = 0.0,  # offset = values (signal units) - scalar for all devices or array with shape (worlds,) where worlds counts devices - type ArrayLike
    **kw: Any,  # kw = options (field units) - element selection, time window, random stream, provenance and other Component fields - type Any
) -> (
    Component  # return = component (signal units) - periodic positive sine lobe - type Component
):
    # The reference pulse uses a rectified sine so each half-sine lobe stays on one side of the offset.
    return Component(signal, "rect_sine", period_s=float(period_s), amp=amp, offset=offset, **_validation_component_options(kw))


# `offset + amp * sin(2 pi x / period)`.
def assembly_sine(
    signal: str,  # signal = signal (1) - physical disturbance name from the signal catalog - type str scalar
    period_s: float,  # period_s = period (s) - duration of one repeat cycle - type float scalar
    *,
    amp: ArrayLike = 1.0,  # amp = gain (1 or signal units) - scale on the raw waveform, scalar or shape (worlds,) where worlds counts devices - type ArrayLike
    offset: ArrayLike = 0.0,  # offset = values (signal units) - scalar for all devices or array with shape (worlds,) where worlds counts devices - type ArrayLike
    **kw: Any,  # kw = options (field units) - element selection, time window, random stream, provenance and other Component fields - type Any
) -> (
    Component  # return = component (signal units) - signed sinusoidal drive - type Component
):
    # The sine uses a full signed cycle around the offset, with amplitude in the signal’s units.
    return Component(signal, "sine", period_s=float(period_s), amp=amp, offset=offset, **_validation_component_options(kw))


# Raised-cosine step of size `amp` starting at t0_s, complete after duration_s (peak rate pi*amp/(2*D)).
def assembly_smooth_step(
    signal: str,  # signal = signal (1) - physical disturbance name from the signal catalog - type str scalar
    t0_s: float,  # t0_s = start (s) - first time at which the disturbance is active - type float scalar
    duration_s: float,  # duration_s = duration (s) - time from initial to final level - type float scalar
    *,
    amp: ArrayLike = 1.0,  # amp = gain (1 or signal units) - scale on the raw waveform, scalar or shape (worlds,) where worlds counts devices - type ArrayLike
    **kw: Any,  # kw = options (field units) - element selection, time window, random stream, provenance and other Component fields - type Any
) -> (
    Component  # return = component (signal units) - smooth transition with zero slope at each end - type Component
):
    # The first parameter is the elapsed time over which the raised cosine moves from zero to one.
    return Component(signal, "smooth_step", t0_s=float(t0_s), params=(duration_s,), amp=amp, **_validation_component_options(kw))


# Brownian path with drift from the counter RNG, linear between knots every knot_s.
# sigma_per_rt_s - standard deviation per sqrt(s).
# drift_per_s - mean slope per s.
# both are in the units of the raw
# value (signal units when amp = 1).
def assembly_random_walk(
    signal: str,  # signal = signal (1) - physical disturbance name from the signal catalog - type str scalar
    *,
    knot_s: float,  # knot_s = spacing (s) - duration between successive random-walk knots - type float scalar
    sigma_per_rt_s: float,  # sigma_per_rt_s = diffusion (signal units per square root s) - standard deviation of a one-second walk increment - type float scalar
    drift_per_s: float = 0.0,  # drift_per_s = drift (signal units/s) - expected rate of change of the walk - type float scalar
    amp: ArrayLike = 1.0,  # amp = gain (1 or signal units) - scale on the raw waveform, scalar or shape (worlds,) where worlds counts devices - type ArrayLike
    **kw: Any,  # kw = options (field units) - element selection, time window, random stream, provenance and other Component fields - type Any
) -> (
    Component  # return = component (signal units) - random walk on a uniform knot grid - type Component
):
    # The compiler converts the diffusion and drift rates to increments for the selected spacing.
    return Component(signal, "random_walk", params=(knot_s, sigma_per_rt_s, drift_per_s), amp=amp,
                     **_validation_component_options(kw))


# draw one level per interval from the counter RNG and clip it to [lo, hi].
# uniform uses [a, b].
# normal uses mean a and standard deviation b.
# choice selects from choices.
# interval_s is in s.
# math.inf draws one level for the whole run.
# uses include Sun et al. random ones-density profiles and connector re-mates.
def assembly_random_levels(
    signal: str,  # signal = signal (1) - physical disturbance name from the signal catalog - type str scalar
    *,
    interval_s: float,  # interval_s = interval (s) - duration between successive samples or new random draws - type float scalar
    dist: str = 'uniform',  # dist = distribution (1) - uniform, normal or discrete choice - type str scalar
    a: float = 0.0,  # a = first (signal units) - uniform lower bound or normal mean - type float scalar
    b: float = 1.0,  # b = second (signal units) - uniform upper bound or normal standard deviation - type float scalar
    lo: float = -math.inf,  # lo = minimum (signal units) - lower clipping bound on the drawn level - type float scalar
    hi: float = math.inf,  # hi = maximum (signal units) - upper clipping bound on the drawn level - type float scalar
    choices: ArrayLike | None = None,  # choices = alternatives (signal units) - equally likely finite levels, shape (levels,) where levels counts supplied values, or None for a continuous law - type ArrayLike | None
    amp: ArrayLike = 1.0,  # amp = gain (1 or signal units) - scale on the raw waveform, scalar or shape (worlds,) where worlds counts devices - type ArrayLike
    offset: ArrayLike = 0.0,  # offset = values (signal units) - scalar for all devices or array with shape (worlds,) where worlds counts devices - type ArrayLike
    **kw: Any,  # kw = options (field units) - element selection, time window, random stream, provenance and other Component fields - type Any
) -> (
    Component  # return = component (signal units) - independent level for each time interval - type Component
):
    # Only the discrete distribution stores a table of possible levels.
    tv = None if choices is None else np.asarray(choices, dtype=np.float64)
    # Each choice must be one selectable value in a nonempty list.
    if dist == "choice" and (tv is None or tv.ndim != 1 or tv.size == 0):
        # Without that list there is no defined discrete distribution.
        raise ScenarioError("dist='choice' needs a non-empty 1-D choices list")
    # Interval, distribution parameters and clipping bounds are saved together so the seeded draw can be reproduced.
    return Component(signal, "random_levels", params=(interval_s, a, b, lo, hi), dist=dist, table_v=tv, amp=amp,
                     offset=offset, **_validation_component_options(kw))


# Uniform-grid table - values (n,) | (Bs, n) | (Bs, E, n) at x = i*interval_s (zoh or linear - periodic with period n*interval_s).
def assembly_sampled_series(
    signal: str,  # signal = signal (1) - physical disturbance name from the signal catalog - type str scalar
    interval_s: float,  # interval_s = interval (s) - duration between successive samples or new random draws - type float scalar
    values: ArrayLike,  # values = levels (signal units) - time samples, shape (samples,), (worlds, samples) or (worlds, elements, samples) where worlds counts devices and elements counts addressed ring or line positions - type ArrayLike
    *,
    periodic: bool = False,  # periodic = repeat (1) - wrap the table after one cycle - type bool scalar
    linear: bool = True,  # linear = interpolate (1) - linearly connect samples or hold each value until the next sample - type bool scalar
    amp: ArrayLike = 1.0,  # amp = gain (1 or signal units) - scale on the raw waveform, scalar or shape (worlds,) where worlds counts devices - type ArrayLike
    offset: ArrayLike = 0.0,  # offset = values (signal units) - scalar for all devices or array with shape (worlds,) where worlds counts devices - type ArrayLike
    **kw: Any,  # kw = options (field units) - element selection, time window, random stream, provenance and other Component fields - type Any
) -> (
    Component  # return = component (signal units) - uniformly sampled signal with the requested interpolation - type Component
):
    v = np.asarray(values, dtype=np.float64)
    # A sampled series needs at least one time value in each shared, per-world or per-element row.
    if v.ndim not in (1, 2, 3) or not v.size:
        # A scalar or empty array has no time axis to interpolate.
        raise ScenarioError("sampled values need a nonempty time axis, optionally preceded by world and element axes")
    n = v.shape[-1]
    # A repeating series wraps after its sample count times its spacing. Element-specific rows retain their own signals.
    return Component(signal, "sampled", params=(interval_s,), table_v=v, periodic=periodic, linear=linear,
                     period_s=float(n * interval_s if periodic else 0.0), amp=amp, offset=offset,
                     **_validation_component_options((kw | {"common": False}) if v.ndim == 3 else kw))


# Gate a component with a burst envelope - on for on_s, off for off_s, repeating (phase relative to t0).
def assembly_burst(
    comp: Component,  # comp = waveform (signal units) - component to gate - type Component
    on_s: float,  # on_s = on (s) - duration for which the gate passes the waveform - type float scalar
    off_s: float,  # off_s = off (s) - duration for which the gate suppresses the waveform - type float scalar
    phase_s: float = 0.0,  # phase_s = phase (s) - offset of the burst clock relative to the component start - type float scalar
) -> (
    Component  # return = component (signal units) - existing component with a repeating on/off window - type Component
):
    # A burst needs a positive on time and a nonnegative gap before the next cycle.
    if on_s <= 0 or off_s < 0:
        # Those durations define a forward gate with an active interval.
        raise ScenarioError("burst needs on_s > 0 and off_s >= 0")
    # Replace only the gate timing and keep the component’s waveform, units and source.
    return dataclasses.replace(comp, burst_on_s=float(on_s), burst_off_s=float(off_s), burst_phase_s=float(phase_s))
