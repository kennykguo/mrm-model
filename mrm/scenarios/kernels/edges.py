# Find the next tick at which the disturbance can change its slope.
from __future__ import annotations

import math

import numpy as np
from numba import njit

from mrm.core.timing import TICK_ATOL
from .clock import helper_cycle_position, helper_knot_interval
from ..signals import (
    CF_BURST_OFF,
    CF_BURST_ON,
    CF_BURST_PHASE,
    CF_HSMOOTH,
    CF_P0,
    CF_P1,
    CF_P2,
    CF_PERIOD,
    CF_PHASE,
    CF_T0,
    CF_T1,
    CI_FLAGS,
    CI_KIND,
    CI_TAB_LEN,
    CI_TAB_OFF,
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
    K_WAVELENGTH_SWEEP,
    NO_BREAK,
    SI_C0,
    SI_CLIP,
    SI_NC,
)


# Distance in local time x (ticks) to the next point where the raw generator stops being linear (inf - never).
# Curved kinds return at most `hsmooth` (CF_HSMOOTH) while they are on their curved part.
@njit(cache=True, inline="always")
def helper_waveform_break_distance(
    kind: int,  # kind = shape (1) - registered numerical identifier for the waveform generator - type int scalar
    x: float,  # x = time (ticks) - local waveform time measured from the component origin including its phase - type float scalar
    period: float,  # period = period (ticks) - cycle duration of this waveform, used only by repeating shapes - type float scalar
    p0: float,  # p0 = first (ticks) - rise duration, smooth-step duration, sample spacing or random knot period, according to the shape - type float scalar
    p1: float,  # p1 = second (shape units) - high time in ticks, walk increment deviation or first random-level parameter - type float scalar
    p2: float,  # p2 = third (shape units) - fall time in ticks, walk drift per knot or second random-level parameter - type float scalar
    flags: int,  # flags = flags (1) - packed settings for repetition, interpolation, address sharing and window behavior - type int scalar
    tab: np.ndarray,  # tab = table (shape units) - shape (slots,) where slots counts time knots and raw values stored for this device - type np.ndarray
    tab_off: int,  # tab_off = offset (entries) - first slot of this waveform in the packed table row - type int scalar
    tab_len: int,  # tab_len = count (entries) - number of time samples or discrete choices per addressed element - type int scalar
    hsmooth: float,  # hsmooth = spacing (ticks) - longest interval allowed by the curved waveform interpolation bound - type float scalar
) -> (
    float  # return = distance (ticks) - local time to the next edge or curvature limit, or positive infinity when absent - type float scalar
):
    inf = math.inf
    # A constant profile has no interior edge.
    if kind == K_CONST:
        # It can be extended indefinitely until its outer window or gate changes.
        return inf
    # Scan corners delimit the ramp, plateau and return portions of the periodic waveform.
    if kind == K_TRAPEZOID or kind == K_WAVELENGTH_SWEEP:
        xm = helper_cycle_position(x, period)
        # The cycle boundary is the next possible corner if all interior corners lie behind the current phase.
        best = period - xm
        # Visit the end of the rise, the end of the high plateau and the end of the fall.
        for pos in (p0, p0 + p1, p0 + p1 + p2):
            # Keep the earliest corner strictly in the future, skipping zero-duration phases.
            if pos > xm and pos - xm < best:
                # Distance to that corner is its cycle position minus the phase already elapsed.
                best = pos - xm
        # The earliest remaining corner limits interpolation over this shape.
        return best
    # The absolute sine has a cusp at the cycle boundary and curvature inside the cycle.
    if kind == K_RECT_SINE:
        # Respect the tighter of the curvature limit and the distance to the next cusp.
        return min(hsmooth, period - helper_cycle_position(x, period))
    # A full sine is smooth through every cycle boundary.
    if kind == K_SINE:
        # The curvature limit alone determines its permitted interpolation interval.
        return hsmooth
    # The smooth step has a single curved rising segment between two held levels.
    if kind == K_SMOOTH_STEP:
        # Before onset the next change of curvature is at local time zero.
        if x < 0.0:
            # Negating the local time gives the distance back to that origin.
            return -x
        # During the rise the approximation is limited both by curvature and by the final plateau.
        if x < p0:
            # Stop at the smaller of the interpolation bound and the remaining rise time.
            return min(hsmooth, p0 - x)
        # A completed smooth step stays flat indefinitely.
        return inf
    # A knot table can change slope at the next knot or restart at the period boundary.
    if kind == K_PWL:
        n = tab_len
        # Repeating tables must locate their knot interval on the wrapped time axis.
        if (flags & FL_PERIODIC) != 0:
            xm = helper_cycle_position(x, period)
            i = helper_knot_interval(tab, tab_off, n, xm)
            # A later knot within this cycle can end the current linear segment.
            if i + 1 <= n - 1 and tab[tab_off + i + 1] > xm:
                # Use the first of the next stored time and the wrap of the waveform.
                return min(tab[tab_off + i + 1] - xm, period - xm)
            # Past the final knot, the table holds its level up to the period boundary.
            return period - xm
        i = helper_knot_interval(tab, tab_off, n, x)
        # A single-pass trace holds its last level indefinitely.
        if i >= n - 1:
            # There are no further table knots on its time axis.
            return inf
        # The next stored time ends the current piecewise-linear interval.
        return tab[tab_off + i + 1] - x
    # Random walks, held draws and regularly sampled traces can all change at their regular grid boundaries.
    if kind == K_RANDOM_WALK or kind == K_RANDOM_LEVELS or kind == K_SAMPLED:
        d = p0                                               # knot, interval or sample spacing (ticks)
        # A run-long random hold has no finite sample spacing.
        if not (d > 0.0 and d < inf):
            # There is no future draw boundary when the interval is infinite.
            return inf
        # Only a repeating sampled table continues to generate regularly spaced edges at negative times.
        periodic_sampled = kind == K_SAMPLED and (flags & FL_PERIODIC) != 0
        # A finite sample table stops changing when its last stored level has been reached.
        if kind == K_SAMPLED and not periodic_sampled and x >= (tab_len - 1) * d:
            # The final value can be held indefinitely after this sample.
            return inf
        # Single-pass signals keep their initial level before the first knot.
        if x < 0.0 and not periodic_sampled:
            # constant before x = 0 (walk at 0, first sample held) or first level up to x = d
            # A random level spans the origin and changes at its first full interval. A walk or trace starts moving at zero.
            return d - x if kind == K_RANDOM_LEVELS else -x
        # knots at every multiple of d (a periodic table also has them at negative x, e.g. a negative phase)
        # Move to the first multiple of the sample spacing strictly after the query.
        return (math.floor(x / d) + 1.0) * d - x
    return inf


# Plant tick (float) of component c's next linearity break after tick t (inf - none).
@njit(cache=True, inline="always")
def helper_next_disturbance_break(
    c: int,  # c = index (1) - compiled disturbance row being evaluated on this device - type int scalar
    t: float,  # t = time (ticks) - position on the uncompressed plant clock - type float scalar
    compression: float,  # compression = speed (1) - multiplier from plant time to the clock of a slow disturbance - type float scalar
    comp_i64: np.ndarray,  # comp_i64 = indices (indices) - shape (components, fields) where components counts compiled disturbance rows and fields counts integer layout columns - type np.ndarray
    comp_f64_b: np.ndarray,  # comp_f64_b = settings (shape units) - shape (components, fields) where components counts compiled disturbance rows and fields counts times, gains and levels - type np.ndarray
    tab_b: np.ndarray,  # tab_b = table (shape units) - shape (slots,) where slots counts packed knots and raw sample values for this world - type np.ndarray
) -> (
    float  # return = time (ticks) - next plant-clock time where this component changes its interpolation segment - type float scalar
):
    flags = comp_i64[c, CI_FLAGS]
    # A slow component's clock advances by the compression factor on each plant tick.
    axis_scale = compression if (flags & FL_SLOW) != 0 else 1.0
    # Multiplying by that speed places the plant time on the component's own axis.
    t_axis = t * axis_scale
    t0 = comp_f64_b[c, CF_T0]
    t1 = comp_f64_b[c, CF_T1]
    # Before onset the signal stays fixed at zero or its held starting value.
    if t_axis < t0:
        # Convert the opening of the component window back to the plant clock.
        return t0 / axis_scale
    # After the active window it is permanently absent or held at its ending level.
    if t_axis >= t1:
        # Future shape changes inside the generator no longer reach the plant.
        return math.inf
    best = t1
    on = comp_f64_b[c, CF_BURST_ON]
    # An enabled burst can switch the contribution off or on before its next waveform edge.
    if on > 0.0:
        # Adding the on- and off-durations gives the time between identical gate transitions.
        per = on + comp_f64_b[c, CF_BURST_OFF]
        # Relative time puts this sample in the gate's on or off interval.
        burst_pos = helper_cycle_position(t_axis - t0 - comp_f64_b[c, CF_BURST_PHASE], per)
        # An open gate changes at the end of its on-time. A closed gate changes at the start of its next cycle.
        nxt = on - burst_pos if burst_pos < on else per - burst_pos
        # Keep the earliest of the gate transition and the physical window end.
        best = min(best, t_axis + nxt)
    # Waveform edges use the local generator clock measured from onset and shifted by its phase.
    x = t_axis - t0 + comp_f64_b[c, CF_PHASE]
    dx = helper_waveform_break_distance(comp_i64[c, CI_KIND], x, comp_f64_b[c, CF_PERIOD], comp_f64_b[c, CF_P0],
                         comp_f64_b[c, CF_P1], comp_f64_b[c, CF_P2], flags, tab_b, comp_i64[c, CI_TAB_OFF],
                         comp_i64[c, CI_TAB_LEN], comp_f64_b[c, CF_HSMOOTH])
    h_smooth = comp_f64_b[c, CF_HSMOOTH]    # curved components (smooth kinds, mapped ramps) break every h_smooth ticks
    # A curved mapping, including transition density on a linear ramp, can need an extra interpolation boundary.
    if h_smooth < dx:
        dx = h_smooth
    # Select the earliest of the shape, curvature, gate and window limits on the component clock.
    best = min(best, t_axis + dx)
    # Divide by the component clock speed to locate that limit on the plant clock.
    return best / axis_scale


# return the last tick kb > tick over which signal `sig` stays linear at the sampled ticks.
# first-order hold is exact over [tick, kb] for linear components.
# an edge at tick m, or between m-1 and m, gives
# kb = m - 1.
# a point within the plant clock rounding tolerance above a tick counts as on that tick to allow float
# rounding.
# return at least tick + 1.
# return NO_BREAK (2**62) when no break is ahead.
# curved components break at CF_HSMOOTH intervals.
# their summed error from a straight line stays within foh_tol.
# when SI_CLIP is set, the sum can meet a clip limit between waveform edges.
# return tick + 1 because the edge locations alone cannot locate that change of slope.
@njit(cache=True)
def helper_last_linear_tick(
    sig: int,  # sig = index (1) - row assigned to the named signal in the compiled layout - type int scalar
    tick: int,  # tick = time (ticks) - integer position on the uncompressed plant clock - type int scalar
    compression: float,  # compression = speed (1) - multiplier from plant time to the clock of a slow disturbance - type float scalar
    sig_i64: np.ndarray,  # sig_i64 = layout (indices) - shape (signals, fields) where signals counts named device inputs and fields counts integer layout columns - type np.ndarray
    comp_i64: np.ndarray,  # comp_i64 = indices (indices) - shape (components, fields) where components counts compiled disturbance rows and fields counts integer layout columns - type np.ndarray
    comp_f64_b: np.ndarray,  # comp_f64_b = settings (shape units) - shape (components, fields) where components counts compiled disturbance rows and fields counts times, gains and levels - type np.ndarray
    tab_b: np.ndarray,  # tab_b = table (shape units) - shape (slots,) where slots counts packed knots and raw sample values for this world - type np.ndarray
) -> (
    int  # return = stop (ticks) - last tick for a linear plant step or the no-break sentinel when no edge lies ahead - type int scalar
):
    # A summed signal may start clipping between two component edges.
    if sig_i64[sig, SI_CLIP] != 0:
        # One tick preserves the true clipped samples when the crossing time is unknown.
        return tick + 1
    t = float(tick)
    t_next = math.inf
    c0 = sig_i64[sig, SI_C0]
    # A change in any contributing waveform can end the linear segment of the combined signal.
    for c in range(c0, c0 + sig_i64[sig, SI_NC]):
        t_comp = helper_next_disturbance_break(c, t, compression, comp_i64, comp_f64_b, tab_b)
        # Track the earliest physical break across all of those components.
        if t_comp < t_next:
            t_next = t_comp
    # An infinite time or one beyond the supported tick range has no usable future boundary.
    if not (t_next < float(NO_BREAK)):
        # The kernel's common sentinel permits a long step limited by the other signals.
        return np.int64(NO_BREAK)
    # The last safe integer sample precedes the edge. Treat only clock roundoff as an edge landing on a whole tick.
    kb = np.int64(math.ceil(t_next - (TICK_ATOL + 4.0 * np.finfo(np.float64).eps * t_next))) - 1
    # Adjacent ticks have no interior samples to interpolate.
    if kb < tick + 1:
        # Taking one tick is exact even when a discontinuity occurs between its endpoints.
        kb = tick + 1
    return kb
