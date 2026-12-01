# Evaluate the disturbances seen by one ring bank or by every world in an experiment.
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .kernels.clock import helper_cycle_position
from .kernels.waveforms import helper_raw_waveform_value
from .signals import (
    CF_AMP,
    CF_BURST_OFF,
    CF_BURST_ON,
    CF_BURST_PHASE,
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
    CI_SLOT,
    CI_TAB_LEN,
    CI_TAB_OFF,
    FL_COMMON,
    FL_HOLD_AFTER,
    FL_HOLD_BEFORE,
    FL_PER_ELEMENT,
    FL_SLOW,
    K_RANDOM_LEVELS,
    K_RANDOM_WALK,
    MAP_BERNOULLI_TD,
    SF_HI,
    SF_LO,
    SI_C0,
    SI_NC,
    SI_OFF,
    SI_WIDTH,
)


# add offset + amp * map(raw(x)) to element e at plant tick t, in signal units.
# x = t_axis - t0 + phase, in ticks.
# slow components use t_axis = t * compression.
# other components use t_axis = t.
# outside [t0, t1), add 0 unless a hold flag applies.
# a burst envelope can also set the contribution to 0.
@njit(cache=True, inline="always")
def helper_disturbance_value(
    c: int,  # c = index (1) - compiled disturbance row being evaluated on this device - type int scalar
    t: float,  # t = time (ticks) - position on the uncompressed plant clock - type float scalar
    compression: float,  # compression = speed (1) - multiplier from plant time to the clock of a slow disturbance - type float scalar
    e: int,  # e = index (1) - physical element within the named signal - type int scalar
    comp_i64: np.ndarray,  # comp_i64 = indices (indices) - shape (components, fields) where components counts compiled disturbance rows and fields counts integer layout columns - type np.ndarray
    comp_f64_b: np.ndarray,  # comp_f64_b = settings (shape units) - shape (components, fields) where components counts compiled disturbance rows and fields counts times, gains and levels - type np.ndarray
    tab_b: np.ndarray,  # tab_b = table (shape units) - shape (slots,) where slots counts packed knots and raw sample values for this world - type np.ndarray
    keys_b: np.ndarray,  # keys_b = keys (1) - shape (components,) where components counts compiled disturbance rows in this world - type np.ndarray
    cache_b: np.ndarray,  # cache_b = cache (mixed units) - writable shape (slots,) where slots counts knot indices and cached random levels for this world - type np.ndarray
) -> (
    float  # return = contribution (signal units) - change in the selected element after windowing, mapping and scaling - type float scalar
):
    flags = comp_i64[c, CI_FLAGS]
    # Slow components read the accelerated clock. Fast disturbances keep their timing relative to the plant and controller.
    t_axis = t * compression if (flags & FL_SLOW) != 0 else t
    t0 = comp_f64_b[c, CF_T0]
    t1 = comp_f64_b[c, CF_T1]
    # The opening of the active window determines whether an earlier tick receives any contribution.
    if t_axis < t0:
        # An unset pre-window hold means this component is inactive before its start.
        if (flags & FL_HOLD_BEFORE) == 0:
            # Zero adds nothing to the signal baseline or the other components on the same element.
            return 0.0
        # A pre-window hold evaluates the waveform exactly at its authored start.
        t_axis = t0
    # The window excludes its upper endpoint, including when the component holds after ending.
    elif t_axis >= t1:
        # Without a post-window hold this disturbance stops contributing at that endpoint.
        if (flags & FL_HOLD_AFTER) == 0:
            # Returning zero releases the signal to its remaining inputs.
            return 0.0
        # Use the closest representable time inside the window. A fixed backward offset can skip a short final plateau.
        t_axis = np.nextafter(t1, -math.inf)
    on = comp_f64_b[c, CF_BURST_ON]
    # A positive on-duration enables a repeating gate around the waveform.
    if on > 0.0:
        # Remove the burst phase and find the position inside the on-plus-off period.
        burst_pos = helper_cycle_position(t_axis - t0 - comp_f64_b[c, CF_BURST_PHASE], on + comp_f64_b[c, CF_BURST_OFF])
        # The second part of the gate period suppresses this contribution.
        if burst_pos >= on:
            # A closed gate contributes zero even when the underlying waveform is at its peak.
            return 0.0
    # Subtracting the onset and adding phase gives time relative to this waveform's origin.
    x = t_axis - t0 + comp_f64_b[c, CF_PHASE]
    kind = comp_i64[c, CI_KIND]
    e_lo = comp_i64[c, CI_E_LO]
    common = (flags & FL_COMMON) != 0
    # A common disturbance uses counter element zero for every ring. Independent draws use the physical element.
    rng_elem = np.int64(0) if common else np.int64(e)
    cache_off = comp_i64[c, CI_CACHE_OFF]
    # An independent walk needs its own knot number and two endpoint values for each element.
    if kind == K_RANDOM_WALK and not common:
        # Advance to the selected walk’s three consecutive history cells.
        cache_off += 3 * (e - e_lo)
    # An independent random level needs just its interval number and held value.
    elif kind == K_RANDOM_LEVELS and not common:
        # Skip the index and level reserved for each preceding physical element.
        cache_off += 2 * (e - e_lo)
    # Read the raw value before applying the component's statistical mapping, gain and offset.
    raw = helper_raw_waveform_value(kind, x, comp_f64_b[c, CF_PERIOD], comp_f64_b[c, CF_P0], comp_f64_b[c, CF_P1],
                     comp_f64_b[c, CF_P2], comp_f64_b[c, CF_P3], comp_f64_b[c, CF_P4], flags, comp_i64[c, CI_DIST],
                     tab_b, comp_i64[c, CI_TAB_OFF], comp_i64[c, CI_TAB_LEN], e - e_lo, keys_b[c], rng_elem,
                     comp_i64[c, CI_SLOT], cache_b, cache_off)
    # The transition-density map assumes successive independent Bernoulli bits with raw ones probability p.
    if comp_i64[c, CI_MAP] == MAP_BERNOULLI_TD:
        # A transition is either zero-to-one or one-to-zero, giving 2p(1-p).
        raw = 2.0 * raw * (1.0 - raw)
    # Convert the raw level to this component's contribution in the physical signal units.
    return comp_f64_b[c, CF_OFFSET] + comp_f64_b[c, CF_AMP] * raw


# True when a component has a different value on each element (a per-element table, or random draws per element).
# Otherwise one value serves all the elements it covers.
@njit(cache=True, inline="always")
def helper_uses_element_values(
    kind: int,  # kind = shape (1) - registered numerical identifier for the waveform generator - type int scalar
    flags: int,  # flags = flags (1) - packed settings for repetition, interpolation, address sharing and window behavior - type int scalar
) -> (
    bool  # return = separate (1) - true when an element needs its own table lookup or random draw - type bool scalar
):
    # A distinct table row gives each addressed element its own waveform values.
    if (flags & FL_PER_ELEMENT) != 0:
        # The caller must evaluate those rows individually even when they share a time axis.
        return True
    # Random levels and walks also differ by element unless they explicitly share a draw.
    return (kind == K_RANDOM_WALK or kind == K_RANDOM_LEVELS) and (flags & FL_COMMON) == 0


# evaluate one signal of one batch row at plant tick `tick`.
# write only out[off:off+width].
# sig is the signal id.
# tick is int64 >= 0.
# compression is scenario.time_compression.
# the remaining arguments are ScenarioArrays fields, with batch rows selected as follows -
# sig_i64 (S, NSI), sig_f64 (S, NSF), elem_default (V,), comp_i64 (C, NCI)
# comp_f64_b = comp_f64[bb] (C, NCF), tab_b = tab_f64[bb] (NT,)
# keys_b = keys[b] (C,) uint64, cache_b = cache[b] (NK,) float64, out (V,) float64
# bb is b when comp_f64 has per-world rows, or 0 for shared parameters.
# cache_b changes in place.
# all time fields are in ticks of ScenarioArrays.dt_s.
@njit(cache=True, inline="always")
def assembly_signal_values(
    sig: int,  # sig = index (1) - row assigned to the named signal in the compiled layout - type int scalar
    tick: int,  # tick = time (ticks) - integer position on the uncompressed plant clock - type int scalar
    compression: float,  # compression = speed (1) - multiplier from plant time to the clock of a slow disturbance - type float scalar
    sig_i64: np.ndarray,  # sig_i64 = layout (indices) - shape (signals, fields) where signals counts named device inputs and fields counts integer layout columns - type np.ndarray
    sig_f64: np.ndarray,  # sig_f64 = limits (signal units) - shape (signals, limits) where signals counts named inputs and limits counts lower and upper clip values - type np.ndarray
    elem_default: np.ndarray,  # elem_default = baseline (signal units) - shape (elements,) where elements counts all flattened signal positions of one device - type np.ndarray
    comp_i64: np.ndarray,  # comp_i64 = indices (indices) - shape (components, fields) where components counts compiled disturbance rows and fields counts integer layout columns - type np.ndarray
    comp_f64_b: np.ndarray,  # comp_f64_b = settings (shape units) - shape (components, fields) where components counts compiled disturbance rows and fields counts times, gains and levels - type np.ndarray
    tab_b: np.ndarray,  # tab_b = table (shape units) - shape (slots,) where slots counts packed knots and raw sample values for this world - type np.ndarray
    keys_b: np.ndarray,  # keys_b = keys (1) - shape (components,) where components counts compiled disturbance rows in this world - type np.ndarray
    cache_b: np.ndarray,  # cache_b = cache (mixed units) - writable shape (slots,) where slots counts knot indices and cached random levels for this world - type np.ndarray
    out: np.ndarray,  # out = signals (signal units) - writable shape (elements,) where elements counts all flattened signal positions of one world - type np.ndarray
) -> (
    None  # return = None - write the selected signal into the output row and update its active random caches - type None
):
    t = float(tick)
    off = sig_i64[sig, SI_OFF]
    w = sig_i64[sig, SI_WIDTH]
    # Replace the previous tick's values with this signal's baseline before adding current components.
    for e in range(w):
        # Copy from the same flattened position because the defaults and output share one signal layout.
        out[off + e] = elem_default[off + e]
    c0 = sig_i64[sig, SI_C0]
    # The scenario compiler groups every contribution to this signal into a contiguous range.
    for c in range(c0, c0 + sig_i64[sig, SI_NC]):
        e_lo = comp_i64[c, CI_E_LO]
        e_hi = comp_i64[c, CI_E_HI]
        # Element-specific tables and random streams must each be evaluated at their own physical index.
        if helper_uses_element_values(comp_i64[c, CI_KIND], comp_i64[c, CI_FLAGS]):
            # Walk the physical elements covered by this compiled disturbance row.
            for e in range(e_lo, e_hi):
                # Superpose this element’s disturbance on its baseline and any previous contributions.
                out[off + e] += helper_disturbance_value(c, t, compression, e, comp_i64, comp_f64_b, tab_b, keys_b, cache_b)
        else:
            # A shared waveform has a single value for the addressed range, so evaluate it once.
            v = helper_disturbance_value(c, t, compression, e_lo, comp_i64, comp_f64_b, tab_b, keys_b, cache_b)
            # Add that same contribution to every physical element covered by the row.
            for e in range(e_lo, e_hi):
                # The same value shifts every addressed element while preserving their previous levels.
                out[off + e] += v
    lo = sig_f64[sig, SF_LO]
    hi = sig_f64[sig, SF_HI]
    # Clamp the sum after all components are combined, using the signal's permitted physical range.
    for e in range(w):
        # Read the accumulated value at this physical element before applying either signal limit.
        v = out[off + e]
        # A value below the physical minimum saturates at the lower limit.
        if v < lo:
            # Store the minimum permitted value in this signal’s element slot.
            out[off + e] = lo
        # A value above the physical maximum saturates at the upper limit.
        elif v > hi:
            # Store the maximum permitted value in that same physical slot.
            out[off + e] = hi


# copy elem_default into out at reset, once per batch row.
@njit(cache=True, inline="always")
def assembly_signal_defaults(
    elem_default: np.ndarray,  # elem_default = baseline (signal units) - shape (elements,) where elements counts all flattened signal positions of one device - type np.ndarray
    out: np.ndarray,  # out = signals (signal units) - writable shape (elements,) where elements counts all flattened signal positions of one world - type np.ndarray
) -> (
    None  # return = None - initialize the output buffer with one device’s default signals - type None
):
    # Initialize every flattened signal position so inactive signals keep their physical defaults.
    for i in range(out.shape[0]):
        out[i] = elem_default[i]


# evaluate the signals with components for one batch row at plant tick `tick`.
# signals without components keep the defaults written by assembly_signal_defaults.
# arguments match assembly_signal_values without sig.
# call this function inside the engine loop over batch rows.
@njit(cache=True)
def assembly_world_disturbances(
    tick: int,  # tick = time (ticks) - integer position on the uncompressed plant clock - type int scalar
    compression: float,  # compression = speed (1) - multiplier from plant time to the clock of a slow disturbance - type float scalar
    sig_i64: np.ndarray,  # sig_i64 = layout (indices) - shape (signals, fields) where signals counts named device inputs and fields counts integer layout columns - type np.ndarray
    sig_f64: np.ndarray,  # sig_f64 = limits (signal units) - shape (signals, limits) where signals counts named inputs and limits counts lower and upper clip values - type np.ndarray
    elem_default: np.ndarray,  # elem_default = baseline (signal units) - shape (elements,) where elements counts all flattened signal positions of one device - type np.ndarray
    comp_i64: np.ndarray,  # comp_i64 = indices (indices) - shape (components, fields) where components counts compiled disturbance rows and fields counts integer layout columns - type np.ndarray
    comp_f64_b: np.ndarray,  # comp_f64_b = settings (shape units) - shape (components, fields) where components counts compiled disturbance rows and fields counts times, gains and levels - type np.ndarray
    tab_b: np.ndarray,  # tab_b = table (shape units) - shape (slots,) where slots counts packed knots and raw sample values for this world - type np.ndarray
    keys_b: np.ndarray,  # keys_b = keys (1) - shape (components,) where components counts compiled disturbance rows in this world - type np.ndarray
    cache_b: np.ndarray,  # cache_b = cache (mixed units) - writable shape (slots,) where slots counts knot indices and cached random levels for this world - type np.ndarray
    out: np.ndarray,  # out = signals (signal units) - writable shape (elements,) where elements counts all flattened signal positions of one world - type np.ndarray
) -> (
    None  # return = None - update the active signals and random caches of one simulated device - type None
):
    # The output row was initialized at reset. Only signals with active descriptions need to be revisited.
    for s in range(sig_i64.shape[0]):
        # A signal with no component still holds the baseline installed during initialization.
        if sig_i64[s, SI_NC] > 0:
            assembly_signal_values(s, tick, compression, sig_i64, sig_f64, elem_default, comp_i64, comp_f64_b, tab_b,
                               keys_b, cache_b, out)


# evaluate all batch rows in a serial loop and write out (B, V).
# comp_f64 has shape (Bs, C, NCF) and tab_f64 has shape (Bs, NT), with Bs in {1, B}.
# keys is (B, C) uint64 and cache is (B, NK).
# each batch row starts from elem_default.
@njit(cache=True)
def assembly_batch_disturbances(
    tick: int,  # tick = time (ticks) - integer position on the uncompressed plant clock - type int scalar
    compression: float,  # compression = speed (1) - multiplier from plant time to the clock of a slow disturbance - type float scalar
    sig_i64: np.ndarray,  # sig_i64 = layout (indices) - shape (signals, fields) where signals counts named device inputs and fields counts integer layout columns - type np.ndarray
    sig_f64: np.ndarray,  # sig_f64 = limits (signal units) - shape (signals, limits) where signals counts named inputs and limits counts lower and upper clip values - type np.ndarray
    elem_default: np.ndarray,  # elem_default = baseline (signal units) - shape (elements,) where elements counts all flattened signal positions of one device - type np.ndarray
    comp_i64: np.ndarray,  # comp_i64 = indices (indices) - shape (components, fields) where components counts compiled disturbance rows and fields counts integer layout columns - type np.ndarray
    comp_f64: np.ndarray,  # comp_f64 = settings (shape units) - shape (rows, components, fields) where rows counts shared or per-world settings, components counts disturbances and fields counts real parameters - type np.ndarray
    tab_f64: np.ndarray,  # tab_f64 = tables (shape units) - shape (rows, slots) where rows counts shared or per-world settings and slots counts stored knots and levels - type np.ndarray
    keys: np.ndarray,  # keys = keys (1) - shape (worlds, components) where worlds counts devices and components counts compiled disturbances - type np.ndarray
    cache: np.ndarray,  # cache = cache (mixed units) - shape (worlds, slots) where worlds counts devices and slots counts writable random-state cells - type np.ndarray
    out: np.ndarray,  # out = signals (signal units) - writable shape (worlds, elements) where worlds counts devices and elements counts flattened signal positions - type np.ndarray
) -> (
    None  # return = None - fill the output rows and update each world’s random caches for this tick - type None
):
    bs = comp_f64.shape[0]
    # Each world has its own output row and random history even when it shares waveform settings.
    for b in range(out.shape[0]):
        # A single settings row applies to every world. Otherwise select the matching device row.
        bb = b if bs > 1 else 0
        assembly_signal_defaults(elem_default, out[b])
        assembly_world_disturbances(tick, compression, sig_i64, sig_f64, elem_default, comp_i64, comp_f64[bb], tab_f64[bb], keys[b],
                    cache[b], out[b])


# evaluate every signal at each tick of `ticks` (T,) - out (T, B, V).
@njit(cache=True)
def assembly_disturbance_history(
    ticks: np.ndarray,  # ticks = times (ticks) - shape (samples,) where samples counts requested positions on the plant clock - type np.ndarray
    compression: float,  # compression = speed (1) - multiplier from plant time to the clock of a slow disturbance - type float scalar
    sig_i64: np.ndarray,  # sig_i64 = layout (indices) - shape (signals, fields) where signals counts named device inputs and fields counts integer layout columns - type np.ndarray
    sig_f64: np.ndarray,  # sig_f64 = limits (signal units) - shape (signals, limits) where signals counts named inputs and limits counts lower and upper clip values - type np.ndarray
    elem_default: np.ndarray,  # elem_default = baseline (signal units) - shape (elements,) where elements counts all flattened signal positions of one device - type np.ndarray
    comp_i64: np.ndarray,  # comp_i64 = indices (indices) - shape (components, fields) where components counts compiled disturbance rows and fields counts integer layout columns - type np.ndarray
    comp_f64: np.ndarray,  # comp_f64 = settings (shape units) - shape (rows, components, fields) where rows counts shared or per-world settings, components counts disturbances and fields counts real parameters - type np.ndarray
    tab_f64: np.ndarray,  # tab_f64 = tables (shape units) - shape (rows, slots) where rows counts shared or per-world settings and slots counts stored knots and levels - type np.ndarray
    keys: np.ndarray,  # keys = keys (1) - shape (worlds, components) where worlds counts devices and components counts compiled disturbances - type np.ndarray
    cache: np.ndarray,  # cache = cache (mixed units) - shape (worlds, slots) where worlds counts devices and slots counts writable random-state cells - type np.ndarray
    out: np.ndarray,  # out = signals (signal units) - writable shape (samples, worlds, elements) where samples counts times, worlds counts devices and elements counts flattened signal positions - type np.ndarray
) -> (
    None  # return = None - write the requested history and update the per-world random caches - type None
):
    # Each output slice represents one requested sample time across all devices and signal elements.
    for i in range(ticks.shape[0]):
        assembly_batch_disturbances(ticks[i], compression, sig_i64, sig_f64, elem_default, comp_i64, comp_f64, tab_f64, keys, cache,
                  out[i])
