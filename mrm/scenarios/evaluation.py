# Evaluate each disturbance at a plant tick and find the next waveform edge.
from __future__ import annotations

import math

import numpy as np
from numba import njit

from mrm.core import rng

from .wavelength import physics_frequency_shift_hz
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
    CI_SLOT,
    CI_TAB_LEN,
    CI_TAB_OFF,
    DIST_CHOICE,
    DIST_NORMAL,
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
    K_WAVELENGTH_SWEEP,
    MAP_BERNOULLI_TD,
    NO_BREAK,
    SF_HI,
    SF_LO,
    SI_C0,
    SI_CLIP,
    SI_NC,
    SI_OFF,
    SI_WIDTH,
)

# kernels
# time fields in these kernels use plant ticks.
# the compiler snaps edges near whole ticks to the tick grid.

# x mod p in [0, p) for p > 0, computed as x - p floor(x / p) and corrected into the interval.
# exact for whole-tick x and p below 2**53 (q = floor(x / p) is exact there, and so is p q).
# Otherwise the error is about one ulp of x.
# it is about 15x faster than np.fmod inside numba.
@njit(cache=True, inline="always")
def _mod_positive(x, p):
    r = x - p * math.floor(x / p)
    if r < 0.0:
        r += p
    if r >= p:
        r -= p
    return r


# index i with t_i <= x < t_{i+1} in the sorted times tab[tab_off:tab_off+n], by binary search.
# returns -1 before t_0, and n-1 at or after t_{n-1}.
@njit(cache=True, inline="always")
def _pwl_segment(tab, tab_off, n, x):
    if x < tab[tab_off]:
        return -1
    if x >= tab[tab_off + n - 1]:
        return n - 1
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if tab[tab_off + mid] <= x:
            lo = mid
        else:
            hi = mid
    return lo


# evaluate a random walk at x ticks, with linear interpolation between knots.
# knot is the knot spacing in ticks.
# W_0 = 0 and W_{j+1} = W_j + mu + sd z_j.
# mu and sd are the mean and standard
# deviation of one increment, in raw-value units.
# z_j is a standard normal draw at counter (j, rng_elem, slot).
# cache[cache_off:cache_off+3] holds the last (j, W_j, W_{j+1}).
# it saves work without changing the result for a different evaluation order.
@njit(cache=True, inline="always")
def _random_walk_value(x, knot, sd, mu, key, rng_elem, slot, cache, cache_off):
    if not (x > 0.0):
        return 0.0
    u = x / knot
    jf = math.floor(u)
    f = u - jf                                               # fraction of the way from knot j to knot j+1
    j = np.int64(jf)
    cached_j = cache[cache_off]
    if cached_j >= 0.0 and np.int64(cached_j) <= j:          # continue from the cached knot
        k0 = np.int64(cached_j)
        v0 = cache[cache_off + 1]
        v1 = cache[cache_off + 2]
    else:                                                    # start again from W_0 = 0
        k0 = np.int64(0)
        v0 = 0.0
        v1 = mu + sd * rng.helper_normal_draw(key, rng_elem, np.int64(0), slot)
    while k0 < j:
        k0 += 1
        v0 = v1
        v1 = v0 + mu + sd * rng.helper_normal_draw(key, rng_elem, k0, slot)
    cache[cache_off] = float(k0)
    cache[cache_off + 1] = v0
    cache[cache_off + 2] = v1
    return v0 + f * (v1 - v0)


# draw the level for interval j = floor(x / interval), then clip it to [lo, hi].
# interval is in ticks.
# j is 0 for x < 0 or an infinite interval.
# DIST_UNIFORM uses [a, b].
# DIST_NORMAL uses mean a and standard deviation b.
# DIST_CHOICE selects one of tab[tab_off:tab_off+n] with equal probability.
# cache[cache_off:cache_off+2] holds (j, level).
# it avoids a repeated Philox draw within the same interval.
@njit(cache=True, inline="always")
def _random_level_value(x, interval, dist, a, b, lo, hi, key, rng_elem, slot, tab, tab_off, n, cache, cache_off):
    j = np.int64(0)
    if interval > 0.0 and interval < math.inf and x > 0.0:
        j = np.int64(math.floor(x / interval))
    if cache[cache_off] == float(j):
        return cache[cache_off + 1]
    if dist == DIST_NORMAL:
        v = a + b * rng.helper_normal_draw(key, rng_elem, j, slot)
    elif dist == DIST_CHOICE:
        u = rng.helper_uniform_draw(key, rng_elem, j, slot)
        i = np.int64(math.floor(u * n))
        if i > n - 1:
            i = n - 1
        v = tab[tab_off + i]
    else:
        u = rng.helper_uniform_draw(key, rng_elem, j, slot)
        v = a + (b - a) * u
    if v < lo:
        v = lo
    if v > hi:
        v = hi
    cache[cache_off] = float(j)
    cache[cache_off + 1] = v
    return v


# evaluate a generator at local time x in ticks, before map, amp and offset.
# p0..p4 are the kind-specific CF_P0..CF_P4 values.
# e_rel selects a table row relative to the component's first element.
# rng_elem selects the element in the random counter, or 0 for a common draw.
# const returns 1.
# pwl interpolates between table knots and holds its ends.
# trapezoid rises from 0 to 1, holds, falls to 0 and stays low for the rest of the period.
# zero rise and fall times give a square wave.
# zero high time and equal rise and fall times give a symmetric triangle.
# rect_sine returns |sin(pi x / P)|.
# sine returns sin(2 pi x / P), where P is the period in ticks.
# smooth_step is a raised cosine from 0 to 1 over p0 ticks.
# random_walk is linear between knots.
# random_levels holds each draw for one interval.
# sampled uses zero-order hold or linear interpolation on a uniform grid.
# pwl and sampled can repeat.
@njit(cache=True, inline="always")
def _raw_value(kind, x, period, p0, p1, p2, p3, p4, flags, dist, tab, tab_off, tab_len, e_rel, key, rng_elem, slot,
               cache, cache_off):
    if kind == K_CONST:
        return 1.0
    if kind == K_TRAPEZOID or kind == K_WAVELENGTH_SWEEP:
        xm = _mod_positive(x, period)
        if xm < p0:
            fraction = xm / p0
        else:
            xm -= p0
            if xm < p1:
                fraction = 1.0
            else:
                xm -= p1
                fraction = 1.0 - xm / p2 if xm < p2 else 0.0
        # The published optical scan is linear in wavelength. Convert the instantaneous wavelength at each evaluation.
        if kind == K_WAVELENGTH_SWEEP:
            return physics_frequency_shift_hz(p3, fraction * p4)
        return fraction
    if kind == K_RECT_SINE:
        return abs(math.sin(math.pi * (_mod_positive(x, period) / period)))
    if kind == K_SINE:
        return math.sin(2.0 * math.pi * (_mod_positive(x, period) / period))
    if kind == K_SMOOTH_STEP:                                # p0 duration (ticks)
        if x <= 0.0:
            return 0.0
        if x >= p0:
            return 1.0
        return 0.5 * (1.0 - math.cos(math.pi * x / p0))
    if kind == K_PWL:
        # table layout - n times (ticks), then n values (or n values per element when FL_PER_ELEMENT is set)
        n = tab_len
        val_off = tab_off + n + (e_rel * n if (flags & FL_PER_ELEMENT) != 0 else 0)
        x_tab = _mod_positive(x, period) if (flags & FL_PERIODIC) != 0 else x
        i = _pwl_segment(tab, tab_off, n, x_tab)
        if i < 0:
            return tab[val_off]
        if i >= n - 1:
            return tab[val_off + n - 1]
        ta = tab[tab_off + i]
        tb = tab[tab_off + i + 1]
        # A bias sample can be followed by an absent command. At the knot its own value is exact even when the next value is NaN.
        if x_tab == ta:
            return tab[val_off + i]
        fr = (x_tab - ta) / (tb - ta)
        return tab[val_off + i] + fr * (tab[val_off + i + 1] - tab[val_off + i])
    if kind == K_SAMPLED:                                    # p0 sample interval (ticks)
        n = tab_len
        base = tab_off + (e_rel * n if (flags & FL_PER_ELEMENT) != 0 else 0)
        u = x / p0                                           # position, in samples
        if (flags & FL_PERIODIC) != 0:
            u = _mod_positive(u, float(n))
            i0 = np.int64(math.floor(u))
            if i0 > n - 1:
                i0 = n - 1
            fr = u - i0
            i1 = i0 + 1
            if i1 >= n:
                i1 = 0
        else:
            if u <= 0.0:
                return tab[base]
            if u >= n - 1:
                return tab[base + n - 1]
            i0 = np.int64(math.floor(u))
            fr = u - i0
            i1 = i0 + 1
        if (flags & FL_LINEAR) != 0 and fr != 0.0:
            return tab[base + i0] + fr * (tab[base + i1] - tab[base + i0])
        return tab[base + i0]
    if kind == K_RANDOM_WALK:                                # p0 knot (ticks), p1 sd per knot, p2 drift per knot
        return _random_walk_value(x, p0, p1, p2, key, rng_elem, slot, cache, cache_off)
    if kind == K_RANDOM_LEVELS:                              # p0 interval (ticks), p1 a, p2 b, p3 lo, p4 hi
        return _random_level_value(x, p0, dist, p1, p2, p3, p4, key, rng_elem, slot, tab, tab_off, tab_len, cache,
                                   cache_off)
    return 0.0


# add offset + amp * map(raw(x)) to element e at plant tick t, in signal units.
# x = t_axis - t0 + phase, in ticks.
# slow components use t_axis = t * compression.
# other components use t_axis = t.
# outside [t0, t1), add 0 unless a hold flag applies.
# a burst envelope can also set the contribution to 0.
@njit(cache=True, inline="always")
def _component_value(c, t, compression, e, comp_i64, comp_f64_b, tab_b, keys_b, cache_b):
    flags = comp_i64[c, CI_FLAGS]
    t_axis = t * compression if (flags & FL_SLOW) != 0 else t     # the component's own time axis, ticks
    t0 = comp_f64_b[c, CF_T0]
    t1 = comp_f64_b[c, CF_T1]
    if t_axis < t0:
        if (flags & FL_HOLD_BEFORE) == 0:
            return 0.0
        t_axis = t0
    elif t_axis >= t1:
        if (flags & FL_HOLD_AFTER) == 0:
            return 0.0
        t_axis = t1 - (1e-9 + 1e-15 * abs(t1))                   # left limit at the window end
    on = comp_f64_b[c, CF_BURST_ON]
    if on > 0.0:                                                  # burst envelope - on for `on`, off for CF_BURST_OFF
        burst_pos = _mod_positive(t_axis - t0 - comp_f64_b[c, CF_BURST_PHASE], on + comp_f64_b[c, CF_BURST_OFF])
        if burst_pos >= on:
            return 0.0
    x = t_axis - t0 + comp_f64_b[c, CF_PHASE]
    kind = comp_i64[c, CI_KIND]
    e_lo = comp_i64[c, CI_E_LO]
    common = (flags & FL_COMMON) != 0
    rng_elem = np.int64(0) if common else np.int64(e)             # element index in the RNG counter
    cache_off = comp_i64[c, CI_CACHE_OFF]
    if kind == K_RANDOM_WALK and not common:                      # one cache entry per element
        cache_off += 3 * (e - e_lo)
    elif kind == K_RANDOM_LEVELS and not common:
        cache_off += 2 * (e - e_lo)
    raw = _raw_value(kind, x, comp_f64_b[c, CF_PERIOD], comp_f64_b[c, CF_P0], comp_f64_b[c, CF_P1],
                     comp_f64_b[c, CF_P2], comp_f64_b[c, CF_P3], comp_f64_b[c, CF_P4], flags, comp_i64[c, CI_DIST],
                     tab_b, comp_i64[c, CI_TAB_OFF], comp_i64[c, CI_TAB_LEN], e - e_lo, keys_b[c], rng_elem,
                     comp_i64[c, CI_SLOT], cache_b, cache_off)
    if comp_i64[c, CI_MAP] == MAP_BERNOULLI_TD:
        raw = 2.0 * raw * (1.0 - raw)
    return comp_f64_b[c, CF_OFFSET] + comp_f64_b[c, CF_AMP] * raw


# True when a component has a different value on each element (a per-element table, or random draws per element).
# Otherwise one value serves all the elements it covers.
@njit(cache=True, inline="always")
def _is_per_element(kind, flags):
    if (flags & FL_PER_ELEMENT) != 0:
        return True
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
def scen_eval_signal_b(sig, tick, compression, sig_i64, sig_f64, elem_default, comp_i64, comp_f64_b, tab_b, keys_b,
                       cache_b, out):
    t = float(tick)
    off = sig_i64[sig, SI_OFF]
    w = sig_i64[sig, SI_WIDTH]
    for e in range(w):                                            # start from the defaults
        out[off + e] = elem_default[off + e]
    c0 = sig_i64[sig, SI_C0]
    for c in range(c0, c0 + sig_i64[sig, SI_NC]):                 # add every component of the signal
        e_lo = comp_i64[c, CI_E_LO]
        e_hi = comp_i64[c, CI_E_HI]
        if _is_per_element(comp_i64[c, CI_KIND], comp_i64[c, CI_FLAGS]):
            for e in range(e_lo, e_hi):
                out[off + e] += _component_value(c, t, compression, e, comp_i64, comp_f64_b, tab_b, keys_b, cache_b)
        else:
            v = _component_value(c, t, compression, e_lo, comp_i64, comp_f64_b, tab_b, keys_b, cache_b)
            for e in range(e_lo, e_hi):
                out[off + e] += v
    lo = sig_f64[sig, SF_LO]
    hi = sig_f64[sig, SF_HI]
    for e in range(w):                                            # clip to the signal's limits
        v = out[off + e]
        if v < lo:
            out[off + e] = lo
        elif v > hi:
            out[off + e] = hi


# copy elem_default into out at reset, once per batch row.
@njit(cache=True, inline="always")
def scen_init_b(elem_default, out):
    for i in range(out.shape[0]):
        out[i] = elem_default[i]


# evaluate the signals with components for one batch row at plant tick `tick`.
# signals without components keep the defaults written by scen_init_b.
# arguments match scen_eval_signal_b without sig.
# call this function inside the engine loop over batch rows.
@njit(cache=True)
def scen_eval_b(tick, compression, sig_i64, sig_f64, elem_default, comp_i64, comp_f64_b, tab_b, keys_b, cache_b,
                out):
    for s in range(sig_i64.shape[0]):
        if sig_i64[s, SI_NC] > 0:
            scen_eval_signal_b(s, tick, compression, sig_i64, sig_f64, elem_default, comp_i64, comp_f64_b, tab_b,
                               keys_b, cache_b, out)


# evaluate all batch rows in a serial loop and write out (B, V).
# comp_f64 has shape (Bs, C, NCF) and tab_f64 has shape (Bs, NT), with Bs in {1, B}.
# keys is (B, C) uint64 and cache is (B, NK).
# each batch row starts from elem_default.
@njit(cache=True)
def scen_eval(tick, compression, sig_i64, sig_f64, elem_default, comp_i64, comp_f64, tab_f64, keys, cache, out):
    bs = comp_f64.shape[0]
    for b in range(out.shape[0]):
        bb = b if bs > 1 else 0
        scen_init_b(elem_default, out[b])
        scen_eval_b(tick, compression, sig_i64, sig_f64, elem_default, comp_i64, comp_f64[bb], tab_f64[bb], keys[b],
                    cache[b], out[b])


# evaluate every signal at each tick of `ticks` (T,) - out (T, B, V).
@njit(cache=True)
def scen_render(ticks, compression, sig_i64, sig_f64, elem_default, comp_i64, comp_f64, tab_f64, keys, cache, out):
    for i in range(ticks.shape[0]):
        scen_eval(ticks[i], compression, sig_i64, sig_f64, elem_default, comp_i64, comp_f64, tab_f64, keys, cache,
                  out[i])


# kernels - where a signal stops being linear

# Distance in local time x (ticks) to the next point where the raw generator stops being linear (inf - never).
# Curved kinds return at most `hsmooth` (CF_HSMOOTH) while they are on their curved part.
@njit(cache=True, inline="always")
def _raw_next_break(kind, x, period, p0, p1, p2, flags, tab, tab_off, tab_len, hsmooth):
    inf = math.inf
    if kind == K_CONST:
        return inf
    if kind == K_TRAPEZOID or kind == K_WAVELENGTH_SWEEP:   # corners at p0, p0 + p1, p0 + p1 + p2 and the period end
        xm = _mod_positive(x, period)
        best = period - xm
        for pos in (p0, p0 + p1, p0 + p1 + p2):
            if pos > xm and pos - xm < best:
                best = pos - xm
        return best
    if kind == K_RECT_SINE:                                  # curved, with a cusp at every period end
        return min(hsmooth, period - _mod_positive(x, period))
    if kind == K_SINE:
        return hsmooth
    if kind == K_SMOOTH_STEP:                                # flat before 0, curved on [0, p0], flat after
        if x < 0.0:
            return -x
        if x < p0:
            return min(hsmooth, p0 - x)
        return inf
    if kind == K_PWL:                                        # the next table time (and the period end if periodic)
        n = tab_len
        if (flags & FL_PERIODIC) != 0:
            xm = _mod_positive(x, period)
            i = _pwl_segment(tab, tab_off, n, xm)
            if i + 1 <= n - 1 and tab[tab_off + i + 1] > xm:
                return min(tab[tab_off + i + 1] - xm, period - xm)
            return period - xm
        i = _pwl_segment(tab, tab_off, n, x)
        if i >= n - 1:
            return inf
        return tab[tab_off + i + 1] - x
    if kind == K_RANDOM_WALK or kind == K_RANDOM_LEVELS or kind == K_SAMPLED:
        d = p0                                               # knot, interval or sample spacing (ticks)
        if not (d > 0.0 and d < inf):
            return inf
        periodic_sampled = kind == K_SAMPLED and (flags & FL_PERIODIC) != 0
        if kind == K_SAMPLED and not periodic_sampled and x >= (tab_len - 1) * d:
            return inf
        if x < 0.0 and not periodic_sampled:
            # constant before x = 0 (walk at 0, first sample held) or first level up to x = d
            return d - x if kind == K_RANDOM_LEVELS else -x
        # knots at every multiple of d (a periodic table also has them at negative x, e.g. a negative phase)
        return (math.floor(x / d) + 1.0) * d - x
    return inf


# Plant tick (float) of component c's next linearity break after tick t (inf - none).
@njit(cache=True, inline="always")
def _component_next_break(c, t, compression, comp_i64, comp_f64_b, tab_b):
    flags = comp_i64[c, CI_FLAGS]
    axis_scale = compression if (flags & FL_SLOW) != 0 else 1.0   # ticks of the component's axis per plant tick
    t_axis = t * axis_scale
    t0 = comp_f64_b[c, CF_T0]
    t1 = comp_f64_b[c, CF_T1]
    if t_axis < t0:
        return t0 / axis_scale
    if t_axis >= t1:
        return math.inf
    best = t1
    on = comp_f64_b[c, CF_BURST_ON]
    if on > 0.0:                                                  # the next switch of the burst envelope
        per = on + comp_f64_b[c, CF_BURST_OFF]
        burst_pos = _mod_positive(t_axis - t0 - comp_f64_b[c, CF_BURST_PHASE], per)
        nxt = on - burst_pos if burst_pos < on else per - burst_pos
        best = min(best, t_axis + nxt)
    x = t_axis - t0 + comp_f64_b[c, CF_PHASE]
    dx = _raw_next_break(comp_i64[c, CI_KIND], x, comp_f64_b[c, CF_PERIOD], comp_f64_b[c, CF_P0],
                         comp_f64_b[c, CF_P1], comp_f64_b[c, CF_P2], flags, tab_b, comp_i64[c, CI_TAB_OFF],
                         comp_i64[c, CI_TAB_LEN], comp_f64_b[c, CF_HSMOOTH])
    h_smooth = comp_f64_b[c, CF_HSMOOTH]    # curved components (smooth kinds, mapped ramps) break every h_smooth ticks
    if h_smooth < dx:
        dx = h_smooth
    best = min(best, t_axis + dx)
    return best / axis_scale


# return the last tick kb > tick over which signal `sig` stays linear at the sampled ticks.
# first-order hold is exact over [tick, kb] for linear components.
# an edge at tick m, or between m-1 and m, gives
# kb = m - 1.
# a point within 1e-6 tick plus 1e-14 relative above a tick counts as on that tick to allow float
# rounding.
# return at least tick + 1.
# return NO_BREAK (2**62) when no break is ahead.
# curved components break at CF_HSMOOTH intervals.
# their summed error from a straight line stays within foh_tol.
# when SI_CLIP is set, the sum can meet a clip limit between waveform edges.
# return tick + 1 because the edge locations alone cannot locate that change of slope.
@njit(cache=True)
def scen_next_break_b(sig, tick, compression, sig_i64, comp_i64, comp_f64_b, tab_b):
    if sig_i64[sig, SI_CLIP] != 0:
        return tick + 1
    t = float(tick)
    t_next = math.inf
    c0 = sig_i64[sig, SI_C0]
    for c in range(c0, c0 + sig_i64[sig, SI_NC]):
        t_comp = _component_next_break(c, t, compression, comp_i64, comp_f64_b, tab_b)
        if t_comp < t_next:
            t_next = t_comp
    if not (t_next < 4.0e18):                                     # no break inside the int64 tick range
        return np.int64(NO_BREAK)
    kb = np.int64(math.ceil(t_next - (1e-6 + 1e-14 * t_next))) - 1
    if kb < tick + 1:
        kb = tick + 1
    return kb
