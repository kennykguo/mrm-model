"""Dither tone plans: the source's collision rule and a search for N-ring plans (spec Phase 3).

The source's B3 lock-in integrates over 4 ms, so frequencies live on a 250 Hz bin grid. The rule, from
``thermal_control/params.py`` (ControllerParams.tone_freqs): each ring demodulates its tone f_i and its 2nd
harmonic 2 f_i, and both must be at least ``min_sep`` bins from

- every other ring's tone and 2nd harmonic,
- every 2nd-order intermodulation product f_j +/- f_k (j != k),
- the control-update ripple (multiples of 10 kHz),

and every tone must be at least ``min_dc`` bins above DC (the Hann window's leakage of slow drifts). The source's
4-ring plan (2.0, 3.0, 3.5, 4.5 kHz) passes, and :func:`solver_collision_free_tone_plan` finds exactly it for 4
rings; the withdrawn rev 1 grid did not pass.
"""
from __future__ import annotations

from itertools import combinations

BIN_HZ = 250.0              # 1 / lockin_window (4 ms)
RIPPLE_HZ = 10e3            # control update rate (100 us)

#: solver_collision_free_tone_plan(8): the 8-ring plan used on LIGHTMATTER_2026 (26 s to find, so it is stored). Its top tone
#: (13.5 kHz) is 3x the source's 4.5 kHz, so the same dither amplitude needs 3x the heater slew (R19 limit; Phase 3
#: measures it)
EIGHT_RING_BINS = (16, 24, 28, 34, 36, 42, 46, 54)


# list every spectral line the tones put on a monitor - tones, 2nd harmonics, sums and differences.
def _helper_spectral_lines(
    bins: tuple[int, ...],  # bins = k_i (bins) - tone of each ring in 250 Hz bins - type tuple of int, length N
) -> list[tuple[int, str]]:  # return = lines (bins) - (bin, label) of each tone, 2nd harmonic and 2nd-order product - type list of (int, str)
    # each ring contributes its tone f_i and its 2nd harmonic 2 f_i.
    out = [(b, f"f{i}") for i, b in enumerate(bins)] + [(2 * b, f"2f{i}") for i, b in enumerate(bins)]
    # visit each pair of distinct rings once.
    for (i, a), (j, b) in combinations(enumerate(bins), 2):
        # the pair adds the 2nd-order intermodulation products f_i + f_j and |f_i - f_j|.
        out += [(a + b, f"f{i}+f{j}"), (abs(a - b), f"|f{i}-f{j}|")]
    return out


# list the rule violations of a plan given in 250 Hz bins - an empty list means collision-free.
def validation_tone_plan_collisions(
    bins: tuple[int, ...],  # bins = k_i (bins) - tone of each ring in 250 Hz bins - type tuple of int, length N
    *,
    min_sep: int = 2,  # min_sep = s (bins) - least separation of a demodulated line from any other line - type int
    min_dc: int = 8,  # min_dc = k_dc (bins) - least tone bin, keeping tones clear of DC drift leakage - type int
    max_bin: int = 400,  # max_bin = k_max (bins) - highest bin at which ripple harmonics are listed - type int
) -> list[str]:  # return = violations (1) - one message per rule violation, empty when collision-free - type list of str
    # a tone too close to DC sits in the Hann window's leakage of slow drifts.
    bad = [f"f{i} = {b} bins is closer than {min_dc} bins to DC" for i, b in enumerate(bins) if b < min_dc]
    # the 10 kHz control-update ripple and its harmonics, in bins, up to one ripple period past max_bin.
    ripple = [k * int(RIPPLE_HZ / BIN_HZ) for k in range(1, max_bin // int(RIPPLE_HZ / BIN_HZ) + 2)]
    lines = _helper_spectral_lines(bins)
    # each ring demodulates its own tone and 2nd harmonic, so both must clear every other line.
    for i, b in enumerate(bins):
        own = {f"f{i}", f"2f{i}"}
        # check the tone f_i and the 2nd harmonic 2 f_i in turn.
        for name, x in ((f"f{i}", b), (f"2f{i}", 2 * b)):
            # compare against every line the plan produces.
            for y, label in lines:
                # a ring's own tone and harmonic are its signal, not interference.
                if label not in own and abs(x - y) < min_sep:
                    bad.append(f"{name} = {x} bins is within {min_sep} bins of {label} = {y}")
            # compare against every ripple harmonic.
            for r in ripple:
                # a demodulated line within min_sep of a ripple harmonic picks up the update ripple.
                if abs(x - r) < min_sep:
                    # report the ripple harmonic in kHz - r bins times 250 Hz per bin.
                    bad.append(f"{name} = {x} bins is within {min_sep} bins of the {r * BIN_HZ / 1e3:g} kHz ripple")
    return bad


# find the collision-free n-tone plan (in bins) with the lowest highest tone, then lexicographically smallest.
# lower tones are better - the source's R19 slew limit caps dither amplitude x frequency.
# depth-first search over increasing bins with pruning - raises ValueError if no plan fits below hi.
def solver_collision_free_tone_plan(
    n: int,  # n = N (1) - number of rings, one tone each - type int
    *,
    lo: int = 8,  # lo = k_lo (bins) - lowest tone bin tried - type int
    hi: int = 120,  # hi = k_hi (bins) - highest tone bin tried - type int
    min_sep: int = 2,  # min_sep = s (bins) - least separation of a demodulated line from any other line - type int
    min_dc: int = 8,  # min_dc = k_dc (bins) - least tone bin, keeping tones clear of DC drift leakage - type int
) -> tuple[int, ...]:  # return = bins (bins) - increasing tone bins of the plan - type tuple of int, length N
    # raise the top tone one bin at a time, so the first plan found has the lowest top tone.
    for top in range(lo + n - 1, hi + 1):
        found = _solver_extend_tone_plan((), n, lo, top, min_sep, min_dc)
        # the depth-first search visits plans in lexicographic order, so the first one found is the smallest.
        if found is not None:
            return found
    raise ValueError(f"no collision-free {n}-tone plan with tones in bins {lo}..{hi}")


# extend a collision-free partial plan, depth first, to n tones that end exactly at bin top.
def _solver_extend_tone_plan(
    plan: tuple[int, ...],  # plan = k_i (bins) - increasing collision-free tone bins chosen so far - type tuple of int, length at most N
    n: int,  # n = N (1) - number of tones in a complete plan - type int
    lo: int,  # lo = k_lo (bins) - lowest tone bin tried - type int
    top: int,  # top = k_top (bins) - bin the highest tone must occupy - type int
    min_sep: int,  # min_sep = s (bins) - least separation of a demodulated line from any other line - type int
    min_dc: int,  # min_dc = k_dc (bins) - least tone bin, keeping tones clear of DC drift leakage - type int
) -> tuple[int, ...] | None:  # return = bins (bins) - complete plan ending at top, or None when no extension exists - type tuple of int or None
    # a complete plan counts only if its top tone is exactly top - lower tops were searched before.
    if len(plan) == n:
        # this choice keeps the plan only when it ends at the requested top bin.
        return plan if plan[-1] == top else None
    # tones increase, so the next tone starts one bin above the last chosen one.
    start = plan[-1] + 1 if plan else lo
    # try each candidate bin in increasing order for lexicographic order.
    for b in range(start, top + 1):
        # append the candidate bin to the partial plan.
        cand = plan + (b,)
        # adding tones only adds lines, so a colliding prefix cannot be completed and is pruned.
        if not validation_tone_plan_collisions(cand, min_sep=min_sep, min_dc=min_dc, max_bin=4 * top):
            found = _solver_extend_tone_plan(cand, n, lo, top, min_sep, min_dc)
            # the first completion is the lexicographically smallest one, so stop there.
            if found is not None:
                return found
    return None


# convert tone bins to frequencies.
def helper_bins_to_hz(
    bins: tuple[int, ...],  # bins = k_i (bins) - tone of each ring in 250 Hz bins - type tuple of int, length N
) -> tuple[float, ...]:  # return = tones (Hz) - tone frequency of each ring - type tuple of float, length N
    # f_i = k_i * 250 Hz.
    return tuple(b * BIN_HZ for b in bins)


# --- sampled dither shapes (square, three-level, triangle, qsine; source ae9556b) ------------------------------
#: the source's tones for sampled shapes (params.SQUARE_TONES): out_rate / N with N even, so every half period is a
#: whole number of 10 us output samples. :func:`validation_sampled_tone_plan_collisions` with every ring in reach
#: finds exactly these.
SAMPLED_N = (26, 22, 16, 14)
OUT_RATE_HZ = 100e3
SAMPLED_HARMONICS = (1, 3, 5, 7, 9)     # the harmonics B1/B4 model for a sampled shape
SAMPLED_SEP_HZ = 500.0                  # source rule: >= 500 Hz between every demodulated line and every other line


# list the rule violations of a per-ring plan of sampled tones - an empty list means collision-free.
# the source's rule (params.SQUARE_TONES), applied per monitor - ring i demodulates f_i and 2 f_i.
# both must be sep_hz from every line that reaches ring i's detuning.
# those lines are harmonics 1..9 and 2nd harmonics of the tones of rings within reach (thermal crosstalk).
# they also include sums and differences of those tones, the own tone's higher harmonics and the 10 kHz ripple.
# with reach >= n - 1 this is the source's global rule.
# rings further apart than reach may share a tone - their crosstalk is outside the core's model.
def validation_sampled_tone_plan_collisions(
    periods: tuple[int, ...],  # periods = P_i (samples) - output samples per tone period of each ring - type tuple of int, length N
    *,
    reach: int,  # reach = r (rings) - ring distance within which thermal crosstalk carries a tone - type int
    sep_hz: float = SAMPLED_SEP_HZ,  # sep_hz = s (Hz) - least separation of a demodulated line from any other line - type float
    harmonics: tuple[int, ...] = SAMPLED_HARMONICS,  # harmonics = h (1) - harmonic orders a sampled shape carries - type tuple of int
) -> list[str]:  # return = violations (1) - one message per rule violation, empty when collision-free - type list of str
    # f is the tone of each ring - f_i = out_rate / P_i.
    f = [OUT_RATE_HZ / p for p in periods]
    bad = []
    # apply the rule at each ring's monitor in turn.
    for i in range(len(f)):
        # rings within reach of ring i, itself included, are those |i - j| <= reach.
        near = [j for j in range(len(f)) if abs(i - j) <= reach]
        # the own tone's harmonics above the 2nd interfere with the demodulated f_i and 2 f_i.
        lines = [(k * f[i], f"{k}f{i}") for k in harmonics if k > 2]
        # each neighbour in reach adds its tone harmonics and its 2nd harmonic.
        for j in (j for j in near if j != i):
            # neighbour j contributes k f_j for each modelled harmonic k and its 2nd harmonic 2 f_j.
            lines += [(k * f[j], f"{k}f{j}") for k in harmonics] + [(2 * f[j], f"2f{j}")]
        # visit each pair of rings in reach once.
        for a, b in combinations(near, 2):
            # the pair adds its sum and difference frequencies f_a + f_b and |f_a - f_b|.
            lines += [(f[a] + f[b], f"f{a}+f{b}"), (abs(f[a] - f[b]), f"|f{a}-f{b}|")]
        # the 10 kHz update ripple and its harmonics up to 120 kHz.
        lines += [(m * RIPPLE_HZ, f"{m * 10} kHz ripple") for m in range(1, 13)]
        # check the tone f_i and the 2nd harmonic 2 f_i against every line.
        for name, x in ((f"f{i}", f[i]), (f"2f{i}", 2 * f[i])):
            # a line closer than sep_hz to the demodulated frequency leaks into the lock-in.
            bad += [f"ring {i}: {name} = {x:.0f} Hz is within {sep_hz:g} Hz of {lab} = {y:.0f} Hz"
                    for y, lab in lines if abs(x - y) < sep_hz]
    return bad


# tones (Hz) for a sampled dither on n rings - the source's four tones, repeated every four rings.
# every even-N tone set for 8 distinct tones within reach 3 collides (no plan exists).
# four tones tiled pass with reach 3, the length of the LIGHTMATTER_2026 coupling prior - rings i and i + 4 share a tone.
# on LIGHTMATTER_2026 the crosstalk four rings away is 1.5 % at DC and its ms-scale pole leaves about 1e-4 of the own response.
# the plan tops out at 7.1 kHz against 13.5 kHz for the sine plan, which halves the slew a dither amplitude needs.
def assembly_sampled_tone_plan(
    n: int,  # n = N (1) - number of rings - type int
) -> tuple[float, ...]:  # return = tones (Hz) - sampled tone frequency of each ring - type tuple of float, length N
    # ring i takes the (i mod 4)-th source period, so the four tones repeat every four rings.
    periods = tuple(SAMPLED_N[i % len(SAMPLED_N)] for i in range(n))
    # check the tiled plan against every ring within the coupling prior, or every ring for small banks.
    reach = min(n - 1, len(SAMPLED_N) - 1)
    bad = validation_sampled_tone_plan_collisions(periods, reach=reach)
    # a colliding plan would let a neighbour's tone bias the lock-in, so refuse it.
    if bad:
        raise ValueError(f"sampled tone plan for {n} rings collides: {bad[:3]}")
    # f_i = out_rate / P_i.
    return tuple(OUT_RATE_HZ / p for p in periods)
