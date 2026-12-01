# Build reusable lag and source tables for heater power and thermal crosstalk.
from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from numba import njit

from mrm.plant.thermal import LAG_EXOGENOUS, LAG_OPT_CROSS_RING, LAG_OPT_SELF
from mrm.sim.tick.layout import (
    _COEF_A,
    _COEF_C0,
    _COEF_C1,
    _COEF_STRIDE,
    _COEF_W,
    _PAIR_LAG,
    _PAIR_SRC,
    _PAIR_STRIDE,
    _TRIPLE_LAG,
    _TRIPLE_OBS,
    _TRIPLE_RING,
    _TRIPLE_STRIDE,
    _UU_END,
    _UU_START,
    _UU_STRIDE,
    _as_unsigned_array_index,
)


# thermal lag-pass tables
# each first-order thermal lag m connects heat source lag_src[m] to observer lag_obs[m].
# its state x[m] is a temperature rise (K).
# each observer adds its lag states to the base temperature.
# over a step of length h -
# x[m] = a[m] x[m] + src_scale[s] (c0[m] u0[s] + c1[m] u1[s])
# u0 and u1 are source powers at the step's start and end (W).
# build lag-kind lists and own-heater ranges once per block.
# build w = src_scale (c0 + c1), observer gains and heater-split gains once per block and substep length.
# these tables replace the per-lag tests in selfheat.solver_coupled_temperatures_for_world and thermal.physics_separate_known_heat_and_source_gain_for_observer.
# keep the same arithmetic and each observer's summation order for bit-identical results.
# build one block's lag-index lists and contiguous heater ranges.
# return (idx_exo, idx_cross, idx_ax, unit, hs_lo, hs_hi).
# the lists select LAG_EXOGENOUS, LAG_OPT_CROSS_RING and all remaining kinds.
# the last group gets only a x in the first pass.
# unit is True when every src_scale is exactly 1.0, so the multiplication can be skipped. [hs_lo[n], hs_hi[n]) selects the own-heater lags in heater observer n.
# hs_lo[n] = -1 means the own-heater lags are absent or are not contiguous.
# axes - M = thermal lags, O = temperature observers, S = heat sources, N = physical rings.
@njit(cache=True)
def _assembly_lag_lists(
    lag_src: NDArray[np.int64],  # lag_src = s_m (1) - source index that supplies heat to each lag - type int64 ndarray, shape (M,)
    lag_kind: NDArray[np.int64],  # lag_kind = kind (1) - lag class distinguishing prescribed heat, cross-ring optical heat and local optical feedback - type int64 ndarray, shape (M,)
    obs_ptr: NDArray[np.int64],  # obs_ptr = limits (1) - start of each observer’s contiguous lag range followed by the final exclusive end - type int64 ndarray, shape (O+1,)
    heater_obs: NDArray[np.int64],  # heater_obs = o_h (1) - observer measuring each ring’s heater resistor temperature - type int64 ndarray, shape (N,)
    heater_src: NDArray[np.int64],  # heater_src = s_h (1) - source index for power dissipated by each ring’s heater - type int64 ndarray, shape (N,)
    src_scale: NDArray[np.float64],  # src_scale = scale (1) - multiplier on each source’s thermal response - type float64 ndarray, shape (S,)
) -> tuple[
    NDArray[np.int64],  # return[0] = prescribed (1) - indices of lags driven by prescribed source powers - type int64 ndarray, variable length
    NDArray[np.int64],  # return[1] = cross (1) - indices of lags carrying absorbed optical heat from another ring - type int64 ndarray, variable length
    NDArray[np.int64],  # return[2] = remaining (1) - other lags initially advanced by decay alone - type int64 ndarray, variable length
    bool,  # return[3] = unscaled (1) - whether every source has a thermal multiplier of exactly one - type bool scalar
    NDArray[np.int64],  # return[4] = first (1) - first own-heater lag or minus one when that ring has no contiguous run - type int64 ndarray, shape (N,)
    NDArray[np.int64],  # return[5] = stop (1) - exclusive end of each ring’s own-heater lag range - type int64 ndarray, shape (N,)
]:
    m_tot = lag_kind.shape[0]
    n_exo = 0
    n_cross = 0
    # Count the members of each group before allocating its compact index list.
    for m in range(m_tot):
        # A prescribed power can be applied without solving for the ring's temperature.
        if lag_kind[m] == LAG_EXOGENOUS:
            n_exo += 1
        # Absorption in another ring enters through a cross-ring path.
        elif lag_kind[m] == LAG_OPT_CROSS_RING:
            n_cross += 1
    idx_exo = np.empty(n_exo, np.int64)
    idx_cross = np.empty(n_cross, np.int64)
    # All other paths advance by decay in the first pass. Optical feedback enters later.
    idx_ax = np.empty(m_tot - n_exo - n_cross, np.int64)
    i0 = 0
    i1 = 0
    i2 = 0
    # Scan in table order so reorganizing the indices preserves the order of additions.
    for m in range(m_tot):
        # Save the prescribed-power lag for the forced-response pass.
        if lag_kind[m] == LAG_EXOGENOUS:
            idx_exo[i0] = m
            i0 += 1
        # The cross-ring pass needs the lag that transports the absorbed heat.
        elif lag_kind[m] == LAG_OPT_CROSS_RING:
            idx_cross[i1] = m
            i1 += 1
        else:
            # The first pass retains only the initial thermal state for this group.
            idx_ax[i2] = m
            i2 += 1
    unit = True
    # One multiplier outside unity requires explicit gain scaling for that source.
    for s in range(src_scale.shape[0]):
        # Exact equality makes it safe to omit the floating-point multiplication.
        if not (src_scale[s] == 1.0):
            unit = False
    nr = heater_obs.shape[0]
    hs_lo = np.full(nr, -1, np.int64)
    hs_hi = np.full(nr, -1, np.int64)
    # Each heater's temperature observer receives its own set of thermal lags.
    for n in range(nr):
        o = heater_obs[n]
        lo = -1
        hi = -1
        # Only lags terminating at this observer contribute to its temperature.
        for m in range(obs_ptr[o], obs_ptr[o + 1]):
            # The source index identifies which of those lags carry this heater's own power.
            if lag_src[m] == heater_src[n]:
                # The first match gives the lower bound even when more own-source lags follow.
                if lo < 0:
                    lo = m
                # Save an exclusive upper bound so the last own-source lag is included.
                hi = m + 1
        ok = lo >= 0
        # Check the interior for interleaved sources before replacing individual source tests with one range.
        for m in range(max(lo, 0), max(hi, 0)):
            # A different source inside the interval rules out a contiguous own-heater range.
            if lag_src[m] != heater_src[n]:
                ok = False
        # Keep the minus-one marker whenever the optimized range would exclude or misclassify heat.
        if ok:
            hs_lo[n] = lo
            hs_hi[n] = hi
    return (
        idx_exo,
        idx_cross,
        idx_ax,
        unit,
        hs_lo,
        hs_hi,
    )


# write lag, observer and heater-split gains (K/W) for one substep length.
# w[m] = src_scale[s] (c0[m] + c1[m]).
# gobs[o] sums w over observer o's LAG_OPT_SELF lags.
# gsplit[n] sums w over heater_src[n]'s lags in heater observer n.
# preserve the lag order and expressions from selfheat.solver_coupled_temperatures_for_world and thermal.physics_separate_known_heat_and_source_gain_for_observer.
# axes - M = thermal lags, O = temperature observers, S = heat sources, N = physical rings.
@njit(cache=True, _nrt=False)
def _physics_thermal_gains(
    c0: NDArray[np.float64],  # c0 = c_start (K/W) - lag gain multiplying source power at the start of a linearly varying step - type float64 ndarray, shape (M,)
    c1: NDArray[np.float64],  # c1 = c_end (K/W) - lag gain multiplying source power at the end of a linearly varying step - type float64 ndarray, shape (M,)
    lag_src: NDArray[np.int64],  # lag_src = s_m (1) - source index that supplies heat to each lag - type int64 ndarray, shape (M,)
    lag_kind: NDArray[np.int64],  # lag_kind = kind (1) - lag class distinguishing prescribed heat, cross-ring optical heat and local optical feedback - type int64 ndarray, shape (M,)
    obs_ptr: NDArray[np.int64],  # obs_ptr = limits (1) - start of each observer’s contiguous lag range followed by the final exclusive end - type int64 ndarray, shape (O+1,)
    heater_obs: NDArray[np.int64],  # heater_obs = o_h (1) - observer measuring each ring’s heater resistor temperature - type int64 ndarray, shape (N,)
    heater_src: NDArray[np.int64],  # heater_src = s_h (1) - source index for power dissipated by each ring’s heater - type int64 ndarray, shape (N,)
    src_scale: NDArray[np.float64],  # src_scale = scale (1) - multiplier on each source’s thermal response - type float64 ndarray, shape (S,)
    w: NDArray[np.float64],  # w = w (K/W) - lag gain for source power held constant throughout this step, including its scale - type float64 ndarray, shape (M,)
    gobs: NDArray[np.float64],  # gobs = g_opt (K/W) - sum of same-ring optical feedback gains for each observer on this step - type float64 ndarray, shape (O,)
    gsplit: NDArray[np.float64],  # gsplit = g_heat (K/W) - heater-resistor rise per watt of that ring’s own heater power on this step - type float64 ndarray, shape (N,)
) -> None:  # return = None - write the lag, optical feedback and own-heater gains for this step - type None
    # Each thermal lag has its own time constant and therefore its own response on this step.
    for m in range(lag_kind.shape[0]):
        # Constant power appears at both endpoints. Add their gains in K/W, then apply the source multiplier.
        w[m] = src_scale[lag_src[m]] * (c0[m] + c1[m])
    # Optical feedback acts on the temperature at its receiving observer.
    for o in range(obs_ptr.shape[0] - 1):
        # g is the total same-ring optical gain for this observer in K/W, initially zero.
        g = 0.0
        # An observer's pointer range contains every lag that contributes to its temperature.
        for m in range(obs_ptr[o], obs_ptr[o + 1]):
            # Only heat from this ring's optical absorption depends on the temperature being solved here.
            if lag_kind[m] == LAG_OPT_SELF:
                # Each matching lag adds its scaled constant-power gain in K/W to the feedback loop.
                g += src_scale[lag_src[m]] * (c0[m] + c1[m])
        gobs[o] = g
    # The electrical solve also needs the gain from each ring's own heater back to its resistor.
    for n in range(heater_obs.shape[0]):
        # o is the observer index for this heater's resistance temperature.
        o = heater_obs[n]
        g = 0.0
        # Sum only the paths arriving at the selected heater resistor.
        for m in range(obs_ptr[o], obs_ptr[o + 1]):
            # A neighbor's power affects the background temperature and is independent of this heater's drive.
            if lag_src[m] == heater_src[n]:
                # Add both endpoint gains because the unknown heater power is held constant over this step.
                g += src_scale[lag_src[m]] * (c0[m] + c1[m])
        gsplit[n] = g


# return the heater observer's end temperature rise (K) without its own heater power this step.
# this is pre in thermal.physics_separate_known_heat_and_source_gain_for_observer.
# `_physics_thermal_gains` supplies the corresponding gain.
# when unit is True and own-heater lags form [lo_s, hi_s), skip their per-lag source tests.
# obs_end excludes trailing dead lags that would each add +0.0.
# keep the reference sum order.
# axes - M = thermal lags, O = temperature observers, S = heat sources.
@njit(cache=True, _nrt=False)
def _physics_heater_split(
    x: NDArray[np.float64],  # x = x (K) - temperature rise remaining in each lag at the start of this step - type float64 ndarray, shape (M,)
    a: NDArray[np.float64],  # a = a (1) - fraction of the initial lag temperature rise retained after this step - type float64 ndarray, shape (M,)
    c0: NDArray[np.float64],  # c0 = c_start (K/W) - lag gain multiplying source power at the start of a linearly varying step - type float64 ndarray, shape (M,)
    c1: NDArray[np.float64],  # c1 = c_end (K/W) - lag gain multiplying source power at the end of a linearly varying step - type float64 ndarray, shape (M,)
    lag_src: NDArray[np.int64],  # lag_src = s_m (1) - source index that supplies heat to each lag - type int64 ndarray, shape (M,)
    obs_ptr: NDArray[np.int64],  # obs_ptr = limits (1) - start of each observer’s contiguous lag range followed by the final exclusive end - type int64 ndarray, shape (O+1,)
    obs_end: NDArray[np.int64],  # obs_end = end (1) - exclusive end after omitting trailing lags that contribute zero - type int64 ndarray, shape (O,)
    obs: int,  # obs = o (1) - heater-temperature observer whose rise is needed - type int scalar
    self_src: int,  # self_src = s_h (1) - source index for this heater’s electrical dissipation - type int scalar
    lo_s: int,  # lo_s = first (1) - start of this heater’s consecutive own-source lags or minus one when unavailable - type int scalar
    hi_s: int,  # hi_s = stop (1) - exclusive end of this heater’s consecutive own-source lags - type int scalar
    unit: bool,  # unit = unscaled (1) - whether every source has a thermal multiplier of exactly one - type bool scalar
    u0: NDArray[np.float64],  # u0 = u_start (W) - source powers at the beginning of the step - type float64 ndarray, shape (S,)
    u1: NDArray[np.float64],  # u1 = u_end (W) - source powers at the end of the step - type float64 ndarray, shape (S,)
    src_scale: NDArray[np.float64],  # src_scale = scale (1) - multiplier on each source’s thermal response - type float64 ndarray, shape (S,)
) -> float:  # return = known (K) - heater-resistor rise excluding power from its own heater during this step - type float scalar
    pre = 0.0
    lo = obs_ptr[obs]
    hi = obs_end[obs]
    # Interleaved own-heater lags or nonunit gain multipliers require checking and scaling each path.
    if lo_s < 0 or not unit:
        # Visit the retained lags in their original order to reproduce the reference temperature sum.
        for m in range(lo, hi):
            # s is the source index that selects the endpoint powers and scale for this lag.
            s = lag_src[m]
            # Even the heater's own lag retains a fraction a of the rise x stored before the step.
            pre += a[m] * x[m]
            # Current-step power from this heater is the unknown the electrical balance will solve.
            if s != self_src:
                # The weighted endpoint powers give a rise in kelvin. Scale that rise by the source's gain multiplier.
                pre += src_scale[s] * (c0[m] * u0[s] + c1[m] * u1[s])
        # This sum now contains every contribution known before solving for the heater power.
        return pre
    # Before the contiguous own-heater range, every source supplies a known current-step power.
    for m in range(lo, lo_s):
        s = lag_src[m]
        # First add the surviving temperature rise from previous steps.
        pre += a[m] * x[m]
        # Unit source scaling leaves the linear interpolation weights c0 and c1 multiplying the endpoint powers.
        pre += c0[m] * u0[s] + c1[m] * u1[s]
    # These lags all carry the unknown heater power, so only their initial-state memory is known.
    for m in range(lo_s, hi_s):
        # Multiplying each stored rise by its decay factor retains its contribution from previous steps.
        pre += a[m] * x[m]
    # After the heater range, include any remaining live lags from other sources.
    for m in range(hi_s, max(hi, hi_s)):
        s = lag_src[m]
        # Add the surviving thermal memory before the new forcing to keep reference summation order.
        pre += a[m] * x[m]
        # Here both endpoints belong to another source and contribute known temperature rise in kelvin.
        pre += c0[m] * u0[s] + c1[m] * u1[s]
    return pre


# write the lag/source pairs for `_physics_heater_split_all` into hs_tab (2 N max_lags,).
# return the common lag count ln up to obs_end, or -1 when heater observers have different counts.
# at lag position j and ring n, hs_tab[2 (j N + n)] starts the pair (lag, source).
# source = -1 marks the ring's own heater.
# the lockstep loop can read the pair together.
# axes - M = thermal lags, O = temperature observers, N = physical rings.
@njit(cache=True, _nrt=False)
def _assembly_heater_split_table(
    obs_ptr: NDArray[np.int64],  # obs_ptr = limits (1) - start of each observer’s contiguous lag range followed by the final exclusive end - type int64 ndarray, shape (O+1,)
    obs_end: NDArray[np.int64],  # obs_end = end (1) - exclusive end after omitting trailing lags that contribute zero - type int64 ndarray, shape (O,)
    lag_src: NDArray[np.int64],  # lag_src = s_m (1) - source index that supplies heat to each lag - type int64 ndarray, shape (M,)
    heater_obs: NDArray[np.int64],  # heater_obs = o_h (1) - observer measuring each ring’s heater resistor temperature - type int64 ndarray, shape (N,)
    heater_src: NDArray[np.int64],  # heater_src = s_h (1) - source index for power dissipated by each ring’s heater - type int64 ndarray, shape (N,)
    hs_tab: NDArray[np.int64],  # hs_tab = pairs (1) - lag and source index pairs in lag-position then ring order, with minus one marking own heat - type int64 ndarray, length two slots per pair
) -> int:  # return = count (lags) - common number of active lags per observer or minus one when the counts differ - type int scalar
    nr = heater_obs.shape[0]
    # With at least one ring, the first heater gives a candidate common lag count. An empty bank has none.
    ln = obs_end[heater_obs[0]] - obs_ptr[heater_obs[0]] if nr > 0 else 0
    # The packed table uses one lag position across all heaters at a time.
    for n in range(nr):
        # Unequal active lengths require the per-heater summation.
        if obs_end[heater_obs[n]] - obs_ptr[heater_obs[n]] != ln:
            ln = -1
    # A negative count leaves the table unused. Otherwise visit matching lag positions together.
    for j in range(max(ln, 0)):
        # Put the rings next to one another within a lag position so each ring has its own accumulator.
        for n in range(nr):
            # Adding the lag position to this observer's first index selects its actual lag row.
            m = obs_ptr[heater_obs[n]] + j
            q = _PAIR_STRIDE * (j * nr + n)
            hs_tab[q + _PAIR_LAG] = m
            # Mark own-heater forcing for omission while retaining the lag's decaying temperature rise.
            hs_tab[q + _PAIR_SRC] = -1 if lag_src[m] == heater_src[n] else lag_src[m]
    return ln


# mark zero exogenous sources in dead and return their count.
# dead[s] is True when the source has lags, all are LAG_EXOGENOUS, and all are exactly +0.0 with a clear sign bit.
# examples include an undriven aggressor site or a cold driver.
# while its input is zero, each such lag stays +0.0 -
# a (+0.0) + (c0 0 + c1 0) = +0.0
# the input term can be either signed zero, and +0.0 + -0.0 = +0.0 in round-to-nearest.
# the lag pass can skip these lags.
# the observer sum can omit their +0.0 contributions.
# axes - M = thermal lags, S = heat sources.
@njit(cache=True)
def _helper_find_dead_sources(
    x: NDArray[np.float64],  # x = x (K) - temperature rise remaining in each lag at the start of this step - type float64 ndarray, shape (M,)
    lag_src: NDArray[np.int64],  # lag_src = s_m (1) - source index that supplies heat to each lag - type int64 ndarray, shape (M,)
    lag_kind: NDArray[np.int64],  # lag_kind = kind (1) - lag class distinguishing prescribed heat, cross-ring optical heat and local optical feedback - type int64 ndarray, shape (M,)
    n_src: int,  # n_src = S (1) - number of independent heat sources - type int scalar
    dead: NDArray[np.bool_],  # dead = inactive (1) - candidate sources whose lag rises can be skipped while their input power remains zero - type bool ndarray, shape (S,)
) -> int:  # return = count (sources) - number of prescribed sources whose lag states are all positive zero - type int scalar
    # Rebuild the skip mask from the current thermal state of this world.
    for s in range(n_src):
        dead[s] = False
    n_lags = np.zeros(n_src, np.int64)
    ok = np.ones(n_src, np.bool_)
    # Every lag driven by a source must qualify before that source can be skipped.
    for m in range(lag_src.shape[0]):
        s = lag_src[m]
        n_lags[s] += 1
        # Keep non-prescribed heat, nonzero rises and negative zero in the ordinary update to preserve the reference arithmetic.
        if lag_kind[m] != LAG_EXOGENOUS or not (x[m] == 0.0 and math.copysign(1.0, x[m]) > 0.0):
            ok[s] = False
    nd = 0
    # Count sources only after all their lag states have been inspected.
    for s in range(n_src):
        # Without an attached lag, a source has no lag update to remove.
        if ok[s] and n_lags[s] > 0:
            dead[s] = True
            nd += 1
    # The caller uses the count to decide whether it needs the shortened lag tables.
    return nd


# write live exogenous (lag, source) pairs into out_ms and return their count.
# exclude idx_exo entries driven by dead sources.
# write each observer's lag-range end into out_obs_end after removing trailing dead lags.
# dead lags inside the range still add +0.0.
# axes - M = thermal lags, O = temperature observers, S = heat sources.
@njit(cache=True, _nrt=False)
def _helper_live_lags(
    dead: NDArray[np.bool_],  # dead = inactive (1) - candidate sources whose lag rises can be skipped while their input power remains zero - type bool ndarray, shape (S,)
    lag_src: NDArray[np.int64],  # lag_src = s_m (1) - source index that supplies heat to each lag - type int64 ndarray, shape (M,)
    obs_ptr: NDArray[np.int64],  # obs_ptr = limits (1) - start of each observer’s contiguous lag range followed by the final exclusive end - type int64 ndarray, shape (O+1,)
    idx_exo: NDArray[np.int64],  # idx_exo = prescribed (1) - indices of lags driven by prescribed source powers - type int64 ndarray, variable length
    out_ms: NDArray[np.int64],  # out_ms = pairs (1) - output for active prescribed lag and source index pairs in original lag order - type int64 ndarray, length two slots per pair
    out_obs_end: NDArray[np.int64],  # out_obs_end = end (1) - output for the exclusive active lag boundary of each observer - type int64 ndarray, shape (O,)
) -> int:  # return = count (lags) - number of active lag and source pairs written to the output - type int scalar
    n = 0
    # Preserve the order of prescribed lags when removing inactive source paths.
    for i in range(idx_exo.shape[0]):
        m = idx_exo[i]
        # A source that can still contribute heat needs its endpoint powers during the update.
        if not dead[lag_src[m]]:
            # Store the lag and its source together so both can be read at this position.
            out_ms[_PAIR_STRIDE * n + _PAIR_LAG] = m
            out_ms[_PAIR_STRIDE * n + _PAIR_SRC] = lag_src[m]
            n += 1
    # Each observer can drop a different suffix of inactive lags.
    for o in range(obs_ptr.shape[0] - 1):
        # Start at the observer's original exclusive upper bound.
        e = obs_ptr[o + 1]
        # Move the bound back only over trailing inactive lags to keep all live entries in order.
        while e > obs_ptr[o] and dead[lag_src[e - 1]]:
            e -= 1
        out_obs_end[o] = e
    return n


# build cross-ring (lag, source ring) pairs and optical (lag, observer, source ring) triples.
# build these tables once per block so a lag pass reads each set of indices together.
# axes - M = thermal lags, S = heat sources.
@njit(cache=True)
def _assembly_lag_pair_tables(
    idx_cross: NDArray[np.int64],  # idx_cross = cross (1) - indices of lags carrying absorbed optical heat from another ring - type int64 ndarray, variable length
    opt_lags: NDArray[np.int64],  # opt_lags = optical (1) - indices of all lags driven by ring absorption - type int64 ndarray, variable length
    lag_src: NDArray[np.int64],  # lag_src = s_m (1) - source index that supplies heat to each lag - type int64 ndarray, shape (M,)
    lag_obs: NDArray[np.int64],  # lag_obs = o_m (1) - temperature observer receiving each lag contribution - type int64 ndarray, shape (M,)
    src_ring: NDArray[np.int64],  # src_ring = ring (1) - physical ring that supplies a given heat source - type int64 ndarray, shape (S,)
) -> tuple[
    NDArray[np.int64],  # return[0] = cross_pairs (1) - cross-ring lag and source-ring indices - type int64 ndarray, length two slots per pair
    NDArray[np.int64],  # return[1] = optical_triples (1) - optical lag, observer and source-ring indices - type int64 ndarray, length three slots per triple
]:
    # Each cross-ring path stores two indices, its thermal lag and the ring supplying absorbed power.
    ms_cross = np.empty(_PAIR_STRIDE * idx_cross.shape[0], np.int64)
    # Resolve the heat source once when building this world's lag tables.
    for i in range(idx_cross.shape[0]):
        m = idx_cross[i]
        # Pair the lag with its emitting ring so the next step can read that ring's optical power.
        ms_cross[_PAIR_STRIDE * i + _PAIR_LAG] = m
        ms_cross[_PAIR_STRIDE * i + _PAIR_SRC] = src_ring[lag_src[m]]
    # The optical feedback update also needs the receiving observer, giving three integers per path.
    opt_tab = np.empty(_TRIPLE_STRIDE * opt_lags.shape[0], np.int64)
    # Keep optical paths in their original order within each observer's temperature sum.
    for i in range(opt_lags.shape[0]):
        m = opt_lags[i]
        # Store the lag, observer and emitting ring together for this optical path.
        opt_tab[_TRIPLE_STRIDE * i + _TRIPLE_LAG] = m
        opt_tab[_TRIPLE_STRIDE * i + _TRIPLE_OBS] = lag_obs[m]
        opt_tab[_TRIPLE_STRIDE * i + _TRIPLE_RING] = src_ring[lag_src[m]]
    return (
        ms_cross,
        opt_tab,
    )


# pack one substep length's a, c0, c1 and w at coef[4 m + _COEF_*] for lag m.
# adjacent coefficients let lag passes load two values together.
# axes - M = thermal lags.
@njit(cache=True, _nrt=False)
def _packing_lag_coefs(
    a: NDArray[np.float64],  # a = a (1) - fraction of the initial lag temperature rise retained after this step - type float64 ndarray, shape (M,)
    c0: NDArray[np.float64],  # c0 = c_start (K/W) - lag gain multiplying source power at the start of a linearly varying step - type float64 ndarray, shape (M,)
    c1: NDArray[np.float64],  # c1 = c_end (K/W) - lag gain multiplying source power at the end of a linearly varying step - type float64 ndarray, shape (M,)
    w: NDArray[np.float64],  # w = w (K/W) - lag gain for source power held constant throughout this step, including its scale - type float64 ndarray, shape (M,)
    coef: NDArray[np.float64],  # coef = coefficients (mixed units) - decay factor and three temperature gains packed for each lag - type float64 ndarray, length four slots per lag
) -> None:  # return = None - write each lag’s four adjacent coefficients into the supplied buffer - type None
    # Each lag uses the same four fields even when its gain or time constant differs.
    for m in range(a.shape[0]):
        # The fixed stride locates the decay factor followed by the three input gains for this lag.
        q = _COEF_STRIDE * m
        coef[q + _COEF_A] = a[m]
        coef[q + _COEF_C0] = c0[m]
        coef[q + _COEF_C1] = c1[m]
        coef[q + _COEF_W] = w[m]


# pack source power (W) at the start and end of the step.
# uu[2 s] = u0[s] and uu[2 s + 1] = u1[s] for source s.
# axes - S = heat sources.
@njit(cache=True, _nrt=False)
def _packing_source_inputs(
    u0: NDArray[np.float64],  # u0 = u_start (W) - source powers at the beginning of the step - type float64 ndarray, shape (S,)
    u1: NDArray[np.float64],  # u1 = u_end (W) - source powers at the end of the step - type float64 ndarray, shape (S,)
    uu: NDArray[np.float64],  # uu = endpoints (W) - paired source powers at the beginning and end of this step - type float64 ndarray, length two slots per source
) -> None:  # return = None - write both endpoint powers for each heat source into the supplied buffer - type None
    # Keep the start and end power of a given source next to one another.
    for s in range(u0.shape[0]):
        # The source stride selects this pair. The input coefficients distinguish the two endpoints.
        uu[_UU_STRIDE * s + _UU_START] = u0[s]
        uu[_UU_STRIDE * s + _UU_END] = u1[s]


# mark dead sources live when u0 or u1 is nonzero and return whether any woke.
# the caller must rebuild the lag tables when this returns True.
# axes - S = heat sources.
@njit(cache=True, _nrt=False)
def _helper_wake_dead_sources(
    dead: NDArray[np.bool_],  # dead = inactive (1) - candidate sources whose lag rises can be skipped while their input power remains zero - type bool ndarray, shape (S,)
    u0: NDArray[np.float64],  # u0 = u_start (W) - source powers at the beginning of the step - type float64 ndarray, shape (S,)
    u1: NDArray[np.float64],  # u1 = u_end (W) - source powers at the end of the step - type float64 ndarray, shape (S,)
) -> bool:  # return = changed (1) - whether a source has started driving heat and the skip tables must be rebuilt - type bool scalar
    woke = False
    # Look for new forcing on any path whose zero response was previously omitted.
    for s in range(dead.shape[0]):
        # A nonzero start or end power drives a lag during the interval and invalidates its skip rule.
        if dead[s] and (u0[s] != 0.0 or u1[s] != 0.0):
            dead[s] = False
            woke = True
    return woke


# write every ring's heater split into out_pre (N,) (K).
# ln >= 0 means each heater observer has the same lag count.
# use `_assembly_heater_split_table` to sum lag j of all rings before lag j + 1.
# independent CPU addition chains can then overlap, while each ring keeps the reference addition order.
# otherwise call `_physics_heater_split` per ring.
# coef holds packed lag coefficients.
# uu holds packed source powers.
# sums (N,) is scratch.
# axes - M = thermal lags, O = temperature observers, S = heat sources, N = physical rings.
@njit(cache=True, _nrt=False, inline="always")
def _physics_heater_split_all(
    x: NDArray[np.float64],  # x = x (K) - temperature rise remaining in each lag at the start of this step - type float64 ndarray, shape (M,)
    a: NDArray[np.float64],  # a = a (1) - fraction of the initial lag temperature rise retained after this step - type float64 ndarray, shape (M,)
    c0: NDArray[np.float64],  # c0 = c_start (K/W) - lag gain multiplying source power at the start of a linearly varying step - type float64 ndarray, shape (M,)
    c1: NDArray[np.float64],  # c1 = c_end (K/W) - lag gain multiplying source power at the end of a linearly varying step - type float64 ndarray, shape (M,)
    lag_src: NDArray[np.int64],  # lag_src = s_m (1) - source index that supplies heat to each lag - type int64 ndarray, shape (M,)
    obs_ptr: NDArray[np.int64],  # obs_ptr = limits (1) - start of each observer’s contiguous lag range followed by the final exclusive end - type int64 ndarray, shape (O+1,)
    obs_end: NDArray[np.int64],  # obs_end = end (1) - exclusive end after omitting trailing lags that contribute zero - type int64 ndarray, shape (O,)
    heater_obs: NDArray[np.int64],  # heater_obs = o_h (1) - observer measuring each ring’s heater resistor temperature - type int64 ndarray, shape (N,)
    heater_src: NDArray[np.int64],  # heater_src = s_h (1) - source index for power dissipated by each ring’s heater - type int64 ndarray, shape (N,)
    hs_lo: NDArray[np.int64],  # hs_lo = first (1) - first own-heater lag or minus one when that ring has no contiguous run - type int64 ndarray, shape (N,)
    hs_hi: NDArray[np.int64],  # hs_hi = stop (1) - exclusive end of each ring’s own-heater lag range - type int64 ndarray, shape (N,)
    unit: bool,  # unit = unscaled (1) - whether every source has a thermal multiplier of exactly one - type bool scalar
    u0: NDArray[np.float64],  # u0 = u_start (W) - source powers at the beginning of the step - type float64 ndarray, shape (S,)
    u1: NDArray[np.float64],  # u1 = u_end (W) - source powers at the end of the step - type float64 ndarray, shape (S,)
    src_scale: NDArray[np.float64],  # src_scale = scale (1) - multiplier on each source’s thermal response - type float64 ndarray, shape (S,)
    ln: int,  # ln = count (lags) - common number of retained lags per heater observer or minus one for unequal counts - type int scalar
    hs_tab: NDArray[np.int64],  # hs_tab = pairs (1) - lag and source index pairs in lag-position then ring order, with minus one marking own heat - type int64 ndarray, length two slots per pair
    coef: NDArray[np.float64],  # coef = coefficients (mixed units) - decay factor and three temperature gains packed for each lag - type float64 ndarray, length four slots per lag
    uu: NDArray[np.float64],  # uu = endpoints (W) - paired source powers at the beginning and end of this step - type float64 ndarray, length two slots per source
    sums: NDArray[np.float64],  # sums = partial (K) - scratch for each heater observer’s accumulated rise during the lag-by-lag summation - type float64 ndarray, shape (N,)
    out_pre: NDArray[np.float64],  # out_pre = known (K) - output rise for each heater resistor before adding its own power on this step - type float64 ndarray, shape (N,)
) -> None:  # return = None - write each heater’s temperature rise before adding its own current-step heat - type None
    nr = heater_obs.shape[0]
    # Different active lag counts or nonunit source multipliers require each heater's own calculation.
    if ln < 0 or not unit:
        # Each ring receives its own observer, source and bounds in the general sum.
        for n in range(nr):
            out_pre[n] = _physics_heater_split(
                x,
                a,
                c0,
                c1,
                lag_src,
                obs_ptr,
                obs_end,
                heater_obs[n],
                heater_src[n],
                hs_lo[n],
                hs_hi[n],
                unit,
                u0,
                u1,
                src_scale,
            )
        # The per-ring calculation has written every requested rise.
        return
    # Initialize a separate temperature sum so each heater retains its original order of additions.
    for n in range(nr):
        sums[n] = 0.0
    # q is the next offset in the packed table of lag and source index pairs.
    q = 0
    # Advance one lag position at a time to preserve each heater's order of additions.
    for j in range(ln):
        # The rings at this lag position have independent temperature sums.
        for n in range(nr):
            # m is the thermal lag index whose remembered temperature contributes to this heater.
            m = _as_unsigned_array_index(hs_tab[q + _PAIR_LAG])
            sv = hs_tab[q + _PAIR_SRC]  # source of lag m. -1 for the ring's own heater
            # Moving by the pair stride reaches the next ring's lag and source indices.
            q += _PAIR_STRIDE
            # Multiplying the lag index by the coefficient stride locates its decay and forcing gains.
            m_coef = m * _as_unsigned_array_index(_COEF_STRIDE)
            # Add the decayed lag temperature to the running heater rise before adding any new heat.
            pre = sums[n] + coef[m_coef + _as_unsigned_array_index(_COEF_A)] * x[m]
            # The negative source marker omits the unknown own-heater power while retaining its prior temperature rise.
            if sv >= 0:
                s_uu = _as_unsigned_array_index(
                    _UU_STRIDE * sv
                )  # uu[s_uu] - the power at the start of the step
                # Gains in K/W times endpoint powers in W give the prescribed rise in kelvin over this step.
                pre = pre + (
                    coef[m_coef + _as_unsigned_array_index(_COEF_C0)] * uu[s_uu]
                    + coef[m_coef + _as_unsigned_array_index(_COEF_C1)]
                    * uu[s_uu + _as_unsigned_array_index(_UU_END)]
                )
            sums[n] = pre
    # Publish each complete rise after all of that ring's lag contributions have been summed.
    for n in range(nr):
        out_pre[n] = sums[n]
