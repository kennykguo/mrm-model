# Calculate each line’s frequency and emitted power at this tick.
from __future__ import annotations

from numpy.typing import NDArray
import math
import numba as nb
from numba import njit
import numpy as np
from mrm.core import rng
from mrm.plant.light_source.constants import (
    _SLOT_FREQ, _SLOT_POWER, _SLOT_RIN,
)
from mrm.plant.light_source.drift import (
    cache_brownian_grid_endpoint,
)


# Frequency (Hz) and power (W) of the L lines of one world over plant interval [k, k+1) .
# f0, p0 (L,) - static frequency (grid + static error, Hz) and nominal power at the module output (W).
# f_rate (Hz/s), p_rate (1/s) - linear drift - f_rw (Hz/sqrt(s)), p_rw (1/sqrt(s)) - random-walk coefficients - rho_f, rho_p - shared variance fraction per module - module (L,) int64 source laser, n_mod modules.
# tcomp - time compression, grid_s - Brownian grid period G (scenario s), depth - Levy depth.
# rin_per_hz - one-sided RIN (1/Hz - 0 = off).
# enable (L,) bool (laser.line_enable), f_offset (L,) Hz and p_scale (L,) scenario steps (failover), tune_hz (L,) laser.tune offset.
# Cache - cache_j (1,) int64 (grid index held in w_lo, -1 = empty), w_lo / w_hi (2, L + n_mod) the Brownian values at grid j and j + 1 (pure functions of j, so the cache never changes results).
# Line l comes from laser module m = source_laser[l].
# at scenario time t_s = (k + 1/2) dt c, with c = scenario.time_compression -
# f_l = f0_l + r_f,l t_s + D_f,l sqrt(G) [sqrt(rho_f) W_m^f(t_s/G) + sqrt(1 - rho_f) W_l^f(t_s/G)]
# + f_offset_l + tune_l
# P_l = p0_l max(0, 1 + r_p,l t_s + D_p,l sqrt(G) [sqrt(rho_p) W_m^p + sqrt(1 - rho_p) W_l^p])
# p_scale_l * max(0, 1 + sqrt(RIN/(2 dt)) z_{l,k}) * enable_l
# f0 = grid + static error (realize puts laser.line_offset_ghz there - `physics_static_frequency_errors` draws one).
# r_f (Hz/s), r_p (1/s) - linear drift rates - D_f (Hz/sqrt(s)), D_p (1/sqrt(s)) - random-walk coefficients.
# W are standard Brownian motions on a grid of period G (scenario seconds), built by the Levy midpoint construction from counter-RNG draws keyed by the dyadic node, and linearly interpolated between grid points.
# the value at any tick is a pure function of (seed, line, tick) - it does not depend on how the run was stepped (multi-tick stepping, quasi-static jumps), on the batch or on the thread count.
# rho is the variance fraction shared by the lines of one module (a correlated common-mode offset from one laser module - an option).
# RIN - z_{l,k} is the tick average of white relative intensity noise with one-sided PSD RIN (1/Hz) -
# Var = RIN/(2 dt), the exact average of white noise over one tick, so window averages are dt-invariant.
# RIN is independent between lines (assumed - mode-partition correlations are not modelled).
# Time compression (scenario.time_compression = c - slow exogenous signals run c times faster, so a long scenario fits a short run) applies to the drift only (a slow exogenous signal), never to RIN.
# axes - L = laser lines, R = source lasers.
@njit(cache=True, _nrt=False, inline="always")
def physics_emit_laser_lines_for_world(
    k: int,  # k = k (ticks) - plant interval index - type int scalar
    dt_s: float,  # dt_s = h (s) - plant tick duration - type float scalar
    tcomp: float,  # tcomp = c_t (1) - scenario time advanced per unit simulation time - type float scalar
    grid_s: float,  # grid_s = h_g (s) - duration of a slow-drift grid interval - type float scalar
    depth: int,  # depth = d (1) - number of dyadic levels in the Brownian construction - type int scalar
    f0: NDArray[np.float64],  # f0 = f_0 (Hz) - carrier frequency including static offset - type float64 ndarray, shape (L,)
    p0: NDArray[np.float64],  # p0 = P_0 (W) - nominal optical source power - type float64 ndarray, shape (L,)
    f_rate: NDArray[np.float64],  # f_rate = df/dt (Hz/s) - deterministic frequency drift rate - type float64 ndarray, shape (L,)
    p_rate: NDArray[np.float64],  # p_rate = dP_rel/dt (1/s) - deterministic fractional power drift rate - type float64 ndarray, shape (L,)
    f_rw: NDArray[np.float64],  # f_rw = sigma_f (Hz/sqrt(s)) - frequency random walk amplitude - type float64 ndarray, shape (L,)
    p_rw: NDArray[np.float64],  # p_rw = sigma_P (1/sqrt(s)) - relative power random walk amplitude - type float64 ndarray, shape (L,)
    rho_f: float,  # rho_f = rho (1) - fraction of random walk variance common to the module - type float scalar
    rho_p: float,  # rho_p = rho (1) - fraction of random walk variance common to the module - type float scalar
    module: NDArray[np.int64],  # module = m (1) - source module index per line - type int64 ndarray, shape (L,)
    n_mod: int,  # n_mod = n_mod (1) - number of independent laser modules - type int scalar
    rin_per_hz: float,  # rin_per_hz = RIN (1/Hz) - one-sided relative intensity noise density - type float scalar
    enable: NDArray[np.bool_],  # enable = e (1) - gate for each emitted line - type bool ndarray, shape (L,)
    f_offset: NDArray[np.float64],  # f_offset = Delta_f (Hz) - scenario frequency step - type float64 ndarray, shape (L,)
    p_scale: NDArray[np.float64],  # p_scale = s_P (1) - scenario power multiplier - type float64 ndarray, shape (L,)
    tune_hz: NDArray[np.float64],  # tune_hz = Delta_f_tune (Hz) - frequency shift from the laser control register - type float64 ndarray, shape (L,)
    key_drift: np.uint64,  # key_drift = key (1) - stream-specific counter random key - type uint64 scalar
    key_rin: np.uint64,  # key_rin = key (1) - stream-specific counter random key - type uint64 scalar
    cache_j: NDArray[np.int64],  # cache_j = j_cache (1) - grid interval whose endpoints are already stored - type int64 ndarray, shape (1,)
    w_lo: NDArray[np.float64],  # w_lo = W (sqrt(grid intervals)) - Brownian values for frequency and power at one grid endpoint - type float64 ndarray, shape (2,L+R)
    w_hi: NDArray[np.float64],  # w_hi = W (sqrt(grid intervals)) - Brownian values for frequency and power at one grid endpoint - type float64 ndarray, shape (2,L+R)
    out_f: NDArray[np.float64],  # out_f = f (Hz) - emitted optical frequency written per line - type float64 ndarray, shape (L,)
    out_p: NDArray[np.float64],  # out_p = P (W) - emitted optical power written per line - type float64 ndarray, shape (L,)
) -> (
    None  # return = None - update emitted frequencies, powers and Brownian node caches - type None
):
    n_lines = f0.shape[0]
    # t is compressed scenario time in seconds at the centre of the tick.
    t = (k + 0.5) * dt_s * tcomp                 # scenario time at the middle of the tick, s
    t_grid = t / grid_s                          # the same time in Brownian grid periods
    # j is the last grid index at or before the sample time.
    j = np.int64(math.floor(t_grid))
    frac = t_grid - j                            # linear-interpolation weight between nodes j and j + 1
    # cached Brownian endpoints can be reused until the requested interval changes.
    if cache_j[0] != j:
        if cache_j[0] >= 0 and cache_j[0] + 1 == j:   # the next grid interval - node j is the old node j + 1
            for s in range(2):
                # move all line and module paths forward together to preserve their shared endpoint.
                for i in range(n_lines + n_mod):
                    w_lo[s, i] = w_hi[s, i]
        else:
            # a jump between nonadjacent intervals requires reconstructing the lower endpoint from its key.
            cache_brownian_grid_endpoint(key_drift, j, depth, n_lines, n_mod, w_lo)
        # every newly entered interval needs its upper Brownian endpoint.
        cache_brownian_grid_endpoint(key_drift, j + 1, depth, n_lines, n_mod, w_hi)
        cache_j[0] = j
    # Brownian displacement scales with the square root of elapsed time.
    sqrt_grid = math.sqrt(grid_s)
    wf_common = math.sqrt(rho_f)                 # weights of the module (common) and line parts of the walk
    # the independent frequency component carries the remaining variance fraction, one minus rho_f.
    wf_line = math.sqrt(1.0 - rho_f)
    # the common power-noise amplitude is the square root of its variance share rho_p.
    wp_common = math.sqrt(rho_p)
    # the independent power noise takes the square root of the complementary share.
    wp_line = math.sqrt(1.0 - rho_p)
    sd_rin = math.sqrt(0.5 * rin_per_hz / dt_s) if rin_per_hz > 0.0 else 0.0   # rms of the tick-average RIN
    z_next = 0.0
    # combine a common module path and a separately keyed line path for each carrier.
    for l in range(n_lines):
        m = n_lines + module[l]                  # Brownian index of the line's module
        # interpolate the individual frequency walk between its two grid nodes.
        w_line_f = w_lo[_SLOT_FREQ, l] + frac * (w_hi[_SLOT_FREQ, l] - w_lo[_SLOT_FREQ, l])
        # interpolate the module frequency walk at the same fraction of the grid interval.
        w_mod_f = w_lo[_SLOT_FREQ, m] + frac * (w_hi[_SLOT_FREQ, m] - w_lo[_SLOT_FREQ, m])
        # interpolate the individual power walk between the two grid nodes.
        w_line_p = w_lo[_SLOT_POWER, l] + frac * (w_hi[_SLOT_POWER, l] - w_lo[_SLOT_POWER, l])
        # interpolate the shared module power walk at the same time.
        w_mod_p = w_lo[_SLOT_POWER, m] + frac * (w_hi[_SLOT_POWER, m] - w_lo[_SLOT_POWER, m])
        # add deterministic drift, correlated frequency walks, static offset and applied tuning to the nominal frequency.
        out_f[l] = (f0[l] + f_rate[l] * t + f_rw[l] * sqrt_grid * (wf_common * w_mod_f + wf_line * w_line_f)
                    + f_offset[l] + tune_hz[l])
        # express changes in optical power as a fraction of nominal power.
        p_drift_factor = 1.0 + p_rate[l] * t + p_rw[l] * sqrt_grid * (wp_common * w_mod_p + wp_line * w_line_p)
        # a negative extrapolated scale would produce unphysical negative light power.
        if p_drift_factor < 0.0:
            p_drift_factor = 0.0
        rin_factor = 1.0
        # intensity noise needs a normal draw only when its variance is positive.
        if sd_rin > 0.0:
            if l % 2 == 0:                      # one Box-Muller pair per two lines (ring word = line pair l // 2)
                # two adjacent lines share a counter index and receive separate independent normal draws.
                # z is the first of two standard normal draws for neighboring lines.
                z, z_next = rng.helper_normal_pair(key_rin, l >> 1, k, _SLOT_RIN)
            else:
                # the second line consumes the unused member of the same independent Gaussian pair.
                z = z_next
            # scale the unit-variance draw to the RMS intensity noise of one tick.
            rin_factor = 1.0 + sd_rin * z
            # a rare negative intensity draw is clipped at zero optical power.
            if rin_factor < 0.0:
                rin_factor = 0.0
        p_step = p_scale[l] if p_scale[l] > 0.0 else 0.0     # optical power cannot go negative
        # a disabled line delivers zero light regardless of drift or tuning.
        out_p[l] = p0[l] * p_drift_factor * p_step * rin_factor if enable[l] else 0.0


# Batched `physics_emit_laser_lines_for_world` - (B, L) arrays - rho_f, rho_p, rin_per_hz, keys (B,) - cache_j (B, 1), w_lo / w_hi (B, 2, L + n_mod).
# axes - B = simulated worlds, L = laser lines, R = source lasers.
@njit(cache=True)
def physics_emit_laser_lines(
    k: int,  # k = k (ticks) - plant interval index - type int scalar
    dt_s: float,  # dt_s = h (s) - plant tick duration - type float scalar
    tcomp: float,  # tcomp = c_t (1) - scenario time advanced per unit simulation time - type float scalar
    grid_s: float,  # grid_s = h_g (s) - duration of a slow-drift grid interval - type float scalar
    depth: int,  # depth = d (1) - number of dyadic levels in the Brownian construction - type int scalar
    f0: NDArray[np.float64],  # f0 = f_0 (Hz) - carrier frequency including static offset - type float64 ndarray, shape (B,L)
    p0: NDArray[np.float64],  # p0 = P_0 (W) - nominal optical source power - type float64 ndarray, shape (B,L)
    f_rate: NDArray[np.float64],  # f_rate = df/dt (Hz/s) - deterministic frequency drift rate - type float64 ndarray, shape (B,L)
    p_rate: NDArray[np.float64],  # p_rate = dP_rel/dt (1/s) - deterministic fractional power drift rate - type float64 ndarray, shape (B,L)
    f_rw: NDArray[np.float64],  # f_rw = sigma_f (Hz/sqrt(s)) - frequency random walk amplitude - type float64 ndarray, shape (B,L)
    p_rw: NDArray[np.float64],  # p_rw = sigma_P (1/sqrt(s)) - relative power random walk amplitude - type float64 ndarray, shape (B,L)
    rho_f: NDArray[np.float64],  # rho_f = rho (1) - fraction of random walk variance common to the module - type float64 ndarray, shape (B,)
    rho_p: NDArray[np.float64],  # rho_p = rho (1) - fraction of random walk variance common to the module - type float64 ndarray, shape (B,)
    module: NDArray[np.int64],  # module = m (1) - source module index per line - type int64 ndarray, shape (L,)
    n_mod: int,  # n_mod = n_mod (1) - number of independent laser modules - type int scalar
    rin_per_hz: NDArray[np.float64],  # rin_per_hz = RIN (1/Hz) - one-sided relative intensity noise density - type float64 ndarray, shape (B,)
    enable: NDArray[np.bool_],  # enable = e (1) - gate for each emitted line - type bool ndarray, shape (B,L)
    f_offset: NDArray[np.float64],  # f_offset = Delta_f (Hz) - scenario frequency step - type float64 ndarray, shape (B,L)
    p_scale: NDArray[np.float64],  # p_scale = s_P (1) - scenario power multiplier - type float64 ndarray, shape (B,L)
    tune_hz: NDArray[np.float64],  # tune_hz = Delta_f_tune (Hz) - frequency shift from the laser control register - type float64 ndarray, shape (B,L)
    key_drift: NDArray[np.uint64],  # key_drift = key (1) - stream-specific counter random key - type uint64 ndarray, shape (B,)
    key_rin: NDArray[np.uint64],  # key_rin = key (1) - stream-specific counter random key - type uint64 ndarray, shape (B,)
    cache_j: NDArray[np.int64],  # cache_j = j_cache (1) - grid interval whose endpoints are already stored - type int64 ndarray, shape (B,1)
    w_lo: NDArray[np.float64],  # w_lo = W (sqrt(grid intervals)) - Brownian values for frequency and power at one grid endpoint - type float64 ndarray, shape (B,2,L+R)
    w_hi: NDArray[np.float64],  # w_hi = W (sqrt(grid intervals)) - Brownian values for frequency and power at one grid endpoint - type float64 ndarray, shape (B,2,L+R)
    out_f: NDArray[np.float64],  # out_f = f (Hz) - emitted optical frequency written per line - type float64 ndarray, shape (B,L)
    out_p: NDArray[np.float64],  # out_p = P (W) - emitted optical power written per line - type float64 ndarray, shape (B,L)
) -> (
    None  # return = None - update emitted frequencies, powers and Brownian node caches - type None
):
    # each world has its own drift history and noise keys.
    for b in range(f0.shape[0]):
        physics_emit_laser_lines_for_world(k, dt_s, tcomp, grid_s, depth, f0[b], p0[b], f_rate[b], p_rate[b], f_rw[b], p_rw[b],
                       rho_f[b], rho_p[b], module, n_mod, rin_per_hz[b], enable[b], f_offset[b], p_scale[b],
                       tune_hz[b], key_drift[b], key_rin[b], cache_j[b], w_lo[b], w_hi[b], out_f[b], out_p[b])


# `physics_emit_laser_lines` with prange over b (thread-count invariant).
# axes - B = simulated worlds, L = laser lines, R = source lasers.
@njit(cache=True, parallel=True)
def physics_emit_laser_lines_parallel(
    k: int,  # k = k (ticks) - plant interval index - type int scalar
    dt_s: float,  # dt_s = h (s) - plant tick duration - type float scalar
    tcomp: float,  # tcomp = c_t (1) - scenario time advanced per unit simulation time - type float scalar
    grid_s: float,  # grid_s = h_g (s) - duration of a slow-drift grid interval - type float scalar
    depth: int,  # depth = d (1) - number of dyadic levels in the Brownian construction - type int scalar
    f0: NDArray[np.float64],  # f0 = f_0 (Hz) - carrier frequency including static offset - type float64 ndarray, shape (B,L)
    p0: NDArray[np.float64],  # p0 = P_0 (W) - nominal optical source power - type float64 ndarray, shape (B,L)
    f_rate: NDArray[np.float64],  # f_rate = df/dt (Hz/s) - deterministic frequency drift rate - type float64 ndarray, shape (B,L)
    p_rate: NDArray[np.float64],  # p_rate = dP_rel/dt (1/s) - deterministic fractional power drift rate - type float64 ndarray, shape (B,L)
    f_rw: NDArray[np.float64],  # f_rw = sigma_f (Hz/sqrt(s)) - frequency random walk amplitude - type float64 ndarray, shape (B,L)
    p_rw: NDArray[np.float64],  # p_rw = sigma_P (1/sqrt(s)) - relative power random walk amplitude - type float64 ndarray, shape (B,L)
    rho_f: NDArray[np.float64],  # rho_f = rho (1) - fraction of random walk variance common to the module - type float64 ndarray, shape (B,)
    rho_p: NDArray[np.float64],  # rho_p = rho (1) - fraction of random walk variance common to the module - type float64 ndarray, shape (B,)
    module: NDArray[np.int64],  # module = m (1) - source module index per line - type int64 ndarray, shape (L,)
    n_mod: int,  # n_mod = n_mod (1) - number of independent laser modules - type int scalar
    rin_per_hz: NDArray[np.float64],  # rin_per_hz = RIN (1/Hz) - one-sided relative intensity noise density - type float64 ndarray, shape (B,)
    enable: NDArray[np.bool_],  # enable = e (1) - gate for each emitted line - type bool ndarray, shape (B,L)
    f_offset: NDArray[np.float64],  # f_offset = Delta_f (Hz) - scenario frequency step - type float64 ndarray, shape (B,L)
    p_scale: NDArray[np.float64],  # p_scale = s_P (1) - scenario power multiplier - type float64 ndarray, shape (B,L)
    tune_hz: NDArray[np.float64],  # tune_hz = Delta_f_tune (Hz) - frequency shift from the laser control register - type float64 ndarray, shape (B,L)
    key_drift: NDArray[np.uint64],  # key_drift = key (1) - stream-specific counter random key - type uint64 ndarray, shape (B,)
    key_rin: NDArray[np.uint64],  # key_rin = key (1) - stream-specific counter random key - type uint64 ndarray, shape (B,)
    cache_j: NDArray[np.int64],  # cache_j = j_cache (1) - grid interval whose endpoints are already stored - type int64 ndarray, shape (B,1)
    w_lo: NDArray[np.float64],  # w_lo = W (sqrt(grid intervals)) - Brownian values for frequency and power at one grid endpoint - type float64 ndarray, shape (B,2,L+R)
    w_hi: NDArray[np.float64],  # w_hi = W (sqrt(grid intervals)) - Brownian values for frequency and power at one grid endpoint - type float64 ndarray, shape (B,2,L+R)
    out_f: NDArray[np.float64],  # out_f = f (Hz) - emitted optical frequency written per line - type float64 ndarray, shape (B,L)
    out_p: NDArray[np.float64],  # out_p = P (W) - emitted optical power written per line - type float64 ndarray, shape (B,L)
) -> (
    None  # return = None - update emitted frequencies, powers and Brownian node caches - type None
):
    # worlds write disjoint endpoint caches and outputs so their updates can run in parallel.
    for b in nb.prange(f0.shape[0]):
        physics_emit_laser_lines_for_world(k, dt_s, tcomp, grid_s, depth, f0[b], p0[b], f_rate[b], p_rate[b], f_rw[b], p_rw[b],
                       rho_f[b], rho_p[b], module, n_mod, rin_per_hz[b], enable[b], f_offset[b], p_scale[b],
                       tune_hz[b], key_drift[b], key_rin[b], cache_j[b], w_lo[b], w_hi[b], out_f[b], out_p[b])
