# Count threshold crossings in a sampled monitor window.
from __future__ import annotations

from numpy.typing import NDArray
from numba import njit
import numpy as np
from mrm.core import rng
from mrm.plant.traffic.constants import (
    _SLOT_BS_A0, _SLOT_BS_A1, _SLOT_BS_N1,
)
from mrm.plant.traffic.receiver import (
    physics_monitor_threshold_probability,
)
from mrm.plant.traffic.transmission import (
    physics_transmitted_ones_in_window,
)


# Bit-statistics sampler of one world at controller edge `edge` (the observable of Sun et al.).
# the window holds the last n_win bits - n1 ones (pattern mode as in `physics_transmit_pattern_for_world` - the PRBS window ends at the lane's current bit position), n0 = n_win - n1 zeros.
# density (N,) is the clipped scenario ones density supplied to physics_transmit_pattern_for_world.
# do not use the tick's realized n1/nb or out_rho.
# an m-sequence tick has about 0.5 +/-0.004 ones density.
# that fluctuation would bypass the exact PRBS window and incorrectly draw Binomial(n_win,n1/nb).
# each '1' bit reads above the threshold with p1 = P(N(mu1, sig1^2) >= thr + 0.5), each '0' bit with p0 likewise, so above = Binomial(n1, p1) + Binomial(n0, p0),   E[above | n1] = n1 p1 + n0 p0.
# mu/sig (N,) in monitor codes from mrm.plant.sensing.physics_monitor_level_statistics_row - thr (N,) the threshold code.
# outputs (N,) - out_above (datapath.bitstat_above), out_n1 (the window's ones, known to the TX), out_a1, out_a0.
# axes - N = rings or lanes, W = packed words.
@njit(cache=True, _nrt=False)
def physics_monitor_bit_window_for_world(
    edge: int,  # edge = k (ticks) - measurement or transmission event tick - type int scalar
    n_win: int,  # n_win = n_win (bits) - length of the monitor bit-statistics window - type int scalar
    mode: int,  # mode = mode (1) - deterministic, binomial or PRBS pattern selector - type int scalar
    density: NDArray[np.float64],  # density = rho (1) - requested fraction of level-one bits - type float64 ndarray, shape (N,)
    mu1: NDArray[np.float64],  # mu1 = mu (codes) - mean unrounded monitor reading - type float64 ndarray, shape (N,)
    mu0: NDArray[np.float64],  # mu0 = mu (codes) - mean unrounded monitor reading - type float64 ndarray, shape (N,)
    sig1: NDArray[np.float64],  # sig1 = sigma (codes) - RMS noise of the unrounded monitor reading - type float64 ndarray, shape (N,)
    sig0: NDArray[np.float64],  # sig0 = sigma (codes) - RMS noise of the unrounded monitor reading - type float64 ndarray, shape (N,)
    thr: NDArray[np.float64],  # thr = c_thr (codes) - threshold applied to rounded monitor codes - type float64 ndarray, shape (N,)
    words: NDArray[np.int64],  # words = w (bits) - sequence packed into 32-bit groups - type int64 ndarray, shape (W,)
    pre: NDArray[np.int64],  # pre = n_pre (bits) - ones before each word including the terminal total - type int64 ndarray, shape (W+1,)
    period: int,  # period = P (bits) - period of the packed sequence, zero when absent - type int scalar
    bitpos: NDArray[np.int64],  # bitpos = j (bits) - current sequence position per lane - type int64 ndarray, shape (N,)
    key: np.uint64,  # key = key (1) - counter random stream key - type uint64 scalar
    out_above: NDArray[np.int64],  # out_above = n_above (samples) - total threshold crossings in the bit window - type int64 ndarray, shape (N,)
    out_n1: NDArray[np.int64],  # out_n1 = n_1 (bits) - number of ones written per lane - type int64 ndarray, shape (N,)
    out_a1: NDArray[np.int64],  # out_a1 = n_above_1 (samples) - threshold crossings conditional on the transmitted level at data level 1 - type int64 ndarray, shape (N,)
    out_a0: NDArray[np.int64],  # out_a0 = n_above_0 (samples) - threshold crossings conditional on the transmitted level at data level 0 - type int64 ndarray, shape (N,)
) -> (
    None  # return = None - write threshold-crossing counts for both bit levels - type None
):
    # the comparator samples each lane’s distinct level distributions.
    for n in range(density.shape[0]):
        scenario_density = density[n]
        # a bit probability below zero maps to the all-zero pattern.
        if scenario_density < 0.0:
            scenario_density = 0.0
        elif scenario_density > 1.0:
            # cap excess density at the all-ones pattern.
            scenario_density = 1.0
        # the observation window ends at the current transmit position.
        start = bitpos[n] - n_win
        if period > 0:
            # use the matching phase within the repeating PRBS sequence.
            start = start % period
            # a negative wrapped index refers to bits near the end of the period.
            if start < 0:
                # add one period to wrap a negative start into the stored pattern.
                start += period
        ones_count = physics_transmitted_ones_in_window(mode, n_win, scenario_density, words, pre, period, start, key, n, edge, _SLOT_BS_N1)
        # remove the window’s ones to obtain the number of level-zero trials.
        zeros_count = n_win - ones_count
        # sample threshold crossings separately because the two levels have different means and noise.
        above_from_ones = rng.helper_binomial_count(key, n, edge, _SLOT_BS_A1, ones_count, physics_monitor_threshold_probability(mu1[n], sig1[n], thr[n]))
        above_from_zeros = rng.helper_binomial_count(key, n, edge, _SLOT_BS_A0, zeros_count, physics_monitor_threshold_probability(mu0[n], sig0[n], thr[n]))
        # add crossings from the disjoint zero-bit and one-bit trials.
        out_above[n] = above_from_ones + above_from_zeros
        out_n1[n] = ones_count
        out_a1[n] = above_from_ones
        out_a0[n] = above_from_zeros


# Batched `physics_monitor_bit_window_for_world` ((B, N) arrays, key (B,)).
# axes - B = simulated worlds, N = rings or lanes, W = packed words.
@njit(cache=True)
def physics_monitor_bit_windows(
    edge: int,  # edge = k (ticks) - measurement or transmission event tick - type int scalar
    n_win: int,  # n_win = n_win (bits) - length of the monitor bit-statistics window - type int scalar
    mode: int,  # mode = mode (1) - deterministic, binomial or PRBS pattern selector - type int scalar
    density: NDArray[np.float64],  # density = rho (1) - requested fraction of level-one bits - type float64 ndarray, shape (B,N)
    mu1: NDArray[np.float64],  # mu1 = mu (codes) - mean unrounded monitor reading - type float64 ndarray, shape (B,N)
    mu0: NDArray[np.float64],  # mu0 = mu (codes) - mean unrounded monitor reading - type float64 ndarray, shape (B,N)
    sig1: NDArray[np.float64],  # sig1 = sigma (codes) - RMS noise of the unrounded monitor reading - type float64 ndarray, shape (B,N)
    sig0: NDArray[np.float64],  # sig0 = sigma (codes) - RMS noise of the unrounded monitor reading - type float64 ndarray, shape (B,N)
    thr: NDArray[np.float64],  # thr = c_thr (codes) - threshold applied to rounded monitor codes - type float64 ndarray, shape (B,N)
    words: NDArray[np.int64],  # words = w (bits) - sequence packed into 32-bit groups - type int64 ndarray, shape (W,)
    pre: NDArray[np.int64],  # pre = n_pre (bits) - ones before each word including the terminal total - type int64 ndarray, shape (W+1,)
    period: int,  # period = P (bits) - period of the packed sequence, zero when absent - type int scalar
    bitpos: NDArray[np.int64],  # bitpos = j (bits) - current sequence position per lane - type int64 ndarray, shape (B,N)
    key: NDArray[np.uint64],  # key = key (1) - counter random stream key - type uint64 ndarray, shape (B,)
    out_above: NDArray[np.int64],  # out_above = n_above (samples) - total threshold crossings in the bit window - type int64 ndarray, shape (B,N)
    out_n1: NDArray[np.int64],  # out_n1 = n_1 (bits) - number of ones written per lane - type int64 ndarray, shape (B,N)
    out_a1: NDArray[np.int64],  # out_a1 = n_above_1 (samples) - threshold crossings conditional on the transmitted level at data level 1 - type int64 ndarray, shape (B,N)
    out_a0: NDArray[np.int64],  # out_a0 = n_above_0 (samples) - threshold crossings conditional on the transmitted level at data level 0 - type int64 ndarray, shape (B,N)
) -> (
    None  # return = None - write threshold-crossing counts for both bit levels - type None
):
    # the window uses each device’s independent random stream.
    for b in range(density.shape[0]):
        physics_monitor_bit_window_for_world(edge, n_win, mode, density[b], mu1[b], mu0[b], sig1[b], sig0[b], thr[b], words, pre,
                           period, bitpos[b], key[b], out_above[b], out_n1[b], out_a1[b], out_a0[b])
