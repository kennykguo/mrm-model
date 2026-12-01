# Accumulate bit errors and release delayed counts to the controller.
from __future__ import annotations

from numpy.typing import NDArray
from mrm.core.timing import io_release_ready_value
from mrm.core.timing import io_enqueue_delayed_value
from numba import njit
import numpy as np
from mrm.core import rng
from mrm.plant.traffic.constants import (
    _SLOT_ERR,
)
from mrm.plant.traffic.receiver import (
    physics_receiver_bit_error_probability,
)


# Accumulate the expected errors of interval [k, k+1) and close a counting period at instant k + 1.
# lam (N,) += BER(OMA_tx * link_t) * nbits (the expected errors so far).
# when (k + 1) % period == 0 the count
# Poisson(lam) (keyed by tick k + 1) is queued for release at k + 1 + lat and lam restarts at 0.
# oma_tx_w (N,) W at the transmitter bus output - oma_sens_w (N,) per-lane sensitivity (W OMA at BER_ref) - link_t linear transmission TX bus -> RX PD.
# period 0 disables the counter.
# out_new (N,) True when a count was queued.
# axes - D = queue slots, N = rings or lanes.
@njit(cache=True)
def physics_accumulate_lane_errors_for_world(
    k: int,  # k = k (ticks) - index of the transmitted bit interval - type int scalar
    oma_tx_w: NDArray[np.float64],  # oma_tx_w = OMA_tx (W) - optical modulation amplitude at the transmitter - type float64 ndarray, shape (N,)
    nbits: NDArray[np.int64],  # nbits = n_bits (bits) - transmitted bits in this tick - type int64 ndarray, shape (N,)
    link_t: float,  # link_t = T_link (1) - power transmission through the link - type float scalar
    oma_sens_w: NDArray[np.float64],  # oma_sens_w = OMA_sens (W) - receiver sensitivity at the reference error probability - type float64 ndarray, shape (N,)
    q_ref: float,  # q_ref = Q_ref (1) - Gaussian decision margin at reference sensitivity - type float scalar
    ber_floor: float,  # ber_floor = BER_min (1) - minimum modeled receiver error probability - type float scalar
    period: int,  # period = T_err (ticks) - error-count integration period, zero disables delivery - type int scalar
    lat: int,  # lat = d (ticks) - error-count reporting delay - type int scalar
    key: np.uint64,  # key = key (1) - counter random stream key - type uint64 scalar
    lam: NDArray[np.float64],  # lam = Lambda (errors) - accumulated Poisson mean for the unfinished window - type float64 ndarray, shape (N,)
    fv: NDArray[np.int64],  # fv = q_val (errors) - queued error-count measurements - type int64 ndarray, shape (N,D)
    fr: NDArray[np.int64],  # fr = q_tick (ticks) - release tick of each queued error count - type int64 ndarray, shape (N,D)
    fm: NDArray[np.int64],  # fm = q_state (1) - queue head and occupied slot count per lane - type int64 ndarray, shape (N,2)
    out_new: NDArray[np.bool_],  # out_new = closed (1) - whether this tick queued a new error count - type bool ndarray, shape (N,)
) -> (
    None  # return = None - accumulate expected errors and queue completed windows - type None
):
    # each lane accumulates its own expected receiver errors within the counting window.
    for n in range(oma_tx_w.shape[0]):
        out_new[n] = False
        if nbits[n] > 0:
            # transmitted bits times their error probability add to the Poisson mean.
            lam[n] += physics_receiver_bit_error_probability(oma_tx_w[n] * link_t, oma_sens_w[n], q_ref, ber_floor) * nbits[n]
        io_queue_completed_error_count(k, n, period, lat, key, lam, fv, fr, fm, out_new)


# draw and queue one lane's error count when its counting period ends.
# lam[n] is the accumulated expected number of errors.
# draw Poisson(lam[n]) at tick k+1, queue it for k+1+lat, then reset the accumulator.
# period <= 0 produces no delivery.
# axes - D = queue slots, N = rings or lanes.
@njit(cache=True, _nrt=False)
def io_queue_completed_error_count(
    k: int,  # k = k (ticks) - index of the transmitted bit interval - type int scalar
    n: int,  # n = k_lane (1) - lane whose counting window may close - type int scalar
    period: int,  # period = T_err (ticks) - error-count integration period, zero disables delivery - type int scalar
    lat: int,  # lat = d (ticks) - error-count reporting delay - type int scalar
    key: np.uint64,  # key = key (1) - counter random stream key - type uint64 scalar
    lam: NDArray[np.float64],  # lam = Lambda (errors) - accumulated Poisson mean for the unfinished window - type float64 ndarray, shape (N,)
    fv: NDArray[np.int64],  # fv = q_val (errors) - queued error-count measurements - type int64 ndarray, shape (N,D)
    fr: NDArray[np.int64],  # fr = q_tick (ticks) - release tick of each queued error count - type int64 ndarray, shape (N,D)
    fm: NDArray[np.int64],  # fm = q_state (1) - queue head and occupied slot count per lane - type int64 ndarray, shape (N,2)
    out_new: NDArray[np.bool_],  # out_new = closed (1) - whether this tick queued a new error count - type bool ndarray, shape (N,)
) -> (
    None  # return = None - queue a Poisson draw when the integration window closes - type None
):
    if period > 0 and (k + 1) % period == 0:
        # sample the accumulated count at the period boundary and schedule its delayed delivery.
        cnt = rng.helper_poisson_count(key, n, k + 1, _SLOT_ERR, lam[n])
        lam[n] = 0.0
        io_enqueue_delayed_value(fv, fr, fm, n, cnt, k + 1 + lat)
        out_new[n] = True


# `physics_accumulate_lane_errors_for_world` with the BER of each lane given (ber (N,) = physics_receiver_bit_error_probability(oma_tx_w * link_t, oma_sens_w, q_ref, ber_floor), computed once by the caller for the error counter and the Truth BER).
# axes - D = queue slots, N = rings or lanes.
@njit(cache=True, _nrt=False, inline="always")
def physics_accumulate_errors_from_ber_for_world(
    k: int,  # k = k (ticks) - index of the transmitted bit interval - type int scalar
    ber: NDArray[np.float64],  # ber = BER (1) - bit error probability - type float64 ndarray, shape (N,)
    nbits: NDArray[np.int64],  # nbits = n_bits (bits) - transmitted bits in this tick - type int64 ndarray, shape (N,)
    period: int,  # period = T_err (ticks) - error-count integration period, zero disables delivery - type int scalar
    lat: int,  # lat = d (ticks) - error-count reporting delay - type int scalar
    key: np.uint64,  # key = key (1) - counter random stream key - type uint64 scalar
    lam: NDArray[np.float64],  # lam = Lambda (errors) - accumulated Poisson mean for the unfinished window - type float64 ndarray, shape (N,)
    fv: NDArray[np.int64],  # fv = q_val (errors) - queued error-count measurements - type int64 ndarray, shape (N,D)
    fr: NDArray[np.int64],  # fr = q_tick (ticks) - release tick of each queued error count - type int64 ndarray, shape (N,D)
    fm: NDArray[np.int64],  # fm = q_state (1) - queue head and occupied slot count per lane - type int64 ndarray, shape (N,2)
    out_new: NDArray[np.bool_],  # out_new = closed (1) - whether this tick queued a new error count - type bool ndarray, shape (N,)
) -> (
    None  # return = None - accumulate expected errors and queue completed windows - type None
):
    # whether instant k + 1 closes a counting period is the same for every lane, so it is tested once per tick (this saves ~0.2 us per tick)
    close = period > 0 and (k + 1) % period == 0
    # reuse the lane BER already evaluated for the physical trace.
    for n in range(ber.shape[0]):
        out_new[n] = False
        if nbits[n] > 0:
            # inactive lanes contribute no additional expected errors during this tick.
            lam[n] += ber[n] * nbits[n]
        # only a closed window can generate a new counter measurement.
        if close:
            io_queue_completed_error_count(k, n, period, lat, key, lam, fv, fr, fm, out_new)


# Batched `physics_accumulate_lane_errors_for_world` (link_t, lat, key (B,)).
# axes - B = simulated worlds, D = queue slots, N = rings or lanes.
@njit(cache=True)
def physics_accumulate_lane_errors(
    k: int,  # k = k (ticks) - index of the transmitted bit interval - type int scalar
    oma_tx_w: NDArray[np.float64],  # oma_tx_w = OMA_tx (W) - optical modulation amplitude at the transmitter - type float64 ndarray, shape (B,N)
    nbits: NDArray[np.int64],  # nbits = n_bits (bits) - transmitted bits in this tick - type int64 ndarray, shape (B,N)
    link_t: NDArray[np.float64],  # link_t = T_link (1) - power transmission through the link - type float64 ndarray, shape (B,)
    oma_sens_w: NDArray[np.float64],  # oma_sens_w = OMA_sens (W) - receiver sensitivity at the reference error probability - type float64 ndarray, shape (B,N)
    q_ref: float,  # q_ref = Q_ref (1) - Gaussian decision margin at reference sensitivity - type float scalar
    ber_floor: float,  # ber_floor = BER_min (1) - minimum modeled receiver error probability - type float scalar
    period: int,  # period = T_err (ticks) - error-count integration period, zero disables delivery - type int scalar
    lat: NDArray[np.int64],  # lat = d (ticks) - error-count reporting delay - type int64 ndarray, shape (B,)
    key: NDArray[np.uint64],  # key = key (1) - counter random stream key - type uint64 ndarray, shape (B,)
    lam: NDArray[np.float64],  # lam = Lambda (errors) - accumulated Poisson mean for the unfinished window - type float64 ndarray, shape (B,N)
    fv: NDArray[np.int64],  # fv = q_val (errors) - queued error-count measurements - type int64 ndarray, shape (B,N,D)
    fr: NDArray[np.int64],  # fr = q_tick (ticks) - release tick of each queued error count - type int64 ndarray, shape (B,N,D)
    fm: NDArray[np.int64],  # fm = q_state (1) - queue head and occupied slot count per lane - type int64 ndarray, shape (B,N,2)
    out_new: NDArray[np.bool_],  # out_new = closed (1) - whether this tick queued a new error count - type bool ndarray, shape (B,N)
) -> (
    None  # return = None - accumulate expected errors and queue completed windows - type None
):
    # link losses and readout delays can differ between simulated devices.
    for b in range(oma_tx_w.shape[0]):
        physics_accumulate_lane_errors_for_world(k, oma_tx_w[b], nbits[b], link_t[b], oma_sens_w[b], q_ref, ber_floor, period, lat[b],
                        key[b], lam[b], fv[b], fr[b], fm[b], out_new[b])


# release ready error counts at tick now and hold the newest code for each lane.
# latest has N entries.
# out_valid marks delivery during this release, not continued validity of a held count.
# axes - D = queue slots, N = rings or lanes.
@njit(cache=True, _nrt=False)
def io_release_error_counts_for_world(
    now: int,  # now = k (ticks) - measurement or transmission event tick - type int scalar
    fv: NDArray[np.int64],  # fv = q_val (errors) - queued error-count measurements - type int64 ndarray, shape (N,D)
    fr: NDArray[np.int64],  # fr = q_tick (ticks) - release tick of each queued error count - type int64 ndarray, shape (N,D)
    fm: NDArray[np.int64],  # fm = q_state (1) - queue head and occupied slot count per lane - type int64 ndarray, shape (N,2)
    latest: NDArray[np.int64],  # latest = n_err (errors) - last error count delivered per lane - type int64 ndarray, shape (N,)
    out_valid: NDArray[np.bool_],  # out_valid = delivered (1) - whether a count was delivered during this release - type bool ndarray, shape (N,)
) -> (
    None  # return = None - write the latest delivered count and delivery flags - type None
):
    # each lane holds the last counter value actually delivered.
    for n in range(fm.shape[0]):
        out_valid[n] = False
        # drain all ready measurements so the register ends with the newest count.
        while True:
            count_ready, error_count, release_tick = io_release_ready_value(fv, fr, fm, n, now)
            # future measurements stay queued until their delivery ticks.
            if not count_ready:
                break
            latest[n] = error_count
            out_valid[n] = True


# Batched `io_release_error_counts_for_world`.
# axes - B = simulated worlds, D = queue slots, N = rings or lanes.
@njit(cache=True)
def io_release_error_counts(
    now: int,  # now = k (ticks) - measurement or transmission event tick - type int scalar
    fv: NDArray[np.int64],  # fv = q_val (errors) - queued error-count measurements - type int64 ndarray, shape (B,N,D)
    fr: NDArray[np.int64],  # fr = q_tick (ticks) - release tick of each queued error count - type int64 ndarray, shape (B,N,D)
    fm: NDArray[np.int64],  # fm = q_state (1) - queue head and occupied slot count per lane - type int64 ndarray, shape (B,N,2)
    latest: NDArray[np.int64],  # latest = n_err (errors) - last error count delivered per lane - type int64 ndarray, shape (B,N)
    out_valid: NDArray[np.bool_],  # out_valid = delivered (1) - whether a count was delivered during this release - type bool ndarray, shape (B,N)
) -> (
    None  # return = None - write the latest delivered count and delivery flags - type None
):
    # each world releases its own pending counter measurements.
    for b in range(fm.shape[0]):
        io_release_error_counts_for_world(now, fv[b], fr[b], fm[b], latest[b], out_valid[b])
