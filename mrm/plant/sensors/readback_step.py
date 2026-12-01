# Sample and deliver voltage and current readbacks from the heater driver.
from __future__ import annotations

from numpy.typing import NDArray
from mrm.core.timing import io_release_ready_value
from mrm.core.timing import io_enqueue_delayed_value
from numba import njit
import numpy as np
from mrm.core import rng
from mrm.plant.sensors.constants import (
    _RB_I_SHIFT, _SLOT_WHITE,
)
from mrm.plant.sensors.conversion import (
    helper_round_to_unsigned_code,
)


# heater readback kernels
# Heater V/I readback of one world (ring.heater.readback) - interval [k, k+1), and the samples at tick k + 1 when it is a multiple of `period`.
# v_v, i_a (N,) - heater voltage and current of the interval (V, A - HeaterTickOut.v_v / i_a).
# average = 0 - track-and-hold of the last interval (assumed default) - 1 - boxcar mean over the readback period.
# code = round(x / lsb + noise_codes z), clipped to 0 ..
# code_max - lsb = full scale / code_max.
# the two codes are packed into one FIFO value (v | i << _RB_I_SHIFT).
# State st (N, 3) [sum v (V), sum i (A), ticks].
# axes - D = queue slots, N = rings or lanes.
@njit(cache=True, _nrt=False)
def physics_heater_readback_tick_row(
    k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
    v_v: NDArray[np.float64],  # v_v = V_H (V) - measured heater voltage - type float64 ndarray, shape (N,)
    i_a: NDArray[np.float64],  # i_a = I_H (A) - measured heater current - type float64 ndarray, shape (N,)
    lsb_v: float,  # lsb_v = delta_V (V/code) - voltage per readback code - type float scalar
    lsb_i: float,  # lsb_i = delta_I (A/code) - current per readback code - type float scalar
    noise_codes: float,  # noise_codes = sigma_c (codes) - RMS readback noise per conversion - type float scalar
    period: int,  # period = n_period (ticks) - interval between conversions - type int scalar
    lat: int,  # lat = d_ADC (ticks) - conversion-to-release delay - type int scalar
    code_max: int,  # code_max = c_max (codes) - largest representable ADC or DAC code - type int scalar
    average: int,  # average = mean_enabled (1) - average electrical values across the sample interval - type int scalar
    key: np.uint64,  # key = key (1) - counter-based random stream key - type np.uint64
    st: NDArray[np.float64],  # st = state (mixed units) - accumulated physical samples and count in the conversion window - type float64 ndarray, shape (N,3)
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (N,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (N,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (N,2)
    out_sampled: NDArray[np.int8],  # out_sampled = sampled (1) - zero between edges, one when queued and two on overflow - type int8 ndarray, shape (N,)
) -> (
    None  # return = None - sample voltage and current and queue paired heater readback codes - type None
):
    n_rings = v_v.shape[0]
    # voltage and current from the same ring share one conversion edge.
    for n in range(n_rings):
        out_sampled[n] = 0
        # averaging mode accumulates both signals between successive conversion edges.
        if average:
            # sum sensed voltages over the readback window.
            st[n, 0] += v_v[n]
            # sum sensed currents over the same window.
            st[n, 1] += i_a[n]
            # count the ticks used by both readback means.
            st[n, 2] += 1.0
        # leave the accumulated analog values in place until the readback edge.
        if (k + 1) % period != 0:
            continue
        # use the interval's right boundary as the sample timestamp.
        s_tick = k + 1
        # an averaged sample needs a nonempty accumulation window.
        if average and st[n, 2] > 0.0:
            # divide both sums by the number of contributing ticks.
            v_read = st[n, 0] / st[n, 2]
            # divide the accumulated current by the number of included ticks.
            i_read = st[n, 1] / st[n, 2]
        else:
            # instantaneous mode samples the two current input values at the edge.
            v_read = v_v[n]
            i_read = i_a[n]
        st[n, 0] = 0.0
        # clear both sums and the count after conversion so windows do not overlap.
        st[n, 1] = 0.0
        st[n, 2] = 0.0
        zv = 0.0
        zi = 0.0
        # independent voltage and current noise draws are needed only for a noisy converter.
        if noise_codes > 0.0:
            zv, zi = rng.helper_normal_pair(key, n, s_tick, _SLOT_WHITE)
        # divide voltage by volts per code before adding noise in code units.
        cv = helper_round_to_unsigned_code(v_read / lsb_v + noise_codes * zv, code_max)
        # apply the current converter's own ampere-per-code scale.
        ci = helper_round_to_unsigned_code(i_read / lsb_i + noise_codes * zi, code_max)
        # pack current and voltage codes into separate bits and schedule delivery after the readback latency.
        ok = io_enqueue_delayed_value(fv, fr, fm, n, cv | (ci << _RB_I_SHIFT), s_tick + lat)
        # record FIFO overflow separately from a valid conversion.
        out_sampled[n] = 1 if ok else 2


# Batched `physics_heater_readback_tick_row` - (B, N) inputs - lsb_v, lsb_i, noise_codes, lat, key (B,).
# axes - B = simulated worlds, D = queue slots, N = rings or lanes.
@njit(cache=True)
def physics_heater_readback_tick(
    k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
    v_v: NDArray[np.float64],  # v_v = V_H (V) - measured heater voltage - type float64 ndarray, shape (B,N)
    i_a: NDArray[np.float64],  # i_a = I_H (A) - measured heater current - type float64 ndarray, shape (B,N)
    lsb_v: NDArray[np.float64],  # lsb_v = delta_V (V/code) - voltage per readback code - type float64 ndarray, shape (B,)
    lsb_i: NDArray[np.float64],  # lsb_i = delta_I (A/code) - current per readback code - type float64 ndarray, shape (B,)
    noise_codes: NDArray[np.float64],  # noise_codes = sigma_c (codes) - RMS readback noise per conversion - type float64 ndarray, shape (B,)
    period: int,  # period = n_period (ticks) - interval between conversions - type int scalar
    lat: NDArray[np.int64],  # lat = d_ADC (ticks) - conversion-to-release delay - type int64 ndarray, shape (B,)
    code_max: int,  # code_max = c_max (codes) - largest representable ADC or DAC code - type int scalar
    average: int,  # average = mean_enabled (1) - average electrical values across the sample interval - type int scalar
    key: NDArray[np.uint64],  # key = key (1) - counter-based random stream key - type uint64 ndarray, shape (B,)
    st: NDArray[np.float64],  # st = state (mixed units) - accumulated physical samples and count in the conversion window - type float64 ndarray, shape (B,N,3)
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (B,N,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (B,N,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (B,N,2)
    out_sampled: NDArray[np.int8],  # out_sampled = sampled (1) - zero between edges, one when queued and two on overflow - type int8 ndarray, shape (B,N)
) -> (
    None  # return = None - sample voltage and current and queue paired heater readback codes - type None
):
    # act on each world with its own readback calibration, noise and latency.
    for b in range(v_v.shape[0]):
        physics_heater_readback_tick_row(k, v_v[b], i_a[b], lsb_v[b], lsb_i[b], noise_codes[b], period, lat[b], code_max, average,
                          key[b], st[b], fv[b], fr[b], fm[b], out_sampled[b])


# Release ready readback samples - latest_v / latest_i (N,) are held, out_new (N,) marks a delivery.
# axes - D = queue slots, N = rings or lanes.
@njit(cache=True, _nrt=False)
def io_release_heater_readback_row(
    now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (N,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (N,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (N,2)
    latest_v: NDArray[np.int64],  # latest_v = c_V (codes) - most recent released voltage code - type int64 ndarray, shape (N,)
    latest_i: NDArray[np.int64],  # latest_i = c_I (codes) - most recent released current code - type int64 ndarray, shape (N,)
    out_new: NDArray[np.bool_],  # out_new = new (1) - a new code is available this edge - type bool ndarray, shape (N,)
) -> (
    None  # return = None - update the held voltage and current codes and their freshness - type None
):
    mask = (np.int64(1) << _RB_I_SHIFT) - 1         # the V-code bits of a FIFO entry
    # unpack each ring's readback when its hardware latency has elapsed.
    for n in range(fm.shape[0]):
        out_new[n] = False
        # drain all ready pairs so the final pair is the latest measurement.
        while True:
            ok, val, rel = io_release_ready_value(fv, fr, fm, n, now)
            # stop when the next pair is absent or its release time is in the future.
            if not ok:
                break
            # the low word holds voltage and the high word holds current from the same edge.
            latest_v[n] = val & mask
            latest_i[n] = val >> _RB_I_SHIFT
            out_new[n] = True


# Batched `io_release_heater_readback_row`.
# axes - B = simulated worlds, D = queue slots, N = rings or lanes.
@njit(cache=True)
def io_release_heater_readbacks(
    now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (B,N,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (B,N,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (B,N,2)
    latest_v: NDArray[np.int64],  # latest_v = c_V (codes) - most recent released voltage code - type int64 ndarray, shape (B,N)
    latest_i: NDArray[np.int64],  # latest_i = c_I (codes) - most recent released current code - type int64 ndarray, shape (B,N)
    out_new: NDArray[np.bool_],  # out_new = new (1) - a new code is available this edge - type bool ndarray, shape (B,N)
) -> (
    None  # return = None - update the held voltage and current codes and their freshness - type None
):
    # update each world's latest voltage and current pair independently.
    for b in range(fm.shape[0]):
        io_release_heater_readback_row(now, fv[b], fr[b], fm[b], latest_v[b], latest_i[b], out_new[b])
