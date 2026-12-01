# Sample, quantize and deliver temperature sensor readings.
from __future__ import annotations

from numpy.typing import NDArray
from mrm.core.timing import io_release_ready_value
from mrm.core.timing import io_enqueue_delayed_value
from numba import njit
import numpy as np
from mrm.core import rng
from mrm.plant.sensors.constants import (
    _SLOT_FLICKER, _SLOT_FL_INIT, _SLOT_WHITE,
)
from mrm.plant.sensors.conversion import (
    helper_round_to_unsigned_code,
)
from mrm.plant.sensors.flicker_state import (
    assembly_stationary_flicker_state, physics_update_flicker_poles,
)


# temperature sensor kernels
# packed per-sensor float parameters, tp (B, S, NTP)
_TP_NOISE = 0        # white noise per sample, K rms (temp_sensors[].noise_rms_k)


_TP_RESOLUTION = 1   # quantization step, K (resolution_k)


_TP_OFFSET = 2       # offset, K (drawn per device)


_TP_GAIN_ERR = 3     # gain error, fraction (drawn per device)


_TP_SELF_HEAT = 4    # self-heating of the sensor, K


_TP_ZERO_K = 5       # temperature read by code 0, K


_TP_GAIN_REF_K = 6   # pivot of the gain error, K


NTP = 7              # number of _TP_* columns of the temperature-sensor parameters


# Integrate interval [k, k+1) for the S temperature sensors of one world, then take, convert and queue the samples whose sample tick (a multiple of the sensor's period) is k + 1.
# t_site_k (S,) - true temperature at the sensor site (K - ROM temp_sensor observer).
# a conversion averages the temperature over its whole sample period (boxcar - assumed for an integrating / sigma-delta sensor converter), then T_meas = T_gref + (1 + gain_err)(T_avg - T_gref) + offset + self_heating + noise + flicker, code = round((T_meas - T_zero) / resolution), clipped to the unsigned code range.
# noise - white, temp_sensors[].noise_rms_k per sample (one normal per sample - exact, dt-invariant) - flicker - OU set (fl_coef (S, J, N_FLICKER_COEF)).
# tp (S, NTP) - period (S,) and lat (S,) in ticks - code_max (S,).
# State st (S, 2) [sum of T over the window (K), ticks], fx/fc (S, J), primed (S,), FIFO (S, C).
# axes - C = ten transition and noise coefficients, D = queue slots, F = flicker poles, S = temperature sensors.
@njit(cache=True, _nrt=False, inline="always")
def physics_temperature_sensor_tick_row(
    k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
    t_site_k: NDArray[np.float64],  # t_site_k = T_site (K) - physical temperature at each installed sensor site - type float64 ndarray, shape (S,)
    tp: NDArray[np.float64],  # tp = p_T (mixed units) - sensor calibration, thermal offsets and noise parameters - type float64 ndarray, shape (S,7)
    period: NDArray[np.int64],  # period = n_period (ticks) - interval between conversions - type int64 ndarray, shape (S,)
    lat: NDArray[np.int64],  # lat = d_ADC (ticks) - conversion-to-release delay - type int64 ndarray, shape (S,)
    code_max: NDArray[np.int64],  # code_max = c_max (codes) - largest representable ADC or DAC code - type int64 ndarray, shape (S,)
    fl_coef: NDArray[np.float64],  # fl_coef = F_j (mixed units) - transition, noise and stationary-start coefficients for each flicker pole - type float64 ndarray, shape (S,F,C)
    key: np.uint64,  # key = key (1) - counter-based random stream key - type np.uint64
    st: NDArray[np.float64],  # st = state (mixed units) - accumulated physical samples and count in the conversion window - type float64 ndarray, shape (S,2)
    fx: NDArray[np.float64],  # fx = x_j (channel units) - instantaneous noise state per pole - type float64 ndarray, shape (S,F)
    fc: NDArray[np.float64],  # fc = y_j (channel units) - filtered noise contribution per pole - type float64 ndarray, shape (S,F)
    primed: NDArray[np.int64],  # primed = ready (1) - per-sensor analog initialization flag - type int64 ndarray, shape (S,)
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (S,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (S,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (S,2)
    out_sampled: NDArray[np.int8],  # out_sampled = sampled (1) - zero between edges, one when queued and two on overflow - type int8 ndarray, shape (S,)
) -> (
    None  # return = None - advance site averaging and queue temperature conversions - type None
):
    n_s = t_site_k.shape[0]
    # integrate each site's temperature on its own converter clock.
    for i in range(n_s):
        out_sampled[i] = 0
        # start the averaging window and initialize flicker only on its first tick.
        if primed[i] == 0:
            st[i, 0] = 0.0
            st[i, 1] = 0.0
            # a sensor without flicker poles needs no stochastic initial state.
            if fl_coef.shape[1] > 0:
                assembly_stationary_flicker_state(key, i, k, _SLOT_FL_INIT, fl_coef[i], fx[i], fc[i])
            primed[i] = 1
        # sum site temperatures over the current sensor window.
        st[i, 0] += t_site_k[i]
        # count contributing ticks for the temperature mean.
        st[i, 1] += 1.0
        # accumulate temperature until this sensor reaches its conversion edge.
        if (k + 1) % period[i] != 0:
            continue
        # stamp the conversion at the boundary after the integrated tick.
        s_tick = k + 1
        # divide the temperature sum by its sample count before resetting the window.
        t_avg = st[i, 0] / st[i, 1]
        st[i, 0] = 0.0
        st[i, 1] = 0.0
        # scale a standard normal draw by the sensor's RMS temperature noise.
        noise = tp[i, _TP_NOISE] * rng.helper_normal_draw(key, i, s_tick, _SLOT_WHITE)
        # add correlated low-frequency noise only for a configured pole bank.
        if fl_coef.shape[1] > 0:
            # add the summed low-frequency pole noise to the white temperature noise.
            noise += physics_update_flicker_poles(key, i, s_tick, _SLOT_FLICKER, fl_coef[i], fx[i], fc[i])
        gref = tp[i, _TP_GAIN_REF_K]
        # gain error pivots about the trim temperature before offset, self-heating and noise are added.
        t_meas = gref + (1.0 + tp[i, _TP_GAIN_ERR]) * (t_avg - gref) + tp[i, _TP_OFFSET] + tp[i, _TP_SELF_HEAT] + noise
        # measure the temperature above code zero in resolution steps, then round and clip to an unsigned code.
        # c is the unsigned temperature code after rounding and clipping.
        c = helper_round_to_unsigned_code((t_meas - tp[i, _TP_ZERO_K]) / tp[i, _TP_RESOLUTION], code_max[i])
        # queue the sample for its sampling tick plus the configured latency.
        ok = io_enqueue_delayed_value(fv, fr, fm, i, c, s_tick + lat[i])
        # distinguish successful conversion storage from a full FIFO.
        out_sampled[i] = 1 if ok else 2


# Batched `physics_temperature_sensor_tick_row` - t_site_k (B, S), tp (B, S, NTP), lat (B, S), fl_coef (B, S, J, N_FLICKER_COEF), key (B,).
# axes - B = simulated worlds, C = ten transition and noise coefficients, D = queue slots, F = flicker poles, S = temperature sensors.
@njit(cache=True)
def physics_temperature_sensor_tick(
    k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
    t_site_k: NDArray[np.float64],  # t_site_k = T_site (K) - physical temperature at each installed sensor site - type float64 ndarray, shape (B,S)
    tp: NDArray[np.float64],  # tp = p_T (mixed units) - sensor calibration, thermal offsets and noise parameters - type float64 ndarray, shape (B,S,7)
    period: NDArray[np.int64],  # period = n_period (ticks) - interval between conversions - type int64 ndarray, shape (S,)
    lat: NDArray[np.int64],  # lat = d_ADC (ticks) - conversion-to-release delay - type int64 ndarray, shape (B,S)
    code_max: NDArray[np.int64],  # code_max = c_max (codes) - largest representable ADC or DAC code - type int64 ndarray, shape (S,)
    fl_coef: NDArray[np.float64],  # fl_coef = F_j (mixed units) - transition, noise and stationary-start coefficients for each flicker pole - type float64 ndarray, shape (B,S,F,C)
    key: NDArray[np.uint64],  # key = key (1) - counter-based random stream key - type uint64 ndarray, shape (B,)
    st: NDArray[np.float64],  # st = state (mixed units) - accumulated physical samples and count in the conversion window - type float64 ndarray, shape (B,S,2)
    fx: NDArray[np.float64],  # fx = x_j (channel units) - instantaneous noise state per pole - type float64 ndarray, shape (B,S,F)
    fc: NDArray[np.float64],  # fc = y_j (channel units) - filtered noise contribution per pole - type float64 ndarray, shape (B,S,F)
    primed: NDArray[np.int64],  # primed = ready (1) - per-sensor analog initialization flag - type int64 ndarray, shape (B,S)
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (B,S,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (B,S,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (B,S,2)
    out_sampled: NDArray[np.int8],  # out_sampled = sampled (1) - zero between edges, one when queued and two on overflow - type int8 ndarray, shape (B,S)
) -> (
    None  # return = None - advance site averaging and queue temperature conversions - type None
):
    # each simulated device owns its temperature accumulators and pending samples.
    for b in range(t_site_k.shape[0]):
        physics_temperature_sensor_tick_row(k, t_site_k[b], tp[b], period, lat[b], code_max, fl_coef[b], key[b], st[b], fx[b], fc[b],
                      primed[b], fv[b], fr[b], fm[b], out_sampled[b])


# Release the temperature samples whose release tick is <= now.
# these are 'latest' channels - latest (S,) holds the last code, and out_new (S,) marks a delivery since the last call.
# axes - D = queue slots, S = temperature sensors.
@njit(cache=True, _nrt=False)
def io_release_temperature_row(
    now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (S,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (S,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (S,2)
    latest: NDArray[np.int64],  # latest = c_latest (codes) - most recently released converter code - type int64 ndarray, shape (S,)
    out_new: NDArray[np.bool_],  # out_new = new (1) - a new code is available this edge - type bool ndarray, shape (S,)
) -> (
    None  # return = None - release ready temperature codes and update freshness - type None
):
    # each sensor keeps its latest released code until another conversion is ready.
    for i in range(fm.shape[0]):
        out_new[i] = False
        # a single controller edge may release several queued conversions.
        while True:
            ok, val, rel = io_release_ready_value(fv, fr, fm, i, now)
            # stop when no more samples are due at this edge.
            if not ok:
                break
            latest[i] = val
            out_new[i] = True


# Batched `io_release_temperature_row`.
# axes - B = simulated worlds, D = queue slots, S = temperature sensors.
@njit(cache=True)
def io_release_temperature_samples(
    now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (B,S,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (B,S,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (B,S,2)
    latest: NDArray[np.int64],  # latest = c_latest (codes) - most recently released converter code - type int64 ndarray, shape (B,S)
    out_new: NDArray[np.bool_],  # out_new = new (1) - a new code is available this edge - type bool ndarray, shape (B,S)
) -> (
    None  # return = None - release ready temperature codes and update freshness - type None
):
    # release each device's temperature readbacks independently.
    for b in range(fm.shape[0]):
        io_release_temperature_row(now, fv[b], fr[b], fm[b], latest[b], out_new[b])
