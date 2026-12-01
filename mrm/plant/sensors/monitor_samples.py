# Deliver completed monitor samples and predict level statistics for the bit sampler.
from __future__ import annotations

from numpy.typing import NDArray
from mrm.units import Q_E
from mrm.core.timing import io_release_ready_value
import math
from numba import njit
import numpy as np
from mrm.plant.sensors.constants import (
    PR_BG, PR_GAIN_ERR, PR_IBASE, PR_OFFSET, PR_RESP, PW_DARK_EA, PW_DARK_I0, PW_DARK_T0, PW_GAIN_SCALE,
    PW_LSB, PW_S_TIA, PW_TEMPCO, PW_T_REF, SAMPLE_CODE_MASK, SAMPLE_DROPPED, SAMPLE_FLAG_SHIFT,
    SAMPLE_INVALID, SAMPLE_OVERRANGE,
)
from mrm.plant.sensors.conversion import (
    physics_photodiode_dark_current,
)


# release one world's ready monitor samples before a controller update.
# release tick equals sample tick plus lat.
# out_samples and out_ticks have shape (N, M).
# each ring's first out_count entries are valid and ordered by sample tick.
# later entries are zero.
# latest holds the previous code until at least one non-dropped sample arrives.
# out_valid is false if any released sample was invalid, including a dropped or flagged stuck sample.
# out_over marks clipping or forced saturation among non-dropped samples.
# out_new marks at least one delivered code.
# these flags describe this release, not the held latest value's full history.
# if more than M codes arrive, keep the newest M and return the number discarded.
# this can occur when the caller releases less often than its declared period.
# a dropped conversion does not supply a code.
# axes - D = queue slots, M = released sample slots, N = rings or lanes.
@njit(cache=True, _nrt=False)
def io_release_monitor_row(
    now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    lat: int,  # lat = d_ADC (ticks) - conversion-to-release delay - type int scalar
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (N,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (N,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (N,2)
    out_samples: NDArray[np.int64],  # out_samples = c (codes) - newly released conversion values - type int64 ndarray, shape (N,M)
    out_ticks: NDArray[np.int64],  # out_ticks = k_sample (ticks) - acquisition timestamps of released codes - type int64 ndarray, shape (N,M)
    out_count: NDArray[np.int64],  # out_count = n_sample (samples) - occupied slots in each released window - type int64 ndarray, shape (N,)
    latest: NDArray[np.int64],  # latest = c_latest (codes) - most recently released converter code - type int64 ndarray, shape (N,)
    out_valid: NDArray[np.bool_],  # out_valid = valid (1) - no invalid sample was released on this edge - type bool ndarray, shape (N,)
    out_over: NDArray[np.bool_],  # out_over = over (1) - overrange occurred on a released conversion - type bool ndarray, shape (N,)
    out_new: NDArray[np.bool_],  # out_new = new (1) - a new code is available this edge - type bool ndarray, shape (N,)
) -> (
    int  # return = n_lost (samples) - released codes discarded because the output sample window was full - type int scalar
):
    n_rings = fm.shape[0]
    sample_capacity = out_samples.shape[1]
    discarded_samples = 0
    # release conversions independently so each ring retains its own valid and overrange history.
    for n in range(n_rings):
        sample_count = 0
        valid = True
        over = False
        # drain ready entries in order until the next conversion is still in flight.
        while True:
            sample_ready, packed_sample, release_tick = io_release_ready_value(fv, fr, fm, n, now)
            # a future or empty FIFO head means no further sample can be released at this edge.
            if not sample_ready:
                break
            # the high bits store conversion flags and the low bits store the ADC code.
            flags = packed_sample >> SAMPLE_FLAG_SHIFT
            code = packed_sample & SAMPLE_CODE_MASK
            # an invalid conversion clears the release validity flag even if its held code is retained.
            if flags & SAMPLE_INVALID:
                valid = False
            if flags & SAMPLE_DROPPED:      # a lost sample - no code and no clip flag reach the controller
                continue
            # remember whether any retained sample reached a rail.
            if flags & SAMPLE_OVERRANGE:
                over = True
            # a full output window retains the newest conversions.
            if sample_count == sample_capacity:
                # discard the oldest code and timestamp together to keep the two arrays aligned.
                for m in range(sample_capacity - 1):
                    # move the surviving entries one place toward the head.
                    out_samples[n, m] = out_samples[n, m + 1]
                    out_ticks[n, m] = out_ticks[n, m + 1]
                # reserve the final slot for the newly released sample.
                sample_count = sample_capacity - 1
                discarded_samples += 1
            out_samples[n, sample_count] = code
            # subtract converter latency to recover the physical sample edge from the release edge.
            out_ticks[n, sample_count] = release_tick - lat
            sample_count += 1
        # clear unused slots so old samples cannot be mistaken for new conversions.
        for m in range(sample_count, sample_capacity):
            out_samples[n, m] = 0
            out_ticks[n, m] = 0
        out_count[n] = sample_count
        # preserve the held code when no conversion survived the drop filter.
        if sample_count > 0:
            # the final occupied slot holds the newest retained code at this edge.
            latest[n] = out_samples[n, sample_count - 1]
        out_valid[n] = valid
        out_over[n] = over
        out_new[n] = sample_count > 0
    return discarded_samples


# Batched `io_release_monitor_row` (lat (B,)).
# returns the total number of samples lost to the M limit.
# axes - B = simulated worlds, D = queue slots, M = released sample slots, N = rings or lanes.
@njit(cache=True)
def io_release_monitor_samples(
    now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    lat: NDArray[np.int64],  # lat = d_ADC (ticks) - conversion-to-release delay - type int64 ndarray, shape (B,)
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (B,N,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (B,N,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (B,N,2)
    out_samples: NDArray[np.int64],  # out_samples = c (codes) - newly released conversion values - type int64 ndarray, shape (B,N,M)
    out_ticks: NDArray[np.int64],  # out_ticks = k_sample (ticks) - acquisition timestamps of released codes - type int64 ndarray, shape (B,N,M)
    out_count: NDArray[np.int64],  # out_count = n_sample (samples) - occupied slots in each released window - type int64 ndarray, shape (B,N)
    latest: NDArray[np.int64],  # latest = c_latest (codes) - most recently released converter code - type int64 ndarray, shape (B,N)
    out_valid: NDArray[np.bool_],  # out_valid = valid (1) - no invalid sample was released on this edge - type bool ndarray, shape (B,N)
    out_over: NDArray[np.bool_],  # out_over = over (1) - overrange occurred on a released conversion - type bool ndarray, shape (B,N)
    out_new: NDArray[np.bool_],  # out_new = new (1) - a new code is available this edge - type bool ndarray, shape (B,N)
) -> (
    int  # return = n_lost (samples) - released codes discarded because the output sample window was full - type int scalar
):
    lost = 0
    # sum window overflows across independent worlds.
    for b in range(fm.shape[0]):
        lost += io_release_monitor_row(now, lat[b], fv[b], fr[b], fm[b], out_samples[b], out_ticks[b], out_count[b],
                                    latest[b], out_valid[b], out_over[b], out_new[b])
    return lost


# Ideal monitor codes of the two NRZ levels and their noise, for a bit-rate sampler (the bit statistics).
# mu_x = the ADC transfer of i_x = gain_scale R (P_x + f_bg P_bus) + i_d (without quantization, INL or DNL) -
# sigma_x^2 = (2 q (i_sig,x + i_d) [shot_on] + S_tia) / (4 tau_s) in A^2 - the exact variance of an instantaneous
# sample of white noise through a single-pole sampler front end of time constant tau_s (= 1/(2 pi f_3dB) - 1/(4 tau) is the noise bandwidth of one pole), converted to codes with the same gain as mu.
# tau_s is a property of the sampler hardware (datapath.bitstat_bw_hz), not of the plant step.
# Flicker is not included (it is far slower than one bit-statistics window).
# S_tia is the monitor's input noise density pw[PW_S_TIA] unless s_tia_a2_per_hz >= 0 is given - a bit-rate front end is a different, wider-band amplifier (its noise density is assumed, no data).
# rin_per_hz (1/Hz) is one-sided laser relative-intensity noise and defaults to zero.
# it adds (gain_scale*R*P_x)^2*RIN/(4*tau_s) at the sampler bandwidth.
# per-tick laser RIN changes levels only at the tick rate.
# the bit-rate sampler sees the RIN band up to its own bandwidth.
# exclude background light from this term.
# axes - A = gain settings, N = rings or lanes.
@njit(cache=True, _nrt=False)
def physics_monitor_level_statistics_row(
    p1_w: NDArray[np.float64],  # p1_w = P_1 (W) - drop power at data level one - type float64 ndarray, shape (N,)
    p0_w: NDArray[np.float64],  # p0_w = P_0 (W) - drop power at data level zero - type float64 ndarray, shape (N,)
    p_bg_w: NDArray[np.float64],  # p_bg_w = P_bg (W) - background optical power before stray-light coupling - type float64 ndarray, shape (N,)
    t_pd_k: NDArray[np.float64],  # t_pd_k = T_PD (K) - photodiode temperature used for dark current - type float64 ndarray, shape (N,)
    t_adc_k: NDArray[np.float64],  # t_adc_k = T_ADC (K) - converter reference temperature used for gain drift - type float64 ndarray, shape (N,)
    pga_sel: NDArray[np.int64],  # pga_sel = i_g (1) - programmable amplifier gain index - type int64 ndarray, shape (N,)
    pr: NDArray[np.float64],  # pr = p_ring (mixed units) - ring parameters for responsivity, background, baseline, gain, offset, bow and converter index - type float64 ndarray, shape (N,7)
    pw: NDArray[np.float64],  # pw = p_world (mixed units) - shared detector, noise, transfer and timing parameters - type float64 ndarray, shape (12,)
    pga_gains: NDArray[np.float64],  # pga_gains = G (1) - available programmable analog gains - type float64 ndarray, shape (A,)
    shot_on: int,  # shot_on = enable_shot (1) - include detector shot noise - type int scalar
    tau_s: float,  # tau_s = tau (s) - first-order analog front-end time constant - type float scalar
    out_mu1: NDArray[np.float64],  # out_mu1 = mu_1 (codes) - mean sampled code at level one - type float64 ndarray, shape (N,)
    out_mu0: NDArray[np.float64],  # out_mu0 = mu_0 (codes) - mean sampled code at level zero - type float64 ndarray, shape (N,)
    out_sig1: NDArray[np.float64],  # out_sig1 = sigma_1 (codes) - RMS sample noise at level one - type float64 ndarray, shape (N,)
    out_sig0: NDArray[np.float64],  # out_sig0 = sigma_0 (codes) - RMS sample noise at level zero - type float64 ndarray, shape (N,)
    s_tia_a2_per_hz: float = -1.0,  # s_tia_a2_per_hz = S_TIA (A^2/Hz) - one-sided amplifier noise density or negative hardware-default selector - type float scalar
    rin_per_hz: float = 0.0,  # rin_per_hz = S_RIN (1/Hz) - relative laser intensity noise density - type float scalar
) -> (
    None  # return = None - write the mean and RMS code spread for both data levels - type None
):
    n_rings = p1_w.shape[0]
    n_pga = pga_gains.shape[0]
    # a negative noise override selects the calibrated amplifier floor.
    tia_noise_psd_a2_per_hz = pw[PW_S_TIA] if s_tia_a2_per_hz < 0.0 else s_tia_a2_per_hz
    # each ring has its own gain, background, reference temperature and optical powers.
    for n in range(n_rings):
        pga_gain = 1.0
        # leave gain at unity when there is no programmable amplifier.
        if n_pga > 0:
            sel = pga_sel[n]
            # use the lowest gain for negative selector codes.
            if sel < 0:
                sel = 0
            # cap the selector at the last available gain.
            elif sel > n_pga - 1:
                # gain indices start at zero.
                sel = n_pga - 1
            pga_gain = pga_gains[sel]
        # reference drift changes how many codes correspond to a given current.
        reference_gain_factor = 1.0 + pw[PW_TEMPCO] * (t_adc_k[n] - pw[PW_T_REF])
        # convert amperes to codes using the programmed gain and LSB, including gain error and reference drift.
        codes_per_ampere = pga_gain / pw[PW_LSB] * (1.0 + pr[n, PR_GAIN_ERR]) / reference_gain_factor
        photodiode_dark_current_a = physics_photodiode_dark_current(pw[PW_DARK_I0], t_pd_k[n], pw[PW_DARK_T0], pw[PW_DARK_EA])
        # evaluate each level separately because its current determines both mean and shot noise.
        for data_level in range(2):
            # select the optical power associated with the current binary data level.
            drop_power_w = p1_w[n] if data_level == 0 else p0_w[n]
            # background light contributes to detector current at both levels.
            signal_current_a = pw[PW_GAIN_SCALE] * pr[n, PR_RESP] * (drop_power_w + pr[n, PR_BG] * p_bg_w[n])
            # subtract baseline current from signal plus dark current before applying conversion gain and code offset.
            mean_code = (
                signal_current_a + photodiode_dark_current_a - pr[n, PR_IBASE]
            ) * codes_per_ampere + pr[n, PR_OFFSET]
            # independent amplifier and shot noise add in power spectral density.
            total_noise_psd_a2_per_hz = tia_noise_psd_a2_per_hz + (
                2.0 * Q_E * (abs(signal_current_a) + photodiode_dark_current_a) if shot_on else 0.0
            )
            # add laser intensity noise only when a positive relative noise density is configured.
            if rin_per_hz > 0.0:
                # relative intensity fluctuations multiply the current from the modulated optical line.
                line_photocurrent_a = pw[PW_GAIN_SCALE] * pr[n, PR_RESP] * drop_power_w
                # fractional intensity-noise density becomes current-noise density when multiplied by squared line photocurrent.
                total_noise_psd_a2_per_hz += line_photocurrent_a * line_photocurrent_a * rin_per_hz
            # convert equivalent current variance over the observation bandwidth to RMS ADC codes.
            code_noise_sigma = (
                math.sqrt(total_noise_psd_a2_per_hz / (4.0 * tau_s)) * abs(codes_per_ampere)
                if tau_s > 0.0
                else 0.0
            )
            # store the mean and spread under the matching binary data level.
            if data_level == 0:
                out_mu1[n] = mean_code
                out_sig1[n] = code_noise_sigma
            else:
                # retain the low-level moments separately for eye and bit-statistics estimates.
                out_mu0[n] = mean_code
                out_sig0[n] = code_noise_sigma
