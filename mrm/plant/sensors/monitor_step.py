# Integrate photocurrent and form ADC samples in each world.
from __future__ import annotations

from numpy.typing import NDArray
from mrm.units import Q_E
from mrm.core.timing import io_enqueue_delayed_value
import math
import numba as nb
from mrm.core.timing import helper_next_schedule_edge
from numba import njit
import numpy as np
from mrm.core import rng
from mrm.plant.sensors.constants import (
    AFE_INTEGRATE_DUMP, AFE_RC, FAULT_ADC_DROP, FAULT_ADC_SATURATE, FAULT_ADC_STUCK, PR_ADC_UNIT, PR_BG,
    PR_GAIN_ERR, PR_IBASE, PR_INL_BOW, PR_OFFSET, PR_RESP, PW_A_TICK, PW_DARK_EA, PW_DARK_I0, PW_DARK_T0,
    PW_DNL, PW_DT, PW_GAIN_SCALE, PW_LSB, PW_MU, PW_S_TIA, PW_TEMPCO, PW_T_REF, SAMPLE_DROPPED,
    SAMPLE_FLAG_SHIFT, SAMPLE_INVALID, SAMPLE_OVERRANGE, _SF_ACC_I, _SF_ACC_TICKS, _SF_ACC_VAR_SHOT,
    _SF_ACC_VAR_TIA, _SF_DECAY, _SF_Y_SHOT, _SF_Y_SIGNAL, _SF_Y_TIA, _SI_LAST_CODE, _SI_PRIMED,
    _SLOT_FLICKER, _SLOT_FL_INIT, _SLOT_WHITE,
)
from mrm.plant.sensors.conversion import (
    physics_photodiode_dark_current, physics_quantize_adc_input,
)
from mrm.plant.sensors.flicker_state import (
    assembly_stationary_flicker_state, physics_update_flicker_poles,
)


# monitor kernels
# Integrate plant interval [k, k+1) for the N monitor channels of one world, then take, convert and queue the samples whose sample tick is k + 1.
# i_dark_in (N,), optional - the PD dark currents physics_photodiode_dark_current(pw[PW_DARK_I0], t_pd_k, pw[PW_DARK_T0], pw[PW_DARK_EA]) already computed by the caller (the engine shares them with Truth).
# inputs have shape (N,).
# p_pd_w (W) sums drop-port power over all lines and orders.
# p_bg_w (W) is the bus power used for background pickup.
# t_pd_k (K) is the monitor_pd observer temperature.
# t_adc_k (K) is the selected ADC reference-site temperature.
# MonitorHw.physics_converter_reference_temperature selects the PD observer or package base.
# pga_sel is a clipped int64 PGA index, and fault is an int8 FAULT_* mask.
# Parameters - pr (N, NPR), pw (NPW,), lat (ADC latency, ticks), phase (N,) sample phases (ticks, adc_mux), pga_gains (G,) (empty = gain 1), fl_coef (J, N_FLICKER_COEF) flicker coefficients (J = 0 - no flicker).
# Switches - afe_type (AFE_*), window_ticks W, period_ticks P (W <= P), code_max = 2^bits - 1, shot_on, stuck_flagged (a stuck converter marks its samples invalid), slot_base (counter-RNG slot offset of this bank).
# Keys (uint64) - key_adc (TIA + flicker, noise seed), key_shot (shot noise, noise seed), key_dnl (DNL, device seed - the thresholds are keyed by the ring's converter pr[n, PR_ADC_UNIT], so rings that share a converter share them).
# State - sf (N, NSF), si (N, NSI), fx/fc (N, J), FIFO fv/fr/fm (N, C) (mrm.core.timing).
# out_sampled (N,) int8 - 0 no sample, 1 sample queued, 2 sample lost because the FIFO was full.
# for an integrate-and-dump mean, accumulate S_k/2 and draw once at the sample.
# variance equals
# sum(S_k/2)*dt/(n*dt)^2.
# constant S gives S/(2*window_s).
# for an RC filter with mu = 1/tau, a = exp(-mu*dt), each tick adds variance (S*mu/4)*(1-a^2).
# carry the noise state across samples
# and decay its accumulated variance exactly.
# stationary variance is S/(4*tau).
# these updates use the filter's discrete covariance, rather than a guessed noise bandwidth.
# axes - A = gain settings, C = ten transition and noise coefficients, D = queue slots, F = flicker poles, N = rings or lanes.
@njit(cache=True, _nrt=False)
def physics_monitor_tick_row(
    k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
    p_pd_w: NDArray[np.float64],  # p_pd_w = P_PD (W) - optical power reaching the monitor diode - type float64 ndarray, shape (N,)
    p_bg_w: NDArray[np.float64],  # p_bg_w = P_bg (W) - background optical power before stray-light coupling - type float64 ndarray, shape (N,)
    t_pd_k: NDArray[np.float64],  # t_pd_k = T_PD (K) - photodiode temperature used for dark current - type float64 ndarray, shape (N,)
    t_adc_k: NDArray[np.float64],  # t_adc_k = T_ADC (K) - converter reference temperature used for gain drift - type float64 ndarray, shape (N,)
    pga_sel: NDArray[np.int64],  # pga_sel = i_g (1) - programmable amplifier gain index - type int64 ndarray, shape (N,)
    fault: NDArray[np.int8],  # fault = fault (1) - hardware fault bit mask - type int8 ndarray, shape (N,)
    pr: NDArray[np.float64],  # pr = p_ring (mixed units) - ring parameters for responsivity, background, baseline, gain, offset, bow and converter index - type float64 ndarray, shape (N,7)
    pw: NDArray[np.float64],  # pw = p_world (mixed units) - shared detector, noise, transfer and timing parameters - type float64 ndarray, shape (12,)
    lat: int,  # lat = d_ADC (ticks) - conversion-to-release delay - type int scalar
    phase: NDArray[np.int64],  # phase = k_phase (ticks) - per-ring sample phase within the converter period - type int64 ndarray, shape (N,)
    pga_gains: NDArray[np.float64],  # pga_gains = G (1) - available programmable analog gains - type float64 ndarray, shape (A,)
    fl_coef: NDArray[np.float64],  # fl_coef = F_j (mixed units) - transition, noise and stationary-start coefficients for each flicker pole - type float64 ndarray, shape (F,C)
    afe_type: int,  # afe_type = front_end (1) - analog converter front-end mode - type int scalar
    window_ticks: int,  # window_ticks = n_int (ticks) - duration of an integrating front-end window - type int scalar
    period_ticks: int,  # period_ticks = n_period (ticks) - interval between conversions - type int scalar
    code_max: int,  # code_max = c_max (codes) - largest representable ADC or DAC code - type int scalar
    shot_on: int,  # shot_on = enable_shot (1) - include detector shot noise - type int scalar
    stuck_flagged: int,  # stuck_flagged = flag_stuck (1) - mark repeated stuck-converter samples as invalid - type int scalar
    slot_base: int,  # slot_base = j_rng (1) - counter offset separating random draws - type int scalar
    key_adc: np.uint64,  # key_adc = key (1) - counter-based random stream key - type np.uint64
    key_shot: np.uint64,  # key_shot = key (1) - counter-based random stream key - type np.uint64
    key_dnl: np.uint64,  # key_dnl = key (1) - counter-based random stream key - type np.uint64
    sf: NDArray[np.float64],  # sf = s_float (mixed units) - current, noise variance and RC history by ring - type float64 ndarray, shape (N,8)
    si: NDArray[np.int64],  # si = s_int (mixed units) - initialization flag and most recent good code - type int64 ndarray, shape (N,2)
    fx: NDArray[np.float64],  # fx = x_j (channel units) - instantaneous noise state per pole - type float64 ndarray, shape (N,F)
    fc: NDArray[np.float64],  # fc = y_j (channel units) - filtered noise contribution per pole - type float64 ndarray, shape (N,F)
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (N,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (N,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (N,2)
    out_sampled: NDArray[np.int8],  # out_sampled = sampled (1) - zero between edges, one when queued and two on overflow - type int8 ndarray, shape (N,)
    i_dark_in: NDArray[np.float64] | None = None,  # i_dark_in = I_dark (A) - precomputed dark current at the monitor temperature - type float64 ndarray, shape (N,) or None
) -> (
    None  # return = None - advance analog state and enqueue each completed converter sample - type None
):
    n_rings = p_pd_w.shape[0]
    n_pga = pga_gains.shape[0]
    gain_scale = pw[PW_GAIN_SCALE]
    dark_reference_a = pw[PW_DARK_I0]
    dark_reference_k = pw[PW_DARK_T0]
    dark_activation_j = pw[PW_DARK_EA]
    tia_noise_psd_a2_per_hz = pw[PW_S_TIA]  # TIA white noise PSD, one-sided A^2/Hz
    rc_state_retention = pw[PW_A_TICK]  # rc - exp(-dt/tau)
    rc_decay_rate_per_s = pw[PW_MU]  # rc - 1/tau, 1/s
    tick_duration_s = pw[PW_DT]
    # squared amplitude retention gives retained variance, so its complement supplies the new noise variance fraction.
    rc_variance_injection_fraction = 1.0 - rc_state_retention * rc_state_retention
    # each ring integrates its own photocurrent over the interval ending at the next sample edge.
    for n in range(n_rings):
        out_sampled[n] = 0
        # responsivity converts collected light to current, including the configured fraction of background light.
        signal_current_a = gain_scale * pr[n, PR_RESP] * (p_pd_w[n] + pr[n, PR_BG] * p_bg_w[n])
        # evaluate dark current at this ring's temperature when no precomputed current was supplied.
        if i_dark_in is None:
            photodiode_dark_current_a = physics_photodiode_dark_current(
                dark_reference_a, t_pd_k[n], dark_reference_k, dark_activation_j
            )
        else:
            # reuse the supplied dark current to keep the optical and sensor calculations consistent.
            photodiode_dark_current_a = i_dark_in[n]
        # signal and dark carriers both reach the front end before baseline subtraction.
        total_current_a = signal_current_a + photodiode_dark_current_a
        # one-sided shot-noise PSD in A^2/Hz
        shot_noise_psd_a2_per_hz = (
            2.0 * Q_E * (abs(signal_current_a) + photodiode_dark_current_a) if shot_on else 0.0
        )
        sample_tick = helper_next_schedule_edge(k + 1, period_ticks, phase[n])  # next sample tick (>= k + 1)
        # initialize once so the RC channel starts at the present DC current.
        if si[n, _SI_PRIMED] == 0:
            sf[n, _SF_ACC_I] = 0.0
            sf[n, _SF_ACC_TICKS] = 0.0
            sf[n, _SF_Y_SIGNAL] = total_current_a  # rc - start in steady state
            sf[n, _SF_Y_SHOT] = 0.0
            sf[n, _SF_Y_TIA] = 0.0
            sf[n, _SF_DECAY] = 1.0
            if afe_type == AFE_RC:  # stationary start - accumulated variance = S/(4 tau)
                # initialize shot variance to its one-sided spectral density times the RC noise bandwidth, one quarter of the decay rate.
                sf[n, _SF_ACC_VAR_SHOT] = 0.25 * shot_noise_psd_a2_per_hz * rc_decay_rate_per_s
                # initialize amplifier variance using the same noise bandwidth and its own spectral density.
                sf[n, _SF_ACC_VAR_TIA] = 0.25 * tia_noise_psd_a2_per_hz * rc_decay_rate_per_s
            else:
                # an empty integration window has accumulated zero noise variance.
                sf[n, _SF_ACC_VAR_SHOT] = 0.0
                sf[n, _SF_ACC_VAR_TIA] = 0.0
            # initialize only the flicker poles included in this hardware configuration.
            if fl_coef.shape[0] > 0:
                # start flicker in steady state so reset does not create a quiet startup transient.
                assembly_stationary_flicker_state(key_adc, n, k, slot_base + _SLOT_FL_INIT, fl_coef, fx[n], fc[n])
            si[n, _SI_PRIMED] = 1
        # the integrating front end accumulates only intervals inside its acquisition window.
        if afe_type == AFE_INTEGRATE_DUMP:
            if k >= sample_tick - window_ticks:  # this interval is inside the window of the sample
                # sum current samples inside the measurement window for the eventual mean.
                sf[n, _SF_ACC_I] += total_current_a
                # accumulate half the one-sided shot spectrum before normalizing by the integration interval.
                sf[n, _SF_ACC_VAR_SHOT] += 0.5 * shot_noise_psd_a2_per_hz
                # accumulate the amplifier spectrum with the same one-sided normalization.
                sf[n, _SF_ACC_VAR_TIA] += 0.5 * tia_noise_psd_a2_per_hz
                # count the ticks that contribute to this window average.
                sf[n, _SF_ACC_TICKS] += 1.0
        else:
            # retain the old filtered current and add the complementary fraction of the held input current.
            sf[n, _SF_Y_SIGNAL] = (
                rc_state_retention * sf[n, _SF_Y_SIGNAL] + (1.0 - rc_state_retention) * total_current_a
            )  # exact for a ZOH input
            # multiply the previous sample's noise memory by one more tick of RC decay.
            sf[n, _SF_DECAY] *= rc_state_retention
            # decayed variance since the last sample - the discrete Gramian of the RC filter
            sf[n, _SF_ACC_VAR_SHOT] = (
                rc_state_retention * rc_state_retention * sf[n, _SF_ACC_VAR_SHOT]
                + 0.25 * shot_noise_psd_a2_per_hz * rc_decay_rate_per_s * rc_variance_injection_fraction
            )
            # attenuate the old amplifier variance by squared retention and add this tick's fresh noise variance.
            sf[n, _SF_ACC_VAR_TIA] = (
                rc_state_retention * rc_state_retention * sf[n, _SF_ACC_VAR_TIA]
                + 0.25 * tia_noise_psd_a2_per_hz * rc_decay_rate_per_s * rc_variance_injection_fraction
            )
        # between sample edges the analog state evolves but the ADC produces no code.
        if k + 1 != sample_tick:
            continue
        # take the sample - filtered_current_a is the front-end output current in A
        tia_noise_draw = rng.helper_normal_draw(key_adc, n, sample_tick, slot_base + _SLOT_WHITE)
        # shot noise draws use an independent stream so disabling them preserves the amplifier noise sequence.
        shot_noise_draw = rng.helper_normal_draw(key_shot, n, sample_tick, slot_base) if shot_on else 0.0
        # the integrating converter reports the mean of the completed window.
        if afe_type == AFE_INTEGRATE_DUMP:
            window_count = sf[n, _SF_ACC_TICKS]
            # guard the divisor when no ticks contributed to this window.
            if window_count < 1.0:
                window_count = 1.0
            # normalize by the number of contributing ticks so a constant input gives the same measured current.
            filtered_current_a = sf[n, _SF_ACC_I] / window_count
            # window-mean noise - Var = sum_k (S_k/2) dt / (m dt)^2 = acc / (m^2 dt)
            filtered_current_a += (
                math.sqrt(sf[n, _SF_ACC_VAR_SHOT] / (window_count * window_count * tick_duration_s))
                * shot_noise_draw
                + math.sqrt(sf[n, _SF_ACC_VAR_TIA] / (window_count * window_count * tick_duration_s))
                * tia_noise_draw
            )
            sf[n, _SF_ACC_I] = 0.0
            sf[n, _SF_ACC_VAR_SHOT] = 0.0
            sf[n, _SF_ACC_VAR_TIA] = 0.0
            sf[n, _SF_ACC_TICKS] = 0.0
        else:
            # the RC output retains the old noise sample and adds the independent noise accumulated since then.
            shot_current_a = (
                sf[n, _SF_DECAY] * sf[n, _SF_Y_SHOT] + math.sqrt(sf[n, _SF_ACC_VAR_SHOT]) * shot_noise_draw
            )
            # combine the decayed previous amplifier current with a Gaussian increment scaled by its accumulated RMS.
            tia_current_a = (
                sf[n, _SF_DECAY] * sf[n, _SF_Y_TIA] + math.sqrt(sf[n, _SF_ACC_VAR_TIA]) * tia_noise_draw
            )
            sf[n, _SF_Y_SHOT] = shot_current_a
            sf[n, _SF_Y_TIA] = tia_current_a
            sf[n, _SF_ACC_VAR_SHOT] = 0.0
            sf[n, _SF_ACC_VAR_TIA] = 0.0
            # reset the decay factor to one at the new sample origin.
            sf[n, _SF_DECAY] = 1.0
            # add the signal and both noise currents at the filter output.
            filtered_current_a = sf[n, _SF_Y_SIGNAL] + shot_current_a + tia_current_a
        # include low-frequency noise only when the hardware specifies flicker poles.
        if fl_coef.shape[0] > 0:
            # sum the filtered pole contributions at this conversion edge.
            filtered_current_a += physics_update_flicker_poles(
                key_adc, n, sample_tick, slot_base + _SLOT_FLICKER, fl_coef, fx[n], fc[n]
            )
        # subtract the analog baseline, select PGA gain, and convert to ADC codes
        filtered_current_a -= pr[n, PR_IBASE]
        pga_gain = 1.0
        # an empty gain table represents unity gain.
        if n_pga > 0:
            sel = pga_sel[n]
            # select the first physical gain setting for negative requests.
            if sel < 0:
                sel = 0
            # use the highest available gain when the requested setting exceeds the table.
            elif sel > n_pga - 1:
                # the largest valid selector is one below the number of gains.
                sel = n_pga - 1
            pga_gain = pga_gains[sel]
        reference_gain_factor = 1.0 + pw[PW_TEMPCO] * (
            t_adc_k[n] - pw[PW_T_REF]
        )  # reference drift with its temperature
        # convert filtered current to codes with the gain and reference correction, then add the code offset.
        ideal_code = (
            filtered_current_a * pga_gain / pw[PW_LSB] * (1.0 + pr[n, PR_GAIN_ERR]) / reference_gain_factor
            + pr[n, PR_OFFSET]
        )
        code, over = physics_quantize_adc_input(
            ideal_code,
            pr[n, PR_INL_BOW],
            pw[PW_DNL],
            code_max,
            key_dnl,
            np.int64(pr[n, PR_ADC_UNIT]),
            slot_base,
        )
        # preserve overrange independently of any subsequently injected converter fault.
        flags = SAMPLE_OVERRANGE if over else 0
        fault_n = fault[n]
        # a saturation fault forces the upper rail even if the signal is in range.
        if fault_n & FAULT_ADC_SATURATE:
            code = np.int64(code_max)
            # mark the forced upper rail as an overrange reading.
            flags |= SAMPLE_OVERRANGE
        # a set stuck-fault bit selects the previous good conversion.
        if fault_n & FAULT_ADC_STUCK:
            # the frozen converter reports its last good code - the clip state of the hidden conversion is not seen
            code = si[n, _SI_LAST_CODE]
            # stuck samples can be held silently or marked invalid according to the hardware configuration.
            flags = SAMPLE_INVALID if stuck_flagged else 0
        # a dropout records an invalid conversion for this sample edge.
        if fault_n & FAULT_ADC_DROP:
            # mark both invalidity and its cause so downstream logic can distinguish a dropped sample.
            flags |= SAMPLE_INVALID | SAMPLE_DROPPED
        # retain a new last-good code only if the converter produced a fresh reading.
        if not (fault_n & (FAULT_ADC_STUCK | FAULT_ADC_DROP)):
            si[n, _SI_LAST_CODE] = code
        # queue the sample for release at sample tick + ADC latency
        sample_queued = io_enqueue_delayed_value(
            fv, fr, fm, n, code | (np.int64(flags) << SAMPLE_FLAG_SHIFT), sample_tick + lat
        )
        # distinguish a queued sample from a full FIFO so the caller can report overflow.
        out_sampled[n] = 1 if sample_queued else 2


# Batched `physics_monitor_tick_row` - (B, N) inputs, pr (B, N, NPR), pw (B, NPW), lat (B,), fl_coef (B, J, N_FLICKER_COEF), keys (B,) uint64, state (B, ...).
# Sequential loop over b.
# axes - A = gain settings, B = simulated worlds, C = ten transition and noise coefficients, D = queue slots, F = flicker poles, N = rings or lanes.
@njit(cache=True)
def physics_monitor_bank_tick(
    k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
    p_pd_w: NDArray[np.float64],  # p_pd_w = P_PD (W) - optical power reaching the monitor diode - type float64 ndarray, shape (B,N)
    p_bg_w: NDArray[np.float64],  # p_bg_w = P_bg (W) - background optical power before stray-light coupling - type float64 ndarray, shape (B,N)
    t_pd_k: NDArray[np.float64],  # t_pd_k = T_PD (K) - photodiode temperature used for dark current - type float64 ndarray, shape (B,N)
    t_adc_k: NDArray[np.float64],  # t_adc_k = T_ADC (K) - converter reference temperature used for gain drift - type float64 ndarray, shape (B,N)
    pga_sel: NDArray[np.int64],  # pga_sel = i_g (1) - programmable amplifier gain index - type int64 ndarray, shape (B,N)
    fault: NDArray[np.int8],  # fault = fault (1) - hardware fault bit mask - type int8 ndarray, shape (B,N)
    pr: NDArray[np.float64],  # pr = p_ring (mixed units) - ring parameters for responsivity, background, baseline, gain, offset, bow and converter index - type float64 ndarray, shape (B,N,7)
    pw: NDArray[np.float64],  # pw = p_world (mixed units) - shared detector, noise, transfer and timing parameters - type float64 ndarray, shape (B,12)
    lat: NDArray[np.int64],  # lat = d_ADC (ticks) - conversion-to-release delay - type int64 ndarray, shape (B,)
    phase: NDArray[np.int64],  # phase = k_phase (ticks) - per-ring sample phase within the converter period - type int64 ndarray, shape (N,)
    pga_gains: NDArray[np.float64],  # pga_gains = G (1) - available programmable analog gains - type float64 ndarray, shape (A,)
    fl_coef: NDArray[np.float64],  # fl_coef = F_j (mixed units) - transition, noise and stationary-start coefficients for each flicker pole - type float64 ndarray, shape (B,F,C)
    afe_type: int,  # afe_type = front_end (1) - analog converter front-end mode - type int scalar
    window_ticks: int,  # window_ticks = n_int (ticks) - duration of an integrating front-end window - type int scalar
    period_ticks: int,  # period_ticks = n_period (ticks) - interval between conversions - type int scalar
    code_max: int,  # code_max = c_max (codes) - largest representable ADC or DAC code - type int scalar
    shot_on: int,  # shot_on = enable_shot (1) - include detector shot noise - type int scalar
    stuck_flagged: int,  # stuck_flagged = flag_stuck (1) - mark repeated stuck-converter samples as invalid - type int scalar
    slot_base: int,  # slot_base = j_rng (1) - counter offset separating random draws - type int scalar
    key_adc: NDArray[np.uint64],  # key_adc = key (1) - counter-based random stream key - type uint64 ndarray, shape (B,)
    key_shot: NDArray[np.uint64],  # key_shot = key (1) - counter-based random stream key - type uint64 ndarray, shape (B,)
    key_dnl: NDArray[np.uint64],  # key_dnl = key (1) - counter-based random stream key - type uint64 ndarray, shape (B,)
    sf: NDArray[np.float64],  # sf = s_float (mixed units) - current, noise variance and RC history by ring - type float64 ndarray, shape (B,N,8)
    si: NDArray[np.int64],  # si = s_int (mixed units) - initialization flag and most recent good code - type int64 ndarray, shape (B,N,2)
    fx: NDArray[np.float64],  # fx = x_j (channel units) - instantaneous noise state per pole - type float64 ndarray, shape (B,N,F)
    fc: NDArray[np.float64],  # fc = y_j (channel units) - filtered noise contribution per pole - type float64 ndarray, shape (B,N,F)
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (B,N,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (B,N,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (B,N,2)
    out_sampled: NDArray[np.int8],  # out_sampled = sampled (1) - zero between edges, one when queued and two on overflow - type int8 ndarray, shape (B,N)
) -> (
    None  # return = None - advance analog state and enqueue each completed converter sample - type None
):
    # independent worlds share the sample schedule and keep separate analog and queue state.
    for b in range(p_pd_w.shape[0]):
        physics_monitor_tick_row(k, p_pd_w[b], p_bg_w[b], t_pd_k[b], t_adc_k[b], pga_sel[b], fault[b], pr[b], pw[b],
                         lat[b], phase, pga_gains, fl_coef[b], afe_type, window_ticks, period_ticks, code_max,
                         shot_on, stuck_flagged, slot_base, key_adc[b], key_shot[b], key_dnl[b], sf[b], si[b],
                         fx[b], fc[b], fv[b], fr[b], fm[b], out_sampled[b])


# run physics_monitor_bank_tick with independent worlds in parallel.
# each draw depends only on its seed, stream, channel, sample tick, and slot.
# thread count does not alter results.
# axes - A = gain settings, B = simulated worlds, C = ten transition and noise coefficients, D = queue slots, F = flicker poles, N = rings or lanes.
@njit(cache=True, parallel=True)
def physics_parallel_monitor_bank_tick(
    k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
    p_pd_w: NDArray[np.float64],  # p_pd_w = P_PD (W) - optical power reaching the monitor diode - type float64 ndarray, shape (B,N)
    p_bg_w: NDArray[np.float64],  # p_bg_w = P_bg (W) - background optical power before stray-light coupling - type float64 ndarray, shape (B,N)
    t_pd_k: NDArray[np.float64],  # t_pd_k = T_PD (K) - photodiode temperature used for dark current - type float64 ndarray, shape (B,N)
    t_adc_k: NDArray[np.float64],  # t_adc_k = T_ADC (K) - converter reference temperature used for gain drift - type float64 ndarray, shape (B,N)
    pga_sel: NDArray[np.int64],  # pga_sel = i_g (1) - programmable amplifier gain index - type int64 ndarray, shape (B,N)
    fault: NDArray[np.int8],  # fault = fault (1) - hardware fault bit mask - type int8 ndarray, shape (B,N)
    pr: NDArray[np.float64],  # pr = p_ring (mixed units) - ring parameters for responsivity, background, baseline, gain, offset, bow and converter index - type float64 ndarray, shape (B,N,7)
    pw: NDArray[np.float64],  # pw = p_world (mixed units) - shared detector, noise, transfer and timing parameters - type float64 ndarray, shape (B,12)
    lat: NDArray[np.int64],  # lat = d_ADC (ticks) - conversion-to-release delay - type int64 ndarray, shape (B,)
    phase: NDArray[np.int64],  # phase = k_phase (ticks) - per-ring sample phase within the converter period - type int64 ndarray, shape (N,)
    pga_gains: NDArray[np.float64],  # pga_gains = G (1) - available programmable analog gains - type float64 ndarray, shape (A,)
    fl_coef: NDArray[np.float64],  # fl_coef = F_j (mixed units) - transition, noise and stationary-start coefficients for each flicker pole - type float64 ndarray, shape (B,F,C)
    afe_type: int,  # afe_type = front_end (1) - analog converter front-end mode - type int scalar
    window_ticks: int,  # window_ticks = n_int (ticks) - duration of an integrating front-end window - type int scalar
    period_ticks: int,  # period_ticks = n_period (ticks) - interval between conversions - type int scalar
    code_max: int,  # code_max = c_max (codes) - largest representable ADC or DAC code - type int scalar
    shot_on: int,  # shot_on = enable_shot (1) - include detector shot noise - type int scalar
    stuck_flagged: int,  # stuck_flagged = flag_stuck (1) - mark repeated stuck-converter samples as invalid - type int scalar
    slot_base: int,  # slot_base = j_rng (1) - counter offset separating random draws - type int scalar
    key_adc: NDArray[np.uint64],  # key_adc = key (1) - counter-based random stream key - type uint64 ndarray, shape (B,)
    key_shot: NDArray[np.uint64],  # key_shot = key (1) - counter-based random stream key - type uint64 ndarray, shape (B,)
    key_dnl: NDArray[np.uint64],  # key_dnl = key (1) - counter-based random stream key - type uint64 ndarray, shape (B,)
    sf: NDArray[np.float64],  # sf = s_float (mixed units) - current, noise variance and RC history by ring - type float64 ndarray, shape (B,N,8)
    si: NDArray[np.int64],  # si = s_int (mixed units) - initialization flag and most recent good code - type int64 ndarray, shape (B,N,2)
    fx: NDArray[np.float64],  # fx = x_j (channel units) - instantaneous noise state per pole - type float64 ndarray, shape (B,N,F)
    fc: NDArray[np.float64],  # fc = y_j (channel units) - filtered noise contribution per pole - type float64 ndarray, shape (B,N,F)
    fv: NDArray[np.int64],  # fv = c_fifo (codes) - pending packed conversions by channel and queue slot - type int64 ndarray, shape (B,N,D)
    fr: NDArray[np.int64],  # fr = k_due (ticks) - release edge for each queued conversion - type int64 ndarray, shape (B,N,D)
    fm: NDArray[np.int64],  # fm = q (1) - queue head and count for each channel - type int64 ndarray, shape (B,N,2)
    out_sampled: NDArray[np.int8],  # out_sampled = sampled (1) - zero between edges, one when queued and two on overflow - type int8 ndarray, shape (B,N)
) -> (
    None  # return = None - advance analog state and enqueue each completed converter sample - type None
):
    # each parallel iteration writes only its own world's measurement and noise history.
    for b in nb.prange(p_pd_w.shape[0]):
        physics_monitor_tick_row(k, p_pd_w[b], p_bg_w[b], t_pd_k[b], t_adc_k[b], pga_sel[b], fault[b], pr[b], pw[b],
                         lat[b], phase, pga_gains, fl_coef[b], afe_type, window_ticks, period_ticks, code_max,
                         shot_on, stuck_flagged, slot_base, key_adc[b], key_shot[b], key_dnl[b], sf[b], si[b],
                         fx[b], fc[b], fv[b], fr[b], fm[b], out_sampled[b])
