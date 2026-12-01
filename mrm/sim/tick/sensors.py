# Update the monitor, temperature, heater readback and error counter at each tick of this interval.
from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

from mrm.plant import electrical, optics
from mrm.plant.datapath import (
    physics_accumulate_errors_from_ber_for_world,
    physics_receiver_bit_error_probability,
    physics_transmit_pattern_for_world,
)
from mrm.plant.sensing import (
    ADC_REF_MONITOR_PD,
    PW_DARK_EA,
    PW_DARK_I0,
    PW_DARK_T0,
    physics_heater_readback_tick_row,
    physics_monitor_tick_row,
    physics_photodiode_dark_current,
    physics_temperature_sensor_tick_row,
)
from mrm.sim.tick.layout import (
    KParams,
    KState,
    R8_FAULT,
    R8_MO_SAMPLED,
    R8_RB_SAMPLED,
    RB_DP_ON,
    RB_ERR_NEW,
    RF_BER,
    RF_BI_VT,
    RF_BI_YO,
    RF_BI_YS,
    RF_BITS,
    RF_DENS,
    RF_DP_LAM,
    RF_HE_I,
    RF_HE_UT,
    RF_HE_V,
    RF_HE_YO,
    RF_HE_YS,
    RF_I_DARK,
    RF_OMA,
    RF_P_BG,
    RF_P_PD,
    RF_PPD_PREV,
    RF_RHO,
    RF_T_ADC,
    RF_T_PD,
    RF_T_RING,
    RI_DECL,
    RI_DP_BITPOS,
    RI_DP_BITS,
    RI_DP_N1,
    RI_DP_NB,
    RI_DP_ONES,
    RI_PGA,
    WF_T_BASE1,
    WI_MON_FIFO_LOST,
    WI_RB_LOST,
    WI_TEMP_LOST,
)
from mrm.sim.tick.views import (
    _helper_select_declared_laser_line,
)


# sample optical, thermal and electrical sensors on their own clocks and update receiver error counts.
# axes - N = rings, L = laser lines, T = temperature sensors, O = thermal observers, Z = monitor parameters.
# axes - Y = ring output fields, M = ring-line output fields, R = one shared row or one per ring.
# axes - F = floating-point ring fields, I = integer ring fields, B = Boolean ring fields, H = byte fields.
@njit(cache=True, _nrt=False)
def io_sample_world_sensors(
    n_r: int,  # n_r = n_r (1) - number of physical rings - type int
    ring_float: NDArray[np.float64],  # ring_float = y (mixed units) - optical powers, temperatures, bit statistics and DAC states - type float64 ndarray, shape (F, N)
    out_r: NDArray[np.float64],  # out_r = out_r (mixed units) - optical output rows including total drop power - type float64 ndarray, shape (Y, N)
    n_l: int,  # n_l = n_l (1) - number of laser lines - type int
    out_rl: NDArray[np.float64],  # out_rl = out_rl (mixed units) - ring outputs at each laser wavelength - type float64 ndarray, shape (M, N, L)
    P: KParams,  # P = p (mixed units) - receiver, sensor timing and noise configuration - type KParams
    t_obs: NDArray[np.float64],  # t_obs = t_obs (K) - thermal observer temperatures at interval end - type float64 ndarray, shape (O,)
    world_float: NDArray[np.float64],  # world_float = w (mixed units) - world fields including the endpoint thermal background - type float64 ndarray, variable length
    mo_pw: NDArray[np.float64],  # mo_pw = mo_pw (mixed units) - monitor parameters including dark-current law - type float64 ndarray, shape (Z,)
    assign: NDArray[np.int64],  # assign = assign (1) - live transmitter laser assignment for each ring - type int64 ndarray, shape (N,)
    ring_to_line: NDArray[np.int64],  # ring_to_line = ring_to_line (1) - configured fallback laser assignment for each ring - type int64 ndarray, shape (N,)
    ring_int: NDArray[np.int64],  # ring_int = i (mixed units) - declared lines, PGA settings and pattern counters - type int64 ndarray, shape (I, N)
    link_t: float,  # link_t = link_t (1) - power transmission from chip output to receiver - type float
    oma_sens: NDArray[np.float64],  # oma_sens = oma_sens (W) - receiver modulation sensitivity at reference bit-error rate - type float64 ndarray, shape (N,)
    n_temp: int,  # n_temp = n_temp (1) - number of temperature sensors - type int
    ts_in: NDArray[np.float64],  # ts_in = ts_in (K) - scratch temperatures at sensor sites - type float64 ndarray, shape (T,)
    h: int,  # h = h (ticks) - number of plant ticks represented by this endpoint - type int
    k: int,  # k = k (ticks) - first plant tick in the scored interval - type int
    ring_bool: NDArray[np.bool_],  # ring_bool = flags (1) - active drivers and fresh error-count indicators - type bool ndarray, shape (B, N)
    b: int,  # b = b (1) - index of this simulated world - type int
    ring_int8: NDArray[np.int8],  # ring_int8 = f (1) - sensor fault bits and sample status codes - type int8 ndarray, shape (H, N)
    mo_lat: int,  # mo_lat = mo_lat (ticks) - monitor ADC pipeline latency - type int
    S: KState,  # S = s (mixed units) - sensor histories and FIFOs for each world - type KState
    world_int: NDArray[np.int64],  # world_int = counts (1) - accumulated FIFO losses for each sensor family - type int64 ndarray, variable length
    he_settle: NDArray[np.float64],  # he_settle = tau (s) - settling time constants - type float64 ndarray, shape (R,)
    bi_settle: NDArray[np.float64],  # bi_settle = bi_settle (s) - settling time constants - type float64 ndarray, shape (R,)
) -> None:  # return = None (1) - advances sensors, queues, lost-sample counts and bit statistics through the interval - type None
    # 15. [sense_in] form PD power, bus power, PD temperature, and the declared line's OMA and BER
    # compute BER once for the error counter and truth
    for n in range(n_r):
        ring_float[RF_P_PD, n] = out_r[optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER, n]
        pb = 0.0
        # add the input power of every laser to obtain the ring’s optical background.
        for l in range(n_l):
            pb += out_rl[optics.RING_LINE_OUTPUT_ROW_INPUT_POWER, n, l]
        ring_float[RF_P_BG, n] = pb
        po = P.th_pd_obs[n]
        # use the ring temperature when no dedicated photodiode observer was configured.
        ring_float[RF_T_PD, n] = t_obs[po] if po >= 0 else ring_float[RF_T_RING, n]
        # the ADC reference temperature (ring.monitor.adc_ref_site) - the package base at the end of the interval (a converter on its own die beside the PIC), or the ring's PD observer
        ring_float[RF_T_ADC, n] = (
            ring_float[RF_T_PD, n] if P.mo_adc_site == ADC_REF_MONITOR_PD else world_float[WF_T_BASE1]
        )
        # the PD dark current of the interval, once for the monitor and for truth (the same expression)
        ring_float[RF_I_DARK, n] = physics_photodiode_dark_current(
            mo_pw[PW_DARK_I0], ring_float[RF_T_PD, n], mo_pw[PW_DARK_T0], mo_pw[PW_DARK_EA]
        )
        dl = _helper_select_declared_laser_line(assign, ring_to_line, n_l, n)
        ring_int[RI_DECL, n] = dl
        # OMA is the magnitude of the difference in output power between one and zero on the assigned laser.
        oma = abs(
            out_rl[optics.RING_LINE_OUTPUT_ROW_LEVEL_ONE_BUS_OUTPUT_POWER, n, dl]
            - out_rl[optics.RING_LINE_OUTPUT_ROW_LEVEL_ZERO_BUS_OUTPUT_POWER, n, dl]
        )
        ring_float[RF_OMA, n] = oma
        # propagate chip-output OMA through the link before comparing it with the receiver’s sensitivity.
        ring_float[RF_BER, n] = physics_receiver_bit_error_probability(oma * link_t, oma_sens[n], P.dp_q_ref, P.dp_ber_floor)
    # each temperature sensor samples its configured thermal observation site.
    for i in range(n_temp):
        ts_in[i] = t_obs[P.th_temp_obs[i]]
    # 15. [sensors] sensors of each tick of the step - monitor, error counter, temperature sensors, heater
    # readback
    for j in range(h):
        # advance each sensor at its actual integer tick, even during a longer thermal step.
        kk = k + j
        # the input stage generated the first tick’s traffic, so only later ticks need fresh pattern bits.
        if j > 0:
            # run per-tick data and sensors within a multi-tick step.
            # linearly interpolate monitor PD power between the previous and current step endpoints.
            # the auto guards bound detuning drift over h.
            fr_ = (j + 1.0) / h
            # interpolate each ring’s monitor power at the sample time within the interval.
            for n in range(n_r):
                # add the elapsed fraction of the drop-power change to the previous endpoint.
                ring_float[RF_P_PD, n] = ring_float[RF_PPD_PREV, n] + fr_ * (
                    out_r[optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER, n]
                    - ring_float[RF_PPD_PREV, n]
                )
            physics_transmit_pattern_for_world(
                kk,
                P.dp_mode,
                P.dp_bpt_i,
                P.dp_bpt_f,
                ring_float[RF_DENS],
                ring_bool[RB_DP_ON],
                P.dp_words,
                P.dp_pre,
                P.dp_period,
                P.dp_key_pat[b],
                ring_int[RI_DP_BITPOS],
                ring_int[RI_DP_N1],
                ring_int[RI_DP_NB],
                ring_float[RF_RHO],
            )
            # include the additional pattern bits generated on this tick in the interval counts.
            for n in range(n_r):
                ring_int[RI_DP_ONES, n] += ring_int[RI_DP_N1, n]
                ring_int[RI_DP_BITS, n] += ring_int[RI_DP_NB, n]
        elif h > 1:
            # the first tick already has traffic, but its photodiode sample still needs interpolation.
            # the first tick ends one tick into the interval, at fraction 1/h.
            fr_ = 1.0 / h
            # each ring supplies its own starting and ending drop power.
            for n in range(n_r):
                # add the elapsed fraction of the drop-power change to the previous endpoint.
                ring_float[RF_P_PD, n] = ring_float[RF_PPD_PREV, n] + fr_ * (
                    out_r[optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER, n]
                    - ring_float[RF_PPD_PREV, n]
                )
        physics_monitor_tick_row(
            kk,
            ring_float[RF_P_PD],
            ring_float[RF_P_BG],
            ring_float[RF_T_PD],
            ring_float[RF_T_ADC],
            ring_int[RI_PGA],
            ring_int8[R8_FAULT],
            P.mo_pr[b],
            P.mo_pw[b],
            mo_lat,
            P.mo_phase,
            P.mo_pga,
            P.mo_fl[b],
            P.mo_afe,
            P.mo_win,
            P.mo_period,
            P.mo_cmax,
            P.mo_shot,
            P.mo_stuck,
            P.mo_slot,
            P.mo_key_adc[b],
            P.mo_key_shot[b],
            P.mo_key_dnl[b],
            S.mo_sf[b],
            S.mo_si[b],
            S.mo_fx[b],
            S.mo_fc[b],
            S.mo_fv[b],
            S.mo_fr[b],
            S.mo_fm[b],
            ring_int8[R8_MO_SAMPLED],
            ring_float[RF_I_DARK],
        )
        # count missing monitor samples separately for every ring.
        for n in range(n_r):
            # status two marks a sample the full monitor FIFO could not accept.
            if ring_int8[R8_MO_SAMPLED, n] == 2:  # 2 - lost to a full FIFO
                world_int[WI_MON_FIFO_LOST] += 1
        physics_accumulate_errors_from_ber_for_world(
            kk,
            ring_float[RF_BER],
            ring_int[RI_DP_NB],
            P.dp_err_period,
            P.dp_err_lat[b],
            P.dp_key_dp[b],
            ring_float[RF_DP_LAM],
            S.dp_fv[b],
            S.dp_fr[b],
            S.dp_fm[b],
            ring_bool[RB_ERR_NEW],
        )
        # temperature sampling requires at least one configured thermal sensor.
        if n_temp > 0:
            physics_temperature_sensor_tick_row(
                kk,
                ts_in,
                P.ts_tp[b],
                P.ts_period,
                P.ts_lat[b],
                P.ts_cmax,
                P.ts_fl[b],
                P.ts_key[b],
                S.ts_st[b],
                S.ts_fx[b],
                S.ts_fc[b],
                S.ts_primed[b],
                S.ts_fv[b],
                S.ts_fr[b],
                S.ts_fm[b],
                S.ts_sampled[b],
            )
            # accumulate overflow losses across all temperature sensor queues.
            for i in range(n_temp):
                # a full FIFO reports status two for the omitted temperature sample.
                if S.ts_sampled[b, i] == 2:
                    world_int[WI_TEMP_LOST] += 1
        # heater voltage and current are sampled only when readback is enabled.
        if P.rb_on != 0:
            physics_heater_readback_tick_row(
                kk,
                ring_float[RF_HE_V],
                ring_float[RF_HE_I],
                P.rb_lsb_v[b],
                P.rb_lsb_i[b],
                P.rb_noise[b],
                P.rb_period,
                P.rb_lat[b],
                P.rb_cmax,
                P.rb_avg,
                P.rb_key[b],
                S.rb_st[b],
                S.rb_fv[b],
                S.rb_fr[b],
                S.rb_fm[b],
                ring_int8[R8_RB_SAMPLED],
            )
            # count dropped readback samples at the affected rings.
            for n in range(n_r):
                # status two means the readback FIFO could not accept this measurement.
                if ring_int8[R8_RB_SAMPLED, n] == 2:
                    world_int[WI_RB_LOST] += 1
        # accumulate the bit count represented by this individual sensor tick.
        for n in range(n_r):
            ring_float[RF_BITS, n] += ring_int[RI_DP_NB, n]
    # save the endpoint drop power as the initial value of the next interpolation.
    for n in range(n_r):
        ring_float[RF_PPD_PREV, n] = out_r[optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER, n]
    # a multi-tick thermal step leaves h - 1 idle DAC updates after the first modeled update.
    if h > 1:
        # DAC settle filters over the skipped ticks (quiescent - the targets are constant)
        electrical.physics_settling_over_idle_ticks(
            ring_float[RF_HE_UT], ring_float[RF_HE_YS], ring_float[RF_HE_YO], he_settle, P.dt, h - 1
        )
        electrical.physics_settling_over_idle_ticks(
            ring_float[RF_BI_VT], ring_float[RF_BI_YS], ring_float[RF_BI_YO], bi_settle, P.dt, h - 1
        )
