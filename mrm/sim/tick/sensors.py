# Update the monitor, temperature, heater readback and error counter at each tick of this interval.
from __future__ import annotations

from numba import njit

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
    _declared_line_a,
)


# Update the monitor, temperature, heater readback and error counter at each tick of this interval.
@njit(cache=True, _nrt=False)
def io_sample_world_sensors(
    n_r, ring_float, out_r, n_l, out_rl, P, t_obs, world_float, mo_pw, assign, ring_to_line, ring_int,
    link_t, oma_sens, n_temp, ts_in, h, k, ring_bool, b, ring_int8, mo_lat, S, world_int, he_settle,
    bi_settle,
):
    # 15. [sense_in] form PD power, bus power, PD temperature, and the declared line's OMA and BER
    # compute BER once for the error counter and truth
    for n in range(n_r):
        ring_float[RF_P_PD, n] = out_r[optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER, n]
        pb = 0.0
        for l in range(n_l):
            pb += out_rl[optics.RING_LINE_OUTPUT_ROW_INPUT_POWER, n, l]
        ring_float[RF_P_BG, n] = pb
        po = P.th_pd_obs[n]
        ring_float[RF_T_PD, n] = t_obs[po] if po >= 0 else ring_float[RF_T_RING, n]
        # the ADC reference temperature (ring.monitor.adc_ref_site) - the package base at the end of the interval (a converter on its own die beside the PIC), or the ring's PD observer
        ring_float[RF_T_ADC, n] = (
            ring_float[RF_T_PD, n] if P.mo_adc_site == ADC_REF_MONITOR_PD else world_float[WF_T_BASE1]
        )
        # the PD dark current of the interval, once for the monitor and for truth (the same expression)
        ring_float[RF_I_DARK, n] = physics_photodiode_dark_current(
            mo_pw[PW_DARK_I0], ring_float[RF_T_PD, n], mo_pw[PW_DARK_T0], mo_pw[PW_DARK_EA]
        )
        dl = _declared_line_a(assign, ring_to_line, n_l, n)
        ring_int[RI_DECL, n] = dl
        oma = abs(
            out_rl[optics.RING_LINE_OUTPUT_ROW_LEVEL_ONE_BUS_OUTPUT_POWER, n, dl]
            - out_rl[optics.RING_LINE_OUTPUT_ROW_LEVEL_ZERO_BUS_OUTPUT_POWER, n, dl]
        )
        ring_float[RF_OMA, n] = oma
        ring_float[RF_BER, n] = physics_receiver_bit_error_probability(oma * link_t, oma_sens[n], P.dp_q_ref, P.dp_ber_floor)
    for i in range(n_temp):
        ts_in[i] = t_obs[P.th_temp_obs[i]]
    # 15. [sensors] sensors of each tick of the step - monitor, error counter, temperature sensors, heater
    # readback
    for j in range(h):
        kk = k + j
        if j > 0:
            # run per-tick data and sensors within a multi-tick step.
            # linearly interpolate monitor PD power between the previous and current step endpoints.
            # the auto guards bound detuning drift over h.
            fr_ = (j + 1.0) / h
            for n in range(n_r):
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
            for n in range(n_r):
                ring_int[RI_DP_ONES, n] += ring_int[RI_DP_N1, n]
                ring_int[RI_DP_BITS, n] += ring_int[RI_DP_NB, n]
        elif h > 1:
            fr_ = 1.0 / h
            for n in range(n_r):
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
        for n in range(n_r):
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
            for i in range(n_temp):
                if S.ts_sampled[b, i] == 2:
                    world_int[WI_TEMP_LOST] += 1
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
            for n in range(n_r):
                if ring_int8[R8_RB_SAMPLED, n] == 2:
                    world_int[WI_RB_LOST] += 1
        for n in range(n_r):
            ring_float[RF_BITS, n] += ring_int[RI_DP_NB, n]
    for n in range(n_r):
        ring_float[RF_PPD_PREV, n] = out_r[optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER, n]
    if h > 1:
        # DAC settle filters over the skipped ticks (quiescent - the targets are constant)
        electrical.physics_settling_over_idle_ticks(
            ring_float[RF_HE_UT], ring_float[RF_HE_YS], ring_float[RF_HE_YO], he_settle, P.dt, h - 1
        )
        electrical.physics_settling_over_idle_ticks(
            ring_float[RF_BI_VT], ring_float[RF_BI_YS], ring_float[RF_BI_YO], bi_settle, P.dt, h - 1
        )
