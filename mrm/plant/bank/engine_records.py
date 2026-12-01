# Build the constant and mutable buffers for a batch of simulated devices.
from __future__ import annotations

import numpy as np
from mrm.control.api import fast_action_size, fast_observation_size
from mrm.core import rng
from mrm.core.timing import helper_delay_queue_capacity
from mrm.plant import electrical, optics, phase, selfheat, sensing, thermal
from mrm.plant.bank.arrays import (
    packing_contiguous_kernel_array, packing_ring_parameter_matrix, packing_world_parameter_vector,
    helper_per_ring_index,
)
from mrm.plant.datapath import PATTERN_PRBS, PRBS_TABLE_MAX_K, DatapathHw, cache_prbs_count_table
from mrm.plant.io import helper_command_queue_capacity
from mrm.plant.laser import LaserHw
from mrm.plant.plant import Plant, DEFAULT_SH_DT_MAX_K
from mrm.sim import kernel
from mrm.sim.metrics import N_TR, MetricsState, RecordSet
from mrm.units import C0


# build
# pack module parameters, allocate state, and size queues for the declared timing.
# KParams holds constants.
# KState holds mutable arrays and scratch space.
# keep these field names aligned with mrm.sim.state_spec.
# each array must be writeable and C-contiguous to reuse the compiled engine.
def assembly_engine_records(
    plant: Plant,  # plant = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    au_max_pow: int,  # au_max_pow = j_max (1) - largest base-two exponent of a thermal step length in ticks - type int scalar
) -> (
    None  # return = None - pack engine parameters and allocate state and work arrays - type None
):
    pp, spec, sysm = plant.pp, plant.spec, plant.sys
    B, N, L = plant.B, plant.N, plant.L
    dt = plant.dt
    nseeds = rng.batch_seeds(plant.noise_seed, B)
    sseeds = rng.batch_seeds(plant.scenario_seed, B)
    plant._nseeds, plant._sseeds = nseeds, sseeds
    # phase / junction
    # pack optics and junction tables once so the tick loop reads contiguous parameters.
    phase_prm = phase.PhaseParams.packing_ring_phase_parameters(pp)
    plant.phase = phase_prm
    # self-heating rows (mrm.plant.optics.packing_build_self_heating_optical_state), one per world.
    # the bus segment transmissions are constants of the world (mrm.plant.phase equation 6), every other row entry is rewritten by the kernel
    if int(pp.flags.optics_model):
        raise ValueError("TCMT is archived - use exact ring optics")
    method = "exact"
    # converting carrier frequency to vacuum wavelength sets the inputs for the absorption bounds.
    lam0 = C0 / np.asarray(pp.laser.line_freq_hz, float)
    bus_t2 = phase.physics_bus_segment_power_transmission(pp)
    rows = []
    # allocate one independent packed optical row per device realization.
    for b in range(B):
        rows.append(
            optics.packing_build_self_heating_optical_state(
                np.zeros(L),
                np.zeros((N, L)),
                np.full((N, L), 1e-3),
                np.full((N, L), 1e-4),
                np.full((N, L), 0.99),
                np.full((N, L), 1e-13),
                np.full((N, L), 0.5),
                lam0[b],
                np.full(N, 300.0),
                np.full(N, 7e-11),
                0.0,
                bus_order=np.asarray(pp.layout.bus_order),
                bus_t2=bus_t2[b],
                bus_t2_out=1.0,
                rb=np.asarray(pp.optics.backscatter_rb[b]),
                nrz={
                    "p1": np.full(N, 0.5),
                    "phi1": np.zeros((N, L)),
                    "a1": np.full((N, L), 0.99),
                    "eta1": np.full((N, L), 0.5),
                },
                method=method,
                m_orders=int(pp.optics.tcmt_orders),
            )
        )
    # extend the packed optical storage with columns used by the compiled engine.
    packed_f0, packed_i = kernel.extend_selfheat_rows(
        np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows])
    )
    plant._packed_f0 = packed_f0
    # actuator paths
    heater_prm = electrical.HeaterDriverParams.assembly_driver_from_plant(pp)
    bias_prm = electrical.BiasDacParams.assembly_bias_from_plant(pp)
    plant.heater_params, plant.bias_params = heater_prm, bias_prm
    # sensors
    mon_hw = sensing.MonitorHw.assembly_monitor_from_plant(pp)
    # keep the Python hardware record for interpreting monitor output and timings.
    plant.monitor_hw = mon_hw
    temp_hw = sensing.TempSensorsHw.assembly_temperature_hardware_from_plant(pp)
    plant.temp_hw = temp_hw
    rb_on = bool(getattr(pp.heater, "readback_present", False))
    # an absent readback channel needs no analog acquisition hardware.
    rb_hw = sensing.ReadbackHw.assembly_readback_from_plant(pp) if rb_on else None
    plant.readback_hw = rb_hw
    # derive traffic clocks and error statistics from the realized device and link settings.
    dp_hw = DatapathHw.assembly_datapath_from_preset(pp)
    plant.datapath_hw = dp_hw
    # only short PRBS periods are tabulated for exact pattern counting.
    if dp_hw.mode == PATTERN_PRBS and dp_hw.prbs_k <= PRBS_TABLE_MAX_K:
        words, pre, prbs_period = cache_prbs_count_table(dp_hw.prbs_k)
    else:
        # a zero period tells the traffic kernel to use the non-tabulated model.
        words, pre, prbs_period = np.zeros(1, np.int64), np.zeros(2, np.int64), 0
    las_hw = LaserHw.assembly_laser_from_preset(pp)
    plant.laser_hw = las_hw
    # scenario
    sysm_agg = tuple(sysm.src_names[i] for i in sysm.aggressor_src)
    # compile disturbances into time-indexed arrays shared by the tick kernels.
    scen_arr = plant.scenario.compile(
        dt_s=dt, n_rings=N, n_lines=L, batch=B, seed=plant.scenario_seed, aggressor_sites=sysm_agg
    )
    plant.scen_arrays = scen_arr
    # thermal coefficient tables — the exact first-order hold for a step of h = 2^p ticks, p = 0 ..
    # au_max_pow (the fixed policy uses p = 0 only. the auto policy steps by powers of two)
    tabs = [sysm.physics_linear_hold_coefficients(dt * (1 << p)) for p in range(au_max_pow + 1)]
    th_a = np.ascontiguousarray(np.stack([t[0] for t in tabs], axis=1))
    th_c0 = np.ascontiguousarray(np.stack([t[1] for t in tabs], axis=1))
    th_c1 = np.ascontiguousarray(np.stack([t[2] for t in tabs], axis=1))
    # controller edges / periods
    period = int(spec.period_ticks)
    pop = period + int(spec.tick_jitter_ticks)
    plant._pop_period = pop
    # metrics
    lam_line = np.asarray(pp.optics.lambda_line_m, float)
    fwhm_m = lam_line**2 * np.asarray(pp.optics.fwhm_hz, float) / C0
    fsr_m = lam_line**2 * np.asarray(pp.optics.fsr_hz, float) / C0
    # histograms consume storage per device and per ring.
    hist = plant._histogram
    if hist is None:
        # limit automatic histogram allocation to small banks unless explicitly requested.
        hist = B * N <= 1024
    metrics_st = MetricsState.build(
        plant.metrics_spec,
        B,
        N,
        dt,
        fwhm_max_m=float(np.max(fwhm_m)),
        fsr_max_m=float(np.max(fsr_m)),
        code_lo=int(heater_prm.code_lo),
        code_hi=int(heater_prm.code_hi),
        histogram=hist,
    )
    plant.metrics_state = metrics_st
    rec = RecordSet.build(plant._record_specs, B, N, max(plant._record_ticks, 0))
    plant.records_state = rec
    # self-heating numerics
    n_outer_auto = 1
    # precompute endpoint weights for each allowed power-of-two substep duration.
    if au_max_pow > 0:
        n_outer_auto = (
            2  # Gauss-Seidel sweeps make the lagged cross-ring heating implicit over a long substep
        )
    oracle_pts = int(plant.metrics_spec.oracle_points)
    u64 = np.uint64
    # constant arrays (KParams)
    # field prefixes — ph_/jt_ phase and junction table, sh_ self-heating, las_ laser, dp_ data path, drv_ data driver, bi_ bias DAC, he_ heater DAC, th_ thermal, mo_ monitor, ts_ temperature sensors, rb_ heater readback, sc_ scenario, mp_ metrics, au_ auto substep.
    # Meanings and units — mrm/sim/state_spec.py (docs/VARIABLES.md).
    P = kernel.KParams(
        # sizes, timing, controller interface
        n_rings=N,
        n_lines=L,
        dt=dt,
        self_heating=int(pp.flags.self_heating),
        use_tcmt=int(pp.flags.optics_model),
        m_orders=int(pp.optics.tcmt_orders),
        period=period,
        phase=int(spec.phase_ticks),
        jitter=int(spec.tick_jitter_ticks),
        key_sched=packing_contiguous_kernel_array([rng.stream_key(int(s), int(rng.Stream.SCHEDULE)) for s in nseeds], u64),
        ctrl_latency=int(plant.controller_latency_ticks),
        reset_protocol=int(pp.timing.reset_protocol),
        ramp_ticks=int(pp.timing.reset_ramp_ticks),
        bias_ctrl=int(spec.bindings.get("tx.bias") == "controller"),
        policy=int(plant.substep_policy == "auto"),
        fast_on=int(plant._fast_on),
        schedule=int(spec.schedule == "round_robin"),
        # phase model and junction table
        ph_ring=packing_contiguous_kernel_array(phase_prm.ring),
        jt_grid=packing_contiguous_kernel_array(phase_prm.grid),
        jt_dn=packing_contiguous_kernel_array(phase_prm.dneff),
        jt_al=packing_contiguous_kernel_array(phase_prm.alpha_fca),
        jt_c=packing_contiguous_kernel_array(phase_prm.capacitance),
        jt_rs=packing_contiguous_kernel_array(phase_prm.r_series),
        jt_cum=packing_contiguous_kernel_array(kernel.cumulative_capacitance(phase_prm.grid, phase_prm.capacitance)),
        # optics and self-heating solve
        selfheat_int=packing_contiguous_kernel_array(packed_i, np.int64),
        bus_order=packing_contiguous_kernel_array(pp.layout.bus_order, np.int64),
        ring_to_line=packing_contiguous_kernel_array(pp.layout.ring_to_line, np.int64),
        fwhm_hz=packing_ring_parameter_matrix(pp.optics.fwhm_hz, B, N),
        z_opt_self=packing_ring_parameter_matrix(thermal.physics_self_heating_dc_gain_k_per_w(sysm), B, N),
        dt_max_k=float(DEFAULT_SH_DT_MAX_K),
        sh_max_iter=selfheat.DEFAULT_MAX_ITER,
        sh_tol=float(plant.sh_tol_k),
        sh_n_outer=1,
        # laser lines
        las_f0=packing_contiguous_kernel_array(las_hw.f0_hz),
        las_p0=packing_contiguous_kernel_array(las_hw.p0_w),
        las_frate=packing_contiguous_kernel_array(las_hw.f_rate_hz_per_s),
        las_prate=packing_contiguous_kernel_array(las_hw.p_rate_per_s),
        las_frw=packing_contiguous_kernel_array(las_hw.f_rw_hz_per_rt_s),
        las_prw=packing_contiguous_kernel_array(las_hw.p_rw_per_rt_s),
        las_rho_f=packing_world_parameter_vector(las_hw.rho_f, B),
        las_rho_p=packing_world_parameter_vector(las_hw.rho_p, B),
        las_rin=packing_world_parameter_vector(las_hw.rin_per_hz, B),
        las_module=packing_contiguous_kernel_array(las_hw.lines.source_laser, np.int64),
        las_nmod=int(las_hw.lines.helper_source_module_count),
        las_grid_s=float(las_hw.grid_s),
        las_depth=int(las_hw.depth),
        las_tcomp=float(plant.scenario.time_compression),
        las_key_drift=packing_contiguous_kernel_array([rng.stream_key(int(s), int(rng.Stream.LASER_DRIFT)) for s in sseeds], u64),
        las_key_rin=packing_contiguous_kernel_array([rng.stream_key(int(s), int(rng.Stream.LASER_RIN)) for s in nseeds], u64),
        las_tune_lsb=float(las_hw.tune_lsb_hz),
        las_input_t=packing_world_parameter_vector(pp.laser.input_transmission, B),
        # data path (ones count, bit statistics, BER and error counter) and the data driver
        # the data path needs pattern timing and independent streams for bits and error counts.
        dp_mode=int(dp_hw.mode),
        dp_bpt_i=int(dp_hw.bpt_i),
        dp_bpt_f=float(dp_hw.bpt_f),
        dp_words=packing_contiguous_kernel_array(words, np.int64),
        dp_pre=packing_contiguous_kernel_array(pre, np.int64),
        dp_period=int(prbs_period),
        dp_key_pat=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "pattern"), u64),
        dp_key_dp=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "datapath"), u64),
        dp_link_t=packing_world_parameter_vector(dp_hw.link_t, B),
        dp_oma_sens=packing_ring_parameter_matrix(dp_hw.oma_sens_w, B, N),
        dp_q_ref=float(dp_hw.q_ref),
        dp_ber_floor=float(dp_hw.ber_floor),
        dp_err_period=int(dp_hw.error_period_ticks),
        dp_err_lat=packing_world_parameter_vector(dp_hw.error_latency_ticks, B, np.int64),
        dp_win_bits=int(dp_hw.window_bits),
        dp_bs_tau=float(dp_hw.bitstat_tau_s),
        dp_bs_stia=(
            -1.0 if dp_hw.bitstat_noise_a_per_rt_hz is None else float(dp_hw.bitstat_noise_a_per_rt_hz) ** 2
        ),
        dp_rin=packing_world_parameter_vector(pp.laser.rin_per_hz, B),
        drv_swing=packing_ring_parameter_matrix(np.nan_to_num(np.asarray(pp.datapath.swing_pp_v, float)), B, N),
        drv_level=packing_world_parameter_vector(pp.datapath.level_convention, B, np.int64),
        dp_bitrate=packing_world_parameter_vector(np.nan_to_num(np.asarray(pp.datapath.bitrate_hz, float)), B),
        drv_r_out=packing_world_parameter_vector(
            np.nan_to_num(np.asarray(pp.datapath.driver_output_resistance_ohm, float)), B
        ),
        drv_p_static=packing_world_parameter_vector(np.nan_to_num(np.asarray(pp.datapath.driver_static_power_w, float)), B),
        drv_e_tr=packing_world_parameter_vector(
            np.nan_to_num(np.asarray(pp.datapath.driver_energy_per_transition_j, float)), B
        ),
        # bias DAC
        bi_bits=int(bias_prm.bits),
        bi_bit_err=packing_contiguous_kernel_array(np.broadcast_to(bias_prm.bit_err_lsb, (B, N, bias_prm.bit_err_lsb.shape[-1]))),
        # bias nonlinearity and slew determine the actual junction voltage reached from a code.
        bi_bow=packing_ring_parameter_matrix(bias_prm.inl_bow_lsb, B, N),
        bi_vmin=packing_ring_parameter_matrix(bias_prm.v_min_v, B, N),
        bi_vmax=packing_ring_parameter_matrix(bias_prm.v_max_v, B, N),
        bi_lat=packing_world_parameter_vector(bias_prm.latency_ticks, B, np.int64),
        bi_min_upd=int(bias_prm.min_update_ticks),
        bi_noise_per=int(bias_prm.noise_period_ticks),
        bi_noise=packing_ring_parameter_matrix(bias_prm.noise_rms_codes, B, N),
        bi_slew=packing_ring_parameter_matrix(bias_prm.slew_v_per_s, B, N),
        bi_settle=packing_ring_parameter_matrix(bias_prm.settle_tau_s, B, N),
        bi_key=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "dac_bias"), u64),
        # heater DAC and driver
        he_law=packing_world_parameter_vector(heater_prm.law, B, np.int64),
        he_bits=int(heater_prm.bits),
        he_bit_err=packing_contiguous_kernel_array(
            np.broadcast_to(heater_prm.bit_err_lsb, (B, N, heater_prm.bit_err_lsb.shape[-1]))
        ),
        he_bow=packing_ring_parameter_matrix(heater_prm.inl_bow_lsb, B, N),
        he_lo=int(heater_prm.code_lo),
        he_hi=int(heater_prm.code_hi),
        he_lat=packing_world_parameter_vector(heater_prm.latency_ticks, B, np.int64),
        he_min_upd=int(heater_prm.min_update_ticks),
        he_slew=packing_ring_parameter_matrix(heater_prm.slew_u_per_s, B, N),
        he_settle=packing_ring_parameter_matrix(heater_prm.settle_tau_s, B, N),
        he_r0=packing_ring_parameter_matrix(heater_prm.r_cold_ohm, B, N),
        he_alpha=packing_ring_parameter_matrix(heater_prm.tcr_per_k, B, N),
        he_t0=packing_ring_parameter_matrix(heater_prm.tcr_ref_k, B, N),
        he_vfs=packing_ring_parameter_matrix(heater_prm.v_full_scale_v, B, N),
        he_ifs=packing_ring_parameter_matrix(heater_prm.i_full_scale_a, B, N),
        he_pfs=packing_ring_parameter_matrix(heater_prm.p_full_scale_w, B, N),
        he_vcomp=packing_ring_parameter_matrix(heater_prm.compliance_v, B, N),
        he_pmax=packing_world_parameter_vector(heater_prm.supply_power_max_w, B),
        he_imax=packing_world_parameter_vector(heater_prm.supply_current_max_a, B),
        # thermal system (exact hold coefficients per step length, source/observer index maps)
        th_a=packing_contiguous_kernel_array(th_a),
        th_c0=packing_contiguous_kernel_array(th_c0),
        th_c1=packing_contiguous_kernel_array(th_c1),
        # lag indices map each heat source to its target observer before the time integration.
        th_lag_src=packing_contiguous_kernel_array(sysm.lag_src, np.int64),
        th_lag_obs=packing_contiguous_kernel_array(sysm.lag_obs, np.int64),
        th_lag_kind=packing_contiguous_kernel_array(sysm.lag_kind, np.int64),
        th_opt_lags=packing_contiguous_kernel_array(sysm.opt_lags, np.int64),
        th_obs_ptr=packing_contiguous_kernel_array(sysm.obs_ptr, np.int64),
        th_src_ring=packing_contiguous_kernel_array(sysm.src_ring, np.int64),
        th_ring_obs=packing_contiguous_kernel_array(sysm.ring_obs, np.int64),
        th_heater_obs=packing_contiguous_kernel_array(sysm.heater_obs, np.int64),
        th_heater_src=packing_contiguous_kernel_array(sysm.heater_src, np.int64),
        th_wg_src=packing_contiguous_kernel_array(sysm.wg_src, np.int64),
        th_junction_src=packing_contiguous_kernel_array(helper_per_ring_index(sysm.junction_src, N), np.int64),
        th_driver_src=packing_contiguous_kernel_array(helper_per_ring_index(sysm.driver_src, N), np.int64),
        th_agg_src=packing_contiguous_kernel_array(sysm.aggressor_src, np.int64),
        th_pd_obs=packing_contiguous_kernel_array(helper_per_ring_index(sysm.pd_obs, N), np.int64),
        th_temp_obs=packing_contiguous_kernel_array(sysm.temp_obs, np.int64),
        th_src_scale=packing_contiguous_kernel_array(np.ones(sysm.helper_source_count)),  # normal runs use the fitted thermal gain for every source
        # monitor PD, AFE and ADC
        mo_pr=packing_contiguous_kernel_array(mon_hw.pr),
        mo_pw=packing_contiguous_kernel_array(mon_hw.pw),
        mo_lat=packing_world_parameter_vector(mon_hw.latency_ticks, B, np.int64),
        mo_phase=packing_contiguous_kernel_array(mon_hw.phase, np.int64),
        mo_pga=packing_contiguous_kernel_array(mon_hw.pga_gains),
        # filter coefficients and noise keys define the monitor’s analog acquisition path.
        mo_fl=packing_contiguous_kernel_array(mon_hw.fl_coef),
        mo_afe=int(mon_hw.afe_type),
        mo_win=int(mon_hw.window_ticks),
        mo_period=int(mon_hw.period_ticks),
        mo_cmax=int(mon_hw.code_max),
        mo_shot=int(mon_hw.shot_on),
        mo_stuck=int(mon_hw.stuck_flagged),
        mo_slot=int(mon_hw.slot_base),
        mo_key_adc=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, mon_hw.stream), u64),
        mo_key_shot=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "shot_noise"), u64),
        mo_key_dnl=packing_contiguous_kernel_array(
            sensing.assembly_sensor_stream_keys(
                mon_hw.device_seeds if mon_hw.device_seeds is not None else np.zeros(B, np.int64),
                B,
                mon_hw.stream + "_dnl",
            ),
            u64,
        ),
        mo_adc_site=int(mon_hw.adc_ref_site),
        # temperature sensors
        ts_tp=packing_contiguous_kernel_array(temp_hw.tp),
        ts_period=packing_contiguous_kernel_array(temp_hw.period_ticks, np.int64),
        # each installed temperature sensor has its own sampling and delivery times.
        ts_lat=packing_contiguous_kernel_array(temp_hw.latency_ticks, np.int64),
        ts_cmax=packing_contiguous_kernel_array(temp_hw.code_max, np.int64),
        ts_fl=packing_contiguous_kernel_array(temp_hw.fl_coef),
        ts_key=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "adc_temp"), u64),
        # heater readback (placeholders when absent)
        rb_on=int(rb_on),
        rb_lsb_v=packing_world_parameter_vector(rb_hw.lsb_v if rb_on else 1.0, B),
        rb_lsb_i=packing_world_parameter_vector(rb_hw.lsb_i if rb_on else 1.0, B),
        rb_noise=packing_world_parameter_vector(rb_hw.noise_codes if rb_on else 0.0, B),
        rb_period=int(rb_hw.period_ticks if rb_on else 1),
        rb_lat=packing_world_parameter_vector(rb_hw.latency_ticks if rb_on else 0, B, np.int64),
        rb_cmax=int(rb_hw.code_max if rb_on else 1),
        rb_avg=int(rb_hw.average if rb_on else 0),
        rb_key=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "adc_readback"), u64),
        # scenario signals
        sc_comp=float(scen_arr.compression),
        # precompiled signal records turn scenario time into applied disturbances.
        sc_sig_i=packing_contiguous_kernel_array(scen_arr.sig_i64, np.int64),
        sc_sig_f=packing_contiguous_kernel_array(scen_arr.sig_f64),
        sc_def=packing_contiguous_kernel_array(scen_arr.elem_default),
        sc_comp_i=packing_contiguous_kernel_array(scen_arr.comp_i64, np.int64),
        sc_comp_f=packing_contiguous_kernel_array(scen_arr.comp_f64),
        sc_tab=packing_contiguous_kernel_array(scen_arr.tab_f64),
        sc_keys=packing_contiguous_kernel_array(scen_arr.keys, np.uint64),
        # channel maps, metrics, records, oracle, auto substep
        obs_map=packing_contiguous_kernel_array(plant.maps.obs_map, np.int64),
        act_map=packing_contiguous_kernel_array(plant.maps.act_map, np.int64),
        mp_f=packing_contiguous_kernel_array(metrics_st.mpf),
        mp_i=packing_contiguous_kernel_array(metrics_st.mpi, np.int64),
        assign_mode=int(plant.metrics_spec.assignment_mode),
        wrong_window=float(plant.metrics_spec.wrong_line_window_fwhm),
        # scoring may sample the ideal modulation amplitude less often than the plant advances.
        oracle_period=int(max(1, plant.metrics_spec.oracle_period_ticks)),
        oracle_on=int(plant._oracle_on),
        rec_i=packing_contiguous_kernel_array(rec.rec_i, np.int64),
        lock_ref_mode=int(plant.metrics_spec.lock_reference_mode),
        au_max_pow=int(au_max_pow),
        au_max_det=float(pp.timing.max_detuning_step_m),
        au_pabs_tol=0.01,
        au_n_outer=int(n_outer_auto),
    )
    plant.P = P
    # state arrays (KState)
    S_ = int(temp_hw.S)
    mon_cap = helper_delay_queue_capacity(int(mon_hw.latency_ticks.max()), mon_hw.period_ticks, pop)
    ts_cap = max(
        [
            helper_delay_queue_capacity(int(temp_hw.latency_ticks[:, i].max()), int(temp_hw.period_ticks[i]), pop)
            for i in range(S_)
        ]
        or [1]
    )
    # disabled readback uses a one-slot buffer to preserve the compiled state layout.
    rb_cap = helper_delay_queue_capacity(int(rb_hw.latency_ticks.max()), rb_hw.period_ticks, pop) if rb_on else 1
    dp_cap = helper_delay_queue_capacity(int(dp_hw.error_latency_ticks.max()), max(dp_hw.error_period_ticks, 1), pop)
    J = mon_hw.fl_coef.shape[1]
    # each temperature channel has its own filter coefficients and dynamical state.
    JT = temp_hw.fl_coef.shape[2]
    M = int(spec.samples_per_step)
    A = max(plant.maps.act_size, 1)
    # commands are pushed once per edge.
    # with a tick jitter of J ticks two edges can be period - J apart
    pcap = helper_command_queue_capacity(plant.controller_latency_ticks, max(period - int(spec.tick_jitter_ticks), 1))
    nlm = L + int(las_hw.lines.helper_source_module_count)
    plant._caps = {"monitor": mon_cap, "temp": ts_cap, "readback": rb_cap, "errors": dp_cap, "pipeline": pcap}
    S = kernel.KState(
        # per-ring and per-world state blocks (rows named by state_spec — RF_*, RI_*, ...)
        ring_float=np.zeros((B, kernel.NRF, N)),
        ring_int=np.zeros((B, kernel.NRI, N), np.int64),
        ring_int8=np.zeros((B, kernel.NR8, N), np.int8),
        ring_bool=np.zeros((B, kernel.NRB, N), np.bool_),
        world_int=np.zeros((B, kernel.NWI), np.int64),
        world_float=np.zeros((B, kernel.NWF)),
        line_float=np.zeros((B, kernel.NLF, L)),
        # laser drift cache, error-count FIFO, DAC latency FIFOs
        las_cache_j=np.full((B, 1), -1, np.int64),
        las_wlo=np.zeros((B, 2, nlm)),
        las_whi=np.zeros((B, 2, nlm)),
        dp_fv=np.zeros((B, N, dp_cap), np.int64),
        dp_fr=np.zeros((B, N, dp_cap), np.int64),
        dp_fm=np.zeros((B, N, 2), np.int64),
        bi_fifo=np.zeros((B, N, bias_prm.fifo_depth), np.int64),
        he_fifo=np.zeros((B, N, heater_prm.fifo_depth), np.int64),
        # thermal lag states and observers, self-heating rows, junction scratch
        th_x=sysm.helper_zero_state(B),
        # observer temperature combines the base temperature with the lag state contributions.
        th_t_obs=np.zeros((B, sysm.helper_observer_count)),
        th_g=np.zeros((B, sysm.helper_observer_count)),
        th_u0=np.zeros((B, sysm.helper_source_count)),
        th_u1=np.zeros((B, sysm.helper_source_count)),
        selfheat_float=packed_f0.copy(),
        junction=np.zeros((B, 3, N, 2)),
        # monitor channel state and FIFO, released sample block
        mo_sf=np.zeros((B, N, sensing.NSF)),
        mo_si=np.zeros((B, N, sensing.NSI), np.int64),
        mo_fx=np.zeros((B, N, J)),
        mo_fc=np.zeros((B, N, J)),
        mo_fv=np.zeros((B, N, mon_cap), np.int64),
        mo_fr=np.zeros((B, N, mon_cap), np.int64),
        mo_fm=np.zeros((B, N, 2), np.int64),
        mo_samples=np.zeros((B, N, M), np.int64),
        mo_ticks=np.zeros((B, N, M), np.int64),
        # temperature sensors
        ts_st=np.zeros((B, S_, 2)),
        ts_fx=np.zeros((B, S_, JT)),
        ts_fc=np.zeros((B, S_, JT)),
        ts_primed=np.zeros((B, S_), np.int64),
        ts_fv=np.zeros((B, S_, ts_cap), np.int64),
        ts_fr=np.zeros((B, S_, ts_cap), np.int64),
        ts_fm=np.zeros((B, S_, 2), np.int64),
        ts_latest=np.zeros((B, S_), np.int64),
        ts_new=np.zeros((B, S_), np.bool_),
        ts_sampled=np.zeros((B, S_), np.int8),
        ts_in=np.zeros((B, S_)),
        ts_in_prev=np.zeros((B, S_)),
        # heater readback
        rb_st=np.zeros((B, N, 3)),
        rb_fv=np.zeros((B, N, rb_cap), np.int64),
        rb_fr=np.zeros((B, N, rb_cap), np.int64),
        rb_fm=np.zeros((B, N, 2), np.int64),
        # scenario evaluation cache and values
        sc_cache=scen_arr.new_cache(),
        sc_v0=scen_arr.new_out(),
        sc_v1=scen_arr.new_out(),
        sc_va=scen_arr.new_out(),
        sc_vp=scen_arr.new_out(),
        # compiled controller rows (bound by bind_compiled), command and observation vectors, pipeline
        ctrl_p_i64=np.zeros((B, 1), np.int64),
        # the controller state uses separate integer and floating buffers to preserve its compiled layout.
        ctrl_p_f64=np.zeros((B, 1)),
        ctrl_s_i64=np.zeros((B, 1), np.int64),
        ctrl_s_f64=np.zeros((B, 1)),
        ctrl_s_i64_init=np.zeros((B, 1), np.int64),
        ctrl_s_f64_init=np.zeros((B, 1)),
        act=np.zeros((B, A), np.int64),
        act_popped=np.zeros((B, A), np.int64),
        obs=np.zeros((B, plant.maps.obs_size), np.int64),
        pipe_vals=np.zeros((B, pcap, A), np.int64),
        pipe_ticks=np.zeros((B, pcap), np.int64),
        pipe_meta=np.zeros((B, 2), np.int64),
        sat=np.zeros((B, A), np.int64),
        tune=np.zeros((B, L), np.int64),
        fobs=np.zeros((B, fast_observation_size(N)), np.int64),
        fact=np.zeros((B, fast_action_size(N)), np.int64),
        # metrics accumulators, oracle scratch, Truth rows, records
        m_af=metrics_st.af,
        m_ai=metrics_st.ai,
        m_hist=metrics_st.hist,
        m_runhist=metrics_st.runhist,
        m_ref=metrics_st.ref,
        oracle_phi=np.zeros((B, oracle_pts)),
        oracle_k2t=np.zeros((B, oracle_pts)),
        oracle_k2d=np.zeros((B, oracle_pts)),
        oracle_amp=np.zeros((B, oracle_pts)),
        oracle_trt=np.zeros((B, oracle_pts)),
        oracle_psi=np.zeros((B, oracle_pts)),
        oracle_res0=np.zeros((B, optics.RING_RESPONSE_ROW_COUNT, oracle_pts)),
        oracle_res1=np.zeros((B, optics.RING_RESPONSE_ROW_COUNT, oracle_pts)),
        oracle_cw=np.zeros((B, optics.COMPLEX_WORKSPACE_ROW_COUNT, oracle_pts), np.complex128),
        oracle_fw=np.zeros((B, optics.REAL_WORKSPACE_ROW_COUNT, oracle_pts)),
        truth=np.zeros((B, N_TR, N)),
        truth_line=np.zeros((B, 3, L)),
        rec_acc=rec.acc,
        rec_cnt=rec.cnt,
        rec_idx=rec.idx,
        trace=rec.trace,
    )
    plant.S = S
    plant._run_block = None
