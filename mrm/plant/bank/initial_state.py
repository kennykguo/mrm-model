# Initialize each device’s registers, sensor clocks, noise streams and thermal history.
from __future__ import annotations

import numpy as np
from mrm.core import rng
from mrm.plant import electrical, sensing
from mrm.plant.bank.arrays import packing_contiguous_kernel_array, helper_controller_edge_jitter
from mrm.plant.datapath import SLOT_PRBS_PHASE
from mrm.plant.io import (
    AM_DST, AM_OFFSET, AM_SIZE, DST_ASSIGN, DST_BIAS, DST_BS_THR, DST_HEATER, DST_PGA, DST_TUNE,
)
from mrm.plant.plant import Plant, _NEVER
from mrm.scenarios.generators import assembly_batch_disturbances
from mrm.sim import kernel
from numpy.typing import ArrayLike


# the body of `reset` (no settle).
# axes - B = simulated worlds, N = rings or lanes.
def assembly_reset_device_state(
    plant: Plant,  # plant = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    noise_seed: int | None = None,  # noise_seed = seed_noise (1) - first world’s measurement-noise seed - type int scalar or None
    *,
    k0: int = 0,  # k0 = k_0 (ticks) - tick at which reset establishes the initial state - type int scalar
    protocol: str | None = None,  # protocol = protocol (1) - laser ramp or low or high temperature branch initialization - type str scalar or None
    heater_code: ArrayLike | None = None,  # heater_code = c_H0 (codes) - reset heater DAC command per ring - type array-like, broadcast to (B,N) or None
    bias_code: ArrayLike | None = None,  # bias_code = c_bias0 (codes) - reset bias DAC command per ring - type array-like, broadcast to (B,N) or None
) -> (
    None  # return = None - restore initial device state and clocks - type None
):
    # new measurement-noise seeds change stochastic streams independently of device fabrication.
    if noise_seed is not None and int(noise_seed) != plant.noise_seed:
        plant.noise_seed = int(noise_seed)
        assembly_measurement_noise_streams(plant)
    P, S = plant.P, plant.S
    B, N = plant.B, plant.N
    # an explicit initialization protocol can select a different thermal branch.
    if protocol is not None:
        codes = {"laser_ramp": 0, "branch_low": 1, "branch_high": 2}
        # reject unknown branch initialization before resetting any registers.
        if protocol not in codes:
            raise ValueError(f"reset protocol must be one of {tuple(codes)}")
        plant.P = P = P._replace(reset_protocol=codes[protocol])
        plant._run_block = None
    k0 = int(k0)
    plant.tick = k0
    # the reset tick anchors converter clocks and observation times.
    plant.k_reset = k0
    # clear the mutable numerical state before applying initial codes and thermal history.
    for a in (S.ring_float, S.ring_int, S.ring_int8, S.ring_bool, S.world_int, S.world_float, S.line_float, S.dp_fv,
              S.dp_fr, S.dp_fm, S.th_x, S.th_g, S.th_u0, S.th_u1, S.junction, S.mo_sf, S.mo_si, S.mo_fx, S.mo_fc,
              S.mo_fv, S.mo_fr, S.mo_fm, S.mo_samples, S.mo_ticks, S.ts_st, S.ts_fx, S.ts_fc, S.ts_primed, S.ts_fv,
              S.ts_fr, S.ts_fm, S.ts_latest, S.ts_new, S.ts_sampled, S.rb_st, S.rb_fv, S.rb_fr, S.rb_fm,
              S.pipe_vals, S.pipe_ticks, S.pipe_meta, S.sat, S.tune, S.fobs, S.fact, S.truth, S.truth_line,
              S.las_wlo, S.las_whi, S.obs):
        a[...] = 0
    S.las_cache_j[...] = -1
    S.selfheat_float[...] = plant._packed_f0
    # kernel caches keyed on their inputs — set keys that match nothing, so the first tick recomputes them
    S.ring_int[:, kernel.RI_HE_TCODE] = -1
    S.ring_int[:, kernel.RI_BI_TCODE] = -1
    S.line_float[:, kernel.LF_PDB_KEY] = np.nan
    S.world_float[:, kernel.WF_LOSS_KEY] = np.nan
    S.sc_cache[...] = plant.scen_arrays.cache_draw_history()
    # scenario values at k0 (signals without components keep their defaults)
    arr = plant.scen_arrays
    out = arr.assembly_signal_output()
    assembly_batch_disturbances(np.int64(k0), *arr.packing_evaluator_inputs(S.sc_cache), out)
    S.sc_v0[...] = out
    S.sc_v1[...] = out
    S.sc_vp[...] = out
    # use the scenario layout to locate the ambient and electrical conditions at the reset tick.
    lay = arr.layout
    t_amb = out[:, lay["thermal.t_base_k"][0]] + out[:, lay["thermal.xpu_rise_k"][0]]
    S.world_float[:, kernel.WF_T_BASE0] = t_amb
    S.world_float[:, kernel.WF_T_BASE1] = t_amb
    S.th_t_obs[...] = t_amb[:, None]
    rf, ri = S.ring_float, S.ring_int
    # start the coupled temperature estimates at the same physical ambient reference.
    for idx in (kernel.RF_T_RING, kernel.RF_T_HEATER, kernel.RF_T_BRANCH, kernel.RF_T_NEW, kernel.RF_T_PD):
        rf[:, idx, :] = t_amb[:, None]
    assembly_initial_adc_temperatures(plant)
    # the scenario's ones density at k0 — a controller edge at k0 runs the bit-statistics window before the first interval sets RF_DENS (the window of the bits before k0, at the density sent at k0)
    o_dn = lay["data.ones_density"][0]
    rf[:, kernel.RF_DENS, :] = out[:, o_dn:o_dn + N]
    proto = int(P.reset_protocol)
    # the branch starting point determines which zero of the heating balance is reached first.
    if proto in (0, 1):
        rf[:, kernel.RF_T_BRANCH, :] = -np.inf                  # the cold branch
    else:
        rf[:, kernel.RF_T_BRANCH, :] = np.inf                   # the hot branch
    # fill installed temperature channels with the ambient baseline before the first conversion.
    S.ts_in[...] = t_amb[:, None] if S.ts_in.shape[1] else 0.0
    # heater DAC — registers, FIFO and drive at the initial code (default code_min)
    hp = plant.heater_params
    # use each heater’s minimum code unless an explicit starting command is supplied.
    code0 = np.full((B, N), hp.code_lo, np.int64) if heater_code is None else\
        np.clip(np.broadcast_to(np.asarray(heater_code, np.int64), (B, N)), hp.code_lo, hp.code_hi)
    ri[:, kernel.RI_HE_REG] = code0
    ri[:, kernel.RI_HE_PEND] = code0
    ri[:, kernel.RI_HE_LAST] = _NEVER
    S.he_fifo[...] = code0[:, :, None]
    # convert the initial heater codes to physical drive before starting the analog state.
    u0 = np.zeros((B, N))
    # devices may have different DAC transfer curves for the same input codes.
    for b in range(B):
        electrical.physics_heater_drive_target_row(np.ascontiguousarray(code0[b]), P.he_bits, P.he_bit_err[b], P.he_bow[b], u0[b])
    rf[:, kernel.RF_HE_YS] = u0
    rf[:, kernel.RF_HE_YO] = u0
    rf[:, kernel.RF_HE_UT] = u0
    # bias DAC — the scenario's bias at k0 (or code 0 / the given code under controller ownership)
    bp = plant.bias_params
    # an explicit bias code takes precedence over the reset scenario.
    if bias_code is not None:
        bcode = np.clip(np.broadcast_to(np.asarray(bias_code, np.int64), (B, N)), 0, bp.helper_maximum_bias_code)
    elif P.bias_ctrl == 0:
        # convert requested bias voltages to codes for a scenario-controlled bias DAC.
        vs = out[:, lay["tx.bias_v"][0]:lay["tx.bias_v"][0] + N]
        vs = np.where(np.isfinite(vs), vs, P.bi_vmin)
        bcode = np.clip(np.rint((vs - P.bi_vmin) / ((P.bi_vmax - P.bi_vmin) / bp.helper_maximum_bias_code)), 0,
                        bp.helper_maximum_bias_code).astype(np.int64)
    else:
        # controller-owned bias starts at the zero-code setting when no override is provided.
        bcode = np.zeros((B, N), np.int64)
    ri[:, kernel.RI_BI_REG] = bcode
    ri[:, kernel.RI_BI_PEND] = bcode
    ri[:, kernel.RI_BI_LAST] = _NEVER
    ri[:, kernel.RI_BI_CODE] = bcode
    # fill every bias delay slot so settling starts at the chosen reset voltage.
    S.bi_fifo[...] = bcode[:, :, None]
    v0 = np.zeros((B, N))
    # evaluate each device’s bias transfer at the initial code.
    for b in range(B):
        electrical.physics_bias_drive_target_row(np.ascontiguousarray(bcode[b]), P.bi_bits, P.bi_bit_err[b], P.bi_bow[b],
                                   P.bi_vmin[b], P.bi_vmax[b], v0[b])
    rf[:, kernel.RF_BI_YS] = v0
    rf[:, kernel.RF_BI_YO] = v0
    rf[:, kernel.RF_BI_VT] = v0
    # match initial average voltage to the fully settled end voltage.
    rf[:, kernel.RF_BI_VAVG] = v0
    # data path — PRBS phases use tick-zero draws, matching DatapathBank.assembly_reset_lane_counters
    if P.dp_period > 0:
        # derive reproducible starting phases separately for each device.
        for b in range(B):
            # lane-specific keys prevent different rings from transmitting the same PRBS segment.
            for n in range(N):
                u = rng.helper_uniform_draw(P.dp_key_pat[b], n, 0, SLOT_PRBS_PHASE)
                # map the uniform draw into the discrete PRBS period.
                ri[b, kernel.RI_DP_BITPOS, n] = int(u * P.dp_period)
    # sensors — flags stay valid until a fault.
    # reset the fast-kernel cursor
    S.ring_bool[:, kernel.RB_MO_VALID, :] = True
    ri[:, kernel.RI_FAST_SEEN, :] = -1
    ri[:, kernel.RI_ASSIGN, :] = -1
    ri[:, kernel.RI_DECL, :] = P.ring_to_line[None, :]
    # held commands start from latched registers — mrm.control.api ABI rule
    S.act[...] = 0
    # only installed actuator channels need entries in the initial command vector.
    if plant.maps.act_size:
        S.act[:, :plant.maps.act_size] = plant.maps.act_init
    # the registers of the non-DAC actuators start at their channel init values (they are the held command until the controller writes them)
    for i in range(plant.maps.act_map.shape[0]):
        row = plant.maps.act_map[i]
        dst, o, sz = int(row[AM_DST]), int(row[AM_OFFSET]), int(row[AM_SIZE])
        if dst == DST_HEATER:
            # make the controller’s held heater command agree with the physical register.
            S.act[:, o:o + sz] = code0
        elif dst == DST_BIAS:
            # initialize the corresponding bias command from its independent DAC.
            S.act[:, o:o + sz] = bcode
        elif dst == DST_ASSIGN:
            # copy wavelength ownership into the assignment register.
            ri[:, kernel.RI_ASSIGN] = S.act[:, o:o + sz]
        elif dst == DST_BS_THR:
            # the bit-statistics comparator needs its configured initial threshold.
            ri[:, kernel.RI_BS_THR] = S.act[:, o:o + sz]
        elif dst == DST_PGA:
            # apply the initial monitor gain selector before the first conversion.
            ri[:, kernel.RI_PGA] = S.act[:, o:o + sz]
        elif dst == DST_TUNE:
            # seed the laser tuning register before producing its first optical line.
            S.tune[:, :sz] = S.act[:, o:o + sz]
    # first controller edge at or after k0
    per, ph0 = int(P.period), int(P.phase)
    # round up to find the first controller edge at or after reset.
    j0 = 0 if k0 <= ph0 else -(-(k0 - ph0) // per)
    S.world_int[:, kernel.WI_EDGE_IDX] = j0
    # each device can have independently keyed scheduling jitter.
    for b in range(B):
        # deterministic schedules use a zero offset at every edge.
        jitter_ticks = int(helper_controller_edge_jitter(P, b, j0)) if P.jitter > 0 else 0
        # add the keyed jitter after locating the nominal edge on the integer time grid.
        S.world_int[b, kernel.WI_EDGE_NEXT] = ph0 + j0 * per + jitter_ticks
    S.world_int[:, kernel.WI_K_RESET] = k0
    S.world_int[:, kernel.WI_ORACLE_NEXT] = k0
    # the reset has no unfinished controller edge waiting to resume.
    S.world_int[:, kernel.WI_PENDING_EDGE] = -1
    S.world_int[:, kernel.WI_SAT_FIRST_TICK] = -1  # no command clipped yet (on_out_of_range — error)
    # a bound compiled controller restarts from its post-init state (kept by bind_compiled. it is also what fault.controller_reset restores), so an episode after reset() repeats the first one exactly
    if plant._ctrl is not None:
        S.ctrl_s_i64[...] = S.ctrl_s_i64_init
        S.ctrl_s_f64[...] = S.ctrl_s_f64_init
    plant.metrics_state.packing_clear_scores(k0, code0)
    plant.records_state.packing_clear_records()
    plant.validator.helper_reset_clip_counts()
    plant._pending = False


# set the ADC reference temperature at reset before the first thermal interval.
# monitor_pd uses PD temperature.
# package_base uses base temperature.
# this matches the temperature written each interval, including when a controller edge occurs at the reset tick.
def assembly_initial_adc_temperatures(
    plant: Plant,  # plant = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
) -> (
    None  # return = None - initialize the converter temperature from its configured physical site - type None
):
    S = plant.S
    # a monitor-referenced ADC follows the local photodiode temperature.
    if int(plant.P.mo_adc_site) == sensing.ADC_REF_MONITOR_PD:
        S.ring_float[:, kernel.RF_T_ADC, :] = S.ring_float[:, kernel.RF_T_PD, :]
    else:
        # a package-referenced ADC instead sees the common base temperature of its world.
        S.ring_float[:, kernel.RF_T_ADC, :] = S.world_float[:, kernel.WF_T_BASE1][:, None]


# replace noise-stream keys from noise_seed.
# preserve device and scenario keys.
def assembly_measurement_noise_streams(
    plant: Plant,  # plant = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
) -> (
    None  # return = None - replace measurement-noise keys and invalidate the bound runner - type None
):
    B = plant.B
    nseeds = rng.assembly_world_seeds(plant.noise_seed, B)
    plant._nseeds = nseeds
    u64 = np.uint64
    mon_hw = plant.monitor_hw
    plant.P = plant.P._replace(
        key_sched=packing_contiguous_kernel_array([rng.helper_world_stream_key(int(s), int(rng.Stream.SCHEDULE)) for s in nseeds], u64),
        las_key_rin=packing_contiguous_kernel_array([rng.helper_world_stream_key(int(s), int(rng.Stream.LASER_RIN)) for s in nseeds], u64),
        dp_key_pat=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "pattern"), u64),
        dp_key_dp=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "datapath"), u64),
        bi_key=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "dac_bias"), u64),
        mo_key_adc=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, mon_hw.stream), u64),
        mo_key_shot=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "shot_noise"), u64),
        ts_key=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "adc_temp"), u64),
        rb_key=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "adc_readback"), u64))
    # rebinding parameter buffers invalidates the cached engine specialization.
    plant._run_block = None
