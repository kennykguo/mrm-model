# Apply due commands and scenario signals, then update laser light, traffic and sensor faults.
from __future__ import annotations

import numpy as np
from numba import njit

from mrm.plant import electrical
from mrm.plant.datapath import physics_transmit_pattern_for_world
from mrm.plant.io import io_latch_actuator_registers, io_release_due_command_vector
from mrm.plant.laser import physics_emit_laser_lines_for_world
from mrm.plant.sensing import FAULT_DAC_GLITCH, packing_ring_fault_flags
from mrm.scenarios import generators
from mrm.sim.tick.layout import (
    LF_DF,
    LF_EN_B,
    LF_F,
    LF_LAM,
    LF_P,
    LF_PCHIP,
    LF_PDB_KEY,
    LF_PDB_POW,
    LF_PS,
    LF_TUNE_HZ,
    R8_FAULT,
    RB_DP_ON,
    RB_POPPED,
    RB_VAL_B,
    RB_VAL_H,
    RF_BOFF,
    RF_DENS,
    RF_EN,
    RF_RHO,
    RF_SWING,
    RF_SWING_V,
    RF_TD,
    RI_ASSIGN,
    RI_BI_CMD,
    RI_BS_THR,
    RI_DP_BITPOS,
    RI_DP_BITS,
    RI_DP_N1,
    RI_DP_NB,
    RI_DP_ONES,
    RI_HE_ADD,
    RI_HE_CMD,
    RI_PGA,
    WF_LOSS_KEY,
    WF_LOSS_VAL,
    WF_RAMP,
    WI_CTRL_RESET,
    WI_CTRL_RESET_PREV,
    WI_K_RESET,
)
from mrm.units import C0


# Apply due commands and scenario signals, then update laser light, traffic and sensor faults.
@njit(cache=True, _nrt=False)
def io_apply_world_inputs(
    n_r, ring_bool, S, b, k, P, ring_int, v0, vp, v1, sc_comp_f, sc_tab, sc_keys, sc_cache,
    off_ctrl_reset, world_int, n_l, off_line_enable, line_float, off_laser_dfreq, off_power_db, en_b,
    world_float, off_input_loss, input_t, ring_float, off_ones_density, off_trans_density,
    off_swing_scale, off_driver_enable, off_bias_offset, swing, off_fault_drop, off_fault_stuck,
    off_fault_saturate, off_fault_glitch, ring_int8,
):
    # 3. [latch] commands that latch at k reach the DAC command inputs and the other registers
    for n in range(n_r):
        ring_bool[RB_VAL_H, n] = False
        ring_bool[RB_VAL_B, n] = False
        ring_bool[RB_POPPED, n] = False
    if io_release_due_command_vector(S.pipe_vals[b], S.pipe_ticks[b], S.pipe_meta[b], k, S.act_popped[b]):
        io_latch_actuator_registers(
            S.act_popped[b],
            P.act_map,
            ring_int[RI_HE_CMD],
            ring_bool[RB_VAL_H],
            ring_int[RI_BI_CMD],
            ring_bool[RB_VAL_B],
            ring_int[RI_ASSIGN],
            ring_int[RI_BS_THR],
            ring_int[RI_PGA],
            S.tune[b],
        )
        for n in range(n_r):
            ring_bool[RB_POPPED, n] = ring_bool[RB_VAL_H, n]
    # 4. [scenario] scenario at k (v0, carried from the previous step) and k + 1 (v1). vp keeps the previous
    # step's v0 (the auto policy detects scenario events with it)
    for i in range(v0.shape[0]):
        vp[i] = v0[i]
        v0[i] = v1[i]
    generators.assembly_world_disturbances(
        k + 1,
        P.sc_comp,
        P.sc_sig_i,
        P.sc_sig_f,
        P.sc_def,
        P.sc_comp_i,
        sc_comp_f,
        sc_tab,
        sc_keys,
        sc_cache,
        v1,
    )
    # controller reset fault (rising edge, latched until the next controller edge)
    cr = v0[off_ctrl_reset] >= 0.5
    if cr and world_int[WI_CTRL_RESET_PREV] == 0:
        world_int[WI_CTRL_RESET] = 1
    world_int[WI_CTRL_RESET_PREV] = 1 if cr else 0
    # 5. [laser] apply the scenario enable factor, frequency offset and power step, plus laser.tune
    for l in range(n_l):
        ef = v0[off_line_enable + l]
        ef = 0.0 if ef < 0.0 else (1.0 if ef > 1.0 else ef)
        line_float[LF_EN_B, l] = 1.0 if ef > 0.0 else 0.0
        line_float[LF_DF, l] = v0[off_laser_dfreq + l]
        pdb = v0[off_power_db + l]
        if not (
            line_float[LF_PDB_KEY, l] == pdb
        ):  # 10^(dB/10) only when the scenario value changes (exact)
            line_float[LF_PDB_KEY, l] = pdb
            line_float[LF_PDB_POW, l] = 10.0 ** (pdb / 10.0)
        line_float[LF_PS, l] = line_float[LF_PDB_POW, l] * ef
        line_float[LF_TUNE_HZ, l] = S.tune[b, l] * P.las_tune_lsb
    for l in range(n_l):
        en_b[l] = line_float[LF_EN_B, l] > 0.5
    physics_emit_laser_lines_for_world(
        k,
        P.dt,
        P.las_tcomp,
        P.las_grid_s,
        P.las_depth,
        P.las_f0[b],
        P.las_p0[b],
        P.las_frate[b],
        P.las_prate[b],
        P.las_frw[b],
        P.las_prw[b],
        P.las_rho_f[b],
        P.las_rho_p[b],
        P.las_module,
        P.las_nmod,
        P.las_rin[b],
        en_b,
        line_float[LF_DF],
        line_float[LF_PS],
        line_float[LF_TUNE_HZ],
        P.las_key_drift[b],
        P.las_key_rin[b],
        S.las_cache_j[b],
        S.las_wlo[b],
        S.las_whi[b],
        line_float[LF_F],
        line_float[LF_P],
    )
    ramp = 1.0  # turn-on ramp of the laser_ramp reset protocol (0 to 1)
    if P.reset_protocol == 0 and P.ramp_ticks > 0:
        xr = (k - world_int[WI_K_RESET] + 1) / P.ramp_ticks
        ramp = xr if xr < 1.0 else 1.0
        if ramp < 0.0:
            ramp = 0.0
    world_float[WF_RAMP] = ramp
    ldb = v0[off_input_loss]
    if not (world_float[WF_LOSS_KEY] == ldb):
        world_float[WF_LOSS_KEY] = ldb
        world_float[WF_LOSS_VAL] = 10.0 ** (-ldb / 10.0)
    loss = world_float[WF_LOSS_VAL]
    for l in range(n_l):
        line_float[LF_PCHIP, l] = line_float[LF_P, l] * input_t * loss * ramp
        line_float[LF_LAM, l] = C0 / line_float[LF_F, l]
    # 6. [data] data - ones density, driver enable, transition density, swing scale, bias offset
    for n in range(n_r):
        ring_float[RF_DENS, n] = v0[off_ones_density + n]
        ring_float[RF_TD, n] = v0[off_trans_density + n]
        ring_float[RF_SWING, n] = v0[off_swing_scale + n]
        on = v0[off_driver_enable + n] >= 0.5
        ring_bool[RB_DP_ON, n] = on
        ring_float[RF_EN, n] = 1.0 if on else 0.0
        ring_float[RF_BOFF, n] = v0[off_bias_offset + n]
        ring_float[RF_SWING_V, n] = swing[electrical.helper_shared_axis_index(swing, n)] * v0[off_swing_scale + n]
    physics_transmit_pattern_for_world(
        k,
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
    # 6. [fault] fault mask and the dac_glitch code offset
    packing_ring_fault_flags(
        v0[off_fault_drop : off_fault_drop + n_r],
        v0[off_fault_stuck : off_fault_stuck + n_r],
        v0[off_fault_saturate : off_fault_saturate + n_r],
        v0[off_fault_glitch : off_fault_glitch + n_r],
        ring_int8[R8_FAULT],
    )
    for n in range(n_r):
        ring_int[RI_HE_ADD, n] = (
            np.int64(np.rint(v0[off_fault_glitch + n]))
            if (ring_int8[R8_FAULT, n] & FAULT_DAC_GLITCH) != 0
            else 0
        )
