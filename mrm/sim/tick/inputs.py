# Apply due commands and scenario signals, then update laser light, traffic and sensor faults.
from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

from mrm.plant import electrical
from mrm.plant.datapath import physics_transmit_pattern_for_world
from mrm.plant.io import io_latch_actuator_registers, io_release_due_command_vector
from mrm.plant.laser import physics_emit_laser_lines_for_world
from mrm.plant.sensing import FAULT_DAC_GLITCH, packing_ring_fault_flags
from mrm.scenarios import generators
from mrm.sim.tick.layout import (
    KParams,
    KState,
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


# apply due controller commands and scenario values to the electrical, optical and traffic inputs.
# axes - N = rings, L = laser lines, R = one shared row or one per ring, V = scenario signal slots.
# axes - C = disturbance components, T = component fields, U = table slots, A = laser fields.
# axes - I = integer ring fields, F = floating-point ring fields, H = fault fields, B = Boolean ring fields.
@njit(cache=True, _nrt=False)
def io_apply_world_inputs(
    n_r: int,  # n_r = n_r (1) - number of physical rings - type int
    ring_bool: NDArray[np.bool_],  # ring_bool = ring_bool (1) - command validity and driver enable flags - type bool ndarray, shape (B, N)
    S: KState,  # S = s (mixed units) - controller command pipeline, laser tuning and stochastic laser history - type KState
    b: int,  # b = b (1) - index of this simulated world - type int
    k: int,  # k = k (ticks) - first plant tick in the scored interval - type int
    P: KParams,  # P = p (mixed units) - laser, traffic, command-map and scenario configuration - type KParams
    ring_int: NDArray[np.int64],  # ring_int = ring_int (mixed units) - actuator commands, laser assignments and data counters - type int64 ndarray, shape (I, N)
    v0: NDArray[np.float64],  # v0 = v0 (mixed units) - active scenario values at this tick - type float64 ndarray, shape (V,)
    vp: NDArray[np.float64],  # vp = vp (mixed units) - scenario values from the previous interval start - type float64 ndarray, shape (V,)
    v1: NDArray[np.float64],  # v1 = v1 (mixed units) - scenario values one tick ahead - type float64 ndarray, shape (V,)
    sc_comp_f: NDArray[np.float64],  # sc_comp_f = sc_comp_f (mixed units) - disturbance gains, times and levels for this world - type float64 ndarray, shape (C, T)
    sc_tab: NDArray[np.float64],  # sc_tab = sc_tab (mixed units) - packed disturbance knots and sample values - type float64 ndarray, shape (U,)
    sc_keys: NDArray[np.uint64],  # sc_keys = sc_keys (1) - random key per disturbance component - type uint64 ndarray, shape (C,)
    sc_cache: NDArray[np.float64],  # sc_cache = sc_cache (mixed units) - mutable disturbance history for this world - type float64 ndarray, variable length
    off_ctrl_reset: int,  # off_ctrl_reset = off_ctrl_reset (1) - first controller reset slot in the scenario vector - type int
    world_int: NDArray[np.int64],  # world_int = w (mixed units) - reset history and timing of this world - type int64 ndarray, variable length
    n_l: int,  # n_l = n_l (1) - number of laser lines - type int
    off_line_enable: int,  # off_line_enable = off_line_enable (1) - first laser line enable slot in the scenario vector - type int
    line_float: NDArray[np.float64],  # line_float = line_float (mixed units) - laser wavelengths and incident chip powers - type float64 ndarray, shape (A, L)
    off_laser_dfreq: int,  # off_laser_dfreq = off_laser_dfreq (1) - first laser frequency offset slot in the scenario vector - type int
    off_power_db: int,  # off_power_db = off_power_db (1) - first laser power offset in decibels slot in the scenario vector - type int
    en_b: NDArray[np.bool_],  # en_b = en_b (1) - laser enable mask passed to the source - type bool ndarray, shape (L,)
    world_float: NDArray[np.float64],  # world_float = world_float (mixed units) - world fields including turn-on ramp and input loss factor - type float64 ndarray, variable length
    off_input_loss: int,  # off_input_loss = off_input_loss (1) - first chip input loss change slot in the scenario vector - type int
    input_t: float,  # input_t = transmission (1) - fixed fraction of laser power reaching the chip - type float
    ring_float: NDArray[np.float64],  # ring_float = ring_float (mixed units) - ring traffic densities, swing and bias offset - type float64 ndarray, shape (F, N)
    off_ones_density: int,  # off_ones_density = off_ones_density (1) - first one-bit density slot in the scenario vector - type int
    off_trans_density: int,  # off_trans_density = off_trans_density (1) - first data transition density slot in the scenario vector - type int
    off_swing_scale: int,  # off_swing_scale = off_swing_scale (1) - first drive swing scale slot in the scenario vector - type int
    off_driver_enable: int,  # off_driver_enable = off_driver_enable (1) - first driver enable slot in the scenario vector - type int
    off_bias_offset: int,  # off_bias_offset = off_bias_offset (1) - first bias offset slot in the scenario vector - type int
    swing: NDArray[np.float64],  # swing = swing (V) - nominal drive swings before the scenario multiplier - type float64 ndarray, shape (R,)
    off_fault_drop: int,  # off_fault_drop = off_fault_drop (1) - first ADC dropout slot in the scenario vector - type int
    off_fault_stuck: int,  # off_fault_stuck = off_fault_stuck (1) - first ADC stuck code slot in the scenario vector - type int
    off_fault_saturate: int,  # off_fault_saturate = off_fault_saturate (1) - first ADC saturation slot in the scenario vector - type int
    off_fault_glitch: int,  # off_fault_glitch = off_fault_glitch (1) - first heater DAC glitch slot in the scenario vector - type int
    ring_int8: NDArray[np.int8],  # ring_int8 = ring_int8 (1) - packed sensor and actuator fault flags - type int8 ndarray, shape (H, N)
) -> None:  # return = None (1) - updates command state, disturbance history, laser outputs, traffic and faults - type None
    # 3. [latch] commands that latch at k reach the DAC command inputs and the other registers
    for n in range(n_r):
        ring_bool[RB_VAL_H, n] = False
        ring_bool[RB_VAL_B, n] = False
        ring_bool[RB_POPPED, n] = False
    # a queue entry whose latch tick has arrived supplies the new command vector.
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
        # record which rings received a heater command on this tick.
        for n in range(n_r):
            ring_bool[RB_POPPED, n] = ring_bool[RB_VAL_H, n]
    # 4. [scenario] scenario at k (v0, carried from the previous step) and k + 1 (v1). vp keeps the previous
    # step's v0 (the auto policy detects scenario events with it)
    for i in range(v0.shape[0]):
        vp[i] = v0[i]
        v0[i] = v1[i]
    # evaluate the next endpoint so a later thermal update can interpolate changing disturbances.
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
    # only a rising reset edge requests a new controller reset.
    if cr and world_int[WI_CTRL_RESET_PREV] == 0:
        world_int[WI_CTRL_RESET] = 1
    # remember the digital level so a held reset does not retrigger on every tick.
    world_int[WI_CTRL_RESET_PREV] = 1 if cr else 0
    # 5. [laser] apply the scenario enable factor, frequency offset and power step, plus laser.tune
    for l in range(n_l):
        # read the laser enable factor for this line.
        ef = v0[off_line_enable + l]
        # clip fractional enable to its supported power-transmission range.
        ef = 0.0 if ef < 0.0 else (1.0 if ef > 1.0 else ef)
        # only strictly positive enable factors turn on the laser source.
        line_float[LF_EN_B, l] = 1.0 if ef > 0.0 else 0.0
        # read the frequency disturbance at this line’s scenario slot.
        line_float[LF_DF, l] = v0[off_laser_dfreq + l]
        # read the power change from the adjacent per-line decibel settings.
        pdb = v0[off_power_db + l]
        # a constant decibel change has the same power ratio until the disturbance changes.
        if not (
            line_float[LF_PDB_KEY, l] == pdb
        ):  # 10^(dB/10) only when the scenario value changes (exact)
            line_float[LF_PDB_KEY, l] = pdb
            # convert a decibel change to a power ratio as 10^(dB/10).
            line_float[LF_PDB_POW, l] = 10.0 ** (pdb / 10.0)
        # scale the laser power by both the disturbance ratio and the fractional enable.
        line_float[LF_PS, l] = line_float[LF_PDB_POW, l] * ef
        # each controller tuning code advances the line by one configured frequency step.
        line_float[LF_TUNE_HZ, l] = S.tune[b, l] * P.las_tune_lsb
    # translate the stored enable indicator into the Boolean mask used by the laser model.
    for l in range(n_l):
        en_b[l] = line_float[LF_EN_B, l] > 0.5
    # evaluate emitted line powers and frequencies including drift and laser noise.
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
    # the laser-ramp reset protocol turns the optical power on over the configured tick count.
    if P.reset_protocol == 0 and P.ramp_ticks > 0:
        # use elapsed ticks through this tick’s end as the fraction of the ramp duration.
        xr = (k - world_int[WI_K_RESET] + 1) / P.ramp_ticks
        # after the ramp duration the power fraction stays at full scale.
        ramp = xr if xr < 1.0 else 1.0
        # clamp times preceding the reset to zero emitted power.
        if ramp < 0.0:
            ramp = 0.0
    world_float[WF_RAMP] = ramp
    ldb = v0[off_input_loss]
    # a repeated input-loss setting reuses its linear transmission.
    if not (world_float[WF_LOSS_KEY] == ldb):
        world_float[WF_LOSS_KEY] = ldb
        # positive loss in decibels attenuates power by 10^(-loss/10).
        world_float[WF_LOSS_VAL] = 10.0 ** (-ldb / 10.0)
    loss = world_float[WF_LOSS_VAL]
    # propagate each emitted line through the chip input path at its own frequency.
    for l in range(n_l):
        # the chip receives emitted watts times the fixed, disturbance and ramp factors.
        line_float[LF_PCHIP, l] = line_float[LF_P, l] * input_t * loss * ramp
        # vacuum wavelength is light speed divided by optical frequency.
        line_float[LF_LAM, l] = C0 / line_float[LF_F, l]
    # 6. [data] data - ones density, driver enable, transition density, swing scale, bias offset
    for n in range(n_r):
        # each traffic signal stores per-ring values at adjacent scenario slots.
        ring_float[RF_DENS, n] = v0[off_ones_density + n]
        ring_float[RF_TD, n] = v0[off_trans_density + n]
        ring_float[RF_SWING, n] = v0[off_swing_scale + n]
        # interpret the scenario enable as a Boolean using the digital threshold.
        on = v0[off_driver_enable + n] >= 0.5
        ring_bool[RB_DP_ON, n] = on
        # store the numeric enable used to weight switching activity.
        ring_float[RF_EN, n] = 1.0 if on else 0.0
        ring_float[RF_BOFF, n] = v0[off_bias_offset + n]
        # multiply nominal swing in volts by the dimensionless disturbance.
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
    # accumulate transmitted ones and total bits over the current observation window.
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
    # select the signed heater-code disturbance separately for each affected DAC.
    for n in range(n_r):
        # round the glitch amplitude to a whole code only when the fault mask enables it.
        ring_int[RI_HE_ADD, n] = (
            np.int64(np.rint(v0[off_fault_glitch + n]))
            if (ring_int8[R8_FAULT, n] & FAULT_DAC_GLITCH) != 0
            else 0
        )
