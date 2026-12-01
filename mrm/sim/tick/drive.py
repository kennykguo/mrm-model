# Apply the bias DAC and update the voltage, optical coefficients and switching heat of each ring.
from __future__ import annotations

import math

import numpy as np
from numba import njit

from mrm.core import rng
from mrm.plant import electrical, optics, phase
from mrm.sim.tick.charge import (
    swing_capacitance_row,
)
from mrm.sim.tick.layout import (
    _JUNCTION_C,
    _JUNCTION_RS,
    _JUNCTION_SHIFT,
    LF_LAM,
    LF_PCHIP,
    R8_BI_HAS,
    R8_JFLAGS,
    R8_LFLAGS,
    RB_VAL_B,
    RF_BI_HOLD,
    RF_BI_VAVG,
    RF_BI_VEND,
    RF_BI_VT,
    RF_BI_VT0,
    RF_BI_YO,
    RF_BI_YS,
    RF_BOFF,
    RF_CJ,
    RF_D2P,
    RF_DPDT,
    RF_EN,
    RF_PD,
    RF_PJ,
    RF_PMAX,
    RF_RHO,
    RF_RS,
    RF_SWING_V,
    RF_T_HEATER,
    RF_T_RING,
    RF_TD,
    RF_V_HI,
    RF_V_LO,
    RI_BI_CMD,
    RI_BI_CODE,
    RI_BI_EFF,
    RI_BI_LAST,
    RI_BI_PEND,
    RI_BI_REG,
    RI_BI_TCODE,
)
from mrm.sim.tick.optical_state import (
    cache_update_laser_wavelengths,
    dphi_dlamres,
)
from mrm.sim.tick.views import (
    _world_row,
)
from mrm.units import C0


# Apply the bias DAC and update the voltage, optical coefficients and switching heat of each ring.
@njit(cache=True, _nrt=False)
def physics_prepare_ring_drive(
    P, n_r, bi_vmin, bi_vmax, bi_code_max, v0, off_bias_v, ring_int, ring_bool, ring_int8, k, fact,
    bi_fifo, bi_lat, ring_float, bi_bit_err, bi_bow, bi_noise, bi_key, bi_slew, bi_settle, b,
    ring_phase, line_float, jt_dn, jt_al, jt_c, jt_rs, phi0r, phi1r, a0, a1, e0, e1, trt, junction,
    ph_ws, packed_f, packed_i, k2t, k2d, n_l, o_fwhm, fwhm_b, p_in, p1, tref, s0v, betav, dpl, jt_cum,
    ring_fill, ring_len_m,
):
    # 7. [bias] bias DAC path, as mrm.plant.electrical.physics_bias_tick_row - the command is the scenario's
    # absolute bias (when the scenario owns tx.bias) or the controller's.
    # the fast-kernel offset comes before the latency FIFO.
    # the DAC noise is the counter-RNG normal of stream dac_bias at (ring, tick k, slot 0), drawn on the redraw ticks only
    if P.bias_ctrl == 0:
        for n in range(n_r):
            lo = bi_vmin[electrical.helper_shared_axis_index(bi_vmin, n)]
            lsb = (bi_vmax[electrical.helper_shared_axis_index(bi_vmax, n)] - lo) / bi_code_max
            vs = v0[off_bias_v + n]
            if not math.isfinite(vs):
                vs = lo
            cf = np.rint((vs - lo) / lsb)
            cf = 0.0 if cf < 0.0 else (float(bi_code_max) if cf > bi_code_max else cf)
            ring_int[RI_BI_CMD, n] = np.int64(cf)
            ring_bool[RB_VAL_B, n] = True
    electrical.physics_latch_command_row(
        ring_int[RI_BI_CMD],
        ring_bool[RB_VAL_B],
        ring_int[RI_BI_REG],
        ring_int[RI_BI_PEND],
        ring_int8[R8_BI_HAS],
        ring_int[RI_BI_LAST],
        k,
        P.bi_min_upd,
        0,
        bi_code_max,
    )
    for n in range(n_r):
        cb = ring_int[RI_BI_REG, n]
        if P.fast_on != 0:
            cb += fact[n_r + n]  # the fast kernel's bias offset (codes)
            if cb < 0:
                cb = 0
            elif cb > bi_code_max:
                cb = bi_code_max
        ring_int[RI_BI_EFF, n] = cb
    electrical.physics_delay_register_row(ring_int[RI_BI_EFF], bi_fifo, k, bi_lat, ring_int[RI_BI_CODE])
    for n in range(n_r):
        # the DAC transfer of a code is a constant - recomputed only when the code changes (exact)
        cb = ring_int[RI_BI_CODE, n]
        if cb != ring_int[RI_BI_TCODE, n]:
            ring_int[RI_BI_TCODE, n] = cb
            ring_float[RF_BI_VT0, n] = electrical.physics_bias_drive_target(
                cb,
                P.bi_bits,
                bi_bit_err[electrical.helper_shared_axis_index(bi_bit_err, n)],
                bi_bow[electrical.helper_shared_axis_index(bi_bow, n)],
                bi_vmin[electrical.helper_shared_axis_index(bi_vmin, n)],
                bi_vmax[electrical.helper_shared_axis_index(bi_vmax, n)],
            )
    if k % P.bi_noise_per == 0:
        for n in range(n_r):
            lsb = (
                bi_vmax[electrical.helper_shared_axis_index(bi_vmax, n)] - bi_vmin[electrical.helper_shared_axis_index(bi_vmin, n)]
            ) / bi_code_max
            amp = bi_noise[electrical.helper_shared_axis_index(bi_noise, n)]
            ring_float[RF_BI_HOLD, n] = amp * lsb * rng.helper_normal_draw(bi_key, n, k, 0) if amp != 0.0 else 0.0
    for n in range(n_r):
        ring_float[RF_BI_VT, n] = ring_float[RF_BI_VT0, n] + ring_float[RF_BI_HOLD, n]
    electrical.physics_slew_and_settle_row(
        ring_float[RF_BI_VT],
        ring_float[RF_BI_YS],
        ring_float[RF_BI_YO],
        bi_slew,
        bi_settle,
        P.dt,
        ring_float[RF_BI_VAVG],
    )
    for n in range(n_r):
        off = ring_float[RF_BOFF, n]
        ring_float[RF_BI_VAVG, n] = ring_float[RF_BI_VAVG, n] + off
        ring_float[RF_BI_VEND, n] = ring_float[RF_BI_YO, n] + off
    # 8. [nrz] NRZ levels - level 1 is the higher reverse voltage (the integrator assumption)
    for n in range(n_r):
        ring_int8[R8_LFLAGS, n] = 0
    electrical.physics_binary_voltage_levels_row(
        ring_float[RF_BI_VAVG],
        ring_float[RF_SWING_V],
        _world_row(P.drv_level, b),
        electrical.JUNCTION_GRID_V_MIN,
        electrical.JUNCTION_GRID_V_MAX,
        ring_float[RF_V_LO],
        ring_float[RF_V_HI],
        ring_int8[R8_LFLAGS],
    )
    # 9. [optics_in] optics inputs at the previous ring temperature, written straight into the self-heating rows
    for n in range(n_r):
        ring_int8[R8_JFLAGS, n] = 0
    phase.physics_evaluate_binary_ring_optical_inputs_with_workspace(
        ring_phase,
        line_float[LF_LAM],
        ring_float[RF_T_RING],
        ring_float[RF_T_HEATER],
        ring_float[RF_V_LO],
        ring_float[RF_V_HI],
        P.jt_grid,
        jt_dn,
        jt_al,
        jt_c,
        jt_rs,
        phi0r,
        phi1r,
        a0,
        a1,
        e0,
        e1,
        trt,
        junction[_JUNCTION_SHIFT],
        junction[_JUNCTION_C],
        junction[_JUNCTION_RS],
        ring_int8[R8_JFLAGS],
        ph_ws,
    )
    # 9. [optics_in] optics inputs - K^2 at the lines (and the linewidth per line for truth) only when the line
    # wavelengths moved (exact - they are functions of lam and constants only).
    # the reference temperature and slope rows
    lines_new = cache_update_laser_wavelengths(packed_f, packed_i, line_float[LF_LAM])
    if lines_new:
        phase.physics_evaluate_coupler_power_fractions(ring_phase, line_float[LF_LAM], k2t, k2d)
        for n in range(n_r):
            for l in range(n_l):
                packed_f[o_fwhm + n * n_l + l] = (
                    line_float[LF_LAM, l] * line_float[LF_LAM, l] * fwhm_b[n] / C0
                )
    for l in range(n_l):
        p_in[l] = line_float[LF_PCHIP, l]
    for n in range(n_r):
        p1[n] = ring_float[RF_RHO, n]
        ring_float[RF_RS, n] = 0.5 * (junction[_JUNCTION_RS, n, 0] + junction[_JUNCTION_RS, n, 1])
        tref[n] = ring_float[RF_T_RING, n]
        s_l, b_l = phase.physics_rebase_thermal_tuning_coefficients(
            ring_float[RF_T_RING, n],
            ring_phase[n, phase.RING_PARAMETER_COLUMN_THERMAL_TUNING_SLOPE],
            ring_phase[n, phase.RING_PARAMETER_COLUMN_RELATIVE_THERMAL_TUNING_CURVATURE],
            ring_phase[n, phase.RING_PARAMETER_COLUMN_TUNING_EXPANSION_TEMPERATURE],
        )
        s0v[n] = s_l
        betav[n] = b_l
        for l in range(n_l):
            dpl[n, l] = dphi_dlamres(line_float[LF_LAM, l], junction[_JUNCTION_SHIFT, n, 0], trt[n, l])
    swing_capacitance_row(
        ring_float[RF_V_LO],
        ring_float[RF_V_HI],
        P.jt_grid,
        jt_c,
        jt_cum,
        ring_fill,
        ring_len_m,
        ring_float[RF_CJ],
    )
    # 9. [optics_in] optics inputs - the substep caches of the self-heating adapter
    # 9. [optics_in] optics inputs - the bounds of the self-heating solve
    optics.physics_bound_absorbed_power_temperature_response(
        packed_f, packed_i, P.dt_max_k, ring_float[RF_PMAX], ring_float[RF_D2P], ring_float[RF_DPDT]
    )
    # 10. [activity] data-activity heat of the junction and the driver
    for n in range(n_r):
        ring_float[RF_SWING_V, n] = ring_float[RF_V_HI, n] - ring_float[RF_V_LO, n]
    electrical.physics_switching_heat_row(
        ring_float[RF_CJ],
        ring_float[RF_SWING_V],
        P.dp_bitrate[b],
        ring_float[RF_TD],
        ring_float[RF_EN],
        ring_float[RF_RS],
        P.drv_r_out[b : b + 1],
        P.drv_p_static[b : b + 1],
        P.drv_e_tr[b : b + 1],
        0,
        ring_float[RF_PJ],
        ring_float[RF_PD],
    )
