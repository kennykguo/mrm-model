# Apply the bias DAC and update the voltage, optical coefficients and switching heat of each ring.
from __future__ import annotations

import math

import numpy as np
from numba import njit
from numpy.typing import NDArray

from mrm.core import rng
from mrm.plant import electrical, optics, phase
from mrm.sim.tick.charge import (
    physics_swing_capacitance_row,
)
from mrm.sim.tick.layout import (
    KParams,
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
    physics_shifted_phase_sensitivity,
)
from mrm.sim.tick.views import (
    _helper_world_row,
)
from mrm.units import C0


# update bias and NRZ voltages, then prepare optical and switching-heat inputs for the same interval.
# axes - N = rings, L = laser lines, R = one shared row or one per ring, G = bias grid nodes, D = FIFO slots, K = DAC bits.
# axes - V = scenario slots, I = integer fields, B = Boolean fields, H = byte fields, F = floating-point fields.
# axes - C = ring phase parameters, A = laser fields, Z = packed float slots, J = packed integer slots.
@njit(cache=True, _nrt=False)
def physics_prepare_ring_drive(
    P: KParams,  # P = P (1) - plant parameters including DAC timing and thermal tuning - type KParams
    n_r: int,  # n_r = n_r (1) - number of physical rings - type int
    bi_vmin: NDArray[np.float64],  # bi_vmin = bi_vmin (V) - minimum reverse voltage of the bias DAC - type float64 ndarray, shape (R,)
    bi_vmax: NDArray[np.float64],  # bi_vmax = bi_vmax (V) - maximum reverse voltage of the bias DAC - type float64 ndarray, shape (R,)
    bi_code_max: int,  # bi_code_max = bi_code_max (codes) - largest unsigned bias code - type int
    v0: NDArray[np.float64],  # v0 = v0 (mixed units) - scenario signals at the start of the tick - type float64 ndarray, shape (V,)
    off_bias_v: int,  # off_bias_v = off_bias_v (1) - first absolute bias voltage in the scenario vector - type int
    ring_int: NDArray[np.int64],  # ring_int = ring_int (mixed units) - integer registers, commands and cached DAC codes - type int64 ndarray, shape (I, N)
    ring_bool: NDArray[np.bool_],  # ring_bool = ring_bool (1) - command validity flags - type bool ndarray, shape (B, N)
    ring_int8: NDArray[np.int8],  # ring_int8 = ring_int8 (1) - pending-write and clipping flags - type int8 ndarray, shape (H, N)
    k: int,  # k = k (ticks) - current plant tick - type int
    fact: NDArray[np.int64],  # fact = fact (codes) - fast controller heater and bias offsets concatenated in ring order - type int64 ndarray, length twice N
    bi_fifo: NDArray[np.int64],  # bi_fifo = bi_fifo (codes) - ring buffers for delayed bias writes - type int64 ndarray, shape (N, D)
    bi_lat: int,  # bi_lat = bi_lat (ticks) - register-to-converter latency - type int
    ring_float: NDArray[np.float64],  # ring_float = ring_float (mixed units) - voltages, temperatures and switching heat - type float64 ndarray, shape (F, N)
    bi_bit_err: NDArray[np.float64],  # bi_bit_err = bi_bit_err (LSB) - binary DAC bit-weight errors - type float64 ndarray, shape (R, K)
    bi_bow: NDArray[np.float64],  # bi_bow = bi_bow (LSB) - DAC midscale nonlinearity - type float64 ndarray, shape (R,)
    bi_noise: NDArray[np.float64],  # bi_noise = bi_noise (codes) - rms bias noise in converter codes - type float64 ndarray, shape (R,)
    bi_key: np.uint64,  # bi_key = bi_key (1) - random key for this world’s bias noise - type uint64
    bi_slew: NDArray[np.float64],  # bi_slew = bi_slew (V/s) - maximum voltage slew rates - type float64 ndarray, shape (R,)
    bi_settle: NDArray[np.float64],  # bi_settle = bi_settle (s) - settling time constants - type float64 ndarray, shape (R,)
    b: int,  # b = b (1) - index of this simulated world - type int
    ring_phase: NDArray[np.float64],  # ring_phase = ring_phase (mixed units) - cold phase parameters for each ring - type float64 ndarray, shape (N, C)
    line_float: NDArray[np.float64],  # line_float = line_float (mixed units) - laser wavelengths and incident chip powers - type float64 ndarray, shape (A, L)
    jt_dn: NDArray[np.float64],  # jt_dn = jt_dn (1) - effective index change over the reverse-bias grid - type float64 ndarray, shape (G,)
    jt_al: NDArray[np.float64],  # jt_al = jt_al (1/m) - junction power-loss coefficients on the bias grid - type float64 ndarray, shape (G,)
    jt_c: NDArray[np.float64],  # jt_c = jt_c (F/m) - capacitance per active length on the bias grid - type float64 ndarray, shape (G,)
    jt_rs: NDArray[np.float64],  # jt_rs = jt_rs (ohm*m) - series resistance times active length on the bias grid - type float64 ndarray, shape (G,)
    phi0r: NDArray[np.float64],  # phi0r = phi0r (rad) - round-trip phase at data level zero - type float64 ndarray, shape (N, L)
    phi1r: NDArray[np.float64],  # phi1r = phi1r (rad) - round-trip phase at data level one - type float64 ndarray, shape (N, L)
    a0: NDArray[np.float64],  # a0 = a0 (1) - retained round-trip field amplitude at data level zero - type float64 ndarray, shape (N, L)
    a1: NDArray[np.float64],  # a1 = a1 (1) - retained round-trip field amplitude at data level one - type float64 ndarray, shape (N, L)
    e0: NDArray[np.float64],  # e0 = e0 (1) - absorbed share of intrinsic optical loss at data level zero - type float64 ndarray, shape (N, L)
    e1: NDArray[np.float64],  # e1 = e1 (1) - absorbed share of intrinsic optical loss at data level one - type float64 ndarray, shape (N, L)
    trt: NDArray[np.float64],  # trt = trt (s) - round-trip group delay at data level zero - type float64 ndarray, shape (N, L)
    junction: NDArray[np.float64],  # junction = junction (mixed units) - resonance shifts, capacitances and resistances for both voltage levels - type float64 ndarray, shape (3, N, 2)
    ph_ws: NDArray[np.float64],  # ph_ws = ph_ws (mixed units) - temporary rows used to evaluate ring phase - type float64 ndarray, shape (6, N)
    packed_f: NDArray[np.float64],  # packed_f = packed_f (mixed units) - mutable optical tables and solver workspace - type float64 ndarray, shape (Z,)
    packed_i: NDArray[np.int64],  # packed_i = packed_i (1) - optical dimensions and offsets in the packed float row - type int64 ndarray, shape (J,)
    k2t: NDArray[np.float64],  # k2t = k2t (1) - through coupler power fractions - type float64 ndarray, shape (N, L)
    k2d: NDArray[np.float64],  # k2d = k2d (1) - drop coupler power fractions - type float64 ndarray, shape (N, L)
    n_l: int,  # n_l = n_l (1) - number of laser lines - type int
    o_fwhm: int,  # o_fwhm = o_fwhm (1) - start of the packed per-ring wavelength-linewidth table - type int
    fwhm_b: NDArray[np.float64],  # fwhm_b = fwhm_b (Hz) - frequency linewidth for each ring - type float64 ndarray, shape (N,)
    p_in: NDArray[np.float64],  # p_in = p_in (W) - input spectrum for the optical bus - type float64 ndarray, shape (L,)
    p1: NDArray[np.float64],  # p1 = p1 (1) - probability of data level one - type float64 ndarray, shape (N,)
    tref: NDArray[np.float64],  # tref = tref (K) - optical reference temperature at interval start - type float64 ndarray, shape (N,)
    s0v: NDArray[np.float64],  # s0v = s0v (m/K) - thermal tuning slope at reference temperature - type float64 ndarray, shape (N,)
    betav: NDArray[np.float64],  # betav = betav (1/K) - relative curvature at reference temperature - type float64 ndarray, shape (N,)
    dpl: NDArray[np.float64],  # dpl = dpl (rad/m) - phase sensitivity to a rigid resonance shift - type float64 ndarray, shape (N, L)
    jt_cum: NDArray[np.float64],  # jt_cum = jt_cum (C/m) - charge per active length integrated over reverse bias - type float64 ndarray, shape (G,)
    ring_fill: NDArray[np.float64],  # ring_fill = ring_fill (1) - junction coverage fraction - type float64 ndarray, shape (R,)
    ring_len_m: NDArray[np.float64],  # ring_len_m = ring_len_m (m) - ring circumference - type float64 ndarray, shape (R,)
) -> None:  # return = None (1) - writes the settled drive, optical coefficients and heat inputs in place - type None
    # 7. [bias] bias DAC path, as mrm.plant.electrical.physics_bias_tick_row - the command is the scenario's
    # absolute bias (when the scenario owns tx.bias) or the controller's.
    # the fast-kernel offset comes before the latency FIFO.
    # the DAC noise is the counter-RNG normal of stream dac_bias at (ring, tick k, slot 0), drawn on the redraw ticks only
    # a scenario-owned bias supplies absolute voltages, which first need conversion to DAC commands.
    if P.bias_ctrl == 0:
        # quantize each requested reverse bias using the voltage range of that ring.
        for n in range(n_r):
            lo = bi_vmin[electrical.helper_shared_axis_index(bi_vmin, n)]
            # one DAC count spans the full voltage range divided by the largest code.
            lsb = (bi_vmax[electrical.helper_shared_axis_index(bi_vmax, n)] - lo) / bi_code_max
            # the scenario stores adjacent absolute voltages in ring order.
            vs = v0[off_bias_v + n]
            # an unspecified absolute voltage selects the low end of the converter range.
            if not math.isfinite(vs):
                vs = lo
            # round the voltage above the lower rail to the nearest DAC code.
            cf = np.rint((vs - lo) / lsb)
            # clip the requested code to the representable unsigned range.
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
    # combine the latched register with this tick’s optional fast-control correction.
    for n in range(n_r):
        cb = ring_int[RI_BI_REG, n]
        # fast control contributes an offset before the delayed write.
        if P.fast_on != 0:
            # the second half of the fast-action vector contains the bias-code offsets.
            cb += fact[n_r + n]  # the fast kernel's bias offset (codes)
            # a negative corrected code saturates at the low rail.
            if cb < 0:
                cb = 0
            # a corrected code above full scale saturates at the high rail.
            elif cb > bi_code_max:
                cb = bi_code_max
        ring_int[RI_BI_EFF, n] = cb
    electrical.physics_delay_register_row(ring_int[RI_BI_EFF], bi_fifo, k, bi_lat, ring_int[RI_BI_CODE])
    # each ring has its own code-dependent voltage transfer.
    for n in range(n_r):
        # the DAC transfer of a code is a constant - recomputed only when the code changes (exact)
        cb = ring_int[RI_BI_CODE, n]
        # a held code reuses its previously calculated voltage target.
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
    # hold one noise sample between redraw ticks to preserve the configured noise update period.
    if k % P.bi_noise_per == 0:
        # each ring receives its own noise draw at the same redraw tick.
        for n in range(n_r):
            # convert rms noise from code units to volts with the local DAC voltage step.
            lsb = (
                bi_vmax[electrical.helper_shared_axis_index(bi_vmax, n)] - bi_vmin[electrical.helper_shared_axis_index(bi_vmin, n)]
            ) / bi_code_max
            amp = bi_noise[electrical.helper_shared_axis_index(bi_noise, n)]
            # scale a unit-normal variate by the rms voltage, or use zero for a noiseless DAC.
            ring_float[RF_BI_HOLD, n] = amp * lsb * rng.helper_normal_draw(bi_key, n, k, 0) if amp != 0.0 else 0.0
    # the target seen by the settling model includes the held converter noise.
    for n in range(n_r):
        # add the held noise voltage to the static DAC transfer.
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
    # apply the scenario bias offset after the converter dynamics.
    for n in range(n_r):
        off = ring_float[RF_BOFF, n]
        # add the external bias to the interval-average voltage used for NRZ levels.
        ring_float[RF_BI_VAVG, n] = ring_float[RF_BI_VAVG, n] + off
        # add the same external bias to the settled endpoint voltage.
        ring_float[RF_BI_VEND, n] = ring_float[RF_BI_YO, n] + off
    # 8. [nrz] NRZ levels - level 1 is the higher reverse voltage (the integrator assumption)
    for n in range(n_r):
        ring_int8[R8_LFLAGS, n] = 0
    electrical.physics_binary_voltage_levels_row(
        ring_float[RF_BI_VAVG],
        ring_float[RF_SWING_V],
        _helper_world_row(P.drv_level, b),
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
    # coupler fractions and wavelength linewidths depend on line wavelength and fixed ring parameters.
    if lines_new:
        phase.physics_evaluate_coupler_power_fractions(ring_phase, line_float[LF_LAM], k2t, k2d)
        # convert each ring’s frequency linewidth to a wavelength interval.
        for n in range(n_r):
            # the frequency-to-wavelength conversion uses the particular laser wavelength.
            for l in range(n_l):
                # the magnitude of dlambda/df is lambda squared over c, so delta_lambda = lambda^2 * delta_f / c.
                packed_f[o_fwhm + n * n_l + l] = (
                    line_float[LF_LAM, l] * line_float[LF_LAM, l] * fwhm_b[n] / C0
                )
    # supply the optical bus with the incident power of each laser line.
    for l in range(n_l):
        p_in[l] = line_float[LF_PCHIP, l]
    # set each ring’s data weights and local thermal expansion point for the heat solve.
    for n in range(n_r):
        p1[n] = ring_float[RF_RHO, n]
        # take the arithmetic mean of the two level resistances for the switching-heat model.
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
        # compute phase sensitivity at each laser and the level-zero resonance shift.
        for l in range(n_l):
            dpl[n, l] = physics_shifted_phase_sensitivity(line_float[LF_LAM, l], junction[_JUNCTION_SHIFT, n, 0], trt[n, l])
    physics_swing_capacitance_row(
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
    # use the actual swing after clipping when calculating capacitive switching power.
    for n in range(n_r):
        # the available voltage swing is the difference between the two modeled data levels.
        ring_float[RF_SWING_V, n] = ring_float[RF_V_HI, n] - ring_float[RF_V_LO, n]
    # charge, voltage swing and transition rate set the electrical power dissipated by switching.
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
