# Report physical light, temperature and detuning at the end of an interval.
from __future__ import annotations

import math

import numpy as np
from numba import njit

from mrm.plant import optics, phase
from mrm.plant.sensing import (
    PR_BG,
    PR_RESP,
    PW_DARK_EA,
    PW_DARK_I0,
    PW_DARK_T0,
    PW_GAIN_SCALE,
    physics_photodiode_dark_current,
)
from mrm.sim.tick.layout import (
    _INF,
    _JUNCTION_SHIFT,
    _TWO_PI,
    LF_LAM,
    LF_PCHIP,
    RB_WRONG,
    RF_BER,
    RF_BI_VAVG,
    RF_DET,
    RF_HE_P,
    RF_I_DARK,
    RF_OMA,
    RF_ORACLE,
    RF_P_ABS,
    RF_P_BG,
    RF_T_HEATER,
    RF_T_PD,
    RF_T_RING,
    RI_DECL,
    RI_HE_REG,
    RI_LINE_ON,
    RI_MO_LATEST,
    RI_ORDER,
    TR_BER,
    TR_BIAS,
    TR_CODE,
    TR_DECL,
    TR_DET,
    TR_DET_HW,
    TR_ER,
    TR_I_MON,
    TR_IL,
    TR_LAM_RES,
    TR_LINE_ON,
    TR_MON_CODE,
    TR_OMA,
    TR_ORACLE,
    TR_ORDER,
    TR_P_ABS,
    TR_P_DROP,
    TR_P_HEATER,
    TR_P_IN,
    TR_RELOMA,
    TR_T_BASE,
    TR_T_HEATER,
    TR_T_PD,
    TR_T_RING,
    WF_T_BASE1,
    _as_unsigned_array_index,
)
from mrm.sim.tick.optical_state import (
    E_FWHM,
    _ext_offset,
)
from mrm.sim.tick.views import (
    _input_row_views,
    _output_row_views,
)
from mrm.units import C0


# truth and oracle
# write one world's truth arrays at the end of the last step.
# truth has shape (N_TR, N), with rows from mrm.sim.metrics.TRUTH_FIELDS.
# truth_line (3, L) holds chip input power (W), bus output power (W) and wavelength (m).
# also update RF_DET (m), RI_ORDER, RI_LINE_ON and RB_WRONG against the declared line.
# controllers never receive truth.
# pw = P.mo_pw[b], mo_pr = P.mo_pr[b], ring_phase = P.ph_ring[b] and fwhm_b = P.fwhm_hz[b].
# with_db also computes er_db and il_db when records or the block's final output need them.
# dark_known reuses the monitor's RF_I_DARK (A), else compute it here.
# ws (3, N) is scratch.
# run `resonance_detuning` Newton iterations for all rings in lockstep.
# each ring keeps its own iterate sequence and fixed-point stop, so independent division chains overlap while preserving every result.
@njit(cache=True, _nrt=False, inline="always")
def _truth_a(
    n_r,
    n_l,
    ring_float,
    ring_int,
    ring_bool,
    truth,
    line_float,
    truth_line,
    t_base,
    packed_f,
    packed_i,
    pw,
    mo_pr,
    ring_phase,
    junction,
    fwhm_b,
    wrong_window,
    assign_mode,
    with_db,
    dark_known,
    ws,
):
    ring_rows, line_rows = _input_row_views(packed_f, packed_i)
    phi0r, phi1r, dpl = (
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_REFERENCE_ROUND_TRIP_PHASE],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_REFERENCE_ROUND_TRIP_PHASE],
        line_rows[optics.SELF_HEATING_RING_LINE_ROW_PHASE_RESONANCE_WAVELENGTH_DERIVATIVE],
    )
    tref, s0v, betav = (
        ring_rows[optics.SELF_HEATING_RING_ROW_REFERENCE_TEMPERATURE],
        ring_rows[optics.SELF_HEATING_RING_ROW_REFERENCE_THERMAL_TUNING_SLOPE],
        ring_rows[optics.SELF_HEATING_RING_ROW_RELATIVE_THERMAL_TUNING_CURVATURE],
    )
    out_rl, out_r, out_l = _output_row_views(packed_f, packed_i)
    o_fwhm = _ext_offset(packed_i, E_FWHM)
    # per ring - line search, exact detuning of the declared line, truth fields
    for n in range(n_r):
        dT = ring_float[RF_T_RING, n] - tref[n]
        shift = s0v[n] * (dT + 0.5 * betav[n] * dT * dT)  # thermal shift (m) from T_ref (the previous T_ring)
        dl = ring_int[RI_DECL, n]
        best = -1
        best_d = _INF
        order_decl = 0
        o_fw = o_fwhm + n * n_l
        for l in range(n_l):
            dpl_nl = dpl[n, l]
            ph = 0.5 * (phi0r[n, l] + phi1r[n, l]) + dpl_nl * shift
            m = math.floor(ph / _TWO_PI + 0.5)
            num = ph - _TWO_PI * m
            if l == dl:
                order_decl = np.int64(m)
            lim = (
                wrong_window * packed_f[_as_unsigned_array_index(o_fw + l)]
            )  # window x linewidth lam_l^2 fwhm_hz / c (m)
            # d = num / dpl = lambda_res - lambda_line (m, first order in d).
            # the division runs only for a line that can be inside the window - |num| > lim |dpl| (1 + 1e-12) gives fl(|num / dpl|) > lim, so the skipped lines are exactly the ones that the test below rejects (bit-identical).
            if abs(num) <= lim * abs(dpl_nl) * (1.0 + 1e-12):
                d = num / dpl_nl
                if abs(d) <= lim and abs(d) < best_d:
                    best_d = abs(d)
                    best = l
        # compute the declared line's exact detuning for the nearest order.
        # shift the cold curve by the mean junction shift of the two NRZ levels at T_ref, plus the thermal shift since T_ref.
        # resonance_detuning(ring_phase[n], lam_l, 0.5 (j0 + j1) + shift, order) = x_m - x_end.
        # the lockstep Newton loop below computes x_m.
        ring_int[RI_ORDER, n] = order_decl
        ring_int[RI_LINE_ON, n] = best
        x_end = line_float[LF_LAM, _as_unsigned_array_index(dl)] - (
            0.5 * (junction[_JUNCTION_SHIFT, n, 0] + junction[_JUNCTION_SHIFT, n, 1]) + shift
        )
        ws[0, n] = x_end  # ws rows - x_end, the Newton iterate x, 1.0 while the ring iterates
        ws[1, n] = x_end
        ws[2, n] = 1.0
    # cold_coordinate(ring_phase[n], x_end, order) of every ring, in lockstep
    for _ in range(5):
        busy = False
        for n in range(n_r):
            if ws[2, n] == 0.0:
                continue
            lam_r = ring_phase[n, phase.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH]
            ne = ring_phase[n, phase.RING_PARAMETER_COLUMN_EFFECTIVE_INDEX]
            ng = ring_phase[n, phase.RING_PARAMETER_COLUMN_GROUP_INDEX]
            dng = ring_phase[n, phase.RING_PARAMETER_COLUMN_GROUP_INDEX_WAVELENGTH_DERIVATIVE]
            ln = ring_phase[n, phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH]
            x = ws[1, n]
            dd = x - lam_r
            n_x = ne + (ne - ng) * dd / lam_r - 0.5 * dng * dd * dd / lam_r
            ng_x = ng + dng * dd + 0.5 * dng * dd * dd / lam_r
            g = n_x * ln / x - float(ring_int[RI_ORDER, n])
            x_new = x + g * x * x / (ng_x * ln)
            if x_new == x:
                ws[2, n] = 0.0  # an exact fixed point (cold_coordinate stops here)
            else:
                ws[1, n] = x_new
                busy = True
        if not busy:
            break
    # truth fields
    for n in range(n_r):
        dl = ring_int[RI_DECL, n]
        dlu = _as_unsigned_array_index(dl)
        lam_l = line_float[LF_LAM, dlu]
        det_decl = ws[1, n] - ws[0, n]
        order_decl = ring_int[RI_ORDER, n]
        best = ring_int[RI_LINE_ON, n]
        ring_float[RF_DET, n] = det_decl
        hw = 0.5 * lam_l * lam_l * fwhm_b[n] / C0
        truth[TR_T_RING, n] = ring_float[RF_T_RING, n]
        truth[TR_T_HEATER, n] = ring_float[RF_T_HEATER, n]
        truth[TR_T_PD, n] = ring_float[RF_T_PD, n]
        truth[TR_P_HEATER, n] = ring_float[RF_HE_P, n]
        pabs = out_r[optics.RING_OUTPUT_ROW_TOTAL_ABSORBED_POWER, n]
        ring_float[RF_P_ABS, n] = pabs
        truth[TR_P_ABS, n] = pabs
        truth[TR_LAM_RES, n] = lam_l + det_decl
        truth[TR_DET, n] = det_decl
        truth[TR_DET_HW, n] = det_decl / hw
        truth[TR_P_DROP, n] = out_r[optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER, n]
        i_sig = (
            pw[PW_GAIN_SCALE]
            * mo_pr[n, PR_RESP]
            * (
                out_r[optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER, n]
                + mo_pr[n, PR_BG] * ring_float[RF_P_BG, n]
            )
        )
        if dark_known:
            truth[TR_I_MON, n] = i_sig + ring_float[RF_I_DARK, n]
        else:
            truth[TR_I_MON, n] = i_sig + physics_photodiode_dark_current(
                pw[PW_DARK_I0], ring_float[RF_T_PD, n], pw[PW_DARK_T0], pw[PW_DARK_EA]
            )
        pin = out_rl[optics.RING_LINE_OUTPUT_ROW_INPUT_POWER, n, dlu]
        t1 = out_rl[optics.RING_LINE_OUTPUT_ROW_LEVEL_ONE_THROUGH_POWER, n, dlu]
        t0 = out_rl[optics.RING_LINE_OUTPUT_ROW_LEVEL_ZERO_THROUGH_POWER, n, dlu]
        truth[TR_P_IN, n] = pin
        truth[TR_OMA, n] = ring_float[RF_OMA, n]
        rel = abs(t1 - t0) / pin if pin > 0.0 else 0.0
        truth[TR_RELOMA, n] = rel
        if with_db:
            hi = t1 if t1 > t0 else t0
            lo = t0 if t1 > t0 else t1
            truth[TR_ER, n] = 10.0 * math.log10(hi / lo) if lo > 0.0 else _INF
            truth[TR_IL, n] = -10.0 * math.log10(hi / pin) if (pin > 0.0 and hi > 0.0) else _INF
        truth[TR_CODE, n] = ring_int[RI_HE_REG, n]
        truth[TR_BIAS, n] = ring_float[RF_BI_VAVG, n]
        truth[TR_ORDER, n] = order_decl
        truth[TR_T_BASE, n] = t_base
        truth[TR_MON_CODE, n] = ring_int[RI_MO_LATEST, n]
        truth[TR_ORACLE, n] = ring_float[RF_ORACLE, n]
        truth[TR_DECL, n] = dl
        truth[TR_BER, n] = ring_float[
            RF_BER, n
        ]  # ber_from_oma of ring_float[RF_OMA], set with it (_world_loop)
    # wrong line against the declared assignment (metrics.allowed_assignments)
    for n in range(n_r):
        lo_ = ring_int[RI_LINE_ON, n]
        w = False
        if lo_ >= 0 and assign_mode == 0:
            w = lo_ != ring_int[RI_DECL, n]
        elif lo_ >= 0 and assign_mode == 1:
            off = (lo_ - ring_int[RI_DECL, n]) % n_l
            # the common (most frequent) offset of the rings that sit on a line - a barrel shift is allowed (PAT-1)
            best_c = -1
            best_o = 0
            for m in range(n_r):
                lm = ring_int[RI_LINE_ON, m]
                if lm < 0:
                    continue
                om = (lm - ring_int[RI_DECL, m]) % n_l
                c = 0
                for q in range(n_r):
                    lq = ring_int[RI_LINE_ON, q]
                    if lq >= 0 and (lq - ring_int[RI_DECL, q]) % n_l == om:
                        c += 1
                if c > best_c or (c == best_c and om < best_o):
                    best_c = c
                    best_o = om
            w = off != best_o
        ring_bool[RB_WRONG, n] = w
        truth[TR_LINE_ON, n] = lo_
    for l in range(n_l):
        truth_line[0, l] = line_float[LF_PCHIP, l]  # chip input power (W)
        truth_line[1, l] = out_l[optics.LASER_LINE_OUTPUT_ROW_BUS_OUTPUT_POWER, l]  # bus output power (W)
        truth_line[2, l] = line_float[LF_LAM, l]  # line wavelength (m)


# write world b's end-of-step truth through the tuple-based interface to `_truth_a`.
@njit(cache=True)
def truth_row(P, S, b):
    _truth_a(P.n_rings, P.n_lines, S.ring_float[b], S.ring_int[b], S.ring_bool[b], S.truth[b], S.line_float[b],
             S.truth_line[b], S.world_float[b, WF_T_BASE1], S.selfheat_float[b], P.selfheat_int[b], P.mo_pw[b],
             P.mo_pr[b], P.ph_ring[b], S.junction[b], P.fwhm_hz[b], P.wrong_window, P.assign_mode, True, False,
             np.empty((3, P.n_rings)))
