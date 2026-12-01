# Report physical light, temperature and detuning at the end of an interval.
from __future__ import annotations

import math

import numpy as np
from numba import njit
from numpy.typing import NDArray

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
    KParams,
    KState,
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
    _packing_extension_offset,
)
from mrm.sim.tick.views import (
    _packing_optical_input_views,
    _packing_optical_output_views,
)
from mrm.units import C0


# compute true endpoint detuning, laser assignment and optical link metrics for one world.
# the controller observes sensor readings while this separate truth buffer supplies scoring and traces.
# axes - N = rings, L = laser lines, F = ring float fields, I = ring integer fields, B = ring flag fields.
# axes - T = ring truth fields, A = laser fields, Z = packed float slots, V = monitor parameters, J = packed integer slots.
# axes - C = phase parameters, M = per-ring monitor parameters.
@njit(cache=True, _nrt=False, inline="always")
def _physics_evaluate_world_truth(
    n_r: int,  # n_r = n_r (1) - number of physical rings - type int
    n_l: int,  # n_l = n_l (1) - number of laser lines - type int
    ring_float: NDArray[np.float64],  # ring_float = ring_float (mixed units) - ring optical, thermal, electrical and scoring fields - type float64 ndarray, shape (F, N)
    ring_int: NDArray[np.int64],  # ring_int = ring_int (mixed units) - ring orders, assigned lines and heater registers - type int64 ndarray, shape (I, N)
    ring_bool: NDArray[np.bool_],  # ring_bool = ring_bool (1) - ring flags including wrong-line and heater command-latch events - type bool ndarray, shape (B, N)
    truth: NDArray[np.float64],  # truth = y (mixed units) - true endpoint values for recording and scoring - type float64 ndarray, shape (T, N)
    line_float: NDArray[np.float64],  # line_float = line_float (mixed units) - laser wavelengths and incident chip powers - type float64 ndarray, shape (A, L)
    truth_line: NDArray[np.float64],  # truth_line = truth_line (mixed units) - chip input power, terminal bus power and wavelength by line - type float64 ndarray, shape (3, L)
    t_base: float,  # t_base = t_base (K) - end-of-interval base temperature including XPU rise - type float
    packed_f: NDArray[np.float64],  # packed_f = packed_f (mixed units) - mutable optical tables and solver workspace - type float64 ndarray, shape (Z,)
    packed_i: NDArray[np.int64],  # packed_i = packed_i (1) - optical dimensions and offsets in the packed float row - type int64 ndarray, shape (J,)
    pw: NDArray[np.float64],  # pw = pw (mixed units) - world monitor gains and dark-current parameters - type float64 ndarray, shape (V,)
    mo_pr: NDArray[np.float64],  # mo_pr = mo_pr (mixed units) - monitor responsivity and stray-light parameters per ring - type float64 ndarray, shape (N, M)
    ring_phase: NDArray[np.float64],  # ring_phase = ring_phase (mixed units) - cold phase parameters for each ring - type float64 ndarray, shape (N, C)
    junction: NDArray[np.float64],  # junction = junction (mixed units) - resonance shifts, capacitances and resistances for both voltage levels - type float64 ndarray, shape (3, N, 2)
    fwhm_b: NDArray[np.float64],  # fwhm_b = fwhm_b (Hz) - frequency linewidth for each ring - type float64 ndarray, shape (N,)
    wrong_window: float,  # wrong_window = wrong_window (1) - largest absolute wavelength detuning allowed in full linewidths - type float
    assign_mode: int,  # assign_mode = assign_mode (1) - assignment policy, zero for fixed lines and one for a common cyclic shift - type int
    with_db: bool,  # with_db = with_db (1) - whether to evaluate extinction and insertion loss in decibels - type bool
    dark_known: bool,  # dark_known = dark_known (1) - whether the monitor has evaluated dark current at this endpoint - type bool
    ws: NDArray[np.float64],  # ws = ws (mixed units) - cold laser wavelengths, Newton iterates and active flags - type float64 ndarray, shape (3, N)
) -> None:  # return = None (1) - writes ring and line truth, resonance orders, offsets and wrong-line flags - type None
    ring_rows, line_rows = _packing_optical_input_views(packed_f, packed_i)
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
    out_rl, out_r, out_l = _packing_optical_output_views(packed_f, packed_i)
    o_fwhm = _packing_extension_offset(packed_i, E_FWHM)
    # per ring - line search, exact detuning of the declared line, truth fields
    for n in range(n_r):
        # subtract the previous ring temperature, the reference used to prepare these optical coefficients.
        dT = ring_float[RF_T_RING, n] - tref[n]
        # integrate the temperature-dependent tuning slope through the quadratic thermal shift.
        shift = s0v[n] * (dT + 0.5 * betav[n] * dT * dT)  # thermal shift (m) from T_ref (the previous T_ring)
        dl = ring_int[RI_DECL, n]
        best = -1
        best_d = _INF
        order_decl = 0
        # the linewidth cache stores a complete laser spectrum for each ring.
        o_fw = o_fwhm + n * n_l
        # compare every available laser with its nearest longitudinal resonance order.
        for l in range(n_l):
            dpl_nl = dpl[n, l]
            # mean the two data-level phases and add the phase change from thermal tuning at this fixed laser wavelength.
            ph = 0.5 * (phi0r[n, l] + phi1r[n, l]) + dpl_nl * shift
            # m is the nearest longitudinal order, obtained by rounding phase in cycles.
            m = math.floor(ph / _TWO_PI + 0.5)
            # subtract the phase of that order to obtain the residual phase in radians.
            num = ph - _TWO_PI * m
            # retain the order at the assigned laser even when another laser is a closer match.
            if l == dl:
                order_decl = np.int64(m)
            # the allowed detuning in metres is the linewidth multiplied by the configured window.
            lim = (
                wrong_window * packed_f[_as_unsigned_array_index(o_fw + l)]
            )  # window x linewidth lam_l^2 fwhm_hz / c (m)
            # d = num / dpl = lambda_res - lambda_line (m, first order in d).
            # the division runs only for a line that can be inside the window - |num| > lim |dpl| (1 + 1e-12) gives fl(|num / dpl|) > lim, so the skipped lines are exactly the ones that the test below rejects (bit-identical).
            if abs(num) <= lim * abs(dpl_nl) * (1.0 + 1e-12):
                # convert residual phase to first-order detuning with the local resonance sensitivity.
                d = num / dpl_nl
                # keep the closest in-window laser and retain the earlier line on an exact tie.
                if abs(d) <= lim and abs(d) < best_d:
                    # the distance to beat on the next laser is the absolute detuning in metres.
                    best_d = abs(d)
                    best = l
        # compute the declared line's exact detuning for the nearest order.
        # shift the cold curve by the mean junction shift of the two NRZ levels at T_ref, plus the thermal shift since T_ref.
        # physics_resonance_detuning(ring_phase[n], lam_l, 0.5 (j0 + j1) + shift, order) = x_m - x_end.
        # the lockstep Newton loop below computes x_m.
        ring_int[RI_ORDER, n] = order_decl
        ring_int[RI_LINE_ON, n] = best
        # undo the mean junction shift and thermal shift to express the laser on the cold wavelength axis.
        x_end = line_float[LF_LAM, _as_unsigned_array_index(dl)] - (
            0.5 * (junction[_JUNCTION_SHIFT, n, 0] + junction[_JUNCTION_SHIFT, n, 1]) + shift
        )
        ws[0, n] = x_end  # ws rows - x_end, the Newton iterate x, 1.0 while the ring iterates
        ws[1, n] = x_end
        ws[2, n] = 1.0
    # solver_cold_phase_coordinate(ring_phase[n], x_end, order) of every ring, in lockstep
    for _ in range(5):
        busy = False
        # advance the Newton iterates together while preserving each ring’s independent stopping criterion.
        for n in range(n_r):
            # a fixed-point ring has already converged and needs no further phase evaluations.
            if ws[2, n] == 0.0:
                continue
            lam_r = ring_phase[n, phase.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH]
            ne = ring_phase[n, phase.RING_PARAMETER_COLUMN_EFFECTIVE_INDEX]
            ng = ring_phase[n, phase.RING_PARAMETER_COLUMN_GROUP_INDEX]
            dng = ring_phase[n, phase.RING_PARAMETER_COLUMN_GROUP_INDEX_WAVELENGTH_DERIVATIVE]
            ln = ring_phase[n, phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH]
            # x is this ring’s current Newton estimate of the cold resonance wavelength in metres.
            x = ws[1, n]
            # measure the iterate’s displacement from the nominal cold resonance in metres.
            dd = x - lam_r
            # evaluate the quadratic effective-index dispersion at the current cold wavelength.
            n_x = ne + (ne - ng) * dd / lam_r - 0.5 * dng * dd * dd / lam_r
            # the corresponding group index is n_g(x) = n(x) - x*n'(x).
            ng_x = ng + dng * dd + 0.5 * dng * dd * dd / lam_r
            # g is optical path length divided by wavelength minus the selected order, the residual in cycles.
            g = n_x * ln / x - float(ring_int[RI_ORDER, n])
            # Newton divides the phase residual by the slope -n_g(x)*L/x^2.
            x_new = x + g * x * x / (ng_x * ln)
            # a repeated floating-point wavelength produces identical subsequent Newton updates.
            if x_new == x:
                ws[2, n] = 0.0  # an exact fixed point (solver_cold_phase_coordinate stops here)
            else:
                # carry the improved wavelength into the next iteration for this ring.
                ws[1, n] = x_new
                busy = True
        # when every ring is at a fixed point the remaining Newton passes would repeat their values.
        if not busy:
            break
    # truth fields
    # combine the solved detuning with each ring’s endpoint optical and electrical outputs.
    for n in range(n_r):
        dl = ring_int[RI_DECL, n]
        dlu = _as_unsigned_array_index(dl)
        lam_l = line_float[LF_LAM, dlu]
        # subtract the cold laser coordinate from the solved wavelength of the assigned order.
        det_decl = ws[1, n] - ws[0, n]
        order_decl = ring_int[RI_ORDER, n]
        best = ring_int[RI_LINE_ON, n]
        ring_float[RF_DET, n] = det_decl
        # convert the full frequency linewidth to a wavelength half-width using lambda squared over c.
        hw = 0.5 * lam_l * lam_l * fwhm_b[n] / C0
        truth[TR_T_RING, n] = ring_float[RF_T_RING, n]
        truth[TR_T_HEATER, n] = ring_float[RF_T_HEATER, n]
        truth[TR_T_PD, n] = ring_float[RF_T_PD, n]
        truth[TR_P_HEATER, n] = ring_float[RF_HE_P, n]
        # report the same deposited optical power used to heat this ring.
        pabs = out_r[optics.RING_OUTPUT_ROW_TOTAL_ABSORBED_POWER, n]
        ring_float[RF_P_ABS, n] = pabs
        truth[TR_P_ABS, n] = pabs
        # adding the signed detuning to the assigned laser gives the actual resonance wavelength.
        truth[TR_LAM_RES, n] = lam_l + det_decl
        truth[TR_DET, n] = det_decl
        # express the signed detuning in resonance half-widths.
        truth[TR_DET_HW, n] = det_decl / hw
        truth[TR_P_DROP, n] = out_r[optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER, n]
        # photocurrent is effective responsivity times the sum of drop power and leaked background power.
        i_sig = (
            pw[PW_GAIN_SCALE]
            * mo_pr[n, PR_RESP]
            * (
                out_r[optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER, n]
                + mo_pr[n, PR_BG] * ring_float[RF_P_BG, n]
            )
        )
        # the monitor’s cached dark current already corresponds to the endpoint photodiode temperature.
        if dark_known:
            # add optical photocurrent and thermally generated dark current to get total monitor current.
            truth[TR_I_MON, n] = i_sig + ring_float[RF_I_DARK, n]
        else:
            # evaluate dark current at the photodiode temperature when this call precedes monitor sampling.
            truth[TR_I_MON, n] = i_sig + physics_photodiode_dark_current(
                pw[PW_DARK_I0], ring_float[RF_T_PD, n], pw[PW_DARK_T0], pw[PW_DARK_EA]
            )
        # look up the incident and both transmitted powers at the declared laser only.
        pin = out_rl[optics.RING_LINE_OUTPUT_ROW_INPUT_POWER, n, dlu]
        t1 = out_rl[optics.RING_LINE_OUTPUT_ROW_LEVEL_ONE_THROUGH_POWER, n, dlu]
        t0 = out_rl[optics.RING_LINE_OUTPUT_ROW_LEVEL_ZERO_THROUGH_POWER, n, dlu]
        truth[TR_P_IN, n] = pin
        truth[TR_OMA, n] = ring_float[RF_OMA, n]
        # normalize the absolute modulation by incident power, assigning zero when the line is unilluminated.
        rel = abs(t1 - t0) / pin if pin > 0.0 else 0.0
        truth[TR_RELOMA, n] = rel
        # these logarithmic diagnostics are needed for selected records and final snapshots.
        if with_db:
            # select the brighter data level to measure both extinction and insertion loss.
            hi = t1 if t1 > t0 else t0
            # the dimmer data level sets the denominator of the extinction ratio.
            lo = t0 if t1 > t0 else t1
            # extinction is 10*log10(bright/dim) with infinite contrast assigned for zero dim power.
            truth[TR_ER, n] = 10.0 * math.log10(hi / lo) if lo > 0.0 else _INF
            # insertion loss is -10*log10(bright/input), with infinity flagging unavailable positive powers.
            truth[TR_IL, n] = -10.0 * math.log10(hi / pin) if (pin > 0.0 and hi > 0.0) else _INF
        # record actuator and monitor settings beside their optical response at the same endpoint.
        truth[TR_CODE, n] = ring_int[RI_HE_REG, n]
        truth[TR_BIAS, n] = ring_float[RF_BI_VAVG, n]
        truth[TR_ORDER, n] = order_decl
        truth[TR_T_BASE, n] = t_base
        truth[TR_MON_CODE, n] = ring_int[RI_MO_LATEST, n]
        truth[TR_ORACLE, n] = ring_float[RF_ORACLE, n]
        # pair each ring’s declared channel with its receiver error probability.
        truth[TR_DECL, n] = dl
        truth[TR_BER, n] = ring_float[
            RF_BER, n
        ]  # ber_from_oma of ring_float[RF_OMA], set with it (_physics_advance_world_steps)
    # wrong line against the declared assignment (metrics.allowed_assignments)
    for n in range(n_r):
        lo_ = ring_int[RI_LINE_ON, n]
        # w is the wrong-line flag, initially clear for rings with no identified laser.
        w = False
        # a fixed assignment requires the observed and declared laser indices to agree.
        if lo_ >= 0 and assign_mode == 0:
            w = lo_ != ring_int[RI_DECL, n]
        # when barrel shifts are allowed, identify the common offset across rings.
        elif lo_ >= 0 and assign_mode == 1:
            # an in-window ring is wrong only when its offset differs from the common shift.
            # a cyclic assignment compares ring-to-line displacements modulo the number of lasers.
            off = (lo_ - ring_int[RI_DECL, n]) % n_l
            # the common (most frequent) offset of the rings that sit on a line - a barrel shift is allowed (PAT-1)
            best_c = -1
            best_o = 0
            # test each observed cyclic offset as a candidate for the common shift.
            for candidate_ring in range(n_r):
                lm = ring_int[RI_LINE_ON, candidate_ring]
                # an off-resonance ring supplies no observed laser for the offset vote.
                if lm < 0:
                    continue
                # compute a candidate offset modulo the laser count so edge crossings wrap consistently.
                om = (lm - ring_int[RI_DECL, candidate_ring]) % n_l
                # c is the number of in-window rings voting for the candidate offset.
                c = 0
                # count how many in-window rings share this candidate shift.
                for q in range(n_r):
                    lq = ring_int[RI_LINE_ON, q]
                    # only rings assigned a measured line may vote for the candidate offset.
                    if lq >= 0 and (lq - ring_int[RI_DECL, q]) % n_l == om:
                        # each matching ring contributes one vote for this shift.
                        c += 1
                # choose the most frequent shift, breaking equal counts toward the smallest offset.
                if c > best_c or (c == best_c and om < best_o):
                    best_c = c
                    best_o = om
            w = off != best_o
        ring_bool[RB_WRONG, n] = w
        truth[TR_LINE_ON, n] = lo_
    # record the terminal power spectrum by physical laser index.
    for l in range(n_l):
        # save the line’s launch and output powers beside the laser wavelength.
        truth_line[0, l] = line_float[LF_PCHIP, l]  # chip input power (W)
        truth_line[1, l] = out_l[optics.LASER_LINE_OUTPUT_ROW_BUS_OUTPUT_POWER, l]  # bus output power (W)
        truth_line[2, l] = line_float[LF_LAM, l]  # line wavelength (m)


# write world b's end-of-step truth through the tuple-based interface to `_physics_evaluate_world_truth`.
@njit(cache=True)
def physics_record_world_truth(
    P: KParams,  # P = P (1) - plant parameters including phase, linewidth and assignment settings - type KParams
    S: KState,  # S = s (mixed units) - world state and endpoint truth buffers - type KState
    b: int,  # b = b (1) - index of this simulated world - type int
) -> None:  # return = None (1) - writes all truth diagnostics for world b - type None
    # request final decibel diagnostics and evaluate dark current from the current photodiode temperature.
    _physics_evaluate_world_truth(P.n_rings, P.n_lines, S.ring_float[b], S.ring_int[b], S.ring_bool[b], S.truth[b], S.line_float[b],
             S.truth_line[b], S.world_float[b, WF_T_BASE1], S.selfheat_float[b], P.selfheat_int[b], P.mo_pw[b],
             P.mo_pr[b], P.ph_ring[b], S.junction[b], P.fwhm_hz[b], P.wrong_window, P.assign_mode, True, False,
             np.empty((3, P.n_rings)))
