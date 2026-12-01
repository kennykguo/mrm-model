# Calculate the modulation available at the best feasible heater setting.
from __future__ import annotations

import math

from numba import njit

from mrm.plant import optics
from mrm.sim.tick.layout import (
    _JUNCTION_SHIFT,
    _TWO_PI,
    LF_LAM,
    RF_ORACLE,
    RF_ORACLE_UNR,
    RF_RHO,
    RF_T_RING,
    RI_DECL,
)
from mrm.sim.tick.optical_state import (
    cold_coordinate,
)
from mrm.units import C0


# find each ring's best current relative OMA over a heater-detuning scan.
# scan the mean resonance over +-1.5 FWHM.
# maximize |T1 - T0| at the declared line's through
# port where static self-heating loop gain G dP_abs/dlambda_res < 1.
# G = s(T) Z_opt,self (m/W).
# only the declared line's absorption slope counts.
# other lines are assumed at least 2.29 nm away.
# RF_ORACLE_UNR stores the maximum without the stability limit.
# preserve the NRZ phase difference and use the plant's exact ring model at each scan point.
# P.lock_ref_mode = 1 writes the best stable detuning to S.m_ref (m).
# if no point is stable, use the unrestricted maximum.
# refine with a parabola through neighboring points and convert with `cold_coordinate`.
# this is the oracle lock reference in mrm.sim.metrics.
@njit(cache=True)
def _oracle(P, S, b):
    _oracle_a(P.n_rings, S.ring_float[b], S.ring_int[b], S.selfheat_float[b], P.selfheat_int[b], S.oracle_phi[b],
              S.oracle_k2t[b], S.oracle_k2d[b], S.oracle_amp[b], S.oracle_trt[b], S.oracle_psi[b], S.oracle_res0[b],
              S.oracle_res1[b], S.oracle_cw[b], S.oracle_fw[b], S.line_float[b], P.ph_ring[b], S.junction[b],
              P.fwhm_hz[b], P.z_opt_self[b], P.lock_ref_mode, S.m_ref[b])


# run `_oracle` on one world's arrays without the numba runtime.
# phi, rk2t, rk2d, ra, rtrt and rpsi (n_pts,) hold scan-point ring inputs.
# res0 and res1 hold RING_RESPONSE_* response rows at each NRZ level.
# cw and fw are workspaces.
# all are scratch arrays from S.oracle_*.
@njit(cache=True, _nrt=False)
def _oracle_a(
    n_r,
    ring_float,
    ring_int,
    packed_f,
    packed_i,
    phi,
    rk2t,
    rk2d,
    ra,
    rtrt,
    rpsi,
    res0,
    res1,
    cw,
    fw,
    line_float,
    ring_phase,
    junction,
    fwhm_b,
    z_opt_b,
    lock_ref_mode,
    m_ref,
):
    (
        _p_in,
        _bus_t2,
        _bus_t2_out,
        _p1,
        phi0r,
        phi1r,
        _phi0,
        _phi1,
        a0,
        a1,
        e0,
        e1,
        psi,
        k2t,
        k2d,
        trt,
        dpl,
        tref,
        s0v,
        betav,
        rbk,
        _p_cur,
        out_rl,
        _out_r,
        _out_l,
        _cw,
        _fw,
        _bus_order,
        _bus_pos,
    ) = optics.packing_view_self_heating_optical_state(packed_f, packed_i)
    npts = phi.shape[0]
    for n in range(n_r):
        dl = ring_int[RI_DECL, n]
        lam = line_float[LF_LAM, dl]
        fwhm = lam * lam * fwhm_b[n] / C0
        dphi = phi1r[n, dl] - phi0r[n, dl]
        mean = 0.5 * (phi0r[n, dl] + phi1r[n, dl])
        m = math.floor(mean / _TWO_PI + 0.5)
        temperature_change_k = ring_float[RF_T_RING, n] - tref[n]
        tuning_slope_m_per_k = s0v[n] * (1.0 + betav[n] * temperature_change_k)
        self_heating_gain_m_per_w = (
            z_opt_b[n] * tuning_slope_m_per_k
        )  # static resonance shift per absorbed power (m/W)
        pin = out_rl[optics.RING_LINE_OUTPUT_ROW_INPUT_POWER, n, dl]
        q1 = (
            ring_float[RF_RHO, n]
            if packed_i[optics.SELF_HEATING_HEADER_INDEX_TWO_DATA_LEVELS_FLAG] != 0
            else 0.0
        )
        for lvl in range(2):
            for i in range(npts):
                d = (-1.5 + 3.0 * i / (npts - 1)) * fwhm
                phi[i] = _TWO_PI * m + dpl[n, dl] * d + (-0.5 if lvl == 0 else 0.5) * dphi
                rk2t[i] = k2t[n, dl]
                rk2d[i] = k2d[n, dl]
                ra[i] = a0[n, dl] if lvl == 0 else a1[n, dl]
                rtrt[i] = trt[n, dl]
                rpsi[i] = psi[n, dl]
            optics.physics_evaluate_ring_response_per_input_watt(
                phi,
                rpsi,
                rk2t,
                rk2d,
                ra,
                rtrt,
                rbk[n],
                True,
                cw,
                fw,
                res0 if lvl == 0 else res1,
            )
        best = 0.0
        best_u = 0.0
        i_best = -1
        i_best_u = 0
        for i in range(npts):
            rel = abs(
                res1[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, i]
                - res0[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, i]
            )
            d_absorbed_power_d_resonance_wavelength = (
                pin
                * (
                    (1.0 - q1)
                    * e0[n, dl]
                    * res0[
                        optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE, i
                    ]
                    + q1
                    * e1[n, dl]
                    * res1[
                        optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE, i
                    ]
                )
                * dpl[n, dl]
            )
            if rel > best_u:
                best_u = rel
                i_best_u = i
            if self_heating_gain_m_per_w * d_absorbed_power_d_resonance_wavelength < 1.0 and rel > best:
                best = rel
                i_best = i
        ring_float[RF_ORACLE, n] = best
        ring_float[RF_ORACLE_UNR, n] = best_u
        if lock_ref_mode == 1:
            ib = i_best if i_best >= 0 else i_best_u
            d_ib = (-1.5 + 3.0 * ib / (npts - 1)) * fwhm
            # the scan step is 0.02 FWHM (~7 pm in g26) - refine the maximum by the vertex of the parabola through ib and its neighbours when they lie on the same side of the stability limit (a lock reference must be finer than the 5 pm lock threshold)
            if ib > 0 and ib < npts - 1:
                ok = True
                if i_best >= 0:
                    for j in (ib - 1, ib + 1):
                        sl = (
                            pin
                            * (
                                (1.0 - q1)
                                * e0[n, dl]
                                * res0[
                                    optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE,
                                    j,
                                ]
                                + q1
                                * e1[n, dl]
                                * res1[
                                    optics.RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE,
                                    j,
                                ]
                            )
                            * dpl[n, dl]
                        )
                        if not self_heating_gain_m_per_w * sl < 1.0:
                            ok = False
                if ok:
                    ym = abs(
                        res1[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, ib - 1]
                        - res0[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, ib - 1]
                    )
                    y0 = abs(
                        res1[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, ib]
                        - res0[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, ib]
                    )
                    yp = abs(
                        res1[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, ib + 1]
                        - res0[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, ib + 1]
                    )
                    den = ym - 2.0 * y0 + yp
                    if den < 0.0:
                        off = 0.5 * (ym - yp) / den
                        off = -0.5 if off < -0.5 else (0.5 if off > 0.5 else off)
                        d_ib = d_ib + off * 3.0 / (npts - 1) * fwhm
            # scan point d_ib has the mean phase 2 pi m + dpl d_ib at the line - its exact detuning is x_m - x(phase)
            x_now = lam - (
                0.5 * (junction[_JUNCTION_SHIFT, n, 0] + junction[_JUNCTION_SHIFT, n, 1])
                + s0v[n]
                * (temperature_change_k + 0.5 * betav[n] * temperature_change_k * temperature_change_k)
            )
            x_m = cold_coordinate(ring_phase[n], x_now, float(m))
            m_ref[n] = x_m - cold_coordinate(ring_phase[n], x_m, m + dpl[n, dl] * d_ib / _TWO_PI)
