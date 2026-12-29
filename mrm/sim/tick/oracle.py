# Calculate the modulation available at the best feasible heater setting.
from __future__ import annotations

import math

import numpy as np
from numba import njit
from numpy.typing import NDArray

from mrm.plant import optics
from mrm.sim.tick.layout import (
    KParams,
    KState,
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
    solver_cold_phase_coordinate,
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
# when the stable scan has no positive modulation, the detuning reference falls back to the unrestricted peak.
# refine with a parabola through neighboring points and convert with `solver_cold_phase_coordinate`.
# this is the oracle lock reference in mrm.sim.metrics.
@njit(cache=True)
def _physics_record_oracle_for_world(
    P: KParams,  # P = config (mixed units) - world optical parameters, self-heating gains and reference selection - type KParams
    S: KState,  # S = state (mixed units) - optical state, scan workspace and reference buffers - type KState
    b: int,  # b = b (1) - index of this simulated world - type int
) -> None:  # return = None (1) - writes the optical modulation reference and optional lock detuning for this world - type None
    # supply this world’s optical parameters and reusable phase-grid buffers to the scan.
    _physics_scan_ring_modulation(P.n_rings, S.ring_float[b], S.ring_int[b], S.selfheat_float[b], P.selfheat_int[b], S.oracle_phi[b],
              S.oracle_k2t[b], S.oracle_k2d[b], S.oracle_amp[b], S.oracle_trt[b], S.oracle_psi[b], S.oracle_res0[b],
              S.oracle_res1[b], S.oracle_cw[b], S.oracle_fw[b], S.line_float[b], P.ph_ring[b], S.junction[b],
              P.fwhm_hz[b], P.z_opt_self[b], P.lock_ref_mode, S.m_ref[b])


# scan the declared laser line for the largest stable modulation while preserving the NRZ phase separation.
# RF_ORACLE stores the stable modulation, and RF_ORACLE_UNR records the unrestricted peak.
# axes - N = rings, L = lasers, D = detuning scan points, F = ring float fields, I = ring integer fields.
# axes - A = laser fields, C = ring phase parameters, Y = response fields, W = complex scratch rows, U = real scratch rows.
# axes - Z = packed float slots, J = packed integer slots.
@njit(cache=True, _nrt=False)
def _physics_scan_ring_modulation(
    n_r: int,  # n_r = n_r (1) - number of physical rings - type int
    ring_float: NDArray[np.float64],  # ring_float = ring_float (mixed units) - current temperatures and data probabilities, with stable and unrestricted modulation outputs - type float64 ndarray, shape (F, N)
    ring_int: NDArray[np.int64],  # ring_int = ring_int (mixed units) - ring indices including the declared laser line - type int64 ndarray, shape (I, N)
    packed_f: NDArray[np.float64],  # packed_f = packed_f (mixed units) - mutable optical tables and solver workspace - type float64 ndarray, shape (Z,)
    packed_i: NDArray[np.int64],  # packed_i = packed_i (1) - optical dimensions and offsets in the packed float row - type int64 ndarray, shape (J,)
    phi: NDArray[np.float64],  # phi = phi (rad) - round-trip phase values at trial detunings - type float64 ndarray, shape (D,)
    rk2t: NDArray[np.float64],  # rk2t = rk2t (1) - through coupler power fraction at each scan point - type float64 ndarray, shape (D,)
    rk2d: NDArray[np.float64],  # rk2d = rk2d (1) - drop coupler power fraction at each scan point - type float64 ndarray, shape (D,)
    ra: NDArray[np.float64],  # ra = ra (1) - round-trip field amplitude at the selected data level - type float64 ndarray, shape (D,)
    rtrt: NDArray[np.float64],  # rtrt = rtrt (s) - round-trip group delay held across trial detunings - type float64 ndarray, shape (D,)
    rpsi: NDArray[np.float64],  # rpsi = rpsi (rad) - coupler phase held across trial detunings - type float64 ndarray, shape (D,)
    res0: NDArray[np.float64],  # res0 = res0 (mixed units) - level-zero field response and derivatives per input watt - type float64 ndarray, shape (Y, D)
    res1: NDArray[np.float64],  # res1 = res1 (mixed units) - level-one field response and derivatives per input watt - type float64 ndarray, shape (Y, D)
    cw: NDArray[np.complex128],  # cw = cw (mixed units) - complex scratch rows for the field solve - type complex128 ndarray, shape (W, D)
    fw: NDArray[np.float64],  # fw = fw (mixed units) - real scratch rows for the field solve - type float64 ndarray, shape (U, D)
    line_float: NDArray[np.float64],  # line_float = line_float (mixed units) - laser wavelengths and incident chip powers - type float64 ndarray, shape (A, L)
    ring_phase: NDArray[np.float64],  # ring_phase = ring_phase (mixed units) - cold phase parameters for each ring - type float64 ndarray, shape (N, C)
    junction: NDArray[np.float64],  # junction = junction (mixed units) - resonance shifts, capacitances and resistances for both voltage levels - type float64 ndarray, shape (3, N, 2)
    fwhm_b: NDArray[np.float64],  # fwhm_b = fwhm_b (Hz) - frequency linewidth for each ring - type float64 ndarray, shape (N,)
    z_opt_b: NDArray[np.float64],  # z_opt_b = z_opt_b (K/W) - steady same-ring thermal response per absorbed watt - type float64 ndarray, shape (N,)
    lock_ref_mode: int,  # lock_ref_mode = mode (1) - one requests the scan-derived detuning reference - type int
    m_ref: NDArray[np.float64],  # m_ref = m_ref (m) - destination for the optional detuning lock reference - type float64 ndarray, shape (N,)
) -> None:  # return = None (1) - stores both modulation maxima and optionally the refined detuning in metres - type None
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
    # use each ring’s parameters and its assigned laser for the scan.
    for n in range(n_r):
        dl = ring_int[RI_DECL, n]
        lam = line_float[LF_LAM, dl]
        # convert the frequency linewidth to metres using the magnitude of dlambda/df = lambda^2/c.
        fwhm = lam * lam * fwhm_b[n] / C0
        # hold the phase difference between the two driven NRZ levels fixed across the heater scan.
        dphi = phi1r[n, dl] - phi0r[n, dl]
        # average the two reference phases to select the longitudinal mode.
        mean = 0.5 * (phi0r[n, dl] + phi1r[n, dl])
        # m is the nearest resonance order, found by rounding the mean phase in cycles.
        m = math.floor(mean / _TWO_PI + 0.5)
        # measure the current temperature relative to the optical expansion point.
        temperature_change_k = ring_float[RF_T_RING, n] - tref[n]
        # differentiate the quadratic thermal wavelength shift at the current temperature.
        tuning_slope_m_per_k = s0v[n] * (1.0 + betav[n] * temperature_change_k)
        # multiply K/W by m/K to obtain the steady wavelength shift per absorbed watt.
        self_heating_gain_m_per_w = (
            z_opt_b[n] * tuning_slope_m_per_k
        )  # static resonance shift per absorbed power (m/W)
        pin = out_rl[optics.RING_LINE_OUTPUT_ROW_INPUT_POWER, n, dl]
        # use the observed ones probability when both data levels contribute to heating, otherwise use the zero level.
        q1 = (
            ring_float[RF_RHO, n]
            if packed_i[optics.SELF_HEATING_HEADER_INDEX_TWO_DATA_LEVELS_FLAG] != 0
            else 0.0
        )
        # modulation requires both transmitted powers, even when heating uses a single data level.
        for lvl in range(2):
            # evaluate each data level on the same uniformly spaced detuning grid.
            for i in range(npts):
                # d is trial wavelength detuning in metres, spanning three linewidths centred on the chosen order.
                d = (-1.5 + 3.0 * i / (npts - 1)) * fwhm
                # add the detuning phase and half the NRZ phase difference with the sign for the selected level.
                phi[i] = _TWO_PI * m + dpl[n, dl] * d + (-0.5 if lvl == 0 else 0.5) * dphi
                rk2t[i] = k2t[n, dl]
                rk2d[i] = k2d[n, dl]
                # attenuation is voltage dependent, so select the field retention for the current NRZ level.
                ra[i] = a0[n, dl] if lvl == 0 else a1[n, dl]
                rtrt[i] = trt[n, dl]
                rpsi[i] = psi[n, dl]
            # keep the two level responses separately so their transmitted powers and absorption slopes can be compared.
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
        # compare the modulation and thermal feedback gain at each trial detuning.
        for i in range(npts):
            # relative modulation is the magnitude of the difference in transmitted fractions per incident watt.
            rel = abs(
                res1[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, i]
                - res0[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, i]
            )
            # chain rule through phase - weight both levels’ loss slopes by incident power and absorption share, then multiply by dphi/dlambda_r.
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
            # retain the strongest modulation over all sampled detunings.
            if rel > best_u:
                best_u = rel
                i_best_u = i
            # static heat balance has a restoring slope when the wavelength feedback gain is below unity.
            if self_heating_gain_m_per_w * d_absorbed_power_d_resonance_wavelength < 1.0 and rel > best:
                best = rel
                i_best = i
        ring_float[RF_ORACLE, n] = best
        ring_float[RF_ORACLE_UNR, n] = best_u
        # a scan-derived lock target requires a detuning as well as a maximum modulation.
        if lock_ref_mode == 1:
            # if no stable trial beat zero modulation, use the unrestricted peak for the reference detuning.
            ib = i_best if i_best >= 0 else i_best_u
            # map the selected grid index back to the physical detuning in metres.
            d_ib = (-1.5 + 3.0 * ib / (npts - 1)) * fwhm
            # the scan step is 0.02 FWHM (~7 pm in lightmatter_2026_eight_ring_transmitter) - refine the maximum by the vertex of the parabola through ib and its neighbours when they lie on the same side of the stability limit (a lock reference must be finer than the 5 pm lock threshold)
            if ib > 0 and ib < npts - 1:
                ok = True
                # a peak selected for stability may be interpolated only between stable neighbors.
                if i_best >= 0:
                    # both adjacent grid points must meet the feedback criterion for the same stable branch.
                    for j in (ib - 1, ib + 1):
                        # chain rule through phase - the weighted absorbed-power slope per radian times dphi/dlambda_r gives watts per metre.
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
                        # a neighbor with unit or larger thermal loop gain invalidates the stable-branch fit.
                        if not self_heating_gain_m_per_w * sl < 1.0:
                            ok = False
                # fit the local peak only after the adjacent grid points pass the stability test.
                if ok:
                    # evaluate relative modulation at the grid point immediately before the peak.
                    ym = abs(
                        res1[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, ib - 1]
                        - res0[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, ib - 1]
                    )
                    # the central modulation is the sampled maximum.
                    y0 = abs(
                        res1[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, ib]
                        - res0[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, ib]
                    )
                    # evaluate relative modulation at the grid point immediately after the peak.
                    yp = abs(
                        res1[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, ib + 1]
                        - res0[optics.RING_RESPONSE_ROW_THROUGH_POWER_FRACTION, ib + 1]
                    )
                    # the second difference gives the sign and magnitude of the fitted parabola’s curvature.
                    den = ym - 2.0 * y0 + yp
                    # only a concave-down parabola has a local maximum.
                    if den < 0.0:
                        # the vertex lies half the left-right modulation difference divided by the second difference, in grid steps.
                        off = 0.5 * (ym - yp) / den
                        # limit the refinement to half a cell on either side of the selected sample.
                        off = -0.5 if off < -0.5 else (0.5 if off > 0.5 else off)
                        # multiply the fractional cell shift by the grid spacing to correct the physical detuning.
                        d_ib = d_ib + off * 3.0 / (npts - 1) * fwhm
            # scan point d_ib has the mean phase 2 pi m + dpl d_ib at the line - its exact detuning is x_m - x(phase)
            # remove the average junction shift and the integrated thermal shift to obtain the cold laser coordinate.
            x_now = lam - (
                0.5 * (junction[_JUNCTION_SHIFT, n, 0] + junction[_JUNCTION_SHIFT, n, 1])
                + s0v[n]
                * (temperature_change_k + 0.5 * betav[n] * temperature_change_k * temperature_change_k)
            )
            # invert the cold phase curve at the selected integer order to locate its exact resonance.
            x_m = solver_cold_phase_coordinate(ring_phase[n], x_now, float(m))
            # the difference between the cold resonance and the cold coordinate at the refined phase is the exact detuning.
            m_ref[n] = x_m - solver_cold_phase_coordinate(ring_phase[n], x_m, m + dpl[n, dl] * d_ib / _TWO_PI)
