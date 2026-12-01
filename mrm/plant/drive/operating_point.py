# Study steady heater feedback, converter transfer curves and data heating at specified operating points.
from __future__ import annotations

from typing import Any
from numpy.typing import ArrayLike
from numpy.typing import NDArray
import math
import numpy as np
from mrm.plant.drive.constants import (
    DRIVER_LAWS, LAW_CURRENT, LAW_POWER, LAW_VOLTAGE,
)
from mrm.plant.drive.heater_step import (
    solver_heater_power_row,
)
from mrm.plant.drive.junction_response import (
    physics_switching_heat_row,
)
from mrm.plant.drive.packing import (
    packing_dac_bit_errors, validation_driver_full_scales,
)
from mrm.plant.drive.registers import (
    packing_operating_point_row, physics_heater_drive_target_row, physics_normalized_dac_drive,
)


# static helpers
# static heater operating point with the TCR feedback solved exactly (vectorized over code or drive_frac).
# Steady state of the heater-resistor observer - T_H - T0 = t_base_minus_ref_k + R_th,H*P.
# use steady thermal resistance as the heater solver’s temperature gain per watt.
# at the reference base temperature, voltage drive satisfies P*(1 + alpha*R_th,H*P) = V^2/R0.
# r_th_heater_k_per_w - R_th,H in K/W.
# returns dict p_w (W), v_v (V), i_a (A), r_ohm (ohm), u, flags (arrays shaped like the input).
# axes - B = simulated worlds, K = DAC bit weights, N = rings or lanes.
def solver_static_heater_balance(
    code: ArrayLike | None = None,  # code = c (codes) - requested converter code - type array-like, broadcast to (...) or None
    *,
    law: str | int = "voltage",  # law = law (1) - voltage, current or power drive law - type str | int
    drive_frac: ArrayLike | None = None,  # drive_frac = u (1) - normalized drive supplied directly - type array-like, broadcast to (...) or None
    bits: int = 16,  # bits = n_bit (bits) - converter resolution - type int scalar
    v_full_scale_v: ArrayLike = np.inf,  # v_full_scale_v = V_FS (V) - full-scale drive voltage - type array-like, broadcast to (...)
    i_full_scale_a: ArrayLike = np.inf,  # i_full_scale_a = I_FS (A) - full-scale drive current - type array-like, broadcast to (...)
    p_full_scale_w: ArrayLike = np.inf,  # p_full_scale_w = P_FS (W) - full-scale regulated power - type array-like, broadcast to (...)
    compliance_v: ArrayLike = np.inf,  # compliance_v = V_comp (V) - maximum driver compliance voltage - type array-like, broadcast to (...)
    r_cold_ohm: ArrayLike,  # r_cold_ohm = R_0 (ohm) - heater resistance at reference temperature - type array-like, broadcast to (...)
    tcr_per_k: ArrayLike,  # tcr_per_k = alpha_R (1/K) - heater resistance temperature coefficient - type array-like, broadcast to (...)
    r_th_heater_k_per_w: ArrayLike,  # r_th_heater_k_per_w = R_th (K/W) - static heater-to-heater thermal resistance - type array-like, broadcast to (...)
    t_base_minus_ref_k: ArrayLike = 0.0,  # t_base_minus_ref_k = T_base-T_0 (K) - baseline temperature rise above the resistance reference - type array-like, broadcast to (...)
    bit_err_lsb: ArrayLike | None = None,  # bit_err_lsb = epsilon_j (LSB) - DAC mismatch by bit with optional device and ring axes - type array-like, broadcast to (B,N,K) or None
    inl_bow_lsb: ArrayLike = 0.0,  # inl_bow_lsb = b_INL (LSB) - midscale endpoint-normalized transfer bow - type array-like, broadcast to (...)
) -> (
    dict  # return = state (mixed units) - power, voltage, current, hot resistance, drive fraction and flags at the supplied shape - type dict
):
    # resolve the selected drive law before checking its required full scale.
    law_c = DRIVER_LAWS[law] if isinstance(law, str) else int(law)
    validation_driver_full_scales(np.array([law_c]), 1, 1, np.atleast_2d(np.asarray(v_full_scale_v, float)),
                       np.atleast_2d(np.asarray(i_full_scale_a, float)),
                       np.atleast_2d(np.asarray(p_full_scale_w, float)))
    # convert DAC codes through the measured transfer when the drive fraction is unspecified.
    if drive_frac is None:
        c = np.asarray(code, dtype=np.int64)
        shape = c.shape
        flat = np.ascontiguousarray(c.reshape(-1))
        u = np.empty(flat.size)
        # match bit errors to the width of the active converter.
        be = packing_dac_bit_errors(bit_err_lsb, 1, 1, bits, "bit_err_lsb")[0]
        physics_heater_drive_target_row(flat, bits, be, np.atleast_1d(np.asarray(inl_bow_lsb, float)), u)
    else:
        # a supplied drive fraction already includes the DAC transfer.
        u = np.ascontiguousarray(np.asarray(drive_frac, dtype=np.float64).reshape(-1))
        shape = np.shape(drive_frac)
    M = u.size


    outs = [np.zeros(M) for _ in range(4)]
    flags = np.zeros(M, np.int8)
    solver_heater_power_row(u, law_c, packing_operating_point_row(M, t_base_minus_ref_k), packing_operating_point_row(M, r_th_heater_k_per_w), packing_operating_point_row(M, r_cold_ohm), packing_operating_point_row(M, tcr_per_k),
                     np.zeros(1), packing_operating_point_row(M, v_full_scale_v), packing_operating_point_row(M, i_full_scale_a), packing_operating_point_row(M, p_full_scale_w), packing_operating_point_row(M, compliance_v),
                     outs[0], outs[1], outs[2], outs[3], flags)
    return {"p_w": outs[0].reshape(shape), "v_v": outs[1].reshape(shape), "i_a": outs[2].reshape(shape),
            "r_ohm": outs[3].reshape(shape), "u": u.reshape(shape), "flags": flags.reshape(shape)}


# static incremental heater gain dP/dcode (W/code), including the TCR feedback.
# a central difference of heater_steady_state over +-h codes.
# it is the quantity a gain-scheduled controller needs.
# for voltage and current drive P ~ code^2, so dP/dcode grows in proportion to the code - for power drive P ~ code, so dP/dcode is constant.
def physics_incremental_heater_gain(
    code: ArrayLike,  # code = c (codes) - requested converter code - type array-like, broadcast to (...)
    h: int = 1,  # h = delta_c (codes) - half-width of the difference interval - type int scalar
    **kw: Any,  # kw = options (field units) - keyword settings for the selected hardware model - type Any
) -> (
    float | NDArray[np.float64]  # return = dP/dc (W/code) - heater power gain over the clipped code interval at the broadcast input shape - type float | NDArray[np.float64]
):
    # c is the DAC code at which to estimate the local heater gain.
    c = np.asarray(code, dtype=np.int64)
    bits = kw.get("bits", 16)
    # clip the difference interval at both rails and divide by the actual code separation.
    hi = np.minimum(c + h, (1 << bits) - 1)
    # clip the lower probe to zero so the finite difference uses valid codes.
    lo = np.maximum(c - h, 0)
    # divide the power difference by the actual spacing of the two probe codes.
    return (solver_static_heater_balance(hi, **kw)["p_w"] - solver_static_heater_balance(lo, **kw)["p_w"]) / (hi - lo)


# compute the heater's small-signal electrothermal loop gain.
# when no temperature rise is supplied, use R_th,H*P_H.
# current drive gives L=alpha*R_th,H*P_H/(1+alpha*(T_H-T_0)).
# voltage gives the negative of that value, and regulated power gives zero.
# the closed-loop static gain multiplier is 1/(1-L).
# with current drive and self-heating alone, that multiplier is exactly 1+alpha*R_th,H*P_H.
def physics_electrothermal_loop_gain(
    law: str | int,  # law = law (1) - voltage, current or power drive law - type str | int
    p_w: ArrayLike,  # p_w = P_H (W) - steady heater power - type array-like, broadcast to (...)
    tcr_per_k: ArrayLike,  # tcr_per_k = alpha_R (1/K) - heater resistance temperature coefficient - type array-like, broadcast to (...)
    r_th_heater_k_per_w: ArrayLike,  # r_th_heater_k_per_w = R_th (K/W) - static heater-to-heater thermal resistance - type array-like, broadcast to (...)
    t_heater_minus_ref_k: ArrayLike | None = None,  # t_heater_minus_ref_k = T_H-T_0 (K) - hot heater rise above resistance reference - type array-like, broadcast to (...) or None
) -> (
    float | NDArray[np.float64]  # return = L_ET (1) - signed gain around the power-temperature loop at the broadcast input shape - type float | NDArray[np.float64]
):
    # use the drive law to determine how a resistance change affects power.
    law_c = DRIVER_LAWS[law] if isinstance(law, str) else int(law)
    # p is the settled heater power in watts.
    p = np.asarray(p_w, dtype=np.float64)
    # a is alpha_R, the fractional resistance change per kelvin at the reference temperature.
    a = np.asarray(tcr_per_k, dtype=np.float64)
    rth = np.asarray(r_th_heater_k_per_w, dtype=np.float64)
    # use the supplied heater rise or the steady rise from its own dissipated power.
    dth = rth * p if t_heater_minus_ref_k is None else np.asarray(t_heater_minus_ref_k, dtype=np.float64)
    # the loop magnitude is thermal resistance times power times the hot resistance's fractional temperature slope.
    mag = a * rth * p / (1.0 + a * dth)
    # at fixed current, increasing resistance increases the dissipated power.
    if law_c == LAW_CURRENT:
        return mag
    # regulated power removes the dependence on resistance, giving zero loop gain.
    if law_c == LAW_POWER:
        return np.zeros_like(mag)
    # at fixed voltage, increasing resistance reduces the dissipated power.
    if law_c == LAW_VOLTAGE:
        return -mag
    raise ValueError(f"unknown heater drive law {law_c}")


# find the static gain change caused by electrothermal feedback.
def physics_static_feedback_gain_factor(
    loop_gain: ArrayLike,  # loop_gain = L_ET (1) - small-signal electrothermal loop gain - type array-like, broadcast to (...)
) -> (
    float | NDArray[np.float64]  # return = G/G_0 (1) - static gain relative to fixed resistance at the broadcast input shape - type float | NDArray[np.float64]
):
    # closing the thermal loop gives gain equal to one plus loop gain times that same closed gain.
    return 1.0 / (1.0 - np.asarray(loop_gain, dtype=np.float64))


# find the voltage margin of a current-driven heater.
# a negative margin means the current source saturates.
def physics_compliance_voltage_margin(
    i_a: ArrayLike,  # i_a = I_H (A) - heater current - type array-like, broadcast to (...)
    r_cold_ohm: ArrayLike,  # r_cold_ohm = R_0 (ohm) - heater resistance at reference temperature - type array-like, broadcast to (...)
    tcr_per_k: ArrayLike,  # tcr_per_k = alpha_R (1/K) - heater resistance temperature coefficient - type array-like, broadcast to (...)
    t_heater_minus_ref_k: ArrayLike,  # t_heater_minus_ref_k = T_H-T_0 (K) - hot heater rise above resistance reference - type array-like, broadcast to (...)
    compliance_v: ArrayLike,  # compliance_v = V_comp (V) - maximum driver compliance voltage - type array-like, broadcast to (...)
) -> (
    float | NDArray[np.float64]  # return = V_comp-I R (V) - remaining drive voltage before saturation at the broadcast input shape - type float | NDArray[np.float64]
):
    # use the hot resistance to calculate the voltage the requested current would require.
    # r is the hot heater resistance in ohms after the temperature correction.
    r = np.asarray(r_cold_ohm, float) * (1.0 + np.asarray(tcr_per_k, float) * np.asarray(t_heater_minus_ref_k, float))
    # subtract the required resistive drop from the available compliance voltage.
    return np.asarray(compliance_v, float) - np.asarray(i_a, float) * r


# convert standard-normal mismatch draws to DAC bit-weight errors in LSB.
# bit i sums 2^i independent unit elements, so its error standard deviation grows as sqrt(2^i).
# choose unit-element sigma = dnl_sigma_lsb/sqrt(2^n_bits - 1).
# the major mid-scale carry then has DNL standard deviation dnl_sigma_lsb.
# z has shape (..., n_bits), from the counter RNG's variation stream.
# axes - K = DAC bit weights.
def physics_dac_bit_weight_errors(
    dnl_sigma_lsb: float,  # dnl_sigma_lsb = sigma_DNL (LSB) - target RMS differential nonlinearity at the major carry - type float scalar
    n_bits: int,  # n_bits = n_bit (bits) - converter resolution - type int scalar
    z: ArrayLike,  # z = z (1) - standard normal noise draw - type array-like, broadcast to (...,K)
) -> (
    NDArray[np.float64]  # return = epsilon_j (LSB) - bit mismatch errors preserving the draw shape - type float64 ndarray, shape (...,K)
):
    z = np.asarray(z, dtype=np.float64)
    # one independent mismatch draw is needed for each binary bit weight.
    if z.shape[-1] != n_bits:
        raise ValueError("z must end in an axis of length n_bits")
    # normalize unit-element variance to match the specified error at the major carry.
    su = dnl_sigma_lsb / math.sqrt((1 << n_bits) - 1)
    # independent unit errors add in variance so a bit's RMS error scales with the square root of its weight.
    return z * su * np.sqrt(2.0 ** np.arange(n_bits))


# return the full transfer fraction, endpoint INL in LSB, and DNL in LSB.
# fraction and INL have 2^n_bits entries.
# DNL has one fewer entry.
# evaluate up to 12 bits with dac_frac.
# for wider DACs, use the same binary-weight formula in vectorized form.
# axes - C = DAC codes, K = DAC bit weights.
def physics_dac_transfer_curve(
    n_bits: int,  # n_bits = n_bit (bits) - converter resolution - type int scalar
    bit_err_lsb: ArrayLike | None = None,  # bit_err_lsb = epsilon_j (LSB) - DAC mismatch by bit with optional device and ring axes - type array-like, broadcast to (K,) or None
    inl_bow_lsb: float = 0.0,  # inl_bow_lsb = b_INL (LSB) - midscale endpoint-normalized transfer bow - type float scalar
) -> tuple[
    NDArray[np.float64],  # return[0] = u (1) - normalized DAC output at each code - type float64 ndarray, shape (C,)
    NDArray[np.float64],  # return[1] = INL (LSB) - transfer deviation at each code - type float64 ndarray, shape (C,)
    NDArray[np.float64],  # return[2] = DNL (LSB) - step-size error between adjacent codes - type float64 ndarray, shape (C-1,)
]:
    # include both rails when measuring integral and differential nonlinearity.
    codes = np.arange(1 << n_bits, dtype=np.int64)
    # an ideal binary DAC has zero bit-weight error at every bit.
    bit_errors_lsb = np.zeros(n_bits) if bit_err_lsb is None else np.asarray(bit_err_lsb, float)
    # use the scalar transfer for short sweeps and evaluate the same weights together for wider codes.
    fractions = (
        np.array([physics_normalized_dac_drive(int(c), n_bits, bit_errors_lsb, float(inl_bow_lsb)) for c in codes])
        if n_bits <= 12 else None
    )
    if fractions is None:  # vectorized path for wide DACs
        # add each bit's mismatch in LSB units to its ideal binary weight.
        bit_weights = 2.0 ** np.arange(n_bits) + bit_errors_lsb
        # extract each bit to select its contribution to the DAC output.
        active_bits = ((codes[:, None] >> np.arange(n_bits)[None, :]) & 1).astype(np.float64)
        # normalize ideal codes by the largest unsigned code.
        ideal_fractions = codes / ((1 << n_bits) - 1)
        # sum the active bit weights, add the midscale bow and normalize to the measured endpoint.
        fractions = (
            active_bits @ bit_weights + inl_bow_lsb * 4 * ideal_fractions * (1 - ideal_fractions)
        ) / bit_weights.sum()
    # convert the normalized sweep to LSB before comparing with ideal code increments.
    full_scale_code = (1 << n_bits) - 1
    # express the normalized output in ideal code steps.
    output_codes = fractions * full_scale_code
    # integral nonlinearity is the departure from the ideal code in LSBs.
    inl_lsb = output_codes - codes
    # differential nonlinearity is the excess of each adjacent output step over one LSB.
    dnl_lsb = np.diff(output_codes) - 1.0
    return (
        fractions,
        inl_lsb,
        dnl_lsb,
    )


# compute junction and driver heat from data transitions.
# broadcast the inputs, call data_activity_heat_row, and restore their common shape.
def physics_data_heat_at_operating_points(
    c_eff_f: ArrayLike,  # c_eff_f = C_eff (F) - junction capacitance averaged over the data swing - type array-like, broadcast to (...)
    swing_vpp: ArrayLike,  # swing_vpp = V_pp (V) - peak-to-peak data swing - type array-like, broadcast to (...)
    bitrate_hz: float,  # bitrate_hz = R_b (1/s) - data bit rate - type float scalar
    transition_density: ArrayLike,  # transition_density = p_tr (1) - transition probability per bit - type array-like, broadcast to (...)
    r_s_ohm: ArrayLike,  # r_s_ohm = R_s (ohm) - total junction series resistance - type array-like, broadcast to (...)
    r_drv_ohm: ArrayLike,  # r_drv_ohm = R_drv (ohm) - series driver resistance - type array-like, broadcast to (...)
    p_static_w: ArrayLike = 0.0,  # p_static_w = P_static (W) - driver static power - type array-like, broadcast to (...)
    e_tr_j: ArrayLike = 0.0,  # e_tr_j = E_tr (J) - driver energy per data transition - type array-like, broadcast to (...)
    enable: ArrayLike = 1.0,  # enable = a (1) - data activity multiplier - type array-like, broadcast to (...)
    add_load_share: bool = False,  # add_load_share = include_driver_share (1) - include the driver fraction of switched-load heat - type bool scalar
) -> tuple[
    NDArray[np.float64],  # return[0] = P_J (W) - junction heat at the common input shape - type float64 ndarray, shape (...)
    NDArray[np.float64],  # return[1] = P_drv (W) - driver heat at the common input shape - type float64 ndarray, shape (...)
]:
    broadcast_inputs = np.broadcast_arrays(*[np.asarray(x, dtype=np.float64) for x in
                                 (c_eff_f, swing_vpp, transition_density, enable, r_s_ohm, r_drv_ohm, p_static_w,
                                  e_tr_j)])
    shape = broadcast_inputs[0].shape
    flat_inputs = [np.ascontiguousarray(a.reshape(-1)) for a in broadcast_inputs]
    junction_power_w = np.zeros(flat_inputs[0].size)
    driver_power_w = np.zeros(flat_inputs[0].size)
    physics_switching_heat_row(flat_inputs[0], flat_inputs[1], float(bitrate_hz), flat_inputs[2], flat_inputs[3],
        flat_inputs[4], flat_inputs[5], flat_inputs[6], flat_inputs[7],
                           int(bool(add_load_share)), junction_power_w, driver_power_w)
    # restore the broadcast shape so the two power arrays refer to the same operating points as the inputs.
    return (
        junction_power_w.reshape(shape),
        driver_power_w.reshape(shape),
    )
