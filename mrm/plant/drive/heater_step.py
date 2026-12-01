# Solve heater current, power and temperature-dependent resistance subject to the shared supply.
from __future__ import annotations

from numpy.typing import NDArray
import math
from numba import njit
import numpy as np
from mrm.plant.drive.constants import (
    FLAG_COMPLIANCE, FLAG_RUNAWAY, FLAG_SUPPLY, LAW_CURRENT, LAW_POWER, LAW_VOLTAGE,
)
from mrm.plant.drive.registers import (
    helper_shared_axis_index, physics_delay_register_row, physics_heater_drive_target_row,
    physics_latch_command_row, physics_slew_and_settle_row,
)


# driver law + TCR
# solve P*(r_o + k*P) = v2 for power in W.
# v2 is squared voltage in V^2.
# r_o is resistance in ohm before this tick's own heating.
# k is the in-tick resistance change in ohm/W.
# the rationalized positive root avoids cancellation.
# return (power_w, 0) on success. raise ValueError if the voltage admits no real heater power.
@njit(cache=True)
def solver_heater_power_at_voltage(
    v2: float,  # v2 = V^2 (V^2) - squared applied heater voltage - type float scalar
    r_o: float,  # r_o = R_pre (ohm) - positive heater resistance before this interval's power - type float scalar
    k: float,  # k = dR/dP (ohm/W) - in-tick resistance change per watt - type float scalar
) -> tuple[
    float,  # return[0] = P_H (W) - heater power at the applied voltage - type float scalar
    int,  # return[1] = status (1) - zero for a solved heater power - type int scalar
]:
    # substituting R = r_o + k P into P R = V² gives the quadratic discriminant.
    power_quadratic_discriminant = r_o * r_o + 4.0 * k * v2
    # a negative discriminant rules out a real implicit power at this drive voltage.
    if power_quadratic_discriminant < 0.0:
        raise ValueError("voltage-driven heater power has no real solution (negative discriminant)")
    # rationalize the quadratic root to avoid subtracting nearly equal resistances at small gain.
    return (
        2.0 * v2 / (r_o + math.sqrt(power_quadratic_discriminant)),
        0,
    )


# Driver law with the heater TCR, for one world - normalized drive u -> heater power, voltage, current.
# Heater resistance - R = R0*(1 + alpha*(T_H - T0)), with T_H the heater-resistor observer of the thermal ROM.
# the observer at the end of the tick is T_H = t_pre + g_self*P.
# t_pre holds everything except this tick's own
# heater power (ambient, neighbours, aggressor, the decayed own state).
# g_self = sum_j (1 - a_j) r_j (K/W) is the instantaneous heater -> heater-resistor self gain of the ZOH ROM.
# then R = r_o + k*P with r_o = R0*(1 + alpha*(t_pre - T0)) and k = R0*alpha*g_self, and the law is solved implicitly -
# voltage - P = V^2/(r_o + kP)            -> P = 2V^2/(r_o + sqrt(r_o^2 + 4kV^2))
# current - P = I^2 (r_o + kP)            -> P = I^2 r_o/(1 - k I^2)    (runaway if k I^2 >= 1)
# power -   P = u*P_FS,  R = r_o + kP,  V = sqrt(P R)
# Compliance - if the required V exceeds v_comp, the output saturates as a voltage source at v_comp (FLAG_COMPLIANCE).
# at k I^2 >= 1, a finite voltage ceiling sets the operating point and both limit flags are recorded.
# without a finite ceiling, no positive power satisfies the requested current. raise ValueError.
# Why implicit - g_self = 0 gives the explicit (lagged) coupling with T_H = t_pre.
# for a single pole its error
# multiplier is a + (1 - a)*L (L = electrothermal_loop_gain, about -0.19 for voltage drive at 25.5 mW with the textbook y = 0.00904 /mW, unverified).
# That is stable for |L| < 1, but it rings with a decaying period 2 when a -> 0 (tested).
# the implicit form (g_self > 0) has the multiplier a/(1 - (1 - a)L) and no ringing - the optical self-heating is solved implicitly for the same reason (mrm.plant.selfheat).
# with several poles these single-pole forms are estimates per pole.
# with g_self = R_th,H and t_pre = T0 it is the static textbook law P(1 + yP) = V^2/R0, y = alpha*R_th,H
# (textbook Ch11 eq. 11.15).
# inputs (Nx,) arrays except law (int).
# units - u dimensionless, T in K (or C, differences only), g_self K/W, R0 ohm, alpha 1/K, V_FS V, I_FS A, P_FS W, v_comp V.
# outputs - P W, V V, I A, R ohm, flags (bitfield, OR-ed).
# axes - N = rings or lanes.
@njit(cache=True, _nrt=False, inline="always")
def solver_heater_power_row(
    u: NDArray[np.float64],  # u = u (1) - normalized heater drive for the interval - type float64 ndarray, shape (N,)
    law: int,  # law = law (1) - voltage, current or power drive law - type int scalar
    t_pre: NDArray[np.float64],  # t_pre = T_pre (K) - heater temperature before this interval's own heating - type float64 ndarray, shape (1|N,)
    g_self: NDArray[np.float64],  # g_self = g_H (K/W) - in-tick heater temperature rise per watt - type float64 ndarray, shape (1|N,)
    r0: NDArray[np.float64],  # r0 = R_0 (ohm) - heater resistance at reference temperature - type float64 ndarray, shape (1|N,)
    alpha: NDArray[np.float64],  # alpha = alpha_R (1/K) - heater resistance temperature coefficient - type float64 ndarray, shape (1|N,)
    t0: NDArray[np.float64],  # t0 = T_0 (K) - reference temperature for resistance - type float64 ndarray, shape (1|N,)
    v_fs: NDArray[np.float64],  # v_fs = V_FS (V) - full-scale drive voltage - type float64 ndarray, shape (1|N,)
    i_fs: NDArray[np.float64],  # i_fs = I_FS (A) - full-scale drive current - type float64 ndarray, shape (1|N,)
    p_fs: NDArray[np.float64],  # p_fs = P_FS (W) - full-scale regulated power - type float64 ndarray, shape (1|N,)
    v_comp: NDArray[np.float64],  # v_comp = V_comp (V) - maximum driver compliance voltage - type float64 ndarray, shape (1|N,)
    out_p: NDArray[np.float64],  # out_p = P_H (W) - delivered heater power - type float64 ndarray, shape (N,)
    out_v: NDArray[np.float64],  # out_v = V (V) - delivered actuator voltage - type float64 ndarray, shape (N,)
    out_i: NDArray[np.float64],  # out_i = I_H (A) - heater current - type float64 ndarray, shape (N,)
    out_r: NDArray[np.float64],  # out_r = R_H (ohm) - hot heater resistance - type float64 ndarray, shape (N,)
    out_flags: NDArray[np.int8],  # out_flags = flags (1) - per-ring hardware limit or clipping bits - type int8 ndarray, shape (N,)
) -> (
    None  # return = None - write heater power, voltage, current, hot resistance and flags - type None
):
    # each drive law requires a different full-scale quantity.
    if law < LAW_VOLTAGE or law > LAW_POWER:
        raise ValueError("unknown heater drive law")
    # solve each heater against its own resistance, thermal gain and driver range.
    for n in range(u.shape[0]):
        drive_fraction = u[n]
        # negative normalized drive would request an unphysical power or current.
        if drive_fraction < 0.0:
            drive_fraction = 0.0
        reference_resistance_ohm = r0[helper_shared_axis_index(r0, n)]
        tcr_per_k = alpha[helper_shared_axis_index(alpha, n)]
        # apply the resistance temperature coefficient before adding this tick’s own heating.
        resistance_before_own_heat_ohm = reference_resistance_ohm * (
            1.0 + tcr_per_k * (t_pre[helper_shared_axis_index(t_pre, n)] - t0[helper_shared_axis_index(t0, n)])
        )
        # bound the resistance away from zero before dividing by it.
        if resistance_before_own_heat_ohm < 1e-3 * reference_resistance_ohm:
            resistance_before_own_heat_ohm = (
                1e-3 * reference_resistance_ohm
            )  # guard against an unphysical negative resistance from a large negative TCR swing
        d_resistance_d_power_ohm_per_w = (
            reference_resistance_ohm * tcr_per_k * g_self[helper_shared_axis_index(g_self, n)]
        )  # ohm/W - resistance rise per watt within the tick
        compliance_voltage_v = v_comp[helper_shared_axis_index(v_comp, n)]
        flags_n = 0
        # a current source sets current first and lets resistance determine delivered power.
        if law == LAW_CURRENT:
            # scale the programmed current by its calibrated full-scale value.
            heater_current_a = drive_fraction * i_fs[helper_shared_axis_index(i_fs, n)]
            electrothermal_loop_gain = d_resistance_d_power_ohm_per_w * heater_current_a * heater_current_a
            # at or above unit gain, (1 - k I^2) P cannot equal the positive baseline power I^2 r_o.
            if electrothermal_loop_gain >= 1.0:
                # only a finite voltage ceiling supplies an operating point when the current solve fails.
                if not math.isfinite(compliance_voltage_v):
                    raise ValueError("current-driven heater has no finite positive power solution "
                                     "(loop gain >= 1 and no finite compliance voltage)")
                flags_n |= FLAG_RUNAWAY
                at_compliance = True
            else:
                # the required voltage is I r_o / (1 - k I^2). compare before dividing near unit gain.
                at_compliance = (
                    heater_current_a * resistance_before_own_heat_ohm
                    > compliance_voltage_v * (1.0 - electrothermal_loop_gain)
                )
            # reaching the voltage ceiling makes the delivered current an output.
            if at_compliance:
                flags_n |= FLAG_COMPLIANCE
                # at the voltage ceiling, Joule heating must satisfy P R(P) = V_limit^2.
                heater_power_w, _ = solver_heater_power_at_voltage(
                    compliance_voltage_v * compliance_voltage_v,
                    resistance_before_own_heat_ohm,
                    d_resistance_d_power_ohm_per_w,
                )
                # update resistance using the heat actually delivered at the ceiling.
                heater_resistance_ohm = (
                    resistance_before_own_heat_ohm + d_resistance_d_power_ohm_per_w * heater_power_w
                )
                heater_voltage_v = compliance_voltage_v
                heater_current_a = compliance_voltage_v / heater_resistance_ohm
            else:
                # the current source can deliver I, so P = I^2 r_o / (1 - k I^2).
                heater_power_w = (
                    heater_current_a * heater_current_a * resistance_before_own_heat_ohm
                    / (1.0 - electrothermal_loop_gain)
                )
                heater_resistance_ohm = (
                    resistance_before_own_heat_ohm + d_resistance_d_power_ohm_per_w * heater_power_w
                )
                heater_voltage_v = heater_current_a * heater_resistance_ohm
        elif law == LAW_POWER:
            # regulated power follows the command directly until the voltage limit is reached.
            heater_power_w = drive_fraction * p_fs[helper_shared_axis_index(p_fs, n)]
            heater_resistance_ohm = (
                resistance_before_own_heat_ohm + d_resistance_d_power_ohm_per_w * heater_power_w
            )
            heater_voltage_v = math.sqrt(heater_power_w * heater_resistance_ohm)
            # test the voltage needed to supply this power at its self-heated resistance.
            if heater_voltage_v > compliance_voltage_v:
                flags_n |= FLAG_COMPLIANCE
                # at compliance the driver holds voltage so power must satisfy the voltage-driven heat balance.
                heater_power_w, _ = solver_heater_power_at_voltage(
                    compliance_voltage_v * compliance_voltage_v,
                    resistance_before_own_heat_ohm,
                    d_resistance_d_power_ohm_per_w,
                )
                # recompute resistance for the lower power actually available at the rail.
                heater_resistance_ohm = (
                    resistance_before_own_heat_ohm + d_resistance_d_power_ohm_per_w * heater_power_w
                )
                heater_voltage_v = compliance_voltage_v
            # apply Ohm’s law after the power and resistance are consistent.
            heater_current_a = heater_voltage_v / heater_resistance_ohm
        else:
            # voltage drive sets the heater voltage to the commanded fraction of full scale.
            full_scale_voltage_v = v_fs[helper_shared_axis_index(v_fs, n)]
            heater_voltage_v = drive_fraction * full_scale_voltage_v
            # Joule heating depends on the square of this voltage.
            mean_squared_voltage_v2 = heater_voltage_v * heater_voltage_v
            # clip squared voltage against the squared compliance limit before solving for power.
            if mean_squared_voltage_v2 > compliance_voltage_v * compliance_voltage_v:
                flags_n |= FLAG_COMPLIANCE
                # the voltage-limited solve must use the actual voltage at the heater.
                mean_squared_voltage_v2 = compliance_voltage_v * compliance_voltage_v
            heater_power_w, _ = solver_heater_power_at_voltage(
                mean_squared_voltage_v2, resistance_before_own_heat_ohm, d_resistance_d_power_ohm_per_w
            )
            # the final heater resistance includes the newly calculated optical-independent Joule heat.
            heater_resistance_ohm = (
                resistance_before_own_heat_ohm + d_resistance_d_power_ohm_per_w * heater_power_w
            )
            # the reported AC-equivalent voltage is the RMS value for this interval.
            heater_voltage_v = math.sqrt(mean_squared_voltage_v2)
            heater_current_a = heater_voltage_v / heater_resistance_ohm
        out_p[n] = heater_power_w
        out_v[n] = heater_voltage_v
        # retain current as well as power so the common supply can enforce both limits.
        out_i[n] = heater_current_a
        out_r[n] = heater_resistance_ohm
        # combine independent clipping, runaway and compliance flags without losing previous faults.
        out_flags[n] = out_flags[n] | flags_n


# apply one world's common heater supply limit in place and return its drive scale.
# p, v, and i hold per-ring power in W, voltage in V, and current in A.
# p_max and i_max limit the sum over all heaters.
# use infinity for no limit.
# a scale s <= 1 multiplies V and I by s, and P by s^2.
# set FLAG_SUPPLY on every ring when limiting occurs.
# the model does not solve resistance again after scaling.
# the next tick sees the lower temperature.
# its sum bounds the mean supply current.
# axes - N = rings or lanes.
@njit(cache=True, _nrt=False)
def physics_apply_supply_limits(
    p: NDArray[np.float64],  # p = P_H (W) - delivered heater power - type float64 ndarray, shape (N,)
    v: NDArray[np.float64],  # v = V (V) - voltage at the device - type float64 ndarray, shape (N,)
    i: NDArray[np.float64],  # i = I_H (A) - current delivered to each heater - type float64 ndarray, shape (N,)
    p_max: float,  # p_max = P_max (W) - shared supply power limit - type float scalar
    i_max: float,  # i_max = I_max (A) - shared supply current limit - type float scalar
    flags: NDArray[np.int8],  # flags = flags (1) - per-ring hardware limit or clipping bits - type int8 ndarray, shape (N,)
) -> (
    float  # return = s (1) - common voltage and current multiplier across heaters - type float scalar
):
    total_power_w = 0.0
    total_current_a = 0.0
    # the power and current rails constrain the whole bank and require sums over heaters.
    for n in range(p.shape[0]):
        # sum heater powers to compare the bank load with the supply power limit.
        total_power_w += p[n]
        # sum heater currents to compare the bank load with the supply current limit.
        total_current_a += i[n]
    supply_scale = 1.0
    # exceeding the power rail calls for a common amplitude reduction.
    if total_power_w > p_max and total_power_w > 0.0:
        # power scales as squared drive amplitude so its allowable factor is a square root.
        supply_scale = min(supply_scale, math.sqrt(p_max / total_power_w))
    # the current limit may demand a stronger reduction than the power limit.
    if total_current_a > i_max and total_current_a > 0.0:
        # current scales linearly with the common amplitude factor.
        supply_scale = min(supply_scale, i_max / total_current_a)
    # leave every unconstrained drive untouched when both bank limits are met.
    if supply_scale < 1.0:
        # apply the same scale across rings to preserve their relative drive.
        for n in range(p.shape[0]):
            # scale power quadratically and voltage and current linearly at the solved resistances.
            p[n] *= supply_scale * supply_scale
            # reduce each heater voltage by the common supply scale.
            v[n] *= supply_scale
            # at fixed resistance the current falls by the same fraction as the voltage.
            i[n] *= supply_scale
            # record the supply limit alongside any existing status bits.
            flags[n] = flags[n] | FLAG_SUPPLY
    return supply_scale


# heater bank
# one plant tick of the heater actuator path for one world, in the event order of the module comments.
# State (N,) arrays, updated in place - reg (= applied_codes), pending, has_pending, last_update, fifo (N, D), y_slew, y_out (normalized drive u).
# Scalars - tick, law, bits, code_lo/code_hi (register clamp range), latency_ticks, min_update_ticks, dt (s), p_max (W), i_max (A).
# Parameter rows (Nx,) - bit_err (Nx, K), bow, slew_u_per_s (1/s), settle_tau_s (s), r0 (ohm), alpha (1/K), t0, v_fs (V), i_fs (A), p_fs (W), v_comp (V).
# Thermal inputs (Nx,) - t_heater_pre (K) and g_self (K/W), see heater_power_row.
# outputs (N,) - code_dac (code leaving the FIFO), u_target, u_avg (tick-average drive), out_p (W), out_v (V), out_i (A), out_r (ohm), out_flags (reset here).
# returns the supply droop factor s.
# code_add (Nx,) int64 or None - a per-tick additive code on the code LEAVING the latency FIFO, clipped to the DAC range 0 .. 2^bits - 1.
# it models the dac_glitch fault (scenario signal fault.dac_glitch_codes, masked by mrm.plant.sensing.FAULT_DAC_GLITCH).
# the latched register (applied_codes) never shows it.
# axes - D = queue slots, K = DAC bit weights, N = rings or lanes.
@njit(cache=True)
def physics_heater_tick_row(
    tick: int,  # tick = k (ticks) - start of the current plant interval - type int scalar
    cmd: NDArray[np.int64],  # cmd = c (codes) - requested converter code - type int64 ndarray, shape (N,)
    cmd_valid: NDArray[np.bool_],  # cmd_valid = valid (1) - command available on this tick - type bool ndarray, shape (N,)
    reg: NDArray[np.int64],  # reg = c_reg (codes) - held converter register - type int64 ndarray, shape (N,)
    pending: NDArray[np.int64],  # pending = c_next (codes) - most recent command awaiting the write edge - type int64 ndarray, shape (N,)
    has_pending: NDArray[np.int8],  # has_pending = pending (1) - queued write flag - type int8 ndarray, shape (N,)
    last_update: NDArray[np.int64],  # last_update = k_write (ticks) - last accepted write edge - type int64 ndarray, shape (N,)
    fifo: NDArray[np.int64],  # fifo = queue (codes) - delayed register values by ring and latency slot - type int64 ndarray, shape (N,D)
    y_slew: NDArray[np.float64],  # y_slew = y_slew (drive units) - state after the slew limiter - type float64 ndarray, shape (N,)
    y_out: NDArray[np.float64],  # y_out = y (drive units) - settling-filter end value - type float64 ndarray, shape (N,)
    law: int,  # law = law (1) - voltage, current or power drive law - type int scalar
    bits: int,  # bits = n_bit (bits) - converter resolution - type int scalar
    bit_err: NDArray[np.float64],  # bit_err = epsilon_j (LSB) - DAC weight error by ring and bit - type float64 ndarray, shape (N,K)
    bow: NDArray[np.float64],  # bow = b_INL (LSB) - midscale transfer bow - type float64 ndarray, shape (N,)
    code_lo: int,  # code_lo = c_min (codes) - lower allowed command code - type int scalar
    code_hi: int,  # code_hi = c_max (codes) - upper allowed command code - type int scalar
    latency_ticks: int,  # latency_ticks = d (ticks) - register-to-DAC propagation delay - type int scalar
    min_update_ticks: int,  # min_update_ticks = n_min (ticks) - minimum spacing between register writes - type int scalar
    slew_u_per_s: NDArray[np.float64],  # slew_u_per_s = du/dt (1/s) - maximum normalized heater slew - type float64 ndarray, shape (N,)
    settle_tau_s: NDArray[np.float64],  # settle_tau_s = tau (s) - first-order analog settling time - type float64 ndarray, shape (N,)
    dt: float,  # dt = dt (s) - duration of one plant tick - type float scalar
    r0: NDArray[np.float64],  # r0 = R_0 (ohm) - heater resistance at reference temperature - type float64 ndarray, shape (N,)
    alpha: NDArray[np.float64],  # alpha = alpha_R (1/K) - heater resistance temperature coefficient - type float64 ndarray, shape (N,)
    t0: NDArray[np.float64],  # t0 = T_0 (K) - reference temperature for resistance - type float64 ndarray, shape (N,)
    v_fs: NDArray[np.float64],  # v_fs = V_FS (V) - full-scale drive voltage - type float64 ndarray, shape (N,)
    i_fs: NDArray[np.float64],  # i_fs = I_FS (A) - full-scale drive current - type float64 ndarray, shape (N,)
    p_fs: NDArray[np.float64],  # p_fs = P_FS (W) - full-scale regulated power - type float64 ndarray, shape (N,)
    v_comp: NDArray[np.float64],  # v_comp = V_comp (V) - maximum driver compliance voltage - type float64 ndarray, shape (N,)
    p_max: float,  # p_max = P_max (W) - shared supply power limit - type float scalar
    i_max: float,  # i_max = I_max (A) - shared supply current limit - type float scalar
    t_heater_pre: NDArray[np.float64],  # t_heater_pre = T_pre (K) - heater temperature before this interval's own heating - type float64 ndarray, shape (N,)
    g_self: NDArray[np.float64],  # g_self = g_H (K/W) - in-tick heater temperature rise per watt - type float64 ndarray, shape (N,)
    code_dac: NDArray[np.int64],  # code_dac = c_DAC (codes) - delayed code at the converter - type int64 ndarray, shape (N,)
    u_target: NDArray[np.float64],  # u_target = u_target (1) - normalized actuator target - type float64 ndarray, shape (N,)
    u_avg: NDArray[np.float64],  # u_avg = u (1) - normalized heater drive for the interval - type float64 ndarray, shape (N,)
    out_p: NDArray[np.float64],  # out_p = P_H (W) - delivered heater power - type float64 ndarray, shape (N,)
    out_v: NDArray[np.float64],  # out_v = V (V) - delivered actuator voltage - type float64 ndarray, shape (N,)
    out_i: NDArray[np.float64],  # out_i = I_H (A) - heater current - type float64 ndarray, shape (N,)
    out_r: NDArray[np.float64],  # out_r = R_H (ohm) - hot heater resistance - type float64 ndarray, shape (N,)
    out_flags: NDArray[np.int8],  # out_flags = flags (1) - per-ring hardware limit or clipping bits - type int8 ndarray, shape (N,)
    code_add: NDArray[np.int64] | None = None,  # code_add = delta_c (codes) - signed addition at the delayed DAC input - type int64 ndarray, shape (1|N,) or None
) -> (
    float  # return = s (1) - common voltage and current multiplier for the tick - type float scalar
):
    physics_latch_command_row(cmd, cmd_valid, reg, pending, has_pending, last_update, tick, min_update_ticks, code_lo, code_hi)
    physics_delay_register_row(reg, fifo, tick, latency_ticks, code_dac)
    # inject a requested digital fault at the delayed DAC code before analog conversion.
    if code_add is not None:
        # the binary width sets the highest representable injected code.
        # an unsigned DAC has 2^bits codes starting at zero.
        full = (1 << bits) - 1
        # faults may be shared or independent across rings.
        for n in range(code_dac.shape[0]):
            # add the fault to the code that actually reached the DAC.
            # c is the commanded heater code including the additive code adjustment.
            c = code_dac[n] + code_add[helper_shared_axis_index(code_add, n)]
            # saturate the disturbed sum to the representable code interval.
            code_dac[n] = 0 if c < 0 else (full if c > full else c)
    physics_heater_drive_target_row(code_dac, bits, bit_err, bow, u_target)
    physics_slew_and_settle_row(u_target, y_slew, y_out, slew_u_per_s, settle_tau_s, dt, u_avg)
    # each tick reports only the limits reached by the current command.
    out_flags[:] = 0
    # local electrothermal solutions precede the shared supply limit.
    solver_heater_power_row(u_avg, law, t_heater_pre, g_self, r0, alpha, t0, v_fs, i_fs, p_fs, v_comp,
                     out_p, out_v, out_i, out_r, out_flags)
    return physics_apply_supply_limits(out_p, out_v, out_i, p_max, i_max, out_flags)


# Batched heater_bank_step_row over worlds b (state and outputs (B, N) - fifo (B, N, D)).
# law (Bx,) int64, latency_ticks (Bx,) int64, p_max/i_max (Bx,) float - bit_err (Bx, Nx, K) - every other parameter (Bx, Nx).
# out_scale (B,) receives the supply droop factor.
# code_add (Bx, Nx) int64 or None - the dac_glitch code offset of heater_bank_step_row.
# no reduction across b.
# axes - B = simulated worlds, D = queue slots, K = DAC bit weights, N = rings or lanes.
@njit(cache=True)
def physics_heater_bank_tick(
    tick: int,  # tick = k (ticks) - start of the current plant interval - type int scalar
    cmd: NDArray[np.int64],  # cmd = c (codes) - requested converter code - type int64 ndarray, shape (B,N)
    cmd_valid: NDArray[np.bool_],  # cmd_valid = valid (1) - command available on this tick - type bool ndarray, shape (B,N)
    reg: NDArray[np.int64],  # reg = c_reg (codes) - held converter register - type int64 ndarray, shape (B,N)
    pending: NDArray[np.int64],  # pending = c_next (codes) - most recent command awaiting the write edge - type int64 ndarray, shape (B,N)
    has_pending: NDArray[np.int8],  # has_pending = pending (1) - queued write flag - type int8 ndarray, shape (B,N)
    last_update: NDArray[np.int64],  # last_update = k_write (ticks) - last accepted write edge - type int64 ndarray, shape (B,N)
    fifo: NDArray[np.int64],  # fifo = queue (codes) - delayed register values by ring and latency slot - type int64 ndarray, shape (B,N,D)
    y_slew: NDArray[np.float64],  # y_slew = y_slew (drive units) - state after the slew limiter - type float64 ndarray, shape (B,N)
    y_out: NDArray[np.float64],  # y_out = y (drive units) - settling-filter end value - type float64 ndarray, shape (B,N)
    law: NDArray[np.int64],  # law = law (1) - voltage, current or power drive law - type int64 ndarray, shape (1|B,)
    bits: int,  # bits = n_bit (bits) - converter resolution - type int scalar
    bit_err: NDArray[np.float64],  # bit_err = epsilon_j (LSB) - DAC weight error by ring and bit - type float64 ndarray, shape (1|B,N,K)
    bow: NDArray[np.float64],  # bow = b_INL (LSB) - midscale transfer bow - type float64 ndarray, shape (1|B,N)
    code_lo: int,  # code_lo = c_min (codes) - lower allowed command code - type int scalar
    code_hi: int,  # code_hi = c_max (codes) - upper allowed command code - type int scalar
    latency_ticks: NDArray[np.int64],  # latency_ticks = d (ticks) - register-to-DAC propagation delay - type int64 ndarray, shape (1|B,)
    min_update_ticks: int,  # min_update_ticks = n_min (ticks) - minimum spacing between register writes - type int scalar
    slew_u_per_s: NDArray[np.float64],  # slew_u_per_s = du/dt (1/s) - maximum normalized heater slew - type float64 ndarray, shape (1|B,N)
    settle_tau_s: NDArray[np.float64],  # settle_tau_s = tau (s) - first-order analog settling time - type float64 ndarray, shape (1|B,N)
    dt: float,  # dt = dt (s) - duration of one plant tick - type float scalar
    r0: NDArray[np.float64],  # r0 = R_0 (ohm) - heater resistance at reference temperature - type float64 ndarray, shape (1|B,N)
    alpha: NDArray[np.float64],  # alpha = alpha_R (1/K) - heater resistance temperature coefficient - type float64 ndarray, shape (1|B,N)
    t0: NDArray[np.float64],  # t0 = T_0 (K) - reference temperature for resistance - type float64 ndarray, shape (1|B,N)
    v_fs: NDArray[np.float64],  # v_fs = V_FS (V) - full-scale drive voltage - type float64 ndarray, shape (1|B,N)
    i_fs: NDArray[np.float64],  # i_fs = I_FS (A) - full-scale drive current - type float64 ndarray, shape (1|B,N)
    p_fs: NDArray[np.float64],  # p_fs = P_FS (W) - full-scale regulated power - type float64 ndarray, shape (1|B,N)
    v_comp: NDArray[np.float64],  # v_comp = V_comp (V) - maximum driver compliance voltage - type float64 ndarray, shape (1|B,N)
    p_max: NDArray[np.float64],  # p_max = P_max (W) - shared supply power limit - type float64 ndarray, shape (1|B,)
    i_max: NDArray[np.float64],  # i_max = I_max (A) - shared supply current limit - type float64 ndarray, shape (1|B,)
    t_heater_pre: NDArray[np.float64],  # t_heater_pre = T_pre (K) - heater temperature before this interval's own heating - type float64 ndarray, shape (1|B,N)
    g_self: NDArray[np.float64],  # g_self = g_H (K/W) - in-tick heater temperature rise per watt - type float64 ndarray, shape (1|B,N)
    code_dac: NDArray[np.int64],  # code_dac = c_DAC (codes) - delayed code at the converter - type int64 ndarray, shape (B,N)
    u_target: NDArray[np.float64],  # u_target = u_target (1) - normalized actuator target - type float64 ndarray, shape (B,N)
    u_avg: NDArray[np.float64],  # u_avg = u (1) - normalized heater drive for the interval - type float64 ndarray, shape (B,N)
    out_p: NDArray[np.float64],  # out_p = P_H (W) - delivered heater power - type float64 ndarray, shape (B,N)
    out_v: NDArray[np.float64],  # out_v = V (V) - delivered actuator voltage - type float64 ndarray, shape (B,N)
    out_i: NDArray[np.float64],  # out_i = I_H (A) - heater current - type float64 ndarray, shape (B,N)
    out_r: NDArray[np.float64],  # out_r = R_H (ohm) - hot heater resistance - type float64 ndarray, shape (B,N)
    out_flags: NDArray[np.int8],  # out_flags = flags (1) - per-ring hardware limit or clipping bits - type int8 ndarray, shape (B,N)
    out_scale: NDArray[np.float64],  # out_scale = s (1) - common voltage and current multiplier per device - type float64 ndarray, shape (B,)
    code_add: NDArray[np.int64] | None = None,  # code_add = delta_c (codes) - signed addition at the delayed DAC input - type int64 ndarray, shape (1|B,1|N) or None
) -> (
    None  # return = None - advance all heater registers and write analog outputs and supply scaling - type None
):
    # advance independent register and analog state for each device.
    for b in range(reg.shape[0]):
        # skip digital fault injection when that feature is absent.
        if code_add is None:
            out_scale[b] = physics_heater_tick_row(
                tick, cmd[b], cmd_valid[b],
                reg[b], pending[b], has_pending[b], last_update[b], fifo[b], y_slew[b], y_out[b],
                law[helper_shared_axis_index(law, b)], bits, bit_err[helper_shared_axis_index(bit_err, b)], bow[helper_shared_axis_index(bow, b)],
                code_lo, code_hi, latency_ticks[helper_shared_axis_index(latency_ticks, b)], min_update_ticks,
                slew_u_per_s[helper_shared_axis_index(slew_u_per_s, b)], settle_tau_s[helper_shared_axis_index(settle_tau_s, b)], dt,
                r0[helper_shared_axis_index(r0, b)], alpha[helper_shared_axis_index(alpha, b)], t0[helper_shared_axis_index(t0, b)], v_fs[helper_shared_axis_index(v_fs, b)], i_fs[helper_shared_axis_index(i_fs, b)],
                p_fs[helper_shared_axis_index(p_fs, b)], v_comp[helper_shared_axis_index(v_comp, b)], p_max[helper_shared_axis_index(p_max, b)], i_max[helper_shared_axis_index(i_max, b)],
                t_heater_pre[helper_shared_axis_index(t_heater_pre, b)], g_self[helper_shared_axis_index(g_self, b)],
                code_dac[b], u_target[b], u_avg[b], out_p[b], out_v[b], out_i[b], out_r[b], out_flags[b])
        else:
            # selecting the device’s fault row enables code offsets before analog conversion.
            out_scale[b] = physics_heater_tick_row(
                tick, cmd[b], cmd_valid[b],
                reg[b], pending[b], has_pending[b], last_update[b], fifo[b], y_slew[b], y_out[b],
                law[helper_shared_axis_index(law, b)], bits, bit_err[helper_shared_axis_index(bit_err, b)], bow[helper_shared_axis_index(bow, b)],
                code_lo, code_hi, latency_ticks[helper_shared_axis_index(latency_ticks, b)], min_update_ticks,
                slew_u_per_s[helper_shared_axis_index(slew_u_per_s, b)], settle_tau_s[helper_shared_axis_index(settle_tau_s, b)], dt,
                r0[helper_shared_axis_index(r0, b)], alpha[helper_shared_axis_index(alpha, b)], t0[helper_shared_axis_index(t0, b)], v_fs[helper_shared_axis_index(v_fs, b)], i_fs[helper_shared_axis_index(i_fs, b)],
                p_fs[helper_shared_axis_index(p_fs, b)], v_comp[helper_shared_axis_index(v_comp, b)], p_max[helper_shared_axis_index(p_max, b)], i_max[helper_shared_axis_index(i_max, b)],
                t_heater_pre[helper_shared_axis_index(t_heater_pre, b)], g_self[helper_shared_axis_index(g_self, b)],
                code_dac[b], u_target[b], u_avg[b], out_p[b], out_v[b], out_i[b], out_r[b], out_flags[b],
                code_add[helper_shared_axis_index(code_add, b)])
