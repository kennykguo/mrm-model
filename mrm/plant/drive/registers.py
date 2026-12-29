# Convert actuator commands to register values and integrate slew and settling through a tick.
from __future__ import annotations

from numpy.typing import ArrayLike
from numpy.typing import NDArray
import math
from numba import njit
import numpy as np


# expand one electrical property to the operating points of a static drive sweep.
# x broadcast to the flat (M,) operating points.
# axes - M = operating points.
def packing_operating_point_row(
    M: int,  # M = M (1) - number of flattened operating points - type int scalar
    x: ArrayLike,  # x = x (parameter units) - property shared by or specified at each sweep point - type array-like, broadcast to (M,)
) -> (
    NDArray[np.float64]  # return = x (parameter units) - property values aligned with the requested hardware layout - type float64 ndarray, shape (M,)
):
    return np.ascontiguousarray(np.broadcast_to(np.asarray(x, dtype=np.float64), (M,)))


# check that one per-world junction table can represent every ring.
# the per-world mean of x over the rings - raises if a ring differs from it by more than tol (relative).
# axes - B = simulated worlds, N = rings or lanes.
def validation_shared_junction_parameter(
    name: str,  # name = name (1) - parameter name used in diagnostics - type str scalar
    x: ArrayLike,  # x = x (parameter units) - values to arrange for the hardware kernel - type array-like, broadcast to (B,N)
    tol: float,  # tol = epsilon_rel (1) - maximum relative difference from the world mean - type float scalar
) -> (
    NDArray[np.float64]  # return = x (parameter units) - mean parameter across the rings in each world - type float64 ndarray, shape (B,)
):
    x = np.asarray(x, dtype=float)
    x2 = x.reshape(x.shape[0], -1)
    ref = np.mean(x2, axis=1, keepdims=True)
    # a shared table can represent several rings only within the specified relative tolerance.
    if np.any(np.abs(x2 - ref) > tol * np.maximum(np.abs(ref), 1e-300)):
        raise ValueError(f"junction_table_from_plant_params: {name} differs between the rings of a world; the "
                         f"per-world junction table cannot represent it")
    # keep one representative value per world after checking its rings.
    return ref[:, 0]


# align each material property with the junction voltage grid.
# one table column as (Bt, G) - a scalar is held over the grid.
# axes - B = simulated worlds, G = voltage grid points.
def packing_junction_table_column(
    g: NDArray[np.float64],  # g = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
    x: ArrayLike,  # x = y (column units) - material response shared across the grid or given at its voltages - type array-like, scalar or shape (G,) or (B,G)
    name: str,  # name = name (1) - parameter name used in diagnostics - type str scalar
) -> (
    NDArray[np.float64]  # return = x (parameter units) - property values aligned with the requested hardware layout - type float64 ndarray, shape (B,G)
):
    a = np.asarray(x, dtype=np.float64)
    # a constant material property can be represented by one repeated value across voltage.
    if a.ndim == 0:
        a = np.full(g.shape, float(a))
    a = np.atleast_2d(a)
    # all material columns must have one entry at each tabulated voltage.
    if a.shape[1] != g.size:
        raise ValueError(f"{name}: last axis {a.shape[1]} != grid size {g.size}")
    # preserve contiguous storage for compiled interpolation.
    return np.ascontiguousarray(a)


# store a missing per-world full scale or limit as infinity.
# a per-world full scale or limit as (B, 1), with nan (key absent) -> inf (no limit).
# axes - B = simulated worlds.
def packing_optional_driver_limit(
    x: ArrayLike,  # x = limit (selected drive units) - per-world full scale or supply limit - type array-like, broadcast to (B,)
) -> (
    NDArray[np.float64]  # return = x (parameter units) - property values aligned with the requested hardware layout - type float64 ndarray, shape (B,1)
):
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    # an unspecified current, voltage or power limit becomes unbounded.
    return np.where(np.isfinite(x), x, np.inf)


# small helpers
# Broadcast index along the first axis of a - i if the axis has length > 1, else 0.
# a parameter array may hold one value per element (length > 1) or one shared value (length 1).
# a[_bidx(a, i)] is then element i, or the shared value.
# the kernels use it for both the world axis b and the ring axis n.
@njit(cache=True)
def helper_shared_axis_index(
    a: np.ndarray,  # a = a (field units) - array with a shared or indexed leading axis - type numeric ndarray, shape (...)
    i: int,  # i = i (1) - element index along the shared or per-device axis - type int scalar
) -> (
    int  # return = i (1) - zero for a shared parameter or the supplied index - type int scalar
):
    # a singleton parameter row supplies every ring, otherwise use the ring index.
    return i if a.shape[0] > 1 else 0


# convert an integer DAC code to a fraction of full scale.
# sum the weights of the active bits, then add a smooth INL bow.
# normalize by the measured endpoint weight so full scale remains one.
# err_row holds at least n_bits weight errors in LSB.
# bow_lsb is zero at both endpoints.
# with zero errors, the result is exactly code/(2^n_bits - 1).
# bit i has weight 2^i + err_row[i].
# independent unit mismatch creates the largest DNL steps at bit carries.
# endpoint normalization removes gain error, which cannot be separated from full-scale or heater-resistance uncertainty here.
# axes - K = DAC bit weights.
@njit(cache=True, _nrt=False)
def physics_normalized_dac_drive(
    code: int,  # code = c (codes) - requested converter code - type int scalar
    n_bits: int,  # n_bits = n_bit (bits) - converter resolution - type int scalar
    err_row: NDArray[np.float64],  # err_row = epsilon_j (LSB) - binary DAC bit-weight errors - type float64 ndarray, shape (K,)
    bow_lsb: float,  # bow_lsb = b_INL (LSB) - midscale bow of the DAC transfer - type float scalar
) -> (
    float  # return = u (1) - endpoint-normalized DAC transfer - type float scalar
):
    weighted_code = 0.0
    endpoint_weight = 0.0
    # each nominal binary weight has its own measured or sampled error.
    for i in range(n_bits):
        # add the mismatch in LSB units to the ideal power-of-two bit weight.
        bit_weight = float(1 << i) + err_row[i]
        # sum all measured weights to get the all-ones endpoint.
        endpoint_weight += bit_weight
        # only bits set in this code contribute to the DAC output.
        if (code >> i) & 1:
            # sum only the weights selected by set bits for this code.
            weighted_code += bit_weight
    # normalize against the all-ones endpoint so gain error does not masquerade as nonlinearity.
    full_scale_code = float((1 << n_bits) - 1)
    # the ideal fraction is the unsigned code divided by the maximum code.
    ideal_fraction = code / full_scale_code
    # the parabolic bow is zero at either endpoint and reaches bow_lsb at midscale.
    weighted_code += bow_lsb * 4.0 * ideal_fraction * (1.0 - ideal_fraction)
    # divide by the actual endpoint weight to return full-scale fraction.
    return weighted_code / endpoint_weight


# register and FIFO
# DAC register latch for one world - the step where a command becomes the register value.
# a valid command is clamped to [code_lo, code_hi] (ring.heater.code_min/code_max - the hardware range, never a measured operating range) and queued.
# it is written to the register when at least min_update_ticks ticks have passed since the last write - the DAC has a maximum update rate (dac_max_update_hz), and a newer command replaces a queued one.
# the register is the `applied_codes` readback.
# Arrays (N,) - cmd int64, cmd_valid bool/uint8, reg int64, pending int64, has_pending int8, last_update int64 (all updated in place).
# axes - N = rings or lanes.
@njit(cache=True, _nrt=False)
def physics_latch_command_row(
    cmd: NDArray[np.int64],  # cmd = c (codes) - requested converter code - type int64 ndarray, shape (N,)
    cmd_valid: NDArray[np.bool_],  # cmd_valid = valid (1) - command available on this tick - type bool ndarray, shape (N,)
    reg: NDArray[np.int64],  # reg = c_reg (codes) - held converter register - type int64 ndarray, shape (N,)
    pending: NDArray[np.int64],  # pending = c_next (codes) - most recent command awaiting the write edge - type int64 ndarray, shape (N,)
    has_pending: NDArray[np.int8],  # has_pending = pending (1) - queued write flag - type int8 ndarray, shape (N,)
    last_update: NDArray[np.int64],  # last_update = k_write (ticks) - last accepted write edge - type int64 ndarray, shape (N,)
    tick: int,  # tick = k (ticks) - start of the current plant interval - type int scalar
    min_update_ticks: int,  # min_update_ticks = n_min (ticks) - minimum spacing between register writes - type int scalar
    code_lo: int,  # code_lo = c_min (codes) - lower allowed command code - type int scalar
    code_hi: int,  # code_hi = c_max (codes) - upper allowed command code - type int scalar
) -> (
    None  # return = None - update the register, pending command and write timestamp - type None
):
    # each ring has its own update clock and pending command.
    for n in range(reg.shape[0]):
        # an unwritten command leaves the existing pending value intact.
        if cmd_valid[n]:
            # c is the newly requested DAC code for this ring.
            c = cmd[n]
            # clamp the requested register value to its allowed lower rail.
            if c < code_lo:
                c = code_lo
            elif c > code_hi:
                # cap at the programmed maximum before latching the code.
                c = code_hi
            pending[n] = c
            has_pending[n] = 1
        # hold the newest pending value until the DAC can legally accept another update.
        if has_pending[n] != 0 and tick - last_update[n] >= min_update_ticks:
            reg[n] = pending[n]
            last_update[n] = tick
            has_pending[n] = 0


# delay a world's register codes by exactly latency_ticks.
# out_code(k) = reg(k - latency_ticks).
# fifo has shape (N, D) and stores int64 codes.
# call once per tick in order, with D >= latency_ticks + 1.
# zero latency passes the register through.
# axes - D = queue slots, N = rings or lanes.
@njit(cache=True, _nrt=False)
def physics_delay_register_row(
    reg: NDArray[np.int64],  # reg = c_reg (codes) - held converter register - type int64 ndarray, shape (N,)
    fifo: NDArray[np.int64],  # fifo = queue (codes) - delayed register values by ring and latency slot - type int64 ndarray, shape (N,D)
    tick: int,  # tick = k (ticks) - start of the current plant interval - type int scalar
    latency_ticks: int,  # latency_ticks = d (ticks) - register-to-DAC propagation delay - type int scalar
    out_code: NDArray[np.int64],  # out_code = c_DAC (codes) - delayed code at the converter - type int64 ndarray, shape (N,)
) -> (
    None  # return = None - write the delayed code and advance the command history - type None
):
    fifo_depth = fifo.shape[1]
    # modulo queue depth maps an absolute tick onto the circular code history.
    write_slot = tick % fifo_depth
    # subtract the latency before wrapping the read position around the queue.
    read_slot = (tick - latency_ticks) % fifo_depth
    # the delayed read position applies to every ring on this tick.
    for n in range(reg.shape[0]):
        fifo[n, write_slot] = reg[n]
        out_code[n] = fifo[n, read_slot]


# DAC transfer
# axes - K = DAC bit weights, N = rings or lanes.
# convert each ring’s DAC code to the fraction of full-scale voltage, current or power.
@njit(cache=True)
def physics_heater_drive_target_row(
    code: NDArray[np.int64],  # code = c (codes) - requested converter code - type int64 ndarray, shape (N,)
    bits: int,  # bits = n_bit (bits) - converter resolution - type int scalar
    bit_err: NDArray[np.float64],  # bit_err = epsilon_j (LSB) - DAC weight error by ring and bit - type float64 ndarray, shape (1|N,K)
    bow: NDArray[np.float64],  # bow = b_INL (LSB) - midscale transfer bow - type float64 ndarray, shape (1|N,)
    out_u: NDArray[np.float64],  # out_u = u_target (1) - normalized actuator target - type float64 ndarray, shape (N,)
) -> (
    None  # return = None - write the normalized drive for each ring - type None
):
    # each ring’s DAC weights and integral nonlinearity can differ.
    for n in range(code.shape[0]):
        out_u[n] = physics_normalized_dac_drive(
            code[n], bits, bit_err[helper_shared_axis_index(bit_err, n)], bow[helper_shared_axis_index(bow, n)]
        )


# Bias DAC transfer for one world - V = v_min + (v_max - v_min)*dac_frac(code, bits)   [V].
# v_min/v_max (Nx,) - the printed LIGHTMATTER_2026 bias axis is 1.0 to 3.75 V (ring.bias_dac - LM26-S slide 9).
# axes - K = DAC bit weights, N = rings or lanes.
@njit(cache=True)
def physics_bias_drive_target_row(
    code: NDArray[np.int64],  # code = c (codes) - requested converter code - type int64 ndarray, shape (N,)
    bits: int,  # bits = n_bit (bits) - converter resolution - type int scalar
    bit_err: NDArray[np.float64],  # bit_err = epsilon_j (LSB) - DAC weight error by ring and bit - type float64 ndarray, shape (1|N,K)
    bow: NDArray[np.float64],  # bow = b_INL (LSB) - midscale transfer bow - type float64 ndarray, shape (1|N,)
    v_min: NDArray[np.float64],  # v_min = V_min (V) - lower output rail - type float64 ndarray, shape (1|N,)
    v_max: NDArray[np.float64],  # v_max = V_max (V) - upper output rail - type float64 ndarray, shape (1|N,)
    out_v: NDArray[np.float64],  # out_v = V (V) - delivered actuator voltage - type float64 ndarray, shape (N,)
) -> (
    None  # return = None - write target bias voltages - type None
):
    # calibrate each bias DAC against its own voltage interval.
    for n in range(code.shape[0]):
        out_v[n] = physics_bias_drive_target(code[n], bits, bit_err[helper_shared_axis_index(bit_err, n)], bow[helper_shared_axis_index(bow, n)],
                                   v_min[helper_shared_axis_index(v_min, n)], v_max[helper_shared_axis_index(v_max, n)])


# return one channel's bias voltage in V from its DAC code and fixed transfer errors.
# axes - K = DAC bit weights.
@njit(cache=True, _nrt=False)
def physics_bias_drive_target(
    c: int,  # c = c (codes) - single converter code - type int scalar
    bits: int,  # bits = n_bit (bits) - converter resolution - type int scalar
    er: NDArray[np.float64],  # er = epsilon_j (LSB) - binary DAC bit-weight errors - type float64 ndarray, shape (K,)
    bw: float,  # bw = b_INL (LSB) - midscale bow of the DAC transfer - type float scalar
    lo: float,  # lo = V_min (V) - lower output rail - type float scalar
    hi: float,  # hi = V_max (V) - upper output rail - type float scalar
) -> (
    float  # return = V_bias (V) - bias-DAC target after scaling between its rails - type float scalar
):
    # linearly map normalized DAC output between its two calibrated voltage endpoints.
    return lo + (hi - lo) * physics_normalized_dac_drive(c, bits, er, bw)


# slew and settle
# x - (1 - e^(-x)) = x + expm1(-x) for x >= 0, accurate for small x (Taylor series below 1e-3).
@njit(cache=True)
def helper_stable_ramp_integral_factor(
    x: float,  # x = dt/tau (1) - elapsed interval divided by settling time - type float scalar
) -> (
    float  # return = x+exp(-x)-1 (1) - cancellation-resistant ramp integral factor - type float scalar
):
    # for a very short step the two leading terms cancel in ordinary floating-point arithmetic.
    if x < 1e-3:
        # the series starts at second order and retains precision at tiny step lengths.
        return x * x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x / 120.0)))
    # expm1 evaluates the remaining exponential correction without subtracting two near-unit values.
    return x + math.expm1(-x)


# Slew limit, then a first-order settle filter, solved exactly over one tick.
# Slew - the slewed signal s(t) moves from s0 toward the target at |ds/dt| = rate until it arrives at t1 = |target - s0|/rate (or it stays a ramp for the whole tick).
# Settle - tau*dy/dt = s(t) - y.
# for the piecewise-linear s(t) the solution is exact (no step-size error) -
# on [0, t1] -  y(t) = s0 + r t - r tau + (y0 - s0 + r tau) e^(-t/tau)
# on [t1, dt] - y(t) = s1 + (y(t1) - s1) e^(-(t - t1)/tau)
# r is the signed slew rate during the ramp, s1 the slewed value at the end of the ramp.
# tau <= 0 means no settle filter (y = s).
# rate = inf means no slew limit.
# Updates y_slew and y_out to their end-of-tick values and writes the exact tick average of y to out_avg (the value a zero-order-hold load sees).
# units - whatever target is in (normalized drive, or volts for the bias DAC) - rate in those units per second, tau and dt in s.
# axes - N = rings or lanes.
@njit(cache=True, _nrt=False)
def physics_slew_and_settle_row(
    target: NDArray[np.float64],  # target = y_target (drive units) - requested normalized heater drive or bias voltage - type float64 ndarray, shape (N,)
    y_slew: NDArray[np.float64],  # y_slew = y_slew (drive units) - state after the slew limiter - type float64 ndarray, shape (N,)
    y_out: NDArray[np.float64],  # y_out = y (drive units) - settling-filter end value - type float64 ndarray, shape (N,)
    rate: NDArray[np.float64],  # rate = s_max (drive units/s) - maximum slew magnitude - type float64 ndarray, shape (1|N,)
    tau: NDArray[np.float64],  # tau = tau (s) - first-order analog settling time - type float64 ndarray, shape (1|N,)
    dt: float,  # dt = dt (s) - duration of one plant tick - type float scalar
    out_avg: NDArray[np.float64],  # out_avg = y_avg (drive units) - mean settled output over this tick - type float64 ndarray, shape (N,)
) -> (
    None  # return = None - advance analog state and write interval-mean drive - type None
):
    # each actuator starts from its own slew position and filtered output.
    for n in range(target.shape[0]):
        slew_rate = rate[helper_shared_axis_index(rate, n)]
        settle_time_s = tau[helper_shared_axis_index(tau, n)]
        start_slew_value = y_slew[n]
        start_filtered_value = y_out[n]
        target_value = target[n]
        # the distance to target sets how long the drive ramps before it holds steady.
        target_gap = target_value - start_slew_value
        if target_gap == 0.0 or math.isinf(slew_rate):  # no ramp - the slewed value is at the target all tick
            ramp_duration_s = 0.0
            signed_slew_rate = 0.0
            end_slew_value = target_value
        elif slew_rate * dt >= abs(target_gap):  # the ramp arrives within the tick, at t1
            # divide the distance to the target by the maximum rate of change.
            ramp_duration_s = abs(target_gap) / slew_rate
            signed_slew_rate = math.copysign(slew_rate, target_gap)
            end_slew_value = target_value
        else:  # the ramp lasts the whole tick
            ramp_duration_s = dt
            signed_slew_rate = math.copysign(slew_rate, target_gap)
            # advance the slewed value by its signed rate times the tick duration.
            end_slew_value = start_slew_value + signed_slew_rate * dt
        # a zero settling time makes output follow the piecewise-linear slew waveform immediately.
        if settle_time_s <= 0.0:
            # integrate the trapezoid during the ramp and the constant target during the hold.
            tick_output_integral = (
                start_slew_value * ramp_duration_s
                + 0.5 * signed_slew_rate * ramp_duration_s * ramp_duration_s
                + end_slew_value * (dt - ramp_duration_s)
            )
            end_filtered_value = end_slew_value
        else:
            # a positive ramp interval contributes both an end state and an area under the filtered waveform.
            if ramp_duration_s > 0.0:
                ramp_response_fraction = -math.expm1(
                    -ramp_duration_s / settle_time_s
                )  # 1 - e^(-t1/tau), accurate for small t1/tau
                filtered_ramp_time_s = settle_time_s * helper_stable_ramp_integral_factor(
                    ramp_duration_s / settle_time_s
                )  # t1 - tau*(1 - e^(-t1/tau)) >= 0, no cancellation
                # same solution as the comments, rearranged so that the large terms +-r*tau do not cancel -
                filtered_value_at_ramp_end = (
                    start_filtered_value
                    + (start_slew_value - start_filtered_value) * ramp_response_fraction
                    + signed_slew_rate * filtered_ramp_time_s
                )
                # integrate the filtered ramp to obtain its contribution to the tick average.
                ramp_output_integral = (
                    start_slew_value * ramp_duration_s
                    + 0.5 * signed_slew_rate * ramp_duration_s * ramp_duration_s
                    + (start_filtered_value - start_slew_value) * settle_time_s * ramp_response_fraction
                    - signed_slew_rate * settle_time_s * filtered_ramp_time_s
                )
            else:
                # an absent ramp leaves the filter at its initial state before the hold.
                filtered_value_at_ramp_end = start_filtered_value
                ramp_output_integral = 0.0
            hold_duration_s = dt - ramp_duration_s  # the rest of the tick, at the constant slewed value s1
            # only time left after slewing can relax toward the fixed endpoint.
            if hold_duration_s > 0.0:
                # evaluate one minus exponential retention accurately for short holds.
                hold_response_fraction = -math.expm1(-hold_duration_s / settle_time_s)
                # the remaining gap to the held target decays exponentially during the hold.
                end_filtered_value = end_slew_value + (filtered_value_at_ramp_end - end_slew_value) * (
                    1.0 - hold_response_fraction
                )
                # integrate the held target plus the exponentially decaying initial gap.
                hold_output_integral = (
                    end_slew_value * hold_duration_s
                    + (filtered_value_at_ramp_end - end_slew_value) * settle_time_s * hold_response_fraction
                )
            else:
                # a zero-duration hold preserves the output reached at the ramp endpoint.
                end_filtered_value = filtered_value_at_ramp_end
                hold_output_integral = 0.0
            # sum both interval areas before normalizing to a mean drive.
            tick_output_integral = ramp_output_integral + hold_output_integral
        y_slew[n] = end_slew_value
        y_out[n] = end_filtered_value
        # division by the full tick duration gives the drive seen by the thermal step.
        out_avg[n] = tick_output_integral / dt


# True when every ring's actuator path is at rest, so that the engine's multi-tick stepping may skip ticks.
# Conditions per ring - no command is waiting in the latch (has_pending == 0 - a DAC with a maximum update rate writes it on a later tick), every FIFO slot holds the register value (the FIFO output cannot change), the slewed value equals the DAC target of that code, and |y_out - target| <= tol.
# target is the last u_target (or v_target) of the same tick.
# While quiescent the FIFO may be skipped - advance the settle filter with settle_advance_row.
# the caller checks when bias DAC noise will be redrawn.
# axes - D = queue slots, N = rings or lanes.
@njit(cache=True, _nrt=False)
def validation_actuator_at_rest(
    reg: NDArray[np.int64],  # reg = c_reg (codes) - held converter register - type int64 ndarray, shape (N,)
    has_pending: NDArray[np.int8],  # has_pending = pending (1) - queued write flag - type int8 ndarray, shape (N,)
    fifo: NDArray[np.int64],  # fifo = queue (codes) - delayed register values by ring and latency slot - type int64 ndarray, shape (N,D)
    y_slew: NDArray[np.float64],  # y_slew = y_slew (drive units) - state after the slew limiter - type float64 ndarray, shape (N,)
    y_out: NDArray[np.float64],  # y_out = y (drive units) - settling-filter end value - type float64 ndarray, shape (N,)
    target: NDArray[np.float64],  # target = y_target (drive units) - requested normalized heater drive or bias voltage - type float64 ndarray, shape (N,)
    tol: float,  # tol = epsilon (drive units) - accepted absolute settling error - type float scalar
) -> (
    bool  # return = quiet (1) - true when queued commands and analog state can hold their present values - type bool scalar
):
    # every ring must be quiet before the engine can skip individual actuator ticks.
    for n in range(reg.shape[0]):
        # a pending register write can change the target even at a constant requested code.
        if has_pending[n] != 0:
            return False
        # inspect transport history because a delayed code can still be in flight.
        for j in range(fifo.shape[1]):
            # a delayed value different from the held code will eventually reach the DAC.
            if fifo[n, j] != reg[n]:
                return False
        # the slew and filtered output must both have reached the target within their allowed tolerances.
        if y_slew[n] != target[n] or abs(y_out[n] - target[n]) > tol:
            return False
    return True


# exact advance of the settle filter over n_ticks ticks, with a constant slew target that is already reached.
# y <- target + (y - target) * exp(-n_ticks*dt/tau)   (tau <= 0 - y <- target).
# dt and tau in s.
# axes - N = rings or lanes.
@njit(cache=True, _nrt=False)
def physics_settling_over_idle_ticks(
    target: NDArray[np.float64],  # target = y_target (drive units) - requested normalized heater drive or bias voltage - type float64 ndarray, shape (N,)
    y_slew: NDArray[np.float64],  # y_slew = y_slew (drive units) - state after the slew limiter - type float64 ndarray, shape (N,)
    y_out: NDArray[np.float64],  # y_out = y (drive units) - settling-filter end value - type float64 ndarray, shape (N,)
    tau: NDArray[np.float64],  # tau = tau (s) - first-order analog settling time - type float64 ndarray, shape (1|N,)
    dt: float,  # dt = dt (s) - duration of one plant tick - type float scalar
    n_ticks: int,  # n_ticks = n (ticks) - elapsed ticks at fixed target - type int scalar
) -> (
    None  # return = None - update analog state after the idle interval - type None
):
    # propagate each settled target over the entire skipped interval.
    for n in range(target.shape[0]):
        settle_time_s = tau[helper_shared_axis_index(tau, n)]
        y_slew[n] = target[n]
        # instantaneous settling sends the output directly to the target.
        if settle_time_s <= 0.0:
            y_out[n] = target[n]
        else:
            # the residual output error decays for the total elapsed time across all skipped ticks.
            y_out[n] = target[n] + (y_out[n] - target[n]) * math.exp(-n_ticks * dt / settle_time_s)
