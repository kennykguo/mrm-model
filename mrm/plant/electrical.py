# model heater drive, junction bias, and electrical heat in each ring.
# HeaterBank and BiasBank hold actuator state and advance one plant tick.
# heater_power_row converts heater drive to power with temperature-dependent resistance.
# JunctionTable supplies index change, free-carrier loss, capacitance, and series resistance.
# data_activity_heat_row computes junction and driver heat.
# command register -> DAC latency FIFO -> transfer curve -> slew limit -> settling -> electrical output.
# the controller's computation delay is applied upstream by mrm.plant.io and the engine.
# this file owns the hardware delays after the register latch.
# applied_codes reads the register, not the analog output.
# tick k starts at k*dt.
# a command latched at k acts over interval [k+d, k+d+1), where d is DAC latency in ticks.
# the thermal model receives the driver law evaluated at the interval-average settled drive.
# call the actuator every tick, in order.
# actuator_quiescent_row identifies when the engine can skip ticks.
# voltage drive sets V/V_FS.
# current drive sets I/I_FS.
# regulated power sets P/P_FS.
# dac_pwm sets the period-average squared voltage fraction.
# heater_target_row describes the PWM waveform, and heater_power_row describes the temperature feedback and compliance limits.
# the unpublished driver law is a model hypothesis.
# heater_steady_state solves the same electrical balance for static reports.
# positive junction voltage means reverse bias.
# nrz_levels_row places the two data levels around the bias or below it.
# junction_eval_row scales a full-circumference junction table to the junction's actual length.
# units are SI.
# temperatures use K, powers W, voltages V, currents A, and times s.
# resistance is in ohm.
# resistance laws use temperature differences, so matching Celsius scales also give the same difference.
# B denotes simulated worlds and N rings per world.
# row kernels operate on one world.
# batched kernels broadcast shared parameter axes and keep the worlds independent.
# kernels run with or without numba.
# sources - docs/research/03_mrm_compact_models.md and docs/research/07_design_critique.md.
# PWM timing comes from patent US11409045, documented in docs/research/01_lightmatter_public.md.
from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from mrm.params.realize import PlantParams

from numpy.typing import ArrayLike, DTypeLike, NDArray
import numpy as np
from numba import njit

from mrm.core.timing import rate_to_period_ticks, seconds_to_ticks

__all__ = [
    "LAW_VOLTAGE", "LAW_CURRENT", "LAW_POWER", "LAW_DAC_PWM", "DRIVER_LAWS",
    "LEVELS_CENTERED", "LEVELS_ONE_SIDED", "LEVEL_MODES",
    "FLAG_COMPLIANCE", "FLAG_SUPPLY", "FLAG_RUNAWAY", "FLAG_FORWARD_CLIP", "FLAG_GRID_CLIP",
    "PAT2_PWM_PERIOD_S", "PAT2_PWM_BITS", "PAT2_DAC_BITS", "G26_BIAS_V_MIN", "G26_BIAS_V_MAX",
    "JUNCTION_GRID_V_MIN", "JUNCTION_GRID_V_MAX",
    # row kernels
    "latch_row", "fifo_row", "dac_frac", "heater_target_row", "heater_target_one", "bias_target_row", "bias_target_one",
    "slew_settle_row",
    "actuator_quiescent_row", "settle_advance_row",
    "heater_power_row", "supply_limit_row", "heater_bank_step_row", "bias_bank_step_row", "nrz_levels_row",
    "junction_eval_row", "junction_swing_capacitance_row", "data_activity_heat_row",
    # batched kernels
    "heater_bank_step", "bias_bank_step", "nrz_levels", "junction_eval", "junction_swing_capacitance",
    "data_activity_heat",
    # Python API
    "HeaterDriverParams", "HeaterBank", "HeaterTickOut", "BiasDacParams", "BiasBank", "BiasTickOut",
    "JunctionTable", "load_junction_table", "analytic_junction_table", "analytic_junction_table_from_ring",
    "depletion_shift_m",
    "junction_efficiency_m_per_v", "junction_dqi_dv_frac_per_v", "heater_steady_state", "heater_gain_w_per_code",
    "electrothermal_loop_gain",
    "closed_loop_gain_factor", "compliance_headroom_v", "pwm_ripple_pp_k", "dac_bit_errors_from_spec",
    "dac_transfer_curve", "data_activity_heat_w",
]

# enums and flags
# driver laws - uncertainty.heater.driver_mode selects the electrical source model
LAW_VOLTAGE = 0   # V = u * V_FS
LAW_CURRENT = 1   # I = u * I_FS
LAW_POWER = 2     # P = u * P_FS (regulated power)
LAW_DAC_PWM = 3   # coarse voltage DAC + PWM - u = <(V/V_FS)^2> over the PWM period
DRIVER_LAWS = {"voltage": LAW_VOLTAGE, "current": LAW_CURRENT, "power": LAW_POWER, "dac_pwm": LAW_DAC_PWM}

# data-level placement relative to bias - preset key driver.level_convention
LEVELS_CENTERED = 0   # V_lo,hi = V_bias -+ Vpp/2 (so the low level V_bias - Vpp/2 can reach forward bias)
LEVELS_ONE_SIDED = 1  # V_lo = V_bias - Vpp, V_hi = V_bias (DC on one terminal, rail-to-rail driver on the other)
LEVEL_MODES = {"centered": LEVELS_CENTERED, "one_sided": LEVELS_ONE_SIDED}

# status flags, OR-ed into an int8 bitfield per ring and tick
FLAG_COMPLIANCE = 1    # driver output hit its compliance voltage
FLAG_SUPPLY = 2        # array heater supply limit scaled this world's heaters down
FLAG_RUNAWAY = 4       # electrothermal runaway guard (current drive with I^2*R0*alpha*g >= 1, or alpha < 0 voltage)
FLAG_FORWARD_CLIP = 8  # an NRZ level was clamped at the forward-bias floor of the junction grid
FLAG_GRID_CLIP = 16    # a junction lookup fell outside the table and was held at the end value

# hardware constants (provenance stated)
PAT2_PWM_PERIOD_S = 2.56e-6  # printed, PAT-2 (US11409045) - "1/256 increments over a 2.560 us period"
PAT2_PWM_BITS = 8            # printed, PAT-2 - 8-bit PWM
PAT2_DAC_BITS = 8            # printed, PAT-2 - low-precision 8-bit DAC (8 + 8 = "about 16 bits")
G26_BIAS_V_MIN = 1.0         # printed (axis), G26 - LM26-S slide 9 / HC slide 16 bias axis 1.0 to 3.75 V
G26_BIAS_V_MAX = 3.75        # printed (axis), same source
JUNCTION_GRID_V_MIN = -0.5   # contract (docs/ARCHITECTURE.md, 5.4 "Junction") - the grid spans -0.5 V (forward)
JUNCTION_GRID_V_MAX = 4.0    # ... to 4.0 V reverse

_NEVER = -(1 << 62)  # "last update" tick before any update - makes the first register write always pass
# unsigned-index cast for the per-tick table lookups.
# numba adds a negative-index wraparound (a compare and a select) to every access with a signed index that it cannot prove non-negative - an unsigned index has none.
# every index cast with _as_unsigned_array_index here is non-negative by construction, so the values are the same, bit for bit.
_as_unsigned_array_index = np.uint64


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

_bidx = helper_shared_axis_index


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

dac_frac = physics_normalized_dac_drive


# count high clocks before clock c for a left-aligned PWM waveform.
# d is the high-clock count per period.
# all three arguments are integer clock counts.
@njit(cache=True)
def helper_accumulated_pwm_high_clocks(
    c: int,  # c = k (clocks) - elapsed clocks from the PWM origin - type int scalar
    d: int,  # d = d (clocks) - high clocks in each PWM period - type int scalar
    period_clocks: int,  # period_clocks = n_period (clocks) - length of the PWM period - type int scalar
) -> (
    int  # return = n_high (clocks) - accumulated high clocks before the boundary - type int scalar
):
    # full PWM periods each contribute the same programmed number of high clocks.
    whole_periods = c // period_clocks
    remaining_clocks = c - whole_periods * period_clocks
    # only the leading high clocks of the final incomplete period contribute.
    return whole_periods * d + (remaining_clocks if remaining_clocks < d else d)

_pwm_high_clocks = helper_accumulated_pwm_high_clocks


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

latch_row = physics_latch_command_row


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

fifo_row = physics_delay_register_row


# DAC transfer
# Heater DAC transfer for one world - code -> normalized drive u (period average) and the PWM ripple term.
# voltage/current/power - u = dac_frac(code, bits) (V/V_FS, I/I_FS or P/P_FS).
# dac_pwm (PAT-2) - code = 2^p*N + d with p = pwm_bits.
# an inner (bits - p)-bit voltage DAC outputs level N+1 for d of the 2^p PWM clocks and level N for the rest, so the period average is u = (1 - f)*x_N^2 + f*x_{N+1}^2,   f = d/2^p,   x_N = dac_frac(N, bits - p)
# (x_{N+1} is held at full scale for N = 2^(bits-p) - 1).
# with pwm_ripple = 1 the ripple term is the exact tick average of the PWM waveform minus the period average -
# ripple = (x_{N+1}^2 - x_N^2) * (h - f),  h = fraction of the tick [k*dt, (k+1)*dt) with the PWM high, counted in whole PWM clocks (dt must be dt_clk PWM clocks - PWM clock = 2.56 us / 256 = 10 ns).
# Its mean over a PWM period is zero.
# bit_err (Nx, K) - bit-weight errors in LSB of the DAC that the law uses - bow (Nx,) LSB.
# Approximations (dac_pwm) - the ripple is added after the settle filter, so a settle_tau_s comparable to the PWM clock does not attenuate it (an overestimate).
# the slew limit acts on the period-average power fraction u, so a slew in codes/s maps to u only approximately (du/dcode ~ 2*code/code_max^2 varies across the range).
# axes - K = DAC bit weights, N = rings or lanes.
@njit(cache=True)
def physics_heater_drive_target_row(
    code: NDArray[np.int64],  # code = c (codes) - requested converter code - type int64 ndarray, shape (N,)
    law: int,  # law = law (1) - voltage, current, power or PWM drive law - type int scalar
    bits: int,  # bits = n_bit (bits) - converter resolution - type int scalar
    pwm_bits: int,  # pwm_bits = n_PWM (bits) - low code bits assigned to PWM timing - type int scalar
    bit_err: NDArray[np.float64],  # bit_err = epsilon_j (LSB) - DAC weight error by ring and bit - type float64 ndarray, shape (1|N,K)
    bow: NDArray[np.float64],  # bow = b_INL (LSB) - midscale transfer bow - type float64 ndarray, shape (1|N,)
    pwm_ripple: int,  # pwm_ripple = enable_PWM (1) - include within-period PWM variation - type int scalar
    tick: int,  # tick = k (ticks) - start of the current plant interval - type int scalar
    dt_clk: int,  # dt_clk = n_clk (clocks) - PWM clocks in a plant tick - type int scalar
    out_u: NDArray[np.float64],  # out_u = u_target (1) - period-average normalized actuator target - type float64 ndarray, shape (N,)
    out_ripple: NDArray[np.float64],  # out_ripple = delta_u (1) - tick drive minus the PWM period average - type float64 ndarray, shape (N,)
) -> (
    None  # return = None - write average heater drive and PWM ripple - type None
):
    # each ring’s DAC weights and integral nonlinearity can differ.
    for n in range(code.shape[0]):
        u, rip = physics_heater_drive_target(code[n], law, bits, pwm_bits, bit_err[helper_shared_axis_index(bit_err, n)], bow[helper_shared_axis_index(bow, n)],
                                   pwm_ripple, tick, dt_clk)
        out_u[n] = u
        out_ripple[n] = rip

heater_target_row = physics_heater_drive_target_row


# return one channel's normalized drive and PWM ripple for code c.
# er holds DAC bit-weight errors in LSB.
# bw is the INL bow in LSB.
# heater_target_row defines the PWM average.
# without ripple, both outputs depend only on the code and fixed transfer parameters.
# axes - K = DAC bit weights.
@njit(cache=True, _nrt=False)
def physics_heater_drive_target(
    c: int,  # c = c (codes) - single converter code - type int scalar
    law: int,  # law = law (1) - voltage, current, power or PWM drive law - type int scalar
    bits: int,  # bits = n_bit (bits) - converter resolution - type int scalar
    pwm_bits: int,  # pwm_bits = n_PWM (bits) - low code bits assigned to PWM timing - type int scalar
    er: NDArray[np.float64],  # er = epsilon_j (LSB) - binary DAC bit-weight errors - type float64 ndarray, shape (K,)
    bw: float,  # bw = b_INL (LSB) - midscale bow of the DAC transfer - type float scalar
    pwm_ripple: int,  # pwm_ripple = enable_PWM (1) - include within-period PWM variation - type int scalar
    tick: int,  # tick = k (ticks) - start of the current plant interval - type int scalar
    dt_clk: int,  # dt_clk = n_clk (clocks) - PWM clocks in a plant tick - type int scalar
) -> tuple[
    float,  # return[0] = u (1) - period-average normalized drive - type float scalar
    float,  # return[1] = delta_u (1) - within-tick PWM deviation from the period average - type float scalar
]:
    # PWM uses the least significant bits as time fractions between adjacent analog levels.
    if law == LAW_DAC_PWM:
        # the remaining high bits select the analog DAC level for the whole PWM period.
        coarse_bits = bits - pwm_bits
        # the largest coarse code has every coarse bit set.
        coarse_max = (1 << coarse_bits) - 1
        pwm_clocks = 1 << pwm_bits                     # PWM clocks per PWM period
        coarse_code = c >> pwm_bits                         # level N of the coarse DAC
        duty_clocks = c - (coarse_code << pwm_bits)         # clocks per period at coarse level + 1
        duty = duty_clocks / pwm_clocks                # f = d / 2^p
        lower_voltage_fraction = physics_normalized_dac_drive(coarse_code, coarse_bits, er, bw)
        # the top analog level has no higher neighbor even at nonzero duty cycle.
        coarse_up = coarse_code + 1 if coarse_code < coarse_max else coarse_max
        upper_voltage_fraction = physics_normalized_dac_drive(coarse_up, coarse_bits, er, bw)
        # average squared voltage fractions over the low and high portions of the PWM period.
        average_power_fraction = (
            (1.0 - duty) * lower_voltage_fraction * lower_voltage_fraction
            + duty * upper_voltage_fraction * upper_voltage_fraction
        )
        # resolve the actual high clocks only when the ripple model is enabled.
        if pwm_ripple != 0:
            start_clock = tick * dt_clk                       # absolute PWM clock at the start of the tick
            # subtract cumulative high-clock counts at the tick boundaries and divide by the tick length.
            high_fraction = (helper_accumulated_pwm_high_clocks(start_clock + dt_clk, duty_clocks, pwm_clocks)
                    - helper_accumulated_pwm_high_clocks(start_clock, duty_clocks, pwm_clocks)) / dt_clk
            # subtract the full-period mean to isolate the ripple during this particular tick.
            return (
                average_power_fraction,
                (
                upper_voltage_fraction * upper_voltage_fraction - lower_voltage_fraction * lower_voltage_fraction
            ) * (high_fraction - duty),
            )
        # the averaged PWM model delivers the mean with zero ripple.
        return (
            average_power_fraction,
            0.0,
        )
    return (
        physics_normalized_dac_drive(c, bits, er, bw),
        0.0,
    )

heater_target_one = physics_heater_drive_target


# Bias DAC transfer for one world - V = v_min + (v_max - v_min)*dac_frac(code, bits)   [V].
# v_min/v_max (Nx,) - the printed G26 bias axis is 1.0 to 3.75 V (ring.bias_dac - LM26-S slide 9).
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

bias_target_row = physics_bias_drive_target_row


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

bias_target_one = physics_bias_drive_target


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

_x_plus_expm1_neg = helper_stable_ramp_integral_factor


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

slew_settle_row = physics_slew_and_settle_row


# True when every ring's actuator path is at rest, so that the engine's multi-tick stepping may skip ticks.
# Conditions per ring - no command is waiting in the latch (has_pending == 0 - a DAC with a maximum update rate writes it on a later tick), every FIFO slot holds the register value (the FIFO output cannot change), the slewed value equals the DAC target of that code, and |y_out - target| <= tol.
# target is the last u_target (or v_target) of the same tick.
# While quiescent the FIFO may be skipped - advance the settle filter with settle_advance_row.
# not covered here (the caller must check them) - a dac_pwm ripple term (varies every tick unless dt is a whole number of PWM periods) and bias-DAC noise (redrawn every noise period).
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

actuator_quiescent_row = validation_actuator_at_rest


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

settle_advance_row = physics_settling_over_idle_ticks


# driver law + TCR
# solve P*(r_o + k*P) = v2 for power in W.
# v2 is squared voltage in V^2.
# r_o is resistance in ohm before this tick's own heating.
# k is the in-tick resistance increase in ohm/W.
# the rationalized positive root avoids cancellation.
# return (power_w, runaway_flag).
# a negative discriminant uses the explicit v2/r_o fallback and sets the flag.
# this case can occur with negative TCR under voltage drive.
@njit(cache=True)
def solver_heater_power_at_voltage(
    v2: float,  # v2 = V^2 (V^2) - squared applied heater voltage - type float scalar
    r_o: float,  # r_o = R_pre (ohm) - positive heater resistance before this interval's power - type float scalar
    k: float,  # k = dR/dP (ohm/W) - in-tick resistance change per watt - type float scalar
) -> tuple[
    float,  # return[0] = P_H (W) - heater power at the applied voltage - type float scalar
    int,  # return[1] = runaway (1) - one when the quadratic has no real root - type int scalar
]:
    # substituting R = r_o + k P into P R = V² gives the quadratic discriminant.
    power_quadratic_discriminant = r_o * r_o + 4.0 * k * v2
    # a negative discriminant rules out a real implicit power at this drive voltage.
    if power_quadratic_discriminant < 0.0:
        # freeze resistance at its positive pre-tick value to estimate power and flag the missing real root.
        return (
            v2 / r_o,
            1,
        )
    # rationalize the quadratic root to avoid subtracting nearly equal resistances at small gain.
    return (
        2.0 * v2 / (r_o + math.sqrt(power_quadratic_discriminant)),
        0,
    )

_power_from_v2 = solver_heater_power_at_voltage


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
# dac_pwm - P = <V^2>/(r_o + kP), <V^2> = u*V_FS^2 (V, I reported as rms)
# Compliance - if the required V exceeds v_comp, the output saturates as a voltage source at v_comp (FLAG_COMPLIANCE).
# Current-drive runaway (k I^2 >= 1, FLAG_RUNAWAY) ends in compliance.
# with no compliance
# limit (v_comp = inf) the explicit P = I^2 r_o is returned, so the runaway grows tick by tick and stays finite.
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
    law: int,  # law = law (1) - voltage, current, power or PWM drive law - type int scalar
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
            at_compliance = False
            runaway_without_compliance_limit = False
            # at unit loop gain the unconstrained current-driven power no longer has a finite positive solution.
            if electrothermal_loop_gain >= 1.0:
                flags_n |= FLAG_RUNAWAY
                if math.isinf(compliance_voltage_v):
                    # no compliance limit - the implicit solve has no finite root within the tick.
                    # Fall back to the explicit (lagged) power at the start-of-tick resistance, so the runaway shows as growth over the next ticks instead of a NaN that would poison the thermal state.
                    runaway_without_compliance_limit = True
                else:
                    # a finite voltage ceiling can recover a voltage-limited operating point after runaway.
                    at_compliance = True
                # use the initial resistance for the explicit fallback when there is no finite compliance rail.
                heater_power_w = heater_current_a * heater_current_a * resistance_before_own_heat_ohm
                heater_resistance_ohm = resistance_before_own_heat_ohm
            else:
                # divide the baseline Joule power by one minus the resistance feedback gain.
                heater_power_w = (
                    heater_current_a
                    * heater_current_a
                    * resistance_before_own_heat_ohm
                    / (1.0 - electrothermal_loop_gain)
                )
                heater_resistance_ohm = (
                    resistance_before_own_heat_ohm + d_resistance_d_power_ohm_per_w * heater_power_w
                )
                # compliance takes over when the requested current would require too much voltage.
                if heater_current_a * heater_resistance_ohm > compliance_voltage_v:
                    at_compliance = True
            # an unlimited runaway fallback cannot switch to a finite voltage-limited solution.
            if runaway_without_compliance_limit:
                # report voltage implied by the fallback current and resistance.
                heater_voltage_v = heater_current_a * heater_resistance_ohm
            elif at_compliance:  # the current source saturates at v_comp
                flags_n |= FLAG_COMPLIANCE
                heater_power_w, runaway = solver_heater_power_at_voltage(
                    compliance_voltage_v * compliance_voltage_v,
                    resistance_before_own_heat_ohm,
                    d_resistance_d_power_ohm_per_w,
                )
                # preserve a warning flag when the voltage-limited quadratic has no real root.
                if runaway:
                    flags_n |= FLAG_RUNAWAY
                # update resistance using the heat actually delivered at the ceiling.
                heater_resistance_ohm = (
                    resistance_before_own_heat_ohm + d_resistance_d_power_ohm_per_w * heater_power_w
                )
                heater_voltage_v = compliance_voltage_v
                heater_current_a = compliance_voltage_v / heater_resistance_ohm
            else:
                # the solved resistance determines the reported voltage for a current-driven heater.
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
                heater_power_w, runaway = solver_heater_power_at_voltage(
                    compliance_voltage_v * compliance_voltage_v,
                    resistance_before_own_heat_ohm,
                    d_resistance_d_power_ohm_per_w,
                )
                # propagate the failed implicit-root flag into this ring’s output status.
                if runaway:
                    flags_n |= FLAG_RUNAWAY
                # recompute resistance for the lower power actually available at the rail.
                heater_resistance_ohm = (
                    resistance_before_own_heat_ohm + d_resistance_d_power_ohm_per_w * heater_power_w
                )
                heater_voltage_v = compliance_voltage_v
            # apply Ohm’s law after the power and resistance are consistent.
            heater_current_a = heater_voltage_v / heater_resistance_ohm
        else:  # voltage and dac_pwm
            full_scale_voltage_v = v_fs[helper_shared_axis_index(v_fs, n)]
            # PWM drive already represents mean squared voltage as a full-scale fraction.
            if law == LAW_DAC_PWM:
                # a time fraction cannot exceed one complete PWM period.
                if drive_fraction > 1.0:
                    drive_fraction = 1.0
                mean_squared_voltage_v2 = (
                    drive_fraction * full_scale_voltage_v * full_scale_voltage_v
                )  # <V^2> - u is already a power fraction
            else:
                # a static voltage command needs squaring before it can specify Joule heating.
                mean_squared_voltage_v2 = (drive_fraction * full_scale_voltage_v) * (
                    drive_fraction * full_scale_voltage_v
                )
            # clip squared voltage against the squared compliance limit before solving for power.
            if mean_squared_voltage_v2 > compliance_voltage_v * compliance_voltage_v:
                flags_n |= FLAG_COMPLIANCE
                # the voltage-limited solve must use the actual voltage at the heater.
                mean_squared_voltage_v2 = compliance_voltage_v * compliance_voltage_v
            heater_power_w, runaway = solver_heater_power_at_voltage(
                mean_squared_voltage_v2, resistance_before_own_heat_ohm, d_resistance_d_power_ohm_per_w
            )
            # keep the root failure visible even though a fallback power is available.
            if runaway:
                flags_n |= FLAG_RUNAWAY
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

heater_power_row = solver_heater_power_row


# apply one world's common heater supply limit in place and return its drive scale.
# p, v, and i hold per-ring power in W, voltage in V, and current in A.
# p_max and i_max limit the sum over all heaters.
# use infinity for no limit.
# a scale s <= 1 multiplies V and I by s, and P by s^2.
# set FLAG_SUPPLY on every ring when limiting occurs.
# the model does not solve resistance again after scaling.
# the next tick sees the lower temperature.
# for dac_pwm, i is RMS current.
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

supply_limit_row = physics_apply_supply_limits


# heater bank
# one plant tick of the heater actuator path for one world, in the event order of the module comments.
# State (N,) arrays, updated in place - reg (= applied_codes), pending, has_pending, last_update, fifo (N, D), y_slew, y_out (normalized drive u).
# Scalars - tick, law, bits, pwm_bits, pwm_ripple (0/1), dt_clk (PWM clocks per tick), code_lo/code_hi (register clamp range), latency_ticks, min_update_ticks, dt (s), p_max (W), i_max (A).
# Parameter rows (Nx,) - bit_err (Nx, K), bow, slew_u_per_s (1/s), settle_tau_s (s), r0 (ohm), alpha (1/K), t0, v_fs (V), i_fs (A), p_fs (W), v_comp (V).
# Thermal inputs (Nx,) - t_heater_pre (K) and g_self (K/W), see heater_power_row.
# outputs (N,) - code_dac (code leaving the FIFO), u_target, ripple, u_avg (tick-average drive incl. ripple), out_p (W), out_v (V), out_i (A), out_r (ohm), out_flags (reset here).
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
    law: int,  # law = law (1) - voltage, current, power or PWM drive law - type int scalar
    bits: int,  # bits = n_bit (bits) - converter resolution - type int scalar
    pwm_bits: int,  # pwm_bits = n_PWM (bits) - low code bits assigned to PWM timing - type int scalar
    pwm_ripple: int,  # pwm_ripple = enable_PWM (1) - include within-period PWM variation - type int scalar
    dt_clk: int,  # dt_clk = n_clk (clocks) - PWM clocks in a plant tick - type int scalar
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
    u_target: NDArray[np.float64],  # u_target = u_target (1) - period-average normalized actuator target - type float64 ndarray, shape (N,)
    ripple: NDArray[np.float64],  # ripple = delta_u (1) - tick drive minus the PWM period average - type float64 ndarray, shape (N,)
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
        full = (1 << bits) - 1
        # faults may be shared or independent across rings.
        for n in range(code_dac.shape[0]):
            # add the fault to the code that actually reached the DAC.
            # c is the commanded heater code including the additive code adjustment.
            c = code_dac[n] + code_add[helper_shared_axis_index(code_add, n)]
            # saturate the disturbed sum to the representable code interval.
            code_dac[n] = 0 if c < 0 else (full if c > full else c)
    physics_heater_drive_target_row(code_dac, law, bits, pwm_bits, bit_err, bow, pwm_ripple, tick, dt_clk, u_target, ripple)
    physics_slew_and_settle_row(u_target, y_slew, y_out, slew_u_per_s, settle_tau_s, dt, u_avg)
    # add the explicitly resolved ripple to the mean drive used for this tick.
    for n in range(u_avg.shape[0]):
        # a positive ripple raises delivered drive above its period mean for this tick.
        u_avg[n] = u_avg[n] + ripple[n]
        out_flags[n] = 0
    # local electrothermal solutions precede the shared supply limit.
    solver_heater_power_row(u_avg, law, t_heater_pre, g_self, r0, alpha, t0, v_fs, i_fs, p_fs, v_comp,
                     out_p, out_v, out_i, out_r, out_flags)
    return physics_apply_supply_limits(out_p, out_v, out_i, p_max, i_max, out_flags)

heater_bank_step_row = physics_heater_tick_row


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
    law: NDArray[np.int64],  # law = law (1) - voltage, current, power or PWM drive law - type int64 ndarray, shape (1|B,)
    bits: int,  # bits = n_bit (bits) - converter resolution - type int scalar
    pwm_bits: int,  # pwm_bits = n_PWM (bits) - low code bits assigned to PWM timing - type int scalar
    pwm_ripple: int,  # pwm_ripple = enable_PWM (1) - include within-period PWM variation - type int scalar
    dt_clk: int,  # dt_clk = n_clk (clocks) - PWM clocks in a plant tick - type int scalar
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
    u_target: NDArray[np.float64],  # u_target = u_target (1) - period-average normalized actuator target - type float64 ndarray, shape (B,N)
    ripple: NDArray[np.float64],  # ripple = delta_u (1) - tick drive minus the PWM period average - type float64 ndarray, shape (B,N)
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
                law[helper_shared_axis_index(law, b)], bits, pwm_bits, pwm_ripple, dt_clk, bit_err[helper_shared_axis_index(bit_err, b)], bow[helper_shared_axis_index(bow, b)],
                code_lo, code_hi, latency_ticks[helper_shared_axis_index(latency_ticks, b)], min_update_ticks,
                slew_u_per_s[helper_shared_axis_index(slew_u_per_s, b)], settle_tau_s[helper_shared_axis_index(settle_tau_s, b)], dt,
                r0[helper_shared_axis_index(r0, b)], alpha[helper_shared_axis_index(alpha, b)], t0[helper_shared_axis_index(t0, b)], v_fs[helper_shared_axis_index(v_fs, b)], i_fs[helper_shared_axis_index(i_fs, b)],
                p_fs[helper_shared_axis_index(p_fs, b)], v_comp[helper_shared_axis_index(v_comp, b)], p_max[helper_shared_axis_index(p_max, b)], i_max[helper_shared_axis_index(i_max, b)],
                t_heater_pre[helper_shared_axis_index(t_heater_pre, b)], g_self[helper_shared_axis_index(g_self, b)],
                code_dac[b], u_target[b], ripple[b], u_avg[b], out_p[b], out_v[b], out_i[b], out_r[b], out_flags[b])
        else:
            # selecting the device’s fault row enables code offsets before analog conversion.
            out_scale[b] = physics_heater_tick_row(
                tick, cmd[b], cmd_valid[b],
                reg[b], pending[b], has_pending[b], last_update[b], fifo[b], y_slew[b], y_out[b],
                law[helper_shared_axis_index(law, b)], bits, pwm_bits, pwm_ripple, dt_clk, bit_err[helper_shared_axis_index(bit_err, b)], bow[helper_shared_axis_index(bow, b)],
                code_lo, code_hi, latency_ticks[helper_shared_axis_index(latency_ticks, b)], min_update_ticks,
                slew_u_per_s[helper_shared_axis_index(slew_u_per_s, b)], settle_tau_s[helper_shared_axis_index(settle_tau_s, b)], dt,
                r0[helper_shared_axis_index(r0, b)], alpha[helper_shared_axis_index(alpha, b)], t0[helper_shared_axis_index(t0, b)], v_fs[helper_shared_axis_index(v_fs, b)], i_fs[helper_shared_axis_index(i_fs, b)],
                p_fs[helper_shared_axis_index(p_fs, b)], v_comp[helper_shared_axis_index(v_comp, b)], p_max[helper_shared_axis_index(p_max, b)], i_max[helper_shared_axis_index(i_max, b)],
                t_heater_pre[helper_shared_axis_index(t_heater_pre, b)], g_self[helper_shared_axis_index(g_self, b)],
                code_dac[b], u_target[b], ripple[b], u_avg[b], out_p[b], out_v[b], out_i[b], out_r[b], out_flags[b],
                code_add[helper_shared_axis_index(code_add, b)])

heater_bank_step = physics_heater_bank_tick


# bias bank
# one plant tick of the bias DAC path for one world (ring.bias_dac), in the same event order as the heater.
# register latch -> latency FIFO -> DAC transfer V = v_min + (v_max - v_min)*frac(code) -> + held DAC noise ->
# slew (slew_v_per_s, V/s) -> settle (settle_tau_s) -> + v_offset (scenario bias_offset_v, additive) -> V_bias.
# noise - noise_rms_codes (Nx,) is the rms in codes of this DAC, so V_n = noise_rms_codes*LSB*z with LSB = (v_max - v_min)/(2^bits - 1).
# a new draw from z (N,) (standard normal, from the counter RNG of mrm/core/rng.py) is taken on ticks with tick % noise_period_ticks == 0 and held in between.
# so its spectrum does not depend on dt when a finite update rate sets the period (with noise_period_ticks = 1 only its rms is dt-invariant).
# z may be (N,) or (1,).
# outputs (N,) - code_dac, v_target, out_v_avg (tick average, V), out_v_end (V).
# axes - D = queue slots, K = DAC bit weights, N = rings or lanes.
@njit(cache=True)
def physics_bias_tick_row(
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
    noise_hold: NDArray[np.float64],  # noise_hold = delta_V_noise (V) - held bias noise after conversion from codes to volts - type float64 ndarray, shape (N,)
    bits: int,  # bits = n_bit (bits) - converter resolution - type int scalar
    bit_err: NDArray[np.float64],  # bit_err = epsilon_j (LSB) - DAC weight error by ring and bit - type float64 ndarray, shape (N,K)
    bow: NDArray[np.float64],  # bow = b_INL (LSB) - midscale transfer bow - type float64 ndarray, shape (N,)
    v_min: NDArray[np.float64],  # v_min = V_min (V) - lower output rail - type float64 ndarray, shape (1|N,)
    v_max: NDArray[np.float64],  # v_max = V_max (V) - upper output rail - type float64 ndarray, shape (1|N,)
    latency_ticks: int,  # latency_ticks = d (ticks) - register-to-DAC propagation delay - type int scalar
    min_update_ticks: int,  # min_update_ticks = n_min (ticks) - minimum spacing between register writes - type int scalar
    noise_period_ticks: int,  # noise_period_ticks = n_noise (ticks) - interval between bias noise draws - type int scalar
    noise_rms_codes: NDArray[np.float64],  # noise_rms_codes = sigma_c (codes) - RMS bias noise amplitude - type float64 ndarray, shape (1|N,)
    z: NDArray[np.float64],  # z = z (1) - standard normal noise draw - type float64 ndarray, shape (1|N,)
    slew_v_per_s: NDArray[np.float64],  # slew_v_per_s = dV/dt (V/s) - maximum analog voltage slew - type float64 ndarray, shape (N,)
    settle_tau_s: NDArray[np.float64],  # settle_tau_s = tau (s) - first-order analog settling time - type float64 ndarray, shape (N,)
    dt: float,  # dt = dt (s) - duration of one plant tick - type float scalar
    v_offset: NDArray[np.float64],  # v_offset = delta_V (V) - external bias voltage offset - type float64 ndarray, shape (1|N,)
    code_dac: NDArray[np.int64],  # code_dac = c_DAC (codes) - delayed code at the converter - type int64 ndarray, shape (N,)
    v_target: NDArray[np.float64],  # v_target = V_target (V) - DAC voltage with noise and offset - type float64 ndarray, shape (N,)
    out_v_avg: NDArray[np.float64],  # out_v_avg = V_avg (V) - mean delivered bias voltage during the tick - type float64 ndarray, shape (N,)
    out_v_end: NDArray[np.float64],  # out_v_end = V_end (V) - delivered bias voltage at the end of the tick - type float64 ndarray, shape (N,)
) -> (
    None  # return = None - update the bias pipeline and write interval-mean and end voltages - type None
):
    # an unsigned DAC uses the all-ones word as its maximum code.
    code_max = (1 << bits) - 1
    physics_latch_command_row(cmd, cmd_valid, reg, pending, has_pending, last_update, tick, min_update_ticks, 0, code_max)
    physics_delay_register_row(reg, fifo, tick, latency_ticks, code_dac)
    physics_bias_drive_target_row(code_dac, bits, bit_err, bow, v_min, v_max, v_target)
    # update the held noise only at the bias noise clock edge.
    if tick % noise_period_ticks == 0:
        # each channel has its own voltage span and therefore its own noise scale.
        for n in range(noise_hold.shape[0]):
            # convert an RMS draw expressed in codes into volts using the local LSB size.
            lsb = (v_max[helper_shared_axis_index(v_max, n)] - v_min[helper_shared_axis_index(v_min, n)]) / code_max
            # convert one standard normal draw from RMS code units to volts.
            noise_hold[n] = noise_rms_codes[helper_shared_axis_index(noise_rms_codes, n)] * lsb * z[helper_shared_axis_index(z, n)]
    # the same held noise value applies between successive noise updates.
    for n in range(v_target.shape[0]):
        # bias noise is an additive voltage held until the next noise edge.
        v_target[n] = v_target[n] + noise_hold[n]
    # integrate the disturbed voltage through slew and settling before applying external offsets.
    physics_slew_and_settle_row(v_target, y_slew, y_out, slew_v_per_s, settle_tau_s, dt, out_v_avg)
    # reported mean and end voltage both include the external bias disturbance.
    for n in range(out_v_avg.shape[0]):
        off = v_offset[helper_shared_axis_index(v_offset, n)]
        # add the offset to the mean used by downstream thermal and optical calculations.
        out_v_avg[n] = out_v_avg[n] + off
        # add the held voltage offset to the drive at the tick endpoint.
        out_v_end[n] = y_out[n] + off

bias_bank_step_row = physics_bias_tick_row


# Batched bias_bank_step_row over worlds b - shapes as in heater_bank_step (z and v_offset (Bx, Nx)).
# axes - B = simulated worlds, D = queue slots, K = DAC bit weights, N = rings or lanes.
@njit(cache=True)
def physics_bias_bank_tick(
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
    noise_hold: NDArray[np.float64],  # noise_hold = delta_V_noise (V) - held bias noise after conversion from codes to volts - type float64 ndarray, shape (B,N)
    bits: int,  # bits = n_bit (bits) - converter resolution - type int scalar
    bit_err: NDArray[np.float64],  # bit_err = epsilon_j (LSB) - DAC weight error by ring and bit - type float64 ndarray, shape (1|B,N,K)
    bow: NDArray[np.float64],  # bow = b_INL (LSB) - midscale transfer bow - type float64 ndarray, shape (1|B,N)
    v_min: NDArray[np.float64],  # v_min = V_min (V) - lower output rail - type float64 ndarray, shape (1|B,1|N)
    v_max: NDArray[np.float64],  # v_max = V_max (V) - upper output rail - type float64 ndarray, shape (1|B,1|N)
    latency_ticks: NDArray[np.int64],  # latency_ticks = d (ticks) - register-to-DAC propagation delay - type int64 ndarray, shape (1|B,)
    min_update_ticks: int,  # min_update_ticks = n_min (ticks) - minimum spacing between register writes - type int scalar
    noise_period_ticks: int,  # noise_period_ticks = n_noise (ticks) - interval between bias noise draws - type int scalar
    noise_rms_codes: NDArray[np.float64],  # noise_rms_codes = sigma_c (codes) - RMS bias noise amplitude - type float64 ndarray, shape (1|B,1|N)
    z: NDArray[np.float64],  # z = z (1) - standard normal noise draw - type float64 ndarray, shape (1|B,1|N)
    slew_v_per_s: NDArray[np.float64],  # slew_v_per_s = dV/dt (V/s) - maximum analog voltage slew - type float64 ndarray, shape (1|B,N)
    settle_tau_s: NDArray[np.float64],  # settle_tau_s = tau (s) - first-order analog settling time - type float64 ndarray, shape (1|B,N)
    dt: float,  # dt = dt (s) - duration of one plant tick - type float scalar
    v_offset: NDArray[np.float64],  # v_offset = delta_V (V) - external bias voltage offset - type float64 ndarray, shape (1|B,1|N)
    code_dac: NDArray[np.int64],  # code_dac = c_DAC (codes) - delayed code at the converter - type int64 ndarray, shape (B,N)
    v_target: NDArray[np.float64],  # v_target = V_target (V) - DAC voltage with noise and offset - type float64 ndarray, shape (B,N)
    out_v_avg: NDArray[np.float64],  # out_v_avg = V_avg (V) - mean delivered bias voltage during the tick - type float64 ndarray, shape (B,N)
    out_v_end: NDArray[np.float64],  # out_v_end = V_end (V) - delivered bias voltage at the end of the tick - type float64 ndarray, shape (B,N)
) -> (
    None  # return = None - advance all bias pipelines and write voltages - type None
):
    # parameter and noise rows can differ between device realizations.
    for b in range(reg.shape[0]):
        physics_bias_tick_row(
            tick, cmd[b], cmd_valid[b],
            reg[b], pending[b], has_pending[b], last_update[b], fifo[b], y_slew[b], y_out[b], noise_hold[b],
            bits, bit_err[helper_shared_axis_index(bit_err, b)], bow[helper_shared_axis_index(bow, b)], v_min[helper_shared_axis_index(v_min, b)], v_max[helper_shared_axis_index(v_max, b)],
            latency_ticks[helper_shared_axis_index(latency_ticks, b)], min_update_ticks,
            noise_period_ticks, noise_rms_codes[helper_shared_axis_index(noise_rms_codes, b)], z[helper_shared_axis_index(z, b)],
            slew_v_per_s[helper_shared_axis_index(slew_v_per_s, b)], settle_tau_s[helper_shared_axis_index(settle_tau_s, b)], dt,
            v_offset[helper_shared_axis_index(v_offset, b)], code_dac[b], v_target[b], out_v_avg[b], out_v_end[b])

bias_bank_step = physics_bias_bank_tick


# NRZ levels
# Junction reverse voltage of the two NRZ levels for one world (forward bias is negative).
# mode LEVELS_CENTERED -  V_lo = V_bias - Vpp/2, V_hi = V_bias + Vpp/2
# mode LEVELS_ONE_SIDED - V_lo = V_bias - Vpp,   V_hi = V_bias           (bias on one terminal, rail-to-rail driver 0..Vpp on the other)
# Levels below v_floor (the forward end of the junction grid, -0.5 V) are clamped there with FLAG_FORWARD_CLIP - a depletion LUT cannot describe forward conduction.
# Levels above v_ceil are clamped with FLAG_GRID_CLIP.
# units V.
# v_bias, swing_vpp (Nx,) - outputs (N,) - flags OR-ed into out_flags.
# axes - N = rings or lanes.
@njit(cache=True, _nrt=False)
def physics_binary_voltage_levels_row(
    v_bias: NDArray[np.float64],  # v_bias = V_bias (V) - DC reverse bias - type float64 ndarray, shape (1|N,)
    swing_vpp: NDArray[np.float64],  # swing_vpp = V_pp (V) - peak-to-peak data swing - type float64 ndarray, shape (1|N,)
    mode: int,  # mode = mode (1) - centered or one-sided voltage levels - type int scalar
    v_floor: float,  # v_floor = V_rail (V) - permitted junction voltage rail - type float scalar
    v_ceil: float,  # v_ceil = V_rail (V) - permitted junction voltage rail - type float scalar
    out_lo: NDArray[np.float64],  # out_lo = V_0 (V) - low reverse-bias data voltage - type float64 ndarray, shape (N,)
    out_hi: NDArray[np.float64],  # out_hi = V_1 (V) - high reverse-bias data voltage - type float64 ndarray, shape (N,)
    out_flags: NDArray[np.int8],  # out_flags = flags (1) - per-ring hardware limit or clipping bits - type int8 ndarray, shape (N,)
) -> (
    None  # return = None - write both data voltages and rail flags - type None
):
    # each ring has its own bias and modulation swing.
    for n in range(out_lo.shape[0]):
        bias_v = v_bias[helper_shared_axis_index(v_bias, n)]
        swing_v = swing_vpp[helper_shared_axis_index(swing_vpp, n)]
        if mode == LEVELS_ONE_SIDED:
            # one-sided drive places the high data level at the bias voltage.
            low_voltage_v = bias_v - swing_v
            high_voltage_v = bias_v
        else:
            # symmetric drive places its two levels half a swing on either side of the bias.
            low_voltage_v = bias_v - 0.5 * swing_v
            # level one sits half the peak-to-peak swing above the bias voltage.
            high_voltage_v = bias_v + 0.5 * swing_v
        level_flags = 0
        # clipping the lower data level marks an unreachable requested junction voltage.
        if low_voltage_v < v_floor:
            low_voltage_v = v_floor
            # retain the flag for a level limited by the forward-voltage boundary.
            level_flags |= FLAG_FORWARD_CLIP
        # a bias far below the rail can also clip the nominal high level.
        if high_voltage_v < v_floor:
            high_voltage_v = v_floor
            # retain the flag for a level limited by the forward-voltage boundary.
            level_flags |= FLAG_FORWARD_CLIP
        # bound the high data state at the junction voltage ceiling.
        if high_voltage_v > v_ceil:
            high_voltage_v = v_ceil
            # retain the flag for a level limited by the voltage table boundary.
            level_flags |= FLAG_GRID_CLIP
        # a bias above the ceiling can also clip the lower data level.
        if low_voltage_v > v_ceil:
            low_voltage_v = v_ceil
            # retain the flag for a level limited by the voltage table boundary.
            level_flags |= FLAG_GRID_CLIP
        out_lo[n] = low_voltage_v
        out_hi[n] = high_voltage_v
        # preserve earlier flags when adding voltage rail events.
        out_flags[n] = out_flags[n] | level_flags

nrz_levels_row = physics_binary_voltage_levels_row


# Batched nrz_levels_row - v_bias and swing_vpp (Bx, Nx), outputs (B, N).
# axes - B = simulated worlds, N = rings or lanes.
@njit(cache=True)
def physics_binary_voltage_levels(
    v_bias: NDArray[np.float64],  # v_bias = V_bias (V) - DC reverse bias - type float64 ndarray, shape (1|B,1|N)
    swing_vpp: NDArray[np.float64],  # swing_vpp = V_pp (V) - peak-to-peak data swing - type float64 ndarray, shape (1|B,1|N)
    mode: int,  # mode = mode (1) - centered or one-sided voltage levels - type int scalar
    v_floor: float,  # v_floor = V_rail (V) - permitted junction voltage rail - type float scalar
    v_ceil: float,  # v_ceil = V_rail (V) - permitted junction voltage rail - type float scalar
    out_lo: NDArray[np.float64],  # out_lo = V_0 (V) - low reverse-bias data voltage - type float64 ndarray, shape (B,N)
    out_hi: NDArray[np.float64],  # out_hi = V_1 (V) - high reverse-bias data voltage - type float64 ndarray, shape (B,N)
    out_flags: NDArray[np.int8],  # out_flags = flags (1) - per-ring hardware limit or clipping bits - type int8 ndarray, shape (B,N)
) -> (
    None  # return = None - write both data voltages and rail flags for all devices - type None
):
    # emit both junction levels for each realized device.
    for b in range(out_lo.shape[0]):
        physics_binary_voltage_levels_row(v_bias[helper_shared_axis_index(v_bias, b)], swing_vpp[helper_shared_axis_index(swing_vpp, b)], mode, v_floor, v_ceil,
                       out_lo[b], out_hi[b], out_flags[b])

nrz_levels = physics_binary_voltage_levels


# junction runtime
# np.searchsorted(grid, x) - 1 for grid[0] < x < grid[-1] on a non-decreasing grid.
# That is the unique j with grid[j] < x <= grid[j + 1].
# the index is guessed from the mean spacing and confirmed by that test (or one step either side) - only if all three fail does it fall back to the binary search.
# on the uniform 10 mV junction grid this gives the same index without the ~9-step search.
# axes - G = voltage grid points.
@njit(cache=True, inline="always")
def helper_voltage_interval_index(
    x: float,  # x = V (V) - junction voltage being evaluated - type float scalar
    grid: NDArray[np.float64],  # grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
) -> (
    int  # return = j (1) - lower index of the enclosing voltage interval - type int scalar
):
    g = grid.shape[0]
    # the grid span converts a physical voltage into an initial equally spaced index estimate.
    span = grid[_as_unsigned_array_index(g - 1)] - grid[0]
    j = np.int64(0)
    # only a positive grid span supports that estimate.
    if span > 0.0:
        # scale distance from the first voltage by the inverse average grid spacing.
        u = (x - grid[0]) * ((g - 1) / span)
        # inputs below the first point keep interval zero as the starting guess.
        if u > 0.0:
            # leave room for the upper neighbor of the candidate interval.
            j = np.int64(u) if u < g - 2 else np.int64(g - 2)
    # j >= 0 here, so the unsigned casts below are safe (see _as_unsigned_array_index)
    if grid[_as_unsigned_array_index(j)] < x and x <= grid[_as_unsigned_array_index(j + 1)]:
        return j
    # a slightly compressed cell can put the true bracket one position above the estimate.
    if j + 2 < g and grid[_as_unsigned_array_index(j + 1)] < x and x <= grid[_as_unsigned_array_index(j + 2)]:
        return j + 1
    # a slightly expanded cell can put the true bracket one position below the estimate.
    if j >= 1 and grid[_as_unsigned_array_index(j - 1)] < x and x <= grid[_as_unsigned_array_index(j)]:
        return j - 1
    # binary search handles irregular grids when the nearby candidates do not bracket the voltage.
    return np.int64(np.searchsorted(grid, x) - 1)

grid_index = helper_voltage_interval_index


# Linear interpolation on an increasing grid - outside it the end value is held.
# returns (value, clipped).
# a NaN input returns (NaN, True), so it is flagged instead of indexing past the end of the grid.
# axes - G = voltage grid points.
@njit(cache=True, _nrt=False)
def helper_interpolate_voltage_column(
    x: float,  # x = V (V) - junction voltage being evaluated - type float scalar
    grid: NDArray[np.float64],  # grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
    col: NDArray[np.float64],  # col = y_g (column units) - sampled material property at each grid voltage - type float64 ndarray, shape (G,)
) -> tuple[
    float,  # return[0] = y (column units) - linear or end-held material response - type float scalar
    bool,  # return[1] = clipped (1) - out-of-grid or nonfinite input flag - type bool scalar
]:
    g = grid.shape[0]
    # NaN has no valid table interval so return a flagged nonfinite sample.
    if x != x:
        return (
            np.nan,
            True,
        )
    # hold the first tabulated value at and below the lower endpoint.
    if x <= grid[0]:
        return (
            col[0],
            x < grid[0],
        )
    # hold the last tabulated value at and above the upper endpoint.
    if x >= grid[g - 1]:
        # equality is a valid endpoint while a voltage beyond it counts as clipping.
        return (
            col[g - 1],
            x > grid[g - 1],
        )
    j = helper_voltage_interval_index(x, grid)
    gj = grid[_as_unsigned_array_index(j)]
    # relative distance between adjacent grid voltages supplies the interpolation weight.
    w = (x - gj) / (grid[_as_unsigned_array_index(j + 1)] - gj)
    cj = col[_as_unsigned_array_index(j)]
    return (
        cj + w * (col[_as_unsigned_array_index(j + 1)] - cj),
        False,
    )

_interp_lin = helper_interpolate_voltage_column


# (j, w, clipped) of `_interp_lin` at x - j = -1 outside the grid interior (end value held) and for NaN.
# axes - G = voltage grid points.
@njit(cache=True, inline="always")
def helper_voltage_interpolation_weights(
    x: float,  # x = V (V) - junction voltage being evaluated - type float scalar
    grid: NDArray[np.float64],  # grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
) -> tuple[
    int,  # return[0] = j (1) - lower interval index or minus one outside the interior - type int scalar
    float,  # return[1] = w (1) - fraction of the voltage interval - type float scalar
    bool,  # return[2] = clipped (1) - out-of-grid or nonfinite voltage flag - type bool scalar
]:
    g = grid.shape[0]
    # NaN has no interpolation fraction or usable bracket.
    if x != x:
        return (
            np.int64(-1),
            0.0,
            True,
        )
    # mark lower endpoint lookup so every column uses the same clipped voltage.
    if x <= grid[0]:
        return (
            np.int64(-1),
            0.0,
            x < grid[0],
        )
    # mark upper endpoint lookup so every column uses the same clipped voltage.
    if x >= grid[g - 1]:
        # distinguish a valid endpoint from an excursion outside the table.
        return (
            np.int64(-1),
            0.0,
            x > grid[g - 1],
        )
    j = helper_voltage_interval_index(x, grid)
    gj = grid[_as_unsigned_array_index(j)]
    # the same within-cell fraction can be applied to every junction column.
    return (
        j,
        (x - gj) / (grid[_as_unsigned_array_index(j + 1)] - gj),
        False,
    )

_interp_bracket = helper_voltage_interpolation_weights


# the value of `_interp_lin` at x from its bracket (j, w) of `_interp_bracket`.
# axes - G = voltage grid points.
@njit(cache=True, inline="always")
def helper_interpolate_bracketed_value(
    x: float,  # x = V (V) - junction voltage being evaluated - type float scalar
    j: int,  # j = j (1) - lower interpolation interval or minus one at a held endpoint - type int scalar
    w: float,  # w = w (1) - fraction of the voltage interval - type float scalar
    grid: NDArray[np.float64],  # grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
    col: NDArray[np.float64],  # col = y_g (column units) - sampled material property at each grid voltage - type float64 ndarray, shape (G,)
) -> (
    float  # return = y (column units) - property at the requested voltage - type float scalar
):
    # propagate an undefined voltage through every table column.
    if x != x:
        return np.nan
    # a negative interval index indicates endpoint hold rather than interpolation.
    if j < 0:
        # select the nearer table boundary on the side of the requested voltage.
        return col[0] if x <= grid[0] else col[grid.shape[0] - 1]
    cj = col[_as_unsigned_array_index(j)]
    # move a fraction of the way from the lower tabulated value to the upper one.
    return cj + w * (col[_as_unsigned_array_index(j + 1)] - cj)

_interp_at = helper_interpolate_bracketed_value


# exact integral of the piecewise-linear (end-held) interpolant of col between a and b.
# axes - G = voltage grid points.
@njit(cache=True)
def physics_integrated_voltage_column(
    a: float,  # a = V_a (V) - first voltage endpoint of the signed integral - type float scalar
    b: float,  # b = V_b (V) - second voltage endpoint of the signed integral - type float scalar
    grid: NDArray[np.float64],  # grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
    col: NDArray[np.float64],  # col = y_g (column units) - sampled material property at each grid voltage - type float64 ndarray, shape (G,)
) -> (
    float  # return = integral y dV (column units V) - signed area under the end-held piecewise-linear column - type float scalar
):
    sgn = 1.0
    # reversing the integration limits changes the sign of the accumulated charge.
    if b < a:
        a, b = b, a
        sgn = -1.0
    total = 0.0
    # g counts voltage knots in the interpolation grid.
    g = grid.shape[0]
    # below the grid - hold col[0]
    if a < grid[0]:
        # limit the lower extrapolation interval to the requested voltage range.
        hi = b if b < grid[0] else grid[0]
        # outside the grid the interpolated value is held constant.
        total += col[0] * (hi - a)
        a = hi
    # above the grid - hold col[-1]
    if b > grid[g - 1]:
        # start the upper endpoint hold only above the tabulated range.
        lo = a if a > grid[g - 1] else grid[g - 1]
        # extend the final tabulated value over the remaining voltage interval.
        total += col[g - 1] * (b - lo)
        b = lo
    # a positive remaining span requires integration across grid cells.
    if b > a:
        # select the first cell on the right when the lower limit equals a knot.
        # j is the index of the grid interval containing the lower integration endpoint.
        j = np.searchsorted(grid, a, side="right") - 1
        # clamp the first cell index before reading its two endpoints.
        if j < 0:
            j = 0
        x0 = a
        f0, _ = helper_interpolate_voltage_column(x0, grid, col)
        # exact integration of a linear interpolant needs one trapezoid per crossed interval.
        while x0 < b:
            # end the current trapezoid at the next knot or integration endpoint.
            x1 = grid[j + 1] if j + 1 < g else b
            # truncate the last cell to the requested upper voltage.
            if x1 > b:
                x1 = b
            f1, _ = helper_interpolate_voltage_column(x1, grid, col)
            # the trapezoid area is exact for the linearly interpolated material property.
            total += 0.5 * (f0 + f1) * (x1 - x0)
            x0 = x1
            f0 = f1
            # advance to the next grid cell after accumulating the current one.
            j += 1
    # restore the sign of the originally requested integration direction.
    return sgn * total

_integ_lin = physics_integrated_voltage_column


# Junction table lookup for one world, scaled to the ring (schema junction/1, docs/ARCHITECTURE.md 5.4).
# the table describes a junction over the full circumference, on a grid of reverse voltage (V, forward negative) - dneff (relative to 0 V), alpha_fca (1/m, absolute), c' (F/m), r_s' (ohm*m).
# with fill fraction f and ring length L (m) the ring-level quantities are dneff_ring = f * dneff(V)       (round-trip phase 2*pi/lambda * [n_eff L + f L dneff(V)])
# alpha_ring = f * alpha_fca(V)   (ring-averaged free-carrier loss, 1/m - it feeds Q_i(V) and the heat fraction eta(V) through the loss budget)
# C_j        = f * L * c'(V)      (F)
# R_s        = r_s'(V) / (f * L)  (ohm - the junction conducts in parallel along its length)
# Linear interpolation - outside the grid the end value is held and FLAG_GRID_CLIP is set.
# v, fill, length_m (Nx,) - outputs (N,).
# Optional temperature axis - in the depletion approximation every column depends on V + V_bi.
# so a drift of the built-in voltage is applied by evaluating at v + dV_bi/dT * (T_junction - T_ref).
# dV_bi/dT comes from mrm.materials.dvbi_dt_v_per_k - about -1.1 to -1.2 mV/K at 1e17..1e18 cm^-3 (compact-model notes docs/research/03_mrm_compact_models.md, section 5.1 - the design critique quotes about -2 mV/K).
# the caller adds that shift to v (and to both NRZ levels).
# axes - G = voltage grid points, N = rings or lanes.
@njit(cache=True, _nrt=False)
def physics_junction_properties_row(
    v: NDArray[np.float64],  # v = V (V) - voltage at the device - type float64 ndarray, shape (1|N,)
    grid: NDArray[np.float64],  # grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
    dneff_col: NDArray[np.float64],  # dneff_col = delta_n (1) - junction index change at each grid voltage - type float64 ndarray, shape (G,)
    alpha_col: NDArray[np.float64],  # alpha_col = alpha_FCA (1/m) - junction absorption at each grid voltage - type float64 ndarray, shape (G,)
    c_col: NDArray[np.float64],  # c_col = C_prime (F/m) - junction capacitance per active length - type float64 ndarray, shape (G,)
    rs_col: NDArray[np.float64],  # rs_col = R_prime (ohm m) - series resistance times active length - type float64 ndarray, shape (G,)
    fill: NDArray[np.float64],  # fill = f (1) - active junction share of the ring circumference - type float64 ndarray, shape (1|N,)
    length_m: NDArray[np.float64],  # length_m = L (m) - ring circumference - type float64 ndarray, shape (1|N,)
    out_dneff: NDArray[np.float64],  # out_dneff = delta_n_ring (1) - ring-averaged effective index change - type float64 ndarray, shape (N,)
    out_alpha: NDArray[np.float64],  # out_alpha = alpha_ring (1/m) - ring-averaged free-carrier absorption - type float64 ndarray, shape (N,)
    out_c_f: NDArray[np.float64],  # out_c_f = C (F) - total junction capacitance - type float64 ndarray, shape (N,)
    out_rs_ohm: NDArray[np.float64],  # out_rs_ohm = R_s (ohm) - total junction series resistance - type float64 ndarray, shape (N,)
    out_flags: NDArray[np.int8],  # out_flags = flags (1) - per-ring hardware limit or clipping bits - type int8 ndarray, shape (N,)
) -> (
    None  # return = None - write index, absorption, capacitance, resistance and clipping flags - type None
):
    # each ring samples the same voltage grid at its own reverse bias.
    for n in range(out_dneff.shape[0]):
        voltage_v = v[helper_shared_axis_index(v, n)]
        fill_fraction = fill[helper_shared_axis_index(fill, n)]
        ring_length_m = length_m[helper_shared_axis_index(length_m, n)]
        # one bracket for the four columns - the same values as four _interp_lin calls
        grid_left, grid_weight, clipped = helper_voltage_interpolation_weights(voltage_v, grid)
        index_change = helper_interpolate_bracketed_value(voltage_v, grid_left, grid_weight, grid, dneff_col)
        loss_per_m = helper_interpolate_bracketed_value(voltage_v, grid_left, grid_weight, grid, alpha_col)
        capacitance_per_m = helper_interpolate_bracketed_value(voltage_v, grid_left, grid_weight, grid, c_col)
        series_resistance_ohm_m = helper_interpolate_bracketed_value(voltage_v, grid_left, grid_weight, grid, rs_col)
        # weight the junction index change by the active fraction of the ring circumference.
        out_dneff[n] = fill_fraction * index_change
        # scale the junction material loss by the fraction of the ring containing the junction.
        out_alpha[n] = fill_fraction * loss_per_m
        # total capacitance equals capacitance per metre times the active junction length.
        out_c_f[n] = fill_fraction * ring_length_m * capacitance_per_m
        junction_length_m = fill_fraction * ring_length_m                       # junction length on the ring, m
        # resistance times length converts to total series resistance by division by active length.
        out_rs_ohm[n] = series_resistance_ohm_m / junction_length_m if junction_length_m > 0.0 else np.inf
        if clipped:
            # retain a flag when an endpoint hold replaced the requested bias.
            out_flags[n] = out_flags[n] | FLAG_GRID_CLIP

junction_eval_row = physics_junction_properties_row


# Batched junction_eval_row.
# Table columns (Bt, G) with Bt in {1, B} (one table per cross-section world) - v, fill, length_m (Bx, Nx) - outputs (B, N).
# axes - B = simulated worlds, G = voltage grid points, N = rings or lanes.
@njit(cache=True)
def physics_junction_properties(
    v: NDArray[np.float64],  # v = V (V) - voltage at the device - type float64 ndarray, shape (1|B,1|N)
    grid: NDArray[np.float64],  # grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
    dneff_tab: NDArray[np.float64],  # dneff_tab = delta_n (1) - world-specific junction index change on the grid - type float64 ndarray, shape (1|B,G)
    alpha_tab: NDArray[np.float64],  # alpha_tab = alpha_FCA (1/m) - world-specific junction absorption on the grid - type float64 ndarray, shape (1|B,G)
    c_tab: NDArray[np.float64],  # c_tab = C_prime (F/m) - world-specific capacitance per active length - type float64 ndarray, shape (1|B,G)
    rs_tab: NDArray[np.float64],  # rs_tab = R_prime (ohm m) - world-specific series resistance times active length - type float64 ndarray, shape (1|B,G)
    fill: NDArray[np.float64],  # fill = f (1) - active junction share of the ring circumference - type float64 ndarray, shape (1|B,1|N)
    length_m: NDArray[np.float64],  # length_m = L (m) - ring circumference - type float64 ndarray, shape (1|B,1|N)
    out_dneff: NDArray[np.float64],  # out_dneff = delta_n_ring (1) - ring-averaged effective index change - type float64 ndarray, shape (B,N)
    out_alpha: NDArray[np.float64],  # out_alpha = alpha_ring (1/m) - ring-averaged free-carrier absorption - type float64 ndarray, shape (B,N)
    out_c_f: NDArray[np.float64],  # out_c_f = C (F) - total junction capacitance - type float64 ndarray, shape (B,N)
    out_rs_ohm: NDArray[np.float64],  # out_rs_ohm = R_s (ohm) - total junction series resistance - type float64 ndarray, shape (B,N)
    out_flags: NDArray[np.int8],  # out_flags = flags (1) - per-ring hardware limit or clipping bits - type int8 ndarray, shape (B,N)
) -> (
    None  # return = None - write junction response columns and flags for all devices - type None
):
    # select shared or device-specific material tables before evaluating the rings.
    for b in range(out_dneff.shape[0]):
        physics_junction_properties_row(v[helper_shared_axis_index(v, b)], grid, dneff_tab[helper_shared_axis_index(dneff_tab, b)], alpha_tab[helper_shared_axis_index(alpha_tab, b)],
                          c_tab[helper_shared_axis_index(c_tab, b)], rs_tab[helper_shared_axis_index(rs_tab, b)], fill[helper_shared_axis_index(fill, b)],
                          length_m[helper_shared_axis_index(length_m, b)],
                          out_dneff[b], out_alpha[b], out_c_f[b], out_rs_ohm[b], out_flags[b])

junction_eval = physics_junction_properties


# write the charge-equivalent capacitance across each ring's data swing in F.
# C_eff = fill*length_m*integral(c_per_length(V), V_lo, V_hi)/(V_hi - V_lo).
# this equals Delta Q/Vpp.
# averaged over both transition directions, resistor loss per transition is 0.5*Vpp*Delta Q.
# using C_eff therefore preserves the charging energy for a large nonlinear swing.
# for a vanishing swing, use the local capacitance.
# table values are F/m and length_m is in m.
# axes - G = voltage grid points, N = rings or lanes.
@njit(cache=True)
def physics_effective_swing_capacitance_row(
    v_lo: NDArray[np.float64],  # v_lo = V_0 (V) - low reverse-bias data voltage - type float64 ndarray, shape (1|N,)
    v_hi: NDArray[np.float64],  # v_hi = V_1 (V) - high reverse-bias data voltage - type float64 ndarray, shape (1|N,)
    grid: NDArray[np.float64],  # grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
    c_col: NDArray[np.float64],  # c_col = C_prime (F/m) - junction capacitance per active length - type float64 ndarray, shape (G,)
    fill: NDArray[np.float64],  # fill = f (1) - active junction share of the ring circumference - type float64 ndarray, shape (1|N,)
    length_m: NDArray[np.float64],  # length_m = L (m) - ring circumference - type float64 ndarray, shape (1|N,)
    out_c_eff: NDArray[np.float64],  # out_c_eff = C_eff (F) - junction capacitance averaged over the data swing - type float64 ndarray, shape (N,)
) -> (
    None  # return = None - write effective junction capacitance for each swing - type None
):
    # one effective capacitance represents each ring’s full electrical data swing.
    for n in range(out_c_eff.shape[0]):
        lo = v_lo[helper_shared_axis_index(v_lo, n)]
        hi = v_hi[helper_shared_axis_index(v_hi, n)]
        # fill fraction times circumference is the active junction length.
        fl = fill[helper_shared_axis_index(fill, n)] * length_m[helper_shared_axis_index(length_m, n)]
        # use a voltage-averaged capacitance when the level separation exceeds the tolerance.
        if abs(hi - lo) > 1e-9:
            # average charge per volt over a finite swing to obtain effective capacitance.
            out_c_eff[n] = fl * physics_integrated_voltage_column(lo, hi, grid, c_col) / (hi - lo)
        else:
            # the vanishing-swing limit is the local capacitance density at the midpoint.
            cp, _ = helper_interpolate_voltage_column(0.5 * (lo + hi), grid, c_col)
            # multiply capacitance per metre by active junction length to get farads.
            out_c_eff[n] = fl * cp

junction_swing_capacitance_row = physics_effective_swing_capacitance_row


# Batched junction_swing_capacitance_row - c_tab (Bt, G) - other inputs (Bx, Nx) - output (B, N).
# axes - B = simulated worlds, G = voltage grid points, N = rings or lanes.
@njit(cache=True)
def physics_effective_swing_capacitance(
    v_lo: NDArray[np.float64],  # v_lo = V_0 (V) - low reverse-bias data voltage - type float64 ndarray, shape (1|B,1|N)
    v_hi: NDArray[np.float64],  # v_hi = V_1 (V) - high reverse-bias data voltage - type float64 ndarray, shape (1|B,1|N)
    grid: NDArray[np.float64],  # grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,)
    c_tab: NDArray[np.float64],  # c_tab = C_prime (F/m) - world-specific capacitance per active length - type float64 ndarray, shape (1|B,G)
    fill: NDArray[np.float64],  # fill = f (1) - active junction share of the ring circumference - type float64 ndarray, shape (1|B,1|N)
    length_m: NDArray[np.float64],  # length_m = L (m) - ring circumference - type float64 ndarray, shape (1|B,1|N)
    out_c_eff: NDArray[np.float64],  # out_c_eff = C_eff (F) - junction capacitance averaged over the data swing - type float64 ndarray, shape (B,N)
) -> (
    None  # return = None - write effective junction capacitance across devices - type None
):
    # process the appropriate capacitance table for each realized device.
    for b in range(out_c_eff.shape[0]):
        physics_effective_swing_capacitance_row(v_lo[helper_shared_axis_index(v_lo, b)], v_hi[helper_shared_axis_index(v_hi, b)], grid, c_tab[helper_shared_axis_index(c_tab, b)],
                                       fill[helper_shared_axis_index(fill, b)], length_m[helper_shared_axis_index(length_m, b)], out_c_eff[b])

junction_swing_capacitance = physics_effective_swing_capacitance


# data-activity heat
# write junction and driver heat in W for one world.
# junction heat is 0.5*C_eff*Vpp^2*bitrate*transition_density times R_s/(R_s + R_drv).
# C_eff comes from junction_swing_capacitance_row.
# use the actual clamped data swing in V.
# driver heat is p_static_w + e_tr_j*bitrate*transition_density.
# enable multiplies both outputs.
# a squelched driver can stay enabled with zero data swing and still dissipate static power.
# add_load_share also puts the R_drv share of charging loss in the driver output.
# leave it off when e_tr_j already includes that load, to avoid counting it twice.
# random NRZ has transition_density 0.5.
# inputs have one entry per ring or one shared entry.
# C_eff uses F, resistances ohm, e_tr_j J, p_static_w W, and bitrate_hz bits/s.
# outputs have N entries.
# source - compact-model notes, section 'heat sources in the ring'.
# axes - N = rings or lanes.
@njit(cache=True, _nrt=False)
def physics_switching_heat_row(
    c_eff: NDArray[np.float64],  # c_eff = C_eff (F) - junction capacitance averaged over the data swing - type float64 ndarray, shape (1|N,)
    swing_vpp: NDArray[np.float64],  # swing_vpp = V_pp (V) - peak-to-peak data swing - type float64 ndarray, shape (1|N,)
    bitrate_hz: float,  # bitrate_hz = R_b (1/s) - data bit rate - type float scalar
    transition_density: NDArray[np.float64],  # transition_density = p_tr (1) - transition probability per bit - type float64 ndarray, shape (1|N,)
    enable: NDArray[np.float64],  # enable = a (1) - data activity multiplier - type float64 ndarray, shape (1|N,)
    r_s: NDArray[np.float64],  # r_s = R_s (ohm) - total junction series resistance - type float64 ndarray, shape (1|N,)
    r_drv: NDArray[np.float64],  # r_drv = R_drv (ohm) - series driver resistance - type float64 ndarray, shape (1|N,)
    p_static_w: NDArray[np.float64],  # p_static_w = P_static (W) - driver static power - type float64 ndarray, shape (1|N,)
    e_tr_j: NDArray[np.float64],  # e_tr_j = E_tr (J) - driver energy per data transition - type float64 ndarray, shape (1|N,)
    add_load_share: int,  # add_load_share = include_driver_share (1) - include the driver fraction of switched-load heat - type int scalar
    out_pj: NDArray[np.float64],  # out_pj = P_J (W) - junction heat from data transitions - type float64 ndarray, shape (N,)
    out_pd: NDArray[np.float64],  # out_pd = P_drv (W) - driver heat - type float64 ndarray, shape (N,)
) -> (
    None  # return = None - write junction and driver heat for one device - type None
):
    # each enabled ring contributes separate driver and junction heat.
    for n in range(out_pj.shape[0]):
        driver_enabled = enable[helper_shared_axis_index(enable, n)]
        data_swing_v = swing_vpp[helper_shared_axis_index(swing_vpp, n)]
        transitions_per_bit = transition_density[helper_shared_axis_index(transition_density, n)]
        junction_resistance_ohm = r_s[helper_shared_axis_index(r_s, n)]
        driver_resistance_ohm = r_drv[helper_shared_axis_index(r_drv, n)]
        # energy per switching event times events per second gives average charging power.
        charging_power_w = 0.5 * c_eff[helper_shared_axis_index(c_eff, n)] * data_swing_v * data_swing_v * bitrate_hz * transitions_per_bit
        # resistors in series dissipate the same current squared times their respective resistances.
        junction_heat_share = (
            junction_resistance_ohm / (junction_resistance_ohm + driver_resistance_ohm)
            if (junction_resistance_ohm + driver_resistance_ohm) > 0.0 else 1.0
        )
        # the junction receives the entire resistive share in the infinite-resistance limit.
        if math.isinf(junction_resistance_ohm):
            junction_heat_share = 1.0
        # disabled data paths deposit no transition heat.
        out_pj[n] = driver_enabled * charging_power_w * junction_heat_share
        # add static driver dissipation to energy per transition times transitions per second.
        driver_power_w = p_static_w[helper_shared_axis_index(p_static_w, n)] + e_tr_j[helper_shared_axis_index(e_tr_j, n)] * bitrate_hz * transitions_per_bit
        # optionally assign the remaining load-charging loss to the driver.
        if add_load_share != 0:
            # the driver dissipates the resistance-weighted complement of the junction share.
            driver_power_w += charging_power_w * (1.0 - junction_heat_share)
        # apply the activity enable to the driver’s static and switching heat.
        out_pd[n] = driver_enabled * driver_power_w

data_activity_heat_row = physics_switching_heat_row


# Batched data_activity_heat_row - inputs (Bx, Nx), outputs (B, N).
# axes - B = simulated worlds, N = rings or lanes.
@njit(cache=True)
def physics_switching_heat(
    c_eff: NDArray[np.float64],  # c_eff = C_eff (F) - junction capacitance averaged over the data swing - type float64 ndarray, shape (1|B,1|N)
    swing_vpp: NDArray[np.float64],  # swing_vpp = V_pp (V) - peak-to-peak data swing - type float64 ndarray, shape (1|B,1|N)
    bitrate_hz: float,  # bitrate_hz = R_b (1/s) - data bit rate - type float scalar
    transition_density: NDArray[np.float64],  # transition_density = p_tr (1) - transition probability per bit - type float64 ndarray, shape (1|B,1|N)
    enable: NDArray[np.float64],  # enable = a (1) - data activity multiplier - type float64 ndarray, shape (1|B,1|N)
    r_s: NDArray[np.float64],  # r_s = R_s (ohm) - total junction series resistance - type float64 ndarray, shape (1|B,1|N)
    r_drv: NDArray[np.float64],  # r_drv = R_drv (ohm) - series driver resistance - type float64 ndarray, shape (1|B,1|N)
    p_static_w: NDArray[np.float64],  # p_static_w = P_static (W) - driver static power - type float64 ndarray, shape (1|B,1|N)
    e_tr_j: NDArray[np.float64],  # e_tr_j = E_tr (J) - driver energy per data transition - type float64 ndarray, shape (1|B,1|N)
    add_load_share: bool,  # add_load_share = include_driver_share (1) - include the driver fraction of switched-load heat - type bool scalar
    out_pj: NDArray[np.float64],  # out_pj = P_J (W) - junction heat from data transitions - type float64 ndarray, shape (B,N)
    out_pd: NDArray[np.float64],  # out_pd = P_drv (W) - driver heat - type float64 ndarray, shape (B,N)
) -> (
    None  # return = None - write junction and driver heat for all devices - type None
):
    # evaluate each world using its realized resistances and traffic.
    for b in range(out_pj.shape[0]):
        physics_switching_heat_row(c_eff[helper_shared_axis_index(c_eff, b)], swing_vpp[helper_shared_axis_index(swing_vpp, b)], bitrate_hz,
                               transition_density[helper_shared_axis_index(transition_density, b)], enable[helper_shared_axis_index(enable, b)],
                               r_s[helper_shared_axis_index(r_s, b)], r_drv[helper_shared_axis_index(r_drv, b)], p_static_w[helper_shared_axis_index(p_static_w, b)],
                               e_tr_j[helper_shared_axis_index(e_tr_j, b)], add_load_share, out_pj[b], out_pd[b])

data_activity_heat = physics_switching_heat


# Python API
# return a contiguous float64 parameter array that broadcasts to (B, N).
# a scalar becomes (1, 1).
# a 1-D array with N entries is per ring.
# a vector of length B supplies one value per world if its length differs from N.
# when B == N, pass a 2-D array to specify a world axis.
# name labels errors.
# axes - B = simulated worlds, N = rings or lanes.
def packing_ring_parameters(
    x: ArrayLike,  # x = x (parameter units) - values to arrange for the hardware kernel - type array-like, broadcast to (B,N)
    B: int,  # B = B (1) - number of independent simulated devices - type int scalar
    N: int,  # N = N (1) - rings per device - type int scalar
    name: str,  # name = name (1) - parameter name used in diagnostics - type str scalar
) -> (
    NDArray[np.float64]  # return = x (parameter units) - contiguous parameters with singleton axes retained when shared - type float64 ndarray, shape (1|B,1|N)
):
    parameter_array = np.asarray(x, dtype=np.float64)
    # a scalar represents one shared device and ring entry.
    if parameter_array.ndim == 0:
        parameter_array = parameter_array.reshape(1, 1)
    elif parameter_array.ndim == 1:
        # a ring-length vector broadcasts across devices while a world vector broadcasts across rings.
        parameter_array = (
            parameter_array.reshape(1, -1) if parameter_array.shape[0] == N else parameter_array.reshape(-1, 1)
        )
    # incompatible axes cannot select the intended device and ring.
    if parameter_array.ndim != 2 or parameter_array.shape[0] not in (1, B) or parameter_array.shape[1] not in (1, N):
        raise ValueError(f"{name}: shape {np.shape(x)} does not broadcast to (B={B}, N={N})")
    return np.ascontiguousarray(parameter_array)

_param_bn = packing_ring_parameters


# return a contiguous per-world parameter array with shape (1,) or (B,).
# axes - B = simulated worlds, N = rings or lanes.
def packing_world_parameters(
    x: ArrayLike,  # x = x (parameter units) - values to arrange for the hardware kernel - type array-like, broadcast to (B,N)
    B: int,  # B = B (1) - number of independent simulated devices - type int scalar
    name: str,  # name = name (1) - parameter name used in diagnostics - type str scalar
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested numerical storage type - type DTypeLike
) -> (
    np.ndarray  # return = x (parameter units) - contiguous shared or per-world parameters in the requested dtype - type numeric ndarray, shape (1|B,)
):
    parameter_array = np.atleast_1d(np.asarray(x, dtype=dtype))
    # every device must have a value or use the one shared setting.
    if parameter_array.ndim != 1 or parameter_array.shape[0] not in (1, B):
        raise ValueError(f"{name}: shape {np.shape(x)} is not scalar or (B={B},)")
    return np.ascontiguousarray(parameter_array)

_param_b = packing_world_parameters


# convert hardware latencies or periods in s to whole simulation ticks.
# use the shared seconds_to_ticks tolerance.
# reject negative, non-finite, or fractional tick counts.
# name identifies the configuration key in TimingError, which is a ValueError.
# axes - B = simulated worlds.
def helper_whole_delay_ticks(
    seconds: ArrayLike,  # seconds = d (s) - hardware delay or queue allocation horizon - type array-like, broadcast to (B,)
    dt_s: float,  # dt_s = dt (s) - duration of one plant tick - type float scalar
    name: str,  # name = name (1) - parameter name used in diagnostics - type str scalar
) -> (
    NDArray[np.int64]  # return = d (ticks) - whole tick delays preserving the promoted input shape - type int64 ndarray, shape (...)
):
    latencies_s = np.atleast_1d(np.asarray(seconds, dtype=np.float64))
    return np.array([seconds_to_ticks(float(x), dt_s, name) for x in latencies_s.reshape(-1)],
        dtype=np.int64).reshape(latencies_s.shape)

_whole_ticks = helper_whole_delay_ticks


# Period of an update rate (Hz) in whole ticks (>= 1), by mrm.core.timing.rate_to_period_ticks - inf -> 1.
def helper_update_period_ticks(
    rate_hz: float,  # rate_hz = f_update (Hz) - maximum converter update rate - type float scalar
    dt_s: float,  # dt_s = dt (s) - duration of one plant tick - type float scalar
    name: str,  # name = name (1) - parameter name used in diagnostics - type str scalar
) -> (
    int  # return = n_update (ticks) - minimum interval between register writes - type int scalar
):
    f = float(rate_hz)
    # an unlimited update rate permits one new register value per tick.
    if math.isinf(f) and f > 0:
        return 1
    return rate_to_period_ticks(f, dt_s, name)

_update_period_ticks = helper_update_period_ticks


# each world's driver law needs a finite, positive full scale for every ring (0 * inf would give NaN power).
# axes - B = simulated worlds, N = rings or lanes.
def validation_driver_full_scales(
    law_codes: NDArray[np.int64],  # law_codes = law (1) - drive law for each device - type int64 ndarray, shape (B,)
    B: int,  # B = B (1) - number of independent simulated devices - type int scalar
    N: int,  # N = N (1) - rings per device - type int scalar
    v_fs: NDArray[np.float64],  # v_fs = V_FS (V) - full-scale drive voltage - type float64 ndarray, shape (B,N)
    i_fs: NDArray[np.float64],  # i_fs = I_FS (A) - full-scale drive current - type float64 ndarray, shape (B,N)
    p_fs: NDArray[np.float64],  # p_fs = P_FS (W) - full-scale regulated power - type float64 ndarray, shape (B,N)
) -> (
    None  # return = None - raise on a missing or nonphysical scale for the selected drive law - type None
):
    need = {LAW_VOLTAGE: ("v_full_scale_v", v_fs), LAW_DAC_PWM: ("v_full_scale_v", v_fs),
            LAW_CURRENT: ("i_full_scale_a", i_fs), LAW_POWER: ("p_full_scale_w", p_fs)}
    # each device must have a positive calibrated full scale for its selected drive law.
    for b in range(B):
        # voltage, current and power laws require different physical full-scale quantities.
        lc = int(law_codes[min(b, law_codes.shape[0] - 1)])
        name, arr = need[lc]
        row = arr[min(b, arr.shape[0] - 1)]
        # division by a missing or nonpositive active scale cannot yield a physical drive.
        if not np.all(np.isfinite(row) & (row > 0)):
            law_name = {v: k for k, v in DRIVER_LAWS.items()}[lc]
            # an invalid active scale prevents conversion from normalized code to physical output.
            raise ValueError(f"driver law {law_name!r} of world {b} needs a finite, positive {name} (got {row})")

_check_full_scales = validation_driver_full_scales


# return contiguous DAC bit-weight errors in LSB with shape (1|B, 1|N, >= n_bits).
# None supplies zeros for an ideal DAC.
# leading singleton axes allow shared errors.
# axes - B = simulated worlds, K = DAC bit weights, N = rings or lanes.
def packing_dac_bit_errors(
    bit_err_lsb: ArrayLike,  # bit_err_lsb = epsilon_j (LSB) - DAC mismatch by bit with optional device and ring axes - type array-like, broadcast to (B,N,K)
    B: int,  # B = B (1) - number of independent simulated devices - type int scalar
    N: int,  # N = N (1) - rings per device - type int scalar
    n_bits: int,  # n_bits = n_bit (bits) - converter resolution - type int scalar
    name: str,  # name = name (1) - parameter name used in diagnostics - type str scalar
) -> (
    NDArray[np.float64]  # return = epsilon_j (LSB) - bit-weight errors with shared or independent world and ring axes - type float64 ndarray, shape (B,N,K)
):
    # an omitted mismatch model gives ideal binary weights.
    if bit_err_lsb is None:
        return np.zeros((1, 1, max(n_bits, 1)))
    a = np.asarray(bit_err_lsb, dtype=np.float64)
    # prepend singleton axes to share a bit error vector across devices and rings.
    while a.ndim < 3:
        a = a[None]
    # each active bit needs a weight and each leading axis must match or broadcast.
    if a.shape[0] not in (1, B) or a.shape[1] not in (1, N) or a.shape[2] < n_bits:
        raise ValueError(f"{name}: shape {a.shape} must be (1|B, 1|N, >= {n_bits})")
    return np.ascontiguousarray(a)

_bit_err_param = packing_dac_bit_errors


# Parameters of the heater actuator path for B worlds and N rings, SI, already realized (no sampling here).
# every array broadcasts over (B, N) as described in heater_bank_step.
# build with `HeaterDriverParams.build`.
# bits - DAC code width (16 - the G26 codes exceed 2^15, inferred, docs/research/01_lightmatter_public.md section 2.4).
# pwm_bits - PWM part of the code for dac_pwm (8, PAT-2).
# bit_err_lsb - for dac_pwm the first bits - pwm_bits entries belong to the coarse 8-bit DAC (the PWM itself is clock-exact).
# patent US11409045 gives a 2.56 us PWM period with 1/256 timing steps and N/N+1 dithering.
# the model assumes a voltage DAC inside the PWM.
# the patent does not identify that driver law.
# slew_u_per_s is the slew in normalized drive per second (slew_codes_per_s / code_max) - for dac_pwm it acts on the period-average power fraction u, not on the code.
@dataclass
class HeaterDriverParams:

    dt_s: float                 # plant tick, s
    law: np.ndarray             # (B,) int64 driver law per world (LAW_*)
    bits: int                   # DAC code width
    pwm_bits: int               # PWM part of the code (dac_pwm only)
    pwm_ripple: int             # 1 - add the exact PWM ripple per tick (dac_pwm only)
    dt_clk: int                 # PWM clocks per plant tick (1 when the ripple is off)
    code_lo: int                # register clamp range, codes
    code_hi: int
    bit_err_lsb: np.ndarray     # (Bx, Nx, K) bit-weight errors of the DAC that the law uses, LSB of that DAC
    inl_bow_lsb: np.ndarray     # (Bx, Nx) smooth INL bow, LSB
    latency_ticks: np.ndarray   # (B,) int64 DAC latency (and the thermal transport delay), ticks
    fifo_depth: int             # latency FIFO slots (>= largest latency + 1)
    min_update_ticks: int       # ticks between register writes (maximum update rate)
    slew_u_per_s: np.ndarray    # slew limit, normalized drive per s (inf = none)
    settle_tau_s: np.ndarray    # settle time constant, s (0 = none)
    r_cold_ohm: np.ndarray      # heater resistance at tcr_ref_k, ohm
    tcr_per_k: np.ndarray       # heater TCR alpha, 1/K
    tcr_ref_k: np.ndarray       # temperature at which R = r_cold_ohm, K
    v_full_scale_v: np.ndarray  # full-scale voltage (voltage, dac_pwm), V
    i_full_scale_a: np.ndarray  # full-scale current (current), A
    p_full_scale_w: np.ndarray  # full-scale power (power), W
    compliance_v: np.ndarray    # driver compliance voltage, V (inf = none)
    supply_power_max_w: np.ndarray    # (B,) array heater supply power limit, W (inf = none)
    supply_current_max_a: np.ndarray  # (B,) array heater supply current limit, A (inf = none)
    B: int = 1
    N: int = 1

    # Full-scale code 2^bits - 1 (normalization of u) - the register clamp range is [code_lo, code_hi].
    @property
    def helper_full_scale_code(
        self: HeaterDriverParams,  # self = device (mixed units) - current heater drive configuration - type HeaterDriverParams
    ) -> (
        int  # return = c_FS (codes) - largest representable unsigned code - type int scalar
    ):
        # the all-ones word gives the greatest representable DAC code.
        return (1 << self.bits) - 1

    code_full_scale = helper_full_scale_code

    # build from SI values (scalars or arrays broadcastable to (B, N) - law/latency per world (B,)).
    # law - name or code, or a sequence of them per world.
    # code_min/code_max - register clamp range (default the full 0 .. 2^bits - 1).
    # Actuator limits come from the hardware, so the default is never the measured REF.heaterDacCodeRange.
    # slew_codes_per_s - inf = unlimited (the default for the same reason - never REF.heaterDacSlewCodesPerMs).
    # latency_s - DAC latency (whole ticks).
    # max_latency_s sizes the FIFO (defaults to the largest latency).
    # dac_max_update_hz - register update rate limit (inf = every tick).
    # Full scales that the chosen law does not use may stay inf - the law's own full scale must be finite (checked).
    # tcr_ref_k - temperature at which R = r_cold_ohm (default 298.15 K = 25 C, assumed - the G25 wafer maps of CAL-3, the heater P_FSR / V_FSR calibration target, are at 25 C - the preset key ring.heater.r_ref_temp_c overrides it).
    # axes - B = simulated worlds, K = DAC bit weights, N = rings or lanes.
    @classmethod
    def assembly_driver_parameters(
        cls: type[HeaterDriverParams],  # cls = record (1) - hardware configuration record type - type type[HeaterDriverParams]
        B: int,  # B = B (1) - number of independent simulated devices - type int scalar
        N: int,  # N = N (1) - rings per device - type int scalar
        dt_s: float,  # dt_s = dt (s) - duration of one plant tick - type float scalar
        *,
        law: str | int | ArrayLike = "voltage",  # law = law (1) - voltage, current, power or PWM drive law - type string, integer or array-like, broadcast to (B,)
        bits: int = 16,  # bits = n_bit (bits) - converter resolution - type int scalar
        pwm_bits: int = PAT2_PWM_BITS,  # pwm_bits = n_PWM (bits) - low code bits assigned to PWM timing - type int scalar
        pwm_period_s: float = PAT2_PWM_PERIOD_S,  # pwm_period_s = T_PWM (s) - duration of one modulation period - type float scalar
        pwm_ripple: bool = False,  # pwm_ripple = enable_PWM (1) - include within-period PWM variation - type bool scalar
        r_cold_ohm: ArrayLike,  # r_cold_ohm = R_0 (ohm) - heater resistance at reference temperature - type array-like, broadcast to (B,N)
        tcr_per_k: ArrayLike,  # tcr_per_k = alpha_R (1/K) - heater resistance temperature coefficient - type array-like, broadcast to (B,N)
        tcr_ref_k: ArrayLike = 298.15,  # tcr_ref_k = T_0 (K) - reference temperature for resistance - type array-like, broadcast to (B,N)
        v_full_scale_v: ArrayLike = np.inf,  # v_full_scale_v = V_FS (V) - full-scale drive voltage - type array-like, broadcast to (B,N)
        i_full_scale_a: ArrayLike = np.inf,  # i_full_scale_a = I_FS (A) - full-scale drive current - type array-like, broadcast to (B,N)
        p_full_scale_w: ArrayLike = np.inf,  # p_full_scale_w = P_FS (W) - full-scale regulated power - type array-like, broadcast to (B,N)
        compliance_v: ArrayLike = np.inf,  # compliance_v = V_comp (V) - maximum driver compliance voltage - type array-like, broadcast to (B,N)
        code_min: int = 0,  # code_min = c_min (codes) - lower allowed command code - type int scalar
        code_max: int | None = None,  # code_max = c_max (codes) - upper allowed command code - type int scalar or None
        latency_s: ArrayLike = 0.0,  # latency_s = d (s) - hardware delay or queue allocation horizon - type array-like, broadcast to (B,)
        max_latency_s: ArrayLike | None = None,  # max_latency_s = d (s) - hardware delay or queue allocation horizon - type array-like, broadcast to (B,) or None
        dac_max_update_hz: float = np.inf,  # dac_max_update_hz = f_update (Hz) - maximum converter update rate - type float scalar
        slew_codes_per_s: ArrayLike = np.inf,  # slew_codes_per_s = dc/dt (codes/s) - maximum DAC slew in code units - type array-like, broadcast to (B,N)
        settle_tau_s: ArrayLike = 0.0,  # settle_tau_s = tau (s) - first-order analog settling time - type array-like, broadcast to (B,N)
        bit_err_lsb: ArrayLike | None = None,  # bit_err_lsb = epsilon_j (LSB) - DAC mismatch by bit with optional device and ring axes - type array-like, broadcast to (B,N,K) or None
        inl_bow_lsb: ArrayLike = 0.0,  # inl_bow_lsb = b_INL (LSB) - midscale endpoint-normalized transfer bow - type array-like, broadcast to (B,N)
        supply_power_max_w: float = np.inf,  # supply_power_max_w = P_max (W) - shared supply power limit - type float scalar
        supply_current_max_a: float = np.inf,  # supply_current_max_a = I_max (A) - shared supply current limit - type float scalar
    ) -> (
        HeaterDriverParams  # return = config (mixed units) - resolved converter transfers, hardware bounds and timing - type HeaterDriverParams
    ):
        laws = np.atleast_1d(np.asarray(law, dtype=object))
        # normalize named laws and numeric selectors into one compiled representation.
        law_codes = np.array([DRIVER_LAWS[x] if isinstance(x, str) else int(x) for x in laws], dtype=np.int64)
        law_codes = packing_world_parameters(law_codes, B, "law", np.int64)
        # reject selectors outside the available physical drive laws.
        if np.any((law_codes < 0) | (law_codes > 3)):
            raise ValueError("law must be one of voltage, current, power, dac_pwm")
        # keep the code width within the supported integer arithmetic.
        if not 1 <= bits <= 30:
            raise ValueError("bits must be in 1..30")
        # PWM requires at least one analog bit and one duty-cycle bit.
        if np.any(law_codes == LAW_DAC_PWM) and not 1 <= pwm_bits < bits:
            raise ValueError("dac_pwm needs 1 <= pwm_bits < bits")
        # a non-PWM update uses the tick itself as the base clock.
        dt_clk = 1
        # resolved PWM ripple needs a known integer count of clocks inside each simulation tick.
        if pwm_ripple and np.any(law_codes == LAW_DAC_PWM):
            # divide one PWM period by its available duty-cycle steps to obtain the clock interval.
            clk = pwm_period_s / (1 << pwm_bits)
            dt_clk = int(round(dt_s / clk))
            # reject timing configurations in which a tick cuts through a clock cycle.
            if dt_clk < 1 or abs(dt_clk * clk - dt_s) > 1e-6 * clk:
                raise ValueError(f"pwm_ripple needs dt ({dt_s} s) to be a whole number of PWM clocks ({clk} s)")
        lat = packing_world_parameters(helper_whole_delay_ticks(latency_s, dt_s, "ring.heater.latency_s"), B, "latency_s", np.int64)
        # retain every in-flight code plus the current write slot.
        depth = int(lat.max()) + 1
        # reserve any extra depth requested for future latency changes.
        if max_latency_s is not None:
            # convert the reserved physical delay to a queue depth in ticks.
            depth = max(depth, int(helper_whole_delay_ticks(max_latency_s, dt_s, "max_latency_s").max()) + 1)
        min_upd = helper_update_period_ticks(dac_max_update_hz, dt_s, "ring.heater.dac_max_update_hz")
        # only the coarse bits act as DAC bits when every driver uses PWM.
        n_dac = bits - pwm_bits if np.all(law_codes == LAW_DAC_PWM) else bits
        full = (1 << bits) - 1
        # default to the full binary upper rail unless hardware imposes a smaller range.
        hi = full if code_max is None else int(code_max)
        # code limits must lie in increasing order within the representable range.
        if not 0 <= int(code_min) <= hi <= full:
            raise ValueError(f"need 0 <= code_min <= code_max <= {full}")
        v_fs = packing_ring_parameters(v_full_scale_v, B, N, "v_full_scale_v")
        i_fs = packing_ring_parameters(i_full_scale_a, B, N, "i_full_scale_a")
        # keep a separate power scale for devices using power regulation.
        p_fs = packing_ring_parameters(p_full_scale_w, B, N, "p_full_scale_w")
        validation_driver_full_scales(law_codes, B, N, v_fs, i_fs, p_fs)
        r0 = packing_ring_parameters(r_cold_ohm, B, N, "r_cold_ohm")
        # divide code slew by the full-scale code to get normalized drive slew per second.
        slew = packing_ring_parameters(np.asarray(slew_codes_per_s, dtype=np.float64) / full, B, N, "slew_codes_per_s")
        settle = packing_ring_parameters(settle_tau_s, B, N, "settle_tau_s")
        comp = packing_ring_parameters(compliance_v, B, N, "compliance_v")
        # positive resistance, slew and compliance keep the analog drive physically defined.
        if not (np.all(r0 > 0) and np.all(slew > 0) and np.all(settle >= 0) and np.all(comp > 0)):
            raise ValueError("need r_cold_ohm > 0, slew_codes_per_s > 0, settle_tau_s >= 0, compliance_v > 0")
        # resolved clock ripple assumes no additional analog settling filter.
        if pwm_ripple and np.any(law_codes == LAW_DAC_PWM) and np.any(settle > 0):
            warnings.warn("pwm_ripple with settle_tau_s > 0: the PWM ripple term is added after the settle filter, "
                          "so it is not attenuated by it (the ripple is overestimated)", stacklevel=2)
        return cls(
            dt_s=float(dt_s), law=law_codes, bits=int(bits), pwm_bits=int(pwm_bits), pwm_ripple=int(bool(pwm_ripple)),
            dt_clk=dt_clk, code_lo=int(code_min), code_hi=hi,
            bit_err_lsb=packing_dac_bit_errors(bit_err_lsb, B, N, n_dac, "bit_err_lsb"),
            inl_bow_lsb=packing_ring_parameters(inl_bow_lsb, B, N, "inl_bow_lsb"), latency_ticks=lat, fifo_depth=depth,
            min_update_ticks=max(min_upd, 1), slew_u_per_s=slew, settle_tau_s=settle, r_cold_ohm=r0,
            tcr_per_k=packing_ring_parameters(tcr_per_k, B, N, "tcr_per_k"), tcr_ref_k=packing_ring_parameters(tcr_ref_k, B, N, "tcr_ref_k"),
            v_full_scale_v=v_fs, i_full_scale_a=i_fs, p_full_scale_w=p_fs, compliance_v=comp,
            supply_power_max_w=packing_world_parameters(supply_power_max_w, B, "supply_power_max_w"),
            supply_current_max_a=packing_world_parameters(supply_current_max_a, B, "supply_current_max_a"),
            B=int(B), N=int(N))

    build = assembly_driver_parameters

    # build from `mrm.params.realize` output (PlantParams - docs/PARAMETERS_FORMAT.md section 10).
    # field map - law = heater.driver_mode (B,), bits = heater.dac_bits, pwm_bits / pwm_period_s =
    # heater.pwm_bits and pwm_period_s use PAT-2 defaults when absent.
    # flags.heater_pwm_ripple selects PWM ripple.
    # r_cold_ohm has shape (B,N), tcr_per_k uses 1/K, and tcr_ref_k is heater.r_ref_temp_k (K).
    # missing full-scale limits map from NaN to infinity - check the selected law's own full scale.
    # other limits are compliance_v, code_min, code_max, slew_codes_per_s, settle_tau_s, and supply limits.
    # dac_max_update_hz comes from heater.max_update_hz.
    # latency_s = (timing.heater_latency_ticks + the thermal transport delay in whole ticks) * dt.
    # the thermal
    # system holds one heater-to-ring transport delay per world (ThermalSystem.transport_delay_s - the uncertainty set spans 0 to 2 us).
    # the heater FIFO applies it, so that delay has one owner.
    # it is rounded to the nearest
    # tick (pass transport_delay=False to leave it out).
    # DAC errors - bit_err_lsb = dac_bit_errors_from_spec(dac_dnl_lsb, n, heater.dac_bit_err_z[..., :n]) with n = bits - pwm_bits for a dac_pwm world (the coarse DAC) and n = bits otherwise - inl_bow_lsb =
    # heater.inl_bow_u * dac_inl_lsb.
    # Keyword arguments override any `build` argument.
    # axes - B = simulated worlds.
    @classmethod
    def assembly_driver_from_plant(
        cls: type[HeaterDriverParams],  # cls = record (1) - hardware configuration record type - type type[HeaterDriverParams]
        pp: PlantParams,  # pp = device (mixed units) - realized plant parameters - type PlantParams
        *,
        transport_delay: bool = True,  # transport_delay = include_delay (1) - add the configured physical transport delay - type bool scalar
        max_latency_s: ArrayLike | None = None,  # max_latency_s = d (s) - hardware delay or queue allocation horizon - type array-like, broadcast to (B,) or None
        **overrides: Any,  # overrides = options (field units) - keyword settings for the selected hardware model - type Any
    ) -> (
        HeaterDriverParams  # return = config (mixed units) - resolved converter transfers, hardware bounds and timing - type HeaterDriverParams
    ):
        h, t = pp.heater, pp.timing
        B, N = int(pp.batch), int(pp.n_rings)
        dt = float(t.dt_s)
        law = np.asarray(h.driver_mode, dtype=np.int64).reshape(-1)
        bits = int(h.dac_bits)
        # use the preset PWM width when present and the reference width otherwise.
        pwm_bits = int(h.pwm_bits) if int(h.pwm_bits) > 0 else PAT2_PWM_BITS
        pwm_period = np.asarray(h.pwm_period_s, dtype=float).reshape(-1)
        # take the configured finite PWM period or use the reference clock period.
        pwm_period = float(pwm_period[np.isfinite(pwm_period)][0]) if np.any(np.isfinite(pwm_period)) \
            else PAT2_PWM_PERIOD_S
        lat = np.asarray(t.heater_latency_ticks, dtype=np.int64).reshape(-1)
        sysm = getattr(pp.thermal, "system", None)
        # thermal extraction can optionally contribute a measured transport delay.
        td = getattr(sysm, "transport_delay_s", None) if sysm is not None else None
        if transport_delay and td is not None:
            # add transport delay in whole ticks to the electrical command latency.
            lat = lat + np.rint(np.broadcast_to(np.asarray(td, dtype=float).reshape(-1), (B,)) / dt).astype(np.int64)
        # static unit mismatch draws become bit-weight errors at each DAC.
        z = np.asarray(h.dac_bit_err_z, dtype=float)
        dnl = np.broadcast_to(np.asarray(h.dac_dnl_lsb, dtype=float).reshape(-1), (B,))
        err = np.zeros((B, N, bits))
        # devices with different drive laws can have different numbers of analog bits.
        for b in range(B):
            n_dac = bits - pwm_bits if law[b] == LAW_DAC_PWM else bits     # bits of the DAC that the law uses
            # positive DNL activates a mismatch realization while zero leaves ideal weights.
            if dnl[b] > 0.0:
                err[b, :, :n_dac] = physics_dac_bit_weight_errors(float(dnl[b]), n_dac, z[b, :, :n_dac])
        # multiply a signed normalized bow draw by the specified INL amplitude.
        bow = np.asarray(h.inl_bow_u, dtype=float) * np.asarray(h.dac_inl_lsb, dtype=float).reshape(-1, 1)

        # feed normalized SI values and calibrated nonlinearity into the hardware builder.
        kw = dict(law=law, bits=bits, pwm_bits=pwm_bits, pwm_period_s=pwm_period,
                  pwm_ripple=bool(pp.flags.heater_pwm_ripple), r_cold_ohm=np.asarray(h.r_cold_ohm, dtype=float),
                  tcr_per_k=np.asarray(h.tcr_per_k, dtype=float), tcr_ref_k=np.asarray(h.r_ref_temp_k, dtype=float),
                  v_full_scale_v=packing_optional_driver_limit(h.full_scale_v), i_full_scale_a=packing_optional_driver_limit(h.full_scale_a),
                  p_full_scale_w=packing_optional_driver_limit(h.full_scale_w), compliance_v=packing_optional_driver_limit(h.compliance_v), code_min=int(h.code_min),
                  code_max=int(h.code_max),
                  latency_s=lat * dt, max_latency_s=max_latency_s, dac_max_update_hz=float(h.max_update_hz),
                  slew_codes_per_s=np.asarray(h.slew_codes_per_s, dtype=float),
                  settle_tau_s=np.asarray(h.settle_tau_s, dtype=float), bit_err_lsb=err, inl_bow_lsb=bow,
                  supply_power_max_w=float(h.supply_power_max_w), supply_current_max_a=float(h.supply_current_max_a))
        kw.update(overrides)
        return cls.build(B, N, dt, **kw)

    from_plant_params = assembly_driver_from_plant


# expose one heater tick's outputs, usually shaped (B, N).
# arrays are views of reusable bank buffers.
# copy an array to retain its value across later steps.
class HeaterTickOut(NamedTuple):
    p_w: np.ndarray            # heater electrical power, W (ROM source 'heater')
    v_v: np.ndarray            # heater voltage (rms for dac_pwm), V  (readback source)
    i_a: np.ndarray            # heater current (rms for dac_pwm), A  (readback source)
    r_ohm: np.ndarray          # heater resistance at the end of the tick, ohm
    u: np.ndarray              # tick-average normalized drive after slew/settle (+ PWM ripple)
    code_dac: np.ndarray       # code leaving the latency FIFO
    applied_codes: np.ndarray  # DAC register readback (latched value), int64
    flags: np.ndarray          # FLAG_* bitfield, int8
    supply_scale: np.ndarray   # (B,) supply droop factor (1 = no limit hit)


# State and stepping of the heater actuator path for (B, N) rings.
# Usage - -
# prm = HeaterDriverParams.build(B, N, 1e-6, law="voltage", v_full_scale_v=1.6, r_cold_ohm=45.4, tcr_per_k=1e-3, tcr_ref_k=298.15, latency_s=2e-6)
# bank = HeaterBank(prm, initial_code=0)
# out = bank.step(tick, cmd, cmd_valid, t_heater_pre_k, g_self_k_per_w)   # once per plant tick, in order
# t_heater_pre_k / g_self_k_per_w come from the thermal ROM's heater_resistor observer (see heater_power_row) -
# pass g_self = 0 and the current observer value for the explicit coupling.
class HeaterBank:

    # allocate heater command, analog and thermal interface state at the initial DAC code.
    # axes - B = simulated worlds, N = rings or lanes.
    def assembly_heater_bank(
        self: HeaterBank,  # self = device (mixed units) - current heater register and analog state - type HeaterBank
        params: HeaterDriverParams,  # params = config (mixed units) - configured actuator transfer and timing - type HeaterDriverParams
        initial_code: ArrayLike = 0,  # initial_code = c_init (codes) - initial register code - type array-like, broadcast to (B,N)
    ) -> (
        None  # return = None - initialize the heater registers, queue and analog state - type None
    ):
        actuator_params = self.p = params
        n_worlds, n_rings = actuator_params.B, actuator_params.N
        initial_codes = np.broadcast_to(np.asarray(initial_code, dtype=np.int64), (n_worlds, n_rings)).copy()
        initial_codes = np.clip(initial_codes, actuator_params.code_lo, actuator_params.code_hi)
        self.reg = initial_codes.copy()
        self.pending = initial_codes.copy()
        # every register begins without a pending update.
        self.has_pending = np.zeros((n_worlds, n_rings), np.int8)
        self.last_update = np.full((n_worlds, n_rings), _NEVER, np.int64)
        self.fifo = np.repeat(initial_codes[:, :, None], actuator_params.fifo_depth, axis=2)
        initial_drive_fraction = np.empty((n_worlds, n_rings))
        initial_ripple = np.empty((n_worlds, n_rings))
        # derive the settled analog drive from each device’s calibrated initial DAC code.
        for b in range(n_worlds):
            # the initial waveform uses the same nonlinear transfer as later ticks.
            physics_heater_drive_target_row(initial_codes[b], int(actuator_params.law[min(b, actuator_params.law.shape[0] - 1)]),
                actuator_params.bits, actuator_params.pwm_bits,
                              actuator_params.bit_err_lsb[min(b, actuator_params.bit_err_lsb.shape[0] - 1)],
                              actuator_params.inl_bow_lsb[min(b, actuator_params.inl_bow_lsb.shape[0] - 1)], 0, 0,
                                  1, initial_drive_fraction[b], initial_ripple[b])
        # initialize both analog states at the settled drive to avoid a spurious startup ramp.
        self.y_slew = initial_drive_fraction.copy()
        self.y_out = initial_drive_fraction.copy()
        self._code_dac = np.zeros((n_worlds, n_rings), np.int64)
        self._u_target = np.zeros((n_worlds, n_rings))
        self._ripple = np.zeros((n_worlds, n_rings))
        self._u_avg = np.zeros((n_worlds, n_rings))
        # keep physical output buffers independent of digital register storage.
        self._p_w = np.zeros((n_worlds, n_rings))
        self._v_v = np.zeros((n_worlds, n_rings))
        self._i_a = np.zeros((n_worlds, n_rings))
        self._r_ohm = np.zeros((n_worlds, n_rings))
        self._flags = np.zeros((n_worlds, n_rings), np.int8)
        self._scale = np.ones(n_worlds)
        self._no_cmd = np.zeros((n_worlds, n_rings), np.int64)      # the command arrays of a tick without a command
        self._no_valid = np.zeros((n_worlds, n_rings), np.bool_)

    __init__ = assembly_heater_bank

    # DAC register readback (the latched value, never the slewed analog value), (B, N) int64.
    # axes - B = simulated worlds, N = rings or lanes.
    @property
    def io_latched_heater_codes(
        self: HeaterBank,  # self = device (mixed units) - current heater register and analog state - type HeaterBank
    ) -> (
        NDArray[np.int64]  # return = c_reg (codes) - current latched register for each ring - type int64 ndarray, shape (B,N)
    ):
        return self.reg

    applied_codes = io_latched_heater_codes

    # advance one tick.
    # cmd (B, N) int codes with cmd_valid (B, N) bool (default - all valid when cmd is given).
    # t_heater_pre_k (B|1, N|1) K defaults to the TCR reference temperature (no heating).
    # code_add (B|1, N|1) int codes are added to the code leaving the latency FIFO this tick (the dac_glitch fault - None = no glitch).
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_heater_tick(
        self: HeaterBank,  # self = device (mixed units) - current heater register and analog state - type HeaterBank
        tick: int,  # tick = k (ticks) - start of the current plant interval - type int scalar
        cmd: ArrayLike | None = None,  # cmd = c (codes) - requested converter code - type array-like, broadcast to (B,N) or None
        cmd_valid: ArrayLike | None = None,  # cmd_valid = valid (1) - command available on this tick - type array-like, broadcast to (B,N) or None
        t_heater_pre_k: ArrayLike | None = None,  # t_heater_pre_k = T_pre (K) - heater temperature before this interval's own heating - type array-like, broadcast to (B,N) or None
        g_self_k_per_w: ArrayLike = 0.0,  # g_self_k_per_w = g_H (K/W) - in-tick heater temperature rise per watt - type array-like, broadcast to (B,N)
        code_add: ArrayLike | None = None,  # code_add = delta_c (codes) - signed addition at the delayed DAC input - type array-like, broadcast to (B,N) or None
    ) -> (
        HeaterTickOut  # return = outputs (mixed units) - actuator readback and analog output for this tick - type HeaterTickOut
    ):
        params = self.p
        n_worlds, n_rings = params.B, params.N
        # an omitted command holds the previous register value.
        if cmd is None:
            command_codes, command_valid = self._no_cmd, self._no_valid
        else:
            # supplied commands can broadcast over the bank before entering the register path.
            command_codes = np.ascontiguousarray(np.broadcast_to(np.asarray(cmd, dtype=np.int64), (n_worlds, n_rings)))
            # a supplied command applies to every addressed heater unless a validity mask restricts it.
            command_valid = (np.ones((n_worlds, n_rings), np.bool_) if cmd_valid is None
                     else np.ascontiguousarray(np.broadcast_to(np.asarray(cmd_valid, dtype=np.bool_), (n_worlds,
                         n_rings))))
        # default to the heater reference temperature when no prior thermal state is supplied.
        heater_temp_before_own_heat_k = (
            params.tcr_ref_k if t_heater_pre_k is None
            else packing_ring_parameters(t_heater_pre_k, n_worlds, n_rings, "t_heater_pre_k")
        )
        self_heating_gain_k_per_w = packing_ring_parameters(g_self_k_per_w, n_worlds, n_rings, "g_self_k_per_w")
        # model the register, delayed DAC, analog drive, thermal feedback and supply limit in their physical order.
        physics_heater_bank_tick(np.int64(tick), command_codes, command_valid, self.reg, self.pending, self.has_pending,
            self.last_update,
                         self.fifo, self.y_slew, self.y_out, params.law, params.bits, params.pwm_bits,
                             params.pwm_ripple, params.dt_clk,
                         params.bit_err_lsb, params.inl_bow_lsb, params.code_lo, params.code_hi,
                             params.latency_ticks, params.min_update_ticks,
                         params.slew_u_per_s,
                         params.settle_tau_s, params.dt_s, params.r_cold_ohm, params.tcr_per_k, params.tcr_ref_k,
                             params.v_full_scale_v,
                         params.i_full_scale_a, params.p_full_scale_w, params.compliance_v, params.supply_power_max_w,
                         params.supply_current_max_a, heater_temp_before_own_heat_k, self_heating_gain_k_per_w,
                             self._code_dac, self._u_target, self._ripple, self._u_avg,
                         self._p_w, self._v_v, self._i_a, self._r_ohm, self._flags, self._scale,
                         None if code_add is None else np.ascontiguousarray(np.broadcast_to(
                             np.asarray(code_add, dtype=np.int64), (n_worlds, n_rings))))
        # return views of the digital and physical results produced by this same tick.
        return HeaterTickOut(self._p_w, self._v_v, self._i_a, self._r_ohm, self._u_avg, self._code_dac, self.reg,
                             self._flags, self._scale)

    step = physics_heater_tick


# Parameters of the bias DAC path (ring.bias_dac), realized, SI.
# build with `BiasDacParams.build`.
@dataclass
class BiasDacParams:

    dt_s: float                 # plant tick, s
    bits: int                   # DAC code width
    bit_err_lsb: np.ndarray     # (Bx, Nx, bits) bit-weight errors, LSB
    inl_bow_lsb: np.ndarray     # (Bx, Nx) smooth INL bow, LSB
    v_min_v: np.ndarray         # bias at code 0, V (reverse positive)
    v_max_v: np.ndarray         # bias at the full-scale code, V
    latency_ticks: np.ndarray   # (B,) int64 DAC latency, ticks
    fifo_depth: int             # latency FIFO slots
    min_update_ticks: int       # ticks between register writes
    noise_period_ticks: int     # ticks between new DAC noise draws (held in between)
    noise_rms_codes: np.ndarray  # DAC output noise, rms codes
    slew_v_per_s: np.ndarray    # slew limit, V/s (inf = none)
    settle_tau_s: np.ndarray    # settle time constant, s (0 = none)
    B: int = 1
    N: int = 1

    # Full-scale code 2^bits - 1.
    @property
    def helper_maximum_bias_code(
        self: BiasDacParams,  # self = device (mixed units) - current bias converter configuration - type BiasDacParams
    ) -> (
        int  # return = c_FS (codes) - largest representable unsigned code - type int scalar
    ):
        # the all-ones code identifies the upper voltage rail.
        return (1 << self.bits) - 1

    code_max = helper_maximum_bias_code

    # Bias step per code, V.
    # axes - B = simulated worlds, N = rings or lanes.
    @property
    def physics_bias_voltage_per_code(
        self: BiasDacParams,  # self = device (mixed units) - current bias converter configuration - type BiasDacParams
    ) -> (
        NDArray[np.float64]  # return = delta_V (V/code) - nominal voltage per code - type float64 ndarray, shape (B,N)
    ):
        # divide the voltage span by the number of steps between the two endpoint codes.
        return (self.v_max_v - self.v_min_v) / self.code_max

    lsb_v = physics_bias_voltage_per_code

    # return the nearest ideal DAC codes for bias voltage v in V, clipped to the code range.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_bias_code_for_voltage(
        self: BiasDacParams,  # self = device (mixed units) - current bias converter configuration - type BiasDacParams
        v: ArrayLike,  # v = V (V) - voltage at the device - type array-like, broadcast to (B,N)
    ) -> (
        NDArray[np.int64]  # return = c (codes) - nearest clamped bias code - type int64 ndarray, shape (B,N)
    ):
        # subtract the lower rail before rounding to the nearest ideal voltage code.
        nearest_codes = np.rint((np.asarray(v, dtype=np.float64) - self.v_min_v) / self.lsb_v)
        # clip rounded codes to the available unsigned DAC range.
        return np.clip(nearest_codes, 0, self.code_max).astype(np.int64)

    code_for_voltage = physics_bias_code_for_voltage

    # build from SI values.
    # v_min_v/v_max_v default to the printed G26 axis (1.0 / 3.75 V).
    # bits, rate, latency, slew, settle and noise have no Lightmatter source - tag them assumed in the preset.
    # update_rate_hz sets both the register update interval and the noise redraw period.
    # with update_rate_hz =
    # inf the noise is redrawn every plant tick - its rms (noise_rms_codes) is then dt-invariant, but its spectral density scales with dt.
    # give a finite update rate for a dt-invariant noise spectrum.
    # axes - B = simulated worlds, K = DAC bit weights, N = rings or lanes.
    @classmethod
    def assembly_bias_parameters(
        cls: type[BiasDacParams],  # cls = record (1) - hardware configuration record type - type type[BiasDacParams]
        B: int,  # B = B (1) - number of independent simulated devices - type int scalar
        N: int,  # N = N (1) - rings per device - type int scalar
        dt_s: float,  # dt_s = dt (s) - duration of one plant tick - type float scalar
        *,
        bits: int,  # bits = n_bit (bits) - converter resolution - type int scalar
        v_min_v: ArrayLike = G26_BIAS_V_MIN,  # v_min_v = V_rail (V) - lower or upper bias-DAC rail - type array-like, broadcast to (B,N)
        v_max_v: ArrayLike = G26_BIAS_V_MAX,  # v_max_v = V_rail (V) - lower or upper bias-DAC rail - type array-like, broadcast to (B,N)
        update_rate_hz: float = np.inf,  # update_rate_hz = f_update (Hz) - maximum converter update rate - type float scalar
        latency_s: ArrayLike = 0.0,  # latency_s = d (s) - hardware delay or queue allocation horizon - type array-like, broadcast to (B,)
        max_latency_s: ArrayLike | None = None,  # max_latency_s = d (s) - hardware delay or queue allocation horizon - type array-like, broadcast to (B,) or None
        slew_v_per_s: ArrayLike = np.inf,  # slew_v_per_s = dV/dt (V/s) - maximum analog voltage slew - type array-like, broadcast to (B,N)
        settle_tau_s: ArrayLike = 0.0,  # settle_tau_s = tau (s) - first-order analog settling time - type array-like, broadcast to (B,N)
        noise_rms_codes: ArrayLike = 0.0,  # noise_rms_codes = sigma_c (codes) - RMS bias noise amplitude - type array-like, broadcast to (B,N)
        bit_err_lsb: ArrayLike | None = None,  # bit_err_lsb = epsilon_j (LSB) - DAC mismatch by bit with optional device and ring axes - type array-like, broadcast to (B,N,K) or None
        inl_bow_lsb: ArrayLike = 0.0,  # inl_bow_lsb = b_INL (LSB) - midscale endpoint-normalized transfer bow - type array-like, broadcast to (B,N)
    ) -> (
        BiasDacParams  # return = config (mixed units) - resolved converter transfers, hardware bounds and timing - type BiasDacParams
    ):
        # a bias DAC must use a supported positive integer width.
        if not 1 <= int(bits) <= 30:
            raise ValueError("bias DAC bits must be in 1..30")
        lat = packing_world_parameters(helper_whole_delay_ticks(latency_s, dt_s, "ring.bias_dac.latency_s"), B, "latency_s", np.int64)
        # allocate enough delay slots to retain every in-flight bias code.
        depth = int(lat.max()) + 1
        # the caller may reserve storage for a future longer delay.
        if max_latency_s is not None:
            # add one current slot to the largest requested delay.
            depth = max(depth, int(helper_whole_delay_ticks(max_latency_s, dt_s, "max_latency_s").max()) + 1)
        per = helper_update_period_ticks(update_rate_hz, dt_s, "ring.bias_dac.update_rate_hz")
        vmin = packing_ring_parameters(v_min_v, B, N, "v_min_v")
        # preserve separate lower and upper calibrated voltage rails per device and ring.
        vmax = packing_ring_parameters(v_max_v, B, N, "v_max_v")
        slew = packing_ring_parameters(slew_v_per_s, B, N, "slew_v_per_s")
        settle = packing_ring_parameters(settle_tau_s, B, N, "settle_tau_s")
        noise = packing_ring_parameters(noise_rms_codes, B, N, "noise_rms_codes")
        # a valid bias path needs ordered rails and nonnegative settling time and noise.
        if not (np.all(vmax > vmin) and np.all(slew > 0) and np.all(settle >= 0) and np.all(noise >= 0)):
            raise ValueError("need v_max_v > v_min_v, slew_v_per_s > 0, settle_tau_s >= 0, noise_rms_codes >= 0")
        return cls(dt_s=float(dt_s), bits=int(bits), bit_err_lsb=packing_dac_bit_errors(bit_err_lsb, B, N, bits, "bit_err_lsb"),
                   inl_bow_lsb=packing_ring_parameters(inl_bow_lsb, B, N, "inl_bow_lsb"), v_min_v=vmin, v_max_v=vmax,
                   latency_ticks=lat, fifo_depth=depth, min_update_ticks=max(per, 1), noise_period_ticks=max(per, 1),
                   noise_rms_codes=noise, slew_v_per_s=slew, settle_tau_s=settle, B=int(B), N=int(N))

    build = assembly_bias_parameters

    # build from PlantParams.bias_dac and timing (docs/PARAMETERS_FORMAT.md section 10).
    # field map - bits, v_min_v, v_max_v, update rate = 1/(update_period_ticks dt) (realize gives 1 tick when ring.bias_dac.update_rate_hz is absent - one update and one noise redraw per tick), latency_s = timing.bias_latency_ticks dt, slew_v_per_s, settle_tau_s, noise_rms_codes.
    # the bias DAC has no INL/DNL keys (ideal transfer).
    # Keyword arguments override any `build` argument.
    # axes - B = simulated worlds.
    @classmethod
    def assembly_bias_from_plant(
        cls: type[BiasDacParams],  # cls = record (1) - hardware configuration record type - type type[BiasDacParams]
        pp: PlantParams,  # pp = device (mixed units) - realized plant parameters - type PlantParams
        *,
        max_latency_s: ArrayLike | None = None,  # max_latency_s = d (s) - hardware delay or queue allocation horizon - type array-like, broadcast to (B,) or None
        **overrides: Any,  # overrides = options (field units) - keyword settings for the selected hardware model - type Any
    ) -> (
        BiasDacParams  # return = config (mixed units) - resolved converter transfers, hardware bounds and timing - type BiasDacParams
    ):
        d, t = pp.bias_dac, pp.timing
        B, N = int(pp.batch), int(pp.n_rings)
        dt = float(t.dt_s)
        per = max(int(d.update_period_ticks), 1)
        # convert the realized bias hardware and timing into builder parameters.
        kw = dict(bits=int(d.bits), v_min_v=np.asarray(d.v_min_v, dtype=float),
                  v_max_v=np.asarray(d.v_max_v, dtype=float), update_rate_hz=1.0 / (per * dt),
                  latency_s=np.asarray(t.bias_latency_ticks, dtype=np.int64).reshape(-1) * dt,
                  max_latency_s=max_latency_s, slew_v_per_s=np.asarray(d.slew_v_per_s, dtype=float),
                  settle_tau_s=np.asarray(d.settle_tau_s, dtype=float),
                  noise_rms_codes=np.asarray(d.noise_rms_codes, dtype=float))
        kw.update(overrides)
        # explicit builder overrides apply after preset-derived settings are assembled.
        return cls.build(B, N, dt, **kw)

    from_plant_params = assembly_bias_from_plant


# expose one bias tick's outputs as (B, N) views of reusable bank buffers.
# copy arrays that must survive the next step.
class BiasTickOut(NamedTuple):
    v_avg: np.ndarray          # tick-average bias voltage incl. noise and offset, V (reverse positive)
    v_end: np.ndarray          # end-of-tick bias voltage, V
    code_dac: np.ndarray       # code leaving the latency FIFO
    applied_codes: np.ndarray  # register readback (latched value), int64


# State and stepping of the bias DAC path (channel tx.bias) for (B, N) rings.
class BiasBank:

    # initialize bias registers, transport history and filtered voltages at the reset code.
    # axes - B = simulated worlds, N = rings or lanes.
    def assembly_bias_bank(
        self: BiasBank,  # self = device (mixed units) - current bias register and analog state - type BiasBank
        params: BiasDacParams,  # params = config (mixed units) - configured actuator transfer and timing - type BiasDacParams
        initial_code: ArrayLike = 0,  # initial_code = c_init (codes) - initial register code - type array-like, broadcast to (B,N)
    ) -> (
        None  # return = None - initialize the bias registers, queue and analog state - type None
    ):
        actuator_params = self.p = params
        n_worlds, n_rings = actuator_params.B, actuator_params.N
        initial_codes = np.clip(np.broadcast_to(np.asarray(initial_code, dtype=np.int64), (n_worlds,
            n_rings)).copy(), 0, actuator_params.code_max)
        self.reg = initial_codes.copy()
        self.pending = initial_codes.copy()
        self.has_pending = np.zeros((n_worlds, n_rings), np.int8)
        # the first register write must pass the minimum-update timing test.
        self.last_update = np.full((n_worlds, n_rings), _NEVER, np.int64)
        self.fifo = np.repeat(initial_codes[:, :, None], actuator_params.fifo_depth, axis=2)
        initial_bias_v = np.empty((n_worlds, n_rings))
        # apply each device’s actual DAC calibration to its initial bias code.
        for b in range(n_worlds):
            # the initial analog state equals the voltage implied by the reset register.
            physics_bias_drive_target_row(initial_codes[b], actuator_params.bits, actuator_params.bit_err_lsb[min(b,
                actuator_params.bit_err_lsb.shape[0] - 1)],
                            actuator_params.inl_bow_lsb[min(b, actuator_params.inl_bow_lsb.shape[0] - 1)],
                            actuator_params.v_min_v[min(b, actuator_params.v_min_v.shape[0] - 1)],
                                actuator_params.v_max_v[min(b, actuator_params.v_max_v.shape[0] - 1)],
                            initial_bias_v[b])
        self.y_slew = initial_bias_v.copy()
        self.y_out = initial_bias_v.copy()
        # start with zero held bias noise until the first noise sample.
        self.noise_hold = np.zeros((n_worlds, n_rings))
        self._code_dac = np.zeros((n_worlds, n_rings), np.int64)
        self._v_target = np.zeros((n_worlds, n_rings))
        self._v_avg = np.zeros((n_worlds, n_rings))
        self._v_end = np.zeros((n_worlds, n_rings))
        self._no_offset = np.zeros((1, 1))        # v_offset of a tick without a scenario bias offset
        self._no_noise = np.zeros((n_worlds, n_rings))         # z of a tick without noise draws
        self._no_cmd = np.zeros((n_worlds, n_rings), np.int64)
        self._no_valid = np.zeros((n_worlds, n_rings), np.bool_)

    __init__ = assembly_bias_bank

    # DAC register readback (the latched value), (B, N) int64.
    # axes - B = simulated worlds, N = rings or lanes.
    @property
    def io_latched_bias_codes(
        self: BiasBank,  # self = device (mixed units) - current bias register and analog state - type BiasBank
    ) -> (
        NDArray[np.int64]  # return = c_reg (codes) - current latched register for each ring - type int64 ndarray, shape (B,N)
    ):
        return self.reg

    applied_codes = io_latched_bias_codes

    # advance one bias tick and return views of the updated outputs.
    # z holds (B, N) standard-normal draws from the counter RNG.
    # v_offset is an additive scenario offset in V and broadcasts to (B, N).
    # no command holds the register.
    # no z supplies zero noise draws.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_bias_tick(
        self: BiasBank,  # self = device (mixed units) - current bias register and analog state - type BiasBank
        tick: int,  # tick = k (ticks) - start of the current plant interval - type int scalar
        cmd: ArrayLike | None = None,  # cmd = c (codes) - requested converter code - type array-like, broadcast to (B,N) or None
        cmd_valid: ArrayLike | None = None,  # cmd_valid = valid (1) - command available on this tick - type array-like, broadcast to (B,N) or None
        z: ArrayLike | None = None,  # z = z (1) - standard normal noise draw - type array-like, broadcast to (B,N) or None
        v_offset: ArrayLike | None = None,  # v_offset = delta_V (V) - external bias voltage offset - type array-like, broadcast to (B,N) or None
    ) -> (
        BiasTickOut  # return = outputs (mixed units) - actuator readback and analog output for this tick - type BiasTickOut
    ):
        params = self.p
        n_worlds, n_rings = params.B, params.N
        # an omitted bias command leaves each channel’s register untouched.
        if cmd is None:
            command_codes, command_valid = self._no_cmd, self._no_valid
        else:
            # broadcast supplied codes to physical device and ring positions.
            command_codes = np.ascontiguousarray(np.broadcast_to(np.asarray(cmd, dtype=np.int64), (n_worlds, n_rings)))
            # supplying a command implies a write unless a validity mask suppresses it.
            command_valid = (np.ones((n_worlds, n_rings), np.bool_) if cmd_valid is None
                     else np.ascontiguousarray(np.broadcast_to(np.asarray(cmd_valid, dtype=np.bool_), (n_worlds,
                         n_rings))))
        # an absent noise draw contributes zero bias perturbation.
        noise_draws = self._no_noise if z is None else np.ascontiguousarray(np.broadcast_to(np.asarray(z,
            np.float64), (n_worlds, n_rings)))
        # an absent external voltage disturbance preserves the calibrated bias.
        bias_offset_v = self._no_offset if v_offset is None else packing_ring_parameters(v_offset, n_worlds, n_rings, "v_offset")
        physics_bias_bank_tick(np.int64(tick), command_codes, command_valid, self.reg, self.pending, self.has_pending,
            self.last_update,
                       self.fifo, self.y_slew, self.y_out, self.noise_hold, params.bits, params.bit_err_lsb,
                           params.inl_bow_lsb,
                       params.v_min_v, params.v_max_v, params.latency_ticks, params.min_update_ticks,
                           params.noise_period_ticks,
                       params.noise_rms_codes, noise_draws, params.slew_v_per_s, params.settle_tau_s, params.dt_s,
                           bias_offset_v,
                       self._code_dac, self._v_target, self._v_avg, self._v_end)
        # provide both mean interval voltage and the endpoint for different downstream models.
        return BiasTickOut(self._v_avg, self._v_end, self._code_dac, self.reg)

    step = physics_bias_tick


# junction tables
# Junction table for a full-circumference junction (schema junction/1, docs/ARCHITECTURE.md 5.4 "Junction").
# v_reverse_v (G,) V, increasing, forward negative - dneff (Bt, G) relative to 0 V - alpha_fca_per_m (Bt, G) 1/m, absolute - capacitance_f_per_m (Bt, G) F/m - r_series_ohm_m (Bt, G) ohm*m.
# Bt = 1 for one cross-section, or one row per world.
@dataclass
class JunctionTable:

    v_reverse_v: np.ndarray
    dneff: np.ndarray
    alpha_fca_per_m: np.ndarray
    capacitance_f_per_m: np.ndarray
    r_series_ohm_m: np.ndarray
    method: str = "unknown"
    meta: dict = field(default_factory=dict)

    # validate voltage ordering and the physical domains of all material response columns.
    def validation_junction_table(
        self: JunctionTable,  # self = device (mixed units) - current junction voltage table - type JunctionTable
    ) -> (
        None  # return = None - store validated, contiguous voltage and material columns - type None
    ):
        g = np.ascontiguousarray(np.asarray(self.v_reverse_v, dtype=np.float64))
        # interpolation requires at least two voltages with strictly increasing order.
        if g.ndim != 1 or g.size < 2 or np.any(np.diff(g) <= 0):
            raise ValueError("v_reverse_v must be a strictly increasing 1-D grid")
        self.v_reverse_v = g


        self.dneff = packing_junction_table_column(g, self.dneff, "dneff")
        self.alpha_fca_per_m = packing_junction_table_column(g, self.alpha_fca_per_m, "alpha_fca_per_m")
        self.capacitance_f_per_m = packing_junction_table_column(g, self.capacitance_f_per_m, "capacitance_f_per_m")
        self.r_series_ohm_m = packing_junction_table_column(g, self.r_series_ohm_m, "r_series_ohm_m")
        # every material and electrical response must be finite across the full voltage grid.
        for name in ("dneff", "alpha_fca_per_m", "capacitance_f_per_m", "r_series_ohm_m"):
            # a nonfinite material column would contaminate every interpolated response in its interval.
            if not np.all(np.isfinite(getattr(self, name))):
                raise ValueError(f"{name}: non-finite values")
        # passive junction loss, capacitance and resistance must stay within their physical ranges.
        if np.any(self.alpha_fca_per_m < 0) or np.any(self.capacitance_f_per_m <= 0) or np.any(self.r_series_ohm_m < 0):
            raise ValueError("need alpha_fca_per_m >= 0 (absolute), capacitance_f_per_m > 0, r_series_ohm_m >= 0")
        if g[0] <= 0.0 <= g[-1]:
            # the schema defines dneff relative to 0 V - an absolute n_eff (~2.5) or an offset table fails here
            d0 = np.array([np.interp(0.0, g, row) for row in self.dneff])
            scale = np.max(np.abs(self.dneff), axis=1)
            # the index-change table must agree with its zero-bias reference within table precision.
            if np.any(np.abs(d0) > 1e-2 * scale + 1e-12):
                raise ValueError(f"dneff must be relative to 0 V (ARCHITECTURE 5.4); dneff(0 V) = {d0}")

    __post_init__ = validation_junction_table

    # NumPy convenience over junction_eval - the ring-level table at reverse voltage v (V).
    # v (B, N) or broadcastable - fill and length_m (m) broadcastable to it.
    # returns a dict with dneff, alpha_per_m (1/m), c_f (F), r_s_ohm (ohm) and flags.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_ring_junction_response(
        self: JunctionTable,  # self = device (mixed units) - current junction voltage table - type JunctionTable
        v: ArrayLike,  # v = V (V) - voltage at the device - type array-like, broadcast to (B,N)
        fill: ArrayLike,  # fill = f (1) - active junction share of the ring circumference - type array-like, broadcast to (B,N)
        length_m: ArrayLike,  # length_m = L (m) - ring circumference - type array-like, broadcast to (B,N)
    ) -> (
        dict  # return = properties (mixed units) - ring index change, loss, capacitance, resistance and clip flags - type dict
    ):
        v2 = np.atleast_2d(np.asarray(v, dtype=np.float64))
        B, N = v2.shape
        outs = [np.zeros((B, N)) for _ in range(4)]
        flags = np.zeros((B, N), np.int8)
        physics_junction_properties(np.ascontiguousarray(v2), self.v_reverse_v, self.dneff, self.alpha_fca_per_m,
                      self.capacitance_f_per_m, self.r_series_ohm_m, packing_ring_parameters(fill, B, N, "fill"),
                      packing_ring_parameters(length_m, B, N, "length_m"), outs[0], outs[1], outs[2], outs[3], flags)
        return {"dneff": outs[0], "alpha_per_m": outs[1], "c_f": outs[2], "r_s_ohm": outs[3], "flags": flags}

    eval = physics_ring_junction_response


# read a junction artefact `junction_<xsec>.json` (schema `junction/1`, docs/ARCHITECTURE.md 5.4).
# Expected keys (top level, or under "table") - v_reverse_v, dneff, alpha_fca_per_m, capacitance_f_per_m and r_series_ohm_m (ohm*m for a full circumference, scalar or per grid point - R_s = r'/(f L) at runtime).
# by the unit-suffix naming rule (a key's suffix is its unit) a key `r_series_ohm` is in ohm, not ohm*m.
# it is accepted only for the full-circumference junction together with `junction_length_m` (the full circumference it refers to), and is converted as r' = R_s,full * L.
# the grid should span -0.5 .. 4.0 V (docs/ARCHITECTURE.md 5.4) - a narrower grid gives a warning (lookups outside it are end-held and flagged).
# mrm.params.realize checks the sha256 against the sidecar file, not this function.
def io_load_junction_table(
    path: str | Path,  # path = path (1) - junction table artifact path - type str | Path
) -> (
    JunctionTable  # return = table (mixed units) - voltage grid with index change, absorption, capacitance and resistance columns - type JunctionTable
):
    d = json.loads(Path(path).read_text())
    schema = d.get("schema")
    # reject unrelated schemas before interpreting their units.
    if schema is not None and not str(schema).startswith("junction/"):
        raise ValueError(f"{path}: schema {schema!r} is not junction/*")
    t = d.get("table", d)
    # prefer the length-normalized resistance when the artifact supplies it directly.
    if "r_series_ohm_m" in t:
        rs = t["r_series_ohm_m"]
    # an absolute resistance needs the length of the device used to measure it.
    elif "r_series_ohm" in t:
        length = t.get("junction_length_m", d.get("junction_length_m"))
        # without a reference length the measured resistance cannot scale to another junction.
        if length is None:
            raise ValueError(f"{path}: r_series_ohm (ohm) needs junction_length_m to convert to r_series_ohm_m "
                             "(ohm*m); or write r_series_ohm_m directly")
        # resistance varies inversely with active length, so store the product of resistance and length.
        rs = np.asarray(t["r_series_ohm"], dtype=np.float64) * float(length)
    else:
        # a junction without either resistance representation cannot supply the series response.
        raise ValueError(f"{path}: no r_series_ohm_m")
    jt = JunctionTable(t["v_reverse_v"], t["dneff"], t["alpha_fca_per_m"], t["capacitance_f_per_m"], rs,
                       method=str(d.get("method", t.get("method", "unknown"))), meta={"path": str(path)})
    # the endpoint rule holds values outside the grid, so report any missing nominal operating range.
    if jt.v_reverse_v[0] > JUNCTION_GRID_V_MIN + 1e-9 or jt.v_reverse_v[-1] < JUNCTION_GRID_V_MAX - 1e-9:
        warnings.warn(f"{path}: junction grid {jt.v_reverse_v[0]}..{jt.v_reverse_v[-1]} V does not span "
                      f"{JUNCTION_GRID_V_MIN}..{JUNCTION_GRID_V_MAX} V (ARCHITECTURE 5.4)", stacklevel=2)
    return jt

load_junction_table = io_load_junction_table


# compute the resonance shift from the analytic depletion law.
# Delta_lambda_r = A*((V+V_bi)^m-V_bi^m).
# floor V+V_bi at 1e-6 V - the depletion model excludes forward conduction.
# the configured exponent range is 1/3 to 1/2.
# charge-control derivation gives m=1-m_C, or 1/2 to 2/3 - both conventions agree at 1/2.
@njit(cache=True)
def physics_depletion_wavelength_shift(
    v: float,  # v = V (V) - voltage at the device - type float scalar
    shift_amp_m: float,  # shift_amp_m = A_lambda (m/V^m) - depletion-law shift coefficient - type float scalar
    v_bi: float,  # v_bi = V_bi (V) - built-in depletion potential - type float scalar
    m: float,  # m = m_dep (1) - depletion voltage exponent - type float scalar
) -> (
    float  # return = delta_lambda (m) - resonance wavelength shift relative to zero bias - type float scalar
):
    # the external reverse voltage adds to the built-in depletion potential.
    # x is reverse bias plus built-in junction potential in volts.
    x = v + v_bi
    # floor the effective potential to keep fractional powers real under forward bias.
    if x < 1e-6:
        x = 1e-6
    # subtract the zero-bias response so the shift is measured from the unpowered ring.
    return shift_amp_m * (x ** m - v_bi ** m)

depletion_shift_m = physics_depletion_wavelength_shift


# Analytic fallback table (method 'analytic') on the junction grid, for a full-circumference junction.
# dneff(V)   = (n_g/lambda) * dlambda(V)       with dlambda from depletion_shift_m (Delta lambda = lambda/n_g * dneff, full circumference - compact-model notes section 5.2)
# C'(V)      = c0' * (1 + V/V_bi)^(-m_cap),     m_cap = 1 - m by default, so that dlambda/dV is proportional to C(V) (charge control, notes section 5.3)
# alpha(V)   = alpha0 - (4 pi q/lambda) * dneff(V), floored at 0  (loss ratio q = lambda dalpha/(4 pi dn), notes section 5.4, q ~ 0.06 derived from Nedeljkovic 2011)
# r_s'(V)    = r_series_ohm_m (constant)
# shift_amp_m - A for the FULL circumference (a ring fit gives A_fit/fill).
# units SI.
# axes - G = voltage grid points.
def assembly_analytic_junction_table(
    *,
    shift_amp_m: float,  # shift_amp_m = A_lambda (m/V^m) - depletion-law shift coefficient - type float scalar
    v_bi_v: float,  # v_bi_v = V_bi (V) - built-in depletion potential - type float scalar
    m: float = 0.5,  # m = m_dep (1) - depletion voltage exponent - type float scalar
    lambda_m: float,  # lambda_m = lambda (m) - reference resonance wavelength - type float scalar
    n_g: float,  # n_g = n_g (1) - ring group index - type float scalar
    c0_f_per_m: float,  # c0_f_per_m = C_0_prime (F/m) - zero-bias capacitance per active length - type float scalar
    alpha0_per_m: float,  # alpha0_per_m = alpha_0 (1/m) - zero-bias absorption in the active junction - type float scalar
    loss_ratio_q: float,  # loss_ratio_q = q (1) - loss-to-index coupling ratio - type float scalar
    r_series_ohm_m: float,  # r_series_ohm_m = R_prime (ohm m) - junction resistance times active length - type float scalar
    m_cap: float | None = None,  # m_cap = m_C (1) - capacitance-law exponent - type float scalar or None
    v_grid: NDArray[np.float64] | None = None,  # v_grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,) or None
) -> (
    JunctionTable  # return = table (mixed units) - voltage grid with index change, absorption, capacitance and resistance columns - type JunctionTable
):
    # the supported depletion profiles have exponents from one third through two thirds.
    if not (1.0 / 3.0 - 1e-12 <= m <= 2.0 / 3.0 + 1e-12):
        raise ValueError("m must be in [1/3, 2/3] (contract [1/3, 1/2]; charge control [1/2, 2/3])")
    # 451 points = 10 mV spacing (design choice - linear-interpolation error of the sqrt law below 1e-4 relative)
    g = (np.linspace(JUNCTION_GRID_V_MIN, JUNCTION_GRID_V_MAX, 451) if v_grid is None
         else np.asarray(v_grid, dtype=np.float64))
    # every grid point needs positive effective potential for the fractional power law.
    if np.any(g + v_bi_v <= 0.0):
        raise ValueError("grid reaches V <= -V_bi (forward conduction)")
    # differentiating the depletion charge gives the complementary capacitance exponent.
    mc = 1.0 - m if m_cap is None else m_cap
    dl = shift_amp_m * ((g + v_bi_v) ** m - v_bi_v ** m)
    dneff = n_g / lambda_m * dl
    cap = c0_f_per_m * (1.0 + g / v_bi_v) ** (-mc)
    # convert index change to free-carrier loss and floor absorption at zero.
    alpha = np.maximum(alpha0_per_m - 4.0 * np.pi * loss_ratio_q / lambda_m * dneff, 0.0)
    return JunctionTable(g, dneff, alpha, cap, np.full(g.shape, float(r_series_ohm_m)), method="analytic",
                         meta={"shift_amp_m": shift_amp_m, "v_bi_v": v_bi_v, "m": m, "m_cap": mc,
                               "lambda_m": lambda_m, "n_g": n_g, "loss_ratio_q": loss_ratio_q})

analytic_junction_table = assembly_analytic_junction_table


# Analytic table from the ring-level schema keys (fidelity.junction_model = analytic - schema ring.junction.*).
# the runtime scales the table by fill f and length L (junction_eval_row), so the full-circumference values are A_full   = eff0 * V_bi^(1 - m) / (m f)       from eff0 = d(dlambda)/dV at 0 V = A m V_bi^(m - 1) (ring)
# c0'      = C_ring(0)/(f L),   r_s' = R_s,ring * f L,   alpha0_full = alpha_fca,ring(0 V)/f
# and junction_eval_row reproduces eff0, C_ring(0), R_s,ring and alpha_fca,ring at 0 V exactly.
# loss modulation - give loss_ratio_q (notes section 5.4 - 0.06 derived, range 0.03..0.15), or dqi_dv_frac_per_v with the ring's total intrinsic loss alpha_i_total_per_m, converted by dQi/Qi/dV = -d(alpha_ring)/dV / alpha_i and d(alpha_ring)/dV = -(4 pi q / lambda) (n_g/lambda) eff0  ->  q = dqi * alpha_i * lambda^2 / (4 pi n_g eff0).
# units SI (eff0 in m/V, C in F, alpha in 1/m).
# axes - G = voltage grid points.
def assembly_junction_table_from_ring(
    *,
    eff_at_0v_m_per_v: float,  # eff_at_0v_m_per_v = dlambda/dV (m/V) - zero-bias ring tuning slope - type float scalar
    v_bi_v: float,  # v_bi_v = V_bi (V) - built-in depletion potential - type float scalar
    m: float,  # m = m_dep (1) - depletion voltage exponent - type float scalar
    fill_fraction: float,  # fill_fraction = f (1) - active junction share of the ring circumference - type float scalar
    ring_length_m: float,  # ring_length_m = L (m) - ring circumference - type float scalar
    lambda_m: float,  # lambda_m = lambda (m) - reference resonance wavelength - type float scalar
    n_g: float,  # n_g = n_g (1) - ring group index - type float scalar
    capacitance_at_0v_f: float,  # capacitance_at_0v_f = C_0 (F) - measured zero-bias ring capacitance - type float scalar
    series_resistance_ohm: float,  # series_resistance_ohm = R_s (ohm) - measured ring series resistance - type float scalar
    alpha_fca_ring_per_m: float,  # alpha_fca_ring_per_m = alpha_FCA (1/m) - ring-average free-carrier absorption at zero bias - type float scalar
    loss_ratio_q: float | None = None,  # loss_ratio_q = q (1) - loss-to-index coupling ratio - type float scalar or None
    dqi_dv_frac_per_v: float | None = None,  # dqi_dv_frac_per_v = dlnQ_i/dV (1/V) - fractional intrinsic quality-factor tuning slope - type float scalar or None
    alpha_i_total_per_m: float | None = None,  # alpha_i_total_per_m = alpha_i (1/m) - total intrinsic ring loss - type float scalar or None
    m_cap: float | None = None,  # m_cap = m_C (1) - capacitance-law exponent - type float scalar or None
    v_grid: NDArray[np.float64] | None = None,  # v_grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,) or None
) -> (
    JunctionTable  # return = table (mixed units) - voltage grid with index change, absorption, capacitance and resistance columns - type JunctionTable
):
    # active junction length must fit inside the ring circumference.
    if not 0.0 < fill_fraction <= 1.0:
        raise ValueError("fill_fraction must be in (0, 1]")
    # infer the loss-to-index ratio when the measured ratio is absent.
    if loss_ratio_q is None:
        # that conversion needs both the intrinsic-loss slope and its reference loss.
        if dqi_dv_frac_per_v is None or alpha_i_total_per_m is None:
            raise ValueError("give loss_ratio_q, or dqi_dv_frac_per_v together with alpha_i_total_per_m")
        # convert fractional loss slope to absolute loss slope and divide by the index slope.
        loss_ratio_q = dqi_dv_frac_per_v * alpha_i_total_per_m * lambda_m ** 2 / (4 * np.pi * n_g * eff_at_0v_m_per_v)
    # divide lumped capacitance by active length and multiply lumped resistance by that length.
    fl = fill_fraction * ring_length_m
    return assembly_analytic_junction_table(
        shift_amp_m=eff_at_0v_m_per_v * v_bi_v ** (1.0 - m) / (m * fill_fraction), v_bi_v=v_bi_v, m=m,
        lambda_m=lambda_m, n_g=n_g, c0_f_per_m=capacitance_at_0v_f / fl,
        alpha0_per_m=alpha_fca_ring_per_m / fill_fraction, loss_ratio_q=float(loss_ratio_q),
        r_series_ohm_m=series_resistance_ohm * fl, m_cap=m_cap, v_grid=v_grid)

analytic_junction_table_from_ring = assembly_junction_table_from_ring


# the junction table the runtime uses (junction_eval_row), built from PlantParams.junction and optics.
# LUT mode (fidelity.junction_model = lut) - the artefact table of the cross-section, one row (Bt = 1).
# Analytic mode - one full-circumference table per world (Bt = B) from `analytic_junction_table_from_ring` with the world's ring values.
# the table holds the carrier-induced index change dneff(V) of the junction, which does not depend on the ring's wavelength.
# eff_at_0v (a resonance shift per volt, measured on G25) is converted with the bank-mean lambda_res_cold / n_g.
# so a ring at another line shifts by (lambda/n_g)_ring / (lambda/n_g)_mean x eff_at_0v (about +-0.6 % across a 2.8 THz bank).
# alpha_fca_per_m (from realize - the ring FCA at the reference bias bias_ref_v) is moved to its 0 V value
# through the loss law alpha(V) = alpha(0) - (4 pi q/lambda) dneff(V).
# Without a loss budget (alpha_fca nan)
# the table has no FCA and no loss modulation.
# q is junction.loss_ratio_q, else derived from dqi_dv_frac_per_v with alpha_i, else 0.
# the per-length capacitance c' = C/(f L) and r_s' = R_s f L use the world's mean over the rings.
# the ring
# length L varies slightly with the sampled n_g at a fixed FSR, so ring k then gets C = c' f L_k, proportional
# to its length - the physics of a junction along the ring.
# raises if eff_at_0v / fill or fill differ between the rings of a world beyond `rtol`, or c', r_s' by more than 1 % - a per-world table cannot hold per-ring junction physics (no preset varies them).
def assembly_junction_table_from_plant(
    pp: PlantParams,  # pp = device (mixed units) - realized plant parameters - type PlantParams
    *,
    rtol: float = 1e-9,  # rtol = epsilon_rel (1) - maximum relative spread allowed within each device - type float scalar
) -> (
    JunctionTable  # return = table (mixed units) - voltage grid with index change, absorption, capacitance and resistance columns - type JunctionTable
):
    j, o = pp.junction, pp.optics
    # measured table columns already describe the physical junction across its voltage grid.
    if int(j.model) == 1:
        return JunctionTable(np.asarray(j.lut_v_reverse_v, float), np.asarray(j.lut_dneff, float)[None],
                             np.asarray(j.lut_alpha_fca_per_m, float)[None],
                             np.asarray(j.lut_capacitance_f_per_m, float)[None],
                             np.asarray(j.lut_r_series_ohm_m, float)[None], method="lut")
    B = int(pp.batch)

    fill = validation_shared_junction_parameter("fill_fraction", j.fill_fraction, rtol)
    # divide ring tuning efficiency by active fill to recover the full-length response.
    eff_per_fill = validation_shared_junction_parameter("eff_at_0v / fill", np.asarray(j.eff_at_0v_m_per_v) / np.asarray(j.fill_fraction), rtol)
    length = np.asarray(o.length_m, float)
    c_per_len = validation_shared_junction_parameter("capacitance / (fill length)", np.asarray(j.capacitance_at_0v_f) / (j.fill_fraction * length),
                        1e-2)
    rs_len = validation_shared_junction_parameter("series resistance * fill length", np.asarray(j.series_resistance_ohm) * j.fill_fraction * length,
                     1e-2)
    # flatten per-world material parameters before building one voltage table per device.
    vbi = np.asarray(j.v_bi_v, float).reshape(-1)
    m = np.asarray(j.depletion_exponent, float).reshape(-1)
    v_ref = np.asarray(o.bias_ref_v, float).reshape(-1)
    lam = np.mean(np.asarray(o.lambda_res_cold_m, float), axis=1)
    ng = np.mean(np.asarray(o.n_g, float), axis=1)
    a_fca = np.asarray(o.alpha_fca_per_m, float)
    # retain the measured loss-to-index ratio wherever the parameter set supplies one.
    q_given = np.asarray(j.loss_ratio_q, float).reshape(-1)
    dqi = np.asarray(j.dqi_dv_frac_per_v, float)
    rows = []
    # use each world's junction properties to build its own voltage response.
    for b in range(B):
        f, L1 = float(fill[b]), 1.0     # tables are per unit length - c' = C/(f L), r_s' = R_s f L
        a_full = eff_per_fill[b] * vbi[b] ** (1.0 - m[b]) / m[b]          # A_full = eff0 V_bi^(1-m)/(m f)
        # a measured loss-to-index ratio takes priority over an inferred ratio.
        if np.isfinite(q_given[b]):
            q = float(q_given[b])
        # infer the ratio only when both bias sensitivity and reference absorption are available.
        elif np.any(dqi[b] != 0.0) and np.all(np.isfinite(a_fca[b])):
            # restore the ring-level tuning slope before converting the quality-factor slope.
            eff0 = eff_per_fill[b] * f
            q = float(np.mean(dqi[b]) * np.mean(np.asarray(o.alpha_i_per_m)[b]) * lam[b] ** 2
                      / (4.0 * np.pi * ng[b] * eff0))
        else:
            # use zero bias-dependent loss when neither measurement identifies its slope.
            q = 0.0
        # use the mean measured ring absorption as the loss reference for this world.
        alpha_ref = float(np.mean(a_fca[b])) if np.all(np.isfinite(a_fca[b])) else 0.0
        # alpha_full(0) from the ring FCA at the reference bias - alpha(V) = alpha(0) - (4 pi q/lambda) dneff(V)
        dneff_ref = ng[b] / lam[b] * a_full * ((v_ref[b] + vbi[b]) ** m[b] - vbi[b] ** m[b])
        alpha0_full = alpha_ref / f + 4.0 * np.pi * q / lam[b] * dneff_ref
        rows.append(assembly_analytic_junction_table(
            shift_amp_m=float(a_full), v_bi_v=float(vbi[b]), m=float(m[b]), lambda_m=float(lam[b]), n_g=float(ng[b]),
            c0_f_per_m=float(c_per_len[b]) * L1, alpha0_per_m=float(alpha0_full), loss_ratio_q=q,
            r_series_ohm_m=float(rs_len[b])))
    g = rows[0].v_reverse_v
    return JunctionTable(g, np.stack([r.dneff[0] for r in rows]), np.stack([r.alpha_fca_per_m[0] for r in rows]),
                         np.stack([r.capacitance_f_per_m[0] for r in rows]),
                         np.stack([r.r_series_ohm_m[0] for r in rows]), method="analytic",
                         meta={"rows": "per world", "source": "PlantParams.junction (analytic)"})

junction_table_from_plant_params = assembly_junction_table_from_plant


# Report-only derived efficiency dlambda/dV (m/V) at reverse voltage v - (lambda/n_g)*fill*d(dneff)/dV.
# in LUT mode the efficiency eff_at_0v_pm_per_v is derived from the table, not given.
# Central difference over +-dv (V).
def physics_junction_tuning_efficiency(
    table: JunctionTable,  # table = table (mixed units) - voltage-dependent junction properties - type JunctionTable
    v: ArrayLike,  # v = V (V) - voltage at the device - type array-like, scalar or shape matching the voltage sweep
    fill: float,  # fill = f (1) - active junction share of the ring circumference - type float scalar
    lambda_m: float,  # lambda_m = lambda (m) - reference resonance wavelength - type float scalar
    n_g: float,  # n_g = n_g (1) - ring group index - type float scalar
    row: int = 0,  # row = b (1) - world row in the junction table - type int scalar
    dv: float = 1e-3,  # dv = delta_V (V) - voltage offset on either side of the evaluation point - type float scalar
) -> (
    np.float64 | NDArray[np.float64]  # return = dlambda/dV (m/V) - local resonance tuning slope - type float64 scalar or float64 ndarray, shape broadcast from sweep inputs
):
    v = np.asarray(v, dtype=np.float64)
    # difference the two neighboring index values to estimate the local wavelength tuning slope.
    hi = np.interp(v + dv, table.v_reverse_v, table.dneff[row])
    # interpolate the index shift one voltage increment below the operating point.
    lo = np.interp(v - dv, table.v_reverse_v, table.dneff[row])
    # the chain rule converts the centered index slope to a wavelength slope using fill times lambda over group index.
    return lambda_m / n_g * fill * (hi - lo) / (2 * dv)

junction_efficiency_m_per_v = physics_junction_tuning_efficiency


# Report-only derived relative Q_i change per volt (1/V) at reverse voltage v.
# in LUT mode dqi_dv_frac_per_v is derived from the table, not given - dQ_i/Q_i/dV = -fill * d(alpha_fca)/dV / alpha_i, since Q_i is proportional to 1/alpha_i (compact-model notes section 5.4).
# alpha_i_total_per_m is the ring's total intrinsic loss at v (1/m).
# Central difference over +-dv (V).
def physics_fractional_quality_factor_slope(
    table: JunctionTable,  # table = table (mixed units) - voltage-dependent junction properties - type JunctionTable
    v: ArrayLike,  # v = V (V) - voltage at the device - type array-like, scalar or shape matching the voltage sweep
    fill: float,  # fill = f (1) - active junction share of the ring circumference - type float scalar
    alpha_i_total_per_m: ArrayLike,  # alpha_i_total_per_m = alpha_i (1/m) - total intrinsic ring loss - type array-like, scalar or shape matching the voltage sweep
    row: int = 0,  # row = b (1) - world row in the junction table - type int scalar
    dv: float = 1e-3,  # dv = delta_V (V) - voltage offset on either side of the evaluation point - type float scalar
) -> (
    np.float64 | NDArray[np.float64]  # return = dlnQ_i/dV (1/V) - local fractional intrinsic quality-factor slope - type float64 scalar or float64 ndarray, shape broadcast from sweep inputs
):
    v = np.asarray(v, dtype=np.float64)
    # difference the two neighboring absorption values to estimate the fractional quality-factor slope.
    hi = np.interp(v + dv, table.v_reverse_v, table.alpha_fca_per_m[row])
    # interpolate the absorption coefficient one voltage increment below the operating point.
    lo = np.interp(v - dv, table.v_reverse_v, table.alpha_fca_per_m[row])
    # the fractional quality-factor slope is minus the active loss slope divided by total intrinsic loss.
    return -fill * (hi - lo) / (2 * dv) / np.asarray(alpha_i_total_per_m, dtype=np.float64)

junction_dqi_dv_frac_per_v = physics_fractional_quality_factor_slope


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
    law: str | int = "voltage",  # law = law (1) - voltage, current, power or PWM drive law - type str | int
    drive_frac: ArrayLike | None = None,  # drive_frac = u (1) - normalized drive supplied directly - type array-like, broadcast to (...) or None
    bits: int = 16,  # bits = n_bit (bits) - converter resolution - type int scalar
    pwm_bits: int = PAT2_PWM_BITS,  # pwm_bits = n_PWM (bits) - low code bits assigned to PWM timing - type int scalar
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
        rip = np.empty(flat.size)
        # PWM reserves the low bits for timing, leaving the high bits for the voltage DAC.
        nd = bits - pwm_bits if law_c == LAW_DAC_PWM else bits
        # match bit errors to the width of the active converter.
        be = packing_dac_bit_errors(bit_err_lsb, 1, 1, nd, "bit_err_lsb")[0]
        physics_heater_drive_target_row(flat, law_c, bits, pwm_bits, be, np.atleast_1d(np.asarray(inl_bow_lsb, float)), 0, 0, 1,
                          u, rip)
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

heater_steady_state = solver_static_heater_balance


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

heater_gain_w_per_code = physics_incremental_heater_gain


# compute the heater's small-signal electrothermal loop gain.
# when no temperature rise is supplied, use R_th,H*P_H.
# current drive gives L=alpha*R_th,H*P_H/(1+alpha*(T_H-T_0)).
# voltage and dac_pwm give the negative of that value, and regulated power gives zero.
# the closed-loop static gain multiplier is 1/(1-L).
# with current drive and self-heating alone, that multiplier is exactly 1+alpha*R_th,H*P_H.
def physics_electrothermal_loop_gain(
    law: str | int,  # law = law (1) - voltage, current, power or PWM drive law - type str | int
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
    return -mag

electrothermal_loop_gain = physics_electrothermal_loop_gain


# find the static gain change caused by electrothermal feedback.
def physics_static_feedback_gain_factor(
    loop_gain: ArrayLike,  # loop_gain = L_ET (1) - small-signal electrothermal loop gain - type array-like, broadcast to (...)
) -> (
    float | NDArray[np.float64]  # return = G/G_0 (1) - static gain relative to fixed resistance at the broadcast input shape - type float | NDArray[np.float64]
):
    # closing the thermal loop gives gain equal to one plus loop gain times that same closed gain.
    return 1.0 / (1.0 - np.asarray(loop_gain, dtype=np.float64))

closed_loop_gain_factor = physics_static_feedback_gain_factor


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

compliance_headroom_v = physics_compliance_voltage_margin


# compute steady peak-to-peak temperature ripple from a PWM power waveform.
# each pole contributes r_j*Delta_P*(1-exp(-D*T_PWM/tau_j))*(1-exp(-(1-D)*T_PWM/tau_j))/(1-exp(-T_PWM/tau_j)).
# for positive residues, all poles peak at the falling edge, so their ripples add.
# compare the thermal time constants with the PAT-2 period of 2.56 us.
# axes - F = filter poles.
def physics_periodic_temperature_swing(
    delta_p_w: float,  # delta_p_w = delta_P (W) - difference between high and low heater power - type float scalar
    duty: float,  # duty = D (1) - high fraction of the PWM period - type float scalar
    period_s: float,  # period_s = T_PWM (s) - PWM period - type float scalar
    residues_k_per_w: ArrayLike,  # residues_k_per_w = r_j (K/W) - thermal resistance of each relaxation pole - type array-like, broadcast to (F,)
    taus_s: ArrayLike,  # taus_s = tau_j (s) - time constant of each thermal pole - type array-like, broadcast to (F,)
) -> (
    float  # return = delta_T_pp (K) - steady peak-to-peak temperature swing - type float scalar
):
    # r is the vector of steady temperature gains per watt for the thermal lags.
    r = np.atleast_1d(np.asarray(residues_k_per_w, float))
    tau = np.atleast_1d(np.asarray(taus_s, float))
    # D is the fraction of the period with the drive high.
    D = float(duty)
    # T is the full switching period in seconds.
    T = float(period_s)
    # each pole heats during the high interval and cools during the low interval of the periodic steady state.
    pp = r * (-np.expm1(-D * T / tau)) * (-np.expm1(-(1 - D) * T / tau)) / (-np.expm1(-T / tau))
    # multiply the power excursion by the sum of the thermal paths' peak-to-peak gains.
    return float(delta_p_w) * float(np.sum(pp))

pwm_ripple_pp_k = physics_periodic_temperature_swing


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

dac_bit_errors_from_spec = physics_dac_bit_weight_errors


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

dac_transfer_curve = physics_dac_transfer_curve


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

data_activity_heat_w = physics_data_heat_at_operating_points

__all__ += [
    "physics_normalized_dac_drive",
    "physics_latch_command_row",
    "physics_delay_register_row",
    "physics_heater_drive_target_row",
    "physics_heater_drive_target",
    "physics_bias_drive_target_row",
    "physics_bias_drive_target",
    "physics_slew_and_settle_row",
    "validation_actuator_at_rest",
    "physics_settling_over_idle_ticks",
    "solver_heater_power_row",
    "physics_apply_supply_limits",
    "physics_heater_tick_row",
    "physics_heater_bank_tick",
    "physics_bias_tick_row",
    "physics_bias_bank_tick",
    "physics_binary_voltage_levels_row",
    "physics_binary_voltage_levels",
    "helper_voltage_interval_index",
    "physics_junction_properties_row",
    "physics_junction_properties",
    "physics_effective_swing_capacitance_row",
    "physics_effective_swing_capacitance",
    "physics_switching_heat_row",
    "physics_switching_heat",
    "io_load_junction_table",
    "physics_depletion_wavelength_shift",
    "assembly_analytic_junction_table",
    "assembly_junction_table_from_ring",
    "assembly_junction_table_from_plant",
    "physics_junction_tuning_efficiency",
    "physics_fractional_quality_factor_slope",
    "solver_static_heater_balance",
    "physics_incremental_heater_gain",
    "physics_electrothermal_loop_gain",
    "physics_static_feedback_gain_factor",
    "physics_compliance_voltage_margin",
    "physics_periodic_temperature_swing",
    "physics_dac_bit_weight_errors",
    "physics_dac_transfer_curve",
    "physics_data_heat_at_operating_points",
]
