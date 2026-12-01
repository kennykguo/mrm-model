# Advance the bias converter from its delayed command to the mean and final voltage.
from __future__ import annotations

from numpy.typing import NDArray
from numba import njit
import numpy as np
from mrm.plant.drive.registers import (
    helper_shared_axis_index, physics_bias_drive_target_row, physics_delay_register_row,
    physics_latch_command_row, physics_slew_and_settle_row,
)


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
