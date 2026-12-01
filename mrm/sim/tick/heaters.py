# Convert the latched heater request into supply-limited electrical power for this interval.
from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

from mrm.plant import electrical
from mrm.sim.tick.layout import (
    KParams,
    R8_HE_FLAGS,
    R8_HE_HAS,
    RB_VAL_H,
    RF_HE_G,
    RF_HE_I,
    RF_HE_P,
    RF_HE_R,
    RF_HE_TPRE,
    RF_HE_UAVG,
    RF_HE_UT,
    RF_HE_V,
    RF_HE_YO,
    RF_HE_YS,
    RI_HE_ADD,
    RI_HE_CMD,
    RI_HE_CODE,
    RI_HE_EFF,
    RI_HE_LAST,
    RI_HE_PEND,
    RI_HE_REG,
    RI_HE_TCODE,
    WF_HE_SCALE,
)
from mrm.sim.tick.views import (
    _helper_world_row,
)


# advance the heater DACs and apply the available supply power to each thermal source.
# axes - N = rings, I = integer state rows, V = Boolean state rows, H = byte state rows, F = floating-point state rows.
# axes - D = FIFO depth, R = one shared row or one row per ring, K = DAC bits, W = world fields, Q = thermal sources.
@njit(cache=True, _nrt=False)
def physics_apply_heater_drive(
    ring_int: NDArray[np.int64],  # ring_int = i (mixed units) - commands, registers, and delayed codes - type int64 ndarray, shape (I, N)
    ring_bool: NDArray[np.bool_],  # ring_bool = v (1) - command-valid flags - type bool ndarray, shape (V, N)
    ring_int8: NDArray[np.int8],  # ring_int8 = s (1) - pending-write and heater-solver flags - type int8 ndarray, shape (H, N)
    k: int,  # k = k (ticks) - current plant tick - type int
    P: KParams,  # P = p (mixed units) - compiled plant configuration - type KParams
    n_r: int,  # n_r = N (1) - number of rings in this world - type int
    fact: NDArray[np.int64],  # fact = a (codes) - fast controller offsets for heaters followed by biases - type int64 ndarray, length twice N
    he_fifo: NDArray[np.int64],  # he_fifo = q (codes) - delayed heater register writes - type int64 ndarray, shape (N, D)
    he_lat: int,  # he_lat = d (ticks) - heater latency including thermal transport - type int
    he_full: int,  # he_full = c_max (codes) - largest representable DAC code - type int
    he_bit_err: NDArray[np.float64],  # he_bit_err = epsilon (LSB) - heater DAC bit-weight errors - type float64 ndarray, shape (R, K)
    he_bow: NDArray[np.float64],  # he_bow = bow (LSB) - heater DAC midscale nonlinearity - type float64 ndarray, shape (R,)
    ring_float: NDArray[np.float64],  # ring_float = y (mixed units) - heater dynamics, temperature, voltage, current and power - type float64 ndarray, shape (F, N)
    he_slew: NDArray[np.float64],  # he_slew = s_max (1/s) - maximum normalized-drive slew rate - type float64 ndarray, shape (R,)
    he_settle: NDArray[np.float64],  # he_settle = tau (s) - settling time constants - type float64 ndarray, shape (R,)
    he_law: int,  # he_law = law (1) - driver mode selecting voltage, current or power - type int
    b: int,  # b = b (1) - index of this world - type int
    world_float: NDArray[np.float64],  # world_float = w (mixed units) - world state holding the common supply scale - type float64 ndarray, shape (W,)
    u0: NDArray[np.float64],  # u0 = u_0 (mixed units) - thermal source inputs at interval start, with heater slots in watts - type float64 ndarray, shape (Q,)
    u1: NDArray[np.float64],  # u1 = u_1 (mixed units) - thermal source inputs at interval end, with heater slots in watts - type float64 ndarray, shape (Q,)
) -> None:  # return = None (1) - updates heater state and writes the held source power at both endpoints - type None
    # latch commands only when the minimum DAC update interval permits a register write.
    electrical.physics_latch_command_row(
        ring_int[RI_HE_CMD],
        ring_bool[RB_VAL_H],
        ring_int[RI_HE_REG],
        ring_int[RI_HE_PEND],
        ring_int8[R8_HE_HAS],
        ring_int[RI_HE_LAST],
        k,
        P.he_min_upd,
        P.he_lo,
        P.he_hi,
    )
    # form one effective heater register value per ring.
    for n in range(n_r):
        ch = ring_int[RI_HE_REG, n]
        # the fast controller adds its correction before the delayed register write.
        if P.fast_on != 0:
            ch += fact[n]  # the fast kernel's heater offset (codes)
            # the low register limit bounds a negative fast correction.
            if ch < P.he_lo:
                ch = P.he_lo
            # the high register limit bounds a positive fast correction.
            elif ch > P.he_hi:
                ch = P.he_hi
        ring_int[RI_HE_EFF, n] = ch
    # the FIFO exposes the code that reached the DAC after the configured delay.
    electrical.physics_delay_register_row(ring_int[RI_HE_EFF], he_fifo, k, he_lat, ring_int[RI_HE_CODE])
    # account for each ring’s fault and its fixed DAC transfer curve.
    for n in range(n_r):
        add = ring_int[RI_HE_ADD, n]
        # apply the glitch at the converter output, after the register delay.
        if add != 0:
            # add the signed fault offset in code units.
            ch = ring_int[RI_HE_CODE, n] + add
            # saturate a faulted code to the physical converter range.
            ring_int[RI_HE_CODE, n] = 0 if ch < 0 else (he_full if ch > he_full else ch)
        # each DAC code has a fixed transfer for this ring.
        ch = ring_int[RI_HE_CODE, n]
        # fixed bit weights and bow give the same drive whenever the DAC code repeats.
        if ch != ring_int[RI_HE_TCODE, n]:
            ring_int[RI_HE_TCODE, n] = ch
            ut = electrical.physics_normalized_dac_drive(
                ch,
                P.he_bits,
                he_bit_err[electrical.helper_shared_axis_index(he_bit_err, n)],
                he_bow[electrical.helper_shared_axis_index(he_bow, n)],
            )
            ring_float[RF_HE_UT, n] = ut
    # slew and settling determine the average normalized drive during this tick.
    electrical.physics_slew_and_settle_row(
        ring_float[RF_HE_UT],
        ring_float[RF_HE_YS],
        ring_float[RF_HE_YO],
        he_slew,
        he_settle,
        P.dt,
        ring_float[RF_HE_UAVG],
    )
    # the new heater solve reports limiting conditions separately for each ring.
    for n in range(n_r):
        # clear the previous tick’s diagnostics before solving for current and power.
        ring_int8[R8_HE_FLAGS, n] = 0
    # an unsolvable heater drive raises here, before its power can enter the thermal update.
    electrical.solver_heater_power_row(
        ring_float[RF_HE_UAVG],
        he_law,
        ring_float[RF_HE_TPRE],
        ring_float[RF_HE_G],
        _helper_world_row(P.he_r0, b),
        _helper_world_row(P.he_alpha, b),
        _helper_world_row(P.he_t0, b),
        _helper_world_row(P.he_vfs, b),
        _helper_world_row(P.he_ifs, b),
        _helper_world_row(P.he_pfs, b),
        _helper_world_row(P.he_vcomp, b),
        ring_float[RF_HE_P],
        ring_float[RF_HE_V],
        ring_float[RF_HE_I],
        ring_float[RF_HE_R],
        ring_int8[R8_HE_FLAGS],
    )
    # enforce the shared current and power budgets before depositing heat.
    world_float[WF_HE_SCALE] = electrical.physics_apply_supply_limits(
        ring_float[RF_HE_P],
        ring_float[RF_HE_V],
        ring_float[RF_HE_I],
        _helper_world_row(P.he_pmax, b),
        _helper_world_row(P.he_imax, b),
        ring_int8[R8_HE_FLAGS],
    )
    # hold each ring’s interval-average power constant between the two thermal endpoints.
    for n in range(n_r):
        # map the ring to its heater heat source.
        s_heater = P.th_heater_src[n]
        u0[s_heater] = ring_float[RF_HE_P, n]
        u1[s_heater] = ring_float[RF_HE_P, n]
