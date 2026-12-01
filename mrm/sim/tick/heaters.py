# Convert the latched heater request into supply-limited electrical power for this interval.
from __future__ import annotations

from numba import njit

from mrm.plant import electrical
from mrm.sim.tick.layout import (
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
    _world_row,
)


# Convert the latched heater request into supply-limited electrical power for this interval.
@njit(cache=True, _nrt=False)
def physics_apply_heater_drive(
    ring_int, ring_bool, ring_int8, k, P, n_r, fact, he_fifo, he_lat, he_full, he_bit_err, he_bow,
    ring_float, he_slew, he_settle, he_law, b, world_float, u0, u1,
):
    # 13.
    # [heater] heater DAC path, as mrm.plant.electrical.physics_heater_tick_row - the fast-kernel offset is added to the latched register before the latency FIFO and clipped to [code_min, code_max].
    # the dac_glitch code offset comes after the FIFO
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
    for n in range(n_r):
        ch = ring_int[RI_HE_REG, n]
        if P.fast_on != 0:
            ch += fact[n]  # the fast kernel's heater offset (codes)
            if ch < P.he_lo:
                ch = P.he_lo
            elif ch > P.he_hi:
                ch = P.he_hi
        ring_int[RI_HE_EFF, n] = ch
    electrical.physics_delay_register_row(ring_int[RI_HE_EFF], he_fifo, k, he_lat, ring_int[RI_HE_CODE])
    for n in range(n_r):
        add = ring_int[RI_HE_ADD, n]
        if add != 0:
            ch = ring_int[RI_HE_CODE, n] + add
            ring_int[RI_HE_CODE, n] = 0 if ch < 0 else (he_full if ch > he_full else ch)
        # each DAC code has a fixed transfer for this ring.
        ch = ring_int[RI_HE_CODE, n]
        if ch != ring_int[RI_HE_TCODE, n]:
            ring_int[RI_HE_TCODE, n] = ch
            ut = electrical.physics_normalized_dac_drive(
                ch,
                P.he_bits,
                he_bit_err[electrical.helper_shared_axis_index(he_bit_err, n)],
                he_bow[electrical.helper_shared_axis_index(he_bow, n)],
            )
            ring_float[RF_HE_UT, n] = ut
    electrical.physics_slew_and_settle_row(
        ring_float[RF_HE_UT],
        ring_float[RF_HE_YS],
        ring_float[RF_HE_YO],
        he_slew,
        he_settle,
        P.dt,
        ring_float[RF_HE_UAVG],
    )
    for n in range(n_r):
        ring_int8[R8_HE_FLAGS, n] = 0
    # an unsolvable heater drive raises here, before its power can enter the thermal update.
    electrical.solver_heater_power_row(
        ring_float[RF_HE_UAVG],
        he_law,
        ring_float[RF_HE_TPRE],
        ring_float[RF_HE_G],
        _world_row(P.he_r0, b),
        _world_row(P.he_alpha, b),
        _world_row(P.he_t0, b),
        _world_row(P.he_vfs, b),
        _world_row(P.he_ifs, b),
        _world_row(P.he_pfs, b),
        _world_row(P.he_vcomp, b),
        ring_float[RF_HE_P],
        ring_float[RF_HE_V],
        ring_float[RF_HE_I],
        ring_float[RF_HE_R],
        ring_int8[R8_HE_FLAGS],
    )
    world_float[WF_HE_SCALE] = electrical.physics_apply_supply_limits(
        ring_float[RF_HE_P],
        ring_float[RF_HE_V],
        ring_float[RF_HE_I],
        _world_row(P.he_pmax, b),
        _world_row(P.he_imax, b),
        ring_int8[R8_HE_FLAGS],
    )
    for n in range(n_r):
        s_heater = P.th_heater_src[n]
        u0[s_heater] = ring_float[RF_HE_P, n]
        u1[s_heater] = ring_float[RF_HE_P, n]
