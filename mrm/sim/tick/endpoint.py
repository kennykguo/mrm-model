# Use the end-of-step optical and thermal state to update the trace and scoring windows.
from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

from mrm.sim.metrics import packing_accumulate_world_scores, packing_record_step
from mrm.sim.tick.layout import (
    KParams,
    KState,
    RB_POPPED,
    RB_WRONG,
    RF_BER,
    RF_BITS,
    RF_DET,
    RF_HE_P,
    RF_ORACLE,
    RF_ORACLE_UNR,
    RF_P_ABS,
    RI_HE_REG,
    RI_ORDER,
    TR_I_MON,
    TR_ORACLE,
    TR_RELOMA,
    WI_ORACLE_NEXT,
)
from mrm.sim.tick.oracle import (
    _physics_scan_ring_modulation,
)
from mrm.sim.tick.truth import (
    _physics_evaluate_world_truth,
)


# score one world at the end of a plant interval and add selected truth signals to the trace.
# axes - N = rings, L = laser lines, C = ring phase parameters, A = laser fields, T = truth fields.
# axes - F = floating-point ring fields, I = integer ring fields, B = Boolean ring fields, Z = packed float slots, J = packed integer slots.
@njit(cache=True, _nrt=False)
def io_record_world_endpoint(
    n_r: int,  # n_r = n_r (1) - number of physical rings - type int
    n_l: int,  # n_l = n_l (1) - number of laser lines - type int
    ring_float: NDArray[np.float64],  # ring_float = ring_float (mixed units) - ring optical, thermal, electrical and scoring fields - type float64 ndarray, shape (F, N)
    ring_int: NDArray[np.int64],  # ring_int = ring_int (mixed units) - ring orders, assigned lines and heater registers - type int64 ndarray, shape (I, N)
    ring_bool: NDArray[np.bool_],  # ring_bool = ring_bool (1) - ring flags including wrong-line and heater command-latch events - type bool ndarray, shape (B, N)
    truth: NDArray[np.float64],  # truth = y (mixed units) - true endpoint values for recording and scoring - type float64 ndarray, shape (T, N)
    line_float: NDArray[np.float64],  # line_float = line_float (mixed units) - laser wavelengths and incident chip powers - type float64 ndarray, shape (A, L)
    S: KState,  # S = s (mixed units) - mutable trace, scoring and oracle workspaces - type KState
    b: int,  # b = b (1) - index of this simulated world - type int
    t_base_end: float,  # t_base_end = T_base (K) - base temperature including XPU rise at interval end - type float
    packed_f: NDArray[np.float64],  # packed_f = packed_f (mixed units) - mutable optical tables and solver workspace - type float64 ndarray, shape (Z,)
    packed_i: NDArray[np.int64],  # packed_i = packed_i (1) - optical dimensions and offsets in the packed float row - type int64 ndarray, shape (J,)
    P: KParams,  # P = P (1) - plant parameters including scoring rules, trace selection and oracle period - type KParams
    ring_phase: NDArray[np.float64],  # ring_phase = ring_phase (mixed units) - cold phase parameters for each ring - type float64 ndarray, shape (N, C)
    junction: NDArray[np.float64],  # junction = junction (mixed units) - resonance shifts, capacitances and resistances for both voltage levels - type float64 ndarray, shape (3, N, 2)
    fwhm_b: NDArray[np.float64],  # fwhm_b = fwhm_b (Hz) - frequency linewidth for each ring - type float64 ndarray, shape (N,)
    rec_db: bool,  # rec_db = record_db (1) - whether trace selection needs decibel-valued optical outputs - type bool
    last_step: bool,  # last_step = final (1) - whether this endpoint is returned from the world block - type bool
    truth_ws: NDArray[np.float64],  # truth_ws = work (mixed units) - temporary rows for batched resonance inversion - type float64 ndarray, shape (3, N)
    k: int,  # k = k (ticks) - first plant tick in the scored interval - type int
    h: int,  # h = h (ticks) - number of plant ticks represented by this endpoint - type int
    world_int: NDArray[np.int64],  # world_int = w (mixed units) - world counters including the next oracle tick - type int64 ndarray, variable length
) -> None:  # return = None (1) - updates endpoint truth, accumulated scores, oracle state and configured trace buffers - type None
    # derive the true endpoint optics before scoring, including decibel outputs when the trace or final snapshot needs them.
    _physics_evaluate_world_truth(
        n_r,
        n_l,
        ring_float,
        ring_int,
        ring_bool,
        truth,
        line_float,
        S.truth_line[b],
        t_base_end,
        packed_f,
        packed_i,
        P.mo_pw[b],
        P.mo_pr[b],
        ring_phase,
        junction,
        fwhm_b,
        P.wrong_window,
        P.assign_mode,
        rec_db or last_step,
        True,
        truth_ws,
    )
    # refresh the ideal reference when this interval includes the next scheduled oracle tick.
    if P.oracle_on != 0 and k + h > world_int[WI_ORACLE_NEXT]:
        _physics_scan_ring_modulation(
            n_r,
            ring_float,
            ring_int,
            packed_f,
            packed_i,
            S.oracle_phi[b],
            S.oracle_k2t[b],
            S.oracle_k2d[b],
            S.oracle_amp[b],
            S.oracle_trt[b],
            S.oracle_psi[b],
            S.oracle_res0[b],
            S.oracle_res1[b],
            S.oracle_cw[b],
            S.oracle_fw[b],
            line_float,
            ring_phase,
            junction,
            fwhm_b,
            P.z_opt_self[b],
            P.lock_ref_mode,
            S.m_ref[b],
        )
        # place the next reference evaluation one configured period after this interval’s start.
        world_int[WI_ORACLE_NEXT] = k + P.oracle_period
        # expose the newly calculated ideal modulation in each ring’s traceable truth row.
        for n in range(n_r):
            truth[TR_ORACLE, n] = ring_float[RF_ORACLE, n]
    # score the endpoint over its h ticks using the current oracle and assigned resonance order.
    packing_accumulate_world_scores(
        k,
        h,
        P.mp_f,
        P.mp_i,
        ring_float[RF_DET],
        S.m_ref[b],
        ring_int[RI_ORDER],
        ring_bool[RB_WRONG],
        truth[TR_RELOMA],
        ring_float[RF_ORACLE],
        ring_float[RF_ORACLE_UNR],
        ring_float[RF_HE_P],
        ring_float[RF_P_ABS],
        ring_int[RI_HE_REG],
        ring_bool[RB_POPPED],
        ring_float[RF_BER],
        ring_float[RF_BITS],
        S.m_af[b],
        S.m_ai[b],
        S.m_hist[b],
        S.m_runhist[b],
        truth[TR_I_MON],
    )
    # consumed bit counts must start from zero for the next scoring interval.
    for n in range(n_r):
        ring_float[RF_BITS, n] = 0.0
    # record only when the experiment requested at least one trace signal.
    if P.rec_i.shape[0] > 0:
        packing_record_step(h, truth, P.rec_i, S.rec_acc[b], S.rec_cnt[b], S.rec_idx[b], S.trace[b])
