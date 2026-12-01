# Use the end-of-step optical and thermal state to update the trace and scoring windows.
from __future__ import annotations

from numba import njit

from mrm.sim.metrics import packing_accumulate_world_scores, packing_record_step
from mrm.sim.tick.layout import (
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
    _oracle_a,
)
from mrm.sim.tick.truth import (
    _truth_a,
)


# Use the end-of-step optical and thermal state to update the trace and scoring windows.
@njit(cache=True, _nrt=False)
def io_record_world_endpoint(
    n_r, n_l, ring_float, ring_int, ring_bool, truth, line_float, S, b, t_base_end, packed_f, packed_i,
    P, ring_phase, junction, fwhm_b, rec_db, last_step, truth_ws, k, h, world_int,
):
    # 16. [truth] truth of the state at k + h
    _truth_a(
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
    # 16. [oracle] oracle (on its period)
    if P.oracle_on != 0 and k + h > world_int[WI_ORACLE_NEXT]:
        _oracle_a(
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
        world_int[WI_ORACLE_NEXT] = k + P.oracle_period
        for n in range(n_r):
            truth[TR_ORACLE, n] = ring_float[RF_ORACLE, n]
    # 16. [metrics] metrics and records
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
    for n in range(n_r):
        ring_float[RF_BITS, n] = 0.0
    if P.rec_i.shape[0] > 0:
        packing_record_step(h, truth, P.rec_i, S.rec_acc[b], S.rec_cnt[b], S.rec_idx[b], S.trace[b])
