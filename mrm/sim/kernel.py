# Run independent worlds on a thread pool and return the number of plant ticks each completed.
# For the order of events inside a tick, read mrm/sim/tick/timeline.py.
# mrm/sim/tick/world.py prepares the state views for each world.
# A Python controller receives an observation at an edge and resumes the plant after supplying its command.
# A compiled controller processes the same packet inside the world loop. Open-loop runs issue no commands.
# Named row indices are available here for callers inspecting a plant's state.
from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numba as nb
import numpy as np
from numba import njit, types
from numpy.typing import NDArray

from mrm.sim.tick.absorption import (
    physics_commit_optical_power_for_tick,
    physics_trial_absorption_for_tick,
)
from mrm.sim.tick.charge import (
    physics_integrated_charge_table,
    physics_swing_capacitance_row,
)
from mrm.sim.tick.delivery import (
    _io_sync_held_command_a,
    io_release_world_observation,
)
from mrm.sim.tick.drive import (
    physics_prepare_ring_drive,
)
from mrm.sim.tick.endpoint import (
    io_record_world_endpoint,
)
from mrm.sim.tick.heat_paths import (
    _helper_find_dead_sources,
    _assembly_lag_lists,
    _assembly_lag_pair_tables,
    _helper_live_lags,
    _packing_lag_coefs,
    _packing_source_inputs,
    _physics_thermal_gains,
)
from mrm.sim.tick.heat_step import (
    _solver_coupled_temperatures_for_tick,
)
from mrm.sim.tick.heaters import (
    physics_apply_heater_drive,
)
from mrm.sim.tick.inputs import (
    io_apply_world_inputs,
)
from mrm.sim.tick.layout import (
    _JUNCTION_C,
    _JUNCTION_RS,
    _JUNCTION_SHIFT,
    _LAYOUT_SIG,
    _LF_NAMES,
    _R8_NAMES,
    _RB_NAMES,
    _RF_NAMES,
    _RI_NAMES,
    _TWO_PI,
    _WF_NAMES,
    _WI_NAMES,
    LF,
    LF_DF,
    LF_EN,
    LF_EN_B,
    LF_F,
    LF_LAM,
    LF_P,
    LF_PCHIP,
    LF_PDB_KEY,
    LF_PDB_POW,
    LF_PS,
    LF_TUNE_HZ,
    MODE_COMPILED,
    MODE_OPEN,
    MODE_PYTHON,
    NLF,
    NR8,
    NRB,
    NRF,
    NRI,
    NWF,
    NWI,
    POLICY_AUTO,
    POLICY_FIXED,
    R8,
    R8_BI_HAS,
    R8_DP_NEW,
    R8_FAULT,
    R8_HE_FLAGS,
    R8_HE_HAS,
    R8_JFLAGS,
    R8_LFLAGS,
    R8_MO_SAMPLED,
    R8_RB_SAMPLED,
    RB,
    RB_DP_ON,
    RB_ERR_NEW,
    RB_ERR_VALID,
    RB_MO_NEW,
    RB_MO_OVER,
    RB_MO_VALID,
    RB_POPPED,
    RB_RB_NEW,
    RB_VAL_B,
    RB_VAL_H,
    RB_WRONG,
    RF,
    RF_BER,
    RF_BI_HOLD,
    RF_BI_VAVG,
    RF_BI_VEND,
    RF_BI_VT,
    RF_BI_VT0,
    RF_BI_YO,
    RF_BI_YS,
    RF_BIAS_V,
    RF_BITS,
    RF_BOFF,
    RF_CJ,
    RF_D2P,
    RF_DENS,
    RF_DET,
    RF_DP_LAM,
    RF_DPDT,
    RF_EN,
    RF_GLITCH,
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
    RF_I_DARK,
    RF_LAMRES_PREV,
    RF_MU0,
    RF_MU1,
    RF_OMA,
    RF_ORACLE,
    RF_ORACLE_UNR,
    RF_P_ABS,
    RF_P_BG,
    RF_P_NEW,
    RF_P_PD,
    RF_P_PREV,
    RF_PABS_PREV,
    RF_PBG_PREV,
    RF_PD,
    RF_PJ,
    RF_PMAX,
    RF_PPD_PREV,
    RF_RHO,
    RF_RS,
    RF_SIG0,
    RF_SIG1,
    RF_SWING,
    RF_SWING_V,
    RF_T_ADC,
    RF_T_BRANCH,
    RF_T_HEATER,
    RF_T_NEW,
    RF_T_PD,
    RF_T_RING,
    RF_T_SENS_PREV,
    RF_TD,
    RF_TPD_PREV,
    RF_V_HI,
    RF_V_LO,
    RI,
    RI_ASSIGN,
    RI_BI_CMD,
    RI_BI_CODE,
    RI_BI_EFF,
    RI_BI_LAST,
    RI_BI_PEND,
    RI_BI_REG,
    RI_BI_TCODE,
    RI_BS_A0,
    RI_BS_A1,
    RI_BS_ABOVE,
    RI_BS_N1,
    RI_BS_THR,
    RI_DECL,
    RI_DP_BITPOS,
    RI_DP_BITS,
    RI_DP_ERR,
    RI_DP_N1,
    RI_DP_NB,
    RI_DP_ONES,
    RI_FAST_SEEN,
    RI_HE_ADD,
    RI_HE_CMD,
    RI_HE_CODE,
    RI_HE_EFF,
    RI_HE_LAST,
    RI_HE_PEND,
    RI_HE_REG,
    RI_HE_TCODE,
    RI_LINE_ON,
    RI_MO_COUNT,
    RI_MO_LATEST,
    RI_N_ITER,
    RI_ORDER,
    RI_PGA,
    RI_RB_I,
    RI_RB_V,
    STEP_FT,
    STEP_SIG,
    TR_BER,
    TR_BIAS,
    TR_CODE,
    TR_DECL,
    TR_DET,
    TR_DET_HW,
    TR_ER,
    TR_I_MON,
    TR_IL,
    TR_LAM_RES,
    TR_LINE_ON,
    TR_MON_CODE,
    TR_OMA,
    TR_ORACLE,
    TR_ORDER,
    TR_P_ABS,
    TR_P_DROP,
    TR_P_HEATER,
    TR_P_IN,
    TR_RELOMA,
    TR_T_BASE,
    TR_T_HEATER,
    TR_T_PD,
    TR_T_RING,
    WF,
    WF_BI_SCALE,
    WF_HE_SCALE,
    WF_LOSS_KEY,
    WF_LOSS_VAL,
    WF_RAMP,
    WF_RATE,
    WF_T_BASE0,
    WF_T_BASE1,
    WI,
    WI_BS_NEW,
    WI_CTRL_RESET,
    WI_CTRL_RESET_PREV,
    WI_EDGE_IDX,
    WI_EDGE_NEXT,
    WI_ERR_LOST,
    WI_FAST_CALLS,
    WI_K_RESET,
    WI_LAST_H,
    WI_MON_FIFO_LOST,
    WI_MON_LOST,
    WI_N_FAIL,
    WI_N_SUBSTEPS,
    WI_N_TICKS,
    WI_ORACLE_NEXT,
    WI_PENDING_EDGE,
    WI_PIPE_OVER,
    WI_RB_LOST,
    WI_SAT_FIRST_ELEM,
    WI_SAT_FIRST_TICK,
    WI_SAT_FIRST_VAL,
    WI_SAT_TOTAL,
    WI_SH_ITER,
    WI_SUB_H_MAX,
    WI_TEMP_LOST,
    KParams,
    KState,
    _as_unsigned_array_index,
    _cache_layout_signature,
    helper_null_controller_step,
)
from mrm.sim.tick.optical_state import (
    E_FWHM,
    E_LAM,
    E_THRU,
    N_EXT,
    cache_update_laser_wavelengths,
    solver_cold_phase_coordinate,
    physics_shifted_phase_sensitivity,
    packing_extend_self_heating_rows,
    physics_resonance_detuning,
)
from mrm.sim.tick.oracle import (
    _physics_record_oracle_for_world,
)
from mrm.sim.tick.self_heating import (
    _solver_ring_temperature_for_tick,
)
from mrm.sim.tick.sensors import (
    io_sample_world_sensors,
)
from mrm.sim.tick.step_length import (
    _helper_auto_substep_a,
)
from mrm.sim.tick.timeline import (
    _physics_advance_world_steps,
)
from mrm.sim.tick.truth import (
    _physics_evaluate_world_truth,
    physics_record_world_truth,
)
from mrm.sim.tick.views import (
    _assembly_world_scenario_values,
    _helper_world_row,
)
from mrm.sim.tick.world import (
    _physics_advance_world_block,
)

__all__ = [
    'E_FWHM',
    'E_LAM',
    'E_THRU',
    'KParams',
    'KState',
    'LF',
    'LF_DF',
    'LF_EN',
    'LF_EN_B',
    'LF_F',
    'LF_LAM',
    'LF_P',
    'LF_PCHIP',
    'LF_PDB_KEY',
    'LF_PDB_POW',
    'LF_PS',
    'LF_TUNE_HZ',
    'MODE_COMPILED',
    'MODE_OPEN',
    'MODE_PYTHON',
    'NLF',
    'NR8',
    'NRB',
    'NRF',
    'NRI',
    'NWF',
    'NWI',
    'N_EXT',
    'POLICY_AUTO',
    'POLICY_FIXED',
    'R8',
    'R8_BI_HAS',
    'R8_DP_NEW',
    'R8_FAULT',
    'R8_HE_FLAGS',
    'R8_HE_HAS',
    'R8_JFLAGS',
    'R8_LFLAGS',
    'R8_MO_SAMPLED',
    'R8_RB_SAMPLED',
    'RB',
    'RB_DP_ON',
    'RB_ERR_NEW',
    'RB_ERR_VALID',
    'RB_MO_NEW',
    'RB_MO_OVER',
    'RB_MO_VALID',
    'RB_POPPED',
    'RB_RB_NEW',
    'RB_VAL_B',
    'RB_VAL_H',
    'RB_WRONG',
    'RF',
    'RF_BER',
    'RF_BIAS_V',
    'RF_BITS',
    'RF_BI_HOLD',
    'RF_BI_VAVG',
    'RF_BI_VEND',
    'RF_BI_VT',
    'RF_BI_VT0',
    'RF_BI_YO',
    'RF_BI_YS',
    'RF_BOFF',
    'RF_CJ',
    'RF_D2P',
    'RF_DENS',
    'RF_DET',
    'RF_DPDT',
    'RF_DP_LAM',
    'RF_EN',
    'RF_GLITCH',
    'RF_HE_G',
    'RF_HE_I',
    'RF_HE_P',
    'RF_HE_R',
    'RF_HE_TPRE',
    'RF_HE_UAVG',
    'RF_HE_UT',
    'RF_HE_V',
    'RF_HE_YO',
    'RF_HE_YS',
    'RF_I_DARK',
    'RF_LAMRES_PREV',
    'RF_MU0',
    'RF_MU1',
    'RF_OMA',
    'RF_ORACLE',
    'RF_ORACLE_UNR',
    'RF_PABS_PREV',
    'RF_PBG_PREV',
    'RF_PD',
    'RF_PJ',
    'RF_PMAX',
    'RF_PPD_PREV',
    'RF_P_ABS',
    'RF_P_BG',
    'RF_P_NEW',
    'RF_P_PD',
    'RF_P_PREV',
    'RF_RHO',
    'RF_RS',
    'RF_SIG0',
    'RF_SIG1',
    'RF_SWING',
    'RF_SWING_V',
    'RF_TD',
    'RF_TPD_PREV',
    'RF_T_ADC',
    'RF_T_BRANCH',
    'RF_T_HEATER',
    'RF_T_NEW',
    'RF_T_PD',
    'RF_T_RING',
    'RF_T_SENS_PREV',
    'RF_V_HI',
    'RF_V_LO',
    'RI',
    'RI_ASSIGN',
    'RI_BI_CMD',
    'RI_BI_CODE',
    'RI_BI_EFF',
    'RI_BI_LAST',
    'RI_BI_PEND',
    'RI_BI_REG',
    'RI_BI_TCODE',
    'RI_BS_A0',
    'RI_BS_A1',
    'RI_BS_ABOVE',
    'RI_BS_N1',
    'RI_BS_THR',
    'RI_DECL',
    'RI_DP_BITPOS',
    'RI_DP_BITS',
    'RI_DP_ERR',
    'RI_DP_N1',
    'RI_DP_NB',
    'RI_DP_ONES',
    'RI_FAST_SEEN',
    'RI_HE_ADD',
    'RI_HE_CMD',
    'RI_HE_CODE',
    'RI_HE_EFF',
    'RI_HE_LAST',
    'RI_HE_PEND',
    'RI_HE_REG',
    'RI_HE_TCODE',
    'RI_LINE_ON',
    'RI_MO_COUNT',
    'RI_MO_LATEST',
    'RI_N_ITER',
    'RI_ORDER',
    'RI_PGA',
    'RI_RB_I',
    'RI_RB_V',
    'STEP_FT',
    'STEP_SIG',
    'TR_BER',
    'TR_BIAS',
    'TR_CODE',
    'TR_DECL',
    'TR_DET',
    'TR_DET_HW',
    'TR_ER',
    'TR_IL',
    'TR_I_MON',
    'TR_LAM_RES',
    'TR_LINE_ON',
    'TR_MON_CODE',
    'TR_OMA',
    'TR_ORACLE',
    'TR_ORDER',
    'TR_P_ABS',
    'TR_P_DROP',
    'TR_P_HEATER',
    'TR_P_IN',
    'TR_RELOMA',
    'TR_T_BASE',
    'TR_T_HEATER',
    'TR_T_PD',
    'TR_T_RING',
    'WF',
    'WF_BI_SCALE',
    'WF_HE_SCALE',
    'WF_LOSS_KEY',
    'WF_LOSS_VAL',
    'WF_RAMP',
    'WF_RATE',
    'WF_T_BASE0',
    'WF_T_BASE1',
    'WI',
    'WI_BS_NEW',
    'WI_CTRL_RESET',
    'WI_CTRL_RESET_PREV',
    'WI_EDGE_IDX',
    'WI_EDGE_NEXT',
    'WI_ERR_LOST',
    'WI_FAST_CALLS',
    'WI_K_RESET',
    'WI_LAST_H',
    'WI_MON_FIFO_LOST',
    'WI_MON_LOST',
    'WI_N_FAIL',
    'WI_N_SUBSTEPS',
    'WI_N_TICKS',
    'WI_ORACLE_NEXT',
    'WI_PENDING_EDGE',
    'WI_PIPE_OVER',
    'WI_RB_LOST',
    'WI_SAT_FIRST_ELEM',
    'WI_SAT_FIRST_TICK',
    'WI_SAT_FIRST_VAL',
    'WI_SAT_TOTAL',
    'WI_SH_ITER',
    'WI_SUB_H_MAX',
    'WI_TEMP_LOST',
    '_JUNCTION_C',
    '_JUNCTION_RS',
    '_JUNCTION_SHIFT',
    '_LAYOUT_SIG',
    '_LF_NAMES',
    '_R8_NAMES',
    '_RB_NAMES',
    '_RF_NAMES',
    '_RI_NAMES',
    '_TWO_PI',
    '_WF_NAMES',
    '_WI_NAMES',
    '_as_unsigned_array_index',
    '_helper_auto_substep_a',
    '_helper_find_dead_sources',
    '_solver_coupled_temperatures_for_tick',
    '_assembly_lag_lists',
    '_assembly_lag_pair_tables',
    '_cache_layout_signature',
    '_helper_live_lags',
    '_physics_record_oracle_for_world',
    '_packing_lag_coefs',
    '_packing_source_inputs',
    '_assembly_world_scenario_values',
    '_solver_ring_temperature_for_tick',
    '_io_sync_held_command_a',
    '_physics_thermal_gains',
    '_physics_evaluate_world_truth',
    '_physics_advance_world_block',
    '_physics_advance_world_steps',
    '_helper_world_row',
    'cache_update_laser_wavelengths',
    'solver_cold_phase_coordinate',
    'physics_integrated_charge_table',
    'physics_shifted_phase_sensitivity',
    'physics_commit_optical_power_for_tick',
    'physics_trial_absorption_for_tick',
    'packing_extend_self_heating_rows',
    'assembly_world_block_runner',
    'io_apply_world_inputs',
    'io_record_world_endpoint',
    'io_sample_world_sensors',
    'helper_null_controller_step',
    'physics_apply_heater_drive',
    'physics_prepare_ring_drive',
    'io_release_world_observation',
    'physics_resonance_detuning',
    'physics_swing_capacitance_row',
    'physics_record_world_truth',
]


# run complete blocks for worlds b0 <= b < b1.
# worlds share no tick barrier or reduction, so each can advance independently.
# axes - B = worlds.
def _physics_advance_world_chunk(
    step_fn: Callable,  # step_fn = step (mixed units) - compiled controller callback typed as STEP_FT - type callable
    fast_fn: Callable,  # fast_fn = step (mixed units) - compiled fast-kernel callback typed as STEP_FT - type callable
    P: KParams,  # P = P (mixed units) - fixed run parameters - type KParams
    S: KState,  # S = S (mixed units) - mutable simulation state arrays - type KState
    k0: int,  # k0 = k_0 (ticks) - tick at which this block starts - type int scalar
    n_ticks: int,  # n_ticks = n (ticks) - requested duration of the block - type int scalar
    mode: int,  # mode = mode (1) - kernel execution mode MODE_OPEN, MODE_COMPILED or MODE_PYTHON - type int scalar
    resume: int,  # resume = resume (1) - 1 resumes a previously interrupted controller edge, otherwise 0 - type int scalar
    b0: int,  # b0 = b_0 (1) - first world of this chunk - type int scalar
    b1: int,  # b1 = b_1 (1) - world after the last world of this chunk - type int scalar
    done: NDArray[np.int64],  # done = n_done (ticks) - ticks advanced by each world, written in place - type int64 ndarray, shape (B,)
) -> None:  # return = None - write the advanced tick count of each world into done - type None
    # each world in the chunk advances its own block and records its tick count.
    for b in range(b0, b1):
        done[b] = _physics_advance_world_block(step_fn, fast_fn, b, k0, n_ticks, mode, resume, P, S)


_RUN_CHUNKS: dict = {}
_POOL = None


# return the number of numba worker threads, at least one.
def _helper_numba_thread_count() -> (
    int  # return = n_thread (1) - configured numba thread count, at least one - type int scalar
):
    from numba import config as numba_config
    return max(1, int(getattr(numba_config, "NUMBA_NUM_THREADS", 1) or 1))


# advance every world from k0 by up to n_ticks and write each world's advanced tick count into done.
# assembly_world_block_runner binds chunk and disable_jit, so callers pass the arguments from step_fn onward.
# axes - B = worlds.
def _physics_advance_world_chunks_on_pool(
    chunk: Callable,  # chunk = chunk (mixed units) - compiled or Python _physics_advance_world_chunk selected for the argument types - type callable
    disable_jit: int,  # disable_jit = NUMBA_DISABLE_JIT (1) - nonzero runs every world in one chunk on this thread - type int scalar
    step_fn: Callable,  # step_fn = step (mixed units) - compiled controller callback typed as STEP_FT - type callable
    fast_fn: Callable,  # fast_fn = step (mixed units) - compiled fast-kernel callback typed as STEP_FT - type callable
    P: KParams,  # P = P (mixed units) - fixed run parameters - type KParams
    S: KState,  # S = S (mixed units) - mutable simulation state arrays - type KState
    k0: int,  # k0 = k_0 (ticks) - tick at which this block starts - type int scalar
    n_ticks: int,  # n_ticks = n (ticks) - requested duration of the block - type int scalar
    mode: int,  # mode = mode (1) - kernel execution mode MODE_OPEN, MODE_COMPILED or MODE_PYTHON - type int scalar
    resume: int,  # resume = resume (1) - 1 resumes a previously interrupted controller edge, otherwise 0 - type int scalar
    done: NDArray[np.int64],  # done = n_done (ticks) - ticks advanced by each world, written in place - type int64 ndarray, shape (B,)
    n_threads: int | None = None,  # n_threads = n_thread (1) - optional worker thread count, or None for the numba thread count - type int scalar or None
) -> None:  # return = None - write the advanced tick count of each world into done - type None
    global _POOL
    n_worlds = done.shape[0]
    # n_threads=None uses the numba thread count, and no chunk is left without a world.
    worker_count = min(n_worlds, _helper_numba_thread_count() if n_threads is None else max(1, int(n_threads)))
    # one worker, or the uncompiled Python function, runs every world in a single chunk on this thread.
    if worker_count <= 1 or disable_jit:
        chunk(step_fn, fast_fn, P, S, np.int64(k0), np.int64(n_ticks), np.int64(mode), np.int64(resume),
              np.int64(0), np.int64(n_worlds), done)
        # the single chunk has already advanced every world, so no pool is needed.
        return
    # create or enlarge the shared thread pool when it has fewer workers than this run needs.
    if _POOL is None or _POOL._max_workers < worker_count:
        from concurrent.futures import ThreadPoolExecutor
        # the pool holds at least the numba thread count, so later runs with fewer workers reuse it.
        _POOL =ThreadPoolExecutor(max_workers=max(worker_count, _helper_numba_thread_count()))
    # split the worlds into contiguous chunks of nearly equal size and skip empty chunks.
    chunk_edges = np.linspace(0, n_worlds, worker_count + 1).round().astype(np.int64)
    futures = [_POOL.submit(chunk, step_fn, fast_fn, P, S, np.int64(k0), np.int64(n_ticks), np.int64(mode),
                            np.int64(resume), np.int64(chunk_edges[i]), np.int64(chunk_edges[i + 1]), done)
               for i in range(worker_count) if chunk_edges[i + 1] > chunk_edges[i]]
    # wait for every chunk so done is complete and any worker exception reaches the caller.
    for future in futures:
        future.result()


# return run_block(step_fn, fast_fn, P, S, k0, n_ticks, mode, resume, done, n_threads=None).
# split worlds into contiguous chunks on a thread pool.
# each chunk runs compiled nogil code with controller functions typed as STEP_FT.
# random draws depend only on (seed_b, stream, ring, tick, slot), so changing the thread count preserves the results.
# the thread pool avoids numba parallel-region tuple limits for the large KParams and KState arguments.
# cache each chunk function by argument types across processes.
# dtype or dimension changes need a new function, while size and value changes do not.
# NUMBA_DISABLE_JIT=1 runs the Python function sequentially.
def assembly_world_block_runner(
    P: KParams,  # P = P (mixed units) - fixed run parameters whose numba type selects the chunk function - type KParams
    S: KState,  # S = S (mixed units) - mutable simulation state whose numba type selects the chunk function - type KState
) -> (
    Callable  # return = run_block (mixed units) - simulation function that advances every world on the thread pool - type callable
):
    from numba.core.config import DISABLE_JIT
    # NUMBA_DISABLE_JIT=1 runs the Python function sequentially.
    if DISABLE_JIT:
        chunk = _physics_advance_world_chunk
    else:
        # compiled code must match the current state layout and argument types.
        # a cache compiled for another state layout would address the wrong rows.
        if _cache_layout_signature() != _LAYOUT_SIG:
            raise RuntimeError("the numba cache of mrm/sim/kernel.py was compiled with another state layout "
                               "(mrm/sim/state_spec.py changed): run tools/clear_numba_cache.py")
        sig = types.void(STEP_FT, STEP_FT, nb.typeof(P), nb.typeof(S), types.int64, types.int64, types.int64,
                         types.int64, types.int64, types.int64, types.int64[::1])
        chunk = _RUN_CHUNKS.get(sig)
        # dtype or dimension changes need a new function, while size and value changes do not.
        if chunk is None:
            chunk = njit(sig, nogil=True, cache=True)(_physics_advance_world_chunk)
            _RUN_CHUNKS[sig] = chunk

    # bind the selected chunk and the jit setting now, as the nested run_block closure did.
    return partial(_physics_advance_world_chunks_on_pool, chunk, DISABLE_JIT)
