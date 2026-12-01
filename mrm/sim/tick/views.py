# Access one world’s packed sensor, laser and scenario rows.
from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

from mrm.plant import optics
from mrm.scenarios import generators
from mrm.sim.tick.layout import (
    KParams,
    KState,
    _SI_OFF,
    RI_ASSIGN,
)


# small helpers
# return row b, or row 0 when one parameter row is shared by all worlds.
@njit(cache=True, inline="always")
def _helper_world_row(
    a: np.ndarray,  # a = a (mixed units) - parameter rows shared or indexed by world - type ndarray, first axis length one or world count
    b: int,  # b = b (1) - world index - type int
) -> np.ndarray | np.generic:  # return = row (mixed units) - world parameter value - type NumPy scalar or ndarray with the trailing input shape
    # a single parameter row applies to all worlds, while each world owns a row.
    return a[b] if a.shape[0] > 1 else a[0]


# return the offset of scenario signal sig (_SIG_*) in S.sc_v0 and S.sc_v1.
@njit(cache=True, inline="always")
def _packing_signal_offset(
    P: KParams,  # P = p (mixed units) - packed plant parameters and scenario tables - type KParams
    sig: int,  # sig = sig (1) - scenario signal index - type int
) -> int:  # return = offset (1) - starting index in the flat scenario output vector - type int
    return P.sc_sig_i[sig, _SI_OFF]


# write world b's scenario signals at tick into out, a vector of signal values.
# each signal keeps its own units.
# signals without components retain the defaults written at reset.
@njit(cache=True)
def _assembly_world_scenario_values(
    P: KParams,  # P = p (mixed units) - packed plant parameters and scenario tables - type KParams
    S: KState,  # S = s (mixed units) - mutable state of the simulated worlds - type KState
    b: int,  # b = b (1) - world index - type int
    tick: int,  # tick = k (ticks) - time at which to evaluate the scenario - type int
    out: NDArray[np.float64],  # out = v (mixed units) - destination for the scenario signal values - type float64 ndarray, variable length
) -> None:  # return = None (1) - writes active signals and updates the world scenario cache - type None
    # shared scenarios store one coefficient row, while independently sampled scenarios store one per world.
    bb = b if P.sc_comp_f.shape[0] > 1 else 0
    generators.assembly_world_disturbances(tick, P.sc_comp, P.sc_sig_i, P.sc_sig_f, P.sc_def, P.sc_comp_i, P.sc_comp_f[bb],
                           P.sc_tab[bb], P.sc_keys[b], S.sc_cache[b], out)


# return ring n's declared line in world b through the tuple-based interface.
@njit(cache=True)
def _helper_declared_laser_line(
    P: KParams,  # P = p (mixed units) - packed plant parameters and scenario tables - type KParams
    S: KState,  # S = s (mixed units) - mutable state of the simulated worlds - type KState
    b: int,  # b = b (1) - world index - type int
    n: int,  # n = n (1) - ring index - type int
) -> int:  # return = line (1) - assigned laser index for this ring - type int
    # resolve the live assignment against the channel plan using this world’s assignment row.
    return _helper_select_declared_laser_line(S.ring_int[b, RI_ASSIGN], P.ring_to_line, P.n_lines, n)


# return tx.assignment[n] when it is a valid line index, else channel_plan.ring_to_line[n].
# axes - N = rings.
@njit(cache=True, inline="always")
def _helper_select_declared_laser_line(
    assign: NDArray[np.int64],  # assign = a (1) - live transmitter assignments by ring - type int64 ndarray, shape (N,)
    ring_to_line: NDArray[np.int64],  # ring_to_line = l_plan (1) - channel plan laser index by ring - type int64 ndarray, shape (N,)
    n_lines: int,  # n_lines = L (1) - number of available laser lines - type int
    n: int,  # n = n (1) - ring index - type int
) -> int:  # return = line (1) - valid live assignment or channel-plan laser index - type int
    a = assign[n]
    # a missing or out-of-range assignment falls back to the configured channel plan.
    return a if (a >= 0 and a < n_lines) else ring_to_line[n]


# return views of the packed ring inputs (SELF_HEATING_RING_ROW_COUNT, N) and ring-line inputs (SELF_HEATING_RING_LINE_ROW_COUNT, N, L).
# only these two views are needed here.
# optics.packing_view_self_heating_optical_state builds all 29 views.
# axes - N = rings, L = laser lines, R = ring input rows, C = ring-line input rows.
@njit(cache=True, inline="always")
def _packing_optical_input_views(
    packed_f: NDArray[np.float64],  # packed_f = f (mixed units) - packed optical state for one world - type float64 ndarray, variable length
    packed_i: NDArray[np.int64],  # packed_i = i (1) - block dimensions and offsets for one world - type int64 ndarray, variable length
) -> tuple[
    NDArray[np.float64],  # return[0] = ring (mixed units) - ring input fields - type float64 ndarray, shape (R, N)
    NDArray[np.float64],  # return[1] = line (mixed units) - ring inputs evaluated at each laser line - type float64 ndarray, shape (C, N, L)
]:
    n_rings = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_COUNT]
    n_lines = packed_i[optics.SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT]
    offset = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_PARAMETER_BLOCK_OFFSET]
    # each ring field occupies one contiguous value per ring.
    ring_rows = packed_f[offset : offset + optics.SELF_HEATING_RING_ROW_COUNT * n_rings].reshape(
        (optics.SELF_HEATING_RING_ROW_COUNT, n_rings)
    )
    offset = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_LINE_PARAMETER_BLOCK_OFFSET]
    # each ring-line field spans all rings and all laser lines.
    line_rows = packed_f[
        offset : offset + optics.SELF_HEATING_RING_LINE_ROW_COUNT * n_rings * n_lines
    ].reshape((optics.SELF_HEATING_RING_LINE_ROW_COUNT, n_rings, n_lines))
    return (
        ring_rows,
        line_rows,
    )


# return packed output views for ring-line, ring and line values.
# the shapes are (RING_LINE_OUTPUT_ROW_COUNT, N, L), (RING_OUTPUT_ROW_COUNT, N) and (LASER_LINE_OUTPUT_ROW_COUNT, L).
# these are the same views as optics.packing_view_self_heating_optical_outputs.
# inline the reshapes so callers without the numba runtime can use them safely.
# axes - N = rings, L = laser lines, C = ring-line output rows, R = ring output rows, A = laser output rows.
@njit(cache=True, inline="always")
def _packing_optical_output_views(
    packed_f: NDArray[np.float64],  # packed_f = f (mixed units) - packed optical state for one world - type float64 ndarray, variable length
    packed_i: NDArray[np.int64],  # packed_i = i (1) - block dimensions and offsets for one world - type int64 ndarray, variable length
) -> tuple[
    NDArray[np.float64],  # return[0] = rl (mixed units) - outputs for each ring and laser - type float64 ndarray, shape (C, N, L)
    NDArray[np.float64],  # return[1] = r (mixed units) - per-ring outputs - type float64 ndarray, shape (R, N)
    NDArray[np.float64],  # return[2] = l (mixed units) - per-laser outputs - type float64 ndarray, shape (A, L)
]:
    n_rings = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_COUNT]
    n_lines = packed_i[optics.SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT]
    offset = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_LINE_OUTPUTS_OFFSET]
    # each ring-line output field holds a complete ring by laser matrix.
    out_rl = packed_f[offset : offset + optics.RING_LINE_OUTPUT_ROW_COUNT * n_rings * n_lines].reshape(
        (optics.RING_LINE_OUTPUT_ROW_COUNT, n_rings, n_lines)
    )
    offset = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_OUTPUTS_OFFSET]
    # each ring output field spans one value per ring.
    out_r = packed_f[offset : offset + optics.RING_OUTPUT_ROW_COUNT * n_rings].reshape(
        (optics.RING_OUTPUT_ROW_COUNT, n_rings)
    )
    offset = packed_i[optics.SELF_HEATING_HEADER_INDEX_LASER_LINE_OUTPUTS_OFFSET]
    # each laser output field spans one value per laser line.
    out_l = packed_f[offset : offset + optics.LASER_LINE_OUTPUT_ROW_COUNT * n_lines].reshape(
        (optics.LASER_LINE_OUTPUT_ROW_COUNT, n_lines)
    )
    return (
        out_rl,
        out_r,
        out_l,
    )
