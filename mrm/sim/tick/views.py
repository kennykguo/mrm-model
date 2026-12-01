# Access one world’s packed sensor, laser and scenario rows.
from __future__ import annotations

from numba import njit

from mrm.plant import optics
from mrm.scenarios import generators
from mrm.sim.tick.layout import (
    _SI_OFF,
    RI_ASSIGN,
)


# small helpers
# return row b, or row 0 when one parameter row is shared by all worlds.
@njit(cache=True, inline="always")
def _world_row(a, b):
    return a[b] if a.shape[0] > 1 else a[0]


# return the offset of scenario signal sig (_SIG_*) in S.sc_v0 and S.sc_v1.
@njit(cache=True, inline="always")
def _signal_offset(P, sig):
    return P.sc_sig_i[sig, _SI_OFF]


# write world b's scenario signals at tick into out, a vector of signal values.
# each signal keeps its own units.
# signals without components retain the defaults written at reset.
@njit(cache=True)
def _scenario_eval(P, S, b, tick, out):
    bb = b if P.sc_comp_f.shape[0] > 1 else 0
    generators.assembly_world_disturbances(tick, P.sc_comp, P.sc_sig_i, P.sc_sig_f, P.sc_def, P.sc_comp_i, P.sc_comp_f[bb],
                           P.sc_tab[bb], P.sc_keys[b], S.sc_cache[b], out)


# return ring n's declared line in world b through the tuple-based interface.
@njit(cache=True)
def _declared_line(P, S, b, n):
    return _declared_line_a(S.ring_int[b, RI_ASSIGN], P.ring_to_line, P.n_lines, n)


# return tx.assignment[n] when it is a valid line index, else channel_plan.ring_to_line[n].
# array arguments avoid copying the KParams and KState array descriptors at each tick.
@njit(cache=True, inline="always")
def _declared_line_a(assign, ring_to_line, n_lines, n):
    a = assign[n]
    return a if (a >= 0 and a < n_lines) else ring_to_line[n]


# return views of the packed ring inputs (SELF_HEATING_RING_ROW_COUNT, N) and ring-line inputs (SELF_HEATING_RING_LINE_ROW_COUNT, N, L).
# only these two views are needed here.
# optics.packing_view_self_heating_optical_state builds all 29 views.
@njit(cache=True, inline="always")
def _input_row_views(packed_f, packed_i):
    n_rings = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_COUNT]
    n_lines = packed_i[optics.SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT]
    offset = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_PARAMETER_BLOCK_OFFSET]
    ring_rows = packed_f[offset : offset + optics.SELF_HEATING_RING_ROW_COUNT * n_rings].reshape(
        (optics.SELF_HEATING_RING_ROW_COUNT, n_rings)
    )
    offset = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_LINE_PARAMETER_BLOCK_OFFSET]
    line_rows = packed_f[
        offset : offset + optics.SELF_HEATING_RING_LINE_ROW_COUNT * n_rings * n_lines
    ].reshape((optics.SELF_HEATING_RING_LINE_ROW_COUNT, n_rings, n_lines))
    return ring_rows, line_rows


# return packed output views for ring-line, ring and line values.
# the shapes are (RING_LINE_OUTPUT_ROW_COUNT, N, L), (RING_OUTPUT_ROW_COUNT, N) and (LASER_LINE_OUTPUT_ROW_COUNT, L).
# these are the same views as optics.packing_view_self_heating_optical_outputs.
# inline the reshapes so callers without the numba runtime can use them safely.
@njit(cache=True, inline="always")
def _output_row_views(packed_f, packed_i):
    n_rings = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_COUNT]
    n_lines = packed_i[optics.SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT]
    offset = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_LINE_OUTPUTS_OFFSET]
    out_rl = packed_f[offset : offset + optics.RING_LINE_OUTPUT_ROW_COUNT * n_rings * n_lines].reshape(
        (optics.RING_LINE_OUTPUT_ROW_COUNT, n_rings, n_lines)
    )
    offset = packed_i[optics.SELF_HEATING_HEADER_INDEX_RING_OUTPUTS_OFFSET]
    out_r = packed_f[offset : offset + optics.RING_OUTPUT_ROW_COUNT * n_rings].reshape(
        (optics.RING_OUTPUT_ROW_COUNT, n_rings)
    )
    offset = packed_i[optics.SELF_HEATING_HEADER_INDEX_LASER_LINE_OUTPUTS_OFFSET]
    out_l = packed_f[offset : offset + optics.LASER_LINE_OUTPUT_ROW_COUNT * n_lines].reshape(
        (optics.LASER_LINE_OUTPUT_ROW_COUNT, n_lines)
    )
    return out_rl, out_r, out_l
