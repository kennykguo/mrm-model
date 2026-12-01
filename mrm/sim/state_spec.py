# define the names, array layout, and meanings of compiled simulation values.
# the kernel carries fixed run parameters in KParams P and mutable arrays in KState S.
# this registry defines their field order and the row constants used to address packed state blocks.
# B counts worlds, N rings, and L laser lines.
# for example, `S.ring_float[b, RF_T_RING, n]` is ring n's temperature in K.
# ring blocks have shape `(B, rows, N)` for float, integer, flag, and boolean values.
# world blocks have shape `(B, rows)`.
# the line block has shape `(B, rows, L)`.
# other KState arrays have their shapes beside their entries.
# each entry records meaning, units, lifetime, writer, and input dependencies.
# `state` survives across steps.
# `tick` is a recalculated intermediate.
# `ctrl_io` can reach the controller.
# `truth` is for scoring and inspection.
# `cache` stores an exact reusable result.
# `counter` is diagnostic only.
# `frozen` is set during build or controller binding.
# `unused` reserves a layout position.
# the detailed field conventions are on the record classes.
# prefixes identify subsystems — mo monitor, ts temperature sensor, rb heater readback, dp data path, bi bias, he heater, th thermal, sh self-heating, las laser, sc scenario, jt junction table, ph phase, drv driver, and au step policy.
# mp holds metric parameters and m holds metric accumulators.
# FIFO suffixes fv, fr, and fm mean queued values, release ticks, and head/count.
# fobs and fact are fast-kernel I/O.
# sat counts clipped commands.
# the variable-map generator also reads these records.
# preserve names, order, and metadata when changing comments.
# a layout change needs a cleared Numba cache through `tools/clear_numba_cache.py`.
# the kernel compares its compiled layout signature with this registry to reject stale layouts.
from __future__ import annotations

from mrm.sim.state_layout.arrays import (
    KSTATE,
    KSTATE_NAMES,
)
from mrm.sim.state_layout.fields import (
    assembly_state_array,
    Arr,
    Block,
    assembly_state_row,
    assembly_kernel_parameter,
    Param,
    ParamGroup,
    assembly_self_heating_row,
    ShRow,
    Var,
    _helper_split_names,
)
from mrm.sim.state_layout.heating import (
    SH_ROWS,
)
from mrm.sim.state_layout.outputs import (
    ACT_SYMBOLS,
    ACT_TARGETS,
    METRIC_SYMBOLS,
    OBS_SOURCES,
    OBS_SYMBOLS,
    TRUTH_SOURCES,
    TRUTH_SYMBOLS,
)
from mrm.sim.state_layout.parameters import (
    KPARAM_GROUPS,
    KPARAMS,
    KPARAMS_NAMES,
)
from mrm.sim.state_layout.rings import (
    R8,
    RB,
    RF,
    RI,
)
from mrm.sim.state_layout.sections import (
    KINDS,
    MODULES,
    SECTION_KEYS,
    SECTIONS,
    Section,
)
from mrm.sim.state_layout.worlds import (
    LF,
    WF,
    WI,
)

__all__ = [
    'assembly_state_array',
    'ACT_SYMBOLS',
    'ACT_TARGETS',
    'Arr',
    'BLOCKS',
    'BLOCK_BY_KEY',
    'Block',
    'assembly_state_row',
    'assembly_kernel_parameter',
    'KINDS',
    'KPARAMS',
    'KPARAMS_NAMES',
    'KPARAM_GROUPS',
    'KSTATE',
    'KSTATE_NAMES',
    'LF',
    'METRIC_SYMBOLS',
    'MODULES',
    'OBS_SOURCES',
    'OBS_SYMBOLS',
    'Param',
    'ParamGroup',
    'assembly_self_heating_row',
    'R8',
    'RB',
    'RF',
    'RI',
    'SECTIONS',
    'SECTION_KEYS',
    'SH_ROWS',
    'Section',
    'ShRow',
    'TRUTH_SOURCES',
    'TRUTH_SYMBOLS',
    'Var',
    'WF',
    'WI',
    '_helper_split_names',
    'helper_index_constants',
    'cache_registry_layout_signature',
]


BLOCKS = (RF, RI, R8, RB, WI, WF, LF)
BLOCK_BY_KEY = {b.key: b for b in BLOCKS}


# layout helpers
# return integer row indices and row counts for all state blocks.
# the kernel exposes these as module constants so compiled code can address rows directly.
# reject duplicate constant names.
def helper_index_constants() -> (
    dict  # return = constants (1) - integer row index of every block field and row count of every block, keyed by constant name - type dict
):
    out = {}
    # every state block contributes one constant per row and one row count.
    for block in BLOCKS:
        # a field's row index is its position in the block's field order.
        for i, field_info in enumerate(block.fields):
            constant_name = block.helper_index_constant_name(field_info)
            # the kernel exposes each name as one module constant, so a second definition is rejected.
            if constant_name in out:
                raise ValueError(f"state_spec: index constant {constant_name} defined twice")
            out[constant_name] = i
        out[block.count] = len(block.fields)
    return out


# return a 62-bit compatibility signature for the ordered compiled layout.
# combine CRC32 and Adler32 over block row names and KParams/KState field names.
# the kernel embeds this signature in cached code and checks it before use.
def cache_registry_layout_signature() -> (
    int  # return = signature (1) - 62-bit compatibility signature of the ordered compiled layout - type int scalar
):
    import zlib
    # the text lists block row names and KParams/KState field names in their compiled order.
    text ="|".join([";".join(b.key + ":" + ",".join(b.helper_row_names) for b in BLOCKS), ",".join(KPARAMS_NAMES),
                     ",".join(KSTATE_NAMES)])
    crc = zlib.crc32(text.encode())
    checksum = zlib.adler32(text.encode())
    return ((crc << 30) ^ checksum) & ((1 << 62) - 1)
