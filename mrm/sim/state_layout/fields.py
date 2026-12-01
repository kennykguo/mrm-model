# Describe fields and assign their indices in the simulation state.
from __future__ import annotations

from dataclasses import dataclass


# a space-separated name list as a tuple ("" gives ()).
def _helper_split_names(s: str) -> tuple:
    return tuple(s.split()) if s else ()


# one named row in a packed state block, or metadata reused by an array record.
# `kind` states its lifetime and role.
# `updated_by` gives a section key and the functions that write it.
# `depends_on` lists source values.
# omit the previous value of the row itself because state kind already implies memory.
# dependency prefixes identify block rows, S arrays, selfheat rows, P parameters, pp parameter-group fields, Truth fields, or actuator commands.
# a note starting with `uncertain:` marks a dependency that was not fully established.
# `symbol` is optional LaTeX.
# `const` overrides the generated index name.
@dataclass(frozen=True)
class Var:

    name: str
    meaning: str
    unit: str
    kind: str
    updated_by: str
    depends_on: tuple = ()
    note: str = ""
    init: str = ""
    const: str | None = None        # index-constant name when it is not PREFIX + NAME.upper()
    symbol: str = ""                # LaTeX symbol (the variable map renders it - "" when none is natural)


# build a compact state-row record.
# `by` gives the writer description.
# `deps` is a space-separated list of dependency names.
# the helper turns that list into an immutable tuple.
def assembly_state_row(
    name,
    meaning,
    unit,
    kind,
    by,
    deps="",
    note="",
    init="",
    const=None,
    sym="",
) -> Var:
    return Var(name, meaning, unit, kind, by, _helper_split_names(deps), note, init, const, sym)


# named rows inside one KState array with a shared dtype and element shape.
# `shape` describes one row.
# `prefix` generates index-constant names and `count` names the row-count constant.
# field order is the compiled row order.
@dataclass(frozen=True)
class Block:
    key: str             # the KState field name and the depends_on prefix - ring_float, ring_int, ..., line_float
    title: str
    meaning: str
    shape: str           # shape of one row, e.g. "(B, N)"
    dtype: str
    prefix: str          # index-constant prefix, e.g. "RF_"
    count: str           # name of the row-count constant, e.g. "NRF"
    fields: tuple

    # the row names in layout order.
    @property
    def helper_row_names(self: Block) -> tuple:
        return tuple(f.name for f in self.fields)

    # return the row index name, using its explicit override or this block prefix.
    def helper_index_constant_name(
        self: Block,
        f: Var,
    ) -> str:
        return f.const or self.prefix + f.name.upper()

    # map each row name to its position in the block.
    @property
    def helper_row_index(self: Block) -> dict:
        return {n: i for i, n in enumerate(self.helper_row_names)}


# self-heating rows
# one named row packed into the self-heating optics workspace.
# `const` points to its index constant in optics or the kernel.
# when meaning is None, the variable-map generator reads the comment on that constant.
# shape, unit, lifetime, writer, and dependencies describe the row as for Var.
@dataclass(frozen=True)
class ShRow:
    name: str
    const: str
    shape: str
    unit: str
    kind: str
    updated_by: str
    depends_on: tuple = ()
    meaning: str | None = None
    note: str = ""
    symbol: str = ""


# build a packed self-heating row and split its dependency names into a tuple.
def assembly_self_heating_row(
    name,
    const,
    shape,
    unit,
    kind,
    by,
    deps="",
    meaning=None,
    note="",
    sym="",
) -> ShRow:
    return ShRow(name, const, shape, unit, kind, by, _helper_split_names(deps), meaning, note, sym)


# KState arrays
# one KState array with its shape, lifetime, writer, and dependencies.
# `block` links arrays whose internal rows are described by a Block.
# other arrays carry their meaning directly.
# symbols are optional display metadata.
@dataclass(frozen=True)
class Arr:
    name: str
    meaning: str
    unit: str
    shape: str
    kind: str
    updated_by: str
    depends_on: tuple = ()
    note: str = ""
    init: str = ""
    block: str | None = None
    symbol: str = ""


# build a KState array record and split its dependency names into a tuple.
def assembly_state_array(
    name,
    meaning,
    unit,
    shape,
    kind,
    by,
    deps="",
    note="",
    init="",
    block=None,
    sym="",
) -> Arr:
    return Arr(name, meaning, unit, shape, kind, by, _helper_split_names(deps), note, init, block, sym)


# KParams
# one kernel parameter held fixed during a run.
# `src` lists sources used when packing it.
# pp identifies PlantParams, cfg identifies config values, and unc identifies uncertainty entries.
# other prefixes point to the controller spec, plant, thermal system, metrics, scenario, or seed.
@dataclass(frozen=True)
class Param:
    name: str
    meaning: str
    unit: str
    shape: str
    src: tuple
    note: str = ""
    symbol: str = ""


# group kernel parameters in the order used by mrm.plant.bank.engine_records.assembly_engine_records and the variable map.
@dataclass(frozen=True)
class ParamGroup:
    key: str
    title: str
    params: tuple


# build a fixed kernel parameter and split its source names into a tuple.
def assembly_kernel_parameter(
    name,
    meaning,
    unit,
    shape,
    src="",
    note="",
    sym="",
) -> Param:
    return Param(name, meaning, unit, shape, _helper_split_names(src), note, sym)
