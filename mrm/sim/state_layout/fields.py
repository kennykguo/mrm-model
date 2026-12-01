# Describe fields and assign their indices in the simulation state.
from __future__ import annotations

from dataclasses import dataclass


# a space-separated name list as a tuple ("" gives ()).
def _helper_split_names(
    s: str,  # s = names (1) - space-separated dependency or source names, possibly empty - type str scalar
) -> tuple:  # return = names (1) - the separate names in their written order - type tuple
    # an empty list string gives the empty tuple of names.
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
    name: str,  # name = name (1) - row name within its block - type str scalar
    meaning: str,  # meaning = meaning (1) - description of the row - type str scalar
    unit: str,  # unit = unit (1) - unit label of the stored value - type str scalar
    kind: str,  # kind = kind (1) - lifetime and role of the row - type str scalar
    by: str,  # by = updated_by (1) - section key and the functions that write the row - type str scalar
    deps: str = "",  # deps = depends_on (1) - space-separated source values of the row - type str scalar
    note: str = "",  # note = note (1) - extra remark, with uncertain: marking an unestablished dependency - type str scalar
    init: str = "",  # init = init (1) - description of the initial value - type str scalar
    const: str | None = None,  # const = const (1) - index-constant name, or None for the generated PREFIX + NAME.upper() - type str | None
    sym: str = "",  # sym = symbol (1) - optional LaTeX symbol, empty when none is natural - type str scalar
) -> Var:  # return = row (1) - immutable state-row record - type Var
    # store the arguments in field order with the dependency list split into names.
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
    def helper_row_names(
        self: Block,  # self = block (1) - named rows of one KState array - type Block
    ) -> tuple:  # return = names (1) - row names in layout order - type tuple
        # read the name of each field record in compiled row order.
        return tuple(f.name for f in self.fields)

    # return the row index name, using its explicit override or this block prefix.
    def helper_index_constant_name(
        self: Block,  # self = block (1) - block supplying the index-constant prefix - type Block
        f: Var,  # f = row (1) - row whose index constant is named - type Var
    ) -> str:  # return = name (1) - index-constant name of the row - type str scalar
        # an explicit override wins, otherwise the prefix joins the upper-case row name.
        return f.const or self.prefix + f.name.upper()

    # map each row name to its position in the block.
    @property
    def helper_row_index(
        self: Block,  # self = block (1) - named rows of one KState array - type Block
    ) -> dict:  # return = index (1) - row position for each row name - type dict
        # number the row names in layout order.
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
    name: str,  # name = name (1) - self-heating row name - type str scalar
    const: str,  # const = const (1) - index constant of the row in optics or the kernel - type str scalar
    shape: str,  # shape = shape (1) - written shape of the row, such as "(B, N)" - type str scalar
    unit: str,  # unit = unit (1) - unit label of the stored value - type str scalar
    kind: str,  # kind = kind (1) - lifetime and role of the row - type str scalar
    by: str,  # by = updated_by (1) - section key and the functions that write the row - type str scalar
    deps: str = "",  # deps = depends_on (1) - space-separated source values of the row - type str scalar
    meaning: str | None = None,  # meaning = meaning (1) - description, or None to read the comment on the index constant - type str | None
    note: str = "",  # note = note (1) - extra remark about the row - type str scalar
    sym: str = "",  # sym = symbol (1) - optional LaTeX symbol, empty when none is natural - type str scalar
) -> ShRow:  # return = row (1) - immutable self-heating row record - type ShRow
    # store the arguments in field order with the dependency list split into names.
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
    name: str,  # name = name (1) - KState array name - type str scalar
    meaning: str,  # meaning = meaning (1) - description of the array - type str scalar
    unit: str,  # unit = unit (1) - unit label of the stored values - type str scalar
    shape: str,  # shape = shape (1) - written array shape, such as "(B, N)" - type str scalar
    kind: str,  # kind = kind (1) - lifetime and role of the array - type str scalar
    by: str,  # by = updated_by (1) - section key and the functions that write the array - type str scalar
    deps: str = "",  # deps = depends_on (1) - space-separated source values of the array - type str scalar
    note: str = "",  # note = note (1) - extra remark about the array - type str scalar
    init: str = "",  # init = init (1) - description of the initial value - type str scalar
    block: str | None = None,  # block = block (1) - key of the Block describing the internal rows, or None when the array carries its meaning directly - type str | None
    sym: str = "",  # sym = symbol (1) - optional LaTeX symbol, empty when none is natural - type str scalar
) -> Arr:  # return = array (1) - immutable KState array record - type Arr
    # store the arguments in field order with the dependency list split into names.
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
    name: str,  # name = name (1) - kernel parameter name - type str scalar
    meaning: str,  # meaning = meaning (1) - description of the parameter - type str scalar
    unit: str,  # unit = unit (1) - unit label of the stored values - type str scalar
    shape: str,  # shape = shape (1) - written parameter shape - type str scalar
    src: str = "",  # src = src (1) - space-separated sources used when packing the parameter - type str scalar
    note: str = "",  # note = note (1) - extra remark about the parameter - type str scalar
    sym: str = "",  # sym = symbol (1) - optional LaTeX symbol, empty when none is natural - type str scalar
) -> Param:  # return = parameter (1) - immutable kernel parameter record - type Param
    # store the arguments in field order with the source list split into names.
    return Param(name, meaning, unit, shape, _helper_split_names(src), note, sym)
