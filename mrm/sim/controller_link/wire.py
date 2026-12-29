# Translate channel names, widths and flags to the wire layout.
from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass, field
from functools import cached_property
from typing import Mapping, Sequence

import numpy as np

from mrm.control.api import ControllerSpec
from mrm.core.channels import ChannelSpec

PROTOCOL_VERSION = 1            # both peers must use this frame version
MAGIC = b"MB"                   # the first two bytes of every frame
KIND = {"HELLO": 1, "READY": 2, "OBS": 3, "ACT": 4, "BYE": 5, "ERROR": 6}     # frame kind codes (u8 in the header)
_KIND_NAME = {v: k for k, v in KIND.items()}                                # kind code -> name, for messages
# frame header (8 bytes) - magic, protocol version (u8), kind (u8), payload bytes (u32)
_HEADER = struct.Struct("<2sBBI")
# the fixed HELLO payload has 104 bytes, with offsets in brackets.
# 16-byte zero-padded ASCII fields are layout fingerprint [0], spec fingerprint [16], and profile [32].
# u32 fields include n_batch [48], n_rings [52], n_lines [56], and n_temp [60].
# samples_per_step is at [64], and period_ticks is at [68].
# C_FXP_PI_SOURCE reads these offsets.
# obs_record_bytes [72], act_record_bytes [76], obs_payload_bytes [80], act_payload_bytes [84] -
# i32 latency_ticks [88] - f64 tick_s [92] - u32 length of the layout JSON [100].
# the layout JSON follows.
_HELLO_FIXED = struct.Struct("<16s16s16sIIIIIIIIIIidI")
# READY payload (56 bytes) - layout fingerprint (16-byte ASCII) [0], i32 latency_ticks [16], u32 flags = 0 [20], controller name (32-byte ASCII, zero-padded) [24]
_READY = struct.Struct("<16siI32s")
PROFILES = ("minimal", "full")  # explicit channel lists select custom mode
_MAX_PAYLOAD = 1 << 24          # 16 MiB - far above any frame (lightmatter_2026_eight_ring_transmitter full profile - 539 bytes per world), so a corrupted length word fails at once instead of allocating up to 1 GiB


# protocol violation, version or layout mismatch, a remote error, or a lost peer.
class BridgeError(RuntimeError):
    pass


# frame layout
# narrowest little-endian numpy integer type holding [lo, hi].
def _helper_wire_int_type(
    lo: int,  # lo = minimum (codes) - inclusive lower bound of the channel range - type int scalar
    hi: int,  # hi = maximum (codes) - inclusive upper bound of the channel range - type int scalar
    name: str,  # name = channel (1) - channel named in the error message - type str
) -> str:  # return = wire type (1) - little-endian NumPy integer type string such as <u2 - type str
    # a range without negative codes fits an unsigned type.
    if lo >= 0:
        # try the unsigned types from narrowest to widest.
        for wire_type in ("<u1", "<u2", "<u4", "<u8"):
            # the first type whose maximum covers hi is the narrowest that fits.
            if hi <= np.iinfo(np.dtype(wire_type)).max:
                return wire_type
    else:  # a negative lower bound needs a signed type.
        # try the signed types from narrowest to widest.
        for wire_type in ("<i1", "<i2", "<i4", "<i8"):
            info = np.iinfo(np.dtype(wire_type))
            # the first type covering both bounds is the narrowest that fits.
            if lo >= info.min and hi <= info.max:
                return wire_type
    raise BridgeError(f"{name}: range [{lo}, {hi}] fits no 64-bit integer")


# narrowest unsigned little-endian numpy type (u8 to u64) with room for `nbits` flag bits.
def _helper_flag_word_type(
    nbits: int,  # nbits = bits (1) - number of flag bits to pack into one word - type int scalar
    group: str,  # group = word (1) - flag word group, flags or dflags, named in the error message - type str
) -> str:  # return = wire type (1) - little-endian NumPy unsigned type string such as <u1 - type str
    # try the word sizes from narrowest to widest.
    for wire_type, capacity_bits in (("<u1", 8), ("<u2", 16), ("<u4", 32), ("<u8", 64)):
        # the first word with room for every bit is the narrowest.
        if nbits <= capacity_bits:
            return wire_type
    raise BridgeError(f"{nbits} flag bits in {group}: more than 64")


# choose the per-ring flags word or the per-world dflags word for a flag of this shape.
def _helper_flag_group(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    shape: tuple,  # shape = shape (elements) - per-world shape of the flag - type tuple
    name: str,  # name = channel (1) - channel that owns the flag - type str
) -> str:  # return = group (1) - flags for a per-ring flag or dflags for a per-world flag - type str
    # a flag with one element per ring of a ring-indexed channel belongs in the per-ring word.
    if shape == (int(spec.n_rings),) and "N" in spec.channels[name].shape:
        return "flags"
    # a single flag per world belongs in the per-world word.
    if shape == (1,):
        return "dflags"
    # no flag word holds any other shape.
    raise BridgeError(f"{name}: flag shape {shape} is neither per ring (N,) nor per world (1,)")


# one channel or flag word in a packed world record.
# `dtype` is a little-endian NumPy type.
# `count` gives element count.
# `offset` is measured in bytes.
# `shape` excludes the batch axis.
@dataclass(frozen=True)
class WireField:
    name: str
    dtype: str
    count: int
    offset: int
    shape: tuple

    # bytes that the field occupies in one world record.
    @property
    def packing_field_nbytes(
        self: WireField,  # self = field (bytes) - one channel or flag word in a packed world record - type WireField
    ) -> int:  # return = size (bytes) - bytes occupied by the field in one world record - type int scalar
        # the field stores count elements of its wire type back to back.
        return np.dtype(self.dtype).itemsize * self.count


# one boolean value or new-sample bit belonging to a channel.
# `group` selects the per-ring flags word or per-world dflags word.
# `bit` selects the position within that word.
@dataclass(frozen=True)
class FlagBit:
    channel: str
    what: str
    group: str
    bit: int


# immutable wire layout for one observation and action record per world.
# build it from ControllerSpec.
# byte offsets and channel ranges define the fingerprint exchanged during the handshake.
# encoding plans are cached.
@dataclass(frozen=True)
class FrameLayout:
    profile: str
    n_batch: int
    n_rings: int
    obs_fields: tuple
    act_fields: tuple
    flag_bits: tuple
    obs_record_bytes: int
    act_record_bytes: int
    channels: dict = field(repr=False, compare=False, hash=False, default_factory=dict)

    # construction
    # select channels, allocate value fields and flag bits, then build packed records.
    # full and minimal profiles choose channels automatically.
    # explicit lists select custom mode.
    # include sample counts and available applied-register readbacks.
    # retain spec order, regardless of requested order.
    # reject more than 32 action fields because each needs one write-mask bit.
    @classmethod
    def assembly_from_spec(
        cls: type[FrameLayout],  # cls = record (1) - frame layout type to construct - type type[FrameLayout]
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
        profile: str = "full",  # profile = profile (1) - full or minimal channel selection, used when no channel list is given - type str
        *,
        sensors: Sequence[str] | None = None,  # sensors = names (1) - sensor channels of a custom frame, or None - type Sequence[str] | None
        actuators: Sequence[str] | None = None,  # actuators = names (1) - actuator channels of a custom frame, or None - type Sequence[str] | None
    ) -> "FrameLayout":  # return = layout (bytes) - packed observation and action record layout for this spec - type FrameLayout
        # 1.
        # choose channels and retain their spec order
        obs_order = [field_info.name for field_info in spec.layout.obs]
        act_order = [field_info.name for field_info in spec.layout.act]
        # explicit channel lists select custom mode.
        if sensors is not None or actuators is not None:
            used_profile = "custom"
            # a missing sensor list keeps every exposed sensor.
            obs_names = list(sensors if sensors is not None else obs_order)
            # a missing actuator list keeps every controller-bound actuator.
            act_names = list(actuators if actuators is not None else act_order)
        elif profile == "full":  # the full profile carries every exposed sensor and controller-bound actuator.
            used_profile, obs_names, act_names = "full", obs_order, act_order
        elif profile == "minimal":  # minimal carries the monitor, temperatures, heater and bias, their readbacks and flags.
            used_profile = "minimal"
            act_names = [a for a in ("tx.heater", "tx.bias") if a in act_order]
            # keep the latest monitor sample, validity and overrange flags and the readbacks of the chosen actuators.
            want = {"tx.monitor.latest", "monitor_valid", "adc_overrange"} | {a + ".applied" for a in act_names}
            obs_names = [channel_name for channel_name in obs_order if channel_name in want or channel_name.startswith("temp.")]
        else:  # no other profile name is defined.
            raise BridgeError(f"unknown bridge profile {profile!r}; use one of {PROFILES} or sensors=/actuators=")
        # collect requested names that the spec does not expose or bind.
        unknown = ([channel_name for channel_name in obs_names if channel_name not in obs_order]
                   + [channel_name for channel_name in act_names if channel_name not in act_order])
        # a frame can carry only channels that this spec gives to the controller.
        if unknown:
            raise BridgeError(f"channels {unknown} are not sensors exposed to / actuators bound to the controller "
                              f"in this spec")
        for channel_name in list(obs_names):               # a sample block is meaningless without its valid-entry count
            count_channel = spec.channels[channel_name].count_channel if channel_name in spec.channels else None
            # add the count channel once when it is not already framed.
            if count_channel is not None and count_channel not in obs_names:
                obs_names.append(count_channel)
        for a in act_names:                     # include the applied register to preserve warm-start held commands
            readback = a + ".applied"
            # add the readback only when the spec exposes it and it is not already framed.
            if readback in obs_order and readback not in obs_names:
                obs_names.append(readback)
        obs_names = [channel_name for channel_name in obs_order if channel_name in set(obs_names)]          # spec order, whatever the request order
        act_names = [channel_name for channel_name in act_order if channel_name in set(act_names)]
        # each action field needs one bit of the 32-bit write mask.
        if len(act_names) > 32:
            raise BridgeError("more than 32 action fields (write_mask is 32 bits)")
        # look up the axis sizes and the specs of the framed channels.
        dims = spec.helper_dimensions
        channels: dict[str, ChannelSpec] = {channel_name: spec.channels[channel_name] for channel_name in obs_names + act_names}

        # 2.
        # pack observation values first, then boolean and new-sample flag words
        obs_fields: list[WireField] = []
        bits: dict[str, list[FlagBit]] = {"flags": [], "dflags": []}
        offset = 0

        # each observation channel adds a value field or value bit, then its new-sample bit.
        for channel_name in obs_names:
            channel = channels[channel_name]
            element_shape = channel.helper_world_shape(dims)
            flag_shape = channel.helper_arrival_shape(dims)
            # boolean values are bit-packed instead of receiving a value field.
            if channel.helper_channel_dtype.kind == "b":
                group = _helper_flag_group(spec, element_shape, channel_name)
                bits[group].append(FlagBit(channel_name, "value", group, len(bits[group])))
            else:  # other channels get the narrowest integer field for their range at the next byte offset.
                # a scalar channel has an empty per-world shape and one element.
                count = int(np.prod(element_shape)) if element_shape else 1
                obs_fields.append(WireField(channel_name, _helper_wire_int_type(int(channel.min), int(channel.max),
                    channel_name), count, offset,
                                            tuple(element_shape)))
                offset += obs_fields[-1].packing_field_nbytes
            # a channel without arrival axes has one new-sample bit per world.
            group = _helper_flag_group(spec, flag_shape if flag_shape else (1,), channel_name)
            bits[group].append(FlagBit(channel_name, "new", group, len(bits[group])))
        # place one flags word per ring and one dflags word per world after the value fields.
        for group, count in (("flags", int(spec.n_rings)), ("dflags", 1)):
            # a group without bits has no word in the record.
            if bits[group]:
                obs_fields.append(WireField(group, _helper_flag_word_type(len(bits[group]), group), count, offset, (count,)))
                offset += obs_fields[-1].packing_field_nbytes
        # the final offset is the observation record size in bytes.
        observation_bytes = offset

        # 3.
        # the action record
        act_fields: list[WireField] = []
        offset = 0
        # each action channel gets the narrowest integer field for its range at the next byte offset.
        for channel_name in act_names:
            channel = channels[channel_name]
            element_shape = channel.helper_world_shape(dims)
            # a scalar channel has an empty per-world shape and one element.
            count = int(np.prod(element_shape)) if element_shape else 1
            act_fields.append(WireField(channel_name, _helper_wire_int_type(int(channel.min), int(channel.max), channel_name),
                count, offset, tuple(element_shape)))
            offset += act_fields[-1].packing_field_nbytes
        # an OBS payload adds an 8-byte tick and an ACT payload a 16-byte prefix to its world records, and both must fit the frame limit.
        if max(8 + int(spec.n_batch) * observation_bytes, 16 + int(spec.n_batch) * offset) > _MAX_PAYLOAD:
            raise BridgeError(f"B = {spec.n_batch} worlds of {observation_bytes} bytes exceed the {_MAX_PAYLOAD}-byte frame "
                              f"limit; bridge fewer worlds or a smaller profile")
        # list the per-ring flag bits before the per-world flag bits, and use the final offset as the action record size.
        return cls(profile=used_profile, n_batch=int(spec.n_batch), n_rings=int(spec.n_rings),
                   obs_fields=tuple(obs_fields), act_fields=tuple(act_fields),
                   flag_bits=tuple(bits["flags"] + bits["dflags"]), obs_record_bytes=observation_bytes,
                   act_record_bytes=offset, channels=channels)

    # description
    # sensor channels carried (value fields and bool flag channels), in order.
    @property
    def helper_framed_sensors(
        self: FrameLayout,  # self = layout (bytes) - packed observation and action record layout - type FrameLayout
    ) -> list[str]:  # return = names (1) - framed sensor channels with value fields or value bits, in channel order - type list[str]
        out = [f.name for f in self.obs_fields if f.name not in ("flags", "dflags")]
        out += [b.channel for b in self.flag_bits if b.what == "value"]
        return [n for n in self.channels if n in set(out)]

    # actuator channels carried, in order.
    @property
    def helper_framed_actuators(
        self: FrameLayout,  # self = layout (bytes) - packed observation and action record layout - type FrameLayout
    ) -> list[str]:  # return = names (1) - framed actuator channels in action-record order - type list[str]
        return [f.name for f in self.act_fields]

    # bytes of an OBS payload — u64 tick + B records.
    @property
    def packing_obs_payload_bytes(
        self: FrameLayout,  # self = layout (bytes) - packed observation and action record layout - type FrameLayout
    ) -> int:  # return = size (bytes) - OBS payload length, the tick and one observation record per world - type int scalar
        # an 8-byte tick precedes the world records.
        return 8 + self.n_batch * self.obs_record_bytes

    # bytes of an ACT payload — u64 tick, u32 write_mask, u32 reserved + B records.
    @property
    def packing_act_payload_bytes(
        self: FrameLayout,  # self = layout (bytes) - packed observation and action record layout - type FrameLayout
    ) -> int:  # return = size (bytes) - ACT payload length, the 16-byte prefix and one action record per world - type int scalar
        # the tick, write mask and reserved word take 16 bytes before the world records.
        return 16 + self.n_batch * self.act_record_bytes

    # the JSON row of one field in `packing_layout_description`.
    def _packing_field_row(
        self: FrameLayout,  # self = layout (bytes) - packed observation and action record layout - type FrameLayout
        f: WireField,  # f = field (bytes) - one field of the observation or action record - type WireField
    ) -> dict:  # return = row (1) - name, wire type, count, offset, shape and, for a channel, its range - type dict
        description = dict(name=f.name, dtype=f.dtype, count=f.count, offset=f.offset, shape=list(f.shape))
        if f.name in self.channels:          # the channel range - both sides range-check and clamp to it, so it is
            channel = self.channels[f.name]       # part of the contract (a C twin compiled for a 12-bit heater must not
            description.update(min=int(channel.min),
                max=int(channel.max))   # accept a 16-bit plant with the same u16 wire type)
        return description

    # return the serializable layout used in HELLO and the fingerprint.
    # include wire types, element counts, offsets, shapes, ranges, flags, and channel lists.
    # a matching integer width alone does not imply a matching channel range.
    def packing_layout_description(
        self: FrameLayout,  # self = layout (bytes) - packed observation and action record layout - type FrameLayout
    ) -> dict:  # return = description (1) - serializable layout with field rows, flag bits, record sizes and channel lists - type dict
        return {"protocol": PROTOCOL_VERSION, "profile": self.profile, "B": self.n_batch, "N": self.n_rings,
                "obs": [self._packing_field_row(f) for f in self.obs_fields],
                "act": [self._packing_field_row(f) for f in self.act_fields],
                "flag_bits": [dict(channel=b.channel, what=b.what, group=b.group, bit=b.bit) for b in self.flag_bits],
                "obs_record_bytes": self.obs_record_bytes, "act_record_bytes": self.act_record_bytes,
                "sensors": self.helper_framed_sensors, "actuators": self.helper_framed_actuators}

    # sha256 (16 hex) of `packing_layout_description`.
    def helper_layout_fingerprint(
        self: FrameLayout,  # self = layout (bytes) - packed observation and action record layout - type FrameLayout
    ) -> str:  # return = fingerprint (1) - first 16 hex digits of the sha256 of the sorted layout JSON - type str
        return hashlib.sha256(json.dumps(self.packing_layout_description(), sort_keys=True).encode()).hexdigest()[:16]

    # a numpy structured dtype of one world record (field names, wire types and byte offsets).
    def _packing_record_dtype(
        self: FrameLayout,  # self = layout (bytes) - packed observation and action record layout - type FrameLayout
        fields: tuple,  # fields = fields (bytes) - WireField entries of one record - type tuple
    ) -> np.dtype:  # return = dtype (1) - structured dtype of one world record with field names, wire types and byte offsets - type np.dtype
        # multi-element fields and the flags word are subarrays, other single-element fields are scalars, and the record has no padding.
        return np.dtype({"names": [f.name for f in fields],
                         "formats": [(f.dtype, (f.count,)) if f.count > 1 or f.name in ("flags",) else f.dtype
                                     for f in fields],
                         "offsets": [f.offset for f in fields],
                         "itemsize": sum(f.packing_field_nbytes for f in fields)})

    # structured dtype of one observation world record.
    @property
    def packing_obs_dtype(
        self: FrameLayout,  # self = layout (bytes) - packed observation and action record layout - type FrameLayout
    ) -> np.dtype:  # return = dtype (1) - structured dtype of one observation world record - type np.dtype
        return self._packing_record_dtype(self.obs_fields)

    # structured dtype of one action world record.
    @property
    def packing_act_dtype(
        self: FrameLayout,  # self = layout (bytes) - packed observation and action record layout - type FrameLayout
    ) -> np.dtype:  # return = dtype (1) - structured dtype of one action world record - type np.dtype
        return self._packing_record_dtype(self.act_fields)

    # codec
    # cache field metadata for observation and action encoding.
    # `vals` describes observation values.
    # `lo` and `hi` bound their elements.
    # `groups` describes packed flag words and bit positions.
    # `acts` describes action fields, including their ranges.
    # each record also keeps wire dtype, byte offset, byte count, output shape, and channel dtype.
    @cached_property
    def _packing_codec_plan(
        self: FrameLayout,  # self = layout (bytes) - packed observation and action record layout - type FrameLayout
    ) -> dict:  # return = plan (mixed units) - value fields, their element bounds, flag groups and action fields - type dict
        B = self.n_batch
        value_fields = []
        # flag words are planned as groups below, so only value fields join vals.
        for field_info in self.obs_fields:
            # the flags and dflags words hold bits rather than values.
            if field_info.name in ("flags", "dflags"):
                continue
            channel = self.channels[field_info.name]
            # keep the batched output shape and the channel dtype that decoding restores.
            value_fields.append((field_info.name, np.dtype(field_info.dtype), field_info.count, field_info.offset,
                field_info.packing_field_nbytes, (B,) + field_info.shape, channel.helper_channel_dtype))
        # repeat each channel's lower bound once per element, in value-field order, or leave it empty without value fields.
        lo = np.concatenate([np.full(v[2], int(self.channels[v[0]].min),
            np.int64) for v in value_fields]) if value_fields \
            else np.zeros(0, np.int64)
        # the upper bounds use the same element order.
        hi = np.concatenate([np.full(v[2], int(self.channels[v[0]].max),
            np.int64) for v in value_fields]) if value_fields \
            else np.zeros(0, np.int64)
        groups = []
        # each flag word collects the bits assigned to its group.
        for field_info in self.obs_fields:
            # only the flags and dflags words hold bits.
            if field_info.name not in ("flags", "dflags"):
                continue
            bits = []
            # flag_bits lists each group's bits in increasing bit position.
            for b in self.flag_bits:
                # bits of the other word are skipped.
                if b.group != field_info.name:
                    continue
                # a new-sample bit keeps one flag per word element.
                shape = (B, field_info.count)
                # a value bit instead takes its channel's shape.
                if b.what == "value":
                    # prepend the batch axis to the channel's per-world shape.
                    shape = (B,) +self.channels[b.channel].helper_world_shape({"B": B, "N": self.n_rings, "M": 1, "L": 1,
                                                                           "S": 1})
                bits.append((b.what, b.channel, np.uint64(b.bit), shape))
            shifts = np.array([int(b[2]) for b in bits], dtype=np.uint64)
            groups.append((field_info.name, field_info.count, np.dtype(field_info.dtype), field_info.offset,
                field_info.packing_field_nbytes, bits, shifts))
        action_fields = []
        # each action field also keeps its inclusive channel range for encoding and decoding checks.
        for field_info in self.act_fields:
            channel = self.channels[field_info.name]
            # keep the batched output shape, the channel dtype and the range.
            action_fields.append((field_info.name, np.dtype(field_info.dtype), field_info.count, field_info.offset,
                field_info.packing_field_nbytes, (B,) + field_info.shape, channel.helper_channel_dtype,
                         int(channel.min), int(channel.max)))
        return {"vals": value_fields, "lo": lo, "hi": hi, "groups": groups, "acts": action_fields}

    # the BridgeError that names the first field with an element of `a` (B, total count) outside [lo, hi].
    # `names_counts` — (name, element count) of each field, in the column order of `a`.
    # axes - B = simulated worlds, C = value elements of all value fields in column order.
    def _validation_range_error(
        self: FrameLayout,  # self = layout (bytes) - packed observation and action record layout - type FrameLayout
        names_counts: list[tuple[str, int]],  # names_counts = fields (1) - channel name and element count of each value field in column order - type list[tuple[str, int]]
        a: np.ndarray,  # a = values (codes) - concatenated value-field elements, shape (B, C) - type int64 ndarray
        lo: np.ndarray,  # lo = minimum (codes) - inclusive lower bound of each column, shape (C,) - type int64 ndarray
        hi: np.ndarray,  # hi = maximum (codes) - inclusive upper bound of each column, shape (C,) - type int64 ndarray
    ) -> BridgeError:  # return = error (1) - error naming the channel range of the first field with an out-of-range element - type BridgeError
        # find the first column holding any out-of-range element in any world.
        bad_column = np.flatnonzero(((a < lo) | (a > hi)).any(axis=0))[0]
        column_offset = 0
        # walk the fields in column order to find the one containing that column.
        for name, count in names_counts:
            # earlier fields end before column_offset, so a column below column_offset + count is in this field.
            if bad_column < column_offset + count:
                channel = self.channels[name]
                # report the range of the channel that owns the column.
                return BridgeError(f"{name}: value outside the channel range [{channel.min}, {channel.max}] cannot be framed")
            column_offset += count
        return BridgeError("value outside its channel range")              # pragma: no cover

    # encode the tick and framed sensor values plus new-sample flags.
    # check integer values against channel ranges before narrowing the wire type, which could otherwise wrap.
    # pack boolean values and new flags into words.
    # axes - B = simulated worlds.
    def packing_encode_obs(
        self: FrameLayout,  # self = layout (bytes) - packed observation and action record layout - type FrameLayout
        tick: int,  # tick = time (ticks) - controller edge of this observation - type int scalar
        sensors: Mapping[str, np.ndarray],  # sensors = readings (channel units) - named arrays with one leading axis for worlds, shape (B, ...) followed by the channel's own axes - type Mapping[str, np.ndarray]
        new: Mapping[str, np.ndarray],  # new = arrivals (1) - named Boolean arrays marking a fresh reading at this edge, shape (B, ...) followed by the arrival axes - type Mapping[str, np.ndarray]
    ) -> bytes:  # return = payload (bytes) - u64 tick followed by one observation record per world - type bytes
        B = self.n_batch
        plan = self._packing_codec_plan
        buffer = np.empty((B, self.obs_record_bytes), dtype=np.uint8)
        value_fields = plan["vals"]
        # value fields are range-checked together and then narrowed into their byte spans.
        if value_fields:
            columns = []
            # flatten each value channel to one int64 row per world.
            for name, _wire_dtype, count, *_ in value_fields:
                a = np.asarray(sensors[name])
                if a.dtype == np.uint64:  # cap uint64 values at the int64 maximum so the int64 cast cannot wrap them negative.
                    a = np.minimum(a, np.uint64(2**63 - 1))
                columns.append(a.reshape(B, count).astype(np.int64, copy=False))
            all_values = np.concatenate(columns, axis=1)
            # check every value against its channel range before narrowing, which could otherwise wrap.
            if (all_values < plan["lo"]).any() or (all_values > plan["hi"]).any():
                raise self._validation_range_error([(v[0], v[2]) for v in value_fields], all_values, plan["lo"], plan["hi"])
            # write each value field into its byte span.
            for (name, wire_dtype, count, offset, nbytes, _shape, _chan_dtype), column in zip(value_fields, columns):
                # narrow to the wire type and store its little-endian bytes for every world.
                buffer[:, offset:offset + nbytes] = column.astype(wire_dtype).view(np.uint8).reshape(B, nbytes)
        # pack each flag word from its value and new-sample bits.
        for _group, count, wire_dtype, offset, nbytes, bits, shifts in plan["groups"]:
            # a value bit reads the sensor value, while a new bit reads the new-sample flag.
            bit_values = np.stack([np.asarray(sensors[ch] if what == "value" else new[ch]).reshape(B, count)
                                   for what, ch, _bit, _shape in bits], axis=-1)
            # shift each bit to its position and OR the bits into one word per element.
            words = np.bitwise_or.reduce(bit_values.astype(np.uint64) << shifts, axis=-1)
            buffer[:, offset:offset + nbytes] = words.astype(wire_dtype).view(np.uint8).reshape(B, nbytes)
        # the u64 tick precedes the world records.
        return struct.pack("<Q", int(tick)) + buffer.tobytes()

    # decode an observation payload into tick, sensor arrays, and new flags.
    # require the exact payload size.
    # restore each value to its channel dtype and shape with a leading batch axis.
    # axes - B = simulated worlds, K = elements of a flag word, N rings for flags or 1 for dflags.
    def packing_decode_obs(
        self: FrameLayout,  # self = layout (bytes) - packed observation and action record layout - type FrameLayout
        payload: bytes,  # payload = payload (bytes) - body of an OBS frame - type bytes
    ) -> tuple[
        int,  # return[0] = tick (ticks) - controller edge carried by the frame - type int scalar
        dict[str, np.ndarray],  # return[1] = sensors (channel units) - framed sensor arrays in their channel dtypes, each shape (B, ...) followed by the channel's own axes - type dict[str, np.ndarray]
        dict[str, np.ndarray],  # return[2] = new (1) - Boolean new-sample flags of the framed sensors, each shape (B, K) - type dict[str, np.ndarray]
    ]:
        # a payload of any other length belongs to another layout.
        if len(payload) != self.packing_obs_payload_bytes:
            raise BridgeError(f"OBS payload of {len(payload)} bytes, layout needs {self.packing_obs_payload_bytes}")
        B = self.n_batch
        plan = self._packing_codec_plan
        tick = struct.unpack_from("<Q", payload, 0)[0]
        # view the world records after the 8-byte tick.
        buffer = np.frombuffer(payload, dtype=np.uint8, offset=8).reshape(B, self.obs_record_bytes)
        sensors: dict[str, np.ndarray] = {}
        new: dict[str, np.ndarray] = {}
        # restore each value field from its byte span.
        for name, wire_dtype, count, offset, nbytes, shape, chan_dtype in plan["vals"]:
            # copy the span, read it as the wire type and convert to the channel dtype and shape.
            sensors[name] = np.ascontiguousarray(buffer[:, offset:offset + nbytes]).view(wire_dtype).reshape(
                shape).astype(chan_dtype)
        # unpack each flag word into its value and new-sample bits.
        for _group, count, wire_dtype, offset, nbytes, bits, shifts in plan["groups"]:
            # widen each word to uint64 with a trailing axis that broadcasts against the bit shifts.
            words = np.ascontiguousarray(buffer[:, offset:offset + nbytes]).view(wire_dtype).reshape(B, count,
                1).astype(
                np.uint64)
            all_bits = ((words >> shifts) & np.uint64(1)).astype(bool)          # (B, count, bits)
            # route each bit to the sensor values or to the new-sample flags.
            for j, (what, ch, _bit, shape) in enumerate(bits):
                flag_values = np.ascontiguousarray(all_bits[:, :, j])
                # a value bit takes its channel shape.
                if what == "value":
                    sensors[ch] = flag_values.reshape(shape)
                else:  # a new-sample bit keeps one flag per word element.
                    new[ch] = flag_values
        return (
            int(tick),
            sensors,
            new,
        )

    # encode written actions and set their corresponding write-mask bits.
    # require integer codes within channel ranges.
    # leave omitted fields unwritten so the plant retains its previous command.
    # axes - B = simulated worlds.
    def packing_encode_act(
        self: FrameLayout,  # self = layout (bytes) - packed observation and action record layout - type FrameLayout
        tick: int,  # tick = time (ticks) - controller edge echoed from the matching OBS - type int scalar
        actions: Mapping[str, np.ndarray],  # actions = commands (codes) - values to write for each named actuator, shape (B, ...) followed by the channel's own axes - type Mapping[str, np.ndarray]
    ) -> bytes:  # return = payload (bytes) - u64 tick, u32 write mask, u32 zero word and one action record per world - type bytes
        B = self.n_batch
        buffer = np.zeros((B, self.act_record_bytes), dtype=np.uint8)
        mask = 0
        # each written action field is encoded and sets its write-mask bit j.
        for j, (name, wire_dtype, count, offset, nbytes, _shape, _chan_dtype, lo, hi) in enumerate(self._packing_codec_plan["acts"]):
            # an omitted field stays unwritten so the plant retains its previous command.
            if name not in actions:
                continue
            values = np.asarray(actions[name])
            # actions must be integer codes.
            if values.dtype.kind not in "biu":
                raise BridgeError(f"{name}: integer codes expected, got {values.dtype}")
            if values.dtype == np.uint64:  # cap uint64 values at the int64 maximum so the int64 cast cannot wrap them negative.
                values = np.minimum(values, np.uint64(2**63 - 1))
            values = values.reshape(B, count).astype(np.int64, copy=False)
            # check the range before narrowing to the wire type, which could otherwise wrap.
            if values.size and (values.min() < lo or values.max() > hi):
                raise BridgeError(f"{name}: value outside the channel range [{lo}, {hi}] cannot be framed")
            # store the narrowed bytes and mark the field as written.
            buffer[:, offset:offset + nbytes] = values.astype(wire_dtype).view(np.uint8).reshape(B, nbytes)
            mask |= 1 << j
        # the tick, the write mask and a reserved zero word precede the world records.
        return struct.pack("<QII", int(tick), mask, 0) + buffer.tobytes()

    # decode tick, write mask, and written action arrays from a payload.
    # require the exact size, valid mask bits, and values inside channel ranges.
    # return arrays in their declared channel dtypes.
    # axes - B = simulated worlds.
    def packing_decode_act(
        self: FrameLayout,  # self = layout (bytes) - packed observation and action record layout - type FrameLayout
        payload: bytes,  # payload = payload (bytes) - body of an ACT frame - type bytes
    ) -> tuple[
        int,  # return[0] = tick (ticks) - controller edge carried by the frame - type int scalar
        int,  # return[1] = mask (1) - write mask with bit j set when action field j was written - type int scalar
        dict[str, np.ndarray],  # return[2] = actions (codes) - written action arrays in their channel dtypes, each shape (B, ...) followed by the channel's own axes - type dict[str, np.ndarray]
    ]:
        # a payload of any other length belongs to another layout.
        if len(payload) != self.packing_act_payload_bytes:
            raise BridgeError(f"ACT payload of {len(payload)} bytes, layout needs {self.packing_act_payload_bytes}")
        B = self.n_batch
        tick, mask, _reserved = struct.unpack_from("<QII", payload, 0)
        # a bit at or above the number of action fields names no field.
        if mask >> len(self.act_fields):
            raise BridgeError(f"write_mask 0x{mask:x} sets bits beyond the {len(self.act_fields)} action fields")
        buffer = np.frombuffer(payload, dtype=np.uint8, offset=16).reshape(B, self.act_record_bytes)
        out = {}
        # decode only the fields whose write-mask bit is set.
        for j, (name, wire_dtype, count, offset, nbytes, shape, chan_dtype, lo, hi) in enumerate(self._packing_codec_plan["acts"]):
            # bit j marks action field j as written.
            if mask >> j & 1:
                # read the span as the wire type and widen it to int64 for the range check.
                values = np.ascontiguousarray(buffer[:, offset:offset + nbytes]).view(wire_dtype).reshape(shape).astype(
                    np.int64)
                # a value outside the channel range is refused.
                if values.size and (values.min() < lo or values.max() > hi):
                    raise BridgeError(f"{name}: value outside the channel range [{lo}, {hi}] in an ACT frame")
                out[name] = values.astype(chan_dtype)
        return (
            int(tick),
            int(mask),
            out,
        )
