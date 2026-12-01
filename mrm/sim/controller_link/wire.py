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
_MAX_PAYLOAD = 1 << 24          # 16 MiB - far above any frame (g26 full profile - 539 bytes per world), so a corrupted length word fails at once instead of allocating up to 1 GiB


# protocol violation, version or layout mismatch, a remote error, or a lost peer.
class BridgeError(RuntimeError):
    pass


# frame layout
# narrowest little-endian numpy integer type holding [lo, hi].
def _helper_wire_int_type(
    lo: int,
    hi: int,
    name: str,
) -> str:
    if lo >= 0:
        for wire_type in ("<u1", "<u2", "<u4", "<u8"):
            if hi <= np.iinfo(np.dtype(wire_type)).max:
                return wire_type
    else:
        for wire_type in ("<i1", "<i2", "<i4", "<i8"):
            info = np.iinfo(np.dtype(wire_type))
            if lo >= info.min and hi <= info.max:
                return wire_type
    raise BridgeError(f"{name}: range [{lo}, {hi}] fits no 64-bit integer")


# narrowest unsigned little-endian numpy type (u8 to u64) with room for `nbits` flag bits.
def _helper_flag_word_type(
    nbits: int,
    group: str,
) -> str:
    for wire_type, capacity_bits in (("<u1", 8), ("<u2", 16), ("<u4", 32), ("<u8", 64)):
        if nbits <= capacity_bits:
            return wire_type
    raise BridgeError(f"{nbits} flag bits in {group}: more than 64")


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

    @property
    def packing_field_nbytes(self: WireField) -> int:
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
        cls: type[FrameLayout],
        spec: ControllerSpec,
        profile: str = "full",
        *,
        sensors: Sequence[str] | None = None,
        actuators: Sequence[str] | None = None,
    ) -> "FrameLayout":
        # 1.
        # choose channels and retain their spec order
        obs_order = [field_info.name for field_info in spec.layout.obs]
        act_order = [field_info.name for field_info in spec.layout.act]
        if sensors is not None or actuators is not None:
            used_profile = "custom"
            obs_names = list(sensors if sensors is not None else obs_order)
            act_names = list(actuators if actuators is not None else act_order)
        elif profile == "full":
            used_profile, obs_names, act_names = "full", obs_order, act_order
        elif profile == "minimal":
            used_profile = "minimal"
            act_names = [a for a in ("tx.heater", "tx.bias") if a in act_order]
            want = {"tx.monitor.latest", "monitor_valid", "adc_overrange"} | {a + ".applied" for a in act_names}
            obs_names = [channel_name for channel_name in obs_order if channel_name in want or channel_name.startswith("temp.")]
        else:
            raise BridgeError(f"unknown bridge profile {profile!r}; use one of {PROFILES} or sensors=/actuators=")
        unknown = ([channel_name for channel_name in obs_names if channel_name not in obs_order]
                   + [channel_name for channel_name in act_names if channel_name not in act_order])
        if unknown:
            raise BridgeError(f"channels {unknown} are not sensors exposed to / actuators bound to the controller "
                              f"in this spec")
        for channel_name in list(obs_names):               # a sample block is meaningless without its valid-entry count
            count_channel = spec.channels[channel_name].count_channel if channel_name in spec.channels else None
            if count_channel is not None and count_channel not in obs_names:
                obs_names.append(count_channel)
        for a in act_names:                     # include the applied register to preserve warm-start held commands
            readback = a + ".applied"
            if readback in obs_order and readback not in obs_names:
                obs_names.append(readback)
        obs_names = [channel_name for channel_name in obs_order if channel_name in set(obs_names)]          # spec order, whatever the request order
        act_names = [channel_name for channel_name in act_order if channel_name in set(act_names)]
        if len(act_names) > 32:
            raise BridgeError("more than 32 action fields (write_mask is 32 bits)")
        dims = spec.helper_dimensions
        channels: dict[str, ChannelSpec] = {channel_name: spec.channels[channel_name] for channel_name in obs_names + act_names}

        # 2.
        # pack observation values first, then boolean and new-sample flag words
        obs_fields: list[WireField] = []
        bits: dict[str, list[FlagBit]] = {"flags": [], "dflags": []}
        offset = 0

        def helper_flag_group(
            shape: tuple,
            name: str,
        ) -> str:
            if shape == (int(spec.n_rings),) and "N" in spec.channels[name].shape:
                return "flags"
            if shape == (1,):
                return "dflags"
            raise BridgeError(f"{name}: flag shape {shape} is neither per ring (N,) nor per world (1,)")

        for channel_name in obs_names:
            channel = channels[channel_name]
            element_shape = channel.helper_world_shape(dims)
            flag_shape = channel.helper_arrival_shape(dims)
            if channel.helper_channel_dtype.kind == "b":
                group = helper_flag_group(element_shape, channel_name)
                bits[group].append(FlagBit(channel_name, "value", group, len(bits[group])))
            else:
                count = int(np.prod(element_shape)) if element_shape else 1
                obs_fields.append(WireField(channel_name, _helper_wire_int_type(int(channel.min), int(channel.max),
                    channel_name), count, offset,
                                            tuple(element_shape)))
                offset += obs_fields[-1].packing_field_nbytes
            group = helper_flag_group(flag_shape if flag_shape else (1,), channel_name)
            bits[group].append(FlagBit(channel_name, "new", group, len(bits[group])))
        for group, count in (("flags", int(spec.n_rings)), ("dflags", 1)):
            if bits[group]:
                obs_fields.append(WireField(group, _helper_flag_word_type(len(bits[group]), group), count, offset, (count,)))
                offset += obs_fields[-1].packing_field_nbytes
        observation_bytes = offset

        # 3.
        # the action record
        act_fields: list[WireField] = []
        offset = 0
        for channel_name in act_names:
            channel = channels[channel_name]
            element_shape = channel.helper_world_shape(dims)
            count = int(np.prod(element_shape)) if element_shape else 1
            act_fields.append(WireField(channel_name, _helper_wire_int_type(int(channel.min), int(channel.max), channel_name),
                count, offset, tuple(element_shape)))
            offset += act_fields[-1].packing_field_nbytes
        if max(8 + int(spec.n_batch) * observation_bytes, 16 + int(spec.n_batch) * offset) > _MAX_PAYLOAD:
            raise BridgeError(f"B = {spec.n_batch} worlds of {observation_bytes} bytes exceed the {_MAX_PAYLOAD}-byte frame "
                              f"limit; bridge fewer worlds or a smaller profile")
        return cls(profile=used_profile, n_batch=int(spec.n_batch), n_rings=int(spec.n_rings),
                   obs_fields=tuple(obs_fields), act_fields=tuple(act_fields),
                   flag_bits=tuple(bits["flags"] + bits["dflags"]), obs_record_bytes=observation_bytes,
                   act_record_bytes=offset, channels=channels)

    # description
    # sensor channels carried (value fields and bool flag channels), in order.
    @property
    def helper_framed_sensors(self: FrameLayout) -> list[str]:
        out = [f.name for f in self.obs_fields if f.name not in ("flags", "dflags")]
        out += [b.channel for b in self.flag_bits if b.what == "value"]
        return [n for n in self.channels if n in set(out)]

    # actuator channels carried, in order.
    @property
    def helper_framed_actuators(self: FrameLayout) -> list[str]:
        return [f.name for f in self.act_fields]

    # bytes of an OBS payload — u64 tick + B records.
    @property
    def packing_obs_payload_bytes(self: FrameLayout) -> int:
        return 8 + self.n_batch * self.obs_record_bytes

    # bytes of an ACT payload — u64 tick, u32 write_mask, u32 reserved + B records.
    @property
    def packing_act_payload_bytes(self: FrameLayout) -> int:
        return 16 + self.n_batch * self.act_record_bytes

    # the JSON row of one field in `packing_layout_description`.
    def _packing_field_row(
        self: FrameLayout,
        f: WireField,
    ) -> dict:
        description = dict(name=f.name, dtype=f.dtype, count=f.count, offset=f.offset, shape=list(f.shape))
        if f.name in self.channels:          # the channel range - both sides range-check and clamp to it, so it is
            channel = self.channels[f.name]       # part of the contract (a C twin compiled for a 12-bit heater must not
            description.update(min=int(channel.min),
                max=int(channel.max))   # accept a 16-bit plant with the same u16 wire type)
        return description

    # return the serializable layout used in HELLO and the fingerprint.
    # include wire types, element counts, offsets, shapes, ranges, flags, and channel lists.
    # a matching integer width alone does not imply a matching channel range.
    def packing_layout_description(self: FrameLayout) -> dict:
        return {"protocol": PROTOCOL_VERSION, "profile": self.profile, "B": self.n_batch, "N": self.n_rings,
                "obs": [self._packing_field_row(f) for f in self.obs_fields],
                "act": [self._packing_field_row(f) for f in self.act_fields],
                "flag_bits": [dict(channel=b.channel, what=b.what, group=b.group, bit=b.bit) for b in self.flag_bits],
                "obs_record_bytes": self.obs_record_bytes, "act_record_bytes": self.act_record_bytes,
                "sensors": self.helper_framed_sensors, "actuators": self.helper_framed_actuators}

    # sha256 (16 hex) of `packing_layout_description`.
    def helper_layout_fingerprint(self: FrameLayout) -> str:
        return hashlib.sha256(json.dumps(self.packing_layout_description(), sort_keys=True).encode()).hexdigest()[:16]

    # a numpy structured dtype of one world record (field names, wire types and byte offsets).
    def _packing_record_dtype(
        self: FrameLayout,
        fields: tuple,
    ) -> np.dtype:
        return np.dtype({"names": [f.name for f in fields],
                         "formats": [(f.dtype, (f.count,)) if f.count > 1 or f.name in ("flags",) else f.dtype
                                     for f in fields],
                         "offsets": [f.offset for f in fields],
                         "itemsize": sum(f.packing_field_nbytes for f in fields)})

    # structured dtype of one observation world record.
    @property
    def packing_obs_dtype(self: FrameLayout) -> np.dtype:
        return self._packing_record_dtype(self.obs_fields)

    # structured dtype of one action world record.
    @property
    def packing_act_dtype(self: FrameLayout) -> np.dtype:
        return self._packing_record_dtype(self.act_fields)

    # codec
    # cache field metadata for observation and action encoding.
    # `vals` describes observation values.
    # `lo` and `hi` bound their elements.
    # `groups` describes packed flag words and bit positions.
    # `acts` describes action fields, including their ranges.
    # each record also keeps wire dtype, byte offset, byte count, output shape, and channel dtype.
    @cached_property
    def _packing_codec_plan(self: FrameLayout) -> dict:
        B = self.n_batch
        value_fields = []
        for field_info in self.obs_fields:
            if field_info.name in ("flags", "dflags"):
                continue
            channel = self.channels[field_info.name]
            value_fields.append((field_info.name, np.dtype(field_info.dtype), field_info.count, field_info.offset,
                field_info.packing_field_nbytes, (B,) + field_info.shape, channel.helper_channel_dtype))
        lo = np.concatenate([np.full(v[2], int(self.channels[v[0]].min),
            np.int64) for v in value_fields]) if value_fields \
            else np.zeros(0, np.int64)
        hi = np.concatenate([np.full(v[2], int(self.channels[v[0]].max),
            np.int64) for v in value_fields]) if value_fields \
            else np.zeros(0, np.int64)
        groups = []
        for field_info in self.obs_fields:
            if field_info.name not in ("flags", "dflags"):
                continue
            bits = []
            for b in self.flag_bits:
                if b.group != field_info.name:
                    continue
                shape = (B, field_info.count)
                if b.what == "value":
                    shape = (B,) + self.channels[b.channel].helper_world_shape({"B": B, "N": self.n_rings, "M": 1, "L": 1,
                                                                           "S": 1})
                bits.append((b.what, b.channel, np.uint64(b.bit), shape))
            shifts = np.array([int(b[2]) for b in bits], dtype=np.uint64)
            groups.append((field_info.name, field_info.count, np.dtype(field_info.dtype), field_info.offset,
                field_info.packing_field_nbytes, bits, shifts))
        action_fields = []
        for field_info in self.act_fields:
            channel = self.channels[field_info.name]
            action_fields.append((field_info.name, np.dtype(field_info.dtype), field_info.count, field_info.offset,
                field_info.packing_field_nbytes, (B,) + field_info.shape, channel.helper_channel_dtype,
                         int(channel.min), int(channel.max)))
        return {"vals": value_fields, "lo": lo, "hi": hi, "groups": groups, "acts": action_fields}

    # the BridgeError that names the first field with an element of `a` (B, total count) outside [lo, hi].
    # `names_counts` — (name, element count) of each field, in the column order of `a`.
    def _validation_range_error(
        self: FrameLayout,
        names_counts,
        a: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
    ) -> BridgeError:
        bad_column = np.flatnonzero(((a < lo) | (a > hi)).any(axis=0))[0]
        column_offset = 0
        for name, count in names_counts:
            if bad_column < column_offset + count:
                channel = self.channels[name]
                return BridgeError(f"{name}: value outside the channel range [{channel.min}, {channel.max}] cannot be framed")
            column_offset += count
        return BridgeError("value outside its channel range")              # pragma: no cover

    # encode the tick and framed sensor values plus new-sample flags.
    # check integer values against channel ranges before narrowing the wire type, which could otherwise wrap.
    # pack boolean values and new flags into words.
    def packing_encode_obs(
        self: FrameLayout,
        tick: int,
        sensors: Mapping[str, np.ndarray],
        new: Mapping[str, np.ndarray],
    ) -> bytes:
        B = self.n_batch
        plan = self._packing_codec_plan
        buffer = np.empty((B, self.obs_record_bytes), dtype=np.uint8)
        value_fields = plan["vals"]
        if value_fields:
            columns = []
            for name, _wire_dtype, count, *_ in value_fields:
                a = np.asarray(sensors[name])
                if a.dtype == np.uint64:
                    a = np.minimum(a, np.uint64(2**63 - 1))
                columns.append(a.reshape(B, count).astype(np.int64, copy=False))
            all_values = np.concatenate(columns, axis=1)
            if (all_values < plan["lo"]).any() or (all_values > plan["hi"]).any():
                raise self._validation_range_error([(v[0], v[2]) for v in value_fields], all_values, plan["lo"], plan["hi"])
            for (name, wire_dtype, count, offset, nbytes, _shape, _chan_dtype), column in zip(value_fields, columns):
                buffer[:, offset:offset + nbytes] = column.astype(wire_dtype).view(np.uint8).reshape(B, nbytes)
        for _group, count, wire_dtype, offset, nbytes, bits, shifts in plan["groups"]:
            bit_values = np.stack([np.asarray(sensors[ch] if what == "value" else new[ch]).reshape(B, count)
                                   for what, ch, _bit, _shape in bits], axis=-1)
            words = np.bitwise_or.reduce(bit_values.astype(np.uint64) << shifts, axis=-1)
            buffer[:, offset:offset + nbytes] = words.astype(wire_dtype).view(np.uint8).reshape(B, nbytes)
        return struct.pack("<Q", int(tick)) + buffer.tobytes()

    # decode an observation payload into tick, sensor arrays, and new flags.
    # require the exact payload size.
    # restore each value to its channel dtype and shape with a leading batch axis.
    def packing_decode_obs(
        self: FrameLayout,
        payload: bytes,
    ) -> tuple[
        int,
        dict[str, np.ndarray],
        dict[str, np.ndarray],
    ]:
        if len(payload) != self.packing_obs_payload_bytes:
            raise BridgeError(f"OBS payload of {len(payload)} bytes, layout needs {self.packing_obs_payload_bytes}")
        B = self.n_batch
        plan = self._packing_codec_plan
        tick = struct.unpack_from("<Q", payload, 0)[0]
        buffer = np.frombuffer(payload, dtype=np.uint8, offset=8).reshape(B, self.obs_record_bytes)
        sensors: dict[str, np.ndarray] = {}
        new: dict[str, np.ndarray] = {}
        for name, wire_dtype, count, offset, nbytes, shape, chan_dtype in plan["vals"]:
            sensors[name] = np.ascontiguousarray(buffer[:, offset:offset + nbytes]).view(wire_dtype).reshape(
                shape).astype(chan_dtype)
        for _group, count, wire_dtype, offset, nbytes, bits, shifts in plan["groups"]:
            words = np.ascontiguousarray(buffer[:, offset:offset + nbytes]).view(wire_dtype).reshape(B, count,
                1).astype(
                np.uint64)
            all_bits = ((words >> shifts) & np.uint64(1)).astype(bool)          # (B, count, bits)
            for j, (what, ch, _bit, shape) in enumerate(bits):
                flag_values = np.ascontiguousarray(all_bits[:, :, j])
                if what == "value":
                    sensors[ch] = flag_values.reshape(shape)
                else:
                    new[ch] = flag_values
        return (
            int(tick),
            sensors,
            new,
        )

    # encode written actions and set their corresponding write-mask bits.
    # require integer codes within channel ranges.
    # leave omitted fields unwritten so the plant retains its previous command.
    def packing_encode_act(
        self: FrameLayout,
        tick: int,
        actions: Mapping[str, np.ndarray],
    ) -> bytes:
        B = self.n_batch
        buffer = np.zeros((B, self.act_record_bytes), dtype=np.uint8)
        mask = 0
        for j, (name, wire_dtype, count, offset, nbytes, _shape, _chan_dtype, lo, hi) in enumerate(self._packing_codec_plan["acts"]):
            if name not in actions:
                continue
            values = np.asarray(actions[name])
            if values.dtype.kind not in "biu":
                raise BridgeError(f"{name}: integer codes expected, got {values.dtype}")
            if values.dtype == np.uint64:
                values = np.minimum(values, np.uint64(2**63 - 1))
            values = values.reshape(B, count).astype(np.int64, copy=False)
            if values.size and (values.min() < lo or values.max() > hi):
                raise BridgeError(f"{name}: value outside the channel range [{lo}, {hi}] cannot be framed")
            buffer[:, offset:offset + nbytes] = values.astype(wire_dtype).view(np.uint8).reshape(B, nbytes)
            mask |= 1 << j
        return struct.pack("<QII", int(tick), mask, 0) + buffer.tobytes()

    # decode tick, write mask, and written action arrays from a payload.
    # require the exact size, valid mask bits, and values inside channel ranges.
    # return arrays in their declared channel dtypes.
    def packing_decode_act(
        self: FrameLayout,
        payload: bytes,
    ) -> tuple[
        int,
        int,
        dict[str, np.ndarray],
    ]:
        if len(payload) != self.packing_act_payload_bytes:
            raise BridgeError(f"ACT payload of {len(payload)} bytes, layout needs {self.packing_act_payload_bytes}")
        B = self.n_batch
        tick, mask, _reserved = struct.unpack_from("<QII", payload, 0)
        if mask >> len(self.act_fields):
            raise BridgeError(f"write_mask 0x{mask:x} sets bits beyond the {len(self.act_fields)} action fields")
        buffer = np.frombuffer(payload, dtype=np.uint8, offset=16).reshape(B, self.act_record_bytes)
        out = {}
        for j, (name, wire_dtype, count, offset, nbytes, shape, chan_dtype, lo, hi) in enumerate(self._packing_codec_plan["acts"]):
            if mask >> j & 1:
                values = np.ascontiguousarray(buffer[:, offset:offset + nbytes]).view(wire_dtype).reshape(shape).astype(
                    np.int64)
                if values.size and (values.min() < lo or values.max() > hi):
                    raise BridgeError(f"{name}: value outside the channel range [{lo}, {hi}] in an ACT frame")
                out[name] = values.astype(chan_dtype)
        return (
            int(tick),
            int(mask),
            out,
        )
