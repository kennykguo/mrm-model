# Lay out the observation and action arrays in the controller interface.
from __future__ import annotations

import enum
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from mrm.core.channel_layout.channel import (
    ChannelError,
    ChannelSpec,
)

ABI_VERSION = 1           # version of this layout - it changes only when the layout rules change


OBS_HEADER = 4            # obs_i64[0:4] = [tick, active_ring (-1 = all rings), reserved, reserved]


OBS_TICK = 0              # obs_i64[OBS_TICK] - the plant tick of this controller step


OBS_ACTIVE_RING = 1       # obs_i64[OBS_ACTIVE_RING] - the ring a round-robin step updates - -1 = every ring


# Fixed ids of the v1 sensor channels in the ABI offset tables.
# values never change - append only.
class ObsId(enum.IntEnum):
    TX_MONITOR_SAMPLES = 0
    TX_MONITOR_SAMPLE_TICKS = 1
    TX_MONITOR_COUNT = 2
    TX_MONITOR_LATEST = 3
    HEATER_READBACK_V = 4
    HEATER_READBACK_I = 5
    TX_ONES_COUNT = 6
    TX_BITS = 7
    DATAPATH_BITSTAT_ABOVE = 8
    RX_ERROR_COUNT = 9
    RX_ERROR_COUNT_VALID = 10
    MONITOR_VALID = 11
    ADC_OVERRANGE = 12
    TX_HEATER_APPLIED = 13
    TX_BIAS_APPLIED = 14


TEMP_ID_BASE = 15         # temp.<name> channels get TEMP_ID_BASE + s, in temp_sensors order


# Fixed ids of the v1 actuator channels in the ABI offset table.
# values never change - append only.
class ActId(enum.IntEnum):
    TX_HEATER = 0
    TX_BIAS = 1
    TX_ASSIGNMENT = 2
    DATAPATH_BITSTAT_THRESHOLD = 3
    MONITOR_PGA_SELECT = 4
    LASER_TUNE = 5


OBS_ID_BY_NAME: dict[str, int] = {
    "tx.monitor.samples": ObsId.TX_MONITOR_SAMPLES, "tx.monitor.sample_ticks": ObsId.TX_MONITOR_SAMPLE_TICKS,
    "tx.monitor.count": ObsId.TX_MONITOR_COUNT, "tx.monitor.latest": ObsId.TX_MONITOR_LATEST,
    "heater.readback_v": ObsId.HEATER_READBACK_V, "heater.readback_i": ObsId.HEATER_READBACK_I,
    "tx.ones_count": ObsId.TX_ONES_COUNT, "tx.bits": ObsId.TX_BITS,
    "datapath.bitstat_above": ObsId.DATAPATH_BITSTAT_ABOVE, "rx.error_count": ObsId.RX_ERROR_COUNT,
    "rx.error_count_valid": ObsId.RX_ERROR_COUNT_VALID, "monitor_valid": ObsId.MONITOR_VALID,
    "adc_overrange": ObsId.ADC_OVERRANGE, "tx.heater.applied": ObsId.TX_HEATER_APPLIED,
    "tx.bias.applied": ObsId.TX_BIAS_APPLIED,
}


ACT_ID_BY_NAME: dict[str, int] = {
    "tx.heater": ActId.TX_HEATER, "tx.bias": ActId.TX_BIAS, "tx.assignment": ActId.TX_ASSIGNMENT,
    "datapath.bitstat_threshold": ActId.DATAPATH_BITSTAT_THRESHOLD, "monitor.pga_select": ActId.MONITOR_PGA_SELECT,
    "laser.tune": ActId.LASER_TUNE,
}


# one channel's place in a flat vector - offset, element shape (without B), size, id and dtype.
@dataclass(frozen=True)
class Field:
    name: str
    offset: int
    shape: tuple
    size: int
    ch_id: int
    dtype: str


# locate each world's channels inside flat int64 observation and action vectors.
# observations contain the header, then sensor values, then new-sample flags, all in channel order.
# actions contain only actuators owned by the controller.
# each field uses row-major order.
# bool is 0/1.
# offset tables use ObsId, ActId, or TEMP_ID_BASE+sensor_index.
# compiled code can look up a channel without knowing ring or sample counts at compile time.
# see mrm.control.api.helper_sensor_channel_offset.
@dataclass(frozen=True)
class AbiLayout:
    version: int
    dims: tuple
    obs: tuple
    new: tuple
    act: tuple
    obs_size: int
    act_size: int
    n_obs_ids: int
    n_act_ids: int

    # the field called `name` in `fields`, or ChannelError.
    def _find(self, fields: tuple, name: str) -> Field:
        for field in fields:
            if field.name == name:
                return field
        raise ChannelError(f"channel {name!r} is not in this layout (have {[field.name for field in fields]})")

    # Place of sensor channel `name` in obs_i64.
    def obs_field(self, name: str) -> Field:
        return self._find(self.obs, name)

    # Place of the new-sample flags of sensor channel `name` in obs_i64.
    def new_field(self, name: str) -> Field:
        return self._find(self.new, name)

    # Place of actuator channel `name` in act_i64.
    def act_field(self, name: str) -> Field:
        return self._find(self.act, name)

    # Offsets of `fields` indexed by channel id, length n (-1 for an id that is not in `fields`).
    def _table(self, fields: tuple, n: int) -> np.ndarray:
        offsets = np.full(n, -1, dtype=np.int64)
        for field in fields:
            offsets[field.ch_id] = field.offset
        return offsets

    # offset of every sensor id in obs_i64 (-1 if absent).
    def obs_table(self) -> np.ndarray:
        return self._table(self.obs, self.n_obs_ids)

    # offset of every sensor id's new-sample flags in obs_i64 (-1 if absent).
    def new_table(self) -> np.ndarray:
        return self._table(self.new, self.n_obs_ids)

    # offset of every actuator id in act_i64 (-1 if absent or not bound to the controller).
    def act_table(self) -> np.ndarray:
        return self._table(self.act, self.n_act_ids)

    # Rows {vector, name, id, offset, size, shape, dtype} for docs, the binary bridge and golden vectors.
    def describe(self) -> list[dict]:
        rows = [dict(vector="obs", name=n, id=-1, offset=o, size=1, shape=(), dtype="int64")
                for n, o in (("tick", OBS_TICK), ("active_ring", OBS_ACTIVE_RING))]
        for vec, fields in (("obs", self.obs), ("new", self.new), ("act", self.act)):
            rows += [dict(vector=vec, name=f.name, id=f.ch_id, offset=f.offset, size=f.size, shape=f.shape,
                          dtype=f.dtype) for f in fields]
        return rows

    # sha256 (16 hex) of the layout - changes whenever any offset, shape, dtype or id changes.
    def fingerprint(self) -> str:
        blob = json.dumps({"v": self.version, "rows": self.describe(), "dims": list(self.dims)}, sort_keys=True,
                          default=list)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    # Packing - the Python slow path and the tests.
    # the compiled kernel writes the same layout directly.

    # write (B, obs_size) int64 from batched sensor arrays (B, ...) and new flags (B, ...).
    def pack_obs(self, tick: int, sensors: Mapping[str, np.ndarray], new: Mapping[str, np.ndarray],
                 active_ring: int = -1, out: np.ndarray | None = None) -> np.ndarray:
        batch_size = int(dict(self.dims)["B"])
        if out is None:
            out = np.zeros((batch_size, self.obs_size), dtype=np.int64)
        out[:, OBS_TICK] = int(tick)
        out[:, OBS_ACTIVE_RING] = int(active_ring)
        for field in self.obs:
            out[:, field.offset:field.offset + field.size] = np.asarray(sensors[field.name]).reshape(batch_size,
                field.size)
        for field in self.new:
            out[:, field.offset:field.offset + field.size] = np.asarray(new[field.name]).reshape(batch_size, field.size)
        return out

    # Inverse of pack_obs - (tick, active_ring, sensors, new) with channel dtypes and (B, ...) shapes.
    def unpack_obs(self, obs_i64: np.ndarray) -> tuple[int, int, dict[str, np.ndarray], dict[str, np.ndarray]]:
        batch_size = obs_i64.shape[0]
        sensors = {field.name: obs_i64[:, field.offset:field.offset + field.size].reshape((batch_size,
            ) + field.shape).astype(field.dtype)
                   for field in self.obs}
        new = {field.name: obs_i64[:, field.offset:field.offset + field.size].reshape((batch_size,
            ) + field.shape).astype(bool)
               for field in self.new}
        return int(obs_i64[0, OBS_TICK]), int(obs_i64[0, OBS_ACTIVE_RING]), sensors, new

    # write the given actuator arrays (B, ...) into act_i64 (B, act_size) - channels not given are left as is.
    def pack_act(self, actions: Mapping[str, np.ndarray], out: np.ndarray) -> np.ndarray:
        batch_size = out.shape[0]
        for name, value in actions.items():
            field = self.act_field(name)
            out[:, field.offset:field.offset + field.size] = np.asarray(value).reshape(batch_size, field.size)
        return out

    # read (B, ...) actuator arrays from (B, act_size) storage.
    # cast=True returns channel dtypes.
    # cast=False returns int64 copies for validation.
    # casting can wrap — 70000 becomes 4464 in uint16, and -5 becomes 65531.
    # unvalidated controller output needs cast=False, then ActionValidator range checks.
    def unpack_act(self, act_i64: np.ndarray, *, cast: bool = True) -> dict[str, np.ndarray]:
        batch_size = act_i64.shape[0]
        return {field.name: (act_i64[:, field.offset:field.offset + field.size].reshape((batch_size,
            ) + field.shape).astype(field.dtype) if cast
                         else act_i64[:, field.offset:field.offset + field.size].reshape((batch_size,
                             ) + field.shape).copy())
                for field in self.act}


# assign sensor and actuator IDs on the full configured channel set.
# fixed channels use ObsId/ActId.
# temperature channels use TEMP_ID_BASE plus their sensor-table index.
# other channels get the next free ID in appearance order.
# assign IDs before expose hides channels, so hiding one channel never changes another channel's ID.
def assign_channel_ids(channels: Mapping[str, ChannelSpec]) -> tuple[dict[str, int], dict[str, int]]:
    sensors = [channel for channel in channels.values() if channel.kind == "sensor"]
    next_obs = TEMP_ID_BASE + sum(1 for channel in sensors if channel.name.startswith("temp."))
    temp_i = 0
    obs_ids: dict[str, int] = {}
    for channel in sensors:
        if channel.name in OBS_ID_BY_NAME:
            obs_ids[channel.name] = int(OBS_ID_BY_NAME[channel.name])
        elif channel.name.startswith("temp."):
            obs_ids[channel.name] = TEMP_ID_BASE + temp_i
            temp_i += 1
        else:
            obs_ids[channel.name] = next_obs
            next_obs += 1
    next_act = len(ActId)
    act_ids: dict[str, int] = {}
    for channel in channels.values():
        if channel.kind != "actuator":
            continue
        if channel.name in ACT_ID_BY_NAME:
            act_ids[channel.name] = int(ACT_ID_BY_NAME[channel.name])
        else:
            act_ids[channel.name] = next_act
            next_act += 1
    return obs_ids, act_ids


# build field offsets and sizes from channel specs, dimensions, and bindings.
# include every listed sensor and its new-sample flags in observations.
# include controller-owned actuators in actions.
# dims supplies B, N, L, M, and optional S.
# pass obs_ids and act_ids from the full channel set when channels is a subset, such as after expose.
# otherwise assign IDs from channels.
# append enum entries to preserve IDs across configurations.
def make_abi_layout(channels: Mapping[str, ChannelSpec], dims: Mapping[str, int],
                    bindings: Mapping[str, str], *, obs_ids: Mapping[str, int] | None = None,
                    act_ids: Mapping[str, int] | None = None) -> AbiLayout:
    dims = {k: int(v) for k, v in dims.items()}
    obs_fields: list[Field] = []
    new_fields: list[Field] = []
    act_fields: list[Field] = []
    sensors = [channel for channel in channels.values() if channel.kind == "sensor"]
    actuators = [channel for channel in channels.values() if channel.kind == "actuator" and bindings.get(channel.name) == "controller"]
    default_obs_ids, default_act_ids = assign_channel_ids(channels)
    obs_id_of = dict(default_obs_ids if obs_ids is None else obs_ids)
    act_id_of = dict(default_act_ids if act_ids is None else act_ids)
    missing = ([channel.name for channel in sensors if channel.name not in obs_id_of]
               + [channel.name for channel in actuators if channel.name not in act_id_of])
    if missing:
        raise ChannelError(f"make_abi_layout: no channel id for {missing}")
    used = [obs_id_of[channel.name] for channel in sensors]
    if len(set(used)) != len(used) or len({act_id_of[channel.name] for channel in actuators}) != len(actuators):
        raise ChannelError("make_abi_layout: two channels share an id")
    # obs_i64 = [header] [sensor values] [new-sample flags]
    offset = OBS_HEADER
    for channel in sensors:
        elem_shape = channel.element_shape(dims)
        size = int(np.prod(elem_shape)) if elem_shape else 1
        obs_fields.append(Field(channel.name, offset, elem_shape, size, int(obs_id_of[channel.name]), channel.dtype))
        offset += size
    for channel in sensors:
        flag_shape = channel.flag_shape(dims)
        size = int(np.prod(flag_shape)) if flag_shape else 1
        new_fields.append(Field(channel.name, offset, flag_shape, size, int(obs_id_of[channel.name]), "bool"))
        offset += size
    obs_size = offset
    # act_i64 = [controller-bound actuator values]
    offset = 0
    for channel in actuators:
        elem_shape = channel.element_shape(dims)
        size = int(np.prod(elem_shape)) if elem_shape else 1
        act_fields.append(Field(channel.name, offset, elem_shape, size, int(act_id_of[channel.name]), channel.dtype))
        offset += size
    n_obs_ids = max([TEMP_ID_BASE] + [int(v) + 1 for v in obs_id_of.values()])
    n_act_ids = max([len(ActId)] + [int(v) + 1 for v in act_id_of.values()])
    return AbiLayout(version=ABI_VERSION, dims=tuple(sorted(dims.items())), obs=tuple(obs_fields),
                     new=tuple(new_fields), act=tuple(act_fields), obs_size=obs_size, act_size=offset,
                     n_obs_ids=n_obs_ids, n_act_ids=n_act_ids)
