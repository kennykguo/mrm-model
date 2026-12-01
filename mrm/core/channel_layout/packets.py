# Lay out the observation and action arrays in the controller interface.
from __future__ import annotations

import enum
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from mrm.core.channel_layout.channel import (
    ChannelError,
    ChannelSpec,
    validation_channel_integer,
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


    # Keep one row per world while flattening only the channel’s ring, line or sample axes.
    def packing_world_codes(
        self: Field,  # self = field (words) - one channel’s storage span and per-device shape - type Field
        values: np.ndarray,  # values = values (codes) - array with one leading axis for devices followed by the declared channel axes, shape (worlds, ...) where worlds counts devices and remaining axes follow the field layout - type np.ndarray
        worlds: int,  # worlds = worlds (1) - number of devices in this packet batch - type int scalar
    ) -> (
        np.ndarray  # return = codes (channel units) - row-major channel values, shape (worlds, size) where worlds counts devices and size counts entries for one device - type np.ndarray
    ):
        array = np.asarray(values)
        # Prepend the world count to the shape of one physical readout.
        expected = (worlds,) + self.shape
        # Equal element counts are insufficient. Reversing the world and ring axes would mix readings from different devices.
        if array.shape != expected:
            # A channel must match its per-device axes before it can be flattened.
            raise ChannelError(f"{self.name}: expected shape {expected}, got {array.shape}")
        # Observation and command packets carry digital values after conversion.
        if array.dtype.kind not in "biu":
            # Writing a fractional value to an integer packet would silently change its reading.
            raise ChannelError(f"{self.name}: packet values must be integer codes or flags")
        # Unsigned 64-bit input can exceed the largest signed packet value.
        if array.dtype.kind == "u" and array.dtype.itemsize >= 8 and np.any(array > np.iinfo(np.int64).max):
            # Reject such a word before its sign changes on assignment.
            raise ChannelError(f"{self.name}: unsigned value exceeds a signed 64-bit packet word")
        # The validated leading axis identifies worlds. The remaining axes occupy consecutive packet words.
        return array.reshape(worlds, self.size)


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
    def _helper_named_field(
        self: AbiLayout,  # self = layout (words) - field positions and shapes for the current batch - type AbiLayout
        fields: tuple,  # fields = fields (words) - ordered fields for one part of the packet - type tuple
        name: str,  # name = channel (1) - fully qualified sensor or command name - type str scalar
    ) -> (
        Field  # return = field (words) - starting word, size and element shape for the named channel - type Field
    ):
        # A channel name resolves within one section of the packet.
        for field in fields:
            # Only an exact name identifies the requested field.
            if field.name == name:
                # The matched field supplies its location and storage type.
                return field
        # The requested channel has no storage in the selected packet section.
        raise ChannelError(f"channel {name!r} is not in this layout (have {[field.name for field in fields]})")

    # Place of sensor channel `name` in obs_i64.
    def helper_sensor_field(
        self: AbiLayout,  # self = layout (words) - field positions and shapes for the current batch - type AbiLayout
        name: str,  # name = channel (1) - fully qualified sensor or command name - type str scalar
    ) -> (
        Field  # return = field (words) - starting word, size and element shape for the named channel - type Field
    ):
        # Use the sensor-value section to locate the named reading.
        return self._helper_named_field(self.obs, name)

    # Place of the new-sample flags of sensor channel `name` in obs_i64.
    def helper_arrival_field(
        self: AbiLayout,  # self = layout (words) - field positions and shapes for the current batch - type AbiLayout
        name: str,  # name = channel (1) - fully qualified sensor or command name - type str scalar
    ) -> (
        Field  # return = field (words) - location and shape of the named sensor’s arrival flags - type Field
    ):
        # Arrival flags have their own offsets even when they refer to the same sensor.
        return self._helper_named_field(self.new, name)

    # Place of actuator channel `name` in act_i64.
    def helper_actuator_field(
        self: AbiLayout,  # self = layout (words) - field positions and shapes for the current batch - type AbiLayout
        name: str,  # name = channel (1) - fully qualified sensor or command name - type str scalar
    ) -> (
        Field  # return = field (words) - starting word, size and element shape for the named channel - type Field
    ):
        # Commands reside in the portion allocated to controller-owned actuators.
        return self._helper_named_field(self.act, name)

    # Offsets of `fields` indexed by channel id, length n (-1 for an id that is not in `fields`).
    def _packing_channel_offsets(
        self: AbiLayout,  # self = layout (words) - field positions and shapes for the current batch - type AbiLayout
        fields: tuple,  # fields = fields (words) - ordered fields for one part of the packet - type tuple
        n: int,  # n = capacity (1) - number of possible IDs in the offset lookup table - type int scalar
    ) -> (
        np.ndarray  # return = offsets (words) - start position by channel ID, shape (ids,) where ids counts reserved and assigned IDs, with minus one for absent fields - type np.ndarray
    ):
        offsets = np.full(n, -1, dtype=np.int64)
        # Install an offset only for a field present in this layout. Missing channels retain the sentinel minus one.
        for field in fields:
            offsets[field.ch_id] = field.offset
        return offsets

    # offset of every sensor id in obs_i64 (-1 if absent).
    def packing_sensor_offsets(
        self: AbiLayout,  # self = layout (words) - field positions and shapes for the current batch - type AbiLayout
    ) -> (
        np.ndarray  # return = offsets (words) - start position by channel ID, shape (ids,) where ids counts reserved and assigned IDs, with minus one for absent fields - type np.ndarray
    ):
        # The observation lookup points at sampled values by sensor ID.
        return self._packing_channel_offsets(self.obs, self.n_obs_ids)

    # offset of every sensor id's new-sample flags in obs_i64 (-1 if absent).
    def packing_arrival_offsets(
        self: AbiLayout,  # self = layout (words) - field positions and shapes for the current batch - type AbiLayout
    ) -> (
        np.ndarray  # return = offsets (words) - start position by channel ID, shape (ids,) where ids counts reserved and assigned IDs, with minus one for absent fields - type np.ndarray
    ):
        # The arrival lookup points at each sensor’s freshness indicator.
        return self._packing_channel_offsets(self.new, self.n_obs_ids)

    # offset of every actuator id in act_i64 (-1 if absent or not bound to the controller).
    def packing_actuator_offsets(
        self: AbiLayout,  # self = layout (words) - field positions and shapes for the current batch - type AbiLayout
    ) -> (
        np.ndarray  # return = offsets (words) - start position by channel ID, shape (ids,) where ids counts reserved and assigned IDs, with minus one for absent fields - type np.ndarray
    ):
        # The actuator lookup maps a command ID to its writable position.
        return self._packing_channel_offsets(self.act, self.n_act_ids)

    # Rows {vector, name, id, offset, size, shape, dtype} for docs, the binary bridge and golden vectors.
    def packing_layout_rows(
        self: AbiLayout,  # self = layout (words) - field positions and shapes for the current batch - type AbiLayout
    ) -> (
        list[dict]  # return = manifest (mixed units) - observation, arrival and command field descriptions in packet order - type list[dict]
    ):
        rows = [dict(vector="obs", name=n, id=-1, offset=o, size=1, shape=(), dtype="int64")
                for n, o in (("tick", OBS_TICK), ("active_ring", OBS_ACTIVE_RING))]
        # Describe both the sensor values and freshness flags along with the separate command packet.
        for vec, fields in (("obs", self.obs), ("new", self.new), ("act", self.act)):
            rows += [dict(vector=vec, name=f.name, id=f.ch_id, offset=f.offset, size=f.size, shape=f.shape,
                          dtype=f.dtype) for f in fields]
        return rows

    # sha256 (16 hex) of the layout - changes whenever any offset, shape, dtype or id changes.
    def helper_layout_fingerprint(
        self: AbiLayout,  # self = layout (words) - field positions and shapes for the current batch - type AbiLayout
    ) -> (
        str  # return = digest (1) - first sixteen hexadecimal SHA-256 digits identifying this packet layout - type str scalar
    ):
        blob = json.dumps({"v": self.version, "rows": self.packing_layout_rows(), "dims": list(self.dims)}, sort_keys=True,
                          default=list)
        # Hash the serialized layout so a reader and writer can check they use identical field positions.
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    # Packing - the Python slow path and the tests.
    # the compiled kernel writes the same layout directly.

    # Check packet boundaries before interpreting a row as a single device.
    def _validation_packet_words(
        self: AbiLayout,  # self = layout (words) - field positions and shapes for the current batch - type AbiLayout
        packet: np.ndarray,  # packet = array (codes) - signed integer packet with shape (worlds, words), where worlds counts devices and words counts storage slots per device - type np.ndarray
        width: int,  # width = width (words) - minimum number of signed 64-bit entries in one row - type int scalar
    ) -> (
        int  # return = worlds (1) - number of complete device rows in this packet - type int scalar
    ):
        worlds = dict(self.dims)["B"]
        # Each device needs its own row. The integer word size and minimum width come from the compiled layout.
        if packet.dtype != np.int64 or packet.ndim != 2 or packet.shape[0] != worlds or packet.shape[1] < width:
            # A narrow row would overlap fields. A different batch would relate readings to the wrong devices.
            raise ChannelError(f"expected {worlds} rows of at least {width} int64 words, got {packet.shape} {packet.dtype}")
        return worlds

    # write (B, obs_size) int64 from batched sensor arrays (B, ...) and new flags (B, ...).
    def packing_observations(
        self: AbiLayout,  # self = layout (words) - field positions and shapes for the current batch - type AbiLayout
        tick: int,  # tick = time (ticks) - controller edge shared by the devices in this batch - type int scalar
        sensors: Mapping[str, np.ndarray],  # sensors = readings (channel units) - named arrays with one leading axis for devices, shape (worlds, ...) where worlds counts devices and remaining axes follow the field layout - type Mapping[str, np.ndarray]
        new: Mapping[str, np.ndarray],  # new = arrivals (1) - named Boolean arrays indicating a fresh reading at this edge, shape (worlds, ...) where worlds counts devices and remaining axes follow the field layout - type Mapping[str, np.ndarray]
        active_ring: int = -1,  # active_ring = ring (1) - zero-based ring selected on this edge or minus one for all rings - type int scalar
        out: np.ndarray | None = None,  # out = array (codes) - signed integer packet with shape (worlds, words), where worlds counts devices and words counts storage slots per device - type np.ndarray | None
    ) -> (
        np.ndarray  # return = array (codes) - signed integer packet with shape (worlds, words), where worlds counts devices and words counts storage slots per device - type np.ndarray
    ):
        batch_size = int(dict(self.dims)["B"])
        # Allocate zeroed rows, including reserved words, when the caller supplies no reusable packet.
        if out is None:
            out = np.zeros((batch_size, self.obs_size), dtype=np.int64)
        self._validation_packet_words(out, self.obs_size)
        # Validate every channel and arrival shape before overwriting any caller-owned words.
        fields = [(field, field.packing_world_codes(values[field.name], batch_size))
                  for group, values in ((self.obs, sensors), (self.new, new)) for field in group]
        # Both header slots address discrete events or hardware. Validate both before changing a reusable buffer.
        header = np.asarray((validation_channel_integer(tick, "observation tick"),
                             validation_channel_integer(active_ring, "active ring")), dtype=np.int64)
        out[:, OBS_TICK] = header[0]
        out[:, OBS_ACTIVE_RING] = header[1]
        # Each field occupies a fixed contiguous span across all device rows.
        for field, codes in fields:
            # The half-open word span begins at the assigned offset and contains this field’s full width.
            out[:, field.offset:field.offset + field.size] = codes
        return out

    # Read a packed observation as (tick, active_ring, sensors, new) with channel dtypes and (B, ...) shapes.
    def packing_sensor_views(
        self: AbiLayout,  # self = layout (words) - field positions and shapes for the current batch - type AbiLayout
        obs_i64: np.ndarray,  # obs_i64 = array (codes) - signed integer packet with shape (worlds, words), where worlds counts devices and words counts storage slots per device - type np.ndarray
    ) -> tuple[
        int,  # return[0] = tick (ticks) - time of the shared controller edge - type int scalar
        int,  # return[1] = ring (1) - active ring index, or minus one for all - type int scalar
        dict[str, np.ndarray],  # return[2] = readings (channel units) - sensor arrays keyed by signal, each with leading world axis, shape (worlds, ...) where worlds counts devices and remaining axes follow the field layout - type dict[str, np.ndarray]
        dict[str, np.ndarray],  # return[3] = arrivals (1) - fresh-sample flags keyed by signal with leading world axis, shape (worlds, ...) where worlds counts devices and remaining axes follow the field layout - type dict[str, np.ndarray]
    ]:
        batch_size = self._validation_packet_words(obs_i64, self.obs_size)
        # Restore each channel’s own axes and integer dtype after slicing its assigned word span.
        sensors = {field.name: obs_i64[:, field.offset:field.offset + field.size].reshape((batch_size,
            ) + field.shape).astype(field.dtype)
                   for field in self.obs}
        # Each freshness flag occupies a word on the wire and is Boolean at the interface.
        new = {field.name: obs_i64[:, field.offset:field.offset + field.size].reshape((batch_size,
            ) + field.shape).astype(bool)
               for field in self.new}
        # The time and active ring are shared by this batch, so their header values come from its first device.
        return (
            int(obs_i64[0, OBS_TICK]),
            int(obs_i64[0, OBS_ACTIVE_RING]),
            sensors,
            new,
        )

    # write the given actuator arrays (B, ...) into act_i64 (B, act_size) - channels not given are left as is.
    def packing_actions(
        self: AbiLayout,  # self = layout (words) - field positions and shapes for the current batch - type AbiLayout
        actions: Mapping[str, np.ndarray],  # actions = commands (codes) - values to write for each named actuator, with one leading axis for devices, shape (worlds, ...) where worlds counts devices and remaining axes follow the field layout - type Mapping[str, np.ndarray]
        out: np.ndarray,  # out = array (codes) - signed integer packet with shape (worlds, words), where worlds counts devices and words counts storage slots per device - type np.ndarray
    ) -> (
        np.ndarray  # return = array (codes) - signed integer packet with shape (worlds, words), where worlds counts devices and words counts storage slots per device - type np.ndarray
    ):
        batch_size = self._validation_packet_words(out, self.act_size)
        fields = [(self.helper_actuator_field(name), value) for name, value in actions.items()]
        # Prepare every requested write before modifying the held commands, so one malformed channel cannot leave a partial update.
        writes = [(field, field.packing_world_codes(value, batch_size)) for field, value in fields]
        # Only supplied channels change. Their neighbors retain their previous command words.
        for field, codes in writes:
            # The half-open word span begins at the assigned offset and contains this field’s full width.
            out[:, field.offset:field.offset + field.size] = codes
        return out

    # read (B, ...) actuator arrays from (B, act_size) storage.
    # cast=True returns channel dtypes.
    # cast=False returns int64 copies for validation.
    # casting can wrap — 70000 becomes 4464 in uint16, and -5 becomes 65531.
    # unvalidated controller output needs cast=False, then ActionValidator range checks.
    def packing_action_views(
        self: AbiLayout,  # self = layout (words) - field positions and shapes for the current batch - type AbiLayout
        act_i64: np.ndarray,  # act_i64 = array (codes) - signed integer packet with shape (worlds, words), where worlds counts devices and words counts storage slots per device - type np.ndarray
        *,
        cast: bool = True,  # cast = cast (1) - convert to channel storage after validation or keep full-width integer codes - type bool scalar
    ) -> (
        dict[str, np.ndarray]  # return = actions (codes) - distinct command arrays keyed by channel with one leading axis for worlds, shape (worlds, ...) where worlds counts devices and remaining axes follow the field layout - type dict[str, np.ndarray]
    ):
        batch_size = self._validation_packet_words(act_i64, self.act_size)
        actions = {}
        # Expose the command ports owned by the controller in this experiment.
        for field in self.act:
            # The offset and width locate exactly this actuator’s command values in each device row.
            values = act_i64[:, field.offset:field.offset + field.size].reshape((batch_size,) + field.shape)
            # Unvalidated outputs keep their full signed width. Casting a negative code to an unsigned field could hide a range error.
            actions[field.name] = values.astype(field.dtype) if cast else values.copy()
        return actions


# assign sensor and actuator IDs on the full configured channel set.
# fixed channels use ObsId/ActId.
# temperature channels use TEMP_ID_BASE plus their sensor-table index.
# other channels get the next free ID in appearance order.
# assign IDs before expose hides channels, so hiding one channel never changes another channel's ID.
def assembly_channel_ids(
    channels: Mapping[str, ChannelSpec],  # channels = signals (mixed units) - device sensor and actuator descriptions keyed by name - type Mapping[str, ChannelSpec]
) -> tuple[
    dict[str, int],  # return[0] = sensors (1) - stable observation IDs by channel name - type dict[str, int]
    dict[str, int],  # return[1] = actuators (1) - stable command IDs by channel name - type dict[str, int]
]:
    sensors = [channel for channel in channels.values() if channel.kind == "sensor"]
    # Temperature channels reserve a contiguous range after the fixed sensor IDs. Custom IDs start beyond that range.
    next_obs = TEMP_ID_BASE + sum(1 for channel in sensors if channel.name.startswith("temp."))
    temp_i = 0
    obs_ids: dict[str, int] = {}
    # Assign IDs on the complete hardware list so hiding a field later cannot shift its neighbors.
    for channel in sensors:
        # Published channels keep their fixed IDs across devices and experiments.
        if channel.name in OBS_ID_BY_NAME:
            obs_ids[channel.name] = int(OBS_ID_BY_NAME[channel.name])
        elif channel.name.startswith("temp."):
            # The thermometer table order identifies each temperature port.
            obs_ids[channel.name] = TEMP_ID_BASE + temp_i
            temp_i += 1
        else:
            # Other sensors receive IDs beyond the reserved ranges.
            obs_ids[channel.name] = next_obs
            next_obs += 1
    next_act = len(ActId)
    act_ids: dict[str, int] = {}
    # Actuators have a separate ID space for the command packet.
    for channel in channels.values():
        # Sensor values have no command ID.
        if channel.kind != "actuator":
            # Their observation IDs were assigned above.
            continue
        # Published actuator IDs remain stable as optional channels are added.
        if channel.name in ACT_ID_BY_NAME:
            act_ids[channel.name] = int(ACT_ID_BY_NAME[channel.name])
        else:
            # A custom actuator uses the first available extra ID.
            act_ids[channel.name] = next_act
            next_act += 1
    # The two namespaces let a sensor and an actuator share a number without sharing storage.
    return (
        obs_ids,
        act_ids,
    )


# build field offsets and sizes from channel specs, dimensions, and bindings.
# include every listed sensor and its new-sample flags in observations.
# include controller-owned actuators in actions.
# dims supplies B, N, L, M, and optional S.
# pass obs_ids and act_ids from the full channel set when channels is a subset, such as after expose.
# otherwise assign IDs from channels.
# append enum entries to preserve IDs across configurations.
def assembly_packet_layout(
    channels: Mapping[str, ChannelSpec],  # channels = signals (mixed units) - device sensor and actuator descriptions keyed by name - type Mapping[str, ChannelSpec]
    dims: Mapping[str, int],  # dims = dimensions (elements) - sizes of the experiment axes including the number of worlds - type Mapping[str, int]
    bindings: Mapping[str, str],  # bindings = owners (1) - absolute-command owner for each device actuator - type Mapping[str, str]
    *,
    obs_ids: Mapping[str, int] | None = None,  # obs_ids = channel identifiers (1) - map from names on the full device to their stable integer IDs - type Mapping[str, int] | None
    act_ids: Mapping[str, int] | None = None,  # act_ids = channel identifiers (1) - map from names on the full device to their stable integer IDs - type Mapping[str, int] | None
) -> (
    AbiLayout  # return = layout (words) - field IDs, offsets, shapes and total widths for observations and actions - type AbiLayout
):
    dims = {k: validation_channel_integer(v, f"dimension {k}") for k, v in dims.items()}
    # A packet has one row per physical world, even when the experiment exposes no sensors.
    if dims.get("B", 0) < 1:
        raise ChannelError("packet dimension B must contain at least one world")
    obs_fields: list[Field] = []
    new_fields: list[Field] = []
    act_fields: list[Field] = []
    sensors = [channel for channel in channels.values() if channel.kind == "sensor"]
    actuators = [channel for channel in channels.values() if channel.kind == "actuator" and bindings.get(channel.name) == "controller"]
    # Derive defaults from the available hardware, or use the complete ID maps supplied before channels were hidden.
    default_obs_ids, default_act_ids = assembly_channel_ids(channels)
    # A supplied map preserves the same IDs across narrower views of one device.
    obs_id_of = dict(default_obs_ids if obs_ids is None else obs_ids)
    # Use the same complete-device convention for command IDs.
    act_id_of = dict(default_act_ids if act_ids is None else act_ids)
    missing = ([channel.name for channel in sensors if channel.name not in obs_id_of]
               + [channel.name for channel in actuators if channel.name not in act_id_of])
    # Every exposed sensor and writable actuator needs an ID for offset lookup.
    if missing:
        # A missing identity cannot be recovered from field position in a filtered view.
        raise ChannelError(f"assembly_packet_layout: no channel id for {missing}")
    # Observation and command IDs each index their own offset table.
    for identifiers in (obs_id_of, act_id_of):
        # Validate the complete supplied map because its maximum determines the lookup width.
        for name, ident in identifiers.items():
            # Negative Python indices would select entries from the end of the wrong table.
            if validation_channel_integer(ident, f"{name} channel id") < 0:
                # The channel needs a nonnegative word index to be addressable.
                raise ChannelError(f"{name}: channel id must be nonnegative")
    used = [obs_id_of[channel.name] for channel in sensors]
    # Two visible fields in the same namespace need distinct slots in its ID lookup.
    if len(set(used)) != len(used) or len({act_id_of[channel.name] for channel in actuators}) != len(actuators):
        # A shared ID would return another channel’s offset.
        raise ChannelError("assembly_packet_layout: two channels share an id")
    # obs_i64 = [header] [sensor values] [new-sample flags]
    offset = OBS_HEADER
    # Place all sensor values after the fixed observation header.
    for channel in sensors:
        elem_shape = channel.helper_world_shape(dims)
        # Multiplying the channel dimensions counts its words for one device, including one word for a scalar.
        size = math.prod(elem_shape)
        obs_fields.append(Field(channel.name, offset, elem_shape, size, int(obs_id_of[channel.name]), channel.dtype))
        offset += size
    # Arrival flags follow the values and omit any within-step sample axis.
    for channel in sensors:
        flag_shape = channel.helper_arrival_shape(dims)
        # The product of the flag dimensions is the number of freshness words.
        size = math.prod(flag_shape)
        new_fields.append(Field(channel.name, offset, flag_shape, size, int(obs_id_of[channel.name]), "bool"))
        offset += size
    obs_size = offset
    # act_i64 = [controller-bound actuator values]
    offset = 0
    # The action packet contains only ports this controller may command.
    for channel in actuators:
        elem_shape = channel.helper_world_shape(dims)
        # The product of the port dimensions sets the number of command words for one device.
        size = math.prod(elem_shape)
        act_fields.append(Field(channel.name, offset, elem_shape, size, int(act_id_of[channel.name]), channel.dtype))
        offset += size
    # The largest assigned ID plus one sizes a direct lookup, including hidden or reserved slots.
    n_obs_ids = max([TEMP_ID_BASE] + [int(v) + 1 for v in obs_id_of.values()])
    n_act_ids = max([len(ActId)] + [int(v) + 1 for v in act_id_of.values()])
    return AbiLayout(version=ABI_VERSION, dims=tuple(sorted(dims.items())), obs=tuple(obs_fields),
                     new=tuple(new_fields), act=tuple(act_fields), obs_size=obs_size, act_size=offset,
                     n_obs_ids=n_obs_ids, n_act_ids=n_act_ids)
