# define named plant/controller channels and their flat compiled layout.
# ChannelSpec describes a channel's shape, integer dtype, range, unit, rate, and latency.
# Python controllers use dictionaries of arrays.
# compiled controllers use flat int64 observation and action vectors per world.
# assembly_packet_layout generates both layouts from the same channel specifications.
# B means worlds, N rings, L laser lines, S temperature sensors, and M monitor samples per step.
# every channel shape starts with B.
# codes remain integers through the interface.
# V1_CHANNEL_TABLE defines the channel list.
# assembly_hardware_channels fills its hardware-dependent fields from ChannelHardware, usually loaded from config.
# fallback values retain their provenance below.
# the table's doc strings are serialized metadata and remain fixed for fingerprints and golden vectors.
# assembly_actuator_owners gives each actuator one absolute-command owner — controller or scenario.
# a scenario can still add an offset.
# conflicting absolute commands raise a binding error.
# read ChannelSpec, ChannelHardware, channel construction, binding, then AbiLayout.
from __future__ import annotations

from mrm.core.channel_layout.bindings import (
    assembly_actuator_owners,
)
from mrm.core.channel_layout.channel import (
    AGG_RULES,
    INT32_MAX,
    INT64_MAX,
    KINDS,
    OWNERS,
    SYMBOLS,
    BindingError,
    ChannelError,
    ChannelSpec,
    helper_axis_sizes,
    helper_sample_capacity,
)
from mrm.core.channel_layout.hardware import (
    DEFAULT_BINDINGS,
    HARDWARE_KEYS,
    V1_CHANNEL_TABLE,
    ChannelHardware,
    TempSensorHw,
    assembly_hardware_channels,
)
from mrm.core.channel_layout.packets import (
    ABI_VERSION,
    ACT_ID_BY_NAME,
    OBS_ACTIVE_RING,
    OBS_HEADER,
    OBS_ID_BY_NAME,
    OBS_TICK,
    TEMP_ID_BASE,
    AbiLayout,
    ActId,
    Field,
    ObsId,
    assembly_channel_ids,
    assembly_packet_layout,
)

__all__ = [
    'ABI_VERSION',
    'ACT_ID_BY_NAME',
    'AGG_RULES',
    'AbiLayout',
    'ActId',
    'BindingError',
    'ChannelError',
    'ChannelHardware',
    'ChannelSpec',
    'DEFAULT_BINDINGS',
    'Field',
    'HARDWARE_KEYS',
    'INT32_MAX',
    'INT64_MAX',
    'KINDS',
    'OBS_ACTIVE_RING',
    'OBS_HEADER',
    'OBS_ID_BY_NAME',
    'OBS_TICK',
    'OWNERS',
    'ObsId',
    'SYMBOLS',
    'TEMP_ID_BASE',
    'TempSensorHw',
    'V1_CHANNEL_TABLE',
    'assembly_channel_ids',
    'assembly_hardware_channels',
    'assembly_packet_layout',
    'assembly_actuator_owners',
    'helper_axis_sizes',
    'helper_sample_capacity',
]
