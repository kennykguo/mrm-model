# Nominal converter properties shared by the simulated thermometer and its published channel.
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from mrm.core.channel_layout.channel import ChannelError


# one on-die temperature sensor as seen through its converter (one entry of the `temp_sensors` config table).
# code = round((T_measured_c - offset_c) / lsb_k), clipped to 0 .. 2**bits - 1.
@dataclass(frozen=True)
class TempSensorHw:
    name: str = "die"
    bits: int = 12            # assumed - typical on-die sensor converter width (no Lightmatter data)
    lsb_k: float = 0.0625     # assumed (config key temp_sensors[].resolution_k) - K per code
    offset_c: float = -40.0   # assumed - code 0 at -40 degC, so 12 bits x 0.0625 K span -40 .. 216 degC
    rate_hz: float = 1e3      # assumed - on-die sensors are slow converters, with millisecond conversion
    latency_s: float = 1e-3   # assumed - one millisecond conversion, as for rate_hz
    site: str = "die"
    type: str = "diode"

    # Validate the part of the observation name that identifies this thermometer.
    def __post_init__(
        self: TempSensorHw,  # self = sensor (mixed units) - nominal temperature converter and its exported channel name - type TempSensorHw
    ) -> (
        None  # return = None - verify the sensor name before exposing its reading - type None
    ):
        # The sensor name becomes the suffix in temp.<name> everywhere the experiment reads it.
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.name):
            # A malformed suffix cannot identify a channel in a trace or observation.
            raise ChannelError(f"temperature sensor name {self.name!r} must be a lower-case identifier")


# Interpret one named thermometer and its nominal Celsius conversion.
def assembly_sensor_hardware(
    row: Mapping,  # row = record (declared units) - sensor-table entries, optionally wrapped with their evidence - type Mapping
    index: int,  # index = position (1) - zero-based sensor number used for an unnamed converter - type int scalar
) -> (
    TempSensorHw  # return = converter (mixed units) - name, location, code width, Celsius scale and sample timing - type TempSensorHw
):
    values = {}
    # Preset table entries can carry a value and its evidence. A plain mapping can supply the value directly.
    for key, value in row.items():
        # The converter consumes the numerical or categorical value inside an evidence record.
        if isinstance(value, Mapping) and "value" in value:
            value = value["value"]
        # An omitted field takes the same nominal converter default in both the readout and the physical plant.
        if value is not None:
            values[key] = value
    defaults = TempSensorHw()
    return TempSensorHw(
        name=str(values.get("name", f"t{index}")), bits=int(values.get("adc_bits", defaults.bits)),
        lsb_k=float(values.get("resolution_k", defaults.lsb_k)), offset_c=float(values.get("code_zero_c", defaults.offset_c)),
        rate_hz=float(values.get("sample_rate_hz", defaults.rate_hz)), latency_s=float(values.get("latency_s", defaults.latency_s)),
        site=str(values.get("site", values.get("attach", defaults.site))), type=str(values.get("type", defaults.type)),
    )
