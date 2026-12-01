# Resolve thermometer sites, timing, calibration and measurement noise for each world.
from __future__ import annotations

import numpy as np

from mrm.core import rng
from mrm.core.channel_layout.thermometer import assembly_sensor_hardware
from mrm.core.timing import validation_duration_ticks, validation_rate_period_ticks
from mrm.params.config import Config
from mrm.params.device_relations.latency import packing_scaled_delay_ticks
from mrm.params.realization.properties import LayoutParams, RealizeError, TempSensorParams
from mrm.params.realization.world_draws import _helper_world_normals
from mrm.params.units import helper_to_si


# sensor type codes are indices into this tuple
_SENSOR_TYPES = ("diode", "rtd", "thermistor")


# Expand one optional sensor-table field across the batch after converting it to SI.
def _packing_sensor_column(
    records: list[dict],  # records = sensors (mixed units) - preset thermometer records in device order - type list[dict]
    field: str,  # field = field (1) - sensor parameter whose suffix identifies the unit - type str scalar
    worlds: int,  # worlds = count (1) - number of independently simulated devices - type int scalar
) -> (
    np.ndarray  # return = column (SI units) - a value for every world and sensor, shape (worlds, sensors) where sensors counts table rows - type np.ndarray
):
    column = np.zeros((worlds, len(records)))
    # Each table row is one physical sensor shared by all copies of the nominal layout.
    for index, record in enumerate(records):
        value = record.get(field)
        # An omitted noise, resolution or error amplitude contributes zero.
        if value is not None:
            column[:, index] = float(helper_to_si(field, value))
    return column


# build sensor arrays from the table and draw device offset and gain errors.
# resolve named sites or retain attachment strings.
# convert values to SI and scale each sensor latency by the world's latency factor before rounding.
def _assembly_thermometers(
    cfg: Config,  # cfg = device (mixed units) - resolved hardware settings in their declared units - type Config
    layout: LayoutParams,  # layout = layout (m) - site names and coordinates used to attach each thermometer - type LayoutParams
    seeds: np.ndarray,  # seeds = seeds (1) - individual fabrication seed for each world, shape equal to world count - type np.ndarray
    latency_scale: np.ndarray,  # latency_scale = scale (1) - multiplier on nominal latency, shape (worlds, 1) where worlds counts devices - type np.ndarray
    B: int,  # B = worlds (1) - number of simulated devices - type int scalar
    dt: float,  # dt = tick (s) - duration of one plant step - type float scalar
    variation_mode: str,  # variation_mode = variation (1) - sample for fabricated devices or off for nominal hardware - type str scalar
) -> (
    TempSensorParams  # return = sensors (SI units) - locations, calibration errors and readout timing for the bank - type TempSensorParams
):
    records = cfg.helper_device_value("temp_sensors") or []
    S = len(records)

    hardware = [assembly_sensor_hardware(row, i) for i, row in enumerate(records)]
    names = [sensor.name for sensor in hardware]
    # Each published temperature channel must identify exactly one physical converter.
    if len(set(names)) != S:
        raise RealizeError(f"duplicate temperature sensor names in {names}")
    types, site_indices, attach, period_ticks = [], [], [], []
    latency_ticks = np.zeros((B, S), dtype=np.int64)
    # One thermometer may be attached to a named thermal site or to a general part of the die.
    for i, r in enumerate(records):
        sensor = hardware[i]
        types.append(_SENSOR_TYPES.index(sensor.type))
        s = r.get("site")
        # An explicit site refers to a particular thermal observer in the layout.
        if s is not None:
            # A misspelled site would associate the reading with the wrong temperature.
            if s not in layout.site_names:
                raise RealizeError(f"temp_sensors[{i}]: site {s!r} is not in layout.sites")
            site_indices.append(layout.site_names.index(s))
            attach.append("")
        else:
            # A die or package attachment is identified by name with no separate site index.
            site_indices.append(-1)
            attach.append(str(r.get("attach", "die")))
        # Each nominal conversion ends on a plant tick. Check the requested period before making a channel.
        period_ticks.append(validation_rate_period_ticks(sensor.rate_hz, dt, f"temp_sensors[{i}].sample_rate_hz"))
        validation_duration_ticks(sensor.latency_s, dt, f"temp_sensors[{i}].latency_s")
        # Manufacturing timing spread changes the delivery tick for each die, rounded to the nearest tick.
        latency_ticks[:, i] = packing_scaled_delay_ticks(sensor.latency_s, latency_scale[:, 0], dt, sensor.name)
    # Offset and gain spread are fixed on each manufactured thermometer, independent of measurement noise.
    if variation_mode == "sample":
        stream = int(rng.Stream.VARIATION)
        z_offset = _helper_world_normals(seeds, stream, "temp_sensors.offset", max(S, 1), 0)[:, :S]
        z_gain = _helper_world_normals(seeds, stream, "temp_sensors.gain_error", max(S, 1), 0)[:, :S]
    else:
        # The center of either calibration-error distribution is zero, even for a nonzero quoted tolerance.
        z_offset = np.zeros((B, S))
        z_gain = np.zeros((B, S))
    # Repeat nominal resolution for each device. Offset and gain errors below are drawn separately for each die.
    resolution = np.broadcast_to([sensor.lsb_k for sensor in hardware], (B, S)).copy()
    return TempSensorParams(
        names=tuple(names), type=np.asarray(types, dtype=np.int64), site_index=np.asarray(site_indices, dtype=np.int64),
        attach=tuple(attach), sample_period_ticks=np.asarray(period_ticks, dtype=np.int64), latency_ticks=latency_ticks,
        noise_rms_k=_packing_sensor_column(records, "noise_rms_k", B), flicker_corner_hz=_packing_sensor_column(records, "flicker_corner_hz", B),
        resolution_k=resolution,
        offset_k=_packing_sensor_column(records, "offset_sigma_k", B) * z_offset,
        gain_error_frac=_packing_sensor_column(records, "gain_error_sigma_frac", B) * z_gain,
        self_heating_k=_packing_sensor_column(records, "self_heating_k", B),
        adc_bits=np.asarray([sensor.bits for sensor in hardware], dtype=np.int64),
        code_zero_k=np.asarray([float(helper_to_si("code_zero_c", sensor.offset_c)) for sensor in hardware]))
