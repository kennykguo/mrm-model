# Build the available channels from the physical sensor and driver configuration.
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from mrm.core.channel_layout.thermometer import TempSensorHw, assembly_sensor_hardware
from mrm.core.device_inputs import helper_design_getter

from mrm.core.channel_layout.channel import (
    INT32_MAX,
    INT64_MAX,
    ChannelError,
    ChannelSpec,
)


# hardware facts that set the channel ranges, rates and latencies.
# each field maps to one config key (`HARDWARE_KEYS`).
# the defaults are fallbacks with their provenance noted (source ids as in mrm/params/sources.yaml), and presets override them.
@dataclass(frozen=True)
class ChannelHardware:
    # heater DAC (inferred - the LIGHTMATTER_2026 codes reach about 49.3 k (LM26-S slide 10), so >= 16 bits - PAT-2 - "e.g., 16 bits")
    heater_dac_bits: int = 16
    # Actuator limits come from the hardware, not from the narrower code range that one measurement used (the textbook's REF.heaterDacCodeRange, unverified).
    heater_code_min: int = 0               # the full hardware range 0 .. 65535
    heater_code_max: int | None = None     # None -> 2**bits - 1 (the full hardware range)
    heater_update_rate_hz: float | None = None   # None - one update per controller step (ring.heater.dac_max_update_hz)
    heater_latency_s: float = 0.0          # assumed (ring.heater.latency_s - unpublished)
    # bias DAC - only the 1.0-3.75 V range is published - everything else is assumed
    bias_dac_bits: int = 12                # assumed
    bias_v_min_v: float = 1.0              # printed - the LIGHTMATTER_2026 relOMA bias axis (LM26-S slide 9)
    bias_v_max_v: float = 3.75             # printed - the LIGHTMATTER_2026 relOMA bias axis (LM26-S slide 9)
    bias_update_rate_hz: float | None = None
    bias_latency_s: float = 0.0            # assumed (ring.bias_dac.latency_s)
    # monitor ADC.
    # adc_bits, rate and window are not checked together - a dual-slope ADC clocked at 5 ns with a 400-clock window (PAT-2) resolves about 400 counts per conversion, not 2**16 (archive/docs/handoff/core_control_api.md).
    adc_bits: int = 16                     # inferred from the RX polarization-monitor codes (MRM width unpublished)
    # inferred - a dual-slope conversion is the 2 us integration (PAT-2 T_int example) plus up to 2 us of de-integration (D <= N = 400 clocks), so one converter delivers at most 250 kHz
    adc_rate_hz: float = 250e3
    adc_latency_s: float = 2e-6            # assumed - de-integration takes up to one window (D <= N, PAT-2)
    adc_integration_window_s: float = 2e-6  # printed example - PAT-2 "2 us = 400 x 5 ns" (tagged inferred)
    adc_full_scale_a: float | None = None  # nominal monitor full-scale current (A) - None = no documented linear scale
    afe_type: str = "integrate_dump"       # the PAT-2 dual-slope integrating ADC
    adc_channels_per_adc: int = 1          # assumed (adc_mux.channels_per_adc)
    pga_gains: tuple = (1.0,)              # assumed - one gain unless ring.monitor.pga_gains is set
    # heater readback ADCs (optional hardware)
    heater_readback_present: bool = False  # ring.heater.readback.present (schema default False)
    readback_adc_bits: int = 12            # assumed
    # assumed full scales - above the heater drive that the textbook reports (REF.heaterVFsr 1.5-1.6 V and REF.heaterOhmRange, 1.55 V / 52.8 ohm = 29 mA - textbook values, unverified)
    readback_v_full_scale_v: float = 2.0
    readback_i_full_scale_a: float = 0.032
    readback_rate_hz: float = 10e3         # assumed
    readback_latency_s: float = 1e-4       # assumed
    temp_sensors: tuple = (TempSensorHw(),)
    # data path
    bitstat_window_bits: int = 64          # assumed - inside the 16-128 bit windows of Sun et al.
    error_count_period_s: float = 2.0      # printed - the LIGHTMATTER_2026 BER sample period
    error_count_latency_s: float = 1e-3    # assumed (datapath.error_count_latency_s)
    # optional laser tuning actuator
    laser_tune: bool = False               # True adds the optional laser.tune channel
    laser_tune_bits: int = 16              # assumed
    laser_tune_lsb_hz: float = 1e6         # assumed - 1 MHz per code

    # largest heater code - `heater_code_max`, or 2**bits - 1 when it is None.
    @property
    def helper_max_heater_code(
        self: ChannelHardware,  # self = hardware (mixed units) - installed converters and their nominal limits - type ChannelHardware
    ) -> (
        int  # return = maximum (codes) - largest permitted command for the heater converter - type int scalar
    ):
        # The maximum of a b-bit unsigned DAC is 2**b minus one unless hardware imposes a narrower command range.
        return (1 << self.heater_dac_bits) - 1 if self.heater_code_max is None else int(self.heater_code_max)

    # read channel hardware from Config or a mapping of dotted config keys.
    # Config supplies numbers through si and settings through get.
    # plain mappings use key-suffix unit conversion from mrm.params.units.
    # Missing converter specifications use their declared defaults. The sensor table lists installed thermometers.
    # HARDWARE_KEYS defines the mapping.
    # temp_sensors supplies names, sites/attachments, types, rates, latency, and resolution.
    # optional adc_bits and code_zero_c set converter width and the Celsius temperature at code zero.
    @classmethod
    def assembly_channel_hardware(
        cls: type[ChannelHardware],  # cls = record (1) - channel hardware type to construct - type type[ChannelHardware]
        cfg: Any,  # cfg = device (declared units) - validated preset, nominal design view or mapping of device properties - type Any
    ) -> (
        'ChannelHardware'  # return = hardware (mixed units) - nominal channel settings and installed temperature sensors - type ChannelHardware
    ):
        hardware_fields = {}
        # Each published channel property uses the matching preset value when the device supplies it.
        for field_name, key in HARDWARE_KEYS.items():
            value = _helper_device_hardware_value(cfg, key, field_name)
            # The hardware record defines fallback values for absent converter specifications.
            if value is not None:
                hardware_fields[field_name] = value
        rows = helper_design_getter(cfg)("temp_sensors", None) or ()
        # Match the plant sensor table exactly. An empty table describes a device without thermometers.
        hardware_fields["temp_sensors"] = tuple(assembly_sensor_hardware(row, i) for i, row in enumerate(rows))
        return cls(**hardware_fields)


# Read one converter property, using the dimensions of its configuration key for numerical conversions.
def _helper_device_hardware_value(
    cfg: Any,  # cfg = device (declared units) - validated preset, nominal design view or mapping of device properties - type Any
    key: str,  # key = path (1) - device setting that supplies the hardware value - type str scalar
    field_name: str,  # field_name = field (1) - destination property used to choose its storage and conversion - type str scalar
) -> (
    Any  # return = value (field units) - hardware property in its expected units and storage or None when absent - type Any
):
    numeric = field_name not in _NON_NUMERIC_FIELDS
    si_lookup = helper_design_getter(cfg, si=True)
    # A resolved preset already provides physical values in SI.
    if numeric and callable(si_lookup):
        # Using its SI lookup directly avoids applying the unit scale twice.
        return si_lookup(key, None)
    value = helper_design_getter(cfg)(key, None)
    # A bare mapping may carry source evidence alongside the numerical value.
    if isinstance(value, Mapping) and "value" in value:
        value = value["value"]
    # An omitted hardware property leaves its documented fallback in effect.
    if value is None:
        # The caller installs only properties supplied by the device.
        return None
    # Raw physical numbers carry the unit in the key, such as milliamps.
    if numeric:
        from mrm.params.units import helper_to_si

        # Converting the native number here puts a mapping on the same scale as a resolved preset.
        return float(helper_to_si(key, value))
    # Widths and integer limits describe discrete hardware settings.
    if field_name in _INT_FIELDS:
        # The channel table needs these quantities in integer form.
        return int(value)
    # Presence flags control which optional signals are visible.
    if field_name in _BOOL_FIELDS:
        # A false flag removes the optional channel from this device.
        return bool(value)
    # Each programmable gain has a fixed index that appears in the command channel.
    if field_name == "pga_gains":
        # A single gain and a list of gains both become an ordered gain table.
        return tuple(float(gain) for gain in np.atleast_1d(value))
    return str(value)


# how ChannelHardware.assembly_channel_hardware converts each field
_INT_FIELDS = frozenset({"heater_dac_bits", "heater_code_min", "heater_code_max", "bias_dac_bits", "adc_bits",
                         "adc_channels_per_adc", "readback_adc_bits", "bitstat_window_bits", "laser_tune_bits"})


_BOOL_FIELDS = frozenset({"heater_readback_present", "laser_tune"})


_NON_NUMERIC_FIELDS = _INT_FIELDS | _BOOL_FIELDS | {"afe_type", "pga_gains"}


# ChannelHardware field -> config key (the keys of mrm/params/schema_catalog.py)
HARDWARE_KEYS: dict[str, str] = {
    "heater_dac_bits": "ring.heater.dac_bits",
    "heater_code_min": "ring.heater.code_min",
    "heater_code_max": "ring.heater.code_max",
    "heater_update_rate_hz": "ring.heater.dac_max_update_hz",
    "heater_latency_s": "ring.heater.latency_s",
    "bias_dac_bits": "ring.bias_dac.bits",
    "bias_v_min_v": "ring.bias_dac.v_min_v",
    "bias_v_max_v": "ring.bias_dac.v_max_v",
    "bias_update_rate_hz": "ring.bias_dac.update_rate_hz",
    "bias_latency_s": "ring.bias_dac.latency_s",
    "adc_bits": "ring.monitor.adc_bits",
    "adc_rate_hz": "ring.monitor.adc_rate_hz",
    "adc_latency_s": "ring.monitor.adc_latency_s",
    "adc_integration_window_s": "ring.monitor.integration_window_s",
    "adc_full_scale_a": "ring.monitor.adc_full_scale_ua",     # read with cfg.si -> A
    "afe_type": "ring.monitor.afe_type",
    "adc_channels_per_adc": "ring.monitor.adc_mux.channels_per_adc",
    "pga_gains": "ring.monitor.pga_gains",
    "heater_readback_present": "ring.heater.readback.present",
    "readback_adc_bits": "ring.heater.readback.adc_bits",
    "readback_v_full_scale_v": "ring.heater.readback.v_full_scale_v",
    "readback_i_full_scale_a": "ring.heater.readback.i_full_scale_a",
    "readback_rate_hz": "ring.heater.readback.rate_hz",
    "readback_latency_s": "ring.heater.readback.latency_s",
    "bitstat_window_bits": "datapath.bitstat_window_bits",
    "error_count_period_s": "datapath.error_count_period_s",
    "error_count_latency_s": "datapath.error_count_latency_s",
    "laser_tune": "laser.tune.present",
    "laser_tune_bits": "laser.tune.bits",
    "laser_tune_lsb_hz": "laser.tune.lsb_hz",
}


V1_CHANNEL_TABLE: tuple[dict, ...] = (
    # actuators
    dict(name="tx.heater", kind="actuator", shape=("B", "N"), dtype="u:bits", bits="heater_dac_bits",
         range="heater", unit="code", rate="heater_update_rate_hz", latency="heater_latency_s", agg="latest",
         doc="Heater DAC code; heaters only add heat (PAT-1); P(code) law is an uncertainty (07 P1-11)."),
    dict(name="tx.bias", kind="actuator", shape=("B", "N"), dtype="u:bits", bits="bias_dac_bits",
         range="unsigned", unit="code", rate="bias_update_rate_hz", latency="bias_latency_s", agg="latest",
         scale="bias", doc="Bias DAC code over ring.bias_dac.v_min_v..v_max_v (LIGHTMATTER_2026 axis 1.0-3.75 V; 07 P0-7, P1-7)."),
    dict(name="tx.assignment", kind="actuator", shape=("B", "N"), dtype="int32", bits=None, range="line_index",
         unit="index", rate=None, latency=0.0, agg="latest", init=-1,
         doc="Logical ring-to-line map; -1 = unassigned (07 P1-12, PAT-1 barrel shift)."),
    dict(name="datapath.bitstat_threshold", kind="actuator", shape=("B", "N"), dtype="u:bits", bits="adc_bits",
         range="unsigned", unit="code", rate=None, latency=0.0, agg="latest",
         doc="Comparator threshold of the bit-statistics sampler, in monitor ADC codes (07 P0-11)."),
    dict(name="monitor.pga_select", kind="actuator", shape=("B", "N"), dtype="int32", bits=None, range="pga_index",
         unit="index", rate=None, latency=0.0, agg="latest",
         doc="Index into ring.monitor.pga_gains (07 P1-10)."),
    dict(name="laser.tune", kind="actuator", shape=("B", "L"), dtype="i:bits", bits="laser_tune_bits",
         range="signed", unit="code", rate=None, latency=0.0, agg="latest", present="laser_tune", scale="laser",
         doc="Optional per-line laser frequency trim (07 P0-7, P2-8)."),
    # sensors
    dict(name="tx.monitor.samples", kind="sensor", shape=("B", "N", "M"), dtype="i:bits", bits="adc_bits",
         range="unsigned", unit="code", rate="adc_rate_hz", latency="adc_latency_s", agg="block",
         count="tx.monitor.count", scale="adc", doc="Every monitor ADC sample released since the last step."),
    dict(name="tx.monitor.sample_ticks", kind="sensor", shape=("B", "N", "M"), dtype="int64", bits=None,
         range="tick", unit="tick", rate="adc_rate_hz", latency="adc_latency_s", agg="block",
         count="tx.monitor.count", doc="Sample tick of each entry of tx.monitor.samples (end of its window)."),
    dict(name="tx.monitor.count", kind="sensor", shape=("B", "N"), dtype="int32", bits=None, range="count",
         unit="count", rate=None, latency=0.0, agg="count", doc="Number of valid entries along M (<= M)."),
    dict(name="tx.monitor.latest", kind="sensor", shape=("B", "N"), dtype="i:bits", bits="adc_bits",
         range="unsigned", unit="code", rate="adc_rate_hz", latency="adc_latency_s", agg="latest", scale="adc",
         doc="Most recent released monitor sample (held)."),
    dict(name="temp.{t}", kind="sensor", shape=("B", 1), dtype="i:bits", bits="temp", range="unsigned",
         unit="code", rate="temp", latency="temp", agg="latest", scale="temp",
         doc="On-die temperature sensor code (07 P1-10)."),
    dict(name="heater.readback_v", kind="sensor", shape=("B", "N"), dtype="i:bits", bits="readback_adc_bits",
         range="unsigned", unit="code", rate="readback_rate_hz", latency="readback_latency_s", agg="latest",
         present="heater_readback_present", scale="readback_v", doc="Heater voltage readback (07 P1-10)."),
    dict(name="heater.readback_i", kind="sensor", shape=("B", "N"), dtype="i:bits", bits="readback_adc_bits",
         range="unsigned", unit="code", rate="readback_rate_hz", latency="readback_latency_s", agg="latest",
         present="heater_readback_present", scale="readback_i", doc="Heater current readback (07 P1-10)."),
    dict(name="tx.ones_count", kind="sensor", shape=("B", "N"), dtype="int64", bits=None, range="nonneg",
         unit="count", rate=None, latency=0.0, agg="sum", doc="Ones transmitted in the controller window (07 P0-11)."),
    dict(name="tx.bits", kind="sensor", shape=("B", "N"), dtype="int64", bits=None, range="nonneg", unit="count",
         rate=None, latency=0.0, agg="sum", doc="Bits transmitted in the controller window (07 P0-11)."),
    dict(name="datapath.bitstat_above", kind="sensor", shape=("B", "N"), dtype="int32", bits=None,
         range="bitstat", unit="count", rate=None, latency=0.0, agg="latest",
         doc="Monitor samples above datapath.bitstat_threshold in the latest window (07 P0-11)."),
    dict(name="rx.error_count", kind="sensor", shape=("B", "N"), dtype="int64", bits=None, range="nonneg",
         unit="count", rate="error_count", latency="error_count_latency_s", agg="latest",
         doc="Errors counted in the last datapath.error_count_period_s (07 P0-11); held until the next delivery."),
    dict(name="rx.error_count_valid", kind="sensor", shape=("B", "N"), dtype="bool", bits=None, range="flag",
         unit="flag", rate=None, latency=0.0, agg="any",
         doc="True when a new rx.error_count was delivered since the last step."),
    dict(name="monitor_valid", kind="sensor", shape=("B", "N"), dtype="bool", bits=None, range="flag",
         unit="flag", rate=None, latency=0.0, agg="all", init=1,
         doc="False while a fault masks the monitor (adc_drop_mask, adc_stuck; 07 P1-10)."),
    dict(name="adc_overrange", kind="sensor", shape=("B", "N"), dtype="bool", bits=None, range="flag",
         unit="flag", rate=None, latency=0.0, agg="any", doc="A monitor sample clipped at an ADC rail (07 P1-10)."),
    dict(name="tx.heater.applied", kind="sensor", shape=("B", "N"), dtype="u:bits", bits="heater_dac_bits",
         range="heater", unit="code", rate=None, latency=0.0, agg="latest",
         doc="Latched heater DAC register (07 P0-6 applied codes; never the slewed analog value)."),
    dict(name="tx.bias.applied", kind="sensor", shape=("B", "N"), dtype="u:bits", bits="bias_dac_bits",
         range="unsigned", unit="code", rate=None, latency=0.0, agg="latest", scale="bias",
         doc="Latched bias DAC register (07 P0-6 applied codes)."),
)


# Owner of each actuator channel when controller_interface.bind does not name it (other actuators - the scenario).
DEFAULT_BINDINGS: dict[str, str] = {
    "tx.heater": "controller",
    "tx.bias": "scenario",
    "tx.assignment": "scenario",
    "datapath.bitstat_threshold": "controller",
    "monitor.pga_select": "controller",
    "laser.tune": "scenario",
}


# the v1 channel set for `hw`, in table order (temperature channels in sensor order).
# `n_lines` (L) bounds `tx.assignment`.
# Optional channels whose hardware is absent are left out.
def assembly_hardware_channels(
    hw: ChannelHardware | None = None,  # hw = hardware (mixed units) - converter and actuator settings used to define the channels - type ChannelHardware | None
    *,
    n_lines: int = 1,  # n_lines = lines (1) - number of available laser frequencies - type int scalar
) -> (
    dict[str, ChannelSpec]  # return = channels (mixed units) - descriptions of each available sensor and actuator indexed by name - type dict[str, ChannelSpec]
):
    # Standalone interface fixtures can use the nominal hardware description when a device is omitted.
    hw = ChannelHardware() if hw is None else hw
    # Line assignments need at least one physical frequency.
    if n_lines < 1:
        # An empty grid leaves no valid assigned index.
        raise ChannelError(f"n_lines must be >= 1, got {n_lines}")
    out: dict[str, ChannelSpec] = {}
    # Table order fixes the layout shared by reader and writer.
    for row in V1_CHANNEL_TABLE:
        # Some rows exist only when the corresponding hardware is installed.
        if "present" in row and not getattr(hw, row["present"]):
            # An absent converter cannot produce samples or accept commands.
            continue
        # A temperature row expands once per installed thermometer. Each other row names one channel.
        sensors = hw.temp_sensors if "{t}" in row["name"] else (None,)
        # Give each expanded row its own converter and channel name.
        for sensor in sensors:
            channel = _assembly_channel_from_row(row, hw, n_lines, sensor)
            # Two rows with the same name would overwrite a physical reading in the result.
            if channel.name in out:
                # Reject the collision before installing either reading under the wrong identity.
                raise ChannelError(f"duplicate channel name {channel.name!r}")
            out[channel.name] = channel
    return out


# Resolve one table entry - a literal (or None) as is, 'temp' from the sensor `ts`, 'error_count' as the error-count rate (1/s), else the ChannelHardware attribute named `ref`.
# `what` is 'bits', 'rate' or 'latency'.
def _helper_hardware_value(
    hw: ChannelHardware,  # hw = hardware (mixed units) - converter and actuator settings used to define the channels - type ChannelHardware
    ref: str | int | float | None,  # ref = reference (field units) - a literal value or the named hardware property in the channel table - type str | int | float | None
    ts: TempSensorHw | None,  # ts = sensor (mixed units) - installed temperature converter for a temperature-channel row - type TempSensorHw | None
    what: str,  # what = quantity (1) - bits, sample rate or latency requested by the row - type str scalar
) -> (
    int | float | None  # return = setting (field units) - converter width in bits, rate in hertz or delivery latency in seconds - type int | float | None
):
    # A literal table entry already carries the required timing or bit width.
    if ref is None or isinstance(ref, (int, float)):
        # None means the hardware has no applicable value for this field.
        return ref
    # Thermometers can use different converters at different locations.
    if ref == "temp":
        # Use this sensor’s own width, sample rate or latency.
        return {"bits": ts.bits, "rate": ts.rate_hz, "latency": ts.latency_s}[what]
    # The error counter reports once during each configured counting interval.
    if ref == "error_count":
        # One event per interval gives the rate in inverse seconds.
        return 1.0 / hw.error_count_period_s
    return getattr(hw, ref)


# the ChannelSpec of one V1_CHANNEL_TABLE row (for temperature sensor `ts` when the name has "{t}").
def _assembly_channel_from_row(
    row: dict,  # row = channel (mixed units) - one row of the hardware-channel table - type dict
    hw: ChannelHardware,  # hw = hardware (mixed units) - converter and actuator settings used to define the channels - type ChannelHardware
    n_lines: int,  # n_lines = lines (1) - number of available laser frequencies - type int scalar
    ts: TempSensorHw | None,  # ts = sensor (mixed units) - installed temperature converter for a temperature-channel row - type TempSensorHw | None
) -> (
    ChannelSpec  # return = channel (mixed units) - bounds, storage, timing and unit conversion for one device signal - type ChannelSpec
):
    # Temperature channels substitute the device’s actual sensor name into the table template.
    name = row["name"].replace("{t}", ts.name) if ts is not None else row["name"]
    bits = _helper_hardware_value(hw, row["bits"], ts, "bits")
    rule = row["range"]
    # The heater can have command limits narrower than the full converter span.
    if rule == "heater":
        lo, hi = int(hw.heater_code_min), int(hw.helper_max_heater_code)
        # A b-bit converter addresses codes from zero through 2**b minus one.
        if hi > (1 << hw.heater_dac_bits) - 1:
            # A configured upper limit beyond the converter would promise an unreachable command.
            raise ChannelError(f"ring.heater.code_max {hi} exceeds the {hw.heater_dac_bits}-bit DAC")
    elif rule == "unsigned":
        # There are 2**bits nonnegative code words including zero.
        lo, hi = 0, (1 << int(bits)) - 1
    elif rule == "signed":
        # Two’s-complement storage assigns half the words to negative codes and retains a code for zero.
        lo, hi = -(1 << (int(bits) - 1)), (1 << (int(bits) - 1)) - 1
    elif rule == "line_index":
        # The largest zero-based index selects the last line. Minus one records an unassigned ring.
        lo, hi = -1, n_lines - 1
    elif rule == "pga_index":
        # Gain commands select an entry in the ordered amplifier gain table.
        lo, hi = 0, len(hw.pga_gains) - 1
    elif rule in ("tick", "nonneg"):
        # Nonnegative event totals and tick timestamps use the full signed 64-bit positive range.
        lo, hi = 0, INT64_MAX
    elif rule == "count":
        # A sample-block count is stored in a narrower signed 32-bit field.
        lo, hi = 0, INT32_MAX
    elif rule == "bitstat":
        # At most one above-threshold count is possible per bit in the window.
        lo, hi = 0, int(hw.bitstat_window_bits)
    elif rule == "flag":
        # Hardware validity and saturation signals have two possible states.
        lo, hi = 0, 1
    else:
        # Every channel range must specify which integer codes can occur.
        raise ChannelError(f"{name}: unknown range rule {rule!r}")
    # Storage marked unsigned must hold the full nonnegative converter range.
    if row["dtype"] == "u:bits":
        dtype = _helper_unsigned_storage(int(bits))
    # Some observation and tuning fields use signed storage even when their legal codes are nonnegative.
    elif row["dtype"] == "i:bits":
        # a signed w-bit code has w - 1 magnitude bits - an unsigned w-bit code needs w (int32 holds 31)
        dtype = _helper_signed_storage(int(bits) - (1 if rule == "signed" else 0))
    else:
        # A row with a fixed type retains its wire representation.
        dtype = row["dtype"]
    # nominal linear conversion physical = offset + scale * code (left None for converters without one)
    scale = offset = phys_unit = None
    scale_kind = row.get("scale")
    # Bias code zero and full scale are tied to the two calibrated voltage limits.
    if scale_kind == "bias":
        # Voltage span divided by the number of code intervals gives volts per code.
        scale = (hw.bias_v_max_v - hw.bias_v_min_v) / ((1 << hw.bias_dac_bits) - 1)
        offset, phys_unit = hw.bias_v_min_v, "V"
    elif scale_kind == "laser":
        # Each signed trim code adds a fixed frequency increment around zero.
        scale, offset, phys_unit = hw.laser_tune_lsb_hz, 0.0, "Hz"
    elif scale_kind == "adc" and hw.adc_full_scale_a is not None:
        # Monitor full-scale amperes divided by the largest code gives amps per ADC count.
        scale, offset, phys_unit = hw.adc_full_scale_a / ((1 << hw.adc_bits) - 1), 0.0, "A"
    elif scale_kind == "temp":
        # The thermometer supplies both the kelvins per count and the Celsius temperature at code zero.
        scale, offset, phys_unit = ts.lsb_k, ts.offset_c, "degC"
    elif scale_kind == "readback_v":
        # Divide the voltage full scale by the largest readback code to get volts per count.
        scale, offset, phys_unit = hw.readback_v_full_scale_v / ((1 << hw.readback_adc_bits) - 1), 0.0, "V"
    elif scale_kind == "readback_i":
        # The current readback uses its own full-scale amperes and the same converter width.
        scale, offset, phys_unit = hw.readback_i_full_scale_a / ((1 << hw.readback_adc_bits) - 1), 0.0, "A"
    rate = _helper_hardware_value(hw, row["rate"], ts, "rate")
    latency = _helper_hardware_value(hw, row["latency"], ts, "latency")
    # Each channel carries its legal codes and nominal scale. A missing rate means the controller edge sets the cadence.
    return ChannelSpec(
        name=name, kind=row["kind"], shape=row["shape"], dtype=dtype, bits=None if bits is None else int(bits),
        min=lo, max=hi, unit=row["unit"], rate_hz=None if rate is None else float(rate),
        latency_s=float(latency or 0.0), agg=row["agg"], count_channel=row.get("count"),
        init=int(row.get("init", max(lo, 0))), scale=scale, offset=offset,
        phys_unit=phys_unit, optional="present" in row, doc=row["doc"])


# Dtype of a `bits`-wide unsigned code - uint16 up to 16 bits (all v1 converters), uint32 up to 32 bits, else int64.
def _helper_unsigned_storage(
    bits: int,  # bits = width (bits) - number of value bits in the unsigned code - type int scalar
) -> (
    str  # return = dtype (1) - NumPy storage name that can hold every nonnegative converter code - type str scalar
):
    # Choose storage large enough for the maximum code. At most 63 value bits fit the signed packet word.
    return "uint16" if bits <= 16 else "uint32" if bits <= 32 else "int64"


# Signed dtype for a code with `magnitude_bits` value bits (sign excluded) - int32 up to 31 bits, else int64.
def _helper_signed_storage(
    magnitude_bits: int,  # magnitude_bits = width (bits) - number of value bits excluding the sign bit - type int scalar
) -> (
    str  # return = dtype (1) - signed NumPy storage name with room for the requested magnitude - type str scalar
):
    # An int32 reserves one bit for the sign and holds up to 31 magnitude bits.
    return "int32" if magnitude_bits <= 31 else "int64"
