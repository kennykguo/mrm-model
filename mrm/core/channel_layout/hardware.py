# Build the available channels from the physical sensor and driver configuration.
from __future__ import annotations

from mrm.core.device_inputs import helper_design_getter

import re
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from mrm.core.channel_layout.channel import (
    INT32_MAX,
    INT64_MAX,
    ChannelError,
    ChannelSpec,
)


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

    def __post_init__(self):
        if not re.match(r"^[a-z][a-z0-9_]*$", self.name):
            raise ChannelError(f"temperature sensor name {self.name!r} must be a lower-case identifier")


# hardware facts that set the channel ranges, rates and latencies.
# each field maps to one config key (`HARDWARE_KEYS`).
# the defaults are fallbacks with their provenance noted (source ids as in mrm/params/sources.yaml), and presets override them.
@dataclass(frozen=True)
class ChannelHardware:
    # heater DAC (inferred - the G26 codes reach about 49.3 k (LM26-S slide 10), so >= 16 bits - PAT-2 - "e.g., 16 bits")
    heater_dac_bits: int = 16
    # Actuator limits come from the hardware, not from the narrower code range that one measurement used (the textbook's REF.heaterDacCodeRange, unverified).
    heater_code_min: int = 0               # the full hardware range 0 .. 65535
    heater_code_max: int | None = None     # None -> 2**bits - 1 (the full hardware range)
    heater_update_rate_hz: float | None = None   # None - one update per controller step (ring.heater.dac_max_update_hz)
    heater_latency_s: float = 0.0          # assumed (ring.heater.latency_s - unpublished)
    # bias DAC - only the 1.0-3.75 V range is published - everything else is assumed
    bias_dac_bits: int = 12                # assumed
    bias_v_min_v: float = 1.0              # printed - the G26 relOMA bias axis (LM26-S slide 9)
    bias_v_max_v: float = 3.75             # printed - the G26 relOMA bias axis (LM26-S slide 9)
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
    error_count_period_s: float = 2.0      # printed - the G26 BER sample period
    error_count_latency_s: float = 1e-3    # assumed (datapath.error_count_latency_s)
    # optional laser tuning actuator
    laser_tune: bool = False               # True adds the optional laser.tune channel
    laser_tune_bits: int = 16              # assumed
    laser_tune_lsb_hz: float = 1e6         # assumed - 1 MHz per code

    # largest heater code - `heater_code_max`, or 2**bits - 1 when it is None.
    @property
    def heater_max(self) -> int:
        return (1 << self.heater_dac_bits) - 1 if self.heater_code_max is None else int(self.heater_code_max)

    # read channel hardware from Config or a mapping of dotted config keys.
    # Config supplies numbers through si and settings through get.
    # plain mappings use key-suffix unit conversion from mrm.params.units.
    # missing keys retain the defaults.
    # HARDWARE_KEYS defines the mapping.
    # temp_sensors supplies names, sites/attachments, types, rates, latency, and resolution.
    # optional adc_bits and code_zero_c set converter width and the Celsius temperature at code zero.
    @classmethod
    def from_config(cls, cfg) -> "ChannelHardware":
        has_si = callable(helper_design_getter(cfg, si=True))
        helper_to_si = None
        if not has_si:
            try:                                   # plain mapping in config units - convert by key suffix
                from mrm.params.units import helper_to_si
            except ImportError:                    # pragma: no cover - params layer absent
                helper_to_si = None

        # the value of one config key - SI for numbers, as given for settings - None if absent.
        def read_key(key, numeric):
            if has_si and numeric:
                return helper_design_getter(cfg, si=True)(key, None)
            v = helper_design_getter(cfg)(key, None)
            v = v.get("value") if isinstance(v, Mapping) and "value" in v else v
            if v is not None and numeric and helper_to_si is not None:
                v = helper_to_si(key, v)
            return v

        hardware_fields: dict[str, object] = {}
        for field_name, key in HARDWARE_KEYS.items():
            numeric = field_name not in _NON_NUMERIC_FIELDS
            v = read_key(key, numeric)
            if v is None:
                continue
            if field_name in _INT_FIELDS:
                v = int(v)
            elif field_name in _BOOL_FIELDS:
                v = bool(v)
            elif field_name == "pga_gains":
                v = tuple(float(g) for g in np.atleast_1d(v))
            elif field_name == "afe_type":
                v = str(v)
            else:
                v = float(v)
            hardware_fields[field_name] = v
        table = helper_design_getter(cfg)("temp_sensors", None)
        if table:
            sensors = []
            for i, s in enumerate(table):
                s = {k: (v.get("value") if isinstance(v, Mapping) and "value" in v else v) for k, v in s.items()}
                default = TempSensorHw()

                def pick(k, fallback, s=s):
                    v = s.get(k)
                    return fallback if v is None else v
                sensors.append(TempSensorHw(
                    name=str(pick("name", f"t{i}")), bits=int(pick("adc_bits", default.bits)),
                    lsb_k=float(pick("resolution_k", default.lsb_k)),
                    offset_c=float(pick("code_zero_c", default.offset_c)),
                    rate_hz=float(pick("sample_rate_hz", default.rate_hz)),
                    latency_s=float(pick("latency_s", default.latency_s)),
                    site=str(pick("site", pick("attach", default.site))), type=str(pick("type", default.type))))
            hardware_fields["temp_sensors"] = tuple(sensors)
        return cls(**hardware_fields)


# how ChannelHardware.from_config converts each field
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
         scale="bias", doc="Bias DAC code over ring.bias_dac.v_min_v..v_max_v (G26 axis 1.0-3.75 V; 07 P0-7, P1-7)."),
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
def build_v1_channels(hw: ChannelHardware | None = None, *, n_lines: int = 1) -> dict[str, ChannelSpec]:
    hw = ChannelHardware() if hw is None else hw
    if n_lines < 1:
        raise ChannelError(f"n_lines must be >= 1, got {n_lines}")
    out: dict[str, ChannelSpec] = {}
    for row in V1_CHANNEL_TABLE:
        if "present" in row and not getattr(hw, row["present"]):
            continue
        if "{t}" in row["name"]:
            for ts in hw.temp_sensors:
                spec = _channel_from_row(row, hw, n_lines, ts)
                out[spec.name] = spec
        else:
            spec = _channel_from_row(row, hw, n_lines, None)
            out[spec.name] = spec
    names = [s.name for s in out.values()]
    if len(set(names)) != len(names):
        raise ChannelError(f"duplicate channel names in {names}")
    return out


# Resolve one table entry - a literal (or None) as is, 'temp' from the sensor `ts`, 'error_count' as the error-count rate (1/s), else the ChannelHardware attribute named `ref`.
# `what` is 'bits', 'rate' or 'latency'.
def _hardware_value(hw: ChannelHardware, ref, ts: TempSensorHw | None, what: str):
    if ref is None or isinstance(ref, (int, float)):
        return ref
    if ref == "temp":
        return {"bits": ts.bits, "rate": ts.rate_hz, "latency": ts.latency_s}[what]
    if ref == "error_count":
        return 1.0 / hw.error_count_period_s
    return getattr(hw, ref)


# the ChannelSpec of one V1_CHANNEL_TABLE row (for temperature sensor `ts` when the name has "{t}").
def _channel_from_row(row: dict, hw: ChannelHardware, n_lines: int, ts: TempSensorHw | None) -> ChannelSpec:
    name = row["name"].replace("{t}", ts.name) if ts is not None else row["name"]
    bits = _hardware_value(hw, row["bits"], ts, "bits")
    rule = row["range"]
    if rule == "heater":
        lo, hi = int(hw.heater_code_min), int(hw.heater_max)
        if hi > (1 << hw.heater_dac_bits) - 1:
            raise ChannelError(f"ring.heater.code_max {hi} exceeds the {hw.heater_dac_bits}-bit DAC")
    elif rule == "unsigned":
        lo, hi = 0, (1 << int(bits)) - 1
    elif rule == "signed":
        lo, hi = -(1 << (int(bits) - 1)), (1 << (int(bits) - 1)) - 1
    elif rule == "line_index":
        lo, hi = -1, n_lines - 1
    elif rule == "pga_index":
        lo, hi = 0, len(hw.pga_gains) - 1
    elif rule == "tick":
        lo, hi = 0, INT64_MAX
    elif rule == "count":
        lo, hi = 0, INT32_MAX
    elif rule == "nonneg":
        lo, hi = 0, INT64_MAX
    elif rule == "bitstat":
        lo, hi = 0, int(hw.bitstat_window_bits)
    elif rule == "flag":
        lo, hi = 0, 1
    else:
        raise ChannelError(f"{name}: unknown range rule {rule!r}")
    if row["dtype"] == "u:bits":
        dtype = _unsigned_dtype(int(bits))
    elif row["dtype"] == "i:bits":
        # a signed w-bit code has w - 1 magnitude bits - an unsigned w-bit code needs w (int32 holds 31)
        dtype = _signed_dtype(int(bits) - (1 if rule == "signed" else 0))
    else:
        dtype = row["dtype"]
    # nominal linear conversion physical = offset + scale * code (left None for converters without one)
    scale = offset = phys_unit = None
    scale_kind = row.get("scale")
    if scale_kind == "bias":
        scale = (hw.bias_v_max_v - hw.bias_v_min_v) / ((1 << hw.bias_dac_bits) - 1)
        offset, phys_unit = hw.bias_v_min_v, "V"
    elif scale_kind == "laser":
        scale, offset, phys_unit = hw.laser_tune_lsb_hz, 0.0, "Hz"
    elif scale_kind == "adc" and hw.adc_full_scale_a is not None:
        scale, offset, phys_unit = hw.adc_full_scale_a / ((1 << hw.adc_bits) - 1), 0.0, "A"
    elif scale_kind == "temp":
        scale, offset, phys_unit = ts.lsb_k, ts.offset_c, "degC"
    elif scale_kind == "readback_v":
        scale, offset, phys_unit = hw.readback_v_full_scale_v / ((1 << hw.readback_adc_bits) - 1), 0.0, "V"
    elif scale_kind == "readback_i":
        scale, offset, phys_unit = hw.readback_i_full_scale_a / ((1 << hw.readback_adc_bits) - 1), 0.0, "A"
    rate = _hardware_value(hw, row["rate"], ts, "rate")
    latency = _hardware_value(hw, row["latency"], ts, "latency")
    return ChannelSpec(
        name=name, kind=row["kind"], shape=row["shape"], dtype=dtype, bits=None if bits is None else int(bits),
        min=lo, max=hi, unit=row["unit"], rate_hz=None if rate is None else float(rate),
        latency_s=float(latency or 0.0), agg=row["agg"], count_channel=row.get("count"),
        init=int(row.get("init", max(lo, 0) if lo <= 0 <= hi else lo)), scale=scale, offset=offset,
        phys_unit=phys_unit, optional="present" in row, doc=row["doc"])


# Dtype of a `bits`-wide unsigned code - uint16 up to 16 bits (all v1 converters), uint32 up to 32 bits, else int64.
def _unsigned_dtype(bits: int) -> str:
    return "uint16" if bits <= 16 else "uint32" if bits <= 32 else "int64"


# Signed dtype for a code with `magnitude_bits` value bits (sign excluded) - int32 up to 31 bits, else int64.
def _signed_dtype(magnitude_bits: int) -> str:
    return "int32" if magnitude_bits <= 31 else "int64"
