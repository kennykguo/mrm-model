# Convert device periods, converter windows and link delays to integer simulation ticks.
from __future__ import annotations

import numpy as np

from mrm.params import schema
from mrm.params.config import Config
from mrm.params.realization.properties import RealizeError, TimingParams
from mrm.params.units import helper_to_si


# whole plant ticks of a period key, or of the period 1/rate of a rate key (`default` when absent or <= 0).
def _helper_period_ticks(
    cfg: Config,  # cfg = device (mixed units) - resolved hardware settings in their declared units - type Config
    path: str,  # path = path (1) - dotted preset field that supplies a period or rate - type str scalar
    default: int,  # default = fallback (tick) - schedule to use for a missing or inactive field - type int scalar
    rate: bool = True,  # rate = rate flag (1) - true for a frequency input and false for a duration - type bool scalar
) -> (
    int  # return = period (tick) - nearest integral number of plant steps per update - type int scalar
):
    value = cfg.helper_device_value(path)
    # A device can omit an optional clock, such as its readback rate.
    if value is None:
        return default
    dt = float(cfg.helper_value_in_si("sim.dt_plant_s"))
    si_value = float(helper_to_si(path, value))
    # Zero can describe an inactive schedule and has no reciprocal period.
    if si_value <= 0:
        return default
    # A rate gives seconds per event after taking its reciprocal. A period already measures seconds.
    ticks = (1.0 / si_value if rate else si_value) / dt
    # The engine schedules hardware events only at integer tick boundaries.
    return int(round(ticks))


# Expand a pre-rounded I/O delay to one integer tick count per world.
def _packing_latency_ticks(
    vals: dict[str, np.ndarray],  # vals = fields (SI units) - resolved quantities indexed by path, with latency arrays of shape (worlds, 1) where worlds counts devices - type dict[str, np.ndarray]
    channel: str,  # channel = channel (1) - I/O link such as tx.monitor - type str scalar
    count: int,  # count = worlds (1) - number of devices with an independent latency - type int scalar
) -> (
    np.ndarray  # return = delay (tick) - integer count for each device, shape (count, 1) where count is the number of worlds - type np.ndarray
):
    path = f"derived.timing.{channel}.latency_ticks"
    # The timing relation has already applied the device’s latency scale and rounded this link to ticks.
    if path in vals:
        return np.broadcast_to(np.asarray(vals[path], np.int64), (count, 1)).copy()
    # A missing link delay adds no pipeline stages.
    return np.zeros((count, 1), dtype=np.int64)


# build hardware timing in whole plant ticks after checking compatibility.
# the integration window must fit the ADC period, including all multiplexed windows.
# controller updates must respect the heater DAC rate.
# reject all detected timing violations together before building latency arrays.
def _assembly_device_timing(
    cfg: Config,  # cfg = device (mixed units) - resolved hardware settings in their declared units - type Config
    vals: dict[str, np.ndarray],  # vals = fields (SI units) - resolved quantities indexed by path, with latency arrays of shape (worlds, 1) where worlds counts devices - type dict[str, np.ndarray]
    latency_scale: np.ndarray,  # latency_scale = scale (1) - multiplier on nominal latency, shape (worlds, 1) where worlds counts devices - type np.ndarray
) -> (
    TimingParams  # return = schedule (tick) - compatible periods, integration windows and link delays used by the engine - type TimingParams
):
    dt_s = float(cfg.helper_value_in_si("sim.dt_plant_s"))
    adc_ticks = _helper_period_ticks(cfg, "ring.monitor.adc_rate_hz", default=0)
    controller_ticks = _helper_period_ticks(cfg, "controller_interface.update_rate_hz", default=0)
    front_end = str(cfg.helper_device_value("ring.monitor.afe_type"))
    # Only an integrating converter accumulates photocurrent over an explicit window.
    window_ticks = (_helper_period_ticks(cfg, "ring.monitor.integration_window_s", default=0, rate=False)
                    if front_end == "integrate_dump" else 0)
    errors = []
    # An ADC cannot produce two separately scheduled conversions within one plant tick.
    if adc_ticks < 1:
        errors.append("ring.monitor.adc_rate_hz must give an ADC period of at least one tick")
    # One integrating ADC must finish all of its acquisition windows before the next conversion period.
    if front_end == "integrate_dump":
        # A zero-length window collects no signal.
        if window_ticks < 1:
            errors.append("ring.monitor.integration_window_s must be at least one tick")
        # A longer window would overlap the next conversion.
        if window_ticks > adc_ticks:
            errors.append(f"ring.monitor.integration_window_s ({window_ticks} ticks) must fit in one ADC period "
                        f"({adc_ticks} ticks)")
        channels_per_adc = int(cfg.helper_device_value("ring.monitor.adc_mux.channels_per_adc") or 1)
        # A shared converter visits its rings in sequence, so their integration times add.
        if (str(cfg.helper_device_value("ring.monitor.adc_mux.order") or "round_robin") == "round_robin" and channels_per_adc > 1
                and channels_per_adc * window_ticks > adc_ticks >= 1):
            # Each ring consumes one full acquisition window per converter period.
            errors.append(f"ring.monitor.adc_mux: {channels_per_adc} rings take turns on one integrating converter, so "
                        f"their {window_ticks}-tick windows need {channels_per_adc * window_ticks} ticks per ADC "
                        f"period ({adc_ticks} ticks)")
    # A local reference at each photodiode requires a separate converter there.
    if (str(cfg.helper_device_value("ring.monitor.adc_ref_site") or "package_base") == "monitor_pd"
            and int(cfg.helper_device_value("ring.monitor.adc_mux.channels_per_adc") or 1) > 1):
        errors.append("ring.monitor.adc_ref_site monitor_pd puts each ring's converter at its PD, which needs "
                    "ring.monitor.adc_mux.channels_per_adc = 1")
    max_update_hz = cfg.helper_device_value("ring.heater.dac_max_update_hz")
    # Compare the controller cadence with the maximum update frequency of the heater DAC.
    if controller_ticks and max_update_hz:
        # The reciprocal of updates per second gives seconds between writes.
        min_period = 1.0 / float(helper_to_si("dac_max_update_hz", max_update_hz))
        # The shortest supported period bounds consecutive writes, allowing rounding at the boundary.
        if controller_ticks * dt_s < min_period * (1 - 1e-9):
            # Show both periods in seconds to make the incompatible clock settings comparable.
            errors.append(f"controller period {controller_ticks * dt_s:g} s is shorter than the heater DAC's minimum "
                        f"update period {min_period:g} s")
    bias_rate = cfg.helper_device_value("ring.bias_dac.update_rate_hz")
    # The bias DAC also needs at least one simulation tick between updates.
    if bias_rate is not None and _helper_period_ticks(cfg, "ring.bias_dac.update_rate_hz", default=1) < 1:
        errors.append("ring.bias_dac.update_rate_hz must give a period of at least one tick")
    # Report all incompatible clocks together so the experimenter can correct the setup in one edit.
    if errors:
        raise RealizeError("timing rules: " + "; ".join(errors))

    ramp_s = cfg.helper_device_value("sim.reset_ramp_s")
    worlds = latency_scale.shape[0]
    # A reset with no physical ramp takes zero ticks.
    return TimingParams(
        dt_s=dt_s, controller_period_ticks=controller_ticks, adc_period_ticks=adc_ticks,
        integration_window_ticks=window_ticks,
        monitor_latency_ticks=_packing_latency_ticks(vals, "tx.monitor", worlds),
        heater_latency_ticks=_packing_latency_ticks(vals, "tx.heater", worlds),
        bias_latency_ticks=_packing_latency_ticks(vals, "tx.bias", worlds),
        readback_latency_ticks=_packing_latency_ticks(vals, "heater.readback", worlds),
        readback_period_ticks=_helper_period_ticks(cfg, "ring.heater.readback.rate_hz", default=0),
        error_count_latency_ticks=_packing_latency_ticks(vals, "rx.error_count", worlds), latency_scale=latency_scale.copy(),
        reset_protocol=schema.helper_enum_code("sim.reset_protocol", cfg.helper_device_value("sim.reset_protocol")),
        reset_ramp_ticks=int(round(float(ramp_s) / dt_s)) if ramp_s else 0,
        substep_policy=schema.helper_enum_code("sim.substep_policy", cfg.helper_device_value("sim.substep_policy")),
        max_detuning_step_m=float(cfg.helper_device_value("sim.max_detuning_step_pm") or 0.2) * 1e-12,
        min_samples_per_dither_period=int(cfg.helper_device_value("sim.min_samples_per_dither_period") or 8))
