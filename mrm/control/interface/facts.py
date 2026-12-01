# Nominal hardware values and scheduling rules that a controller may read.
from __future__ import annotations

from dataclasses import dataclass

from mrm.core.channels import V1_CHANNEL_TABLE

# controller_interface.schedule - update all rings at each edge, or ring j % N at edge j on one shared datapath
SCHEDULES = ("simultaneous", "round_robin")


# controller_interface.on_out_of_range - clip and count commands outside their channel range, or raise an error
ON_OUT_OF_RANGE = ("clip", "error")


# sensor channels whose ChannelSpec scale converts ADC codes to A - requires nominal monitor knowledge
_ADC_SCALED_CHANNELS = frozenset(r["name"] for r in V1_CHANNEL_TABLE if r.get("scale") == "adc")


# access to a channel that the controller interface does not declare.
class UndeclaredChannelError(KeyError):
    # display the interface diagnostic without KeyError adding quotation marks.
    def __str__(
        self: UndeclaredChannelError,  # self = error (1) - exception carrying the channel diagnostic - type UndeclaredChannelError
    ) -> str:  # return = message (1) - text presented to the controller author - type str
        # an exception constructed without a diagnostic has an empty display string.
        return str(self.args[0]) if self.args else ""


# an action value outside its channel range, with on_out_of_range = error.
class ActionRangeError(ValueError):
    pass


# hardware limits and timing for a heater or bias DAC.
# it converts a whole-number command into a device setting, such as a heater drive or bias voltage.
# bits is the code width.
# code_min and code_max are limits in codes.
# latency_ticks is the DAC delay in simulation ticks, separate from controller computation delay.
# update_period_ticks is the shortest allowed interval in ticks - None means every controller update.
# phys_min and phys_max give the nominal output range in phys_unit when documented.
@dataclass(frozen=True)
class DacFacts:

    bits: int
    code_min: int
    code_max: int
    latency_ticks: int
    update_period_ticks: int | None = None
    phys_min: float | None = None
    phys_max: float | None = None
    phys_unit: str | None = None


# hardware limits and timing for the monitor ADC.
# it converts the monitor's analog signal into a whole-number reading.
# bits is the code width.
# full_scale_codes is the largest reading, 2**bits - 1.
# rate_hz gives the sample rate per ring in Hz.
# period_ticks gives the interval in simulation ticks.
# channels_per_adc rings can share one converter, with staggered sample times.
# latency_ticks is the conversion delay in ticks.
# integration_window_ticks is the averaging window in ticks for integrate_dump - it is zero for an RC analog front end.
# afe_type selects that front end.
# pga_gains lists dimensionless programmable amplifier gains.
@dataclass(frozen=True)
class AdcFacts:

    bits: int
    full_scale_codes: int
    rate_hz: float
    period_ticks: int
    latency_ticks: int
    integration_window_ticks: int
    afe_type: str
    channels_per_adc: int
    pga_gains: tuple


# the channel, conversion scale, location, and timing of one temperature sensor.
# convert its code to degrees Celsius with offset_c + lsb_k * code.
# a temperature change of one kelvin equals a change of one degree Celsius.
@dataclass(frozen=True)
class TempSensorFacts:

    name: str
    channel: str
    bits: int
    lsb_k: float
    offset_c: float
    rate_hz: float
    period_ticks: int
    latency_ticks: int
    site: str
    type: str
