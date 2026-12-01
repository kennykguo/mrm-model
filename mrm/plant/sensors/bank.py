# Combine installed sensors into the readings released at the controller edge.
from __future__ import annotations

from numpy.typing import ArrayLike
from mrm.plant.sensors.monitor import (
    MonitorBank,
)
from mrm.plant.sensors.readback import (
    ReadbackBank,
)
from mrm.plant.sensors.temperature import (
    TempSensorBank,
)


# composite
# every sensor of the plant for the Python slow path - monitor (+ optional reference tap), temperature sensors and heater readback, with one `tick` per plant interval and one `release` per controller edge.
# release(now) returns sensor and new-sample dictionaries.
# channels include tx.monitor.*, monitor_valid, adc_overrange, and temp.<name>.
# heater.readback_v and heater.readback_i supply actuator readback.
# a reference tap also adds tx.monitor_ref.*, monitor_ref_valid, and adc_ref_overrange.
# reference-tap channels do not yet have ChannelSpec entries.
class SensingBank:

    # connect the monitor with the optional sensor, reference and readback banks.
    def __init__(
        self: SensingBank,  # self = bank (mixed units) - installed sensor banks and their clocks - type SensingBank
        monitor: MonitorBank,  # monitor = monitor (mixed units) - ring photodiode monitor bank - type MonitorBank
        temps: TempSensorBank | None = None,  # temps = temps (mixed units) - optional device temperature sensor bank - type TempSensorBank or None
        readback: ReadbackBank | None = None,  # readback = readback (mixed units) - optional heater voltage and current converters - type ReadbackBank or None
        ref_tap: MonitorBank | None = None,  # ref_tap = tap (mixed units) - optional reference optical monitor - type MonitorBank or None
    ) -> (
        None  # return = None - initialize the installed hardware and its sampling state - type None
    ):
        self.monitor, self.temps, self.readback, self.ref_tap = monitor, temps, readback, ref_tap


    # restart every installed measurement chain at the same simulation origin.
    # axes - B = simulated worlds.
    def assembly_reset_sensor_banks(
        self: SensingBank,  # self = bank (mixed units) - installed sensor banks and their clocks - type SensingBank
        noise_seeds: ArrayLike | None = None,  # noise_seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,) or None
    ) -> (
        None  # return = None - clear sampled history and optionally replace noise streams - type None
    ):
        # all installed banks need their own accumulated samples and noise history reset.
        for bank in (self.monitor, self.temps, self.readback, self.ref_tap):
            # an omitted optional bank has no state to reset.
            if bank is not None:
                bank.assembly_reset_sensor_state(noise_seeds)


    # one plant interval [k, k+1) of every bank (arguments as in `MonitorBank.physics_sample_monitor_tick` - t_base_k is the package base temperature the ADC reference sees under adc_ref_site package_base).
    # axes - B = simulated worlds, N = rings or lanes, S = temperature sensors.
    def physics_sample_all_sensors(
        self: SensingBank,  # self = bank (mixed units) - installed sensor banks and their clocks - type SensingBank
        k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
        *,
        p_pd_w: ArrayLike,  # p_pd_w = P_PD (W) - optical power reaching the monitor diode - type array-like, broadcast to (B,N)
        p_bg_w: ArrayLike = 0.0,  # p_bg_w = P_bg (W) - background optical power before stray-light coupling - type array-like, broadcast to (B,N)
        t_pd_k: ArrayLike | None = None,  # t_pd_k = T_PD (K) - photodiode temperature used for dark current - type array-like, broadcast to (B,N) or None
        t_adc_k: ArrayLike | None = None,  # t_adc_k = T_ADC (K) - converter reference temperature used for gain drift - type array-like, broadcast to (B,N) or None
        pga_select: ArrayLike | None = None,  # pga_select = i_g (1) - programmable amplifier gain index - type array-like, broadcast to (B,N) or None
        fault: ArrayLike | None = None,  # fault = fault (1) - hardware fault bit mask - type array-like, broadcast to (B,N) or None
        t_site_k: ArrayLike | None = None,  # t_site_k = T_site (K) - physical temperature at each installed sensor site - type array-like, broadcast to (B,S) or None
        heater_v: ArrayLike | None = None,  # heater_v = V_H (V) - measured heater voltage - type array-like, broadcast to (B,N) or None
        heater_i: ArrayLike | None = None,  # heater_i = I_H (A) - measured heater current - type array-like, broadcast to (B,N) or None
        p_ref_w: ArrayLike | None = None,  # p_ref_w = P_ref (W) - optical power at the reference monitor tap - type array-like, broadcast to (B,N) or None
        t_base_k: ArrayLike | None = None,  # t_base_k = T_base (K) - shared package reference temperature - type array-like, broadcast to (B,) or None
    ) -> (
        None  # return = None - advance each installed sensor bank through this plant interval - type None
    ):
        self.monitor.physics_sample_monitor_tick(k, p_pd_w, p_bg_w, t_pd_k, t_adc_k, pga_select, fault, t_base_k=t_base_k)
        # a reference tap measures a separate optical input using its own converter stream.
        if self.ref_tap is not None:
            # a disconnected reference optical input supplies zero signal power.
            self.ref_tap.physics_sample_monitor_tick(k, 0.0 if p_ref_w is None else p_ref_w, 0.0, t_pd_k, t_adc_k, pga_select, None,
                              t_base_k=t_base_k)
        # temperature sensors consume modeled site temperatures only when at least one sensor exists.
        if self.temps is not None and self.temps.hw.S > 0:
            # an enabled temperature bank requires values at its physical observer sites.
            if t_site_k is None:
                raise ValueError("temperature sensors need t_site_k (B, S)")
            self.temps.physics_sample_temperature_tick(k, t_site_k)
        # an enabled readback circuit samples actual heater voltage and current.
        if self.readback is not None:
            # both physical quantities are needed to form the paired readback code.
            if heater_v is None or heater_i is None:
                raise ValueError("heater readback needs heater_v and heater_i (B, N)")
            self.readback.physics_sample_heater_readback_tick(k, heater_v, heater_i)


    # combine every bank's ready sensor arrays and new-sample flags at tick now.
    def io_release_all_channels(
        self: SensingBank,  # self = bank (mixed units) - installed sensor banks and their clocks - type SensingBank
        now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    ) -> tuple[
        dict,  # return[0] = channels (channel units) - released values keyed by controller channel name - type dict
        dict,  # return[1] = new (1) - per-channel freshness flags - type dict
    ]:
        sensors, new = self.monitor.packing_monitor_channels(self.monitor.io_release_samples(now))
        # merge ready temperature and electrical readbacks with the optical monitor samples.
        for bank in (self.temps, self.readback):
            # only installed sensor banks contribute controller channels.
            if bank is not None:
                bank_sensors, bank_new_flags = bank.io_release_sensor_channels(now)
                sensors.update(bank_sensors)
                new.update(bank_new_flags)
        # reference-tap codes carry their own validity and overrange channels.
        if self.ref_tap is not None:
            bank_sensors, bank_new_flags = self.ref_tap.packing_monitor_channels(self.ref_tap.io_release_samples(now))
            sensors.update(bank_sensors)
            new.update(bank_new_flags)
        return (
            sensors,
            new,
        )
