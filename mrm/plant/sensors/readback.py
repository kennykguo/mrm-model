# Construct the heater voltage and current readback hardware and buffers.
from __future__ import annotations

from numpy.typing import ArrayLike
from numpy.typing import NDArray
from mrm.params.realize import PlantParams
from dataclasses import dataclass
from mrm.core.timing import helper_delay_queue_capacity
import numpy as np
from mrm.core.timing import validation_rate_period_ticks
from mrm.core.timing import validation_duration_ticks
from mrm.plant.sensors.conversion import (
    helper_per_world_readback_setting, helper_scalar_readback_setting,
)
from mrm.plant.sensors.readback_step import (
    io_release_heater_readbacks, physics_heater_readback_tick,
)
from mrm.plant.sensors.settings import (
    assembly_sensor_stream_keys, helper_adc_storage_type, packing_ring_parameter_array,
    packing_world_parameter_array,
)


# heater readback
# Heater V/I readback converter (ring.heater.readback), realized.
@dataclass
class ReadbackHw:

    B: int
    N: int
    dt_s: float                 # plant tick, s
    adc_bits: int               # readback ADC resolution, bits (1..31)
    code_max: int               # 2^adc_bits - 1
    period_ticks: int           # sample period, ticks
    latency_ticks: np.ndarray   # (B,) int64 conversion latency, ticks
    lsb_v: np.ndarray           # (B,) V per code
    lsb_i: np.ndarray           # (B,) A per code
    noise_codes: np.ndarray     # (B,) rms codes
    average: int                # 0 - track-and-hold of the last tick, 1 - boxcar mean over the period

    # build the heater voltage and current readback of B worlds and N rings (plant tick dt_s, s).
    # the defaults are the assumed fallbacks of mrm.core.channels.ChannelHardware (12 bits, 2.0 V, 32 mA, 10 kHz, 100 us).
    # noise_rms_codes has no schema key (assumed 0).
    # average=False - track-and-hold of the last tick.
    # adc_bits must be 1..31 - the V and I codes share one int64 FIFO word (v | i << 32).
    # axes - B = simulated worlds.
    @classmethod
    def assembly_readback_hardware(
        cls: type[ReadbackHw],  # cls = record (1) - sensor hardware record type - type type[ReadbackHw]
        B: int,  # B = B (1) - number of independent simulated devices - type int scalar
        N: int,  # N = N (1) - rings per device - type int scalar
        dt_s: float,  # dt_s = dt (s) - plant tick duration - type float scalar
        *,
        adc_bits: int = 12,  # adc_bits = b (bits) - converter code width - type int scalar
        v_full_scale_v: ArrayLike = 2.0,  # v_full_scale_v = V_FS (V) - maximum measurable heater voltage - type array-like, broadcast to (B,)
        i_full_scale_a: ArrayLike = 0.032,  # i_full_scale_a = I_FS (A) - maximum measurable heater current - type array-like, broadcast to (B,)
        rate_hz: float = 10e3,  # rate_hz = f_s (Hz) - conversion sample rate - type float scalar
        latency_s: ArrayLike = 1e-4,  # latency_s = d (s) - delay from sampling to digital release - type array-like, broadcast to (B,)
        noise_rms_codes: ArrayLike = 0.0,  # noise_rms_codes = sigma_c (codes) - RMS readback noise per conversion - type array-like, broadcast to (B,)
        average: bool = False,  # average = mean_enabled (1) - average electrical values across the sample interval - type bool scalar
    ) -> (
        ReadbackHw  # return = hardware (mixed units) - configured sensor transfer, timing and noise model - type ReadbackHw
    ):
        dt = float(dt_s)
        bits = int(adc_bits)
        # two unsigned readbacks share one packed word and each readback supports up to 31 bits.
        if not 1 <= bits <= 31:
            raise ValueError(f"ring.heater.readback.adc_bits = {bits}: the readback model supports 1..31 bits")
        # divide the full-scale voltage and current by the number of code intervals.
        code_max = (1 << bits) - 1
        per = validation_rate_period_ticks(rate_hz, dt, "ring.heater.readback.rate_hz")
        lat = packing_world_parameter_array(latency_s, B, "latency_s")
        # keep each world's transport delay as an integer count of plant ticks.
        lat_t = np.array([validation_duration_ticks(float(x), dt, "ring.heater.readback.latency_s") for x in lat], np.int64)
        return cls(B=int(B), N=int(N), dt_s=dt, adc_bits=bits, code_max=code_max, period_ticks=per,
                   latency_ticks=lat_t, lsb_v=packing_world_parameter_array(v_full_scale_v, B, "v_full_scale_v") / code_max,
                   lsb_i=packing_world_parameter_array(i_full_scale_a, B, "i_full_scale_a") / code_max,
                   noise_codes=packing_world_parameter_array(noise_rms_codes, B, "noise_rms_codes"), average=int(bool(average)))


    # use pp.timing.readback_period_ticks and readback_latency_ticks after latency scaling.
    # full scales come from ring.heater.readback.v_full_scale_v and i_full_scale_a.
    # missing keys use ChannelHardware assumptions of 2.0 V, 32 mA, and 10 kHz.
    # adc_bits, noise_rms_codes and average default to HeaterParams.readback_adc_bits / readback_noise_rms_codes / readback_average (ring.heater.readback.adc_bits, noise_rms_codes, average - 12 bits assumed when absent) - keyword arguments override them.
    # raises if ring.heater.readback.present is False.
    # axes - B = simulated worlds.
    @classmethod
    def assembly_readback_from_plant(
        cls: type[ReadbackHw],  # cls = record (1) - sensor hardware record type - type type[ReadbackHw]
        pp: PlantParams,  # pp = device (mixed units) - realized plant hardware and timing - type PlantParams
        *,
        adc_bits: int | None = None,  # adc_bits = b (bits) - converter code width - type int scalar or None
        noise_rms_codes: ArrayLike | None = None,  # noise_rms_codes = sigma_c (codes) - RMS readback noise per conversion - type array-like, broadcast to (B,) or None
        average: bool | None = None,  # average = mean_enabled (1) - average electrical values across the sample interval - type bool scalar or None
    ) -> (
        ReadbackHw  # return = hardware (mixed units) - configured sensor transfer, timing and noise model - type ReadbackHw
    ):
        # an absent readback circuit cannot produce heater voltage or current samples.
        if not bool(getattr(pp.heater, "readback_present", False)):
            raise ValueError("ring.heater.readback.present is False: no heater readback channel")
        dt = float(pp.timing.dt_s)
        vals = getattr(pp, "values", {}) or {}


        per = int(pp.timing.readback_period_ticks)
        rate = 1.0 / (per * dt) if per > 0 else 10e3      # assumed fallback, mrm.core.channels.ChannelHardware
        h = pp.heater
        # use the hardware bit width or the configured default if the caller supplied neither.
        if adc_bits is None:
            adc_bits = int(getattr(h, "readback_adc_bits", 0) or 0) or int(helper_scalar_readback_setting(vals, "ring.heater.readback.adc_bits", 12))
            # 12 - assumed, ChannelHardware
        # use the hardware noise specification when the caller leaves it unspecified.
        if noise_rms_codes is None:
            nz = getattr(h, "readback_noise_rms_codes", None)
            # an omitted noise setting gives deterministic voltage and current conversion.
            noise_rms_codes = 0.0 if nz is None else np.asarray(nz, dtype=float).reshape(-1)
        # choose hardware averaging policy when the caller did not override it.
        if average is None:
            average = bool(getattr(h, "readback_average", False))
        # fallbacks 2.0 V and 32 mA - assumed, mrm.core.channels.ChannelHardware (above the 1.5-1.6 V, ~29 mA drive)
        return cls.assembly_readback_hardware(int(pp.batch), int(pp.n_rings), dt, adc_bits=int(adc_bits),
                         v_full_scale_v=helper_per_world_readback_setting(vals, "ring.heater.readback.v_full_scale_v", 2.0),
                         i_full_scale_a=helper_per_world_readback_setting(vals, "ring.heater.readback.i_full_scale_a", 0.032), rate_hz=rate,
                         latency_s=np.asarray(pp.timing.readback_latency_ticks).reshape(-1) * dt,
                         noise_rms_codes=noise_rms_codes, average=average)


# State of the heater readback channels `heater.readback_v` / `heater.readback_i` (held, with new flags).
class ReadbackBank:

    # allocate separate sampled and held voltage and current channels for each actuator.
    # axes - B = simulated worlds.
    def __init__(
        self: ReadbackBank,  # self = bank (mixed units) - heater readback conversion state - type ReadbackBank
        hw: ReadbackHw,  # hw = hardware (mixed units) - sensor calibration, channel layout and timings - type ReadbackHw
        noise_seeds: ArrayLike,  # noise_seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,)
        pop_period_ticks: int = 1,  # pop_period_ticks = d_pop (ticks) - interval between controller reads - type int scalar
    ) -> (
        None  # return = None - initialize the installed hardware and its sampling state - type None
    ):
        self.hw = hw
        B, N = hw.B, hw.N
        cap = helper_delay_queue_capacity(int(hw.latency_ticks.max()), hw.period_ticks, max(int(pop_period_ticks), 1))
        self.fv = np.zeros((B, N, cap), np.int64)
        self.fr = np.zeros((B, N, cap), np.int64)
        self.fm = np.zeros((B, N, 2), np.int64)
        # keep voltage sum, current sum and count for each averaging window.
        self.st = np.zeros((B, N, 3))
        self.latest_v = np.zeros((B, N), np.int64)
        self.latest_i = np.zeros((B, N), np.int64)
        self.new = np.zeros((B, N), np.bool_)
        self.out_sampled = np.zeros((B, N), np.int8)
        self.assembly_reset_sensor_state(noise_seeds)


    # clear readback accumulators and queued samples, and optionally reset the noise keys.
    # axes - B = simulated worlds.
    def assembly_reset_sensor_state(
        self: ReadbackBank,  # self = bank (mixed units) - heater readback conversion state - type ReadbackBank
        noise_seeds: ArrayLike | None = None,  # noise_seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,) or None
    ) -> (
        None  # return = None - clear sampled history and optionally replace noise streams - type None
    ):
        # reseed the measurement stream only when a new trajectory seed was supplied.
        if noise_seeds is not None:
            self.key = assembly_sensor_stream_keys(noise_seeds, self.hw.B, "adc_readback")
        self.st[:] = 0.0
        self.fm[:] = 0
        self.latest_v[:] = 0
        self.latest_i[:] = 0
        self.new[:] = False
        # clear pending conversion status and held readback state when restarting.
        self.out_sampled[:] = 0


    # Interval [k, k+1) with heater voltage v_v and current i_a (B, N) (HeaterTickOut.v_v / i_a).
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_sample_heater_readback_tick(
        self: ReadbackBank,  # self = bank (mixed units) - heater readback conversion state - type ReadbackBank
        k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
        v_v: ArrayLike,  # v_v = V_H (V) - measured heater voltage - type array-like, broadcast to (B,N)
        i_a: ArrayLike,  # i_a = I_H (A) - measured heater current - type array-like, broadcast to (B,N)
    ) -> (
        NDArray[np.int8]  # return = sampled (1) - conversion status by channel for this tick - type int8 ndarray, shape (B,N)
    ):
        hw = self.hw
        # v is the voltage in volts at each ring's heater.
        v = packing_ring_parameter_array(v_v, hw.B, hw.N, "v_v")
        # i is the current in amperes at each ring's heater.
        i = packing_ring_parameter_array(i_a, hw.B, hw.N, "i_a")
        physics_heater_readback_tick(np.int64(k), v, i, hw.lsb_v, hw.lsb_i, hw.noise_codes, hw.period_ticks, hw.latency_ticks,
                      hw.code_max, hw.average, self.key, self.st, self.fv, self.fr, self.fm, self.out_sampled)
        return self.out_sampled


    # return held heater V/I codes and delivery flags at tick now.
    # returned arrays are copies.
    # each new flag marks delivery since the previous release.
    def io_release_sensor_channels(
        self: ReadbackBank,  # self = bank (mixed units) - heater readback conversion state - type ReadbackBank
        now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    ) -> tuple[
        dict,  # return[0] = channels (channel units) - released values keyed by controller channel name - type dict
        dict,  # return[1] = new (1) - per-channel freshness flags - type dict
    ]:
        io_release_heater_readbacks(np.int64(now), self.fv, self.fr, self.fm, self.latest_v, self.latest_i, self.new)
        dt = helper_adc_storage_type(self.hw.adc_bits)
        return ({"heater.readback_v": self.latest_v.astype(dt), "heater.readback_i": self.latest_i.astype(dt)},
                {"heater.readback_v": self.new.copy(), "heater.readback_i": self.new.copy()})
