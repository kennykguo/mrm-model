# Construct temperature sensors with their own bias, gain and sampling clock.
from __future__ import annotations

from numpy.typing import ArrayLike
from numpy.typing import NDArray
from mrm.params.realize import PlantParams
from mrm.params.realize import TempSensorParams
from dataclasses import dataclass
from mrm.core.timing import helper_delay_queue_capacity
import math
import numpy as np
from mrm.core.timing import validation_rate_period_ticks
from mrm.core.timing import validation_duration_ticks
from mrm.plant.sensors.constants import (
    AFE_INTEGRATE_DUMP, N_FLICKER_COEF, TEMP_SENSOR_TYPES, _TEMP_GAIN_REF_K,
)
from mrm.plant.sensors.flicker_spectrum import (
    physics_front_end_flicker_coefficients,
)
from mrm.plant.sensors.settings import (
    assembly_sensor_stream_keys, helper_adc_storage_type, packing_world_parameter_array,
)
from mrm.plant.sensors.temperature_step import (
    NTP, _TP_GAIN_ERR, _TP_GAIN_REF_K, _TP_NOISE, _TP_OFFSET, _TP_RESOLUTION, _TP_SELF_HEAT, _TP_ZERO_K,
    io_release_temperature_samples, physics_temperature_sensor_tick,
)


# temperature sensors
# Realized temperature sensors (`temp_sensors`) for B worlds and S sensors, SI (K, s).
@dataclass
class TempSensorsHw:

    B: int
    S: int
    dt_s: float                # plant tick, s
    names: tuple               # the S sensor names (channel temp.<name>)
    types: np.ndarray          # (S,) int64 TEMP_SENSOR_TYPES (recorded - the model is the same for every type)
    period_ticks: np.ndarray   # (S,) int64 sample period, ticks
    latency_ticks: np.ndarray  # (B, S) int64 conversion latency, ticks
    code_max: np.ndarray       # (S,) int64 largest code, 2^adc_bits - 1
    tp: np.ndarray             # (B, S, NTP) packed per-sensor parameters (_TP_*)
    fl_coef: np.ndarray        # (B, S, J, N_FLICKER_COEF) flicker coefficients (columns _FL_*)

    # build the on-die temperature sensors of B worlds from their settings (plant tick dt_s, s).
    # sensors contains one mapping per sensor, with scalars or (B,) arrays.
    # name identifies the sensor, and type selects diode, rtd, or thermistor.
    # sample_rate_hz must give whole ticks, and latency_s sets delivery delay.
    # noise_rms_k sets per-sample white noise, and flicker_corner_hz sets flicker bandwidth.
    # resolution_k is the code LSB, and offset_k and gain_error_frac are per-device draws.
    # self_heating_k sets the sensor's temperature rise.
    # adc_bits defaults to an assumed 12 bits.
    # code_zero_k defaults to an assumed 233.15 K, and gain_ref_k defaults to 298.15 K.
    # these defaults come from mrm.core.channels.TempSensorHw.
    @classmethod
    def assembly_temperature_hardware(
        cls: type[TempSensorsHw],  # cls = record (1) - sensor hardware record type - type type[TempSensorsHw]
        B: int,  # B = B (1) - number of independent simulated devices - type int scalar
        dt_s: float,  # dt_s = dt (s) - plant tick duration - type float scalar
        sensors: list[dict],  # sensors = sites (mixed units) - temperature sensor configurations in physical channel order - type list[dict]
    ) -> (
        TempSensorsHw  # return = hardware (mixed units) - configured sensor transfer, timing and noise model - type TempSensorsHw
    ):
        dt = float(dt_s)
        S = len(sensors)
        names, types, per, cmax = [], [], [], []
        lat = np.zeros((B, S), np.int64)
        tp = np.zeros((B, S, NTP))
        # each sensor can need a different number of flicker poles in each device.
        coefs = [[None] * S for _ in range(B)]
        # resolve each physical sensor's sample period, transfer and noise parameters.
        for i, s in enumerate(sensors):
            names.append(str(s.get("name", f"t{i}")))
            types.append(TEMP_SENSOR_TYPES[str(s.get("type", "diode"))])
            p = validation_rate_period_ticks(float(s.get("sample_rate_hz", 1e3)), dt, f"temp_sensors[{i}].sample_rate_hz")
            per.append(p)
            bits = int(s.get("adc_bits", 12))
            # a b-bit sensor has a highest unsigned code of two to the power b minus one.
            cmax.append((1 << bits) - 1)
            # convert device latencies to release ticks on the common simulation clock.
            lat_s = packing_world_parameter_array(s.get("latency_s", 1e-3), B, "latency_s")
            lat[:, i] = [validation_duration_ticks(float(x), dt, f"temp_sensors[{i}].latency_s") for x in lat_s]
            noise = packing_world_parameter_array(s.get("noise_rms_k", 0.0), B, "noise_rms_k")
            res = packing_world_parameter_array(s.get("resolution_k", 0.0625), B, "resolution_k")
            # temperature quantization requires a positive kelvin-per-code resolution.
            if np.any(res <= 0):
                raise ValueError(f"temp_sensors[{i}].resolution_k must be > 0")
            tp[:, i, _TP_NOISE] = noise
            # store the resolution alongside the offset, gain, self-heating and thermal references.
            tp[:, i, _TP_RESOLUTION] = res
            tp[:, i, _TP_OFFSET] = packing_world_parameter_array(s.get("offset_k", 0.0), B, "offset_k")
            tp[:, i, _TP_GAIN_ERR] = packing_world_parameter_array(s.get("gain_error_frac", 0.0), B, "gain_error_frac")
            tp[:, i, _TP_SELF_HEAT] = packing_world_parameter_array(s.get("self_heating_k", 0.0), B, "self_heating_k")
            tp[:, i, _TP_ZERO_K] = packing_world_parameter_array(s.get("code_zero_k", 233.15), B, "code_zero_k")
            tp[:, i, _TP_GAIN_REF_K] = packing_world_parameter_array(s.get("gain_ref_k", _TEMP_GAIN_REF_K), B, "gain_ref_k")
            # each sensor's white noise and flicker corner set its low-frequency spectrum.
            fcn = packing_world_parameter_array(s.get("flicker_corner_hz", 0.0), B, "flicker_corner_hz")
            # the sensor's whole sample period is its temperature averaging window.
            t_s = p * dt
            for b in range(B):
                # white PSD equivalent to sigma^2 per boxcar sample of length T_s - S = 2 sigma^2 T_s
                coefs[b][i] = physics_front_end_flicker_coefficients(2.0 * noise[b] ** 2 * t_s, float(fcn[b]),
                                                   afe_type=AFE_INTEGRATE_DUMP, period_s=t_s, window_s=t_s)
        jmax = max((c.shape[0] for row in coefs for c in row), default=0)
        fl = np.zeros((B, S, jmax, N_FLICKER_COEF))
        # pack all devices into dense storage sized for the largest active pole bank.
        for b in range(B):
            # pad each sensor's unused pole rows with zeros.
            for i in range(S):
                fl[b, i, :coefs[b][i].shape[0]] = coefs[b][i]
        return cls(B=int(B), S=S, dt_s=dt, names=tuple(names), types=np.array(types, np.int64),
                   period_ticks=np.array(per, np.int64), latency_ticks=lat, code_max=np.array(cmax, np.int64),
                   tp=tp, fl_coef=fl)


    # from `PlantParams.temp_sensors` (TempSensorParams) and pp.timing.dt_s.
    # each sensor's adc_bits and code_zero_k come from TempSensorParams (temp_sensors[].adc_bits, code_zero_c) - a sensor that leaves them out takes the keyword defaults, those of mrm.core.channels.TempSensorHw (12 bits, -40 degC - assumed).
    @classmethod
    def assembly_temperature_hardware_from_plant(
        cls: type[TempSensorsHw],  # cls = record (1) - sensor hardware record type - type type[TempSensorsHw]
        pp: PlantParams,  # pp = device (mixed units) - realized plant hardware and timing - type PlantParams
        *,
        adc_bits: int = 12,  # adc_bits = b (bits) - converter code width - type int scalar
        code_zero_k: float = 233.15,  # code_zero_k = T_zero (K) - temperature represented by code zero - type float scalar
    ) -> (
        TempSensorsHw  # return = hardware (mixed units) - configured sensor transfer, timing and noise model - type TempSensorsHw
    ):
        ts = pp.temp_sensors
        dt = float(pp.timing.dt_s)
        B = int(pp.batch)
        inv = {v: k for k, v in TEMP_SENSOR_TYPES.items()}
        sensors = []
        # resolve only the physical sensor channels enabled by the device configuration.
        for i, name in enumerate(ts.names):
            # a period below one tick identifies a disabled channel.
            if int(ts.sample_period_ticks[i]) < 1:
                raise ValueError(f"temp_sensors[{i}] ({name}): sample_rate_hz is missing or gives a period below one "
                                 "tick")
            # convert stored hardware parameters back to the builder's named physical quantities.
            sensors.append(dict(
                name=name, type=inv[int(ts.type[i])], sample_rate_hz=1.0 / (int(ts.sample_period_ticks[i]) * dt),
                latency_s=np.asarray(ts.latency_ticks)[:, i] * dt, noise_rms_k=np.asarray(ts.noise_rms_k)[:, i],
                flicker_corner_hz=np.nan_to_num(np.asarray(ts.flicker_corner_hz)[:, i]),
                resolution_k=np.asarray(ts.resolution_k)[:, i], offset_k=np.asarray(ts.offset_k)[:, i],
                gain_error_frac=np.asarray(ts.gain_error_frac)[:, i],
                self_heating_k=np.asarray(ts.self_heating_k)[:, i], adc_bits=helper_sensor_adc_width(ts, i, adc_bits),
                code_zero_k=helper_sensor_zero_temperature(ts, i, code_zero_k)))
        # build timing and transfer columns from the selected sensor definitions.
        return cls.assembly_temperature_hardware(B, dt, sensors)


# temp_sensors[i].adc_bits from TempSensorParams (0 or absent -> default).
def helper_sensor_adc_width(
    ts: TempSensorParams,  # ts = sensors (mixed units) - realized configuration for temperature sensors - type TempSensorParams
    i: int,  # i = s (1) - temperature sensor index - type int scalar
    default: int,  # default = b_default (bits) - fallback converter width - type int scalar
) -> (
    int  # return = b (bits) - effective sensor ADC width - type int scalar
):
    a = getattr(ts, "adc_bits", None)
    # an older parameter record can omit the sensor's ADC resolution.
    v = int(np.asarray(a)[i]) if a is not None and np.asarray(a).size > i else 0
    # a positive bit count overrides the caller's fallback resolution.
    return v if v > 0 else int(default)


# temp_sensors[i].code_zero_c (as K) from TempSensorParams (nan or absent -> default).
def helper_sensor_zero_temperature(
    ts: TempSensorParams,  # ts = sensors (mixed units) - realized configuration for temperature sensors - type TempSensorParams
    i: int,  # i = s (1) - temperature sensor index - type int scalar
    default: float,  # default = T_default (K) - fallback temperature mapped to code zero - type float scalar
) -> (
    float  # return = T_zero (K) - temperature represented by code zero - type float scalar
):
    a = getattr(ts, "code_zero_k", None)
    # an older parameter record can omit the temperature mapped to code zero.
    v = float(np.asarray(a)[i]) if a is not None and np.asarray(a).size > i else math.nan
    # a finite configured temperature takes precedence over the fallback.
    return v if math.isfinite(v) else float(default)


# State of the temperature sensors (channels `temp.<name>`, held, with new-sample flags).
class TempSensorBank:

    # allocate per-sensor averaging, noise and delayed-conversion state.
    # axes - B = simulated worlds.
    def __init__(
        self: TempSensorBank,  # self = bank (mixed units) - temperature sampling and release history - type TempSensorBank
        hw: TempSensorsHw,  # hw = hardware (mixed units) - sensor calibration, channel layout and timings - type TempSensorsHw
        noise_seeds: ArrayLike,  # noise_seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,)
        pop_period_ticks: int = 1,  # pop_period_ticks = d_pop (ticks) - interval between controller reads - type int scalar
    ) -> (
        None  # return = None - initialize the installed hardware and its sampling state - type None
    ):
        self.hw = hw
        B, S = hw.B, hw.S
        cap = max([helper_delay_queue_capacity(int(hw.latency_ticks[:, i].max()), int(hw.period_ticks[i]),
                                 max(int(pop_period_ticks), 1)) for i in range(S)] or [1])
        J = hw.fl_coef.shape[2]
        self.fv = np.zeros((B, S, cap), np.int64)
        self.fr = np.zeros((B, S, cap), np.int64)
        # each queue tracks its read position and pending count.
        self.fm = np.zeros((B, S, 2), np.int64)
        self.st = np.zeros((B, S, 2))
        self.fx = np.zeros((B, S, J))
        self.fc = np.zeros((B, S, J))
        self.primed = np.zeros((B, S), np.int64)
        self.latest = np.zeros((B, S), np.int64)
        # hold a freshness flag for each temperature code between controller reads.
        self.new = np.zeros((B, S), np.bool_)
        self.out_sampled = np.zeros((B, S), np.int8)
        self.assembly_reset_sensor_state(noise_seeds)


    # Clear the state and FIFOs - optionally re-key the noise (device offsets and gains are kept).
    # axes - B = simulated worlds.
    def assembly_reset_sensor_state(
        self: TempSensorBank,  # self = bank (mixed units) - temperature sampling and release history - type TempSensorBank
        noise_seeds: ArrayLike | None = None,  # noise_seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,) or None
    ) -> (
        None  # return = None - clear sampled history and optionally replace noise streams - type None
    ):
        # change noise trajectories only when replacement seeds are requested.
        if noise_seeds is not None:
            self.key = assembly_sensor_stream_keys(noise_seeds, self.hw.B, "adc_temp")
        self.st[:] = 0.0
        self.fx[:] = 0.0
        self.fc[:] = 0.0
        self.primed[:] = 0
        self.fm[:] = 0
        # discard old released codes and flags when restarting the sensor trajectory.
        self.latest[:] = 0
        self.new[:] = False
        self.out_sampled[:] = 0


    # Integrate interval [k, k+1) - t_site_k (B, S) in K.
    # returns out_sampled (B, S) int8.
    # axes - B = simulated worlds, S = temperature sensors.
    def physics_sample_temperature_tick(
        self: TempSensorBank,  # self = bank (mixed units) - temperature sampling and release history - type TempSensorBank
        k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
        t_site_k: ArrayLike,  # t_site_k = T_site (K) - physical temperature at each installed sensor site - type array-like, broadcast to (B,S)
    ) -> (
        NDArray[np.int8]  # return = sampled (1) - conversion status by channel for this tick - type int8 ndarray, shape (B,S)
    ):
        hw = self.hw
        # t is the matrix of site temperatures in kelvin, with one row per world.
        t = np.ascontiguousarray(np.broadcast_to(np.asarray(t_site_k, dtype=np.float64), (hw.B, hw.S)))
        physics_temperature_sensor_tick(np.int64(k), t, hw.tp, hw.period_ticks, hw.latency_ticks, hw.code_max, hw.fl_coef, self.key,
                  self.st, self.fx, self.fc, self.primed, self.fv, self.fr, self.fm, self.out_sampled)
        return self.out_sampled


    # ({'temp.<name>': (B, 1) codes}, {'temp.<name>': (B, 1) new flags}) at tick `now`.
    def io_release_sensor_channels(
        self: TempSensorBank,  # self = bank (mixed units) - temperature sampling and release history - type TempSensorBank
        now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    ) -> tuple[
        dict,  # return[0] = channels (channel units) - released values keyed by controller channel name - type dict
        dict,  # return[1] = new (1) - per-channel freshness flags - type dict
    ]:
        io_release_temperature_samples(np.int64(now), self.fv, self.fr, self.fm, self.latest, self.new)
        sensors, new = {}, {}
        # export one named controller channel for each physical temperature sensor.
        for i, name in enumerate(self.hw.names):
            bits = int(self.hw.code_max[i]).bit_length()
            # preserve the singleton channel axis and choose signed storage wide enough for its ADC.
            sensors[f"temp.{name}"] = self.latest[:, i:i + 1].astype(helper_adc_storage_type(bits))
            new[f"temp.{name}"] = self.new[:, i:i + 1].copy()
        return (
            sensors,
            new,
        )
