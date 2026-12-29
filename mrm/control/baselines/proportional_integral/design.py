# Use the nominal device to select PI gains and interpret sensor blocks.
from __future__ import annotations

from mrm.core.device_inputs import helper_design_getter

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

import numba as nb
import numpy as np

from mrm.control.api import ControllerSpec, Observation
from mrm.control.knowledge import FINE_TOKENS

# knowledge token -> config keys a controller may read from ``spec.nominal`` when the token is listed in ``controller_interface.knowledge``.
# The design review names line_grid, ring_to_line, heater_r_nominal and dlambda_dt_nominal - the other tokens are proposed by these controllers (archive/docs/handoff/controllers_a.md).
# The table lives in mrm.control.knowledge (FINE_TOKENS), which also builds the filtered ``spec.nominal`` view from it.
KNOWLEDGE_KEYS: dict[str, tuple[str, ...]] = FINE_TOKENS

_SPEED_OF_LIGHT_M_PER_S = 299792458.0
_LAMBDA_DEFAULT_M = 1310e-9      # O-band grid centre (printed LIGHTMATTER_2026), used only without the line_grid token


# one value of `spec.nominal` (a Config with `si`/`get`, or a mapping of dotted keys in config units).
# Numbers come back in SI, settings as given - None when absent.
def _helper_nominal_value(
    nominal: object,  # nominal = design (mixed units) - knowledge-filtered nominal design from spec.nominal, or None - type object
    key: str,  # key = path (1) - dotted configuration key - type str
    setting: bool = False,  # setting = setting (1) - return the value as given instead of converting a number to SI - type bool
) -> object:  # return = value (SI units or as given) - float in SI for a number, the raw value for a setting, or None when absent - type object
    # without a nominal design every value is unknown.
    if nominal is None:
        return None
    # numbers come from the design's SI getter when it provides one.
    if not setting and callable(helper_design_getter(nominal, si=True)):
        # a setting, or a key this config does not carry, raises in the SI getter.
        try:
            value = helper_design_getter(nominal, si=True)(key, None)
        except Exception:                      # a setting, or a key this config does not carry
            value = None
        # a number found in SI is returned as a float.
        if value is not None:
            return float(value)
    get = helper_design_getter(nominal)
    # a design without a getter has no values.
    if not callable(get):
        return None
    # a lookup failure means the key is absent.
    try:
        value = get(key, None)
    except Exception:
        # an absent key gives None.
        return None
    # a config entry with units stores its number under value.
    if isinstance(value, Mapping) and "value" in value:
        value = value["value"]
    # settings, strings and absent values are returned as given.
    if value is None or setting or isinstance(value, str):
        return value
    # convert a number in config units to SI.
    try:
        from mrm.params.units import helper_to_si
        # the key's declared unit sets the conversion.
        return float(helper_to_si(key, value))
    except Exception:
        # a key without a unit conversion falls back to the plain number.
        try:
            return float(value)
        except (TypeError, ValueError):
            # a non-numeric value is unknown.
            return None


# hold only nominal fields granted by spec.knowledge, never sampled Truth.
# missing tokens leave the corresponding fields as None.
# lightmatter_2026_eight_ring_transmitter grants line_grid and ring_to_line only, so heater, optics, thermal, and junction fields here remain unknown by default.
# lambda_m uses the line-grid mean when available, otherwise the printed LIGHTMATTER_2026 O-band centre, 1310 nm.
# heater fields describe cold-resistance voltage/current/power laws without TCR.
# pm_per_mw is FSR/P_FSR at the grid centre.
# fwhm_pm=lambda/Q_loaded.
# thermal fields give nominal fast/slow poles and fast share.
# bias fields describe junction tuning.
# KNOWLEDGE_KEYS defines each field group's required tokens.
@dataclass(frozen=True)
class NominalModel:
    tokens: tuple = ()
    law: str | None = None
    v_fs_v: float | None = None
    i_fs_a: float | None = None
    p_fs_w: float | None = None
    r_cold_ohm: float | None = None
    dac_bits: int | None = None
    pm_per_mw: float | None = None
    dlambda_dt_pm_per_k: float | None = None
    fwhm_pm: float | None = None
    tau_slow_s: float | None = None
    tau_fast_s: float | None = None
    share_fast: float | None = None
    bias_eff_pm_per_v: float | None = None
    bias_v_bi_v: float | None = None
    bias_exponent: float | None = None
    lambda_m: float = _LAMBDA_DEFAULT_M

    # read the nominal fields granted by spec.knowledge into a model, leaving the others None.
    @classmethod
    def assembly_from_spec(
        cls: type[NominalModel],  # cls = factory (1) - class constructed by this factory - type type[NominalModel]
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> "NominalModel":  # return = design (mixed units) - nominal fields granted by the knowledge tokens - type NominalModel
        tokens = set(spec.knowledge or ())
        nominal_design = spec.nominal
        # lambda = c/mean(line frequency) with the line grid, otherwise the printed 1310 nm centre.
        centre_wavelength_m = _SPEED_OF_LIGHT_M_PER_S / float(np.mean(spec.line_grid_hz)) if spec.line_grid_hz else _LAMBDA_DEFAULT_M
        model_fields: dict = {"tokens": tuple(sorted(tokens & set(KNOWLEDGE_KEYS))), "lambda_m": centre_wavelength_m}

        numeric_value = partial(_helper_nominal_value, nominal_design)
        # heater_law grants the driver mode, full-scale values, cold resistance and DAC bits.
        if "heater_law" in tokens:
            law = _helper_nominal_value(nominal_design, "ring.heater.driver_mode", setting=True)
            # the driver mode is stored as a string when present.
            model_fields.update(law=None if law is None else str(law), v_fs_v=numeric_value("ring.heater.full_scale_v"),
                      i_fs_a=numeric_value("ring.heater.full_scale_a"), p_fs_w=numeric_value("ring.heater.full_scale_w"),
                      r_cold_ohm=numeric_value("ring.heater.r_cold_ohm"))
            bits = numeric_value("ring.heater.dac_bits")
            # DAC bits default to the spec's heater DAC when the design omits them.
            model_fields["dac_bits"] = spec.heater_dac.bits if bits is None else int(bits)
        # heater_r_nominal grants the cold resistance when heater_law has not already supplied it.
        if "heater_r_nominal" in tokens and model_fields.get("r_cold_ohm") is None:
            model_fields["r_cold_ohm"] = numeric_value("ring.heater.r_cold_ohm")
        # heater_efficiency grants pm_per_mw = FSR/P_FSR at the grid centre.
        if "heater_efficiency" in tokens:
            p_fsr_w = numeric_value("ring.heater.p_fsr_mw")
            fsr_hz = numeric_value("ring.optics.fsr_thz")
            if p_fsr_w and fsr_hz:
                # FSR in pm (lambda^2 FSR_hz / c) per mW of heater power that tunes one FSR
                model_fields["pm_per_mw"] = (centre_wavelength_m * centre_wavelength_m * fsr_hz / _SPEED_OF_LIGHT_M_PER_S * 1e12) / (p_fsr_w * 1e3)
        # dlambda_dt_nominal grants the thermal tuning slope.
        if "dlambda_dt_nominal" in tokens:
            tuning_slope = numeric_value("ring.thermal.dlambda_dt_pm_per_k")
            # convert the SI slope in m/K to pm/K when present.
            model_fields["dlambda_dt_pm_per_k"] = None if tuning_slope is None else tuning_slope * 1e12
        # linewidth grants the loaded quality factor.
        if "linewidth" in tokens:
            loaded_q = numeric_value("ring.optics.q_loaded")
            # fwhm_pm = lambda/Q_loaded in pm when Q_loaded is known and nonzero.
            model_fields["fwhm_pm"] = None if not loaded_q else centre_wavelength_m / loaded_q * 1e12
        # thermal_dynamics grants the slow and fast poles and the fast share.
        if "thermal_dynamics" in tokens:
            model_fields.update(tau_slow_s=numeric_value("ring.thermal.tau_slow_s"), tau_fast_s=numeric_value("ring.thermal.tau_fast_s"),
                      share_fast=numeric_value("ring.thermal.share_fast_frac"))
        # bias_efficiency grants the junction tuning fields.
        if "bias_efficiency" in tokens:
            bias_efficiency = numeric_value("ring.junction.eff_at_0v_pm_per_v")
            fill_fraction = numeric_value("ring.junction.fill_fraction")
            # efficiency in pm/V times the fill fraction, or times one when the fill fraction is unknown.
            model_fields.update(
                bias_eff_pm_per_v=(None if bias_efficiency is None
                                   else bias_efficiency * 1e12 * (1.0 if fill_fraction is None else fill_fraction)),
                      bias_v_bi_v=numeric_value("ring.junction.v_bi_v"), bias_exponent=numeric_value("ring.junction.depletion_exponent"))
        return cls(**model_fields)

    # nominal dP/dcode (W per code) at `code` - None without the `heater_law` token.
    def physics_power_per_code_w(
        self: NominalModel,  # self = design (mixed units) - nominal device quantities the controller is allowed to use - type NominalModel
        code: float | np.ndarray,  # code = c (codes) - heater code or codes - type float or float64 ndarray of any shape
    ) -> np.ndarray | None:  # return = dP/dc (W per code) - nominal heater power slope at each code, or None without the heater law - type float64 ndarray of the shape of code, or None
        # without the heater law or the DAC bits the slope is unknown.
        if self.law is None or self.dac_bits is None:
            return None
        # full = 2^bits - 1, the largest DAC code.
        full = float((1 << int(self.dac_bits)) - 1)
        # c is the heater code as a float array.
        c = np.asarray(code, dtype=float)
        # voltage drive with a known full-scale voltage and cold resistance.
        if self.law == "voltage" and self.v_fs_v and self.r_cold_ohm:
            # P = V_fs^2 (c/full)^2 / R_cold, so dP/dc = 2 V_fs^2 c / (full^2 R_cold).
            return 2.0 * self.v_fs_v ** 2 * c / (full * full * self.r_cold_ohm)
        # current drive with a known full-scale current and cold resistance.
        if self.law == "current" and self.i_fs_a and self.r_cold_ohm:
            # P = I_fs^2 (c/full)^2 R_cold, so dP/dc = 2 I_fs^2 c R_cold / full^2.
            return 2.0 * self.i_fs_a ** 2 * c * self.r_cold_ohm / (full * full)
        # power drive with a known full-scale power.
        if self.law == "power" and self.p_fs_w:
            # P = P_fs c/full, so dP/dc = P_fs/full at every code.
            return np.full_like(c, self.p_fs_w / full)
        return None

    # Open-loop heater tuning (pm per code - no self-heating relief, no TCR).
    # None unless both `heater_law` and `heater_efficiency` are known.
    def physics_tuning_pm_per_code(
        self: NominalModel,  # self = design (mixed units) - nominal device quantities the controller is allowed to use - type NominalModel
        code: float | np.ndarray,  # code = c (codes) - heater code or codes - type float or float64 ndarray of any shape
    ) -> np.ndarray | None:  # return = tuning (pm per code) - open-loop heater tuning at each code, or None without both tokens - type float64 ndarray of the shape of code, or None
        # d is dP/dcode in W per code.
        d = self.physics_power_per_code_w(code)
        # without the power slope or the heater efficiency the tuning is unknown.
        if d is None or self.pm_per_mw is None:
            return None
        # tuning = dP/dcode in mW per code times pm_per_mw.
        return d * 1e3 * self.pm_per_mw


# gain-schedule laws - none (sigma = 1), quadratic (P ~ code^2 - voltage or current drive), linear (P ~ code - power drive)
LAW_NONE, LAW_QUADRATIC, LAW_LINEAR = 0, 1, 2


# the gain-schedule law (LAW_*) for the `schedule` parameter.
# 'auto' takes the nominal driver law when the `heater_law` token is given (voltage/current -> quadratic, power -> linear).
# Without the token it assumes a quadratic law (voltage or current drive - the designer's assumption - the design review lists both as hypotheses).
# the other values are 'quadratic' | 'linear' | 'none'.
def helper_schedule_law_code(
    schedule: str,  # schedule = schedule (1) - auto, quadratic, linear or none - type str
    nominal: NominalModel,  # nominal = design (mixed units) - nominal model whose law decides auto - type NominalModel
) -> int:  # return = law (1) - LAW_NONE, LAW_QUADRATIC or LAW_LINEAR - type int
    # auto follows the nominal law - power is linear, otherwise quadratic.
    if schedule == "auto":
        return LAW_LINEAR if nominal.law == "power" else LAW_QUADRATIC
    # an explicit schedule name maps directly to its law.
    try:
        return {"quadratic": LAW_QUADRATIC, "linear": LAW_LINEAR, "none": LAW_NONE}[schedule]
    except KeyError:
        # refuse an unknown schedule name.
        raise ValueError(f"schedule must be auto | quadratic | linear | none, got {schedule!r}") from None


# return clipped dP/dcode(code_ref)/dP/dcode(code).
# quadratic voltage/current laws give code_ref/code, with code floored at one.
# other laws give one.
# this compensates driver slope changes, about 1.9 times over the LIGHTMATTER_2026 voltage-drive range.
@nb.njit(cache=True)
def helper_gain_schedule(
    law: int,  # law = law (1) - LAW_NONE, LAW_QUADRATIC or LAW_LINEAR - type int
    code: float,  # code = u (codes) - current heater code - type float
    code_ref: float,  # code_ref = u_ref (codes) - heater code at which the gain was designed - type float
    sig_min: float,  # sig_min = sigma_min (1) - lower clip of the schedule - type float
    sig_max: float,  # sig_max = sigma_max (1) - upper clip of the schedule - type float
) -> float:  # return = sigma (1) - gain multiplier dP/dcode(code_ref)/dP/dcode(code), clipped - type float
    # only the quadratic law changes slope with code, so other laws give one.
    if law != LAW_QUADRATIC:
        return 1.0
    # floor the code at one.
    c = code if code > 1.0 else 1.0
    # sigma = code_ref/code for the quadratic law.
    s = code_ref / c
    # clip to sig_min.
    if s < sig_min:
        s = sig_min
    # clip to sig_max.
    if s > sig_max:
        s = sig_max
    return s


# Mean monitor code of the samples released since the last step, (B, N) float64, and the has-new-data mask.
# Rings without a sample keep `y_prev`.
# Integer codes sum exactly in float64, so this equals a sequential loop bit for bit (the compiled controllers' arithmetic).
# axes - B = worlds, N = rings.
def helper_monitor_block_mean(
    obs: Observation,  # obs = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    y_prev: np.ndarray,  # y_prev = y_prev (ADC codes) - previous block means kept by rings without a sample - type float64 ndarray, shape (B, N)
) -> tuple[
    np.ndarray,  # return[0] = y (ADC codes) - block mean, or y_prev without a new sample - type float64 ndarray, shape (B, N)
    np.ndarray,  # return[1] = has_new (1) - rings with at least one released sample - type bool ndarray, shape (B, N)
]:
    samples = np.asarray(obs.sensors["tx.monitor.samples"], dtype=np.float64)
    count = np.asarray(obs.sensors["tx.monitor.count"]).astype(np.int64)
    # sum the first count samples of each ring's buffer.
    mask = np.arange(samples.shape[-1])[None, None, :] < count[..., None]
    sample_sum = np.where(mask, samples, 0.0).sum(axis=-1)
    has_new = count > 0
    return (
        np.where(has_new, sample_sum / np.maximum(count, 1), y_prev),
        has_new,
    )


# (y, ok) - block mean (held without new data) and the update mask = new data & monitor_valid & active ring.
# axes - B = worlds, N = rings.
def helper_block_inputs(
    obs: Observation,  # obs = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    y_prev: np.ndarray,  # y_prev = y_prev (ADC codes) - previous block means kept by rings without a sample - type float64 ndarray, shape (B, N)
) -> tuple[
    np.ndarray,  # return[0] = y (ADC codes) - block mean, held without new data - type float64 ndarray, shape (B, N)
    np.ndarray,  # return[1] = ok (1) - new data, monitor_valid where published and an active ring - type bool ndarray, shape (B, N)
]:
    y, has = helper_monitor_block_mean(obs, y_prev)
    ok = has.copy()
    # a published monitor-validity flag further restricts the update.
    if "monitor_valid" in obs.sensors:
        ok &= np.asarray(obs.sensors["monitor_valid"], dtype=bool)
    # an active-ring mask in the observation restricts the update to active rings.
    if obs.active is not None:
        ok &= np.asarray(obs.active, dtype=bool)[None, :]
    return (
        y,
        ok,
    )


# Broadcast a scalar, a per-ring list (N,) or a (B, N) array to `shape` = (B, N) - None stays None.
# axes - B = worlds, N = rings.
def helper_broadcast_per_ring(
    value: object,  # value = table (setting units) - None, a scalar, N values or a (B, N) array, as the Params field holds it - type object
    shape: tuple[int, int],  # shape = (B, N) (1) - world and ring counts - type tuple[int, int]
    name: str,  # name = field (1) - Params field name used in the error message - type str
    dtype: type = float,  # dtype = dtype (1) - element type of the result - type type
) -> np.ndarray | None:  # return = table (setting units) - writable copy broadcast to (B, N), or None when value is None - type ndarray of dtype, shape (B, N), or None
    # None stays None.
    if value is None:
        return None
    a = np.asarray(value, dtype=dtype)
    # a per-ring list (N,) applies to every world.
    if a.ndim == 1 and a.size == shape[1]:
        a = a[None, :]
    # broadcast to (B, N) and copy so each world and ring is writable.
    try:
        return np.broadcast_to(a, shape).astype(dtype).copy()
    except ValueError:
        # any other shape cannot broadcast to (B, N).
        raise ValueError(f"{name}: expected a scalar, N = {shape[1]} values or a (B, N) = {shape} array, got shape "
                         f"{a.shape}") from None


# a `pcls` dataclass from a mapping (or an instance) plus keyword overrides.
# Unknown keys raise TypeError - BaseController's rule, for the compiled controllers that do not derive from it.
def assembly_controller_params(
    pcls: type,  # pcls = settings_class (1) - dataclass of the controller settings - type type
    params: Mapping[str, Any] | Any | None,  # params = params (mixed units) - setting values or a pcls instance, or None for defaults - type mapping, pcls instance or None
    overrides: dict,  # overrides = overrides (mixed units) - individual fields that replace those in params - type dict
    name: str,  # name = name (1) - controller name that prefixes the error message - type str
) -> Any:  # return = settings (mixed units) - pcls instance with the overrides applied - type pcls instance
    import dataclasses
    # an existing settings instance takes only the overrides.
    if params is not None and isinstance(params, pcls):
        return dataclasses.replace(params, **overrides) if overrides else params
    values = dict(params or {})
    values.update(overrides)
    # names outside the dataclass fields are unknown settings.
    names = {f.name for f in dataclasses.fields(pcls)}
    unknown = set(values) - names
    # unknown setting names are refused, as in BaseController.
    if unknown:
        raise TypeError(f"{name}: unknown controller.params {sorted(unknown)}; allowed: {sorted(names)}")
    return pcls(**values)


# return (k_c, T/T_i) for velocity PI, with k_c=2*pi*crossover_hz*T_i.
# T_i is ti_s, otherwise granted nominal tau_slow, otherwise 13 us.
# T is controller period.
# the nominal loop approximation is k_c/(T_i*s)*exp(-s*delay), giving the chosen crossover.
# lightmatter_2026_eight_ring_transmitter's total sensing/controller/actuation delay is about 12 us, motivating the 2.5 kHz default.
def assembly_pi_gains(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    nominal: NominalModel,  # nominal = design (mixed units) - nominal model whose tau_slow_s is the fallback integral time - type NominalModel
    crossover_hz: float,  # crossover_hz = f_c (Hz) - designed loop crossover - type float
    ti_s: float | None,  # ti_s = T_i (s) - PI integral time, or None to use the nominal tau_slow or 13 us - type float or None
) -> tuple[
    float,  # return[0] = k_c (1) - PI gain 2*pi*crossover_hz*T_i - type float
    float,  # return[1] = t_ratio (1) - controller period over integral time, T/T_i - type float
]:
    # T_i is ti_s, otherwise the nominal tau_slow, otherwise 13 us.
    integral_time_s = float(ti_s) if ti_s is not None else (float(nominal.tau_slow_s) if nominal.tau_slow_s else 13e-6)
    # both the integral time and the crossover must be positive.
    if integral_time_s <= 0 or crossover_hz <= 0:
        raise ValueError("ti_s and crossover_hz must be > 0")
    # k_c = 2*pi*crossover_hz*T_i and T/T_i.
    return (
        2.0 * math.pi * float(crossover_hz) * integral_time_s,
        spec.helper_period_s / integral_time_s,
    )


ST_HOLD = 0          # start delay (start_delay_s > 0, any start mode) - hold the hand-off code, then the start state
ST_MAP = 1           # lower the heater, record (code, y), measure the peak and the slope
ST_RETURN = 2        # the fold was crossed during MAP - ramp up until red of the peak again
ST_LOCK = 3          # the PI on the heater code
ST_RECAPTURE = 4     # a fall-off in LOCK - ramp up until red of the peak again
ST_FAULT = 5         # gave up - hold the heater code (CAPTURE - back to the start code - RETURN - the MAP peak code - RECAPTURE - the code at the fall - MAP, DECLIP - where the sweep stopped)
ST_CAPTURE = 6       # cold start - ramp up until a resonance has been passed, then MAP
ST_DECLIP = 7        # the monitor clipped from the hand-off on - ramp red until it reads below f x full scale
STATE_NAMES = {ST_HOLD: "hold", ST_MAP: "map", ST_RETURN: "return", ST_LOCK: "lock", ST_RECAPTURE: "recapture",
               ST_FAULT: "fault", ST_CAPTURE: "capture", ST_DECLIP: "declip"}
_START = {"map": ST_MAP, "lock": ST_LOCK, "capture": ST_CAPTURE}
