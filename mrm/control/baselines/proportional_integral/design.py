# Use the nominal device to select PI gains and interpret sensor blocks.
from __future__ import annotations

from mrm.core.device_inputs import helper_design_getter

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial

import numba as nb
import numpy as np

from mrm.control.api import ControllerSpec, Observation
from mrm.control.knowledge import FINE_TOKENS

# knowledge token -> config keys a controller may read from ``spec.nominal`` when the token is listed in ``controller_interface.knowledge``.
# The design review names line_grid, ring_to_line, heater_r_nominal and dlambda_dt_nominal - the other tokens are proposed by these controllers (archive/docs/handoff/controllers_a.md).
# The table lives in mrm.control.knowledge (FINE_TOKENS), which also builds the filtered ``spec.nominal`` view from it.
KNOWLEDGE_KEYS: dict[str, tuple[str, ...]] = FINE_TOKENS

_SPEED_OF_LIGHT_M_PER_S = 299792458.0
_LAMBDA_DEFAULT_M = 1310e-9      # O-band grid centre (printed G26), used only without the line_grid token


# one value of `spec.nominal` (a Config with `si`/`get`, or a mapping of dotted keys in config units).
# Numbers come back in SI, settings as given - None when absent.
def _helper_nominal_value(
    nominal,
    key: str,
    setting: bool = False,
):
    if nominal is None:
        return None
    if not setting and callable(helper_design_getter(nominal, si=True)):
        try:
            value = helper_design_getter(nominal, si=True)(key, None)
        except Exception:                      # a setting, or a key this config does not carry
            value = None
        if value is not None:
            return float(value)
    get = helper_design_getter(nominal)
    if not callable(get):
        return None
    try:
        value = get(key, None)
    except Exception:
        return None
    if isinstance(value, Mapping) and "value" in value:
        value = value["value"]
    if value is None or setting or isinstance(value, str):
        return value
    try:
        from mrm.params.units import helper_to_si
        return float(helper_to_si(key, value))
    except Exception:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None


# hold only nominal fields granted by spec.knowledge, never sampled Truth.
# missing tokens leave the corresponding fields as None.
# g26 grants line_grid and ring_to_line only, so heater, optics, thermal, and junction fields here remain unknown by default.
# lambda_m uses the line-grid mean when available, otherwise the printed G26 O-band centre, 1310 nm.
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

    @classmethod
    def assembly_from_spec(
        cls: type[NominalModel],  # cls = factory (1) - class constructed by this factory - type type[NominalModel]
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> "NominalModel":
        tokens = set(spec.knowledge or ())
        nominal_design = spec.nominal
        centre_wavelength_m = _SPEED_OF_LIGHT_M_PER_S / float(np.mean(spec.line_grid_hz)) if spec.line_grid_hz else _LAMBDA_DEFAULT_M
        model_fields: dict = {"tokens": tuple(sorted(tokens & set(KNOWLEDGE_KEYS))), "lambda_m": centre_wavelength_m}

        numeric_value = partial(_helper_nominal_value, nominal_design)
        if "heater_law" in tokens:
            law = _helper_nominal_value(nominal_design, "ring.heater.driver_mode", setting=True)
            model_fields.update(law=None if law is None else str(law), v_fs_v=numeric_value("ring.heater.full_scale_v"),
                      i_fs_a=numeric_value("ring.heater.full_scale_a"), p_fs_w=numeric_value("ring.heater.full_scale_w"),
                      r_cold_ohm=numeric_value("ring.heater.r_cold_ohm"))
            bits = numeric_value("ring.heater.dac_bits")
            model_fields["dac_bits"] = spec.heater_dac.bits if bits is None else int(bits)
        if "heater_r_nominal" in tokens and model_fields.get("r_cold_ohm") is None:
            model_fields["r_cold_ohm"] = numeric_value("ring.heater.r_cold_ohm")
        if "heater_efficiency" in tokens:
            p_fsr_w = numeric_value("ring.heater.p_fsr_mw")
            fsr_hz = numeric_value("ring.optics.fsr_thz")
            if p_fsr_w and fsr_hz:
                # FSR in pm (lambda^2 FSR_hz / c) per mW of heater power that tunes one FSR
                model_fields["pm_per_mw"] = (centre_wavelength_m * centre_wavelength_m * fsr_hz / _SPEED_OF_LIGHT_M_PER_S * 1e12) / (p_fsr_w * 1e3)
        if "dlambda_dt_nominal" in tokens:
            tuning_slope = numeric_value("ring.thermal.dlambda_dt_pm_per_k")
            model_fields["dlambda_dt_pm_per_k"] = None if tuning_slope is None else tuning_slope * 1e12
        if "linewidth" in tokens:
            loaded_q = numeric_value("ring.optics.q_loaded")
            model_fields["fwhm_pm"] = None if not loaded_q else centre_wavelength_m / loaded_q * 1e12
        if "thermal_dynamics" in tokens:
            model_fields.update(tau_slow_s=numeric_value("ring.thermal.tau_slow_s"), tau_fast_s=numeric_value("ring.thermal.tau_fast_s"),
                      share_fast=numeric_value("ring.thermal.share_fast_frac"))
        if "bias_efficiency" in tokens:
            bias_efficiency = numeric_value("ring.junction.eff_at_0v_pm_per_v")
            fill_fraction = numeric_value("ring.junction.fill_fraction")
            model_fields.update(
                bias_eff_pm_per_v=(None if bias_efficiency is None
                                   else bias_efficiency * 1e12 * (1.0 if fill_fraction is None else fill_fraction)),
                      bias_v_bi_v=numeric_value("ring.junction.v_bi_v"), bias_exponent=numeric_value("ring.junction.depletion_exponent"))
        return cls(**model_fields)

    # nominal dP/dcode (W per code) at `code` - None without the `heater_law` token.
    def physics_power_per_code_w(
        self: NominalModel,  # self = design (mixed units) - nominal device quantities the controller is allowed to use - type NominalModel
        code,
    ) -> np.ndarray | None:
        if self.law is None or self.dac_bits is None:
            return None
        full = float((1 << int(self.dac_bits)) - 1)
        c = np.asarray(code, dtype=float)
        if self.law == "voltage" and self.v_fs_v and self.r_cold_ohm:
            return 2.0 * self.v_fs_v ** 2 * c / (full * full * self.r_cold_ohm)
        if self.law == "current" and self.i_fs_a and self.r_cold_ohm:
            return 2.0 * self.i_fs_a ** 2 * c * self.r_cold_ohm / (full * full)
        if self.law == "power" and self.p_fs_w:
            return np.full_like(c, self.p_fs_w / full)
        return None

    # Open-loop heater tuning (pm per code - no self-heating relief, no TCR).
    # None unless both `heater_law` and `heater_efficiency` are known.
    def physics_tuning_pm_per_code(
        self: NominalModel,  # self = design (mixed units) - nominal device quantities the controller is allowed to use - type NominalModel
        code,
    ) -> np.ndarray | None:
        d = self.physics_power_per_code_w(code)
        if d is None or self.pm_per_mw is None:
            return None
        return d * 1e3 * self.pm_per_mw


# gain-schedule laws - none (sigma = 1), quadratic (P ~ code^2 - voltage or current drive), linear (P ~ code - power drive)
LAW_NONE, LAW_QUADRATIC, LAW_LINEAR = 0, 1, 2


# the gain-schedule law (LAW_*) for the `schedule` parameter.
# 'auto' takes the nominal driver law when the `heater_law` token is given (voltage/current -> quadratic, power -> linear).
# Without the token it assumes a quadratic law (voltage or current drive - the designer's assumption - the design review lists both as hypotheses).
# the other values are 'quadratic' | 'linear' | 'none'.
def helper_schedule_law_code(
    schedule: str,
    nominal: NominalModel,
) -> int:
    if schedule == "auto":
        return LAW_LINEAR if nominal.law == "power" else LAW_QUADRATIC
    try:
        return {"quadratic": LAW_QUADRATIC, "linear": LAW_LINEAR, "none": LAW_NONE}[schedule]
    except KeyError:
        raise ValueError(f"schedule must be auto | quadratic | linear | none, got {schedule!r}") from None


# return clipped dP/dcode(code_ref)/dP/dcode(code).
# quadratic voltage/current laws give code_ref/code, with code floored at one.
# other laws give one.
# this compensates driver slope changes, about 1.9 times over the G26 voltage-drive range.
@nb.njit(cache=True)
def helper_gain_schedule(
    law,
    code,
    code_ref,
    sig_min,
    sig_max,
):
    if law != LAW_QUADRATIC:
        return 1.0
    c = code if code > 1.0 else 1.0
    s = code_ref / c
    if s < sig_min:
        s = sig_min
    if s > sig_max:
        s = sig_max
    return s


# Mean monitor code of the samples released since the last step, (B, N) float64, and the has-new-data mask.
# Rings without a sample keep `y_prev`.
# Integer codes sum exactly in float64, so this equals a sequential loop bit for bit (the compiled controllers' arithmetic).
def helper_monitor_block_mean(
    obs: Observation,
    y_prev: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
]:
    samples = np.asarray(obs.sensors["tx.monitor.samples"], dtype=np.float64)
    count = np.asarray(obs.sensors["tx.monitor.count"]).astype(np.int64)
    mask = np.arange(samples.shape[-1])[None, None, :] < count[..., None]
    sample_sum = np.where(mask, samples, 0.0).sum(axis=-1)
    has_new = count > 0
    return (
        np.where(has_new, sample_sum / np.maximum(count, 1), y_prev),
        has_new,
    )


# (y, ok) - block mean (held without new data) and the update mask = new data & monitor_valid & active ring.
def helper_block_inputs(
    obs: Observation,
    y_prev: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
]:
    y, has = helper_monitor_block_mean(obs, y_prev)
    ok = has.copy()
    if "monitor_valid" in obs.sensors:
        ok &= np.asarray(obs.sensors["monitor_valid"], dtype=bool)
    if obs.active is not None:
        ok &= np.asarray(obs.active, dtype=bool)[None, :]
    return (
        y,
        ok,
    )


# Broadcast a scalar, a per-ring list (N,) or a (B, N) array to `shape` = (B, N) - None stays None.
def helper_broadcast_per_ring(
    value,
    shape,
    name: str,
    dtype=float,
):
    if value is None:
        return None
    a = np.asarray(value, dtype=dtype)
    if a.ndim == 1 and a.size == shape[1]:
        a = a[None, :]
    try:
        return np.broadcast_to(a, shape).astype(dtype).copy()
    except ValueError:
        raise ValueError(f"{name}: expected a scalar, N = {shape[1]} values or a (B, N) = {shape} array, got shape "
                         f"{a.shape}") from None


# a `pcls` dataclass from a mapping (or an instance) plus keyword overrides.
# Unknown keys raise TypeError - BaseController's rule, for the compiled controllers that do not derive from it.
def assembly_controller_params(
    pcls,
    params,
    overrides,
    name: str,
):
    import dataclasses
    if params is not None and isinstance(params, pcls):
        return dataclasses.replace(params, **overrides) if overrides else params
    values = dict(params or {})
    values.update(overrides)
    names = {f.name for f in dataclasses.fields(pcls)}
    unknown = set(values) - names
    if unknown:
        raise TypeError(f"{name}: unknown controller.params {sorted(unknown)}; allowed: {sorted(names)}")
    return pcls(**values)


# return (k_c, T/T_i) for velocity PI, with k_c=2*pi*crossover_hz*T_i.
# T_i is ti_s, otherwise granted nominal tau_slow, otherwise 13 us.
# T is controller period.
# the nominal loop approximation is k_c/(T_i*s)*exp(-s*delay), giving the chosen crossover.
# g26's total sensing/controller/actuation delay is about 12 us, motivating the 2.5 kHz default.
def assembly_pi_gains(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    nominal: NominalModel,
    crossover_hz: float,
    ti_s: float | None,
) -> tuple[
    float,
    float,
]:
    integral_time_s = float(ti_s) if ti_s is not None else (float(nominal.tau_slow_s) if nominal.tau_slow_s else 13e-6)
    if integral_time_s <= 0 or crossover_hz <= 0:
        raise ValueError("ti_s and crossover_hz must be > 0")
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
