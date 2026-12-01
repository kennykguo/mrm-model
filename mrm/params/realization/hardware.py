# Assemble the realized junction, drivers, monitor hardware, delays and temperature sensors.
from __future__ import annotations

import math

import numpy as np

from mrm.core import rng
from mrm.params import relations, schema
from mrm.params.realization.properties import (
    HeaterParams,
    JunctionParams,
    LayoutParams,
    MonitorParams,
    RealizeError,
    TempSensorParams,
    TimingParams,
)
from mrm.params.realization.world_draws import (
    _helper_world_normals,
    _helper_world_uniforms,
)
from mrm.params.schema_catalog import JUNCTION_POSITIVE_INPUTS
from mrm.params.units import helper_to_si


# default Ge PD dark-current activation energy in J — mrm.materials.ge_pd_dark_ea_ev() (0.37 eV, inferred).
def _helper_dark_activation_energy_j(
) -> (
    float  # return = energy (J) - inferred activation energy for the germanium monitor photodiode - type float scalar
):
    from mrm.materials import ge_pd_dark_ea_ev
    # The material estimate is quoted in electronvolts and the dark-current law uses joules.
    return float(helper_to_si("dark_activation_ev", ge_pd_dark_ea_ev()))


# whole plant ticks of a period key, or of the period 1/rate of a rate key (`default` when absent or <= 0).
def _period_ticks(cfg, path: str, default: int, rate: bool = True) -> int:
    value = cfg.helper_device_value(path)
    if value is None:
        return default
    dt = float(cfg.helper_value_in_si("sim.dt_plant_s"))
    si_value = float(helper_to_si(path, value))
    if si_value <= 0:
        return default
    ticks = (1.0 / si_value if rate else si_value) / dt
    return int(round(ticks))


# build the depletion law from the ring tuning slope at zero bias.
def _junction(vals, optional, per_ring, per_die, BN, B1) -> JunctionParams:
    # A sweep or fabrication draw can reach values absent from the checked nominal preset.
    for path in JUNCTION_POSITIVE_INPUTS:
        # Active junction length and built-in voltage are denominators of the physical response.
        if not np.all(np.isfinite(vals[path]) & (vals[path] > 0)):
            raise RealizeError(f"{path} must be finite and positive in every simulated world")
    fill_fraction = per_ring(vals["ring.junction.fill_fraction"])
    eff_at_0v = per_ring(vals["ring.junction.eff_at_0v_pm_per_v"])
    v_bi = per_die(vals["ring.junction.v_bi_v"])
    depletion_exponent = per_die(vals["ring.junction.depletion_exponent"])
    # choose the amplitude so the slope at zero reverse bias equals the configured tuning efficiency.
    depletion_a_m = eff_at_0v / (depletion_exponent * v_bi ** (depletion_exponent - 1.0))
    return JunctionParams(
        fill_fraction=fill_fraction, depletion_a_m=depletion_a_m, v_bi_v=v_bi,
        depletion_exponent=depletion_exponent, eff_at_0v_m_per_v=eff_at_0v,
        dqi_dv_frac_per_v=per_ring(optional("ring.junction.dqi_dv_frac_per_v", BN, 0.0)),
        capacitance_at_0v_f=per_ring(optional("ring.junction.capacitance_at_0v_ff", BN, 0.0)),
        series_resistance_ohm=per_ring(optional("ring.junction.series_resistance_ohm", BN, 0.0)),
        loss_ratio_q=per_die(optional("ring.junction.loss_ratio_q", B1, np.nan, "nan (absent)")))


# build driver limits, DAC errors, and readback parameters.
# check the usable code range against DAC bits.
# draw per-bit normal errors and a uniform INL bow for each device from separate variation keys.
def _heater(cfg, vals, switches, optional, per_ring, per_die, BN, B1, seeds, variation_mode) -> HeaterParams:
    bits = int(cfg.helper_device_value("ring.heater.dac_bits"))
    code_min = cfg.helper_device_value("ring.heater.code_min")
    code_max = cfg.helper_device_value("ring.heater.code_max")
    code_min = 0 if code_min is None else int(code_min)
    code_max = (1 << bits) - 1 if code_max is None else int(code_max)
    if not (0 <= code_min < code_max <= (1 << bits) - 1):
        raise RealizeError(f"ring.heater: need 0 <= code_min < code_max <= 2^dac_bits - 1 (got {code_min}, {code_max})")
    max_update_hz = cfg.helper_device_value("ring.heater.dac_max_update_hz")
    B, N = BN
    # Each sampled converter has its own fixed bit weights and integral nonlinearity.
    if variation_mode == "sample":
        stream = int(rng.Stream.VARIATION)
        # Use separate random addresses for bit mismatch and the deviation at midscale.
        bit_error_normal = _helper_world_normals(seeds, stream, "ring.heater.dac_bit_errors", N * bits, 0).reshape(B, N, bits)
        inl_bow = 2.0 * _helper_world_uniforms(seeds, stream, "ring.heater.dac_inl_bow", N, 0) - 1.0
    else:
        # The mean of each zero-centered fabrication error is zero in the nominal converter.
        bit_error_normal = np.zeros((B, N, bits))
        inl_bow = np.zeros(BN)
    power_max_w = cfg.helper_device_value("array.heater_total_power_max_w")
    current_max_a = cfg.helper_device_value("array.heater_supply_current_max_a")
    return HeaterParams(
        p_fsr_w=per_ring(vals[relations.P_PFSR]), r_cold_ohm=per_ring(vals["ring.heater.r_cold_ohm"]),
        r_ref_temp_k=per_die(vals["ring.heater.r_ref_temp_c"]), tcr_per_k=per_die(vals["ring.heater.tcr_per_k"]),
        driver_mode=switches["ring.heater.driver_mode"].copy(),
        full_scale_v=per_die(optional("ring.heater.full_scale_v", B1, np.nan, "nan (not this driver law)")),
        full_scale_a=per_die(optional("ring.heater.full_scale_a", B1, np.nan, "nan (not this driver law)")),
        full_scale_w=per_die(optional("ring.heater.full_scale_w", B1, np.nan, "nan (not this driver law)")),
        dac_bits=bits, code_min=code_min, code_max=code_max,
        slew_codes_per_s=per_die(optional("ring.heater.slew_codes_per_s", B1, np.inf, "inf (no hardware limit given)")),
        settle_tau_s=per_die(optional("ring.heater.settle_tau_s", B1, 0.0, "0 (no filter)")),
        dac_inl_lsb=per_die(optional("ring.heater.dac_inl_lsb", B1, 0.0)),
        dac_dnl_lsb=per_die(optional("ring.heater.dac_dnl_lsb", B1, 0.0)),
        compliance_v=per_die(optional("ring.heater.driver_compliance_v", B1, np.inf, "inf (no compliance limit)")),
        max_update_hz=float(helper_to_si("dac_max_update_hz", max_update_hz)) if max_update_hz is not None else math.inf,
        readback_present=bool(cfg.helper_device_value("ring.heater.readback.present")),
        supply_power_max_w=float(helper_to_si("max_w", power_max_w)) if power_max_w is not None else math.inf,
        supply_current_max_a=float(helper_to_si("max_a", current_max_a)) if current_max_a is not None else math.inf,
        dac_bit_err_z=bit_error_normal, inl_bow_u=inl_bow,
        readback_adc_bits=int(cfg.helper_device_value("ring.heater.readback.adc_bits") or 0),
        readback_v_full_scale_v=per_die(optional("ring.heater.readback.v_full_scale_v", B1, np.nan, "nan (absent)")),
        readback_i_full_scale_a=per_die(optional("ring.heater.readback.i_full_scale_a", B1, np.nan, "nan (absent)")),
        readback_noise_rms_codes=per_die(optional("ring.heater.readback.noise_rms_codes", B1, 0.0)),
        readback_average=bool(cfg.helper_device_value("ring.heater.readback.average", False)))


# build photodiode, dark-current, analog, and ADC parameters in SI.
# a given dark current needs its reference temperature.
# use the inferred Ge activation energy when absent so dark current retains its temperature law.
# convert reference-tap options and record defaults through the caller's helper.
def _monitor(cfg, vals, timing, optional, per_ring, per_die, BN, B1, variation_mode) -> MonitorParams:
    front_end = str(cfg.helper_device_value("ring.monitor.afe_type"))
    pga_gains = cfg.helper_device_value("ring.monitor.pga_gains")
    inl = per_die(optional("ring.monitor.adc_inl_lsb", B1, 0.0))
    dnl = per_die(optional("ring.monitor.adc_dnl_lsb", B1, 0.0))
    # These amplitudes describe random manufacturing errors. The nominal converter uses their zero-mean deviations.
    if variation_mode == "off":
        inl = np.zeros_like(inl)
        dnl = np.zeros_like(dnl)
    return MonitorParams(
        responsivity_a_per_w=per_ring(vals["ring.monitor.responsivity_a_per_w"]),
        gain_scale=per_die(optional("ring.monitor.gain_scale", B1, 1.0, "1 (no nuisance scale)")),
        dark_i0_a=per_die(optional("ring.monitor.dark_i0_na", B1, 0.0)),
        dark_t0_k=per_die(vals["ring.monitor.dark_t0_c"]) if "ring.monitor.dark_t0_c" in vals else _need_absent(
            vals, "ring.monitor.dark_i0_na", "ring.monitor.dark_t0_c", B1),
        # retain the Arrhenius temperature law using the inferred 0.37 eV activation energy.
        dark_activation_j=per_die(optional("ring.monitor.dark_activation_ev", B1, _helper_dark_activation_energy_j(),
                                           "0.37 eV (inferred, mrm.materials.ge_pd_dark_ea_ev)")),
        background_fraction=per_ring(optional("ring.monitor.background_fraction", BN, 0.0)),
        afe_type=int(front_end == "integrate_dump"),
        afe_tau_s=float(cfg.helper_value_in_si("ring.monitor.afe_tau_s", 0.0)),
        integration_window_ticks=timing.integration_window_ticks, adc_period_ticks=timing.adc_period_ticks,
        adc_bits=int(cfg.helper_device_value("ring.monitor.adc_bits")),
        adc_full_scale_a=per_die(vals["ring.monitor.adc_full_scale_ua"]),
        adc_offset_codes=per_ring(optional("ring.monitor.adc_offset_codes", BN, 0.0)),
        adc_gain_error_frac=per_ring(optional("ring.monitor.adc_gain_error_frac", BN, 0.0)),
        adc_inl_lsb=inl,
        adc_dnl_lsb=dnl,
        input_noise_a_per_rt_hz=per_die(optional("ring.monitor.input_noise_pa_per_rt_hz", B1, 0.0)),
        flicker_corner_hz=per_die(optional("ring.monitor.flicker_corner_hz", B1, 0.0)),
        adc_ref_tempco_per_k=per_die(optional("ring.monitor.adc_ref_tempco_ppm_per_k", B1, 0.0)),
        pga_gains=np.asarray(pga_gains if pga_gains else [], dtype=float),
        channels_per_adc=int(cfg.helper_device_value("ring.monitor.adc_mux.channels_per_adc") or 1),
        mux_order=str(cfg.helper_device_value("ring.monitor.adc_mux.order") or "round_robin"),
        baseline_a=per_die(optional("ring.monitor.baseline_ua", B1, 0.0, "0 (no analog baseline subtraction)")),
        stuck_flagged=bool(cfg.helper_device_value("ring.monitor.stuck_flagged", True)),
        flicker_band_min_hz=float(cfg.helper_device_value("ring.monitor.flicker_band_min_hz") or 1e-3),
        ref_tap_present=bool(cfg.helper_device_value("ring.monitor.reference_tap.present", False)),
        ref_tap_coupling_frac=per_die(optional("ring.monitor.reference_tap.coupling_frac", B1, np.nan,
                                               "nan (no reference tap)")),
        ref_tap_responsivity_a_per_w=per_die(optional("ring.monitor.reference_tap.responsivity_a_per_w", B1, np.nan,
                                                      "nan (the drop PD's)")),
        ref_tap_dark_i0_a=per_die(optional("ring.monitor.reference_tap.dark_i0_na", B1, np.nan, "nan (the drop PD's)")),
        adc_ref_site=str(cfg.helper_device_value("ring.monitor.adc_ref_site") or "package_base"))


# return a NaN placeholder only when the input that requires it is also absent.
def _need_absent(vals, given: str, missing: str, shape) -> np.ndarray:
    if given in vals:
        raise RealizeError(f"{given} is given, so {missing} is required")
    return np.full(shape, np.nan)


# build hardware timing in whole plant ticks after checking compatibility.
# the integration window must fit the ADC period, including all multiplexed windows.
# controller updates must respect the heater DAC rate.
# reject all detected timing violations together before building latency arrays.
def _timing(cfg, vals, latency_scale, diag) -> TimingParams:
    dt_s = float(cfg.helper_value_in_si("sim.dt_plant_s"))
    adc_ticks = _period_ticks(cfg, "ring.monitor.adc_rate_hz", default=0)
    controller_ticks = _period_ticks(cfg, "controller_interface.update_rate_hz", default=0)
    front_end = str(cfg.helper_device_value("ring.monitor.afe_type"))
    window_ticks = (_period_ticks(cfg, "ring.monitor.integration_window_s", default=0, rate=False)
                    if front_end == "integrate_dump" else 0)
    errors = []
    if adc_ticks < 1:
        errors.append("ring.monitor.adc_rate_hz must give an ADC period of at least one tick")
    if front_end == "integrate_dump":
        if window_ticks < 1:
            errors.append("ring.monitor.integration_window_s must be at least one tick")
        if window_ticks > adc_ticks:
            errors.append(f"ring.monitor.integration_window_s ({window_ticks} ticks) must fit in one ADC period "
                        f"({adc_ticks} ticks)")
        channels_per_adc = int(cfg.helper_device_value("ring.monitor.adc_mux.channels_per_adc") or 1)
        if (str(cfg.helper_device_value("ring.monitor.adc_mux.order") or "round_robin") == "round_robin" and channels_per_adc > 1
                and channels_per_adc * window_ticks > adc_ticks >= 1):
            errors.append(f"ring.monitor.adc_mux: {channels_per_adc} rings take turns on one integrating converter, so "
                        f"their {window_ticks}-tick windows need {channels_per_adc * window_ticks} ticks per ADC "
                        f"period ({adc_ticks} ticks)")
    if (str(cfg.helper_device_value("ring.monitor.adc_ref_site") or "package_base") == "monitor_pd"
            and int(cfg.helper_device_value("ring.monitor.adc_mux.channels_per_adc") or 1) > 1):
        errors.append("ring.monitor.adc_ref_site monitor_pd puts each ring's converter at its PD, which needs "
                    "ring.monitor.adc_mux.channels_per_adc = 1")
    max_update_hz = cfg.helper_device_value("ring.heater.dac_max_update_hz")
    if controller_ticks and max_update_hz:
        min_period = 1.0 / float(helper_to_si("dac_max_update_hz", max_update_hz))
        if controller_ticks * dt_s < min_period * (1 - 1e-9):
            errors.append(f"controller period {controller_ticks * dt_s:g} s is shorter than the heater DAC's minimum "
                        f"update period {min_period:g} s")
    bias_rate = cfg.helper_device_value("ring.bias_dac.update_rate_hz")
    if bias_rate is not None and _period_ticks(cfg, "ring.bias_dac.update_rate_hz", default=1) < 1:
        errors.append("ring.bias_dac.update_rate_hz must give a period of at least one tick")
    if errors:
        raise RealizeError("timing rules: " + "; ".join(errors))

    def latency_ticks(ch):
        path = f"derived.timing.{ch}.latency_ticks"
        if path in vals:
            return np.broadcast_to(np.asarray(vals[path], np.int64), (latency_scale.shape[0], 1)).copy()
        return np.zeros((latency_scale.shape[0], 1), dtype=np.int64)
    ramp_s = cfg.helper_device_value("sim.reset_ramp_s")
    return TimingParams(
        dt_s=dt_s, controller_period_ticks=controller_ticks, adc_period_ticks=adc_ticks,
        integration_window_ticks=window_ticks,
        monitor_latency_ticks=latency_ticks("tx.monitor"), heater_latency_ticks=latency_ticks("tx.heater"),
        bias_latency_ticks=latency_ticks("tx.bias"), readback_latency_ticks=latency_ticks("heater.readback"),
        readback_period_ticks=_period_ticks(cfg, "ring.heater.readback.rate_hz", default=0),
        error_count_latency_ticks=latency_ticks("rx.error_count"), latency_scale=latency_scale.copy(),
        reset_protocol=schema.helper_enum_code("sim.reset_protocol", cfg.helper_device_value("sim.reset_protocol")),
        reset_ramp_ticks=int(round(float(ramp_s) / dt_s)) if ramp_s else 0,
        substep_policy=schema.helper_enum_code("sim.substep_policy", cfg.helper_device_value("sim.substep_policy")),
        max_detuning_step_m=float(cfg.helper_device_value("sim.max_detuning_step_pm") or 0.2) * 1e-12,
        min_samples_per_dither_period=int(cfg.helper_device_value("sim.min_samples_per_dither_period") or 8))


# sensor type codes are indices into this tuple
_SENSOR_TYPES = ("diode", "rtd", "thermistor")


# build sensor arrays from the table and draw device offset and gain errors.
# resolve named sites or retain attachment strings.
# convert values to SI and scale each sensor latency by the world's latency factor before rounding.
def _temp_sensors(cfg, layout: LayoutParams, seeds, latency_scale, B: int, dt: float, variation_mode: str) -> TempSensorParams:
    records = cfg.helper_device_value("temp_sensors") or []
    S = len(records)

    def col(fname, unit_key, default=0.0):
        out = np.zeros((B, S))
        for i, r in enumerate(records):
            v = r.get(fname)
            out[:, i] = float(helper_to_si(unit_key, v)) if v is not None else default
        return out
    names, types, site_indices, attach, period_ticks, latency_ticks = [], [], [], [], [], np.zeros((B, S),
        dtype=np.int64)
    for i, r in enumerate(records):
        names.append(str(r.get("name", f"t{i}")))
        types.append(_SENSOR_TYPES.index(r.get("type", "diode")))
        s = r.get("site")
        if s is not None:
            if s not in layout.site_names:
                raise RealizeError(f"temp_sensors[{i}]: site {s!r} is not in layout.sites")
            site_indices.append(layout.site_names.index(s))
            attach.append("")
        else:
            site_indices.append(-1)
            attach.append(str(r.get("attach", "die")))
        rate = r.get("sample_rate_hz")
        period_ticks.append(int(round(1.0 / (float(rate) * dt))) if rate else 0)
        if r.get("latency_s") is not None:
            latency_ticks[:, i] = np.rint(float(r["latency_s"]) * latency_scale[:, 0] / dt).astype(np.int64)
    # Offset and gain spread are fixed on each manufactured thermometer, independent of measurement noise.
    if variation_mode == "sample":
        stream = int(rng.Stream.VARIATION)
        z_offset = _helper_world_normals(seeds, stream, "temp_sensors.offset", max(S, 1), 0)[:, :S]
        z_gain = _helper_world_normals(seeds, stream, "temp_sensors.gain_error", max(S, 1), 0)[:, :S]
    else:
        # The center of either calibration-error distribution is zero, even for a nonzero quoted tolerance.
        z_offset = np.zeros((B, S))
        z_gain = np.zeros((B, S))
    return TempSensorParams(
        names=tuple(names), type=np.asarray(types, dtype=np.int64), site_index=np.asarray(site_indices, dtype=np.int64),
        attach=tuple(attach), sample_period_ticks=np.asarray(period_ticks, dtype=np.int64), latency_ticks=latency_ticks,
        noise_rms_k=col("noise_rms_k", "noise_rms_k"), flicker_corner_hz=col("flicker_corner_hz", "flicker_corner_hz"),
        resolution_k=col("resolution_k", "resolution_k"),
        offset_k=col("offset_sigma_k", "offset_sigma_k") * z_offset,
        gain_error_frac=col("gain_error_sigma_frac", "gain_error_sigma_frac") * z_gain,
        self_heating_k=col("self_heating_k", "self_heating_k"),
        adc_bits=np.asarray([int(r.get("adc_bits") or 0) for r in records], dtype=np.int64),
        code_zero_k=np.asarray([float(helper_to_si("code_zero_c", r["code_zero_c"])) if r.get("code_zero_c") is not None
                                else np.nan for r in records], dtype=float))
