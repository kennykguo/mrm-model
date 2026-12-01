# Assemble the realized junction, heater drivers and optical monitors.
from __future__ import annotations

import math

import numpy as np

from mrm.core import rng
from mrm.params import relations
from mrm.params.config import Config
from mrm.params.realization.world_inputs import WorldInputs
from mrm.params.realization.properties import (
    HeaterParams,
    JunctionParams,
    MonitorParams,
    RealizeError,
    TimingParams,
)
from mrm.params.realization.world_draws import (
    _helper_world_normals,
    _helper_world_uniforms,
)
from mrm.params.schema_catalog import JUNCTION_POSITIVE_INPUTS
from mrm.params.units import helper_to_si


# default Ge PD dark-current activation energy in J — mrm.materials.physics_dark_current_activation_energy() (0.37 eV, inferred).
def _helper_dark_activation_energy_j(
) -> (
    float  # return = energy (J) - inferred activation energy for the germanium monitor photodiode - type float scalar
):
    from mrm.materials import physics_dark_current_activation_energy
    # The material estimate is quoted in electronvolts and the dark-current law uses joules.
    return float(helper_to_si("dark_activation_ev", physics_dark_current_activation_energy()))


# build the depletion law from the ring tuning slope at zero bias.
def _assembly_junction(
    inputs: WorldInputs,  # inputs = inputs (SI units) - solved quantities and record of assumed defaults - type WorldInputs
    BN: tuple[int, int],  # BN = dimensions (1) - world count followed by ring count - type tuple[int, int]
    B1: tuple[int, int],  # B1 = dimensions (1) - world count followed by a singleton die axis - type tuple[int, int]
) -> (
    JunctionParams  # return = junction (SI units) - zero-bias tuning, electrical loss and depletion-law parameters - type JunctionParams
):
    # A sweep or fabrication draw can reach values absent from the checked nominal preset.
    for path in JUNCTION_POSITIVE_INPUTS:
        # Active junction length and built-in voltage are denominators of the physical response.
        if not np.all(np.isfinite(inputs.values[path]) & (inputs.values[path] > 0)):
            raise RealizeError(f"{path} must be finite and positive in every simulated world")
    fill_fraction = inputs.packing_field("ring.junction.fill_fraction", BN)
    eff_at_0v = inputs.packing_field("ring.junction.eff_at_0v_pm_per_v", BN)
    v_bi = inputs.packing_field("ring.junction.v_bi_v", B1)
    depletion_exponent = inputs.packing_field("ring.junction.depletion_exponent", B1)
    # choose the amplitude so the slope at zero reverse bias equals the configured tuning efficiency.
    depletion_a_m = eff_at_0v / (depletion_exponent * v_bi ** (depletion_exponent - 1.0))
    return JunctionParams(
        fill_fraction=fill_fraction, depletion_a_m=depletion_a_m, v_bi_v=v_bi,
        depletion_exponent=depletion_exponent, eff_at_0v_m_per_v=eff_at_0v,
        dqi_dv_frac_per_v=inputs.packing_field("ring.junction.dqi_dv_frac_per_v", BN, 0.0),
        capacitance_at_0v_f=inputs.packing_field("ring.junction.capacitance_at_0v_ff", BN, 0.0),
        series_resistance_ohm=inputs.packing_field("ring.junction.series_resistance_ohm", BN, 0.0),
        loss_ratio_q=inputs.packing_field("ring.junction.loss_ratio_q", B1, np.nan, "nan (absent)"))


# build driver limits, DAC errors, and readback parameters.
# check the usable code range against DAC bits.
# draw per-bit normal errors and a uniform INL bow for each device from separate variation keys.
def _assembly_heater(
    cfg: Config,  # cfg = device (mixed units) - resolved hardware settings in their declared units - type Config
    inputs: WorldInputs,  # inputs = inputs (SI units) - solved quantities and record of assumed defaults - type WorldInputs
    switches: dict[str, np.ndarray],  # switches = choices (1) - hardware option codes by path, shape (worlds, 1) where worlds counts devices - type dict[str, np.ndarray]
    BN: tuple[int, int],  # BN = dimensions (1) - world count followed by ring count - type tuple[int, int]
    B1: tuple[int, int],  # B1 = dimensions (1) - world count followed by a singleton die axis - type tuple[int, int]
    seeds: np.ndarray,  # seeds = seeds (1) - individual fabrication seed for each world, shape equal to world count - type np.ndarray
    variation_mode: str,  # variation_mode = variation (1) - sample for fabricated devices or off for nominal hardware - type str scalar
) -> (
    HeaterParams  # return = heater (SI units) - driver limits, bit mismatch and current and voltage readback - type HeaterParams
):
    bits = int(cfg.helper_device_value("ring.heater.dac_bits"))
    code_min = cfg.helper_device_value("ring.heater.code_min")
    code_max = cfg.helper_device_value("ring.heater.code_max")
    # An unsigned converter starts at code zero unless the device reserves lower codes.
    code_min = 0 if code_min is None else int(code_min)
    # An unsigned converter with this many bits ends at two to that power minus one.
    code_max = (1 << bits) - 1 if code_max is None else int(code_max)
    # Both endpoints must be representable and leave a nonempty command interval.
    if not (0 <= code_min < code_max <= (1 << bits) - 1):
        raise RealizeError(f"ring.heater: need 0 <= code_min < code_max <= 2^dac_bits - 1 (got {code_min}, {code_max})")
    # The maximum update frequency is independent of the allowed code range.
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
    # An unspecified supply or update limit imposes no additional clamp on this device.
    return HeaterParams(
        p_fsr_w=inputs.packing_field(relations.P_PFSR, BN), r_cold_ohm=inputs.packing_field("ring.heater.r_cold_ohm", BN),
        r_ref_temp_k=inputs.packing_field("ring.heater.r_ref_temp_c", B1), tcr_per_k=inputs.packing_field("ring.heater.tcr_per_k", B1),
        driver_mode=switches["ring.heater.driver_mode"].copy(),
        full_scale_v=inputs.packing_field("ring.heater.full_scale_v", B1, np.nan, "nan (not this driver law)"),
        full_scale_a=inputs.packing_field("ring.heater.full_scale_a", B1, np.nan, "nan (not this driver law)"),
        full_scale_w=inputs.packing_field("ring.heater.full_scale_w", B1, np.nan, "nan (not this driver law)"),
        dac_bits=bits, code_min=code_min, code_max=code_max,
        slew_codes_per_s=inputs.packing_field("ring.heater.slew_codes_per_s", B1, np.inf, "inf (no hardware limit given)"),
        settle_tau_s=inputs.packing_field("ring.heater.settle_tau_s", B1, 0.0, "0 (no filter)"),
        dac_inl_lsb=inputs.packing_field("ring.heater.dac_inl_lsb", B1, 0.0),
        dac_dnl_lsb=inputs.packing_field("ring.heater.dac_dnl_lsb", B1, 0.0),
        compliance_v=inputs.packing_field("ring.heater.driver_compliance_v", B1, np.inf, "inf (no compliance limit)"),
        max_update_hz=float(helper_to_si("dac_max_update_hz", max_update_hz)) if max_update_hz is not None else math.inf,
        readback_present=bool(cfg.helper_device_value("ring.heater.readback.present")),
        supply_power_max_w=float(helper_to_si("max_w", power_max_w)) if power_max_w is not None else math.inf,
        supply_current_max_a=float(helper_to_si("max_a", current_max_a)) if current_max_a is not None else math.inf,
        dac_bit_err_z=bit_error_normal, inl_bow_u=inl_bow,
        readback_adc_bits=int(cfg.helper_device_value("ring.heater.readback.adc_bits") or 0),
        readback_v_full_scale_v=inputs.packing_field("ring.heater.readback.v_full_scale_v", B1, np.nan, "nan (absent)"),
        readback_i_full_scale_a=inputs.packing_field("ring.heater.readback.i_full_scale_a", B1, np.nan, "nan (absent)"),
        readback_noise_rms_codes=inputs.packing_field("ring.heater.readback.noise_rms_codes", B1, 0.0),
        readback_average=bool(cfg.helper_device_value("ring.heater.readback.average", False)))


# build photodiode, dark-current, analog, and ADC parameters in SI.
# a given dark current needs its reference temperature.
# use the inferred Ge activation energy when absent so dark current retains its temperature law.
# convert reference-tap options and record defaults through the caller's helper.
def _assembly_monitor(
    cfg: Config,  # cfg = device (mixed units) - resolved hardware settings in their declared units - type Config
    inputs: WorldInputs,  # inputs = inputs (SI units) - solved quantities and record of assumed defaults - type WorldInputs
    timing: TimingParams,  # timing = timing (tick) - converter period and integration window - type TimingParams
    BN: tuple[int, int],  # BN = dimensions (1) - world count followed by ring count - type tuple[int, int]
    B1: tuple[int, int],  # B1 = dimensions (1) - world count followed by a singleton die axis - type tuple[int, int]
    variation_mode: str,  # variation_mode = variation (1) - sample for fabricated devices or off for nominal hardware - type str scalar
) -> (
    MonitorParams  # return = monitor (SI units) - photodiode response, gain, fabrication error and conversion schedule - type MonitorParams
):
    front_end = str(cfg.helper_device_value("ring.monitor.afe_type"))
    pga_gains = cfg.helper_device_value("ring.monitor.pga_gains")
    inl = inputs.packing_field("ring.monitor.adc_inl_lsb", B1, 0.0)
    dnl = inputs.packing_field("ring.monitor.adc_dnl_lsb", B1, 0.0)
    # These amplitudes describe random manufacturing errors. The nominal converter uses their zero-mean deviations.
    if variation_mode == "off":
        inl = np.zeros_like(inl)
        dnl = np.zeros_like(dnl)
    return MonitorParams(
        responsivity_a_per_w=inputs.packing_field("ring.monitor.responsivity_a_per_w", BN),
        gain_scale=inputs.packing_field("ring.monitor.gain_scale", B1, 1.0, "1 (no nuisance scale)"),
        dark_i0_a=inputs.packing_field("ring.monitor.dark_i0_na", B1, 0.0),
        # A specified dark current needs the temperature where it was measured.
        dark_t0_k=inputs.packing_field("ring.monitor.dark_t0_c", B1) if "ring.monitor.dark_t0_c" in inputs.values else _validation_absent_dark_current(
            inputs.values, "ring.monitor.dark_i0_na", "ring.monitor.dark_t0_c", B1),
        # retain the Arrhenius temperature law using the inferred 0.37 eV activation energy.
        dark_activation_j=inputs.packing_field("ring.monitor.dark_activation_ev", B1, _helper_dark_activation_energy_j(),
                                           "0.37 eV (inferred, mrm.materials.physics_dark_current_activation_energy)"),
        background_fraction=inputs.packing_field("ring.monitor.background_fraction", BN, 0.0),
        afe_type=int(front_end == "integrate_dump"),
        afe_tau_s=float(cfg.helper_value_in_si("ring.monitor.afe_tau_s", 0.0)),
        integration_window_ticks=timing.integration_window_ticks, adc_period_ticks=timing.adc_period_ticks,
        adc_bits=int(cfg.helper_device_value("ring.monitor.adc_bits")),
        adc_full_scale_a=inputs.packing_field("ring.monitor.adc_full_scale_ua", B1),
        adc_offset_codes=inputs.packing_field("ring.monitor.adc_offset_codes", BN, 0.0),
        adc_gain_error_frac=inputs.packing_field("ring.monitor.adc_gain_error_frac", BN, 0.0),
        adc_inl_lsb=inl,
        adc_dnl_lsb=dnl,
        input_noise_a_per_rt_hz=inputs.packing_field("ring.monitor.input_noise_pa_per_rt_hz", B1, 0.0),
        flicker_corner_hz=inputs.packing_field("ring.monitor.flicker_corner_hz", B1, 0.0),
        adc_ref_tempco_per_k=inputs.packing_field("ring.monitor.adc_ref_tempco_ppm_per_k", B1, 0.0),
        # The gain table is empty on a monitor without selectable amplifier gain.
        pga_gains=np.asarray(pga_gains if pga_gains else [], dtype=float),
        channels_per_adc=int(cfg.helper_device_value("ring.monitor.adc_mux.channels_per_adc") or 1),
        mux_order=str(cfg.helper_device_value("ring.monitor.adc_mux.order") or "round_robin"),
        baseline_a=inputs.packing_field("ring.monitor.baseline_ua", B1, 0.0, "0 (no analog baseline subtraction)"),
        stuck_flagged=bool(cfg.helper_device_value("ring.monitor.stuck_flagged", True)),
        flicker_band_min_hz=float(cfg.helper_device_value("ring.monitor.flicker_band_min_hz") or 1e-3),
        ref_tap_present=bool(cfg.helper_device_value("ring.monitor.reference_tap.present", False)),
        ref_tap_coupling_frac=inputs.packing_field("ring.monitor.reference_tap.coupling_frac", B1, np.nan,
                                               "nan (no reference tap)"),
        ref_tap_responsivity_a_per_w=inputs.packing_field("ring.monitor.reference_tap.responsivity_a_per_w", B1, np.nan,
                                                      "nan (the drop PD's)"),
        ref_tap_dark_i0_a=inputs.packing_field("ring.monitor.reference_tap.dark_i0_na", B1, np.nan, "nan (the drop PD's)"),
        adc_ref_site=str(cfg.helper_device_value("ring.monitor.adc_ref_site") or "package_base"))


# return a NaN placeholder only when the input that requires it is also absent.
def _validation_absent_dark_current(
    vals: dict[str, np.ndarray],  # vals = fields (SI units) - resolved quantities indexed by path with shape set by the physical field - type dict[str, np.ndarray]
    given: str,  # given = current key (1) - input path for a specified photodiode dark current - type str scalar
    missing: str,  # missing = temperature key (1) - input path for its missing reference temperature - type str scalar
    shape: tuple[int, int],  # shape = dimensions (1) - world count followed by a singleton die axis - type tuple[int, int]
) -> (
    np.ndarray  # return = reference (K) - absent dark-current reference, shape equal to the requested die dimensions - type np.ndarray
):
    # The Arrhenius law needs a reference temperature to interpret an absolute dark current.
    if given in vals:
        raise RealizeError(f"{given} is given, so {missing} is required")
    # When the current itself is absent, the disabled temperature law can carry a missing reference.
    return np.full(shape, np.nan)
