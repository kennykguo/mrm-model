# Describe the facts and prior ranges available to a controller during startup.
from __future__ import annotations

from mrm.core.device_inputs import helper_design_getter

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from mrm.units import C0

# knowledge token -> (description, config keys it releases)
KNOWLEDGE_TOKENS: dict[str, tuple[str, tuple[str, ...]]] = {
    "line_grid": ("nominal laser grid (spec.line_grid_hz)", ("channel_plan.center_thz", "channel_plan.spacing_ghz",
                                                            "channel_plan.lines")),
    "ring_to_line": ("nominal ring-to-line assignment (spec.ring_to_line)", ("channel_plan.ring_to_line",)),
    "heater_nominal": ("heater driver law and full scale, cold resistance, TCR, P_FSR, heater self ratio; the die "
                       "heater supply limits", (
                           "ring.heater.driver_mode", "ring.heater.full_scale_v", "ring.heater.full_scale_a",
                           "ring.heater.full_scale_w", "ring.heater.r_cold_ohm", "ring.heater.tcr_per_k",
                           "ring.heater.p_fsr_mw", "ring.thermal.heater_self_ratio",
                           "array.heater_total_power_max_w", "array.heater_supply_current_max_a")),
    "optics_nominal": ("loaded Q (linewidth), FSR, design resonance offset and its temperature",
                       ("ring.optics.q_loaded", "ring.optics.fsr_thz", "ring.optics.resonance_offset_nm",
                        "ring.optics.resonance_offset_ref_temp_c")),
    "dlambda_dt_nominal": ("nominal thermo-optic tuning dlambda/dT and its curvature",
                           ("ring.thermal.dlambda_dt_pm_per_k", "ring.thermal.dlambda_dt_beta_per_k")),
    "monitor_nominal": ("monitor responsivity and ADC full scale", ("ring.monitor.responsivity_a_per_w",
                                                                    "ring.monitor.adc_full_scale_ua")),
}

# heater driver law -> exponent q of the drive coordinate w = (code / code_max)^q
_DRIVE_EXPONENT_OF_LAW = {"voltage": 2, "current": 2, "power": 1}


# 1. knowledge gate and nominal design
# True if `token` is in `spec.knowledge`.
def validation_has_knowledge(
    spec: Any,  # spec = spec (mixed units) - controller specification whose knowledge lists granted tokens - type ControllerSpec
    token: str,  # token = knowledge token (1) - token name to look for - type str
) -> bool:  # return = granted (1) - True when spec.knowledge contains token - type bool
    return token in set(getattr(spec, "knowledge", ()) or ())


# hold permitted nominal design values in SI.
# missing knowledge leaves fields as None.
# heater fields cover drive law, full scales, cold resistance, TCR, P_FSR, self ratio, and supply limits.
# y_per_w is TCR times heater thermal resistance, in 1/W.
# optics fields give Q, FSR, declared FSR range, and resonance offset/reference temperature.
# tuning fields give s0 and beta.
# monitor fields give responsivity and ADC full scale.
# lambda0_m comes from the nominal line grid.
# code_max is always available from DAC facts.
# see FIELD_TOKENS for each group's grants.
@dataclass(frozen=True)
class NominalDesign:
    code_max: int
    heater_law: str | None = None
    drive_q: int | None = None
    v_fs_v: float | None = None
    i_fs_a: float | None = None
    p_fs_w: float | None = None
    r_cold_ohm: float | None = None
    tcr_per_k: float | None = None
    p_fsr_w: float | None = None
    heater_self_ratio: float | None = None
    y_per_w: float | None = None
    supply_power_max_w: float | None = None
    supply_current_max_a: float | None = None
    q_loaded: float | None = None
    fsr_hz: float | None = None
    fsr_range_hz: tuple | None = None
    offset_m: float | None = None
    offset_ref_temp_k: float | None = None
    s0_m_per_k: float | None = None
    beta_per_k: float | None = None
    responsivity_a_per_w: float | None = None
    adc_full_scale_a: float | None = None
    lambda0_m: float | None = None

    # derived (None when an input is missing)
    # FSR in wavelength (m) - FSR_hz lambda0^2 / c.
    @property
    def physics_fsr_m(
        self: NominalDesign,  # self = design (mixed units) - nominal device data and actuator bounds available to this controller - type NominalDesign
    ) -> float | None:  # return = FSR_lambda (m) - free spectral range in wavelength, or None without FSR or grid - type float or None
        # the conversion needs both the frequency FSR and the grid wavelength lambda0.
        if self.fsr_hz is None or self.lambda0_m is None:
            return None
        # FSR_lambda = FSR_hz * lambda0^2 / c, with c the speed of light C0 in metres per second.
        return self.fsr_hz * self.lambda0_m ** 2 / C0

    # Linewidth (m) - lambda0 / Q_L.
    @property
    def physics_fwhm_m(
        self: NominalDesign,  # self = design (mixed units) - nominal device data and actuator bounds available to this controller - type NominalDesign
    ) -> float | None:  # return = linewidth (m) - full width at half maximum in wavelength, or None without Q or grid - type float or None
        # the linewidth needs both the loaded quality factor Q_L and the grid wavelength lambda0.
        if self.q_loaded is None or self.lambda0_m is None:
            return None
        # linewidth = lambda0 / Q_L.
        return self.lambda0_m / self.q_loaded

    # Heater tuning dlambda/dP_heater = FSR / P_FSR (m/W).
    @property
    def physics_tuning_m_per_w(
        self: NominalDesign,  # self = design (mixed units) - nominal device data and actuator bounds available to this controller - type NominalDesign
    ) -> float | None:  # return = tuning (m per W) - resonance shift per watt of heater power, or None without P_FSR or FSR - type float or None
        # the tuning needs both the heater power P_FSR and the wavelength FSR.
        if self.p_fsr_w is None or self.physics_fsr_m is None:
            return None
        # dlambda/dP_heater = FSR_lambda / P_FSR in metres per watt.
        return self.physics_fsr_m / self.p_fsr_w

    # Ideal (cold-resistance) heater power at w = 1 - V_fs^2/R0, I_fs^2 R0 or P_fs.
    @property
    def physics_p_drive_fs_w(
        self: NominalDesign,  # self = design (mixed units) - nominal device data and actuator bounds available to this controller - type NominalDesign
    ) -> float | None:  # return = full-scale power (W) - ideal cold-resistance heater power at w = 1, or None when its inputs are missing - type float or None
        # without a driver law the full-scale quantity has no power equivalent.
        if self.heater_law is None:
            return None
        # a voltage driver needs its full-scale voltage and a nonzero cold resistance R0.
        if self.heater_law == "voltage" and self.v_fs_v is not None and self.r_cold_ohm:
            # P = V_fs^2 / R0 at cold resistance.
            return self.v_fs_v ** 2 / self.r_cold_ohm
        # a current driver needs its full-scale current and a nonzero cold resistance R0.
        if self.heater_law == "current" and self.i_fs_a is not None and self.r_cold_ohm:
            # P = I_fs^2 * R0 at cold resistance.
            return self.i_fs_a ** 2 * self.r_cold_ohm
        # a power driver specifies its full-scale power P_fs directly.
        if self.heater_law == "power" and self.p_fs_w is not None:
            return self.p_fs_w
        # the full scale or cold resistance required by this law is missing.
        return None

    # resonance shift per unit of the drive coordinate w near w = 0 (m), ideal law - tuning x P_drive_fs.
    @property
    def physics_tuning_m_per_w_drive(
        self: NominalDesign,  # self = design (mixed units) - nominal device data and actuator bounds available to this controller - type NominalDesign
    ) -> float | None:  # return = drive tuning (m) - resonance shift per unit drive coordinate w near w = 0, or None when an input is missing - type float or None
        power_tuning, full_scale_power = self.physics_tuning_m_per_w, self.physics_p_drive_fs_w
        # tuning per drive unit = (dlambda/dP_heater) * P_drive_fs for the ideal law, and None when an input is missing.
        return None if power_tuning is None or full_scale_power is None else power_tuning * full_scale_power

    # Linewidth in drive-coordinate units (first order, no droop).
    @property
    def physics_fwhm_w(
        self: NominalDesign,  # self = design (mixed units) - nominal device data and actuator bounds available to this controller - type NominalDesign
    ) -> float | None:  # return = linewidth (drive units) - full width at half maximum in the drive coordinate w, or None when an input is missing - type float or None
        linewidth_m, drive_tuning_m = self.physics_fwhm_m, self.physics_tuning_m_per_w_drive
        # first-order width in w = linewidth in metres / metres per drive unit, without droop, and None when an input is missing.
        return None if linewidth_m is None or drive_tuning_m is None else linewidth_m / drive_tuning_m


# value of `key` in SI (numeric) or as stored, None when it is missing or not a number.
# cfg accepts an mrm.params Config in SI or a plain mapping in config units.
# plain mappings use Python dictionaries or nested value records.
# mrm.params.units.helper_to_si converts them once using each key's unit suffix.
# see docs/reference/ARCHITECTURE.md for units, naming, and provenance.
def _helper_nominal_config_value(
    cfg: Any,  # cfg = design (mixed units) - Config in SI, plain mapping in config units, or None - type Any
    key: str,  # key = path (1) - dotted configuration key with its unit suffix - type str
    numeric: bool = True,  # numeric = convert (1) - return an SI float rather than the stored value - type bool
) -> Any:  # return = value (SI units) - SI float when numeric, the stored value otherwise, or None when missing or not a number - type float, stored value or None
    # without a nominal design no value is released.
    if cfg is None:
        return None
    # a missing key or a value of the wrong type is reported as absent.
    try:
        # a Config supplies numeric values in SI directly.
        if numeric and callable(helper_design_getter(cfg, si=True)):
            value = helper_design_getter(cfg, si=True)(key, None)
        else:
            # a plain mapping stores config units, possibly inside a nested value record.
            value = helper_design_getter(cfg)(key, None)
            # a nested value record carries the quantity under its value field.
            value = value.get("value") if isinstance(value, Mapping) and "value" in value else value
            # helper_to_si converts a numeric config value once using the key's unit suffix.
            if numeric and value is not None:
                from mrm.params.units import helper_to_si
                value = helper_to_si(key, float(value))
    except (KeyError, TypeError, ValueError):
        # a key the design cannot supply or convert is treated as missing.
        return None
    # a missing key has no value to return.
    if value is None:
        return None
    # a numeric request returns None for a value that is not a number.
    if numeric:
        # a value that float cannot convert is not a number.
        try:
            return float(value)
        except (TypeError, ValueError):
            # the stored value is not a number.
            return None
    return value


# the declared `range` of the leaf `key` in SI (low, high), or None - a Config leaf (`cfg.leaves[key].range`) or a plain mapping entry `{key: {value, range}}`.
def _helper_range_si(
    cfg: Any,  # cfg = design (mixed units) - Config with leaves, plain mapping in config units, or None - type Any
    key: str,  # key = path (1) - dotted configuration key with its unit suffix - type str
) -> tuple | None:  # return = range (SI units) - declared (low, high) bounds of key, or None when absent or not finite - type tuple of float or None
    # without a nominal design no range is released.
    if cfg is None:
        return None
    declared_range = None
    # a missing key or a malformed range is reported as absent.
    try:
        leaves = getattr(cfg, "leaves", None)
        # a Config leaf stores the declared range on the leaf.
        if isinstance(leaves, Mapping) and key in leaves:
            declared_range = getattr(leaves[key], "range", None)
        else:
            # a plain mapping entry stores the range beside its value.
            entry = helper_design_getter(cfg)(key, None)
            # only a mapping entry can carry a range field.
            declared_range = entry.get("range") if isinstance(entry, Mapping) else None
        # a range needs exactly one low and one high bound.
        if declared_range is None or len(declared_range) != 2:
            return None
        from mrm.params.units import helper_to_si
        # convert each config-unit bound to SI using the key's unit suffix.
        lo, hi = (float(helper_to_si(key, float(x))) for x in declared_range)
    except (KeyError, TypeError, ValueError, AttributeError):
        # a range the design cannot supply or convert is treated as missing.
        return None
    # order the bounds as (low, high), and discard a range with a non-finite bound.
    return (min(lo, hi), max(lo, hi)) if np.isfinite(lo) and np.isfinite(hi) else None


# field group -> the knowledge tokens that release it - this module's tokens, and the finer tokens of the feedback-lock helpers (mrm.control.baselines.pi_lock.KNOWLEDGE_KEYS - heater_law, heater_r_nominal, heater_efficiency, linewidth, dlambda_dt_nominal), so either vocabulary works until one is chosen
# (archive/docs/handoff/controllers_b.md, 'Requests').
FIELD_TOKENS: dict[str, tuple[str, ...]] = {
    "heater_law": ("heater_nominal", "heater_law"),
    "r_cold": ("heater_nominal", "heater_law", "heater_r_nominal"),
    "heater_tcr": ("heater_nominal",),
    "p_fsr": ("heater_nominal", "heater_efficiency"),
    "supply": ("heater_nominal",),
    "q_loaded": ("optics_nominal", "linewidth"),
    "fsr": ("optics_nominal", "heater_efficiency"),
    "offset": ("optics_nominal",),
    "dlambda_dt": ("dlambda_dt_nominal",),
    "monitor": ("monitor_nominal",),
}


# True if a token of `spec.knowledge` releases the field group `group` (`FIELD_TOKENS`).
def _validation_knows_group(
    spec: Any,  # spec = spec (mixed units) - controller specification whose knowledge lists granted tokens - type ControllerSpec
    group: str,  # group = field group (1) - key of FIELD_TOKENS - type str
) -> bool:  # return = released (1) - True when a granted token releases the field group - type bool
    know = set(getattr(spec, "knowledge", ()) or ())
    return any(t in know for t in FIELD_TOKENS[group])


# collect only the nominal field groups released by spec.knowledge.
# spec.nominal can be Config or a dotted-key mapping in config units.
# DAC code range is always known.
# when the inputs exist, derive y=TCR*heater_self_ratio*Z, with Z=FSR_lambda/(s0*P_FSR).
# this is the first-order inversion of thermal relation R2.
def assembly_nominal_design(
    spec: Any,  # spec = spec (mixed units) - controller specification with knowledge, nominal design, line grid and heater DAC facts - type ControllerSpec
) -> NominalDesign:  # return = design (SI units) - released nominal values, with None for each field group that knowledge withholds - type NominalDesign
    cfg = getattr(spec, "nominal", None)
    # DAC code range is always known.
    code_max = int(spec.heater_dac.code_max)
    design_fields: dict[str, Any] = {"code_max": code_max}
    grid = getattr(spec, "line_grid_hz", None)
    # lambda0_m comes from the nominal line grid.
    if grid:
        # lambda0 = c / mean grid frequency.
        design_fields["lambda0_m"] = C0 / float(np.mean(grid))
    # without a nominal design only the DAC range and grid wavelength are known.
    if cfg is None:
        return NominalDesign(**design_fields)
    # each field group below is read only when spec.knowledge releases it.
    # heater_law releases the driver law, its drive exponent and the full scales.
    if _validation_knows_group(spec, "heater_law"):
        law = _helper_nominal_config_value(cfg, "ring.heater.driver_mode", numeric=False)
        design_fields.update(heater_law=law, drive_q=helper_drive_exponent(law),
                  v_fs_v=_helper_nominal_config_value(cfg, "ring.heater.full_scale_v"),
                  i_fs_a=_helper_nominal_config_value(cfg, "ring.heater.full_scale_a"),
                  p_fs_w=_helper_nominal_config_value(cfg, "ring.heater.full_scale_w"))
    # r_cold releases the heater cold resistance.
    if _validation_knows_group(spec, "r_cold"):
        design_fields.update(r_cold_ohm=_helper_nominal_config_value(cfg, "ring.heater.r_cold_ohm"))
    # heater_tcr releases the heater TCR and heater self ratio.
    if _validation_knows_group(spec, "heater_tcr"):
        design_fields.update(tcr_per_k=_helper_nominal_config_value(cfg, "ring.heater.tcr_per_k"),
                  heater_self_ratio=_helper_nominal_config_value(cfg, "ring.thermal.heater_self_ratio"))
    # p_fsr releases the heater power for one FSR.
    if _validation_knows_group(spec, "p_fsr"):
        design_fields.update(p_fsr_w=_helper_nominal_config_value(cfg, "ring.heater.p_fsr_mw"))
    # supply releases the die heater supply power and current limits.
    if _validation_knows_group(spec, "supply"):
        design_fields.update(supply_power_max_w=_helper_nominal_config_value(cfg, "array.heater_total_power_max_w"),
                  supply_current_max_a=_helper_nominal_config_value(cfg, "array.heater_supply_current_max_a"))
    # q_loaded releases the loaded quality factor.
    if _validation_knows_group(spec, "q_loaded"):
        design_fields.update(q_loaded=_helper_nominal_config_value(cfg, "ring.optics.q_loaded"))
    # fsr releases the FSR and its declared range.
    if _validation_knows_group(spec, "fsr"):
        design_fields.update(fsr_hz=_helper_nominal_config_value(cfg, "ring.optics.fsr_thz"), fsr_range_hz=_helper_range_si(cfg,
            "ring.optics.fsr_thz"))
    # offset releases the design resonance offset and its reference temperature.
    if _validation_knows_group(spec, "offset"):
        design_fields.update(offset_m=_helper_nominal_config_value(cfg, "ring.optics.resonance_offset_nm"),
                  offset_ref_temp_k=_helper_nominal_config_value(cfg, "ring.optics.resonance_offset_ref_temp_c"))
    # dlambda_dt releases the thermo-optic tuning s0 and its curvature beta.
    if _validation_knows_group(spec, "dlambda_dt"):
        design_fields.update(s0_m_per_k=_helper_nominal_config_value(cfg, "ring.thermal.dlambda_dt_pm_per_k"),
                  beta_per_k=_helper_nominal_config_value(cfg, "ring.thermal.dlambda_dt_beta_per_k"))
    # monitor releases the monitor responsivity and ADC full scale.
    if _validation_knows_group(spec, "monitor"):
        design_fields.update(responsivity_a_per_w=_helper_nominal_config_value(cfg, "ring.monitor.responsivity_a_per_w"),
                  adc_full_scale_a=_helper_nominal_config_value(cfg, "ring.monitor.adc_full_scale_ua"))
    design = NominalDesign(**design_fields)
    # heater-resistor droop y = TCR * heater_self_ratio * Z, Z = FSR / (s0 P_FSR) (first-order inversion of R2)
    if (design.tcr_per_k is not None and design.heater_self_ratio is not None and design.p_fsr_w and design.physics_fsr_m is not None
            and design.s0_m_per_k):
        # Z = FSR_lambda / (s0 * P_FSR) is the heater thermal resistance in kelvin per watt.
        thermal_resistance_k_per_w = design.physics_fsr_m / (design.s0_m_per_k * design.p_fsr_w)
        design = NominalDesign(**{**design.__dict__,
            "y_per_w": design.tcr_per_k * design.heater_self_ratio * thermal_resistance_k_per_w})
    return design


# 2. nominal heater model
# return q for w=(code/code_max)^q — two for voltage/current, one for power.
def helper_drive_exponent(
    law: str | None,  # law = driver law (1) - voltage, current, power, or None when unknown - type str or None
    default: int = 2,  # default = exponent (1) - q used for a missing or unrecognized law - type int
) -> int:  # return = q (1) - exponent of the drive coordinate w = (code / code_max)^q - type int
    # a missing or unrecognized law uses the default exponent.
    return _DRIVE_EXPONENT_OF_LAW.get(law, default) if law is not None else default
