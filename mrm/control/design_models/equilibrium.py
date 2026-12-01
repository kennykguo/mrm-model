# Solve the steady heater and optical response at one design point.
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any
from numpy.typing import ArrayLike
from functools import partial
from mrm.params.realization.properties import PlantParams

import numpy as np

from mrm.control.design_models.conditions import (
    Conditions,
    OperatingPoint,
    _physics_data_heat,
    _solver_ring_temperature_for_detuning,
    physics_bank_optics,
    assembly_conditions_from_config,
    physics_resonance_detuning_m,
)
from mrm.control.design_models.knowledge import (
    _FD_CODE_STEP,
    _FD_DETUNING_STEP_M,
    _FD_TEMP_STEP_K,
)
from mrm.control.design_models.optical_target import (
    _solver_heater_temperatures,
    _solver_heater_powers,
    _physics_world_thermal_dc_gain,
    solver_oma_optimal_detuning,
)


# expand one world's heater setting to the contiguous per-ring row used by the DAC model.
def _packing_heater_parameter_row(
    values: np.ndarray,  # values = setting (field units) - scalar or world-by-ring heater field - type array-like broadcast to each ring
    world: int,  # world = b (1) - zero-based parameter realization - type int scalar
    n_rings: int,  # n_rings = ring count (rings) - number of heaters in the bank - type int scalar
) -> np.ndarray:  # return = row (field units) - contiguous heater setting for the selected world - type float64 ndarray of length n_rings
    field = np.asarray(values, float)
    # a scalar supplies one common value for every world and ring.
    if field.ndim == 0:
        field = field.reshape(1, 1)
    rows = field.reshape(field.shape[0], -1)
    # a single stored world supplies the nominal parameter for every realization.
    row = rows[world if rows.shape[0] > 1 else 0]
    # the heater law represents unspecified nonfinite parameters by positive infinity.
    row = np.where(np.isfinite(row), row, np.inf)
    return np.ascontiguousarray(np.broadcast_to(row, (n_rings,)), dtype=float)


# estimate absorbed- and dropped-power slopes by perturbing one bank temperature field at a time.
def _physics_optical_temperature_slopes(
    pp: PlantParams,  # pp = device (mixed units) - realized optical and thermal model of the bank - type PlantParams
    b: int,  # b = world (1) - realization index for the optical probes - type int scalar
    cond: Conditions,  # cond = conditions (mixed units) - fixed optical input and electrical operating settings - type Conditions
    ring_temp_k: np.ndarray,  # ring_temp_k = ring temperature (K) - operating temperature of each ring - type ndarray of length ring count
    heater_temp_k: np.ndarray,  # heater_temp_k = heater temperature (K) - operating temperature of each heater - type ndarray of length ring count
    *,
    vary_ring: bool,  # vary_ring = perturb rings (1) - vary ring temperatures if true or heater temperatures otherwise - type bool
) -> tuple[
    np.ndarray,  # return[0] = absorption slope (W/K) - change in each ring's absorbed power for a common temperature increment - type ndarray of length ring count
    np.ndarray,  # return[1] = drop slope (W/K) - change in each ring's dropped power for the same increment - type ndarray of length ring count
]:
    step_k = _FD_TEMP_STEP_K
    upper_ring, lower_ring = ring_temp_k.copy(), ring_temp_k.copy()
    upper_heater, lower_heater = heater_temp_k.copy(), heater_temp_k.copy()
    # ring-temperature probes hold every heater at its operating temperature.
    if vary_ring:
        # displace all rings by the same positive or negative increment.
        upper_ring += step_k
        # the second probe samples the opposite side of the operating point.
        lower_ring -= step_k
    else:
        # heater-temperature probes hold every ring at its operating temperature.
        upper_heater += step_k
        # bracket the operating point symmetrically to cancel first-order truncation error.
        lower_heater -= step_k
    upper = physics_bank_optics(pp, b, upper_ring, upper_heater, cond)[0]
    lower = physics_bank_optics(pp, b, lower_ring, lower_heater, cond)[0]
    # the two optical probes differ by twice the applied temperature increment.
    return (
        (upper.abs_sum - lower.abs_sum) / (2 * step_k),
        (upper.drop_sum - lower.drop_sum) / (2 * step_k),
    )


# heater law
# Ideal-DAC driver law of one world (mrm.plant.electrical) - code -> drive u -> power at a heater temperature.
@dataclass(frozen=True)
class _HeaterLaw:
    law: int
    bits: int
    r0: np.ndarray
    alpha: np.ndarray
    t0: np.ndarray
    v_fs: np.ndarray
    i_fs: np.ndarray
    p_fs: np.ndarray
    v_comp: np.ndarray
    code_min: int
    code_max: int

    # collect world b's driver law, DAC range and per-ring heater parameters.
    @classmethod
    def assembly_from_plant_params(
        cls: type[_HeaterLaw],  # cls = factory (1) - class constructed by this factory - type type[_HeaterLaw]
        pp: PlantParams,  # pp = device (mixed units) - realized heater parameters of the bank - type PlantParams
        b: int = 0,  # b = world (1) - zero-based realization index - type int
    ) -> "_HeaterLaw":  # return = heater law (mixed units) - ideal-DAC driver law of world b with one parameter row per ring - type _HeaterLaw
        h = pp.heater
        N = int(pp.n_rings)

        ring_values = partial(_packing_heater_parameter_row, world=b, n_rings=N)
        # a single driver mode applies to every world.
        return cls(law=int(np.asarray(h.driver_mode).reshape(-1)[b if np.size(h.driver_mode) > 1 else 0]),
                   bits=int(h.dac_bits), r0=ring_values(h.r_cold_ohm), alpha=ring_values(h.tcr_per_k),
                   t0=ring_values(h.r_ref_temp_k), v_fs=ring_values(h.full_scale_v), i_fs=ring_values(h.full_scale_a),
                   p_fs=ring_values(h.full_scale_w), v_comp=ring_values(h.compliance_v), code_min=int(h.code_min),
                   code_max=int(h.code_max))

    # Ideal-DAC drive u (N,) for float codes (linear interpolation between integer codes).
    def physics_dac_drive(
        self: _HeaterLaw,  # self = heater (mixed units) - nominal conversion between command code and electrical heater drive - type _HeaterLaw
        code: ArrayLike,  # code = c (codes) - floating-point heater codes - type ArrayLike
    ) -> np.ndarray:  # return = u (1) - ideal normalized DAC drive, same shape as code - type float ndarray
        from mrm.plant import electrical
        codes = np.asarray(code, float)
        # the lower integer code floor(c), clipped to the DAC range [0, 2^bits - 1].
        lower_codes = np.clip(np.floor(codes), 0, (1 << self.bits) - 1).astype(np.int64)
        # the next integer code, clipped to the same range.
        upper_codes = np.clip(lower_codes + 1, 0, (1 << self.bits) - 1)
        # the fractional position of c between the two integer codes.
        fraction = np.clip(codes - lower_codes, 0.0, 1.0)
        # an ideal DAC has zero bit-weight errors and zero midscale bow.
        bit_errors = np.zeros((1, self.bits))
        bow = np.zeros(1)
        lower_drive, upper_drive = np.zeros(codes.size), np.zeros(codes.size)
        electrical.physics_heater_drive_target_row(np.ascontiguousarray(lower_codes.reshape(-1)), self.bits,
                                    bit_errors, bow, lower_drive)
        electrical.physics_heater_drive_target_row(np.ascontiguousarray(upper_codes.reshape(-1)), self.bits,
                                    bit_errors, bow, upper_drive)
        # linear interpolation u = u_lo + fraction * (u_hi - u_lo) between integer codes.
        return (lower_drive + fraction.reshape(-1) * (upper_drive - lower_drive)).reshape(codes.shape)

    # Heater power (N,) W at float codes (N,) and heater-resistor temperatures (N,) K (g_self = 0).
    def physics_heater_power(
        self: _HeaterLaw,  # self = heater (mixed units) - nominal conversion between command code and electrical heater drive - type _HeaterLaw
        code: ArrayLike,  # code = c (codes) - floating-point heater codes, one entry per ring - type ArrayLike
        t_heater_k: ArrayLike,  # t_heater_k = T_H (K) - heater-resistor temperatures, one entry per ring - type ArrayLike
    ) -> np.ndarray:  # return = P_H (W) - heater power of each ring, length ring count - type float ndarray
        # keep the power from the power and current pair.
        return self.physics_heater_power_and_current(code, t_heater_k)[0]

    # (power W, current A) (N,) at float codes and heater-resistor temperatures (g_self = 0).
    def physics_heater_power_and_current(
        self: _HeaterLaw,  # self = heater (mixed units) - nominal conversion between command code and electrical heater drive - type _HeaterLaw
        code: ArrayLike,  # code = c (codes) - floating-point heater codes, one entry per ring - type ArrayLike
        t_heater_k: ArrayLike,  # t_heater_k = T_H (K) - heater-resistor temperatures, scalar or one entry per ring - type ArrayLike
    ) -> tuple[
        np.ndarray,  # return[0] = P_H (W) - delivered heater power of each ring, length ring count - type float ndarray
        np.ndarray,  # return[1] = I_H (A) - heater current of each ring, length ring count - type float ndarray
    ]:
        from mrm.plant import electrical
        # u is the ideal DAC drive of each ring.
        u = np.ascontiguousarray(np.broadcast_to(self.physics_dac_drive(code), self.r0.shape), dtype=float)
        # n is the ring count.
        n = u.shape[0]
        # the kernel writes power, voltage, current and hot resistance, with zero in-tick self-heating g_self.
        out = [np.zeros(n) for _ in range(4)]
        fl = np.zeros(n, np.int8)
        electrical.solver_heater_power_row(u, self.law, np.ascontiguousarray(np.broadcast_to(t_heater_k, (n,)), dtype=float),
                                    np.zeros(n), self.r0, self.alpha, self.t0, self.v_fs, self.i_fs, self.p_fs,
                                    self.v_comp, out[0], out[1], out[2], out[3], fl)
        # out[0] is the delivered power and out[2] the heater current.
        return (
            out[0],
            out[2],
        )

    # Float codes (N,) giving heater power p_w (N,) at heater temperatures (N,) (bisection - clipped to the code range, where the result is the range end).
    def solver_code_for_power(
        self: _HeaterLaw,  # self = heater (mixed units) - nominal conversion between command code and electrical heater drive - type _HeaterLaw
        p_w: ArrayLike,  # p_w = P_H (W) - target heater power of each ring - type ArrayLike
        t_heater_k: ArrayLike,  # t_heater_k = T_H (K) - heater-resistor temperatures, one entry per ring - type ArrayLike
    ) -> np.ndarray:  # return = c (codes) - floating-point code giving each target power, clipped to the code range - type float ndarray with the shape of p_w
        target_power_w = np.asarray(p_w, float)
        # bisect each ring's code between code_min and code_max.
        lo = np.full(target_power_w.shape, float(self.code_min))
        hi = np.full(target_power_w.shape, float(self.code_max))
        # 60 halvings of the code range.
        for _ in range(60):
            # test the midpoint of each ring's current bracket.
            mid = 0.5 * (lo + hi)
            # a power below the target moves the lower bound up to the midpoint.
            increase_code = self.physics_heater_power(mid, t_heater_k) < target_power_w
            lo = np.where(increase_code, mid, lo)
            hi = np.where(increase_code, hi, mid)
        # return the bracket midpoint.
        return 0.5 * (lo + hi)


# static point
# Steady state of one world's bank at a detuning target, plus the small-signal slopes (all (N,), SI/codes).
# detuning_m - delta = lambda_res - lambda_line.
# t_ring_k, t_heater_k, t_pd_k - observer temperatures.
# heater_power_w uses W, and heater_code is the ideal floating-point DAC code.
# p_abs_w and p_drop_w are absorbed and monitor powers (W).
# p_in_w is bus power arriving at the ring on its own line (W).
# oma_w = |P_out1-P_out0| at that line's bus output (W).
# y_code is the ideal monitor code.
# y_sigma_codes combines one sample's white noise and quantization (code).
# codes_per_w is the monitor gain (code/W).
# s_m_per_k = dlambda_res/dT_R (m/K).
# dpabs_dtr and dpabs_dth are absorption slopes in W/K.
# dpabs_dd is the absorption slope for rigid detuning in W/m.
# dpdrop_dtr, dpdrop_dth, and dpdrop_dd are the corresponding monitor slopes.
# dp_dcode (W/code) holds T_H fixed, and dp_dth_heater (W/K) holds code fixed.
# z_opt_k_per_w and z_heater_k_per_w are DC waveguide-to-ring and heater-to-ring responses (K/W).
# loop_gain_opt = z_opt*dpabs_dtr (1).
# with the heater held, the local thermal equilibrium is stable when loop_gain_opt < 1.
# p_drop_peak_w (drop power with the ring at delta = 0), p_junction_w / p_driver_w (data-activity heat), y_zero_code includes dark current, background, and offset without drop light.
# y_peak_code is the peak monitor reading (code).
# heater_current_a is the driver current (A).
# supply_scale = min(1, sqrt(P_max/sum(P)), I_max/sum(I)) (1).
# a scale below one means the supply cannot deliver the operating point.
@dataclass(frozen=True)
class StaticPoint:
    detuning_m: np.ndarray
    t_ring_k: np.ndarray
    t_heater_k: np.ndarray
    t_pd_k: np.ndarray
    heater_power_w: np.ndarray
    heater_code: np.ndarray
    p_abs_w: np.ndarray
    p_drop_w: np.ndarray
    p_in_w: np.ndarray
    oma_w: np.ndarray
    y_code: np.ndarray
    y_sigma_codes: np.ndarray
    codes_per_w: np.ndarray
    s_m_per_k: np.ndarray
    dpabs_dtr: np.ndarray
    dpabs_dth: np.ndarray
    dpabs_dd: np.ndarray
    dpdrop_dtr: np.ndarray
    dpdrop_dth: np.ndarray
    dpdrop_dd: np.ndarray
    dp_dcode: np.ndarray
    dp_dth_heater: np.ndarray
    z_opt_k_per_w: np.ndarray
    z_heater_k_per_w: np.ndarray
    loop_gain_opt: np.ndarray
    cond: Conditions | None = None
    p_drop_peak_w: np.ndarray | None = None
    p_junction_w: np.ndarray | None = None
    p_driver_w: np.ndarray | None = None
    y_zero_code: np.ndarray | None = None
    y_peak_code: np.ndarray | None = None
    heater_current_a: np.ndarray | None = None
    supply_scale: float = 1.0

    # 1 - Z_opt(0) dP_abs/dT_R - the factor that divides the heater-to-detuning DC gain (self-heating).
    @property
    def physics_selfheat_factor(
        self: StaticPoint,  # self = operating_point (mixed units) - equilibrium temperatures, optical powers and actuator settings for the bank - type StaticPoint
    ) -> np.ndarray:  # return = self-heating factor (1) - 1 - Z_opt(0) dP_abs/dT_R of each ring, length ring count - type float ndarray
        # 1 - Z_opt(0) dP_abs/dT_R divides the heater-to-detuning DC gain.
        return 1.0 - self.loop_gain_opt


# solve one world's bank at target detuning and estimate its small-signal slopes.
# pp is nominal for a controller, or a known world for verification/oracle use.
# cond defaults to assembly_conditions_from_config.
# missing detuning_m uses solver_oma_optimal_detuning.
# 1.
# invert the R1 thermo-optic law to get target ring temperatures.
# 2.
# evaluate NRZ-averaged bus optics, including segment loss and data-activity heating.
# 3.
# solve the N-by-N thermal DC system for heater powers.
# iterate heater temperature when loss depends on it.
# 4.
# invert the ideal DAC/heater law with TCR for float codes.
# report supply droop and range constraints.
# 5.
# convert photocurrent plus dark/background current at PD temperature to monitor codes.
# with_slopes adds finite differences in ring temperature, heater temperature, rigid detuning, and code.
# return StaticPoint.
# its arrays describe every ring, even when linearize later selects only one.
def solver_static_point(
    pp: PlantParams,  # pp = device (mixed units) - nominal or known-world parameters of the bank - type PlantParams
    b: int = 0,  # b = world (1) - zero-based realization index - type int
    detuning_m: ArrayLike | None = None,  # detuning_m = delta (m) - detuning target, scalar or one entry per ring, or None for the OMA-optimal stable detuning - type ArrayLike or None
    *,
    cond: Conditions | None = None,  # cond = conditions (SI units) - applied conditions, or None for those of the configuration - type Conditions or None
    cfg: Any = None,  # cfg = design (mixed units) - nominal view or Config for default conditions, or None - type Any
    op: OperatingPoint | None = None,  # op = operating point (mixed units) - ambient, bias and data statistics for default conditions - type OperatingPoint or None
    pga_select: int = 0,  # pga_select = gain (1) - monitor programmable-gain setting - type int
    with_slopes: bool = True  # with_slopes = slopes (1) - add finite-difference slopes, or NaN slopes when false - type bool
) -> StaticPoint:  # return = static point (mixed units) - steady state and small-signal slopes of every ring - type StaticPoint
    from mrm.plant.sensing import MonitorHw

    N = int(pp.n_rings)
    # cond defaults to assembly_conditions_from_config.
    cond = assembly_conditions_from_config(pp, b, cfg=cfg, op=op) if cond is None else cond
    # missing detuning_m uses solver_oma_optimal_detuning.
    if detuning_m is None:
        detuning_m = solver_oma_optimal_detuning(pp, b, cond=cond)[0]
    target = np.ascontiguousarray(np.broadcast_to(np.asarray(detuning_m, float), (N,)))
    thermal_system = pp.thermal.system
    # invert the R1 thermo-optic law to get target ring temperatures.
    ring_temp_k = _solver_ring_temperature_for_detuning(pp, b, target, cond)
    heater_temp_k = ring_temp_k.copy()
    for _ in range(4):  # the loss may depend on the heater temperature (er_mechanism heater_t_loss)
        optical_response, junction_series_resistance_ohm, effective_junction_capacitance_f = physics_bank_optics(
            pp, b, ring_temp_k, heater_temp_k, cond
        )
        junction_heat_w, driver_heat_w = _physics_data_heat(
            pp, b, cond, junction_series_resistance_ohm, effective_junction_capacitance_f
        )
        heater_power_w, observer_temp_k = _solver_heater_powers(
            pp, b, cond, ring_temp_k, optical_response.abs_sum, junction_heat_w, driver_heat_w
        )
        updated_heater_temp_k = observer_temp_k[thermal_system.heater_obs]
        # a heater temperature change below 1e-9 K ends the iteration.
        if np.max(np.abs(updated_heater_temp_k - heater_temp_k)) < 1e-9:
            heater_temp_k = updated_heater_temp_k
            # the converged temperatures are kept for the final optical evaluation.
            break
        heater_temp_k = updated_heater_temp_k
    optical_response, junction_series_resistance_ohm, effective_junction_capacitance_f = physics_bank_optics(
        pp, b, ring_temp_k, heater_temp_k, cond
    )
    # the photodiode observer temperatures are used when every photodiode has one, otherwise the ring temperatures.
    photodiode_temp_k = (
        observer_temp_k[thermal_system.pd_obs] if np.all(thermal_system.pd_obs >= 0) else ring_temp_k
    )
    # invert the ideal DAC/heater law with TCR for float codes.
    law = _HeaterLaw.assembly_from_plant_params(pp, b)
    code = law.solver_code_for_power(heater_power_w, heater_temp_k)
    commanded_heater_power_w, heater_current_a = law.physics_heater_power_and_current(code, heater_temp_k)
    # report supply droop and range constraints, with an absent supply limit taken as infinite.
    supply_power_limit_w = float(
        np.asarray(getattr(pp.heater, "supply_power_max_w", math.inf), float).reshape(-1)[0]
    )
    supply_current_limit_a = float(
        np.asarray(getattr(pp.heater, "supply_current_max_a", math.inf), float).reshape(-1)[0]
    )
    # sum(P) and sum(I) count only positive heater power and current.
    total_heater_power_w, total_heater_current_a = float(
        np.sum(np.maximum(commanded_heater_power_w, 0.0))
    ), float(np.sum(np.maximum(heater_current_a, 0.0)))
    # supply_scale = min(1, sqrt(P_max/sum(P)), I_max/sum(I)) (1).
    supply_drive_fraction = 1.0
    # a total power above the supply limit reduces the scale.
    if total_heater_power_w > supply_power_limit_w and total_heater_power_w > 0:
        # the power term is sqrt(P_max/sum(P)).
        supply_drive_fraction = min(
            supply_drive_fraction, math.sqrt(supply_power_limit_w / total_heater_power_w)
        )
    # a total current above the supply limit reduces the scale.
    if total_heater_current_a > supply_current_limit_a and total_heater_current_a > 0:
        # the current term is I_max/sum(I).
        supply_drive_fraction = min(supply_drive_fraction, supply_current_limit_a / total_heater_current_a)
    # oma_w = |P_out1-P_out0| at that line's bus output (W).
    line = np.asarray(pp.layout.ring_to_line, np.int64).reshape(-1)
    idx = np.arange(N)
    optical_modulation_amplitude_w = np.abs(
        optical_response.pout1[idx, line] - optical_response.pout0[idx, line]
    )
    # monitor (nominal hardware of this PlantParams - one world)
    monitor_hw = MonitorHw.assembly_monitor_from_plant(pp)
    monitor_world = b if monitor_hw.B > 1 else 0  # world b's row of the monitor hardware
    bus_power_w = optical_response.p_in.sum(axis=1)
    signal_current_a, dark_current_a = monitor_hw.physics_signal_and_dark_currents(
        np.broadcast_to(optical_response.drop_sum, (monitor_hw.B, N)),
        np.broadcast_to(bus_power_w, (monitor_hw.B, N)),
        np.broadcast_to(photodiode_temp_k, (monitor_hw.B, N)),
    )
    monitor_code = monitor_hw.physics_ideal_monitor_code(signal_current_a + dark_current_a, pga_select)[monitor_world]
    monitor_codes_per_w = monitor_hw.physics_optical_to_code_gain(pga_select)[monitor_world]
    monitor_codes_per_a = (monitor_hw.physics_ideal_monitor_code(1.0, pga_select) - monitor_hw.physics_ideal_monitor_code(0.0, pga_select))[
        monitor_world
    ]  # codes per A
    white_sigma_codes = monitor_hw.physics_white_current_noise(signal_current_a, dark_current_a)[monitor_world] * np.abs(
        monitor_codes_per_a
    )  # white noise, codes rms
    monitor_noise_sigma_codes = np.sqrt(
        white_sigma_codes**2 + 1.0 / 12.0
    )  # plus the quantization noise of 1 code - 1/12 code^2
    # z_opt_k_per_w and z_heater_k_per_w are DC waveguide-to-ring and heater-to-ring responses (K/W).
    thermal_dc_gain_k_per_w = _physics_world_thermal_dc_gain(pp, b)
    optical_self_heating_gain_k_per_w = thermal_dc_gain_k_per_w[
        thermal_system.ring_obs, thermal_system.wg_src
    ]
    heater_thermal_gain_k_per_w = thermal_dc_gain_k_per_w[thermal_system.ring_obs, thermal_system.heater_src]
    slope_fields: dict[str, Any] = {}
    # with_slopes adds finite differences in ring temperature, heater temperature, rigid detuning, and code.
    if with_slopes:
        temperature_slopes = partial(
            _physics_optical_temperature_slopes, pp, b, cond, ring_temp_k, heater_temp_k
        )
        d_absorbed_power_d_ring_temp, d_drop_power_d_ring_temp = temperature_slopes(vary_ring=True)
        d_absorbed_power_d_heater_temp, d_drop_power_d_heater_temp = temperature_slopes(vary_ring=False)
        # rigid detuning d - every line moves by -d (ring-own effect - other rings see the same shift of their lines)
        h = _FD_DETUNING_STEP_M
        upper_probe_response = physics_bank_optics(pp, b, ring_temp_k, heater_temp_k, cond, lam_m=cond.lam_m - h)[0]
        lower_probe_response = physics_bank_optics(pp, b, ring_temp_k, heater_temp_k, cond, lam_m=cond.lam_m + h)[0]
        d_absorbed_power_d_detuning = (upper_probe_response.abs_sum - lower_probe_response.abs_sum) / (2 * h)
        d_drop_power_d_detuning = (upper_probe_response.drop_sum - lower_probe_response.drop_sum) / (2 * h)
        # s_m_per_k = dlambda_res/dT_R (m/K) by central difference.
        d_detuning_d_ring_temp = (
            physics_resonance_detuning_m(pp, b, ring_temp_k + _FD_TEMP_STEP_K, cond)
            - physics_resonance_detuning_m(pp, b, ring_temp_k - _FD_TEMP_STEP_K, cond)
        ) / (2 * _FD_TEMP_STEP_K)
        # one-sided at the ends of the code range (a centred step past code_max would read the clipped DAC and halve the slope) - a point beyond the range (solver_code_for_power clipped) keeps the slope at the range end
        upper_probe_code = np.minimum(code + _FD_CODE_STEP, float(law.code_max))
        lower_probe_code = np.maximum(upper_probe_code - 2 * _FD_CODE_STEP, float(law.code_min))
        upper_probe_code = np.minimum(lower_probe_code + 2 * _FD_CODE_STEP, float(law.code_max))
        # dp_dcode (W/code) holds T_H fixed.
        d_heater_power_d_code = (
            law.physics_heater_power(upper_probe_code, heater_temp_k) - law.physics_heater_power(lower_probe_code, heater_temp_k)
        ) / np.maximum(upper_probe_code - lower_probe_code, 1e-12)
        # dp_dth_heater (W/K) holds code fixed.
        d_heater_power_d_heater_temp = (
            law.physics_heater_power(code, heater_temp_k + _FD_TEMP_STEP_K)
            - law.physics_heater_power(code, heater_temp_k - _FD_TEMP_STEP_K)
        ) / (2 * _FD_TEMP_STEP_K)
        # p_drop_peak_w is the drop power with the ring at delta = 0.
        ring_temp_at_peak_k = _solver_ring_temperature_for_detuning(pp, b, np.zeros(N), cond, t0=ring_temp_k)
        peak_drop_power_w = physics_bank_optics(
            pp, b, ring_temp_at_peak_k, _solver_heater_temperatures(pp, b, ring_temp_at_peak_k, cond), cond
        )[0].drop_sum
        # loop_gain_opt = z_opt*dpabs_dtr (1).
        slope_fields = dict(
            s_m_per_k=d_detuning_d_ring_temp,
            dpabs_dtr=d_absorbed_power_d_ring_temp,
            dpabs_dth=d_absorbed_power_d_heater_temp,
            dpabs_dd=d_absorbed_power_d_detuning,
            dpdrop_dtr=d_drop_power_d_ring_temp,
            dpdrop_dth=d_drop_power_d_heater_temp,
            dpdrop_dd=d_drop_power_d_detuning,
            dp_dcode=d_heater_power_d_code,
            dp_dth_heater=d_heater_power_d_heater_temp,
            loop_gain_opt=optical_self_heating_gain_k_per_w * d_absorbed_power_d_ring_temp,
            p_drop_peak_w=peak_drop_power_w,
        )
    else:
        # without slopes every slope field is NaN and the peak drop is not evaluated.
        nan = np.full(N, np.nan)
        slope_fields = dict(
            s_m_per_k=nan,
            dpabs_dtr=nan,
            dpabs_dth=nan,
            dpabs_dd=nan,
            dpdrop_dtr=nan,
            dpdrop_dth=nan,
            dpdrop_dd=nan,
            dp_dcode=nan,
            dp_dth_heater=nan,
            loop_gain_opt=nan,
        )
    # y_zero_code includes dark current, background, and offset without drop light.
    background_photocurrent_a, _ = monitor_hw.physics_signal_and_dark_currents(
        np.zeros((monitor_hw.B, N)),
        np.broadcast_to(bus_power_w, (monitor_hw.B, N)),
        np.broadcast_to(photodiode_temp_k, (monitor_hw.B, N)),
    )
    background_monitor_code = monitor_hw.physics_ideal_monitor_code(background_photocurrent_a + dark_current_a, pga_select)[
        monitor_world
    ]
    # y_peak_code is the peak monitor reading (code), available only with the peak drop power.
    if slope_fields.get("p_drop_peak_w") is not None:
        # y_peak = y_code + codes_per_w * (P_drop_peak - P_drop).
        slope_fields["y_peak_code"] = monitor_code + monitor_codes_per_w * (
            slope_fields["p_drop_peak_w"] - optical_response.drop_sum
        )
    return StaticPoint(
        detuning_m=physics_resonance_detuning_m(pp, b, ring_temp_k, cond),
        t_ring_k=ring_temp_k,
        t_heater_k=heater_temp_k,
        t_pd_k=np.asarray(photodiode_temp_k, float),
        heater_power_w=heater_power_w,
        heater_code=code,
        p_abs_w=optical_response.abs_sum,
        p_drop_w=optical_response.drop_sum,
        p_in_w=optical_response.p_in[idx, line],
        oma_w=optical_modulation_amplitude_w,
        y_code=monitor_code,
        y_sigma_codes=monitor_noise_sigma_codes,
        codes_per_w=monitor_codes_per_w,
        z_opt_k_per_w=optical_self_heating_gain_k_per_w,
        z_heater_k_per_w=heater_thermal_gain_k_per_w,
        cond=cond,
        p_junction_w=junction_heat_w,
        p_driver_w=driver_heat_w,
        y_zero_code=background_monitor_code,
        heater_current_a=heater_current_a,
        supply_scale=supply_drive_fraction,
        **slope_fields
    )
