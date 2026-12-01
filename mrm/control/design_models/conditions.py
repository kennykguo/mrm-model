# Describe the operating point, optics and input traffic for controller design.
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from numpy.typing import ArrayLike

import numpy as np

from mrm.control.design_models.knowledge import (
    _helper_config_si_value,
    _helper_model_config,
)


# operating point and conditions
# select the target and operating conditions for linearization.
# ring chooses the single-ring model.
# detuning_m is delta=lambda_res-lambda_line in m, scalar or (N,).
# None selects the nominal OMA-optimal stable detuning.
# detuning_frac_of_peak can instead specify a stable-side drop-power fraction in (0, 1), a target hyperparameter.
# explicit detuning_m takes precedence.
# t_base_k defaults to scenario ambient, then 298.15 K.
# bias_v defaults to scenario bias, then reference bias.
# ones_density and transition_density set data activity.
# missing transition density uses config, then 2*p*(1-p).
# laser_power_scale multiplies all nominal line powers.
# pga_select selects monitor gain.
@dataclass(frozen=True)
class OperatingPoint:
    ring: int = 0
    detuning_m: float | Sequence[float] | None = None
    detuning_frac_of_peak: float | None = None
    t_base_k: float | None = None
    bias_v: float | None = None
    ones_density: float = 0.5
    transition_density: float | None = None
    laser_power_scale: float = 1.0
    pga_select: int = 0


# Operating conditions of one world for the static solve (SI units).
# lam_m (L,) m - line wavelengths.
# p_chip_w (L,) W - chip input power per line.
# t_base_k K - base temperature.
# v_lo, v_hi (N,) V - the NRZ junction levels (reverse bias).
# rho (N,) - ones density.
# transition_density (N,).
# aggressor_w (A,) W - aggressor power, held at DC.
# data_enable (N,).
# t_extra_obs_k (O,) K - an additive temperature at every thermal observer (for example the non-steady part of a disturbance).
@dataclass(frozen=True)
class Conditions:
    lam_m: np.ndarray
    p_chip_w: np.ndarray
    t_base_k: float
    v_lo: np.ndarray
    v_hi: np.ndarray
    rho: np.ndarray
    transition_density: np.ndarray
    aggressor_w: np.ndarray | None = None
    data_enable: np.ndarray | None = None
    t_extra_obs_k: np.ndarray | None = None


# nominal conditions describe world b's laser grid, power, ambient, bias, and data statistics.
# laser input includes pp.laser and chip input transmission.
# ambient comes from op.t_base_k or scenario.ambient_c.
# bias comes from op.bias_v, scenario.bias_v, or the reference bias.
# nrz_levels_row maps bias and datapath.swing_pp_v to the two data levels.
# data statistics come from op.
def assembly_conditions_from_config(
    pp: Any,  # pp = device (mixed units) - realized optical, electrical and layout parameters of the bank - type PlantParams
    b: int = 0,  # b = world (1) - zero-based realization index - type int
    *,
    cfg: Any = None,  # cfg = design (mixed units) - nominal view, Config, or None to use only op and pp - type Any
    op: OperatingPoint | None = None,  # op = operating point (mixed units) - ambient, bias and data statistics, or None for the defaults - type OperatingPoint or None
) -> Conditions:  # return = conditions (SI units) - line wavelengths and powers, base temperature, NRZ levels and data statistics of world b - type Conditions
    cfg = _helper_model_config(cfg)
    from mrm.plant import electrical
    from mrm.units import C0
    # a missing operating point uses the OperatingPoint defaults.
    op = OperatingPoint() if op is None else op
    N, L = int(pp.n_rings), int(pp.n_lines)
    # lambda = c / f for each laser line of world b.
    line_wavelengths_m = C0 / np.asarray(pp.laser.line_freq_hz, float)[b]
    # laser input includes pp.laser and chip input transmission, scaled by laser_power_scale, and a single transmission applies to every world.
    chip_powers_w = np.asarray(pp.laser.power_w, float)[b] * float(np.asarray(pp.laser.input_transmission,
        float).reshape(-1)[
        b if np.size(pp.laser.input_transmission) > 1 else 0]) * float(op.laser_power_scale)
    # ambient comes from op.t_base_k or scenario.ambient_c, then 298.15 K.
    t_base = op.t_base_k if op.t_base_k is not None else _helper_config_si_value(cfg, "scenario.ambient_c", 298.15)
    # bias comes from op.bias_v, scenario.bias_v, or the reference bias.
    bias_v = op.bias_v if op.bias_v is not None else _helper_config_si_value(cfg, "scenario.bias_v", None)
    # without an operating-point or scenario bias, use the reference bias.
    if bias_v is None:
        bias_v = float(np.asarray(pp.optics.bias_ref_v, float).reshape(-1)[0])
    # a per-world swing selects world b, and a scalar swing applies to every ring.
    swing = np.broadcast_to(np.asarray(pp.datapath.swing_pp_v, float)[b] if np.ndim(pp.datapath.swing_pp_v) > 0
                            else float(pp.datapath.swing_pp_v), (N,)).astype(float)
    # a single level convention applies to every world.
    level_convention = int(np.asarray(pp.datapath.level_convention).reshape(-1)[b if np.size(pp.datapath.level_convention) > 1
                                                                        else 0])
    # nrz_levels_row maps bias and datapath.swing_pp_v to the two data levels.
    v_lo, v_hi, level_flags = np.zeros(N), np.zeros(N), np.zeros(N, np.int8)
    electrical.physics_binary_voltage_levels_row(np.full(N, float(bias_v)), np.ascontiguousarray(swing), level_convention,
                              electrical.JUNCTION_GRID_V_MIN, electrical.JUNCTION_GRID_V_MAX, v_lo, v_hi, level_flags)
    # data statistics come from op.
    rho = np.full(N, float(op.ones_density))
    transition_density = op.transition_density
    # missing transition density uses config, then 2*p*(1-p).
    if transition_density is None:
        transition_density = _helper_config_si_value(cfg, "datapath.transition_density", None)
    # the configuration may also leave the transition density unset.
    if transition_density is None:
        # use 2*p*(1-p) with ones density p.
        transition_density = 2.0 * op.ones_density * (1.0 - op.ones_density)
    # every ring shares the operating point's ones and transition densities.
    return Conditions(lam_m=np.ascontiguousarray(line_wavelengths_m), p_chip_w=np.ascontiguousarray(chip_powers_w),
        t_base_k=float(t_base),
                      v_lo=v_lo, v_hi=v_hi, rho=rho, transition_density=np.full(N, float(transition_density)))


# static laws of the bank (resonance, optics, data heat)
# the plant's PhaseParams of `pp` (cached on `pp` when it allows a new attribute).
def _cache_phase_parameters(
    pp: Any,  # pp = device (mixed units) - realized optical, electrical and layout parameters of the bank - type PlantParams
) -> Any:  # return = phase parameters (mixed units) - per-ring phase-law parameters and junction tables of every world - type PhaseParams
    from mrm.plant import phase
    cache = getattr(pp, "_control_phase_params", None)
    # the parameters are packed on first use and reused afterwards.
    if cache is None:
        cache = phase.PhaseParams.packing_ring_phase_parameters(pp)
        # store the packed parameters on pp when it allows a new attribute.
        try:
            object.__setattr__(pp, "_control_phase_params", cache)
        except Exception:      # noqa: BLE001 - a frozen object without __dict__: recompute each time
            # an object that refuses the attribute is repacked on each call.
            pass
    return cache


# delta = lambda_res - lambda_line (N,) m for ring temperatures t_ring_k (N,) - lambda_res is the mean of the two
# NRZ levels' resonances (mrm.plant.phase eq. 1), lambda_line the ring's assigned line (`layout.ring_to_line`).
def physics_resonance_detuning_m(
    pp: Any,  # pp = device (mixed units) - realized optical, electrical and layout parameters of the bank - type PlantParams
    b: int,  # b = world (1) - zero-based realization index - type int
    t_ring_k: ArrayLike,  # t_ring_k = T_ring (K) - ring temperatures, scalar or one entry per ring - type ArrayLike
    cond: Conditions,  # cond = conditions (SI units) - line wavelengths and NRZ junction levels - type Conditions
    line_of_ring: ArrayLike | None = None,  # line_of_ring = line (1) - assigned line of each ring, or None for layout.ring_to_line - type ArrayLike or None
) -> np.ndarray:  # return = delta (m) - lambda_res - lambda_line of each ring, length ring count - type float ndarray
    from mrm.plant import phase
    # P is the packed phase-law parameter set of the bank.
    P = _cache_phase_parameters(pp)
    rp = P.ring[b]
    # r is the junction-table row used by world b.
    r = P.helper_junction_table_row(b)
    # N is the ring count.
    N = rp.shape[0]
    # t is the ring temperature broadcast to one entry per ring.
    t = np.ascontiguousarray(np.broadcast_to(np.asarray(t_ring_k, float), (N,)))
    sh = np.zeros((2, N))
    # evaluate the resonance shift at each of the two NRZ junction levels.
    for lv, v in enumerate((cond.v_lo, cond.v_hi)):
        fal, cj, rs, fl = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N, np.int8)
        phase.physics_evaluate_ring_resonance_shifts(rp, t, np.ascontiguousarray(v, dtype=float), P.grid, P.dneff[r], P.alpha_fca[r],
                                  P.capacitance[r], P.r_series[r], sh[lv], fal, cj, rs, fl)
    # the assigned line comes from layout.ring_to_line unless the caller supplies one.
    line = np.asarray(pp.layout.ring_to_line if line_of_ring is None else line_of_ring, np.int64).reshape(-1)
    # delta = lambda_res - lambda_line, with lambda_res the cold resonance plus the mean shift of the two NRZ levels.
    return rp[:, phase.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH] + sh.mean(axis=0) - cond.lam_m[line]


# Ring temperatures (N,) that put every ring at the detuning target (N,) m (Newton on the smooth R1 law).
def _solver_ring_temperature_for_detuning(
    pp: Any,  # pp = device (mixed units) - realized optical, electrical and layout parameters of the bank - type PlantParams
    b: int,  # b = world (1) - zero-based realization index - type int
    target_m: ArrayLike,  # target_m = delta (m) - detuning target, scalar or one entry per ring - type ArrayLike
    cond: Conditions,  # cond = conditions (SI units) - line wavelengths and NRZ junction levels - type Conditions
    t0: ArrayLike | None = None,  # t0 = T_start (K) - Newton starting temperatures, or None for 400 K - type ArrayLike or None
) -> np.ndarray:  # return = T_ring (K) - ring temperatures that reach the detuning target, length ring count - type float ndarray
    N = int(pp.n_rings)
    target_detuning = np.broadcast_to(np.asarray(target_m, float), (N,))
    # Newton starts from 400 K unless the caller supplies a start.
    t = np.full(N, 400.0) if t0 is None else np.array(t0, float)
    # Newton on the smooth R1 law, for at most 50 iterations.
    for _ in range(50):
        # detuning error at the current temperatures.
        detuning_error = physics_resonance_detuning_m(pp, b, t, cond) - target_detuning
        # central difference d(delta)/dT with a 0.01 K step on each side.
        d_detuning_dtemp_m_per_k = (
            physics_resonance_detuning_m(pp, b, t + 1e-2, cond) - physics_resonance_detuning_m(pp, b, t - 1e-2, cond)
        ) / 2e-2
        # Newton step dT = error / (d(delta)/dT).
        temp_step_k = detuning_error / d_detuning_dtemp_m_per_k
        t = t - temp_step_k
        # a largest step below 1e-10 K ends the iteration.
        if np.max(np.abs(temp_step_k)) < 1e-10:
            break
    return t


# exact bus optics of world b at ring/heater temperatures (N,) - returns (BusResult, rs (N,) ohm, cj_eff (N,) F).
# Uses mrm.plant.phase.physics_evaluate_ring_optical_inputs and mrm.plant.optics.physics_propagate_bus_spectrum (NRZ-averaged with cond.rho, bus segment loss from mrm.plant.phase.physics_bus_segment_power_transmission), the same laws as the plant tick.
def physics_bank_optics(
    pp: Any,  # pp = device (mixed units) - realized optical, electrical and layout parameters of the bank - type PlantParams
    b: int,  # b = world (1) - zero-based realization index - type int
    t_ring_k: ArrayLike,  # t_ring_k = T_ring (K) - ring temperatures, one entry per ring - type ArrayLike
    t_heater_k: ArrayLike,  # t_heater_k = T_heater (K) - heater temperatures, one entry per ring - type ArrayLike
    cond: Conditions,  # cond = conditions (SI units) - line wavelengths and powers, NRZ levels and ones density - type Conditions
    lam_m: ArrayLike | None = None,  # lam_m = lambda (m) - line wavelengths, or None for cond.lam_m - type ArrayLike or None
) -> tuple[
    Any,  # return[0] = bus (W) - propagated bus spectrum with drop, through and absorbed powers - type BusResult
    np.ndarray,  # return[1] = rs (ohm) - series resistance averaged over the two NRZ levels, length ring count - type float ndarray
    np.ndarray,  # return[2] = cj_eff (F) - effective swing capacitance of each ring, length ring count - type float ndarray
]:
    from mrm.plant import electrical, optics, phase
    # P is the packed phase-law parameter set of the bank.
    P = _cache_phase_parameters(pp)
    rp = P.ring[b]
    # r is the junction-table row used by world b.
    r = P.helper_junction_table_row(b)
    # N is the ring count.
    N = rp.shape[0]
    # lines default to the condition wavelengths unless lam_m overrides them.
    lam = np.ascontiguousarray(cond.lam_m if lam_m is None else lam_m, dtype=float)
    # L is the line count.
    L = lam.shape[0]
    optical_fields = {n: np.zeros((N, L)) for n in ("phi0", "phi1", "a0", "a1", "e0", "e1", "k2t", "k2d", "trt")}
    sh, cj, rs, fl = np.zeros((N, 2)), np.zeros((N, 2)), np.zeros((N, 2)), np.zeros(N, np.int8)
    phase.physics_evaluate_ring_optical_inputs(rp, lam, np.ascontiguousarray(t_ring_k, dtype=float),
                          np.ascontiguousarray(t_heater_k, dtype=float), np.ascontiguousarray(cond.v_lo, dtype=float),
                          np.ascontiguousarray(cond.v_hi, dtype=float), P.grid, P.dneff[r], P.alpha_fca[r],
                          P.capacitance[r], P.r_series[r], optical_fields["phi0"], optical_fields["phi1"],
                              optical_fields["a0"], optical_fields["a1"], optical_fields["e0"], optical_fields["e1"],
                          optical_fields["k2t"], optical_fields["k2d"], optical_fields["trt"], sh, cj, rs, fl)
    rb = np.asarray(pp.optics.backscatter_rb)[b]
    bus_t2 = phase.physics_bus_segment_power_transmission(pp)[b]          # bus segment loss between rings (phase equation 6)
    # propagate the NRZ-averaged bus spectrum, passing an all-zero backscatter as None, the bus solver's default.
    bus_result = optics.physics_propagate_bus_spectrum(np.ascontiguousarray(cond.p_chip_w, dtype=float), optical_fields["phi0"],
        optical_fields["k2t"], optical_fields["k2d"],
                               optical_fields["a0"], optical_fields["trt"], optical_fields["e0"],
                                   bus_order=np.asarray(pp.layout.bus_order, np.int64),
                               bus_t2=bus_t2, rb=rb if np.any(rb != 0) else None,
                               nrz={"p1": np.ascontiguousarray(cond.rho, dtype=float), "phi1": optical_fields["phi1"],
                                    "a1": optical_fields["a1"], "eta1": optical_fields["e1"]},
                               )
    swing_capacitance_f = np.zeros(N)
    electrical.physics_effective_swing_capacitance_row(np.ascontiguousarray(cond.v_lo, dtype=float),
                                              np.ascontiguousarray(cond.v_hi, dtype=float), P.grid, P.capacitance[r],
                                              np.ascontiguousarray(rp[:, phase.RING_PARAMETER_COLUMN_JUNCTION_FILL_FRACTION]),
                                              np.ascontiguousarray(rp[:, phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH]), swing_capacitance_f)
    # rs = (rs_lo + rs_hi) / 2 averages the series resistance over the two NRZ levels.
    return (
        bus_result,
        0.5 * (rs[:, 0] + rs[:, 1]),
        swing_capacitance_f,
    )


# expand the selected driver parameter to one contiguous entry per ring for the heat kernel.
def _packing_driver_ring_row(
    values: np.ndarray,  # values = field (field units) - shared scalar, ring row or batch of driver values - type array-like broadcast to ring count
    world: int,  # world = b (1) - selected parameter realization - type int scalar
    batch: int,  # batch = worlds (1) - number of parameter realizations - type int scalar
    n_rings: int,  # n_rings = rings (1) - number of entries expected by the switching heat kernel - type int scalar
) -> np.ndarray:  # return = row (field units) - driver setting supplied to each ring - type float64 ndarray of length n_rings
    field = np.asarray(values, float)
    # multidimensional fields and full multiworld vectors carry a leading world axis.
    if field.ndim > 1 or (field.ndim == 1 and field.shape[0] == batch and batch > 1):
        field = field[world]
    # flatten the selected ring row and replicate a shared value across the bank.
    return np.ascontiguousarray(np.broadcast_to(field.reshape(-1), (n_rings,)), dtype=float)


# Data-activity heat of world b (N,) - (junction power W, driver power W), from the NRZ swing and the transition density (`electrical.physics_switching_heat_row`).
def _physics_data_heat(
    pp: Any,  # pp = device (mixed units) - realized optical, electrical and layout parameters of the bank - type PlantParams
    b: int,  # b = world (1) - zero-based realization index - type int
    cond: Conditions,  # cond = conditions (SI units) - NRZ levels, transition density and data enable - type Conditions
    rs: ArrayLike,  # rs = R_s (ohm) - series resistance of each ring, one entry per ring - type ArrayLike
    c_eff: ArrayLike,  # c_eff = C_eff (F) - effective swing capacitance of each ring, one entry per ring - type ArrayLike
) -> tuple[
    np.ndarray,  # return[0] = P_J (W) - junction heat from data transitions, length ring count - type float ndarray
    np.ndarray,  # return[1] = P_drv (W) - driver heat, length ring count - type float ndarray
]:
    from mrm.plant import electrical
    # N is the ring count.
    N = int(pp.n_rings)
    datapath = pp.datapath
    junction_power_w, driver_power_w = np.zeros(N), np.zeros(N)
    # without a data_enable mask every ring carries data.
    data_enable = np.ones(N) if cond.data_enable is None else np.asarray(cond.data_enable, float)

    # switching heat from swing V_pp = v_hi - v_lo, without the driver share of switched-load heat (add_load_share = 0).
    electrical.physics_switching_heat_row(np.ascontiguousarray(c_eff), np.ascontiguousarray(cond.v_hi - cond.v_lo),
                                      float(np.asarray(datapath.bitrate_hz, float).reshape(int(pp.batch), -1)[b, 0]),
                                      np.ascontiguousarray(cond.transition_density, dtype=float), data_enable,
                                      np.ascontiguousarray(rs, dtype=float),
                                          _packing_driver_ring_row(datapath.driver_output_resistance_ohm[b], b, int(pp.batch), N),
                                      _packing_driver_ring_row(datapath.driver_static_power_w[b], b, int(pp.batch), N),
                                          _packing_driver_ring_row(datapath.driver_energy_per_transition_j[b], b, int(pp.batch), N), 0,
                                      junction_power_w, driver_power_w)
    # the kernel filled both heat rows in place.
    return (
        junction_power_w,
        driver_power_w,
    )
