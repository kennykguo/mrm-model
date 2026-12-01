# Survey the equilibrium heater codes and optical lock points for each device.
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from numpy.typing import ArrayLike

from mrm.sim import kernel
from mrm.sim.lock_conditions import (
    _OPTICS_OUT_KEYS,
    _helper_broadcast_data_state,
    _physics_heater_drive,
    _solver_data_state_heat_balance,
    _solver_heater_code_for_power,
)
from mrm.sim.run_inputs import (
    assembly_run_inputs,
)
from mrm.params.config import Config
from mrm.params.realize import PlantParams


# locked steady state
# static lock survey indexed by ambient, bias, world, and ring.
# ring outputs have shape `(A, V, B, N)`.
# they include target detuning in m, stable and unrestricted relOMA in dB, temperatures in K, powers in W, and codes.
# a missing code is NaN.
# `code_ok` also requires the world to fit its supply.
# `fsr_hop_risk` marks negative power on the original heater-up order.
# `wrong_line_risk` counts foreign-line crossings during heater-up acquisition.
# `order_hopped` marks rings moved to a bluer order in reachable mode.
# `supply_scale` and `supply_limited` have shape `(A, V, B)`.
# the shared drive scale is limited by total power and total current.
# retain requested codes but clear code_ok for the whole bank if that scale is below one.
# `code_range_coverage` is the fraction of ambient/bias points where all rings are reachable per world.
# `bnd4_reloma_variation_db` gives the ambient span of bank-mean relOMA at each bias and world.
# BND-4 asks for less than 1 dB.
@dataclass
class LockedSteadyStateResult:
    ambient_c: np.ndarray
    bias_v: np.ndarray
    detuning_target_m: np.ndarray
    reloma_db: np.ndarray
    reloma_unrestricted_db: np.ndarray
    t_ring_k: np.ndarray
    p_abs_w: np.ndarray
    p_heater_w: np.ndarray
    heater_code: np.ndarray
    code_ok: np.ndarray
    fsr_hop_risk: np.ndarray
    wrong_line_risk: np.ndarray
    code_range_coverage: np.ndarray
    bnd4_reloma_variation_db: np.ndarray
    notes: tuple = ()
    supply_scale: np.ndarray | None = None
    supply_limited: np.ndarray | None = None
    order_hopped: np.ndarray | None = None
    oracle_reloma_bank_db: np.ndarray | None = None


# Average simultaneous ring contrasts in linear power and measure the full ambient swing at each bias.
def packing_survey_contrast(
    relative_modulation: np.ndarray,  # relative_modulation = contrast (1) - through-port modulation over input power, shape (temperatures, biases, worlds, rings) - type np.ndarray
) -> tuple[
    np.ndarray,  # return[0] = bank (dB) - ring-averaged optical contrast at each operating point, shape (temperatures, biases, worlds) - type np.ndarray
    np.ndarray,  # return[1] = span (dB) - largest minus smallest bank contrast over the requested ambient temperatures, shape (biases, worlds) - type np.ndarray
]:
    # Zero optical contrast has a level of minus infinity. A span with both endpoints there is undefined.
    with np.errstate(divide="ignore", invalid="ignore"):
        # Each ring contributes equally to a bank measurement. A missing ring makes its bank mean unavailable.
        bank_db = 10.0 * np.log10(np.mean(relative_modulation, axis=3))
        # The temperature bound requires every requested ambient point at this bias and world.
        span_db = np.max(bank_db, axis=0) - np.min(bank_db, axis=0)
    return (
        bank_db,
        span_db,
    )


# backscatter coefficients of ring n in world b, or None when they are all zero.
# axes - B = worlds, N = rings.
def _helper_ring_backscatter(
    backscatter_rb: np.ndarray,  # backscatter_rb = r_b (1) - complex backscatter of every ring by resonance order, one shared row or one per world - type complex ndarray, shape (B, N, orders) or (1, N, orders)
    b: int,  # b = b (1) - world index - type int scalar
    n: int,  # n = n (1) - ring index - type int scalar
) -> (
    np.ndarray | None  # return = r_b (1) - complex backscatter by resonance order, or None when all are zero - type ndarray, shape (orders,), or None
):
    # a single backscatter row is shared by every world.
    rb = backscatter_rb[b if backscatter_rb.shape[0] > 1 else 0, n]
    # all-zero backscatter is passed to the ring calculation as None.
    return rb if np.any(rb != 0) else None


# survey stable lock targets and their required heater codes without advancing time.
# for each ambient, bias, and world, scan each ring around its line.
# maximize `abs(T1 - T0)` over points with static self-heating gain below one.
# gain is temperature sensitivity times optical thermal resistance times the absorption slope.
# derive the temperature needed for that detuning, evaluate absorbed and data heat, then solve the coupled DC thermal map for all heater powers.
# repeat the scan and heat balance `iterations` times because loss and coupling depend on temperature.
# compute codes after the last iteration using the driver law and solved heater-resistor temperature.
# `ambient_c` defaults to 22 points from 0 to 105 degC.
# `bias_v` defaults to 12 points from 1 to 3.75 V.
# `n_scan` defaults to 301 points spanning plus or minus 1.5 linewidths.
# other loading options follow `assembly_run_inputs`.
# `p_in_w` supplies per-line power at the chip.
# otherwise use realized laser power and input loss.
# each ring also sees preceding locked-ring transmission and bus segment loss.
# check requested codes against the bank supply limits.
# BND-4 studies use the desired ring-input power with those losses accounted for.
# `order='heater_up'` keeps the first order approached from the blue side by heating.
# negative required heater power gives no code and sets hop risk.
# `order='reachable'` moves such rings one order bluer and solves the bank again.
# added crosstalk can force more hops.
# allow at most N + 1 bank solves and retain the original hop-risk mask separately from the final hopped-ring mask.
# `data_state` supplies driver enable, swing scale, transition density, and ones density, each broadcast to `(B, N)`.
# the default is traffic on with nominal swing and balanced ones.
# the operating target always uses traffic on.
# when the given state differs, solve its heat balance again at that detuning.
# its temperatures and powers change while target detuning and relOMA maps stay the traffic-on reference.
# warm starts pass the reset scenario's data state.
# axes - A = ambient temperatures, B = worlds, L = laser lines, N = rings, V = bias voltages.
def solver_locked_steady_state(
    cfg_or_params: Config | PlantParams | str | Path,  # cfg_or_params = device (1) - preset, configuration or realized bank - type Config, PlantParams, str or Path
    *,
    ambient_c: ArrayLike | None = None,  # ambient_c = T_ambient (degC) - ambient temperatures to survey, or None for 22 points from 0 to 105 degC - type array-like of length A, or None
    bias_v: ArrayLike | None = None,  # bias_v = V_bias (V) - DC biases to survey, or None for 12 points from 1 to 3.75 V - type array-like of length V, or None
    batch: int = 1,  # batch = B (worlds) - number of complete banks to realize - type int scalar
    seeds: int | Mapping[str, int] | None = None,  # seeds = seeds (1) - shared or per-source base seeds - type int, mapping or None
    p_in_w: ArrayLike | None = None,  # p_in_w = P_chip (W) - per-line power at the chip, or None for realized laser power and input loss - type array-like, broadcast to (B, L), or None
    n_scan: int = 301,  # n_scan = n_scan (1) - scan points spanning plus or minus 1.5 linewidths - type int scalar
    iterations: int = 4,  # iterations = n_iter (1) - repetitions of the scan and heat balance - type int scalar
    cfg: Config | None = None,  # cfg = settings (1) - unsampled configuration for an already realized device - type Config or None
    uncertainty: str | None = None,  # uncertainty = choice (1) - how to choose uncertain parameter values - type str or None
    variation: str | None = None,  # variation = variation (1) - how to draw manufacturing variation - type str or None
    order: str = "heater_up",  # order = order (1) - 'heater_up' keeps the first order reached by heating, 'reachable' moves rings needing negative heater power one order bluer - type str scalar
    data_state: Mapping[str, Any] | None = None,  # data_state = data_state (1) - driver_enable, swing_scale, transition_density and ones_density, each broadcast to (B, N), or None for traffic on - type Mapping[str, Any] | None
) -> (
    LockedSteadyStateResult  # return = survey (mixed units) - lock targets, relOMA in dB, temperatures in K, powers in W, codes and risk masks on the (A, V, B, N) grid - type LockedSteadyStateResult
):
    from mrm.plant import electrical, optics, phase, thermal
    from mrm.units import C0
    _, plant_params, _ = assembly_run_inputs(cfg_or_params, batch=batch, seeds=seeds, uncertainty=uncertainty,
                           variation=variation, cfg=cfg)
    B, N, L = int(plant_params.batch), int(plant_params.n_rings), int(plant_params.n_lines)
    # `ambient_c` defaults to 22 points from 0 to 105 degC.
    ambient_grid_c = (np.linspace(0.0, 105.0, 22) if ambient_c is None
                      else np.atleast_1d(np.asarray(ambient_c, float)))
    # `bias_v` defaults to 12 points from 1 to 3.75 V.
    bias_grid_v = np.linspace(1.0, 3.75, 12) if bias_v is None else np.atleast_1d(np.asarray(bias_v, float))
    A, V = ambient_grid_c.size, bias_grid_v.size

    # plant data of every world
    thermal_system = plant_params.thermal.system
    phase_params = phase.PhaseParams.packing_ring_phase_parameters(plant_params)
    heater_params = electrical.HeaterDriverParams.assembly_driver_from_plant(plant_params)
    dc_gain = thermal.physics_thermal_dc_gain(thermal_system)                   # (B, O, S) K/W - DC gain from each source to each observer
    ring_obs, heater_obs = thermal_system.ring_obs, thermal_system.heater_obs
    z_self = thermal.physics_self_heating_dc_gain_k_per_w(thermal_system)        # (B, N) K/W - static self-heating impedance of each ring
    line_wavelengths_m = C0 / np.asarray(plant_params.laser.line_freq_hz, float)    # (B, L) line wavelengths, m
    ring_to_line = np.asarray(plant_params.layout.ring_to_line)
    bus_order = np.asarray(plant_params.layout.bus_order)
    # `p_in_w` supplies per-line power at the chip - otherwise use realized laser power and input loss.
    p_chip_w = (np.asarray(plant_params.laser.power_w, float) * np.asarray(plant_params.laser.input_transmission,
        float).reshape(-1, 1)
                if p_in_w is None else np.broadcast_to(np.asarray(p_in_w, float), (B, L)).copy())
    bus_t2 = phase.physics_bus_segment_power_transmission(plant_params)              # (B, N) bus segment before each ring
    swing_pp_v = np.nan_to_num(np.asarray(plant_params.datapath.swing_pp_v, float)) * np.ones((B, N))
    level_convention = np.asarray(plant_params.datapath.level_convention).reshape(-1)
    fwhm_hz = np.asarray(plant_params.optics.fwhm_hz, float)
    transition_density_cfg = np.array([float(np.nan_to_num(plant_params.datapath.transition_density[b, 0], nan=0.5))
                                       for b in range(B)])
    data_arrays = _helper_broadcast_data_state(data_state, B, N, transition_density_cfg)

    # outputs
    # ring outputs hold one entry per ambient, bias, world and ring of the survey grid.
    grid_shape = (A, V, B, N)
    # out keys - det -> detuning_target_m, rel / relu -> reloma (stable / unrestricted, linear), t_ring -> t_ring_k, p_abs -> p_abs_w, p_h -> p_heater_w, code -> heater_code
    out = {k: np.full(grid_shape, np.nan) for k in ("det", "rel", "relu", "t_ring", "p_abs", "p_h", "code")}
    code_ok = np.zeros(grid_shape, bool)
    fsr_hop = np.zeros(grid_shape, bool)
    supply_scale = np.ones((A, V, B))
    hopped_all = np.zeros(grid_shape, bool)
    # only the heater-up and reachable acquisition orders are defined.
    if order not in ("heater_up", "reachable"):
        raise ValueError(f"solve_locked_steady_state order must be 'heater_up' or 'reachable', got {order!r}")
    # `order='reachable'` moves rings that need negative heater power one order bluer.
    reachable = order == "reachable"
    supply_power_max_w = np.broadcast_to(np.asarray(heater_params.supply_power_max_w, float).reshape(-1), (B,))
    supply_current_max_a = np.broadcast_to(np.asarray(heater_params.supply_current_max_a, float).reshape(-1), (B,))
    wrong_line = np.zeros(grid_shape, np.int64)
    scan_fwhm = np.linspace(-1.5, 1.5, int(n_scan))          # scan positions about the resonance, in FWHM
    # per world - rp (N, N_RP) ring parameters (columns phase.RP_*), and the junction table row - the bias grid (V) and the dneff, alpha_fca, capacitance and r_series columns
    phase_rows = []
    # collect each world's ring parameters and junction table row once, before the survey loops.
    for b in range(B):
        i_row =phase_params.helper_junction_table_row(b)
        phase_rows.append((phase_params.ring[b], phase_params.grid, phase_params.dneff[i_row],
                           phase_params.alpha_fca[i_row], phase_params.capacitance[i_row],
                           phase_params.r_series[i_row]))
    driver_src = np.asarray(thermal_system.driver_src)          # (N,) thermal source of each ring's driver (-1 - none)
    junction_src = np.asarray(thermal_system.junction_src)      # (N,) thermal source of each ring's junction (-1 - none)
    # use the same settled field calculation as the plant
    ring_fn = optics.physics_evaluate_exact_ring_response
    backscatter_rb = np.asarray(plant_params.optics.backscatter_rb)

    # the survey - every ambient, bias and world
    for ia, t_amb_c in enumerate(ambient_grid_c):
        # the thermal solve uses the ambient in K.
        t_amb_k = t_amb_c + 273.15
        # scan every bias at this ambient.
        for iv, v_bias in enumerate(bias_grid_v):
            # each world solves its own bank at this ambient and bias.
            for b in range(B):
                rp, v_grid, dneff_tab, alpha_tab, cap_tab, rs_tab = phase_rows[b]
                # junction voltage of the low and high NRZ level (V), and their clip flags
                v_lo, v_hi, nrz_flags = np.zeros(N), np.zeros(N), np.zeros(N, np.int8)
                electrical.physics_binary_voltage_levels_row(np.full(N, v_bias), swing_pp_v[b], int(level_convention[b]),
                                          electrical.JUNCTION_GRID_V_MIN, electrical.JUNCTION_GRID_V_MAX, v_lo, v_hi,
                                          nrz_flags)
                t_ring_k = np.full(N, t_amb_k)
                t_heater_k = np.full(N, t_amb_k)
                # the heater-up order of every ring - the order whose resonance sits blue of (or on) its line at code_min, the first order that a heater-up acquisition reaches.
                # it is kept for every iteration.
                # opt[key] (N, L) - the optics of every ring at every line (_OPTICS_OUT_KEYS).
                # shift (N, 2) - the resonance shift delta of each NRZ level (m - thermo-optic plus junction, mrm.plant.phase equation 1) - c_junction (F) and r_series (ohm) per level - junction_flags (N,).
                optics_outputs = {k: np.zeros((N, L)) for k in _OPTICS_OUT_KEYS}
                shift, c_junction, r_series, junction_flags = (np.zeros((N, 2)), np.zeros((N, 2)), np.zeros((N, 2)),
                                                               np.zeros(N, np.int8))
                phase.physics_evaluate_ring_optical_inputs(rp, np.ascontiguousarray(line_wavelengths_m[b]), t_ring_k, t_heater_k, v_lo, v_hi,
                                      v_grid, dneff_tab, alpha_tab, cap_tab, rs_tab, optics_outputs["phi0"],
                                          optics_outputs["phi1"],
                                      optics_outputs["a0"], optics_outputs["a1"], optics_outputs["e0"],
                                          optics_outputs["e1"], optics_outputs["k2t"], optics_outputs["k2d"],
                                              optics_outputs["trt"],
                                      shift, c_junction, r_series, junction_flags)
                m_up = np.zeros(N, np.int64)                 # the order index each ring locks on
                lam_cold_m = np.zeros(N)                     # the resonance of that order in the cold ring, m
                # find each ring's heater-up order and the cold resonance of that order.
                for n in range(N):
                    l = int(ring_to_line[n])
                    # the order index is the mean round-trip phase of the two levels in whole turns, rounded up.
                    phi_mean =0.5 * (optics_outputs["phi0"][n, l] + optics_outputs["phi1"][n, l])
                    m_up[n] = math.ceil(phi_mean / (2 * math.pi))
                    # exact order-m_up resonance of the cold ring (mean of the two level shifts)
                    lam_cold_m[n] = line_wavelengths_m[b, l] + kernel.physics_resonance_detuning(rp[n],
                        line_wavelengths_m[b, l],
                                                                               0.5 * (shift[n, 0] + shift[n, 1]),
                                                                               float(m_up[n]))
                # 'reachable' - a ring whose lock at the heater-up order needs a negative heater power (fsr_hop_risk - its cold resonance already sits red of the lock point) takes the next order (one FSR bluer, reached by heating), and the whole bank is solved again.
                # every ring that the re-solve pushes below zero (the extra heater power of the hopped rings reaches it through the thermal crosstalk) hops too, until no ring needs a negative power.
                # Heat only adds, so this is the smallest consistent set of hops (at most N + 1 solves).
                shift_cold = shift.copy()
                hopped = np.zeros(N, bool)
                needs_hop = None
                negative = np.zeros(N, bool)
                # allow at most N + 1 bank solves in reachable mode and one bank solve otherwise.
                for attempt in range(N + 1 if reachable else 1):
                    # a repeated solve first hops the rings that the previous solve left at negative heater power.
                    if attempt >= 1:
                        # no ring needs a negative power, so the set of hops is consistent.
                        if not np.any(negative):
                            break
                        hopped |= negative
                        m_up[negative] += 1
                        # recompute the cold resonance of each hopped ring at its new order.
                        for n in np.nonzero(negative)[0]:
                            l = int(ring_to_line[n])
                            # exact order-m_up resonance of the cold ring (mean of the two level shifts)
                            lam_cold_m[n] =line_wavelengths_m[b, l] + kernel.physics_resonance_detuning(
                                rp[n], line_wavelengths_m[b, l], 0.5 * (shift_cold[n, 0] + shift_cold[n, 1]),
                                    float(m_up[n]))
                        # the whole bank is solved again from ambient temperature.
                        t_ring_k = np.full(N, t_amb_k)
                        t_heater_k = np.full(N, t_amb_k)
                    det_m = np.zeros(N)                      # lock detuning of each ring (mean resonance - line), m
                    reloma = np.zeros(N)                     # oracle relOMA over the stable points (linear)
                    reloma_unrestricted = np.zeros(N)                 # ... over every point
                    p_abs_w = np.zeros(N)
                    phi_opt = np.zeros(N)                    # mean phase of each ring's optimum (this iteration)
                    phi_lock = np.zeros(N)                   # ... of the last iteration (the target of det_m)
                    # repeat the scan and heat balance `iterations` times because loss and coupling depend on temperature.
                    for _ in range(max(1, int(iterations))):
                        optics_outputs = {k: np.zeros((N, L)) for k in _OPTICS_OUT_KEYS}
                        shift, c_junction, r_series, junction_flags = (np.zeros((N, 2)), np.zeros((N, 2)),
                                                                       np.zeros((N, 2)), np.zeros(N, np.int8))
                        phase.physics_evaluate_ring_optical_inputs(rp, np.ascontiguousarray(line_wavelengths_m[b]), t_ring_k, t_heater_k,
                            v_lo, v_hi,
                                              v_grid, dneff_tab, alpha_tab, cap_tab, rs_tab, optics_outputs["phi0"],
                                                  optics_outputs["phi1"],
                                              optics_outputs["a0"], optics_outputs["a1"], optics_outputs["e0"],
                                                  optics_outputs["e1"], optics_outputs["k2t"], optics_outputs["k2d"],
                                              optics_outputs["trt"], shift, c_junction, r_series, junction_flags)
                        # d phi / d lambda_res at the shifted coordinate x = lambda_line - shift (mrm.sim.kernel physics_shifted_phase_sensitivity) - 2 pi c t_rt / x^2, rad/m
                        dphi_dlam = 2.0 * math.pi * C0 * optics_outputs["trt"] / (line_wavelengths_m[b][None,
                            :] - shift[:, 0:1]) ** 2
                        p_bus_w = p_chip_w[b].copy()         # (L,) power of each line on the bus at this ring, W
                        t_target_k = np.zeros(N)
                        # steps 1-3, ring by ring in bus order (the light of each line passes the earlier rings first)
                        for q in range(N):
                            n = int(bus_order[q])
                            l = int(ring_to_line[n])
                            p_bus_w *= bus_t2[b, n]                  # the bus segment before this ring
                            fwhm_m = line_wavelengths_m[b, l] ** 2 * fwhm_hz[b, n] / C0
                            dphi = optics_outputs["phi1"][n, l] - optics_outputs["phi0"][n,
                                l]     # phase step between the two levels
                            phi_mean = 0.5 * (optics_outputs["phi0"][n, l] + optics_outputs["phi1"][n, l])
                            m = int(m_up[n])
                            # scan positions about the order-m resonance, converted from linewidths to phase.
                            phi_scan = 2 * math.pi * m + dphi_dlam[n, l] * scan_fwhm * fwhm_m
                            scan0 = ring_fn(phi_scan - 0.5 * dphi, optics_outputs["k2t"][n, l],
                                optics_outputs["k2d"][n, l],
                                            optics_outputs["a0"][n, l], optics_outputs["trt"][n, l], rb=_helper_ring_backscatter(backscatter_rb, b, n))
                            scan1 = ring_fn(phi_scan + 0.5 * dphi, optics_outputs["k2t"][n, l],
                                optics_outputs["k2d"][n, l],
                                            optics_outputs["a1"][n, l], optics_outputs["trt"][n, l], rb=_helper_ring_backscatter(backscatter_rb, b, n))
                            # relOMA at each scan point is abs(T1 - T0) of the two levels' through-port powers.
                            reloma_scan = np.abs(scan1.physics_through_port_power - scan0.physics_through_port_power)
                            # dP_abs / dlambda (W/m) and the thermo-optic slope s(T) = s0 (1 + beta (T - T0)) (m/K)
                            dpabs_dlam = p_bus_w[l] * 0.5 * (optics_outputs["e0"][n, l] * scan0.dloss_dphi
                                                             + optics_outputs["e1"][n,
                                                                 l] * scan1.dloss_dphi) * dphi_dlam[n, l]
                            dlam_dt = rp[n, phase.RING_PARAMETER_COLUMN_THERMAL_TUNING_SLOPE] * (1 + rp[n, phase.RING_PARAMETER_COLUMN_RELATIVE_THERMAL_TUNING_CURVATURE]
                                                            * (t_ring_k[n] - rp[n, phase.RING_PARAMETER_COLUMN_TUNING_EXPANSION_TEMPERATURE]))
                            # gain is temperature sensitivity times optical thermal resistance times the absorption slope.
                            # a point is stable when its static self-heating gain is below one.
                            stable = z_self[b, n] * dlam_dt * dpabs_dlam < 1.0
                            i_best_any = int(np.argmax(reloma_scan))
                            # maximize abs(T1 - T0) over the stable points only.
                            i_best = int(np.argmax(np.where(stable, reloma_scan, -1.0)))
                            reloma_unrestricted[n] = reloma_scan[i_best_any]
                            # a ring without any stable scan point has zero stable relOMA.
                            reloma[n] = reloma_scan[i_best] if stable[i_best] else 0.0
                            # refine the optimum by the parabola through it and its stable neighbours (the grid step is 0.01 FWHM, ~3 pm), and evaluate the ring there
                            x_best = scan_fwhm[i_best]
                            # the parabola needs a stable interior optimum with stable neighbours on both sides.
                            if (0 < i_best < scan_fwhm.size - 1 and stable[i_best - 1] and stable[i_best]
                                    and stable[i_best + 1]):
                                # the second difference of the three values is the parabola's curvature.
                                curvature = reloma_scan[i_best - 1] - 2.0 * reloma_scan[i_best] + reloma_scan[i_best + 1]
                                # a negative curvature gives the parabola a maximum.
                                if curvature < 0.0:
                                    # move to the parabola vertex, limited to half a grid step on either side.
                                    x_best = x_best + min(max(0.5 * (reloma_scan[i_best - 1] - reloma_scan[i_best + 1])
                                                              / curvature, -0.5), 0.5) * (scan_fwhm[1] - scan_fwhm[0])
                            # convert the refined optimum from linewidths to phase on order m.
                            phi_best = 2 * math.pi * m + dphi_dlam[n, l] * x_best * fwhm_m
                            phi_opt[n] = phi_best
                            best0 = ring_fn(np.array([phi_best - 0.5 * dphi]), optics_outputs["k2t"][n, l],
                                optics_outputs["k2d"][n, l],
                                            optics_outputs["a0"][n, l], optics_outputs["trt"][n, l], rb=_helper_ring_backscatter(backscatter_rb, b, n))
                            best1 = ring_fn(np.array([phi_best + 0.5 * dphi]), optics_outputs["k2t"][n, l],
                                optics_outputs["k2d"][n, l],
                                            optics_outputs["a1"][n, l], optics_outputs["trt"][n, l], rb=_helper_ring_backscatter(backscatter_rb, b, n))
                            # the optimum's exact detuning (order-m resonance minus line, mrm.sim.kernel solver_cold_phase_coordinate) - x_m - x(phase / 2 pi)
                            x_m = kernel.solver_cold_phase_coordinate(rp[n], line_wavelengths_m[b, l] - 0.5 * (shift[n,
                                0] + shift[n, 1]),
                                                         float(m))
                            det_m[n] = x_m - kernel.solver_cold_phase_coordinate(rp[n], x_m, phi_best / (2 * math.pi))
                            # data averaged with ones density 0.5 - each level contributes half the absorbed power.
                            p_abs_w[n] =p_bus_w[l] * 0.5 * (optics_outputs["e0"][n, l] * float(best0.p_loss[0])
                                                             + optics_outputs["e1"][n, l] * float(best1.p_loss[0]))
                            # step 2 - find the temperature that puts mean resonance at det_m.
                            # d_now is the current mean detuning of the phase model's order-m resonance.
                            # invert the thermal tuning law locally using the slope at the current temperature.
                            d_now = kernel.physics_resonance_detuning(rp[n], line_wavelengths_m[b, l], 0.5 * (shift[n,
                                0] + shift[n, 1]),
                                                              float(m))
                            t_target_k[n] = t_ring_k[n] + (det_m[n] - d_now) / dlam_dt
                            thru_mean = 0.5 * (float(best0.physics_through_port_power[0]) + float(best1.physics_through_port_power[0]))
                            p_bus_w[l] *= thru_mean                  # the lock point passes this much of its own line
                        # solve T_target - T_ambient = G_heater*P_heater + G_other*P_other.
                        # include every ring so the solve accounts for thermal crosstalk.
                        src_w = np.zeros(thermal_system.helper_source_count)
                        src_w[thermal_system.wg_src] = p_abs_w
                        p_junction_w, p_driver_w = np.zeros(N), np.zeros(N)
                        # evaluate the traffic-on data heat with the configured transition density.
                        r_series_mean = 0.5 * (r_series[:, 0] + r_series[:, 1])
                        c_swing = np.zeros(N)
                        electrical.physics_effective_swing_capacitance_row(v_lo, v_hi, v_grid, cap_tab, rp[:, phase.RING_PARAMETER_COLUMN_JUNCTION_FILL_FRACTION],
                                                                  rp[:, phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH], c_swing)
                        electrical.physics_switching_heat_row(
                            c_swing, v_hi - v_lo, float(np.nan_to_num(plant_params.datapath.bitrate_hz[b, 0])),
                            np.full(N, float(np.nan_to_num(plant_params.datapath.transition_density[b, 0], nan=0.5))),
                            np.ones(N), r_series_mean,
                            np.nan_to_num(np.asarray(plant_params.datapath.driver_output_resistance_ohm[b])),
                            np.nan_to_num(np.asarray(plant_params.datapath.driver_static_power_w[b])),
                            np.nan_to_num(np.asarray(plant_params.datapath.driver_energy_per_transition_j[b])),
                            0, p_junction_w, p_driver_w)
                        # place each ring's junction and driver heat on its thermal source.
                        for n in range(N):
                            # a junction source index of -1 means the ring has no junction heat source.
                            if junction_src.size > n and junction_src[n] >= 0:
                                src_w[junction_src[n]] = p_junction_w[n]
                            # a driver source index of -1 means the ring has no driver heat source.
                            if driver_src.size > n and driver_src[n] >= 0:
                                src_w[driver_src[n]] = p_driver_w[n]
                        # a single thermal gain row is shared by every world.
                        gain_b = dc_gain[b if dc_gain.shape[0] > 1 else 0]
                        dt_heater_k =t_target_k - t_amb_k - gain_b[ring_obs] @ src_w     # rise the heaters must add
                        z_heater = gain_b[np.ix_(ring_obs, thermal_system.heater_src)]       # heater -> ring, K/W
                        p_heater_w = np.linalg.solve(z_heater, dt_heater_k)
                        src_w[thermal_system.heater_src] = p_heater_w
                        # the DC thermal map gives every observer temperature from all source powers.
                        t_obs_k = t_amb_k + gain_b @ src_w
                        t_ring_k = t_obs_k[ring_obs]
                        t_heater_k = t_obs_k[heater_obs]
                        # the optimum of the last iteration is the target of det_m.
                        phi_lock[:] = phi_opt
                    # when the given state differs, solve its heat balance again at that detuning.
                    if data_arrays["differs"][b]:
                        # the bank in the data state of the start (data_state) - the same target detuning (the traffic-on operating point, mean phase phi_lock), the heat balance of that state
                        p_abs_w, p_heater_w, t_ring_k, t_heater_k = _solver_data_state_heat_balance(
                            data_arrays, b, N, L, v_bias, swing_pp_v[b], int(level_convention[b]), rp, v_grid,
                            dneff_tab, alpha_tab, cap_tab, rs_tab, line_wavelengths_m[b], t_amb_k, t_ring_k,
                                t_heater_k, det_m,
                            phi_lock, m_up, bus_order, ring_to_line, bus_t2[b], p_chip_w[b], ring_fn,
                            functools.partial(_helper_ring_backscatter, backscatter_rb, b), thermal_system, dc_gain[b if dc_gain.shape[0] > 1 else 0],
                            ring_obs, heater_obs, junction_src, driver_src, plant_params, max(1, int(iterations)))
                    # negative required heater power gives no code and sets hop risk.
                    negative = p_heater_w < 0
                    # retain the original hop-risk mask separately from the final hopped-ring mask.
                    if attempt == 0:
                        needs_hop = negative
                # after the iterations - the heater codes of the lock powers (a negative power has no code)
                code = np.full(N, np.nan)
                ok = np.zeros(N, bool)
                # compute codes after the last iteration using the driver law and solved heater-resistor temperature.
                for n in range(N):
                    # a negative heater power has no code.
                    if p_heater_w[n] < 0:
                        continue
                    c = _solver_heater_code_for_power(heater_params, b, n, p_heater_w[n], t_heater_k[n])
                    # a code counts only when it is finite and inside the register clamp range.
                    if np.isfinite(c) and heater_params.code_lo <= c <= heater_params.code_hi:
                        code[n] = c
                        ok[n] = True
                # the shared supply scales every heater when total requested power or current exceeds its limit.
                # these codes then cannot hold the bank at its targets.
                total_power_w = total_current_a = 0.0
                # the power and current rails constrain the whole bank and require sums over heaters.
                for n in range(N):
                    # only rings with a valid code request heater power at their lock codes.
                    if ok[n]:
                        ring_power_w, _, ring_current_a = _physics_heater_drive(heater_params, b, n, code[n], t_heater_k[n])
                        total_power_w += ring_power_w
                        total_current_a += ring_current_a
                droop = 1.0
                # exceeding the power rail calls for a common amplitude reduction.
                if total_power_w > supply_power_max_w[b] and total_power_w > 0.0:
                    # power scales as squared drive amplitude so its allowable factor is a square root.
                    droop = min(droop, math.sqrt(supply_power_max_w[b] / total_power_w))
                # the current limit may demand a stronger reduction than the power limit.
                if total_current_a > supply_current_max_a[b] and total_current_a > 0.0:
                    # current scales linearly with the common amplitude factor.
                    droop = min(droop, supply_current_max_a[b] / total_current_a)
                supply_scale[ia, iv, b] = droop
                # retain requested codes but clear code_ok for the whole bank if that scale is below one.
                if droop < 1.0:
                    ok[:] = False
                # count foreign laser lines crossed during a heater-up sweep to this target.
                # each crossing is a possible capture on the wrong line.
                for n in range(N):
                    l = int(ring_to_line[n])
                    # the heater-up sweep moves the resonance from its cold position to the lock point.
                    lam_res_lock = line_wavelengths_m[b, l] + det_m[n]
                    # FSR = lambda_res^2/(n_g L) in metres.
                    fsr_m = rp[n, phase.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH] ** 2 / (rp[n, phase.RING_PARAMETER_COLUMN_GROUP_INDEX] * rp[n, phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH])
                    span = lam_res_lock - lam_cold_m[n]
                    crossings = 0
                    # only foreign lines can cause a wrong-line capture.
                    for foreign_line in range(L):
                        # the ring's own line is the intended capture.
                        if foreign_line == l:
                            continue
                        # every order of the ring - offset of line ll from the cold resonance modulo one FSR
                        offset_m = (line_wavelengths_m[b, foreign_line] - lam_cold_m[n]) % fsr_m
                        # each order of this line within the sweep span is one crossing.
                        while offset_m <= span:
                            # only a strictly positive offset counts, so a line at the cold resonance is not a crossing.
                            if offset_m > 0:
                                crossings += 1
                            # the same line appears again one FSR further along the sweep.
                            offset_m += fsr_m
                    wrong_line[ia, iv, b, n] = crossings
                # store this world's results at its ambient and bias grid point.
                out["det"][ia, iv, b] = det_m
                out["rel"][ia, iv, b] = reloma
                out["relu"][ia, iv, b] = reloma_unrestricted
                out["t_ring"][ia, iv, b] = t_ring_k
                out["p_abs"][ia, iv, b] = p_abs_w
                out["p_h"][ia, iv, b] = p_heater_w
                # the heater code, its validity, original hop risk and final hops share the same grid point.
                out["code"][ia, iv, b] = code
                code_ok[ia, iv, b] = ok
                fsr_hop[ia, iv, b] = needs_hop
                hopped_all[ia, iv, b] = hopped

    # summaries
    # zero optical contrast has a level of minus infinity without a division warning.
    with np.errstate(divide="ignore"):
        # convert linear relOMA to dB.
        rel_db = 10 * np.log10(out["rel"])
        relu_db = 10 * np.log10(out["relu"])
    # `code_range_coverage` is the fraction of ambient/bias points where all rings are reachable per world.
    coverage = code_ok.all(axis=3).mean(axis=(0, 1))                      # (B,)
    bank_db, reloma_variation_db = packing_survey_contrast(out["rel"])
    data_note = "data averaged with ones density 0.5 and transition density of the config"
    worlds_in_data_state = np.flatnonzero(data_arrays["differs"]).tolist()
    # the note names the worlds whose heat balance used the given data state.
    if worlds_in_data_state:
        # these worlds hold the traffic-on target in the given data_state (_solver_data_state_heat_balance)
        data_note += (f" for the lock target; heater_code, p_heater_w, p_abs_w and t_ring_k of worlds "
                      f"{worlds_in_data_state} are those of the given data_state")
    return LockedSteadyStateResult(ambient_c=ambient_grid_c, bias_v=bias_grid_v, detuning_target_m=out["det"],
                                   reloma_db=rel_db, reloma_unrestricted_db=relu_db, t_ring_k=out["t_ring"],
                                   p_abs_w=out["p_abs"], p_heater_w=out["p_h"], heater_code=out["code"],
                                   code_ok=code_ok, fsr_hop_risk=fsr_hop, wrong_line_risk=wrong_line,
                                   code_range_coverage=coverage, bnd4_reloma_variation_db=reloma_variation_db,
                                   notes=("static thermal gains (DC of the thermal system); single-pass bus; "
                                          f"{data_note}; array heater supply limit checked at the lock codes",),
                                   supply_scale=supply_scale, supply_limited=supply_scale < 1.0,
                                   order_hopped=hopped_all, oracle_reloma_bank_db=bank_db)
