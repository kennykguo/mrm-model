# advance the plant one tick at a time in readable NumPy code for kernel comparison.
# `ReferenceEngine` uses the same parameters, seeds, and channel maps as a Plant.
# it follows the compiled event order through Python bank objects and batched thermal functions.
# keep every tick's Truth and compute metrics from that full trace.
# this supports debugging and kernel parity tests.
# use the fixed one-tick policy with Python controllers or compiled controllers through their Python interface.
# fast per-sample kernels are outside this reference path.
# every ring uses the general two-direction field calculation.
# archived cache calculations remain available for numerical comparisons.
# latch controller-reset faults on a rising scenario edge and service them at the next controller edge.
# like the runner's Python path, a reset in any world resets the whole controller batch.
# the compiled kernel resets worlds separately.
# these agree for a common reset pulse or a single-world run.

from __future__ import annotations

import math
from collections import namedtuple

import numpy as np

from mrm.control.api import Observation, merge_round_robin
from mrm.core import rng
from mrm.plant import electrical, optics, phase, selfheat, thermal
from mrm.plant.datapath import DatapathBank
from mrm.plant.io import ActuatorBank, SensorBank
from mrm.plant.laser import LaserBank
from mrm.plant.sensing import (FAULT_DAC_GLITCH, MonitorBank, ReadbackBank, TempSensorBank, packing_device_fault_flags)
from mrm.sim import kernel
from mrm.sim.metrics import validation_scores_from_full_trace
from mrm.units import C0

__all__ = ["ReferenceEngine"]

_NEVER = -(1 << 62)   # tick value meaning 'never happened' (the first register write always passes)

# the views of one world's packed self-heating rows, by name, in the order of mrm.plant.optics.packing_view_self_heating_optical_state (the names and units are next to optics.SELF_HEATING_VIEW_INDEX_*).
_SelfheatViews = namedtuple("_SelfheatViews", optics.SELF_HEATING_VIEW_FIELD_NAMES)


# solve the cold wavelength in m for a specified round-trip phase order.
# Newton steps solve `n(x)*L/x = target` using the exact phase-model derivative.
# use five fixed iterations and retain the same floating-point operation order as the compiled kernel so the comparison can be bit for bit.
def _cold_coordinate(rp_row, x0, target):
    reference_wavelength_m = float(rp_row[phase.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH])
    effective_index = float(rp_row[phase.RING_PARAMETER_COLUMN_EFFECTIVE_INDEX])
    group_index = float(rp_row[phase.RING_PARAMETER_COLUMN_GROUP_INDEX])
    d_group_index_d_wavelength_per_m = float(rp_row[phase.RING_PARAMETER_COLUMN_GROUP_INDEX_WAVELENGTH_DERIVATIVE])
    length_m = float(rp_row[phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH])
    cold_wavelength_m = float(x0)
    for _ in range(5):
        wavelength_offset_m = cold_wavelength_m - reference_wavelength_m
        effective_index_at_wavelength = (
            effective_index
            + (effective_index - group_index) * wavelength_offset_m / reference_wavelength_m
            - 0.5
            * d_group_index_d_wavelength_per_m
            * wavelength_offset_m
            * wavelength_offset_m
            / reference_wavelength_m
        )
        group_index_at_wavelength = (
            group_index
            + d_group_index_d_wavelength_per_m * wavelength_offset_m
            + 0.5
            * d_group_index_d_wavelength_per_m
            * wavelength_offset_m
            * wavelength_offset_m
            / reference_wavelength_m
        )
        phase_order_residual = effective_index_at_wavelength * length_m / cold_wavelength_m - target
        cold_wavelength_m = (
            cold_wavelength_m
            + phase_order_residual
            * cold_wavelength_m
            * cold_wavelength_m
            / (group_index_at_wavelength * length_m)
        )
    return cold_wavelength_m


# one-tick reference engine built from an initialized Plant.
# step advances one tick and run repeats it.
# trace stores endpoint Truth dictionaries.
# obs_log stores the flat observation at each controller edge.
# use the same physical ring model as the compiled engine.
class ReferenceEngine:

    def __init__(self, plant, *, oracle: bool = True):
        self.plant = plant
        self._pabs_fn = optics.physics_absorbed_power_at_trial_temperature
        self._commit_fn = optics.physics_commit_optics_at_solved_temperature
        self._bounds_fn = optics.physics_bound_absorbed_power_temperature_response
        pp, P = plant.pp, plant.P
        self.pp, self.P = pp, P
        B, N, L = plant.B, plant.N, plant.L
        self.B, self.N, self.L = B, N, L
        self.dt = plant.dt
        self.sys = thermal_system = plant.sys  # the thermal system (mrm.plant.thermal)
        self.spec = plant.spec
        self.maps = plant.maps
        noise_seeds = rng.assembly_world_seeds(plant.noise_seed, B)
        scenario_seeds = rng.assembly_world_seeds(plant.scenario_seed, B)
        self.phase = phase.PhaseParams.packing_ring_phase_parameters(pp)
        self.heater = electrical.HeaterBank(
            plant.heater_params, initial_code=plant.S.ring_int[:, kernel.RI_HE_REG]
        )
        self.bias = electrical.BiasBank(plant.bias_params, initial_code=plant.S.ring_int[:, kernel.RI_BI_REG])
        self.arr = plant.scen_arrays
        self.cache = self.arr.cache_draw_history()
        self.laser = LaserBank(
            plant.laser_hw,
            scenario_seeds=scenario_seeds,
            noise_seeds=noise_seeds,
            time_compression=plant.scenario.time_compression,
        )
        release_period_ticks = plant._pop_period
        self.mon = MonitorBank(
            plant.monitor_hw, noise_seeds, m_max=self.spec.samples_per_step, pop_period_ticks=release_period_ticks
        )
        self.temps = TempSensorBank(plant.temp_hw, noise_seeds, pop_period_ticks=release_period_ticks)
        self.rbk = (
            ReadbackBank(plant.readback_hw, noise_seeds, pop_period_ticks=release_period_ticks)
            if plant.readback_hw
            else None
        )
        self.dp = DatapathBank(plant.datapath_hw, noise_seeds, pop_period_ticks=release_period_ticks)
        self.sensors = SensorBank(self.mon, self.temps, self.rbk, self.dp)
        self.act = ActuatorBank(
            self.maps,
            B,
            N,
            L,
            plant.controller_latency_ticks,
            self.spec.period_ticks,
            init_heater=plant.S.ring_int[:, kernel.RI_HE_REG],
            init_bias=plant.S.ring_int[:, kernel.RI_BI_REG],
        )
        self.nseeds = noise_seeds
        self.bias_key = np.array(
            [rng.helper_world_stream_key(int(s), rng.helper_stream_id("dac_bias")) for s in noise_seeds], np.uint64
        )
        # thermal + self-heating state
        self.coef = thermal_system.physics_linear_hold_coefficients(self.dt)
        self.x = thermal_system.helper_zero_state(B)
        self.src_scale = np.ones((1, thermal_system.helper_source_count))
        t_amb = plant.S.world_float[:, kernel.WF_T_BASE0].copy()
        self.p_prev = np.zeros((B, N))
        self.t_branch = plant.S.ring_float[:, kernel.RF_T_BRANCH].copy()  # set by the reset protocol
        self.t_ring = np.repeat(t_amb[:, None], N, axis=1)
        self.t_heater = self.t_ring.copy()
        self.t_obs = np.repeat(t_amb[:, None], thermal_system.helper_observer_count, axis=1)
        self.g_work = np.zeros((B, thermal_system.helper_observer_count))
        self.p_new = np.zeros((B, N))
        self.t_new = np.zeros((B, N))
        self.n_iter = np.zeros((B, N), np.int64)
        self.u_heater = np.zeros((B, N))
        self.packed_f = plant._packed_f0.copy()
        self.packed_i = np.asarray(plant.P.selfheat_int).copy()
        # retain the same heating sensitivities as the compiled trial calculation
        self.packed_i[:, optics.SELF_HEATING_HEADER_INDEX_COMMIT_OPTICAL_DERIVATIVES_FLAG] = 1
        self.p_max = np.zeros((B, N))
        self.d2p_max = np.zeros((B, N))
        self.dpdt_max = np.zeros((B, N))
        self.tick = int(plant.tick)
        self.k_reset = int(plant.k_reset)
        self.ramp_ticks = int(P.ramp_ticks)
        self.protocol = int(P.reset_protocol)
        self.edge_j = int(plant.S.world_int[0, kernel.WI_EDGE_IDX])
        self.oracle_on = bool(oracle) and bool(P.oracle_on)
        self.oracle = np.zeros((B, N))
        self.oracle_unr = np.zeros((B, N))
        self.oracle_next = self.tick
        # initialize the first released state before advancing any interval.
        # use scenario ones density at the start tick, not a tick's realized n1/nb.
        # use the reset temperature for either ring.monitor.adc_ref_site choice.
        dens0 = self.arr.assembly_signals_at_tick(self.tick, self.arr.cache_draw_history())["data.ones_density"]
        self.last = {
            "rho": np.zeros((B, N)),
            "dens": np.array(dens0, float),
            "out_r": np.zeros((B, optics.RING_OUTPUT_ROW_COUNT, N)),
            "p_bg": np.zeros((B, N)),
            "t_pd": np.repeat(t_amb[:, None], N, axis=1),
            "t_adc": np.repeat(t_amb[:, None], N, axis=1),
        }
        self.trace: list[dict] = []
        self.obs_log: dict[int, np.ndarray] = {}
        self.assign = self.act.assign
        self.reg0 = plant.S.ring_int[:, kernel.RI_HE_REG].copy()
        self.lock_ref_oracle = plant.metrics_spec.lock_reference == "oracle"
        self.lock_ref = plant.metrics_spec.packing_reference_detuning(B, N)
        self.shift = np.zeros((B, N, 2))
        # scenario fault.controller_reset - its rising edge is latched in the interval and served at the next edge
        self._ctrl_reset = np.zeros(B, bool)
        self._ctrl_reset_prev = np.zeros(B, bool)

    # helpers
    # the views of world b's packed self-heating rows, by name (mrm.plant.optics.packing_view_self_heating_optical_state).
    def _views(self, b):
        return _SelfheatViews(*optics.packing_view_self_heating_optical_state(self.packed_f[b], self.packed_i[b]))

    # tick of controller edge j (no edge jitter here).
    def _edge_tick(self, j):
        return self.P.phase + j * self.P.period

    # declared line of every ring (B, N) — tx.assignment when valid, else channel_plan.ring_to_line.
    def _declared(self):
        ring_to_line = np.asarray(self.P.ring_to_line)
        assignment = self.act.assign
        return np.where((assignment >= 0) & (assignment < self.L), assignment, ring_to_line[None, :])

    # controller edge
    # release every sensor bank at edge k.
    # returns the sensor values and new-sample flags of the channels.
    def _release(self, k):
        B, N = self.B, self.N
        last = self.last

        def bitstat():
            self.dp.physics_sample_monitor_window(
                k,
                self.mon,
                last["out_r"][:, optics.RING_OUTPUT_ROW_LEVEL_ONE_TOTAL_CLOCKWISE_DROP_POWER],
                last["out_r"][:, optics.RING_OUTPUT_ROW_LEVEL_ZERO_TOTAL_CLOCKWISE_DROP_POWER],
                self.act.bs_thr,
                density=last["dens"],
                p_bg_w=last["p_bg"],
                t_pd_k=last["t_pd"],
                t_adc_k=last["t_adc"],
                pga_select=self.act.pga,
                rin_per_hz=np.asarray(self.pp.laser.rin_per_hz).reshape(-1),
            )

        sensors, new = self.sensors.io_release_sensor_channels(
            k,
            heater_applied=self.heater.io_latched_heater_codes.astype(np.uint16),
            bias_applied=self.bias.io_latched_bias_codes.astype(np.uint16),
            bitstat=bitstat,
        )
        sensors = {kk: v for kk, v in sensors.items() if kk in self.spec.channels}
        new = {kk: v for kk, v in new.items() if kk in self.spec.channels}
        return sensors, new

    # release sensors, step the controller, then validate and queue its commands.
    # record the packed observation.
    # round-robin edges update only the active ring.
    # service a pending controller reset before its step.
    # copy clipped commands back to a compiled controller's held vector before queuing them.
    def _controller_step(self, k, controller):
        sensors, new = self._release(k)
        # round-robin edge j serves ring j modulo N.
        active_ring = self.edge_j % self.N if self.spec.schedule == "round_robin" else -1
        obs = self.spec.layout.packing_observations(k, sensors, new, active_ring)
        self.obs_log[k] = obs
        if controller is None:
            return
        command_vector = self.act.act[:, :self.maps.act_size]
        held = command_vector.copy()                          # the held command of the edge (before a reset or the step)
        if np.any(self._ctrl_reset):
            # a scenario controller reset latched since the last edge - the controller restarts before it steps (the kernel's MODE_COMPILED edge and the runner's Python path)
            controller.reset(self.spec)
            self._ctrl_reset[:] = False
        active = None
        if active_ring >= 0:
            active = np.zeros(self.N, dtype=bool)
            active[active_ring] = True
        actions = controller.step(Observation(k, self.dt, sensors, new, active))
        # round robin - only the active ring's element of every per-ring (B, N) channel is applied (the others keep the held command of the edge), then validated, clipped and counted as in the kernel
        actions = merge_round_robin(self.spec, actions, held, active_ring)
        validated_actions = self.plant.validator.validate(actions)
        self.spec.layout.packing_actions(validated_actions, command_vector)
        if getattr(controller, "act", None) is not None and controller.act.shape == command_vector.shape:
            controller.act[...] = command_vector              # the held command is the clipped one, as in the kernel
        self.act.io_enqueue_controller_actions(k, self.act.act)

    # one tick
    # advance all worlds over [k, k+1) in the compiled event order.
    # handle the controller edge and command latches first.
    # evaluate scenario inputs, laser, data, bias, and optics.
    # assemble heat sources, solve heater power and self-heating, then advance sensors.
    # compute independent endpoint Truth and oracle values, append the trace, and return that Truth dictionary.
    def step(self, controller=None):
        k = self.tick
        pp, thermal_system, B, N, L, P = self.pp, self.sys, self.B, self.N, self.L, self.P
        if k == self._edge_tick(self.edge_j):
            self._controller_step(k, controller)
            self.edge_j += 1
        heater_cmd, heater_valid, bias_cmd, bias_valid, popped = self.act.io_release_controller_actions(k)
        popped_r = heater_valid.copy()
        ev0 = self.arr.assembly_signals_at_tick(k, self.cache)
        ev1 = self.arr.assembly_signals_at_tick(k + 1, self.cache)
        # remember a rising reset fault until the next controller edge.
        reset_signal = np.asarray(ev0["fault.controller_reset"]).reshape(B, -1)[:, 0] >= 0.5
        self._ctrl_reset |= reset_signal & ~self._ctrl_reset_prev
        self._ctrl_reset_prev = reset_signal
        # laser lines, the turn-on ramp of the laser_ramp reset protocol, chip input
        enable_factor = np.clip(ev0["laser.line_enable"], 0.0, 1.0)
        f_hz, p_w = self.laser.physics_emit_tick(
            k,
            enable=enable_factor,
            f_offset_hz=ev0["laser.dfreq_hz"],
            p_scale=10.0 ** (ev0["laser.power_delta_db"] / 10.0),
            tune_codes=self.act.tune,
        )
        ramp = 1.0
        if self.protocol == 0 and self.ramp_ticks > 0:
            ramp = min(max((k - self.k_reset + 1) / self.ramp_ticks, 0.0), 1.0)
        loss = 10.0 ** (-ev0["optical.input_loss_delta_db"] / 10.0)
        input_transmission = np.asarray(pp.laser.input_transmission, float).reshape(-1, 1)
        p_chip = p_w * input_transmission * loss * ramp
        lam = C0 / f_hz
        # ones density
        rho = self.dp.physics_transmit_bits(k, density=ev0["data.ones_density"], traffic_on=ev0["data.driver_enable"])
        # fault mask and dac_glitch
        fault = packing_device_fault_flags(
            B,
            N,
            adc_drop=ev0["fault.adc_drop"],
            adc_stuck=ev0["fault.adc_stuck"],
            adc_saturate=ev0["fault.adc_saturate"],
            dac_glitch_codes=ev0["fault.dac_glitch_codes"],
        )
        code_add = np.where(fault & FAULT_DAC_GLITCH, np.rint(ev0["fault.dac_glitch_codes"]), 0).astype(np.int64)
        # bias DAC (scenario-owned absolute bias, or the controller's command)
        z = np.zeros((B, N))
        for b in range(B):
            for n in range(N):
                z[b, n] = rng.helper_normal_draw(self.bias_key[b], n, k, 0)
        if P.bias_ctrl == 0:
            bias_params = self.plant.bias_params
            scenario_bias_v = ev0["tx.bias_v"]
            scenario_bias_v = np.where(np.isfinite(scenario_bias_v), scenario_bias_v, bias_params.v_min_v)
            scenario_bias_codes = np.clip(
                np.rint((scenario_bias_v - bias_params.v_min_v) / bias_params.physics_bias_voltage_per_code), 0, bias_params.helper_maximum_bias_code
            ).astype(np.int64)
            bias_output = self.bias.physics_bias_tick(k, cmd=scenario_bias_codes, z=z, v_offset=ev0["tx.bias_offset_v"])
        else:
            bias_output = self.bias.physics_bias_tick(
                k, cmd=bias_cmd, cmd_valid=bias_valid, z=z, v_offset=ev0["tx.bias_offset_v"]
            )
        # NRZ levels
        swing = np.asarray(P.drv_swing) * ev0["data.swing_scale"]
        v_lo, v_hi, fl = np.zeros((B, N)), np.zeros((B, N)), np.zeros((B, N), np.int8)
        for b in range(B):
            electrical.physics_binary_voltage_levels_row(
                bias_output.v_avg[b],
                swing[b],
                int(P.drv_level[b]),
                electrical.JUNCTION_GRID_V_MIN,
                electrical.JUNCTION_GRID_V_MAX,
                v_lo[b],
                v_hi[b],
                fl[b],
            )
        # optics inputs at the previous ring temperature, into the self-heating rows
        cj_eff = np.zeros((B, N))
        r_s = np.zeros((B, N))
        self.shift = np.zeros((B, N, 2))
        phase_params = self.phase
        for b in range(B):
            ring_optics = {
                n_: np.zeros((N, L)) for n_ in ("phi0", "phi1", "a0", "a1", "e0", "e1", "k2t", "k2d", "trt")
            }
            shift, cj, rs, jfl = np.zeros((N, 2)), np.zeros((N, 2)), np.zeros((N, 2)), np.zeros(N, np.int8)
            junction_row = phase_params.helper_junction_table_row(b)
            phase.physics_evaluate_ring_optical_inputs(
                phase_params.ring[b],
                np.ascontiguousarray(lam[b]),
                self.t_ring[b],
                self.t_heater[b],
                np.ascontiguousarray(v_lo[b]),
                np.ascontiguousarray(v_hi[b]),
                phase_params.grid,
                phase_params.dneff[junction_row],
                phase_params.alpha_fca[junction_row],
                phase_params.capacitance[junction_row],
                phase_params.r_series[junction_row],
                ring_optics["phi0"],
                ring_optics["phi1"],
                ring_optics["a0"],
                ring_optics["a1"],
                ring_optics["e0"],
                ring_optics["e1"],
                ring_optics["k2t"],
                ring_optics["k2d"],
                ring_optics["trt"],
                shift,
                cj,
                rs,
                jfl,
            )
            r_s[b] = 0.5 * (rs[:, 0] + rs[:, 1])
            self.shift[b] = shift
            views = self._views(b)
            p_in, p1, phi0r, phi1r, dpl, tref, s0, beta = (
                views.p_in,
                views.p1,
                views.phi0r,
                views.phi1r,
                views.dpl,
                views.tref,
                views.s0,
                views.beta,
            )
            a0, a1, e0, e1, k2t, k2d, trt = (
                views.a0,
                views.a1,
                views.e0,
                views.e1,
                views.k2t,
                views.k2d,
                views.trt,
            )
            p_in[:] = p_chip[b]
            p1[:] = rho[b]
            phi0r[:], phi1r[:] = ring_optics["phi0"], ring_optics["phi1"]
            a0[:], a1[:], e0[:], e1[:] = (
                ring_optics["a0"],
                ring_optics["a1"],
                ring_optics["e0"],
                ring_optics["e1"],
            )
            k2t[:], k2d[:], trt[:] = ring_optics["k2t"], ring_optics["k2d"], ring_optics["trt"]
            # d phi / d lambda_res = 2 pi n_g(x) L / x^2 at the shifted coordinate x = lambda_line - shift
            # (mrm.plant.phase equation 2)
            xs = lam[b][None, :] - shift[:, 0:1]
            dpl[:] = 2.0 * math.pi * C0 * ring_optics["trt"] / (xs * xs)
            rp = phase_params.ring[b]
            for n in range(N):
                tref[n] = self.t_ring[b, n]
                s0[n], beta[n] = phase.physics_rebase_thermal_tuning_coefficients(
                    self.t_ring[b, n], rp[n, phase.RING_PARAMETER_COLUMN_THERMAL_TUNING_SLOPE], rp[n, phase.RING_PARAMETER_COLUMN_RELATIVE_THERMAL_TUNING_CURVATURE], rp[n, phase.RING_PARAMETER_COLUMN_TUNING_EXPANSION_TEMPERATURE]
                )
            # the engine's cumulative-table form (equal to electrical.physics_effective_swing_capacitance_row to 1e-12, tests/verification/test_kernel_parity.py), so that the parity can be bit for bit
            kernel.swing_capacitance_row(
                v_lo[b],
                v_hi[b],
                phase_params.grid,
                phase_params.capacitance[junction_row],
                P.jt_cum[junction_row],
                rp[:, phase.RING_PARAMETER_COLUMN_JUNCTION_FILL_FRACTION],
                rp[:, phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH],
                cj_eff[b],
            )
            self._bounds_fn(
                self.packed_f[b],
                self.packed_i[b],
                float(P.dt_max_k),
                self.p_max[b],
                self.d2p_max[b],
                self.dpdt_max[b],
            )
        # data-activity heat
        junction_heat_w, driver_heat_w = np.zeros((B, N)), np.zeros((B, N))
        for b in range(B):
            driver_enable = (ev0["data.driver_enable"][b] >= 0.5).astype(float)
            electrical.physics_switching_heat_row(
                cj_eff[b],
                v_hi[b] - v_lo[b],
                float(P.dp_bitrate[b]),
                ev0["data.transition_density"][b],
                driver_enable,
                r_s[b],
                P.drv_r_out[b : b + 1],
                P.drv_p_static[b : b + 1],
                P.drv_e_tr[b : b + 1],
                0,
                junction_heat_w[b],
                driver_heat_w[b],
            )
        # thermal inputs
        u0 = np.zeros((B, thermal_system.helper_source_count))
        u1 = np.zeros((B, thermal_system.helper_source_count))
        for u, ev in ((u0, ev0), (u1, ev1)):
            for n in range(N):
                if thermal_system.junction_src.size > n and thermal_system.junction_src[n] >= 0:
                    u[:, thermal_system.junction_src[n]] = junction_heat_w[:, n]
                if thermal_system.driver_src.size > n and thermal_system.driver_src[n] >= 0:
                    u[:, thermal_system.driver_src[n]] = driver_heat_w[:, n]
            if thermal_system.aggressor_src.size:
                u[:, thermal_system.aggressor_src] = ev["thermal.aggressor_w"]
            u[:, thermal_system.heater_src] = self.u_heater
            u[:, thermal_system.wg_src] = self.p_prev
        t_base_end = ev1["thermal.t_base_k"][:, 0] + ev1["thermal.xpu_rise_k"][:, 0]
        a, c0, c1 = self.coef
        pre = np.zeros((B, N))
        g = np.zeros((B, N))
        for b in range(B):
            for n in range(N):
                pre[b, n], g[b, n] = thermal.physics_separate_known_heat_and_source_gain_for_observer(
                    self.x[b],
                    a[b],
                    c0[b],
                    c1[b],
                    thermal_system.lag_src,
                    thermal_system.obs_ptr,
                    int(thermal_system.heater_obs[n]),
                    int(thermal_system.heater_src[n]),
                    u0[b],
                    u1[b],
                    self.src_scale[0],
                )
        heater_output = self.heater.physics_heater_tick(
            k, heater_cmd, heater_valid, t_base_end[:, None] + pre, g, code_add=code_add
        )
        self.u_heater = heater_output.p_w.copy()
        u0[:, thermal_system.heater_src] = self.u_heater
        u1[:, thermal_system.heater_src] = self.u_heater
        nf = selfheat.solver_coupled_temperatures(
            self.x,
            a,
            c0,
            c1,
            thermal_system.lag_src,
            thermal_system.lag_obs,
            thermal_system.lag_kind,
            thermal_system.opt_lags,
            thermal_system.obs_ptr,
            thermal_system.src_ring,
            thermal_system.ring_obs,
            np.asarray(P.bus_order),
            u0,
            u1,
            self.src_scale,
            t_base_end,
            self.p_prev,
            self.t_branch,
            self._pabs_fn,
            self._commit_fn,
            self.packed_f,
            self.packed_i,
            self.p_max,
            self.d2p_max,
            int(P.sh_max_iter),
            float(P.sh_tol),
            int(P.sh_n_outer),
            self.g_work,
            self.t_obs,
            self.p_new,
            self.t_new,
            self.n_iter,
        )
        self.p_prev[:] = self.p_new
        self.t_branch[:] = self.t_new
        self.t_ring[:] = self.t_new
        self.t_heater[:] = self.t_obs[:, thermal_system.heater_obs]
        # sensors of the interval
        out_r = np.stack([self._views(b).out_r for b in range(B)]).copy()
        out_rl = np.stack([self._views(b).out_rl for b in range(B)]).copy()
        out_l = np.stack([self._views(b).out_l for b in range(B)]).copy()
        p_bus = out_rl[:, optics.RING_LINE_OUTPUT_ROW_INPUT_POWER].sum(axis=2)
        pd_observers = np.asarray(P.th_pd_obs)
        t_pd = np.where(pd_observers[None, :] >= 0, self.t_obs[:, np.maximum(pd_observers, 0)], self.t_ring)
        # the ADC reference temperature (ring.monitor.adc_ref_site) - the PD observer, or the package base at k + 1
        t_adc = self.mon.hw.physics_converter_reference_temperature(t_pd, t_base_end)
        self.mon.physics_sample_monitor_tick(
            k,
            p_pd_w=out_r[:, optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER],
            p_bg_w=p_bus,
            t_pd_k=t_pd,
            t_adc_k=t_adc,
            pga_select=self.act.pga,
            fault=fault,
        )
        declared_lines = self._declared()
        bidx = np.arange(B)[:, None]
        nidx = np.arange(N)[None, :]
        oma = np.abs(
            out_rl[bidx, optics.RING_LINE_OUTPUT_ROW_LEVEL_ONE_BUS_OUTPUT_POWER, nidx, declared_lines]
            - out_rl[bidx, optics.RING_LINE_OUTPUT_ROW_LEVEL_ZERO_BUS_OUTPUT_POWER, nidx, declared_lines]
        )
        self.dp.physics_accumulate_receiver_errors(k, oma)
        if self.temps.hw.S:
            self.temps.physics_sample_temperature_tick(k, self.t_obs[:, thermal_system.temp_obs])
        if self.rbk is not None:
            self.rbk.physics_sample_heater_readback_tick(k, heater_output.v_v, heater_output.i_a)
        # Truth (NumPy, independent of mrm.sim.kernel.truth_row)
        truth = self._truth(
            k,
            out_rl,
            out_r,
            out_l,
            p_chip,
            lam,
            declared_lines,
            t_pd,
            p_bus,
            heater_output,
            bias_output,
            oma,
            t_base_end,
        )
        if self.oracle_on and k + 1 > self.oracle_next:
            self._oracle(lam, declared_lines, rho)
            self.oracle_next = k + int(P.oracle_period)
        truth["oracle_reloma"] = self.oracle.copy()
        truth["lock_ref"] = self.lock_ref.copy()
        truth["oracle_unr"] = self.oracle_unr.copy()
        truth["popped"] = popped_r
        truth["bits"] = self.dp.nb.astype(float).copy()
        truth["reg"] = self.heater.io_latched_heater_codes.copy()
        self.trace.append(truth)
        self.last = {
            "rho": rho.copy(),
            "dens": np.asarray(ev0["data.ones_density"], float).copy(),
            "out_r": out_r,
            "p_bg": p_bus,
            "t_pd": t_pd,
            "t_adc": t_adc,
        }
        self.tick = k + 1
        return truth

    # compute endpoint Truth independently from the compiled Truth routine.
    # derive detuning of the order nearest each declared line.
    # count wrong-line state using the assignment rule.
    # combine optical outputs, temperatures, photocurrent, and BER into per-ring arrays.
    # tick identifies the interval start.
    def _truth(self, k, out_rl, out_r, out_l, p_chip, lam, decl, t_pd, p_bus, hout, bout, oma, t_base_end):
        B, N, L, P = self.B, self.N, self.L, self.P
        det = np.zeros((B, N))
        order = np.zeros((B, N), np.int64)
        line_on = np.full((B, N), -1, np.int64)
        fwhm_hz = np.asarray(P.fwhm_hz)
        for b in range(B):
            v = self._views(b)
            phi0r, phi1r, dpl, tref, s0, beta = v.phi0r, v.phi1r, v.dpl, v.tref, v.s0, v.beta
            temperature_rise_k = self.t_ring[b] - tref
            shift = s0 * (temperature_rise_k + 0.5 * beta * temperature_rise_k * temperature_rise_k)
            mean_phase = 0.5 * (phi0r + phi1r) + dpl * shift[:, None]
            m = np.floor(mean_phase / (2 * math.pi) + 0.5)
            d = (mean_phase - 2 * math.pi * m) / dpl  # (N, L), first order (wrong-line window)
            order[b] = m[np.arange(N), decl[b]].astype(np.int64)
            for n in range(N):  # the declared line exactly
                l = int(decl[b, n])
                x_end = lam[b, l] - (0.5 * (self.shift[b, n, 0] + self.shift[b, n, 1]) + shift[n])
                det[b, n] = _cold_coordinate(self.phase.ring[b, n], x_end, float(order[b, n])) - x_end
            fw = lam[b][None, :] ** 2 * fwhm_hz[b][:, None] / C0
            within_window = np.abs(d) <= float(P.wrong_window) * fw
            dd = np.where(within_window, np.abs(d), np.inf)
            best = np.argmin(dd, axis=1)
            line_on[b] = np.where(np.isfinite(dd[np.arange(N), best]), best, -1)
        mode = int(P.assign_mode)
        wrong = np.zeros((B, N), bool)
        for b in range(B):
            on = line_on[b] >= 0
            if mode == 0:
                wrong[b] = on & (line_on[b] != decl[b])
            elif mode == 1:
                line_offsets = (line_on[b] - decl[b]) % L
                if on.any():
                    vals, counts = np.unique(line_offsets[on], return_counts=True)
                    common = vals[np.argmax(counts)]
                    wrong[b] = on & (line_offsets != common)
        pin = out_rl[np.arange(B)[:, None], optics.RING_LINE_OUTPUT_ROW_INPUT_POWER, np.arange(N)[None, :], decl]
        t1 = out_rl[
            np.arange(B)[:, None],
            optics.RING_LINE_OUTPUT_ROW_LEVEL_ONE_THROUGH_POWER,
            np.arange(N)[None, :],
            decl,
        ]
        t0 = out_rl[
            np.arange(B)[:, None],
            optics.RING_LINE_OUTPUT_ROW_LEVEL_ZERO_THROUGH_POWER,
            np.arange(N)[None, :],
            decl,
        ]
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(pin > 0, np.abs(t1 - t0) / pin, 0.0)
        declared_wavelength_m = lam[np.arange(B)[:, None], decl]
        hw = 0.5 * declared_wavelength_m**2 * fwhm_hz / C0
        monitor_hw = self.plant.monitor_hw
        i_sig, i_d = monitor_hw.physics_signal_and_dark_currents(
            out_r[:, optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER], p_bus, t_pd
        )
        datapath_hw = self.plant.datapath_hw
        from scipy.special import erfc

        q = datapath_hw.q_ref * oma * datapath_hw.link_t[:, None] / datapath_hw.oma_sens_w
        ber = np.where(oma * datapath_hw.link_t[:, None] > 0, 0.5 * erfc(q / math.sqrt(2.0)), 0.5)
        ber = np.maximum(ber, datapath_hw.ber_floor)
        return {
            "tick": k,
            "t_ring_k": self.t_ring.copy(),
            "t_heater_k": self.t_heater.copy(),
            "t_pd_k": t_pd,
            "p_heater_w": hout.p_w.copy(),
            "p_abs_w": out_r[:, optics.RING_OUTPUT_ROW_TOTAL_ABSORBED_POWER].copy(),
            "lam_res_m": declared_wavelength_m + det,
            "detuning_m": det,
            "detuning_hwhm": det / hw,
            "p_drop_w": out_r[:, optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER].copy(),
            "i_monitor_a": i_sig + i_d,
            "p_in_w": pin,
            "oma_w": oma,
            "reloma": rel,
            "heater_code": self.heater.io_latched_heater_codes.astype(float),
            "bias_v": bout.v_avg.copy(),
            "order": order,
            "line_on": line_on,
            "wrong": wrong,
            "t_base_k": np.repeat(t_base_end[:, None], N, axis=1),
            "ber": ber,
            "declared_line": decl.copy(),
            "p_out_w": out_l[:, optics.LASER_LINE_OUTPUT_ROW_BUS_OUTPUT_POWER].copy(),
            "p_chip_w": p_chip.copy(),
        }

    # scan relOMA and apply the same static stability rule as the kernel oracle.
    # evaluate both data levels around each declared line.
    # retain the stable maximum and unrestricted maximum separately.
    # when oracle lock reference is enabled, refine the selected point with its neighboring samples and convert phase to exact resonance detuning.
    def _oracle(self, lam, decl, rho):
        B, N, P = self.B, self.N, self.P
        scan_points = int(self.plant.S.oracle_phi.shape[1])
        x = -1.5 + 3.0 * np.arange(scan_points) / (scan_points - 1)
        z_opt = np.asarray(P.z_opt_self)
        ring = optics.physics_evaluate_exact_ring_response
        for b in range(B):
            v = self._views(b)
            phi0r, phi1r, a0, a1, e0, e1, psi = v.phi0r, v.phi1r, v.a0, v.a1, v.e0, v.e1, v.psi
            k2t, k2d, trt, dpl, tref, s0, beta = v.k2t, v.k2d, v.trt, v.dpl, v.tref, v.s0, v.beta
            out_rl = v.out_rl
            rb = v.rb
            two = self.packed_i[b, optics.SELF_HEATING_HEADER_INDEX_TWO_DATA_LEVELS_FLAG] != 0
            for n in range(N):
                l = int(decl[b, n])
                fwhm = lam[b, l] ** 2 * float(P.fwhm_hz[b, n]) / C0
                dphi = phi1r[n, l] - phi0r[n, l]
                mean = 0.5 * (phi0r[n, l] + phi1r[n, l])
                m = math.floor(mean / (2 * math.pi) + 0.5)
                temperature_rise_k = self.t_ring[b, n] - tref[n]
                selfheat_gain = z_opt[b, n] * s0[n] * (1.0 + beta[n] * temperature_rise_k)
                base = 2 * math.pi * m + dpl[n, l] * x * fwhm
                r0 = ring(base - 0.5 * dphi, k2t[n, l], k2d[n, l], a0[n, l], trt[n, l], rb[n], psi[n, l])
                r1 = ring(base + 0.5 * dphi, k2t[n, l], k2d[n, l], a1[n, l], trt[n, l], rb[n], psi[n, l])
                one_weight = rho[b, n] if two else 0.0
                reloma = np.abs(r1.physics_through_port_power - r0.physics_through_port_power)
                d_absorbed_power_d_resonance_wavelength = (
                    out_rl[optics.RING_LINE_OUTPUT_ROW_INPUT_POWER, n, l]
                    * ((1 - one_weight) * e0[n, l] * r0.dloss_dphi + one_weight * e1[n, l] * r1.dloss_dphi)
                    * dpl[n, l]
                )
                stable = selfheat_gain * d_absorbed_power_d_resonance_wavelength < 1.0
                self.oracle_unr[b, n] = reloma.max()
                self.oracle[b, n] = reloma[stable].max() if stable.any() else 0.0
                if self.lock_ref_oracle:
                    # first maximum among the stable points (all points when none is stable), as the kernel's scan, refined by the parabola through it and its neighbours (same side of the stability limit)
                    best_index = (
                        int(np.argmax(np.where(stable, reloma, -1.0))) if stable.any() else int(np.argmax(reloma))
                    )
                    best_detuning_m = x[best_index] * fwhm
                    if 0 < best_index < scan_points - 1 and (
                        not stable.any() or (stable[best_index - 1] and stable[best_index + 1])
                    ):
                        curvature = reloma[best_index - 1] - 2.0 * reloma[best_index] + reloma[best_index + 1]
                        if curvature < 0.0:
                            refinement = min(
                                max(0.5 * (reloma[best_index - 1] - reloma[best_index + 1]) / curvature, -0.5),
                                0.5,
                            )
                            best_detuning_m = best_detuning_m + refinement * 3.0 / (scan_points - 1) * fwhm
                    x_now = lam[b, l] - (
                        0.5 * (self.shift[b, n, 0] + self.shift[b, n, 1])
                        + s0[n] * (temperature_rise_k + 0.5 * beta[n] * temperature_rise_k * temperature_rise_k)
                    )
                    x_m = _cold_coordinate(self.phase.ring[b, n], x_now, float(m))
                    self.lock_ref[b, n] = x_m - _cold_coordinate(
                        self.phase.ring[b, n], x_m, m + dpl[n, l] * best_detuning_m / (2 * math.pi)
                    )

    # runs
    # advance n_ticks ticks.
    def run(self, n_ticks: int, controller=None):
        for _ in range(int(n_ticks)):
            self.step(controller)

    # (T, B, N) trace of a Truth field.
    def stacked(self, name: str) -> np.ndarray:
        return np.stack([t[name] for t in self.trace])

    # compute independent metrics from the full stored trace and lock references.
    def metrics(self, k0: int | None = None, reg0=None) -> dict:
        plant = self.plant
        trace = self.stacked
        return validation_scores_from_full_trace(plant.metrics_spec, self.dt, det_m=trace("detuning_m"), order=trace("order"),
                                  wrong=trace("wrong"), reloma=trace("reloma"), oracle=trace("oracle_reloma"),
                                  oracle_unr=trace("oracle_unr"), p_heater_w=trace("p_heater_w"),
                                      p_abs_w=trace("p_abs_w"),
                                  reg=trace("reg"), popped=trace("popped"), ber=trace("ber"), bits=trace("bits"),
                                  code_lo=int(plant.P.he_lo), code_hi=int(plant.P.he_hi),
                                  reg0=self.reg0 if reg0 is None else reg0,
                                  k0=self.k_reset if k0 is None else k0, lock_ref_m=trace("lock_ref"))
