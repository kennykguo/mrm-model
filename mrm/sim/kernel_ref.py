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
from functools import partial

import numpy as np

from mrm.control.api import Controller, Observation, helper_merge_round_robin
from mrm.core import rng
from mrm.plant import electrical, optics, phase, selfheat, thermal
from mrm.plant.datapath import DatapathBank
from mrm.plant.io import ActuatorBank, SensorBank
from mrm.plant.laser import LaserBank
from mrm.plant.plant import Plant
from mrm.plant.sensing import (FAULT_DAC_GLITCH, MonitorBank, ReadbackBank, TempSensorBank, packing_device_fault_flags)
from mrm.sim import kernel
from mrm.sim.metrics import validation_scores_from_full_trace
from mrm.units import C0

__all__ = ["ReferenceEngine"]

_NEVER = -(1 << 62)   # tick value meaning 'never happened' (the first register write always passes)

# the views of one world's packed self-heating rows, by name, in the order of mrm.plant.optics.packing_view_self_heating_optical_state (the names and units are next to optics.SELF_HEATING_VIEW_INDEX_*).
_SelfheatViews = namedtuple("_SelfheatViews", optics.SELF_HEATING_VIEW_FIELD_NAMES)


# one-tick reference engine built from an initialized Plant.
# physics_advance_one_tick advances one tick and physics_advance_ticks repeats it.
# trace stores endpoint Truth dictionaries.
# obs_log stores the flat observation at each controller edge.
# use the same physical ring model as the compiled engine.
class ReferenceEngine:

    # copy an initialized Plant's parameters, seeds, maps and state into Python bank objects.
    def __init__(
        self: ReferenceEngine,  # self = engine (mixed units) - one-tick NumPy reference engine built from a Plant - type ReferenceEngine
        plant: Plant,  # plant = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
        *,
        oracle: bool = True,  # oracle = oracle (1) - enable the ideal operating-point calculation for scoring - type bool scalar
    ) -> (
        None  # return = None - initializes the reference state from the plant - type None
    ):
        self.plant = plant
        # the optics callbacks of the self-heating solver.
        self._pabs_fn = optics.physics_absorbed_power_at_trial_temperature
        self._commit_fn = optics.physics_commit_optics_at_solved_temperature
        self._bounds_fn = optics.physics_bound_absorbed_power_temperature_response
        # copy sizes, timing, the thermal system and channel maps from the plant.
        pp, P = plant.pp, plant.P
        self.pp, self.P = pp, P
        B, N, L = plant.B, plant.N, plant.L
        self.B, self.N, self.L = B, N, L
        self.dt = plant.dt
        self.sys = thermal_system = plant.sys  # the thermal system (mrm.plant.thermal)
        self.spec = plant.spec
        self.maps = plant.maps
        # per-world noise and scenario seeds, as in the plant.
        noise_seeds = rng.assembly_world_seeds(plant.noise_seed, B)
        scenario_seeds = rng.assembly_world_seeds(plant.scenario_seed, B)
        self.phase = phase.PhaseParams.packing_ring_phase_parameters(pp)
        # heater and bias DACs start from the plant's latched register codes.
        self.heater = electrical.HeaterBank(
            plant.heater_params, initial_code=plant.S.ring_int[:, kernel.RI_HE_REG]
        )
        self.bias = electrical.BiasBank(plant.bias_params, initial_code=plant.S.ring_int[:, kernel.RI_BI_REG])
        # scenario arrays and the laser bank.
        self.arr = plant.scen_arrays
        self.cache = self.arr.cache_draw_history()
        self.laser = LaserBank(
            plant.laser_hw,
            scenario_seeds=scenario_seeds,
            noise_seeds=noise_seeds,
            time_compression=plant.scenario.time_compression,
        )
        # sensor banks use the plant's hardware, seeds and release period.
        release_period_ticks = plant._pop_period
        self.mon = MonitorBank(
            plant.monitor_hw, noise_seeds, m_max=self.spec.samples_per_step, pop_period_ticks=release_period_ticks
        )
        self.temps = TempSensorBank(plant.temp_hw, noise_seeds, pop_period_ticks=release_period_ticks)
        # a readback bank exists only when the plant has readback hardware.
        self.rbk = (
            ReadbackBank(plant.readback_hw, noise_seeds, pop_period_ticks=release_period_ticks)
            if plant.readback_hw
            else None
        )
        # the datapath bank and the combined sensor view.
        self.dp = DatapathBank(plant.datapath_hw, noise_seeds, pop_period_ticks=release_period_ticks)
        self.sensors = SensorBank(self.mon, self.temps, self.rbk, self.dp)
        # the actuator bank queues commands with the plant's controller latency and edge period.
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
        # per-world dac_bias stream keys for the bias DAC normal draws.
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
        # ring, heater and observer temperatures start at the world base temperature.
        self.t_ring = np.repeat(t_amb[:, None], N, axis=1)
        self.t_heater = self.t_ring.copy()
        self.t_obs = np.repeat(t_amb[:, None], thermal_system.helper_observer_count, axis=1)
        # workspaces and outputs of the coupled self-heating solver.
        self.g_work = np.zeros((B, thermal_system.helper_observer_count))
        self.p_new = np.zeros((B, N))
        self.t_new = np.zeros((B, N))
        self.n_iter = np.zeros((B, N), np.int64)
        # heater power used as the heater thermal source.
        self.u_heater = np.zeros((B, N))
        # per-world packed self-heating rows copied from the plant.
        self.packed_f = plant._packed_f0.copy()
        self.packed_i = np.asarray(plant.P.selfheat_int).copy()
        # retain the same heating sensitivities as the compiled trial calculation
        self.packed_i[:, optics.SELF_HEATING_HEADER_INDEX_COMMIT_OPTICAL_DERIVATIVES_FLAG] = 1
        # absorbed-power bounds filled by the bound calculation each tick.
        self.p_max = np.zeros((B, N))
        self.d2p_max = np.zeros((B, N))
        self.dpdt_max = np.zeros((B, N))
        # timing, reset protocol and controller-edge counters from the plant.
        self.tick = int(plant.tick)
        self.k_reset = int(plant.k_reset)
        self.ramp_ticks = int(P.ramp_ticks)
        self.protocol = int(P.reset_protocol)
        self.edge_j = int(plant.S.world_int[0, kernel.WI_EDGE_IDX])
        # oracle settings and outputs.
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
        # the stored trace, observation log and lock reference.
        self.trace: list[dict] = []
        self.obs_log: dict[int, np.ndarray] = {}
        self.assign = self.act.assign
        self.reg0 = plant.S.ring_int[:, kernel.RI_HE_REG].copy()
        self.lock_ref_oracle = plant.metrics_spec.lock_reference == "oracle"
        self.lock_ref = plant.metrics_spec.packing_reference_detuning(B, N)
        # resonance shifts for both binary data levels, refilled each tick.
        self.shift = np.zeros((B, N, 2))
        # scenario fault.controller_reset - its rising edge is latched in the interval and served at the next edge
        self._ctrl_reset = np.zeros(B, bool)
        self._ctrl_reset_prev = np.zeros(B, bool)

    # helpers
    # the views of world b's packed self-heating rows, by name (mrm.plant.optics.packing_view_self_heating_optical_state).
    def _packing_view_self_heating_rows(
        self: ReferenceEngine,  # self = engine (mixed units) - one-tick NumPy reference engine built from a Plant - type ReferenceEngine
        b: int,  # b = b (1) - world index - type int scalar
    ) -> (
        _SelfheatViews  # views = views (mixed units) - named views of world b's packed self-heating rows - type _SelfheatViews
    ):
        # name the packed-row views in the optics field order.
        return _SelfheatViews(*optics.packing_view_self_heating_optical_state(self.packed_f[b], self.packed_i[b]))

    # tick of controller edge j (no edge jitter here).
    def _helper_edge_tick(
        self: ReferenceEngine,  # self = engine (mixed units) - one-tick NumPy reference engine built from a Plant - type ReferenceEngine
        j: int,  # j = j (1) - controller edge index - type int scalar
    ) -> (
        int  # k = k (ticks) - tick of controller edge j - type int scalar
    ):
        # nominal edges satisfy (k-phase)%period=0, so edge j is at phase + j*period.
        return self.P.phase + j * self.P.period

    # declared line of every ring (B, N) — tx.assignment when valid, else channel_plan.ring_to_line.
    # axes - B = worlds, N = rings.
    def _helper_declared_lines(
        self: ReferenceEngine,  # self = engine (mixed units) - one-tick NumPy reference engine built from a Plant - type ReferenceEngine
    ) -> (
        np.ndarray  # lines = line (1) - declared laser line of every ring, shape (B, N) - type int ndarray
    ):
        ring_to_line = np.asarray(self.P.ring_to_line)
        assignment = self.act.assign
        # use tx.assignment where it names a valid line, else channel_plan.ring_to_line.
        return np.where((assignment >= 0) & (assignment < self.L), assignment, ring_to_line[None, :])

    # controller edge
    # release every sensor bank at edge k.
    # returns the sensor values and new-sample flags of the channels.
    def _io_release_sensor_channels(
        self: ReferenceEngine,  # self = engine (mixed units) - one-tick NumPy reference engine built from a Plant - type ReferenceEngine
        k: int,  # k = k (ticks) - controller edge tick - type int scalar
    ) -> tuple[
        dict,  # return[0] = y (channel units) - released sensor arrays keyed by channel name - type dict
        dict,  # return[1] = new (1) - new-sample flags keyed by channel name - type dict
    ]:
        B, N = self.B, self.N
        last = self.last

        # the sensor bank calls this with no arguments when it closes the threshold-count window.
        bitstat = partial(self._physics_sample_bitstat_window, k, last)

        sensors, new = self.sensors.io_release_sensor_channels(
            k,
            heater_applied=self.heater.io_latched_heater_codes.astype(np.uint16),
            bias_applied=self.bias.io_latched_bias_codes.astype(np.uint16),
            bitstat=bitstat,
        )
        # keep only the channels that the controller spec exposes.
        sensors = {kk: v for kk, v in sensors.items() if kk in self.spec.channels}
        new = {kk: v for kk, v in new.items() if kk in self.spec.channels}
        return (
            sensors,
            new,
        )

    # sample the bit-statistics monitor window at edge k from the per-level drop powers and monitor state kept in last.
    # _io_release_sensor_channels hands this to the sensor bank, which runs it before releasing the data-path counts.
    def _physics_sample_bitstat_window(
        self: ReferenceEngine,  # self = engine (mixed units) - one-tick NumPy reference engine built from a Plant - type ReferenceEngine
        k: int,  # k = k (ticks) - controller edge tick - type int scalar
        last: dict,  # last = state (mixed units) - ring outputs, ones density, background power and detector and ADC temperatures kept from the previous tick, or the reset state before the first tick - type dict
    ) -> (
        None  # return = None - updates the data-path bank's threshold-count window in place - type None
    ):
        # pass the level-one and level-zero drop powers with the threshold, density, background, temperatures, gain and laser noise.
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

    # release sensors, step the controller, then validate and queue its commands.
    # record the packed observation.
    # round-robin edges update only the active ring.
    # service a pending controller reset before its step.
    # copy clipped commands back to a compiled controller's held vector before queuing them.
    def _io_exchange_controller_edge(
        self: ReferenceEngine,  # self = engine (mixed units) - one-tick NumPy reference engine built from a Plant - type ReferenceEngine
        k: int,  # k = k (ticks) - controller edge tick - type int scalar
        controller: Controller | None,  # controller = controller (1) - controller stepped through its Python interface, or None for open loop - type Controller or None
    ) -> (
        None  # return = None - records the observation and queues validated commands in place - type None
    ):
        sensors, new = self._io_release_sensor_channels(k)
        # round-robin edge j serves ring j modulo N.
        active_ring = self.edge_j % self.N if self.spec.schedule == "round_robin" else -1
        obs = self.spec.layout.packing_observations(k, sensors, new, active_ring)
        self.obs_log[k] = obs
        # open loop records the observation but sends no command.
        if controller is None:
            return
        command_vector = self.act.act[:, :self.maps.act_size]
        held = command_vector.copy()                          # the held command of the edge (before a reset or the step)
        if np.any(self._ctrl_reset):
            # a scenario controller reset latched since the last edge - the controller restarts before it steps (the kernel's MODE_COMPILED edge and the runner's Python path)
            controller.reset(self.spec)
            self._ctrl_reset[:] = False
        active = None
        # round-robin edges mark only the active ring as served.
        if active_ring >= 0:
            active = np.zeros(self.N, dtype=bool)
            active[active_ring] = True
        actions = controller.step(Observation(k, self.dt, sensors, new, active))
        # round robin - only the active ring's element of every per-ring (B, N) channel is applied (the others keep the held command of the edge), then validated, clipped and counted as in the kernel
        actions = helper_merge_round_robin(self.spec, actions, held, active_ring)
        validated_actions = self.plant.validator.validation_actions(actions)
        self.spec.layout.packing_actions(validated_actions, command_vector)
        # a compiled controller exposes a held command vector of the same shape.
        if getattr(controller, "act", None) is not None and controller.act.shape == command_vector.shape:
            controller.act[...] = command_vector              # the held command is the clipped one, as in the kernel
        self.act.io_enqueue_controller_actions(k, self.act.act)

    # one tick
    # advance all worlds over [k, k+1) in the compiled event order.
    # handle the controller edge and command latches first.
    # evaluate scenario inputs, laser, data, bias, and optics.
    # assemble heat sources, solve heater power and self-heating, then advance sensors.
    # compute independent endpoint Truth and oracle values, append the trace, and return that Truth dictionary.
    # axes - B = worlds, N = rings per world, L = laser lines.
    def physics_advance_one_tick(
        self: ReferenceEngine,  # self = engine (mixed units) - one-tick NumPy reference engine built from a Plant - type ReferenceEngine
        controller: Controller | None = None,  # controller = controller (1) - controller stepped through its Python interface, or None for open loop - type Controller or None
    ) -> (
        dict  # truth = truth (mixed units) - endpoint Truth fields of this tick keyed by name - type dict
    ):
        # k is the tick at the start of the interval.
        k = self.tick
        # P is the packed device parameter record shared with the compiled engine.
        pp, thermal_system, B, N, L, P = self.pp, self.sys, self.B, self.N, self.L, self.P
        # handle the controller edge first, as in the compiled event order.
        if k == self._helper_edge_tick(self.edge_j):
            self._io_exchange_controller_edge(k, controller)
            # consume this controller edge so the next tick checks the following one.
            self.edge_j += 1
        heater_cmd, heater_valid, bias_cmd, bias_valid, popped = self.act.io_release_controller_actions(k)
        popped_r = heater_valid.copy()
        # scenario signals at both interval ends k and k+1.
        ev0 = self.arr.assembly_signals_at_tick(k, self.cache)
        # the endpoint sample supplies the final value for inputs that vary across this tick.
        ev1 = self.arr.assembly_signals_at_tick(k + 1, self.cache)
        # remember a rising reset fault until the next controller edge.
        reset_signal = np.asarray(ev0["fault.controller_reset"]).reshape(B, -1)[:, 0] >= 0.5
        # latch the rising edge once, even when the fault stays high for several plant ticks.
        self._ctrl_reset |= reset_signal & ~self._ctrl_reset_prev
        self._ctrl_reset_prev = reset_signal
        # laser lines, the turn-on ramp of the laser_ramp reset protocol, chip input
        enable_factor = np.clip(ev0["laser.line_enable"], 0.0, 1.0)
        # a power change of ten decibels multiplies laser power by ten.
        f_hz, p_w = self.laser.physics_emit_tick(
            k,
            enable=enable_factor,
            f_offset_hz=ev0["laser.dfreq_hz"],
            p_scale=10.0 ** (ev0["laser.power_delta_db"] / 10.0),
            tune_codes=self.act.tune,
        )
        ramp = 1.0
        # 'laser_ramp' (protocol 0) increases laser power from zero over the reset ramp ticks.
        if self.protocol == 0 and self.ramp_ticks > 0:
            # the ramp fraction rises linearly from the reset tick and is clipped to [0, 1].
            ramp = min(max((k - self.k_reset + 1) / self.ramp_ticks, 0.0), 1.0)
        # convert the input-loss change in dB to a linear power factor, 10^(-dB/10).
        loss = 10.0 ** (-ev0["optical.input_loss_delta_db"] / 10.0)
        input_transmission = np.asarray(pp.laser.input_transmission, float).reshape(-1, 1)
        # chip input power is the laser power times input transmission, loss factor and ramp.
        p_chip = p_w * input_transmission * loss * ramp
        # vacuum wavelength lambda = c / f.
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
        # apply the rounded code offset only on rings with the glitch flag.
        code_add = np.where(fault & FAULT_DAC_GLITCH, np.rint(ev0["fault.dac_glitch_codes"]), 0).astype(np.int64)
        # bias DAC (scenario-owned absolute bias, or the controller's command)
        # z is the unit-variance normal draw for each bias converter on this tick.
        z = np.zeros((B, N))
        # draw one normal value per world and ring from the dac_bias stream at tick k.
        for b in range(B):
            # one draw per ring of world b.
            for n in range(N):
                z[b, n] = rng.helper_normal_draw(self.bias_key[b], n, k, 0)
        # bias_ctrl is 0 when tx.bias is not bound to the controller, so the scenario owns the bias.
        if P.bias_ctrl == 0:
            bias_params = self.plant.bias_params
            scenario_bias_v = ev0["tx.bias_v"]
            scenario_bias_v = np.where(np.isfinite(scenario_bias_v), scenario_bias_v, bias_params.v_min_v)
            # quantize the scenario bias voltage to the nearest code above v_min, within the code range.
            scenario_bias_codes = np.clip(
                np.rint((scenario_bias_v - bias_params.v_min_v) / bias_params.physics_bias_voltage_per_code), 0, bias_params.helper_maximum_bias_code
            ).astype(np.int64)
            bias_output = self.bias.physics_bias_tick(k, cmd=scenario_bias_codes, z=z, v_offset=ev0["tx.bias_offset_v"])
        else:
            # otherwise apply the controller's queued bias command.
            bias_output = self.bias.physics_bias_tick(
                k, cmd=bias_cmd, cmd_valid=bias_valid, z=z, v_offset=ev0["tx.bias_offset_v"]
            )
        # NRZ levels
        # the drive swing is scaled by the scenario data.swing_scale.
        swing = np.asarray(P.drv_swing) * ev0["data.swing_scale"]
        v_lo, v_hi, fl = np.zeros((B, N)), np.zeros((B, N)), np.zeros((B, N), np.int8)
        # compute each world's level voltages from its average bias and drive swing.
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
        # evaluate each world's ring optical inputs and fill its self-heating rows.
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
            # average the series resistance of the two binary data levels.
            r_s[b] = 0.5 * (rs[:, 0] + rs[:, 1])
            self.shift[b] = shift
            # write this world's inputs into its named self-heating views.
            views = self._packing_view_self_heating_rows(b)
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
            # chip input power, data density and per-level optical inputs.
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
            # c times the round-trip group delay equals group index times path length in the phase derivative.
            dpl[:] = 2.0 * math.pi * C0 * ring_optics["trt"] / (xs * xs)
            rp = phase_params.ring[b]
            # rebase each ring's thermal tuning coefficients at its current temperature.
            for n in range(N):
                tref[n] = self.t_ring[b, n]
                s0[n], beta[n] = phase.physics_rebase_thermal_tuning_coefficients(
                    self.t_ring[b, n], rp[n, phase.RING_PARAMETER_COLUMN_THERMAL_TUNING_SLOPE], rp[n, phase.RING_PARAMETER_COLUMN_RELATIVE_THERMAL_TUNING_CURVATURE], rp[n, phase.RING_PARAMETER_COLUMN_TUNING_EXPANSION_TEMPERATURE]
                )
            # the engine's cumulative-table form (equal to electrical.physics_effective_swing_capacitance_row to 1e-12, tests/verification/test_kernel_parity.py), so that the parity can be bit for bit
            kernel.physics_swing_capacitance_row(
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
        # switching heat of each world's junction and driver.
        for b in range(B):
            # the driver counts as enabled where data.driver_enable is at least one half.
            driver_enable = (ev0["data.driver_enable"][b] >= 0.5).astype(float)
            # capacitive switching loss depends on the voltage swing between logic levels.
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
        # build the thermal source vectors at both interval ends k and k+1.
        for u, ev in ((u0, ev0), (u1, ev1)):
            # place each ring's junction and driver heat at its source index.
            for n in range(N):
                # skip rings without a junction heat source.
                if thermal_system.junction_src.size > n and thermal_system.junction_src[n] >= 0:
                    u[:, thermal_system.junction_src[n]] = junction_heat_w[:, n]
                # skip rings without a driver heat source.
                if thermal_system.driver_src.size > n and thermal_system.driver_src[n] >= 0:
                    u[:, thermal_system.driver_src[n]] = driver_heat_w[:, n]
            # aggressor sources take the scenario's aggressor powers.
            if thermal_system.aggressor_src.size:
                u[:, thermal_system.aggressor_src] = ev["thermal.aggressor_w"]
            u[:, thermal_system.heater_src] = self.u_heater
            u[:, thermal_system.wg_src] = self.p_prev
        # the base temperature with the XPU rise at k + 1.
        t_base_end = ev1["thermal.t_base_k"][:, 0] + ev1["thermal.xpu_rise_k"][:, 0]
        # linear-hold coefficients over one tick.
        # a is the surviving fraction of the previous thermal state for each pole.
        a, c0, c1 = self.coef
        pre = np.zeros((B, N))
        # g is the heater temperature rise in this tick per watt of its own endpoint power.
        g = np.zeros((B, N))
        # separate each heater observer's known heat from its heater-source gain.
        for b in range(B):
            # one observer per ring of world b.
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
        # the heater sees the base temperature plus its known heat, with in-tick rise g per watt.
        heater_output = self.heater.physics_heater_tick(
            k, heater_cmd, heater_valid, t_base_end[:, None] + pre, g, code_add=code_add
        )
        # the new heater power is the heater source at both interval ends.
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
        # carry the solved powers and temperatures into the next tick.
        self.p_prev[:] = self.p_new
        self.t_branch[:] = self.t_new
        self.t_ring[:] = self.t_new
        self.t_heater[:] = self.t_obs[:, thermal_system.heater_obs]
        # sensors of the interval
        out_r = np.stack([self._packing_view_self_heating_rows(b).out_r for b in range(B)]).copy()
        out_rl = np.stack([self._packing_view_self_heating_rows(b).out_rl for b in range(B)]).copy()
        out_l = np.stack([self._packing_view_self_heating_rows(b).out_l for b in range(B)]).copy()
        # sum incoming power across laser lines to obtain each monitor’s background illumination.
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
        # the receiver sees the level-one minus level-zero bus power on each ring's declared line.
        declared_lines = self._helper_declared_lines()
        bidx = np.arange(B)[:, None]
        nidx = np.arange(N)[None, :]
        # modulation amplitude is the magnitude of the power difference between the two logic levels.
        oma = np.abs(
            out_rl[bidx, optics.RING_LINE_OUTPUT_ROW_LEVEL_ONE_BUS_OUTPUT_POWER, nidx, declared_lines]
            - out_rl[bidx, optics.RING_LINE_OUTPUT_ROW_LEVEL_ZERO_BUS_OUTPUT_POWER, nidx, declared_lines]
        )
        # accumulate receiver errors from that amplitude.
        self.dp.physics_accumulate_receiver_errors(k, oma)
        # sample temperature sensors only when the bank has any (S > 0).
        if self.temps.hw.S:
            self.temps.physics_sample_temperature_tick(k, self.t_obs[:, thermal_system.temp_obs])
        # heater readback exists only with readback hardware.
        if self.rbk is not None:
            self.rbk.physics_sample_heater_readback_tick(k, heater_output.v_v, heater_output.i_a)
        # Truth (NumPy, independent of mrm.sim.kernel.physics_record_world_truth)
        from mrm.sim.reference_outputs import packing_reference_truth, physics_reference_oracle

        truth = packing_reference_truth(
            self,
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
        # refresh the oracle once its period has elapsed.
        if self.oracle_on and k + 1 > self.oracle_next:
            physics_reference_oracle(self, lam, declared_lines, rho)
            # schedule the next oracle evaluation one period later.
            self.oracle_next = k + int(P.oracle_period)
        # add oracle, lock reference, popped commands, bits and register codes to Truth.
        truth["oracle_reloma"] = self.oracle.copy()
        truth["lock_ref"] = self.lock_ref.copy()
        truth["oracle_unr"] = self.oracle_unr.copy()
        truth["popped"] = popped_r
        truth["bits"] = self.dp.nb.astype(float).copy()
        truth["reg"] = self.heater.io_latched_heater_codes.copy()
        # keep every tick's Truth for metrics computed from the full trace.
        self.trace.append(truth)
        # keep this tick's outputs for the next controller-edge release.
        self.last = {
            "rho": rho.copy(),
            "dens": np.asarray(ev0["data.ones_density"], float).copy(),
            "out_r": out_r,
            "p_bg": p_bus,
            "t_pd": t_pd,
            "t_adc": t_adc,
        }
        # advance to the next tick.
        self.tick = k + 1
        return truth

    # runs
    # advance n_ticks ticks.
    def physics_advance_ticks(
        self: ReferenceEngine,  # self = engine (mixed units) - one-tick NumPy reference engine built from a Plant - type ReferenceEngine
        n_ticks: int,  # n_ticks = n (ticks) - number of ticks to advance - type int scalar
        controller: Controller | None = None,  # controller = controller (1) - controller stepped through its Python interface, or None for open loop - type Controller or None
    ) -> (
        None  # return = None - advances the engine and appends each tick's Truth to the trace - type None
    ):
        # repeat the one-tick step.
        for _ in range(int(n_ticks)):
            self.physics_advance_one_tick(controller)

    # (T, B, N) trace of a Truth field.
    # axes - T = stored ticks, B = worlds, N = rings.
    def helper_stacked_truth_field(
        self: ReferenceEngine,  # self = engine (mixed units) - one-tick NumPy reference engine built from a Plant - type ReferenceEngine
        name: str,  # name = field (1) - Truth field name - type str
    ) -> (
        np.ndarray  # trace = values (field units) - the field at every stored tick, shape (T, B, N) - type ndarray
    ):
        # stack the stored ticks along a new leading axis.
        return np.stack([t[name] for t in self.trace])

    # compute independent metrics from the full stored trace and lock references.
    # axes - B = worlds, N = rings.
    def validation_full_trace_metrics(
        self: ReferenceEngine,  # self = engine (mixed units) - one-tick NumPy reference engine built from a Plant - type ReferenceEngine
        k0: int | None = None,  # k0 = k0 (ticks) - scoring start tick, or None for the reset tick - type int or None
        reg0: np.ndarray | None = None,  # reg0 = codes (codes) - initial heater registers, shape (B, N), or None for the stored ones - type int ndarray or None
    ) -> (
        dict  # scores = metrics (mixed units) - metrics computed from the full trace - type dict
    ):
        plant = self.plant
        trace = self.helper_stacked_truth_field
        # default to the stored reset registers and reset tick.
        return validation_scores_from_full_trace(plant.metrics_spec, self.dt, det_m=trace("detuning_m"), order=trace("order"),
                                  wrong=trace("wrong"), reloma=trace("reloma"), oracle=trace("oracle_reloma"),
                                  oracle_unr=trace("oracle_unr"), p_heater_w=trace("p_heater_w"),
                                      p_abs_w=trace("p_abs_w"),
                                  reg=trace("reg"), popped=trace("popped"), ber=trace("ber"), bits=trace("bits"),
                                  code_lo=int(plant.P.he_lo), code_hi=int(plant.P.he_hi),
                                  reg0=self.reg0 if reg0 is None else reg0,
                                  k0=self.k_reset if k0 is None else k0, lock_ref_m=trace("lock_ref"))
