# run a bank of rings through the compiled engine and expose its Python interface.
# B simulated worlds share one realized bank layout.
# each world has its own state, scenario values, noise streams, sensors, controller interface, metrics, and optional recorded traces.
# assembly_engine_records packs physical parameters into KParams and state arrays into KState.
# their field names come from mrm.sim.state_spec.
# mrm.sim.runner uses this same Plant for Python and compiled controllers.
# plant = Plant(pp, scenario, spec)
# plant.assembly_reset_trajectory(noise_seed=0)
# plant.physics_advance_with_commands({"tx.heater": codes}, n_ticks=1000)
# sensors, new = plant.io_sample_sensors()
# truth = plant.io_snapshot_physical_state()
# advance takes integer ticks, not seconds.
# commands first wait for controller latency, then pass through DAC latency, slew, and settling.
# sensor samples become available at controller edges even without a controller.
# sample_sensors returns the observation from the last released edge.
# Truth exposes physical state for analysis.
# registered controllers receive sensor channels only.
# world b uses noise_seed+b and scenario_seed+b.
# reset can change noise keys.
# it preserves device draws from pp.seeds['device'].
# the reset protocol specifies thermal history because a bistable ring can have different temperatures for the same inputs.
from __future__ import annotations

import math, numpy as np
from collections.abc import Callable
from mrm.control.api import CompiledController, ActionValidator, ControllerSpec
from mrm.params.realize import PlantParams
from mrm.plant import optics
from mrm.plant.bank.arrays import (
    packing_copy_controller_buffer, packing_share_controller_buffer, helper_retain_settled_worlds,
    validation_check_kernel_storage,
)
from mrm.plant.bank.inputs import assembly_plant_heater_inputs
from mrm.plant.bank.truth import Truth
from mrm.plant.io import (
    AM_DST, AM_OFFSET, AM_SIZE, DST_BIAS, DST_HEATER, ChannelMaps, io_enqueue_command_vector,
)
from mrm.scenarios.generators import SI_NC, Scenario
from mrm.sim import kernel
from mrm.sim.metrics import TRUTH_FIELDS, MetricsSpec, packing_run_scores
from numpy.typing import ArrayLike
from typing import Any, Mapping


# dt_max_k bounds |T-T_ref| (K), with T_ref taken at the step start.
# the compiled and reference plants use the same fixed 50 K bound for every step length.
# in operation, a tick shifts ring temperature by mK, or up to about 18 K for a cold full-scale heater step.
# auto substeps also obey sim.max_detuning_step_pm.
# initial DC iterations can exceed 50 K - about 100 K from branch_low or 270 K from branch_high.
# the first tick after an endpoint reset can move about 77 K.
# above the bound, the curvature estimate is low by ((1+abs(beta)*dT)/(1+50*abs(beta)))^2.
# without backscatter, the 1.25 curvature margin covers dT <= (sqrt(1.25)*(1+50*abs(beta))-1)/abs(beta).
# that limit is 136 K at nominal lightmatter_2026_eight_ring_transmitter beta - beyond it, the solver's no-skip guarantee is not certified.
# test_engine_warm_start.py checks that nominal lightmatter_2026_eight_ring_transmitter still reaches the state obtained with a covering bound.
DEFAULT_SH_DT_MAX_K = 50.0

# |F| tolerance of the implicit self-heating solve (K).
# 1e-7 K (7e-6 pm of resonance at 70 pm/K) instead of a tighter 1e-9 K saves about one Newton evaluation per ring and tick (design choice - tested in tests/verification/test_engine_physics.py against 1e-10 K).
DEFAULT_SH_TOL_K = 1e-7

_NEVER = -(1 << 62)    # "last update" tick before any update — the first DAC register write always passes


# advance B worlds of one realized ring bank.
# pp supplies realized physical parameters.
# scenario defaults to static.
# spec is a ControllerSpec whose period sets sensor release edges.
# controller_latency_ticks sets the controller's command delay.
# noise_seed and scenario_seed set separate random streams.
# metrics selects online accumulators.
# record selects traces, with record_ticks sizing their buffers for the expected run length.
# substep_policy is 'fixed' or 'auto'.
# auto_max_ticks bounds auto steps in powers of two, default 64.
# fast_kernel enables a compiled controller's fast path.
# oracle computes reference relOMA for the OMA penalty.
# histogram enables detuning histograms.
# defaults otherwise come from pp.timing.
class Plant:

    # build the physical bank and hardware interfaces at a common tick and layout.
    def __init__(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
        pp: PlantParams,  # pp = parameters (mixed units) - realized hardware and physical coefficients per world - type PlantParams
        scenario: Scenario | None = None,  # scenario = scenario (mixed units) - time-dependent laser, temperature, traffic and fault inputs - type Scenario or None
        spec: ControllerSpec | None = None,  # spec = layout (mixed units) - controller channel dimensions, ranges and clock - type ControllerSpec or None
        *,
        cfg: Any | None = None,  # cfg = config (mixed units) - optional source passed to ControllerSpec.assembly_from_config when no controller specification is supplied - type Config-compatible object or None
        controller_latency_ticks: int = 0,  # controller_latency_ticks = d_ctrl (ticks) - digital controller delay before a command can latch - type int scalar
        noise_seed: int = 0,  # noise_seed = seed_noise (1) - first world’s measurement-noise seed - type int scalar
        scenario_seed: int = 0,  # scenario_seed = seed_scenario (1) - first world’s scenario seed - type int scalar
        metrics: MetricsSpec | None = None,  # metrics = metrics (mixed units) - experiment scoring settings - type MetricsSpec or None
        record: Any | None = None,  # record = records (mixed units) - trace names, sampling windows and reductions - type Any or None
        record_ticks: int = 0,  # record_ticks = n_record (ticks) - recording horizon for trace allocation - type int scalar
        substep_policy: str | None = None,  # substep_policy = policy (1) - fixed or automatic thermal step selection - type str scalar or None
        auto_max_ticks: int = 64,  # auto_max_ticks = h_max (ticks) - largest requested automatic thermal substep - type int scalar
        fast_kernel: bool = False,  # fast_kernel = fast (1) - enable the fast controller callback when available - type bool scalar
        oracle: bool = True,  # oracle = oracle (1) - enable the ideal operating-point calculation for scoring - type bool scalar
        histogram: bool | None = None,  # histogram = histogram (1) - whether to retain binned lock-error metrics - type bool scalar or None
        calibrate_aggressors: bool = True,  # calibrate_aggressors = calibrate (1) - fit unresolved aggressor drive powers on construction - type bool scalar
        sh_tol_k: float = DEFAULT_SH_TOL_K,  # sh_tol_k = epsilon_T (K) - thermal convergence tolerance - type float scalar
    ) -> (
        None  # return = None - construct the bank and initialize its first physical and digital state - type None
    ):
        from mrm.plant.bank.engine_records import assembly_engine_records

        self.pp = pp
        self.sh_tol_k = float(sh_tol_k)
        B, N, L = int(pp.batch), int(pp.n_rings), int(pp.n_lines)
        self.B, self.N, self.L = B, N, L
        self.dt = float(pp.timing.dt_s)
        # These heat paths belong to the realized device and include the observers needed during a tick.
        sysm = pp.thermal.system
        # the engine needs a realized thermal system to convert dissipated powers into temperatures.
        if sysm is None:
            raise ValueError("PlantParams has no thermal system (realize with thermal_hook='auto')")
        self.sys = sysm
        # an omitted scenario holds all external conditions at their nominal values.
        sc = Scenario(name="static") if scenario is None else scenario
        self.aggressor_calibration = {}
        # only unresolved targets require a conversion from temperature or wavelength to applied watts.
        if sc.helper_uncalibrated_sites and calibrate_aggressors:
            sc, self.aggressor_calibration = assembly_plant_heater_inputs(sc, pp)
        self.scenario = sc
        # derive a controller interface when the caller supplied the configuration alone.
        if spec is None:
            # the port layout cannot be inferred without either a spec or a configuration.
            if cfg is None:
                raise ValueError("Plant needs a ControllerSpec (or cfg to build one)")
            spec = ControllerSpec.assembly_from_config(cfg, n_batch=B, nominal=cfg, scenario_drives=sc.helper_owned_actuators,
                                              scenario_offsets=sc.helper_offset_actuators)
        # hardware and controller dimensions must agree before flat arrays can be shared.
        if spec.n_batch != B or spec.n_rings != N or spec.n_lines != L:
            raise ValueError(f"spec is for (B, N, L) = {(spec.n_batch, spec.n_rings, spec.n_lines)}, the plant has "
                             f"{(B, N, L)}")
        # unequal tick durations would assign different physical times to the same command edge.
        if abs(spec.tick_s - self.dt) > 1e-15 * self.dt:
            raise ValueError("spec.tick_s differs from pp.timing.dt_s")
        self.spec = spec
        self.maps = ChannelMaps.packing_channel_maps(spec)
        self.validator = ActionValidator(spec)
        # controller delay precedes all later DAC and sensor latencies.
        self.controller_latency_ticks = int(controller_latency_ticks)
        self.noise_seed = int(noise_seed)
        self.scenario_seed = int(scenario_seed)
        # use the explicit substep policy when provided and otherwise read the realized timing choice.
        pol = substep_policy if substep_policy is not None else ("fixed", "auto")[int(pp.timing.substep_policy)]
        # the engine implements only fixed and automatic substep selection.
        if pol not in ("fixed", "auto"):
            raise ValueError("substep_policy must be 'fixed' or 'auto'")
        self.substep_policy = pol
        # construct default scoring settings when the experiment supplies none.
        self.metrics_spec = MetricsSpec() if metrics is None else metrics
        self._record_specs = record
        self._record_ticks = int(record_ticks)
        self._fast_on = bool(fast_kernel)
        self._oracle_on = bool(oracle) and self.metrics_spec.oracle
        # scoring relative to an oracle requires actually evaluating that oracle.
        if self.metrics_spec.lock_reference == "oracle" and not self._oracle_on:
            raise ValueError("metrics lock_reference='oracle' needs the oracle (Plant(oracle=True))")
        self._histogram = histogram
        # automatic intervals are powers of two bounded by the requested tick limit.
        amp = int(max(0, math.floor(math.log2(max(int(auto_max_ticks), 1))))) if pol == "auto" else 0
        self._au_max_pow = amp
        assembly_engine_records(self, amp)
        self._ctrl = None
        self.n_threads = None
        # start each independent bank with an empty timeline and reusable simulation state.
        self.tick = 0
        self.assembly_reset_trajectory()

    # reset
    # restore every world to its defined starting state at tick k0.
    # thermal history matters when the same inputs support a cold and a hot equilibrium.
    # 'laser_ramp' increases laser power from zero over pp.timing.reset_ramp_ticks.
    # 'branch_low' turns lasers on and starts the root search from the cold end.
    # 'branch_high' starts from the hot end.
    # protocol defaults to pp.timing.reset_protocol.
    # heater_code sets initial heater registers, default code_min.
    # bias_code defaults to scenario bias at k0, or zero when the controller owns bias.
    # noise_seed changes noise keys, not device draws.
    # settle=True replaces cold thermal lags with a settled state at the held inputs.
    # it requires
    # branch_low or branch_high.
    # settle_info reports the result, or None when settle=False.
    # axes - B = simulated worlds, N = rings or lanes.
    def assembly_reset_trajectory(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
        noise_seed: int | None = None,  # noise_seed = seed_noise (1) - first world’s measurement-noise seed - type int scalar or None
        *,
        k0: int = 0,  # k0 = k_0 (ticks) - tick at which reset establishes the initial state - type int scalar
        protocol: str | None = None,  # protocol = protocol (1) - laser ramp or low or high temperature branch initialization - type str scalar or None
        heater_code: ArrayLike | None = None,  # heater_code = c_H0 (codes) - reset heater DAC command per ring - type array-like, broadcast to (B,N) or None
        bias_code: ArrayLike | None = None,  # bias_code = c_bias0 (codes) - reset bias DAC command per ring - type array-like, broadcast to (B,N) or None
        settle: bool = False,  # settle = settle (1) - whether to seek a steady thermal history immediately after reset - type bool scalar
    ) -> (
        None  # return = None - initialize a new trajectory with the requested thermal history - type None
    ):
        from mrm.plant.bank.initial_state import assembly_reset_device_state

        assembly_reset_device_state(self, noise_seed, k0=k0, protocol=protocol, heater_code=heater_code, bias_code=bias_code)
        self.settle_info = None
        # a requested warm start needs a settled thermal history after resetting the stochastic and digital state.
        if settle:
            self.settle_info = self.solver_settled_thermal_state(heater_code=heater_code, bias_code=bias_code)

    # find a warm starting state from the held inputs immediately after reset.
    # run the same engine with each lag's infinite-step coefficients — a=0, c0=0, c1=residue.
    # each iteration includes implicit self-heating, heater TCR, bias, NRZ levels, and data-activity heat.
    # the first root search starts from the reset branch.
    # later searches continue from the previous root.
    # cross-ring optical heat and heater TCR use the previous iterate.
    # their small gains permit convergence.
    # this is the engine's fixed point, rather than a separate steady-state model.
    # hold both scenario endpoints at reset tick k0.
    # otherwise early events would affect the starting state before their scheduled time.
    # ticks still advance internally, so noise, PRBS positions, and optional laser drift change each iteration.
    # laser drift is zero by default.
    # stop each world independently after at least three iterations when every ring changes by less than tol_k.
    # freeze that world's result so batching does not change it.
    # lightmatter_2026_eight_ring_transmitter noise moves the fixed point by about 0.5 mK per tick.
    # the default 2 mK threshold is a settling criterion, not solver precision.
    # reset sensors, metrics, records, edges, registers, and noise again.
    # retain only thermal states, observer temperatures, source powers, and the solved ring/heater/PD temperatures and powers.
    # pass the same heater_code and bias_code used for reset.
    # iterations is the largest per-world count.
    # iterations_per_world and converged_per_world have shape (B,).
    # converged requires every world to pass.
    # max_delta_k is the largest final temperature change.
    # selfheat_not_converged_last counts failed ring solves in each world's last iteration.
    # max_step_k is the largest temperature change during any iteration.
    # sh_dt_max_k is the temperature range covered by the optical curvature bounds.
    # first iterations can exceed it — about 100 K from branch_low or 240 K from branch_high in nominal lightmatter_2026_eight_ring_transmitter.
    # see DEFAULT_SH_DT_MAX_K.
    # axes - B = simulated worlds, N = rings or lanes.
    def solver_settled_thermal_state(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
        *,
        heater_code: ArrayLike | None = None,  # heater_code = c_H0 (codes) - reset heater DAC command per ring - type array-like, broadcast to (B,N) or None
        bias_code: ArrayLike | None = None,  # bias_code = c_bias0 (codes) - reset bias DAC command per ring - type array-like, broadcast to (B,N) or None
        max_iter: int = 200,  # max_iter = n_max (1) - maximum number of DC settling iterations per reset - type int scalar
        tol_k: float = 2e-3,  # tol_k = epsilon_T (K) - thermal convergence tolerance - type float scalar
    ) -> (
        dict  # return = report (mixed units) - per-world convergence, residual changes and solver counts - type dict
    ):
        from mrm.plant.bank.initial_state import assembly_reset_device_state, assembly_initial_adc_temperatures

        # settling belongs at the reset boundary because its held forcing assumes the initial scenario values.
        if self.tick != self.k_reset:
            raise RuntimeError("settle() must follow reset() directly")
        P0 = self.P
        # this fixed point starts on the laser-on branch selected at reset. a dark laser ramp has no such initial branch.
        if int(P0.reset_protocol) == 0:
            raise ValueError("settle needs the reset protocol branch_low or branch_high (lasers on at the start); "
                             "laser_ramp starts dark")
        k0 = int(self.tick)
        B = self.B
        shape = P0.th_a.shape                                              # (B|1, n_pow, M)
        thermal_residues = np.asarray(self.sys.res_k_per_w, np.float64)
        c1 = np.ascontiguousarray(np.broadcast_to(thermal_residues[:, None, :], shape), dtype=np.float64).copy()
        held_signals = np.array(P0.sc_sig_i, dtype=np.int64, order="C", copy=True)
        held_signals[:, SI_NC] = 0                     # no signal is evaluated — S.sc_v0/sc_v1 retain the values at k0
        self.P = P0._replace(th_a=np.zeros(shape), th_c0=np.zeros(shape), th_c1=c1,
                             policy=type(P0.policy)(kernel.POLICY_FIXED), sc_sig_i=held_signals)
        S = self.S
        names = ("th_x", "th_t_obs", "th_g", "th_u0", "th_u1")
        rows = [kernel.RF_P_PREV, kernel.RF_T_RING, kernel.RF_T_HEATER, kernel.RF_T_PD, kernel.RF_T_NEW,
                kernel.RF_P_NEW, kernel.RF_HE_P, kernel.RF_P_ABS]     # the per-ring thermal rows that the settle keeps
        kept_thermal_state = {name: getattr(S, name).copy() for name in names}
        kept_ring_state = S.ring_float[:, rows, :].copy()

        previous_temp_k = S.ring_float[:, kernel.RF_T_RING, :].copy()
        active_worlds = np.ones(B, bool)
        converged_worlds = np.zeros(B, bool)
        # record how many iterations each device needs before it leaves the active set.
        world_iterations = np.zeros(B, np.int64)
        # before the first DC iteration the temperature change has no finite estimate.
        world_delta_k = np.full(B, math.inf)
        # track maximum temperature jumps per world to expose excursions during the DC iteration.
        world_max_step_k = np.zeros(B)
        world_failed_solves = np.zeros(B, np.int64)
        iteration = 0
        # restore transient coefficients even if a steady-state iteration fails.
        try:
            # iterate the steady thermal map while holding the disturbance and heater command constant.
            for iteration in range(1, int(max_iter) + 1):
                failures_before = S.world_int[:, kernel.WI_N_FAIL].copy()
                self.physics_run_ticks(1, mode=kernel.MODE_OPEN)
                current_temp_k = S.ring_float[:, kernel.RF_T_RING, :]
                temp_change_k = np.max(np.abs(current_temp_k - previous_temp_k),
                    axis=1)                   # (B,) this iteration's change
                previous_temp_k = current_temp_k.copy()
                new_failed_solves = S.world_int[:, kernel.WI_N_FAIL] - failures_before
                world_iterations[active_worlds] = iteration
                world_delta_k[active_worlds] = temp_change_k[active_worlds]
                world_failed_solves[active_worlds] = new_failed_solves[active_worlds]
                # save the largest jump reached before this particular device converged.
                world_max_step_k[active_worlds] = np.maximum(world_max_step_k[active_worlds],
                    temp_change_k[active_worlds])
                # require several evaluations before treating a small temperature change as a settled branch.
                if iteration >= 3:
                    # only active devices can become newly converged on this iteration.
                    newly_converged = active_worlds & (temp_change_k < tol_k)
                    # freeze a device immediately when every ring in it meets the temperature tolerance.
                    if np.any(newly_converged):
                        helper_retain_settled_worlds(S, names, rows, kept_thermal_state, kept_ring_state, newly_converged)
                        converged_worlds |= newly_converged
                        active_worlds &= ~newly_converged
                # once every device is frozen another iteration cannot improve the starting states.
                if not np.any(active_worlds):
                    break
        finally:
            # restore physical transient coefficients before resetting counters at the real initial tick.
            self.P = P0
        # a device reaching the iteration cap retains its last iterate and an explicit failure flag.
        if np.any(active_worlds):
            helper_retain_settled_worlds(S, names, rows, kept_thermal_state, kept_ring_state, active_worlds)  # max_iter reached — retain the last iterate without declaring convergence
        assembly_reset_device_state(self, None, k0=k0, protocol=None, heater_code=heater_code, bias_code=bias_code)
        # restore only the saved thermal history so digital queues start from their reset state.
        S = self.S
        # copy back each lag and observer buffer for all selected worlds.
        for name, val in kept_thermal_state.items():
            getattr(S, name)[...] = val
        S.ring_float[:, rows, :] = kept_ring_state
        S.ring_float[:, kernel.RF_T_BRANCH, :] = S.ring_float[:, kernel.RF_T_RING, :]
        assembly_initial_adc_temperatures(self)                                  # monitor_pd — the settled PD temperature
        return {"iterations": int(iteration), "iterations_per_world": world_iterations.copy(),
            "max_delta_k": float(np.max(world_delta_k)),
                "converged": bool(np.all(converged_worlds)), "converged_per_world": converged_worlds.copy(),
                "selfheat_not_converged_last": world_failed_solves.copy(),
                    "max_step_k": float(np.max(world_max_step_k)),
                "sh_dt_max_k": float(P0.dt_max_k)}

    # running
    # share a reset CompiledController's arrays with the compiled engine.
    # controller parameters and state become engine arrays.
    # the held action starts from the plant's latched registers, as required by mrm.control.api.
    # keep an initial state copy for controller resets.
    def packing_bind_controller_buffers(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
        ctrl: CompiledController,  # ctrl = controller (mixed units) - compiled controller with its initialized state and action buffers - type CompiledController
    ) -> (
        None  # return = None - bind controller parameter, state and action buffers - type None
    ):
        # controller reset must establish state buffers before the engine binds them.
        if ctrl.state is None:
            raise RuntimeError("reset the compiled controller with this plant's spec first")
        # the flat action buffer must match the actuator layout of every device.
        if ctrl.act.shape != (self.B, self.maps.act_size):
            raise ValueError("controller act layout does not match the plant's spec")

        ctrl.state = tuple(packing_share_controller_buffer(self.B, a, d) for a, d in zip(ctrl.state, (np.int64, np.float64, np.int64, np.float64)))
        p_i, p_f, s_i, s_f = ctrl.state
        S = self.S._replace(ctrl_p_i64=p_i, ctrl_p_f64=p_f, ctrl_s_i64=s_i, ctrl_s_f64=s_f)
        S = S._replace(ctrl_s_i64_init=S.ctrl_s_i64.copy(), ctrl_s_f64_init=S.ctrl_s_f64.copy())
        # an empty action layout has no registers to synchronize.
        if self.maps.act_size:
            ctrl.act[...] = S.act[:, :self.maps.act_size]
            # share compatible action storage so Python and the compiled controller observe the same held commands.
            if ctrl.act.dtype == np.int64 and ctrl.act.flags.c_contiguous:
                S = S._replace(act=ctrl.act, act_popped=np.zeros_like(ctrl.act))
        # the controller now holds the command vector used to start this run.
        ctrl._act_synced = True
        self.S = S
        self._ctrl = ctrl
        self._run_block = None

    # restore a bound controller after its Python-side fault.controller_reset.
    # call after ctrl.reset(spec).
    # copy its new state into the engine arrays when shapes match.
    # otherwise bind new arrays and invalidate the compiled function cache.
    # Python step and fast_kernel must share state.
    # restore held heater and bias actions from latched DAC registers.
    # other actuators keep their held commands, matching the engine's _io_sync_held_command_a restart path.
    def packing_restore_controller_buffers(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
        ctrl: CompiledController,  # ctrl = controller (mixed units) - compiled controller with its initialized state and action buffers - type CompiledController
    ) -> (
        None  # return = None - synchronize reset controller state and held actions - type None
    ):
        # only the currently bound initialized controller can resume this plant’s state.
        if ctrl is not self._ctrl or ctrl.state is None:
            raise RuntimeError("restart_compiled: the controller is not the one bound to this plant")
        S = self.S
        rows = (S.ctrl_p_i64, S.ctrl_p_f64, S.ctrl_s_i64, S.ctrl_s_f64)
        # identical shapes permit the existing engine buffers to retain their identity.
        if all(np.shape(new) == np.shape(old) for new, old in zip(ctrl.state, rows)):
            # update every parameter and state bank because the controller reset may change any of them.
            for new, old in zip(ctrl.state, rows):
                old[...] = new
            ctrl.state = rows
        else:                                  # init gave other sizes — bind the new arrays (a new kernel type)
            ctrl.state = tuple(packing_copy_controller_buffer(self.B, a, d) for a, d in zip(ctrl.state, (np.int64, np.float64, np.int64, np.float64)))
            S = S._replace(ctrl_p_i64=ctrl.state[0], ctrl_p_f64=ctrl.state[1], ctrl_s_i64=ctrl.state[2],
                           ctrl_s_f64=ctrl.state[3], ctrl_s_i64_init=ctrl.state[2].copy(),
                           ctrl_s_f64_init=ctrl.state[3].copy())
            self._run_block = None
        n = self.maps.act_size
        # restore latched commands only for installed actuator channels.
        if n:
            act = S.act[:, :n]
            # actuator offsets locate the held register slice after a controller fault reset.
            for i in range(self.maps.act_map.shape[0]):
                row = self.maps.act_map[i]
                dst, o, sz = int(row[AM_DST]), int(row[AM_OFFSET]), int(row[AM_SIZE])
                if dst in (DST_HEATER, DST_BIAS):    # tx.heater, tx.bias — from the latched registers
                    act[:, o:o + sz] = S.ring_int[:, kernel.RI_HE_REG if dst == DST_HEATER else kernel.RI_BI_REG, :sz]
            # compatible command arrays can share storage across compiled and Python steps.
            if ctrl.act.shape == S.act.shape and ctrl.act.dtype == S.act.dtype:
                ctrl.act = S.act
            else:
                # copy the active command slice when buffer layouts prevent sharing.
                ctrl.act[...] = act
        # mark restored commands as synchronized before the next edge.
        ctrl._act_synced = True
        self.S = S

    # return the compiled run_block for the current array types.
    # compile once, then cache it.
    def cache_compiled_run_block(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    ) -> (
        Callable  # return = run_block (mixed units) - compiled simulation function specialized to current storage - type callable
    ):
        # validate and compile only when the current plant arrays have no cached run function.
        if self._run_block is None:
            validation_check_kernel_storage(self.P, "P")
            validation_check_kernel_storage(self.S, "S")
            self._run_block = kernel.assembly_world_block_runner(self.P, self.S)
        return self._run_block

    # advance up to n_ticks using MODE_OPEN, MODE_COMPILED, or MODE_PYTHON.
    # return ticks advanced.
    # the Python path can stop early at a controller edge.
    # every world must advance the same number of ticks, so Python controller edges cannot have per-world tick jitter.
    def physics_run_ticks(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
        n_ticks: int,  # n_ticks = n (ticks) - requested duration of the update - type int scalar
        *,
        mode: int = kernel.MODE_OPEN,  # mode = mode (1) - kernel execution mode for a Python, compiled or absent controller - type int scalar
        step_fn: Callable | None = None,  # step_fn = step (mixed units) - optional controller callback at an eligible edge - type callable or None
        fast_fn: Callable | None = None,  # fast_fn = step (mixed units) - optional controller callback at an eligible edge - type callable or None
        resume: bool = False,  # resume = resume (1) - resume a previously interrupted controller edge - type bool scalar
        n_threads: int | None = None,  # n_threads = n_thread (1) - optional kernel execution thread count - type int scalar or None
    ) -> (
        int  # return = n_done (ticks) - actual ticks advanced in all worlds - type int scalar
    ):
        # n counts the requested simulation ticks.
        n = int(n_ticks)
        # a nonpositive tick request ends before advancing any thermal or digital state.
        if n <= 0:
            return 0
        done = np.zeros(self.B, np.int64)
        fn = self.cache_compiled_run_block()
        # use the null controller at a missing callback slot while the plant still advances.
        fn(kernel.helper_null_controller_step if step_fn is None else step_fn, kernel.helper_null_controller_step if fast_fn is None else fast_fn,
           self.P, self.S, np.int64(self.tick), np.int64(n), np.int64(mode), np.int64(1 if resume else 0), done,
           n_threads=self.n_threads if n_threads is None else n_threads)
        # the Python clock can report only one tick count for the whole device batch.
        if np.any(done != done[0]):
            raise RuntimeError(f"worlds advanced by different tick counts {done}: the Python path needs edges shared "
                               "by every world (no tick jitter)")
        # the public tick advances by the work actually completed before the next edge.
        self.tick += int(done[0])
        return int(done[0])

    # issue actuator codes at the current tick, then advance n_ticks open-loop ticks.
    # inputs maps channel names to (B, ...) code arrays.
    # validate, clip, and count them as controller actions.
    # commands latch after controller latency, then pass through DAC latency, slew, and settling.
    # the queue grows when needed, including when commands arrive faster than the controller period.
    def physics_advance_with_commands(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
        inputs: Mapping[str, Any] | None = None,  # inputs = u (codes) - named actuator arrays with a leading world axis - type Mapping[str, Any] or None
        n_ticks: int = 1,  # n_ticks = n (ticks) - requested duration of the update - type int scalar
    ) -> (
        None  # return = None - apply commands and advance the open-loop plant - type None
    ):
        # without new inputs the held actuators remain in effect throughout the open-loop run.
        if inputs:
            acts = self.validator.validation_actions(dict(inputs))
            self.spec.layout.packing_actions(acts, self.S.act[:, :self.maps.act_size])
            # apply the digital computation latency before any physical DAC dynamics.
            latch = np.int64(self.tick + self.controller_latency_ticks)
            # each sampled device has its own queue of pending actions.
            for b in range(self.B):
                # S is the plant state holding the actuator values and command queues.
                S = self.S
                # increase capacity before retrying so a burst of user commands cannot discard an older vector.
                if not io_enqueue_command_vector(S.pipe_vals[b], S.pipe_ticks[b], S.pipe_meta[b], S.act[b], latch):
                    self.assembly_larger_command_queue()
                    S = self.S
                    # retry the same command on the enlarged buffer before advancing physical time.
                    if not io_enqueue_command_vector(S.pipe_vals[b], S.pipe_ticks[b], S.pipe_meta[b], S.act[b], latch):
                        raise RuntimeError("controller pipeline: push failed after growing it")
        self.physics_run_ticks(int(n_ticks), mode=kernel.MODE_OPEN)

    # double queue capacity and preserve command order.
    # keep dtypes and array dimensions unchanged so the compiled engine remains reusable.
    def assembly_larger_command_queue(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    ) -> (
        None  # return = None - replace the full command queue with a larger ordered buffer - type None
    ):
        S = self.S
        B, capacity, n_actions = S.pipe_vals.shape
        # allocate twice the queue depth so all occupied slots fit along with new arrivals.
        queued_values = np.zeros((B, 2 * capacity, n_actions), np.int64)
        queued_ticks = np.zeros((B, 2 * capacity), np.int64)
        # preserve the order of commands independently for each device.
        for b in range(B):
            head, count = int(S.pipe_meta[b, 0]), int(S.pipe_meta[b, 1])
            # wrapping the logical read order reconstructs oldest-to-newest queue positions.
            queue_indices = (head + np.arange(count)) % capacity
            queued_values[b, :count] = S.pipe_vals[b, queue_indices]
            queued_ticks[b, :count] = S.pipe_ticks[b, queue_indices]
            S.pipe_meta[b, 0] = 0
        self.S = S._replace(pipe_vals=queued_values, pipe_ticks=queued_ticks)
        # record the new capacity alongside the buffers used for future pushes.
        self._caps["pipeline"] = 2 * capacity

    # readout
    # return (sensors, new) dictionaries from the last released controller edge.
    # values use ControllerSpec dtypes.
    # an edge at the current tick is included if already released.
    def io_sample_sensors(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    ) -> tuple[
        dict,  # return[0] = y (channel units) - channel values at the last released edge - type dict
        dict,  # return[1] = new (1) - freshness flags keyed by channel name - type dict
    ]:
        _, _, sensors, new = self.spec.layout.packing_sensor_views(self.S.obs)
        return (
            sensors,
            new,
        )

    # return the last released observation's tick from world zero.
    def helper_last_observation_tick(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    ) -> (
        int  # return = k_obs (ticks) - last released observation tick of world zero - type int scalar
    ):
        # the controller observation layout stores its released tick in the first slot.
        return int(self.S.obs[0, 0])

    # copy physical state at the current tick, after the last completed interval.
    def io_snapshot_physical_state(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    ) -> (
        Truth  # return = truth (mixed units) - independent snapshot of temperatures, powers, wavelengths and scoring fields - type Truth
    ):
        S, P = self.S, self.P
        fields = {name: S.truth[:, i, :].copy() for i, name in enumerate(TRUTH_FIELDS)}
        out_rl = np.zeros((self.B, optics.RING_LINE_OUTPUT_ROW_COUNT, self.N, self.L))
        out_r = np.zeros((self.B, optics.RING_OUTPUT_ROW_COUNT, self.N))
        out_l = np.zeros((self.B, optics.LASER_LINE_OUTPUT_ROW_COUNT, self.L))
        # unpack each world’s optical workspace separately to retain the ring and line dimensions.
        for b in range(self.B):
            v = optics.packing_view_self_heating_optical_state(S.selfheat_float[b], P.selfheat_int[b])
            out_rl[b], out_r[b], out_l[b] = (
                v[optics.SELF_HEATING_VIEW_INDEX_RING_LINE_OUTPUTS],
                v[optics.SELF_HEATING_VIEW_INDEX_RING_OUTPUTS],
                v[optics.SELF_HEATING_VIEW_INDEX_LASER_LINE_OUTPUTS],
            )
        # copy physical arrays so subsequent ticks cannot mutate a previously returned snapshot.
        return Truth(
            tick=int(self.tick),
            t_s=self.tick * self.dt,
            fields=fields,
            p_chip_w=S.truth_line[:, 0].copy(),
            p_out_w=S.truth_line[:, 1].copy(),
            lam_m=S.truth_line[:, 2].copy(),
            out_rl=out_rl,
            out_r=out_r,
            out_l=out_l,
            t_obs=S.th_t_obs.copy(),
            obs_names=tuple(self.sys.obs_names),
            x=S.th_x.copy(),
            heater_applied=S.ring_int[:, kernel.RI_HE_REG].copy(),
            conditions=self.io_snapshot_device_conditions(),
        )

    # copy last-interval conditions for each world's Truth-fed controller.
    def io_snapshot_device_conditions(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    ) -> (
        list  # return = conditions (mixed units) - one set of last-interval physical inputs per device - type list
    ):
        from mrm.control.models import Conditions
        S, B = self.S, self.B
        lay = self.scen_arrays.layout
        o_agg, w_agg = lay.get("thermal.aggressor_w", (0, 0))
        out = []
        # each device has different applied voltages, received power and disturbance history.
        for b in range(B):
            # include aggressor power only when the scenario provides an aggressor channel.
            out.append(Conditions(lam_m=S.line_float[b, kernel.LF_LAM].copy(),
                                  p_chip_w=S.line_float[b, kernel.LF_PCHIP].copy(),
                                  t_base_k=float(S.world_float[b, kernel.WF_T_BASE1]),
                                  v_lo=S.ring_float[b, kernel.RF_V_LO].copy(),
                                  v_hi=S.ring_float[b, kernel.RF_V_HI].copy(),
                                  rho=S.ring_float[b, kernel.RF_RHO].copy(),
                                  transition_density=S.ring_float[b, kernel.RF_TD].copy(),
                                  aggressor_w=S.sc_v1[b, o_agg:o_agg + w_agg].copy() if w_agg else None,
                                  data_enable=S.ring_float[b, kernel.RF_EN].copy()))
        # preserve device ordering so conditions and truth use the same batch indices.
        return out

    # Return ring scores for the interval since the last scoring reset.
    def helper_summarize_metrics(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    ) -> (
        dict  # return = metrics (mixed units) - aggregated lock and modulation statistics - type dict
    ):
        # reduce online counters into drift, lock and modulation metrics since reset.
        return packing_run_scores(self.metrics_state)

    # return recorded traces selected by RecordSpec.
    # each key maps to t_s and value arrays.
    # values have shape (samples, B, N).
    # each recording window reduces Truth fields by mean, min, max, or last value.
    # see mrm.sim.metrics.RecordSpec.
    def io_recorded_traces(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    ) -> (
        dict  # return = traces (field units) - recorded time and value arrays keyed by trace name - type dict
    ):
        return self.records_state.packing_completed_windows(self.dt, self.k_reset)

    # copy run counters and queue capacities for analysis.
    # include unconverged self-heating solves, dropped sensor samples, queue overflows, clipped commands, substep counts, and fast-kernel calls.
    # a failed solve can indicate a fold crossing or invalid bounds.
    def io_run_diagnostics(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    ) -> (
        dict  # return = counts (events) - solver and hardware event counts plus queue capacities - type dict
    ):
        wi = self.S.world_int
        return {"selfheat_not_converged": wi[:, kernel.WI_N_FAIL].copy(),
                "selfheat_evaluations": wi[:, kernel.WI_SH_ITER].copy(),
                "monitor_block_lost": wi[:, kernel.WI_MON_LOST].copy(),
                "monitor_fifo_lost": wi[:, kernel.WI_MON_FIFO_LOST].copy(),
                "temp_fifo_lost": wi[:, kernel.WI_TEMP_LOST].copy(),
                "readback_fifo_lost": wi[:, kernel.WI_RB_LOST].copy(),
                "pipeline_overflow": wi[:, kernel.WI_PIPE_OVER].copy(),
                "commands_clipped": wi[:, kernel.WI_SAT_TOTAL].copy(),
                "substeps": wi[:, kernel.WI_N_SUBSTEPS].copy(), "ticks": wi[:, kernel.WI_N_TICKS].copy(),
                "largest_substep_ticks": wi[:, kernel.WI_SUB_H_MAX].copy(),
                "fast_kernel_calls": wi[:, kernel.WI_FAST_CALLS].copy(),
                "saturation_counts": self.S.sat[:, :self.maps.act_size].copy(), "fifo_capacities": dict(self._caps)}


__all__ = ['Plant', 'Truth', 'assembly_plant_heater_inputs', 'DEFAULT_SH_DT_MAX_K']
