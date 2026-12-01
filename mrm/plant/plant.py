# run a bank of rings through the compiled engine and expose its Python interface.
# B simulated worlds share one realized bank layout.
# each world has its own state, scenario values, noise streams, sensors, controller interface, metrics, and optional recorded traces.
# _build packs physical parameters into KParams and state arrays into KState.
# their field names come from mrm.sim.state_spec.
# mrm.sim.runner uses this same Plant for Python and compiled controllers.
# plant = Plant(pp, scenario, spec)
# plant.reset(noise_seed=0)
# plant.advance({"tx.heater": codes}, n_ticks=1000)
# sensors, new = plant.sample_sensors()
# truth = plant.truth()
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

from collections.abc import Callable
import math
from dataclasses import dataclass
from typing import Any, Mapping

from numpy.typing import ArrayLike, DTypeLike, NDArray
import numpy as np

from mrm.params.realize import PlantParams
from mrm.control.api import CompiledController, ActionValidator, ControllerSpec, fast_act_size, fast_obs_size
from mrm.core import rng
from mrm.core.timing import edge_jitter, fifo_capacity
from mrm.plant import electrical, optics, phase, selfheat, sensing, thermal
from mrm.plant.datapath import PATTERN_PRBS, PRBS_TABLE_MAX_K, SLOT_PRBS_PHASE, DatapathHw, cache_prbs_count_table
from mrm.plant.io import (AM_DST, AM_OFFSET, AM_SIZE, DST_ASSIGN, DST_BIAS, DST_BS_THR, DST_HEATER, DST_PGA, DST_TUNE,
                          ChannelMaps, helper_command_queue_capacity, io_enqueue_command_vector)
from mrm.plant.laser import LaserHw
from mrm.scenarios.generators import SI_NC, Scenario, scen_eval
from mrm.sim import kernel
from mrm.sim.metrics import (N_TR, TRUTH_FIELDS, MetricsSpec, MetricsState, RecordSet, summarize)
from mrm.units import C0

__all__ = ["Plant", "Truth", "prepare_scenario", "DEFAULT_SH_DT_MAX_K"]

# dt_max_k bounds |T-T_ref| (K), with T_ref taken at the step start.
# the compiled and reference plants use the same fixed 50 K bound for every step length.
# in operation, a tick shifts ring temperature by mK, or up to about 18 K for a cold full-scale heater step.
# auto substeps also obey sim.max_detuning_step_pm.
# initial DC iterations can exceed 50 K - about 100 K from branch_low or 270 K from branch_high.
# the first tick after an endpoint reset can move about 77 K.
# above the bound, the curvature estimate is low by ((1+abs(beta)*dT)/(1+50*abs(beta)))^2.
# without backscatter, the 1.25 curvature margin covers dT <= (sqrt(1.25)*(1+50*abs(beta))-1)/abs(beta).
# that limit is 136 K at nominal g26 beta - beyond it, the solver's no-skip guarantee is not certified.
# test_engine_warm_start.py checks that nominal g26 still reaches the state obtained with a covering bound.
DEFAULT_SH_DT_MAX_K = 50.0
# |F| tolerance of the implicit self-heating solve (K).
# 1e-7 K (7e-6 pm of resonance at 70 pm/K) instead of a tighter 1e-9 K saves about one Newton evaluation per ring and tick (design choice - tested in tests/verification/test_engine_physics.py against 1e-10 K).
DEFAULT_SH_TOL_K = 1e-7
_NEVER = -(1 << 62)    # "last update" tick before any update — the first DAC register write always passes


# copy reset controller storage into independently owned contiguous engine rows.
# axes - B = simulated worlds, C = controller buffer columns.
def packing_copy_controller_buffer(
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    a: np.ndarray,  # a = buffer (field units) - parameter or state storage with one row per world - type numeric ndarray, shape (B,C)
    dtype: DTypeLike,  # dtype = dtype (1) - requested NumPy element type - type DTypeLike
) -> (
    np.ndarray  # return = buffer (field units) - writable C-contiguous storage for the engine - type numeric ndarray, shape (B,C)
):
    return np.array(a, dtype=dtype, order="C", copy=True).reshape(B, -1)


# prepare a writable controller buffer with one row per device.
# return a when its type and layout fit the engine.
# otherwise copy it to writable (B, -1) storage.
# axes - B = simulated worlds, C = controller buffer columns.
def packing_share_controller_buffer(
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    a: np.ndarray,  # a = buffer (field units) - parameter or state storage with one row per world - type numeric ndarray, shape (B,C)
    dtype: DTypeLike,  # dtype = dtype (1) - requested NumPy element type - type DTypeLike
) -> (
    np.ndarray  # return = buffer (field units) - writable C-contiguous storage for the engine - type numeric ndarray, shape (B,C)
):
    ok = a.dtype == dtype and a.flags.c_contiguous and a.flags.writeable and a.ndim == 2
    # a compatible buffer can be shared while a strided or read-only buffer needs a copy.
    return a if ok else np.array(a, dtype=dtype, order="C", copy=True).reshape(B, -1)


# save the accepted thermal history for the selected worlds before other devices take another DC iteration.
# retain thermal state for the worlds selected by the (B,) mask.
# axes - B = simulated worlds, J = sample slots, N = rings or lanes.
def helper_retain_settled_worlds(
    S: kernel.KState,  # S = state (mixed units) - compiled state at the end of the current iteration - type kernel.KState
    names: tuple[str, ...],  # names = fields (1) - names of thermal buffers retained at convergence - type tuple[str, ...]
    rows: list[int],  # rows = j (1) - physical ring-state row indices selected for the snapshot - type list[int]
    kept_thermal_state: dict,  # kept_thermal_state = x_keep (mixed units) - per-field writable snapshots for each device - type dict
    kept_ring_state: NDArray[np.float64],  # kept_ring_state = r_keep (mixed units) - accepted ring rows for each world, quantity and ring - type float64 ndarray, shape (B,J,N)
    worlds: NDArray[np.bool_],  # worlds = mask (1) - devices whose current state should be retained - type bool ndarray, shape (B,)
) -> (
    None  # return = None - copy selected device states into the retained history - type None
):
    # retain every thermal state array for the selected worlds so later iterations cannot change their accepted histories.
    for name in names:
        kept_thermal_state[name][worlds] = getattr(S, name)[worlds]
    kept_ring_state[worlds] = S.ring_float[worlds][:, rows, :]


# hold physical state at the current tick for analysis and the unregistered oracle.
# registered controllers do not receive Truth.
# they receive only their declared sensor channels.
# fields maps TRUTH_FIELDS names to (B, N) arrays.
# truth.name and truth["name"] read these fields.
# per-line chip power, bus output power, and wavelength have shape (B, L).
# out_rl, out_r, and out_l contain all optics outputs, indexed by optics.RING_LINE_OUTPUT_*, RING_OUTPUT_*, and LASER_LINE_OUTPUT_*.
# t_obs contains (B, O) observer temperatures in K.
# obs_names identifies its columns.
# x contains (B, M) thermal lag states.
# heater_applied contains (B, N) latched heater codes.
# conditions holds one control.models.Conditions per world for the last interval.
# see mrm.sim.metrics.TRUTH_FIELDS for temperatures, detuning, absorbed power, and modulation metrics.
@dataclass
class Truth:
    tick: int                  # current tick
    t_s: float                 # tick * dt, s
    fields: dict               # TRUTH_FIELDS name -> (B, N) array
    p_chip_w: np.ndarray       # (B, L) chip-input power per line, W
    p_out_w: np.ndarray        # (B, L) bus-output power per line, W
    lam_m: np.ndarray          # (B, L) line wavelength, m
    out_rl: np.ndarray         # (B, RING_LINE_OUTPUT_ROW_COUNT, N, L) optics outputs per ring and line
    out_r: np.ndarray          # (B, RING_OUTPUT_ROW_COUNT, N) optics outputs per ring
    out_l: np.ndarray          # (B, LASER_LINE_OUTPUT_ROW_COUNT, L) optics outputs per line
    t_obs: np.ndarray          # (B, O) thermal observer temperatures, K
    obs_names: tuple           # the O observer names
    x: np.ndarray | None = None               # (B, M) thermal lag states
    heater_applied: np.ndarray | None = None  # (B, N) latched heater codes
    conditions: list | None = None            # B mrm.control.models.Conditions

    # expose a named per-ring quantity as an attribute of the physical snapshot.
    # axes - B = simulated worlds, N = rings or lanes.
    def helper_trace_attribute(
        self: Truth,  # self = snapshot (mixed units) - physical quantities at the captured tick - type Truth
        name: str,  # name = name (1) - requested physical trace field - type str scalar
    ) -> (
        NDArray[np.float64]  # return = y (field units) - requested per-ring trace values - type float64 ndarray, shape (B,N)
    ):
        truth_fields = self.__dict__.get("fields")
        # look in the field dictionary only after dataclass initialization has installed it.
        if truth_fields is not None and name in truth_fields:
            return truth_fields[name]
        raise AttributeError(name)

    __getattr__ = helper_trace_attribute

    # read a per-ring snapshot quantity by its trace name.
    # axes - B = simulated worlds, N = rings or lanes.
    def helper_trace_by_name(
        self: Truth,  # self = snapshot (mixed units) - physical quantities at the captured tick - type Truth
        name: str,  # name = name (1) - requested physical trace field - type str scalar
    ) -> (
        NDArray[np.float64]  # return = y (field units) - requested per-ring trace values - type float64 ndarray, shape (B,N)
    ):
        return self.fields[name]

    __getitem__ = helper_trace_by_name


# convert pending aggressor targets into power waveforms for this realized plant.
# an aggressor target specifies a victim ring's temperature or resonance change, not source watts.
# use the aggressor-to-ring Foster response and the local thermo-optic law
# s(T) = s0*(1 + beta*(T-T0)) to calibrate its waveform.
# ring_t0='lock' starts at pp.thermal.t_ring_lock_k for controller studies.
# 'base' starts at the package base temperature.
# return (calibrated scenario, per-site calibration records).
# see docs/handoff/scenarios.md, section 8.
def assembly_calibrated_scenario(
    sc: Scenario,  # sc = scenario (mixed units) - time-dependent laser, temperature, traffic and fault inputs - type Scenario
    pp: PlantParams,  # pp = parameters (mixed units) - realized hardware and physical coefficients per world - type PlantParams
    *,
    ring_t0: str = "lock",  # ring_t0 = reference (1) - locked or base thermal reference for aggressor calibration - type str scalar
) -> tuple[
    Scenario,  # return[0] = scenario (mixed units) - scenario with calibrated heat-source waveforms - type Scenario
    dict,  # return[1] = calibration (mixed units) - calibration records keyed by site - type dict
]:
    # an already calibrated scenario carries its power waveform and needs no new site fit.
    if not sc.pending_aggressors:
        return (
            sc,
            {},
        )
    from mrm.scenarios import calibrate_scenario, foster_from_system
    thermal_system = pp.thermal.system
    thermo_optic_models, thermal_responses = {}, {}
    # each aggressor targets a particular ring and therefore needs that ring’s thermal response.
    for aggressor in sc.aggressors:
        # keep the existing waveform for sources specified directly in watts.
        if not aggressor.pending:
            continue
        tuning_model = {
            "s0_m_per_k": np.asarray(pp.thermal.dlambda_dt_s0_m_per_k)[:, aggressor.victim_ring],
            "beta_per_k": np.asarray(pp.thermal.dlambda_dt_beta_per_k)[:, 0],
            "t_ref_k": np.asarray(pp.thermal.dlambda_dt_t0_k)[:, 0],
        }
        # the locked reference uses the warm ring’s tuning slope to convert temperature to wavelength.
        if ring_t0 == "lock":
            tuning_model["ring_t0_k"] = np.asarray(pp.thermal.t_ring_lock_k)[:, aggressor.victim_ring]
        thermo_optic_models[aggressor.site] = tuning_model
        thermal_responses[aggressor.site] = foster_from_system(thermal_system, victim_ring=aggressor.victim_ring,
            site=aggressor.site)
    calibrated_scenario, calibrations = calibrate_scenario(sc, thermal_responses, model=thermo_optic_models)
    # retain the calibration records so the applied heating can be reproduced.
    return (
        calibrated_scenario,
        {k: v.record() for k, v in calibrations.items()},
    )

prepare_scenario = assembly_calibrated_scenario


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
    def assembly_plant(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
        pp: PlantParams,  # pp = parameters (mixed units) - realized hardware and physical coefficients per world - type PlantParams
        scenario: Scenario | None = None,  # scenario = scenario (mixed units) - time-dependent laser, temperature, traffic and fault inputs - type Scenario or None
        spec: ControllerSpec | None = None,  # spec = layout (mixed units) - controller channel dimensions, ranges and clock - type ControllerSpec or None
        *,
        cfg: Any | None = None,  # cfg = config (mixed units) - optional source passed to ControllerSpec.from_config when no controller specification is supplied - type Config-compatible object or None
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
        self.pp = pp
        self.sh_tol_k = float(sh_tol_k)
        B, N, L = int(pp.batch), int(pp.n_rings), int(pp.n_lines)
        self.B, self.N, self.L = B, N, L
        self.dt = float(pp.timing.dt_s)
        sysm = pp.thermal.system
        # the engine needs a realized thermal system to convert dissipated powers into temperatures.
        if sysm is None:
            raise ValueError("PlantParams has no thermal system (realize with thermal_hook='auto')")
        self.sys = sysm
        # an omitted scenario holds all external conditions at their nominal values.
        sc = Scenario(name="static") if scenario is None else scenario
        self.aggressor_calibration = {}
        # only unresolved targets require a conversion from temperature or wavelength to applied watts.
        if sc.pending_aggressors and calibrate_aggressors:
            sc, self.aggressor_calibration = assembly_calibrated_scenario(sc, pp)
        self.scenario = sc
        # derive a controller interface when the caller supplied the configuration alone.
        if spec is None:
            # the port layout cannot be inferred without either a spec or a configuration.
            if cfg is None:
                raise ValueError("Plant needs a ControllerSpec (or cfg to build one)")
            spec = ControllerSpec.from_config(cfg, n_batch=B, nominal=cfg, scenario_drives=sc.drives,
                                              scenario_offsets=sc.offsets)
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
        self._build(amp)
        self._ctrl = None
        self.n_threads = None
        # start each independent bank with an empty timeline and reusable simulation state.
        self.tick = 0
        self.reset()

    __init__ = assembly_plant

    # build
    # pack module parameters, allocate state, and size queues for the declared timing.
    # KParams holds constants.
    # KState holds mutable arrays and scratch space.
    # keep these field names aligned with mrm.sim.state_spec.
    # each array must be writeable and C-contiguous to reuse the compiled engine.
    def assembly_engine_records(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
        au_max_pow: int,  # au_max_pow = j_max (1) - largest base-two exponent of a thermal step length in ticks - type int scalar
    ) -> (
        None  # return = None - pack engine parameters and allocate state and work arrays - type None
    ):
        pp, spec, sysm = self.pp, self.spec, self.sys
        B, N, L = self.B, self.N, self.L
        dt = self.dt
        nseeds = rng.batch_seeds(self.noise_seed, B)
        sseeds = rng.batch_seeds(self.scenario_seed, B)
        self._nseeds, self._sseeds = nseeds, sseeds
        # phase / junction
        # pack optics and junction tables once so the tick loop reads contiguous parameters.
        phase_prm = phase.PhaseParams.packing_ring_phase_parameters(pp)
        self.phase = phase_prm
        # self-heating rows (mrm.plant.optics.packing_build_self_heating_optical_state), one per world.
        # the bus segment transmissions are constants of the world (mrm.plant.phase equation 6), every other row entry is rewritten by the kernel
        if int(pp.flags.optics_model):
            raise ValueError("TCMT is archived - use exact ring optics")
        method = "exact"
        # converting carrier frequency to vacuum wavelength sets the inputs for the absorption bounds.
        lam0 = C0 / np.asarray(pp.laser.line_freq_hz, float)
        bus_t2 = phase.physics_bus_segment_power_transmission(pp)
        rows = []
        # allocate one independent packed optical row per device realization.
        for b in range(B):
            rows.append(
                optics.packing_build_self_heating_optical_state(
                    np.zeros(L),
                    np.zeros((N, L)),
                    np.full((N, L), 1e-3),
                    np.full((N, L), 1e-4),
                    np.full((N, L), 0.99),
                    np.full((N, L), 1e-13),
                    np.full((N, L), 0.5),
                    lam0[b],
                    np.full(N, 300.0),
                    np.full(N, 7e-11),
                    0.0,
                    bus_order=np.asarray(pp.layout.bus_order),
                    bus_t2=bus_t2[b],
                    bus_t2_out=1.0,
                    rb=np.asarray(pp.optics.backscatter_rb[b]),
                    nrz={
                        "p1": np.full(N, 0.5),
                        "phi1": np.zeros((N, L)),
                        "a1": np.full((N, L), 0.99),
                        "eta1": np.full((N, L), 0.5),
                    },
                    method=method,
                    m_orders=int(pp.optics.tcmt_orders),
                )
            )
        # extend the packed optical storage with columns used by the compiled engine.
        packed_f0, packed_i = kernel.extend_selfheat_rows(
            np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows])
        )
        self._packed_f0 = packed_f0
        # actuator paths
        heater_prm = electrical.HeaterDriverParams.assembly_driver_from_plant(pp)
        bias_prm = electrical.BiasDacParams.assembly_bias_from_plant(pp)
        self.heater_params, self.bias_params = heater_prm, bias_prm
        # sensors
        mon_hw = sensing.MonitorHw.assembly_monitor_from_plant(pp)
        # keep the Python hardware record for interpreting monitor output and timings.
        self.monitor_hw = mon_hw
        temp_hw = sensing.TempSensorsHw.assembly_temperature_hardware_from_plant(pp)
        self.temp_hw = temp_hw
        rb_on = bool(getattr(pp.heater, "readback_present", False))
        # an absent readback channel needs no analog acquisition hardware.
        rb_hw = sensing.ReadbackHw.assembly_readback_from_plant(pp) if rb_on else None
        self.readback_hw = rb_hw
        # derive traffic clocks and error statistics from the realized device and link settings.
        dp_hw = DatapathHw.assembly_datapath_from_preset(pp)
        self.datapath_hw = dp_hw
        # only short PRBS periods are tabulated for exact pattern counting.
        if dp_hw.mode == PATTERN_PRBS and dp_hw.prbs_k <= PRBS_TABLE_MAX_K:
            words, pre, prbs_period = cache_prbs_count_table(dp_hw.prbs_k)
        else:
            # a zero period tells the traffic kernel to use the non-tabulated model.
            words, pre, prbs_period = np.zeros(1, np.int64), np.zeros(2, np.int64), 0
        las_hw = LaserHw.assembly_laser_from_preset(pp)
        self.laser_hw = las_hw
        # scenario
        sysm_agg = tuple(sysm.src_names[i] for i in sysm.aggressor_src)
        # compile disturbances into time-indexed arrays shared by the tick kernels.
        scen_arr = self.scenario.compile(
            dt_s=dt, n_rings=N, n_lines=L, batch=B, seed=self.scenario_seed, aggressor_sites=sysm_agg
        )
        self.scen_arrays = scen_arr
        # thermal coefficient tables — the exact first-order hold for a step of h = 2^p ticks, p = 0 ..
        # au_max_pow (the fixed policy uses p = 0 only. the auto policy steps by powers of two)
        tabs = [sysm.physics_linear_hold_coefficients(dt * (1 << p)) for p in range(au_max_pow + 1)]
        th_a = np.ascontiguousarray(np.stack([t[0] for t in tabs], axis=1))
        th_c0 = np.ascontiguousarray(np.stack([t[1] for t in tabs], axis=1))
        th_c1 = np.ascontiguousarray(np.stack([t[2] for t in tabs], axis=1))
        # controller edges / periods
        period = int(spec.period_ticks)
        pop = period + int(spec.tick_jitter_ticks)
        self._pop_period = pop
        # metrics
        lam_line = np.asarray(pp.optics.lambda_line_m, float)
        fwhm_m = lam_line**2 * np.asarray(pp.optics.fwhm_hz, float) / C0
        fsr_m = lam_line**2 * np.asarray(pp.optics.fsr_hz, float) / C0
        # histograms consume storage per device and per ring.
        hist = self._histogram
        if hist is None:
            # limit automatic histogram allocation to small banks unless explicitly requested.
            hist = B * N <= 1024
        metrics_st = MetricsState.build(
            self.metrics_spec,
            B,
            N,
            dt,
            fwhm_max_m=float(np.max(fwhm_m)),
            fsr_max_m=float(np.max(fsr_m)),
            code_lo=int(heater_prm.code_lo),
            code_hi=int(heater_prm.code_hi),
            histogram=hist,
        )
        self.metrics_state = metrics_st
        rec = RecordSet.build(self._record_specs, B, N, max(self._record_ticks, 0))
        self.records_state = rec
        # self-heating numerics
        n_outer_auto = 1
        # precompute endpoint weights for each allowed power-of-two substep duration.
        if au_max_pow > 0:
            n_outer_auto = (
                2  # Gauss-Seidel sweeps make the lagged cross-ring heating implicit over a long substep
            )
        oracle_pts = int(self.metrics_spec.oracle_points)
        u64 = np.uint64
        # constant arrays (KParams)
        # field prefixes — ph_/jt_ phase and junction table, sh_ self-heating, las_ laser, dp_ data path, drv_ data driver, bi_ bias DAC, he_ heater DAC, th_ thermal, mo_ monitor, ts_ temperature sensors, rb_ heater readback, sc_ scenario, mp_ metrics, au_ auto substep.
        # Meanings and units — mrm/sim/state_spec.py (docs/VARIABLES.md).
        P = kernel.KParams(
            # sizes, timing, controller interface
            n_rings=N,
            n_lines=L,
            dt=dt,
            self_heating=int(pp.flags.self_heating),
            use_tcmt=int(pp.flags.optics_model),
            m_orders=int(pp.optics.tcmt_orders),
            period=period,
            phase=int(spec.phase_ticks),
            jitter=int(spec.tick_jitter_ticks),
            key_sched=packing_contiguous_kernel_array([rng.stream_key(int(s), int(rng.Stream.SCHEDULE)) for s in nseeds], u64),
            ctrl_latency=int(self.controller_latency_ticks),
            reset_protocol=int(pp.timing.reset_protocol),
            ramp_ticks=int(pp.timing.reset_ramp_ticks),
            bias_ctrl=int(spec.bindings.get("tx.bias") == "controller"),
            policy=int(self.substep_policy == "auto"),
            fast_on=int(self._fast_on),
            schedule=int(spec.schedule == "round_robin"),
            # phase model and junction table
            ph_ring=packing_contiguous_kernel_array(phase_prm.ring),
            jt_grid=packing_contiguous_kernel_array(phase_prm.grid),
            jt_dn=packing_contiguous_kernel_array(phase_prm.dneff),
            jt_al=packing_contiguous_kernel_array(phase_prm.alpha_fca),
            jt_c=packing_contiguous_kernel_array(phase_prm.capacitance),
            jt_rs=packing_contiguous_kernel_array(phase_prm.r_series),
            jt_cum=packing_contiguous_kernel_array(kernel.cumulative_capacitance(phase_prm.grid, phase_prm.capacitance)),
            # optics and self-heating solve
            selfheat_int=packing_contiguous_kernel_array(packed_i, np.int64),
            bus_order=packing_contiguous_kernel_array(pp.layout.bus_order, np.int64),
            ring_to_line=packing_contiguous_kernel_array(pp.layout.ring_to_line, np.int64),
            fwhm_hz=packing_ring_parameter_matrix(pp.optics.fwhm_hz, B, N),
            z_opt_self=packing_ring_parameter_matrix(thermal.physics_self_heating_dc_gain_k_per_w(sysm), B, N),
            dt_max_k=float(DEFAULT_SH_DT_MAX_K),
            sh_max_iter=selfheat.DEFAULT_MAX_ITER,
            sh_tol=float(self.sh_tol_k),
            sh_n_outer=1,
            # laser lines
            las_f0=packing_contiguous_kernel_array(las_hw.f0_hz),
            las_p0=packing_contiguous_kernel_array(las_hw.p0_w),
            las_frate=packing_contiguous_kernel_array(las_hw.f_rate_hz_per_s),
            las_prate=packing_contiguous_kernel_array(las_hw.p_rate_per_s),
            las_frw=packing_contiguous_kernel_array(las_hw.f_rw_hz_per_rt_s),
            las_prw=packing_contiguous_kernel_array(las_hw.p_rw_per_rt_s),
            las_rho_f=packing_world_parameter_vector(las_hw.rho_f, B),
            las_rho_p=packing_world_parameter_vector(las_hw.rho_p, B),
            las_rin=packing_world_parameter_vector(las_hw.rin_per_hz, B),
            las_module=packing_contiguous_kernel_array(las_hw.lines.source_laser, np.int64),
            las_nmod=int(las_hw.lines.helper_source_module_count),
            las_grid_s=float(las_hw.grid_s),
            las_depth=int(las_hw.depth),
            las_tcomp=float(self.scenario.time_compression),
            las_key_drift=packing_contiguous_kernel_array([rng.stream_key(int(s), int(rng.Stream.LASER_DRIFT)) for s in sseeds], u64),
            las_key_rin=packing_contiguous_kernel_array([rng.stream_key(int(s), int(rng.Stream.LASER_RIN)) for s in nseeds], u64),
            las_tune_lsb=float(las_hw.tune_lsb_hz),
            las_input_t=packing_world_parameter_vector(pp.laser.input_transmission, B),
            # data path (ones count, bit statistics, BER and error counter) and the data driver
            # the data path needs pattern timing and independent streams for bits and error counts.
            dp_mode=int(dp_hw.mode),
            dp_bpt_i=int(dp_hw.bpt_i),
            dp_bpt_f=float(dp_hw.bpt_f),
            dp_words=packing_contiguous_kernel_array(words, np.int64),
            dp_pre=packing_contiguous_kernel_array(pre, np.int64),
            dp_period=int(prbs_period),
            dp_key_pat=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "pattern"), u64),
            dp_key_dp=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "datapath"), u64),
            dp_link_t=packing_world_parameter_vector(dp_hw.link_t, B),
            dp_oma_sens=packing_ring_parameter_matrix(dp_hw.oma_sens_w, B, N),
            dp_q_ref=float(dp_hw.q_ref),
            dp_ber_floor=float(dp_hw.ber_floor),
            dp_err_period=int(dp_hw.error_period_ticks),
            dp_err_lat=packing_world_parameter_vector(dp_hw.error_latency_ticks, B, np.int64),
            dp_win_bits=int(dp_hw.window_bits),
            dp_bs_tau=float(dp_hw.bitstat_tau_s),
            dp_bs_stia=(
                -1.0 if dp_hw.bitstat_noise_a_per_rt_hz is None else float(dp_hw.bitstat_noise_a_per_rt_hz) ** 2
            ),
            dp_rin=packing_world_parameter_vector(pp.laser.rin_per_hz, B),
            drv_swing=packing_ring_parameter_matrix(np.nan_to_num(np.asarray(pp.datapath.swing_pp_v, float)), B, N),
            drv_level=packing_world_parameter_vector(pp.datapath.level_convention, B, np.int64),
            dp_bitrate=packing_world_parameter_vector(np.nan_to_num(np.asarray(pp.datapath.bitrate_hz, float)), B),
            drv_r_out=packing_world_parameter_vector(
                np.nan_to_num(np.asarray(pp.datapath.driver_output_resistance_ohm, float)), B
            ),
            drv_p_static=packing_world_parameter_vector(np.nan_to_num(np.asarray(pp.datapath.driver_static_power_w, float)), B),
            drv_e_tr=packing_world_parameter_vector(
                np.nan_to_num(np.asarray(pp.datapath.driver_energy_per_transition_j, float)), B
            ),
            # bias DAC
            bi_bits=int(bias_prm.bits),
            bi_bit_err=packing_contiguous_kernel_array(np.broadcast_to(bias_prm.bit_err_lsb, (B, N, bias_prm.bit_err_lsb.shape[-1]))),
            # bias nonlinearity and slew determine the actual junction voltage reached from a code.
            bi_bow=packing_ring_parameter_matrix(bias_prm.inl_bow_lsb, B, N),
            bi_vmin=packing_ring_parameter_matrix(bias_prm.v_min_v, B, N),
            bi_vmax=packing_ring_parameter_matrix(bias_prm.v_max_v, B, N),
            bi_lat=packing_world_parameter_vector(bias_prm.latency_ticks, B, np.int64),
            bi_min_upd=int(bias_prm.min_update_ticks),
            bi_noise_per=int(bias_prm.noise_period_ticks),
            bi_noise=packing_ring_parameter_matrix(bias_prm.noise_rms_codes, B, N),
            bi_slew=packing_ring_parameter_matrix(bias_prm.slew_v_per_s, B, N),
            bi_settle=packing_ring_parameter_matrix(bias_prm.settle_tau_s, B, N),
            bi_key=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "dac_bias"), u64),
            # heater DAC and driver
            he_law=packing_world_parameter_vector(heater_prm.law, B, np.int64),
            he_bits=int(heater_prm.bits),
            he_bit_err=packing_contiguous_kernel_array(
                np.broadcast_to(heater_prm.bit_err_lsb, (B, N, heater_prm.bit_err_lsb.shape[-1]))
            ),
            he_bow=packing_ring_parameter_matrix(heater_prm.inl_bow_lsb, B, N),
            he_lo=int(heater_prm.code_lo),
            he_hi=int(heater_prm.code_hi),
            he_lat=packing_world_parameter_vector(heater_prm.latency_ticks, B, np.int64),
            he_min_upd=int(heater_prm.min_update_ticks),
            he_slew=packing_ring_parameter_matrix(heater_prm.slew_u_per_s, B, N),
            he_settle=packing_ring_parameter_matrix(heater_prm.settle_tau_s, B, N),
            he_r0=packing_ring_parameter_matrix(heater_prm.r_cold_ohm, B, N),
            he_alpha=packing_ring_parameter_matrix(heater_prm.tcr_per_k, B, N),
            he_t0=packing_ring_parameter_matrix(heater_prm.tcr_ref_k, B, N),
            he_vfs=packing_ring_parameter_matrix(heater_prm.v_full_scale_v, B, N),
            he_ifs=packing_ring_parameter_matrix(heater_prm.i_full_scale_a, B, N),
            he_pfs=packing_ring_parameter_matrix(heater_prm.p_full_scale_w, B, N),
            he_vcomp=packing_ring_parameter_matrix(heater_prm.compliance_v, B, N),
            he_pmax=packing_world_parameter_vector(heater_prm.supply_power_max_w, B),
            he_imax=packing_world_parameter_vector(heater_prm.supply_current_max_a, B),
            # thermal system (exact hold coefficients per step length, source/observer index maps)
            th_a=packing_contiguous_kernel_array(th_a),
            th_c0=packing_contiguous_kernel_array(th_c0),
            th_c1=packing_contiguous_kernel_array(th_c1),
            # lag indices map each heat source to its target observer before the time integration.
            th_lag_src=packing_contiguous_kernel_array(sysm.lag_src, np.int64),
            th_lag_obs=packing_contiguous_kernel_array(sysm.lag_obs, np.int64),
            th_lag_kind=packing_contiguous_kernel_array(sysm.lag_kind, np.int64),
            th_opt_lags=packing_contiguous_kernel_array(sysm.opt_lags, np.int64),
            th_obs_ptr=packing_contiguous_kernel_array(sysm.obs_ptr, np.int64),
            th_src_ring=packing_contiguous_kernel_array(sysm.src_ring, np.int64),
            th_ring_obs=packing_contiguous_kernel_array(sysm.ring_obs, np.int64),
            th_heater_obs=packing_contiguous_kernel_array(sysm.heater_obs, np.int64),
            th_heater_src=packing_contiguous_kernel_array(sysm.heater_src, np.int64),
            th_wg_src=packing_contiguous_kernel_array(sysm.wg_src, np.int64),
            th_junction_src=packing_contiguous_kernel_array(helper_per_ring_index(sysm.junction_src, N), np.int64),
            th_driver_src=packing_contiguous_kernel_array(helper_per_ring_index(sysm.driver_src, N), np.int64),
            th_agg_src=packing_contiguous_kernel_array(sysm.aggressor_src, np.int64),
            th_pd_obs=packing_contiguous_kernel_array(helper_per_ring_index(sysm.pd_obs, N), np.int64),
            th_temp_obs=packing_contiguous_kernel_array(sysm.temp_obs, np.int64),
            th_src_scale=packing_contiguous_kernel_array(np.ones(sysm.helper_source_count)),  # normal runs use the fitted thermal gain for every source
            # monitor PD, AFE and ADC
            mo_pr=packing_contiguous_kernel_array(mon_hw.pr),
            mo_pw=packing_contiguous_kernel_array(mon_hw.pw),
            mo_lat=packing_world_parameter_vector(mon_hw.latency_ticks, B, np.int64),
            mo_phase=packing_contiguous_kernel_array(mon_hw.phase, np.int64),
            mo_pga=packing_contiguous_kernel_array(mon_hw.pga_gains),
            # filter coefficients and noise keys define the monitor’s analog acquisition path.
            mo_fl=packing_contiguous_kernel_array(mon_hw.fl_coef),
            mo_afe=int(mon_hw.afe_type),
            mo_win=int(mon_hw.window_ticks),
            mo_period=int(mon_hw.period_ticks),
            mo_cmax=int(mon_hw.code_max),
            mo_shot=int(mon_hw.shot_on),
            mo_stuck=int(mon_hw.stuck_flagged),
            mo_slot=int(mon_hw.slot_base),
            mo_key_adc=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, mon_hw.stream), u64),
            mo_key_shot=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "shot_noise"), u64),
            mo_key_dnl=packing_contiguous_kernel_array(
                sensing.assembly_sensor_stream_keys(
                    mon_hw.device_seeds if mon_hw.device_seeds is not None else np.zeros(B, np.int64),
                    B,
                    mon_hw.stream + "_dnl",
                ),
                u64,
            ),
            mo_adc_site=int(mon_hw.adc_ref_site),
            # temperature sensors
            ts_tp=packing_contiguous_kernel_array(temp_hw.tp),
            ts_period=packing_contiguous_kernel_array(temp_hw.period_ticks, np.int64),
            # each installed temperature sensor has its own sampling and delivery times.
            ts_lat=packing_contiguous_kernel_array(temp_hw.latency_ticks, np.int64),
            ts_cmax=packing_contiguous_kernel_array(temp_hw.code_max, np.int64),
            ts_fl=packing_contiguous_kernel_array(temp_hw.fl_coef),
            ts_key=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "adc_temp"), u64),
            # heater readback (placeholders when absent)
            rb_on=int(rb_on),
            rb_lsb_v=packing_world_parameter_vector(rb_hw.lsb_v if rb_on else 1.0, B),
            rb_lsb_i=packing_world_parameter_vector(rb_hw.lsb_i if rb_on else 1.0, B),
            rb_noise=packing_world_parameter_vector(rb_hw.noise_codes if rb_on else 0.0, B),
            rb_period=int(rb_hw.period_ticks if rb_on else 1),
            rb_lat=packing_world_parameter_vector(rb_hw.latency_ticks if rb_on else 0, B, np.int64),
            rb_cmax=int(rb_hw.code_max if rb_on else 1),
            rb_avg=int(rb_hw.average if rb_on else 0),
            rb_key=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "adc_readback"), u64),
            # scenario signals
            sc_comp=float(scen_arr.compression),
            # precompiled signal records turn scenario time into applied disturbances.
            sc_sig_i=packing_contiguous_kernel_array(scen_arr.sig_i64, np.int64),
            sc_sig_f=packing_contiguous_kernel_array(scen_arr.sig_f64),
            sc_def=packing_contiguous_kernel_array(scen_arr.elem_default),
            sc_comp_i=packing_contiguous_kernel_array(scen_arr.comp_i64, np.int64),
            sc_comp_f=packing_contiguous_kernel_array(scen_arr.comp_f64),
            sc_tab=packing_contiguous_kernel_array(scen_arr.tab_f64),
            sc_keys=packing_contiguous_kernel_array(scen_arr.keys, np.uint64),
            # channel maps, metrics, records, oracle, auto substep
            obs_map=packing_contiguous_kernel_array(self.maps.obs_map, np.int64),
            act_map=packing_contiguous_kernel_array(self.maps.act_map, np.int64),
            mp_f=packing_contiguous_kernel_array(metrics_st.mpf),
            mp_i=packing_contiguous_kernel_array(metrics_st.mpi, np.int64),
            assign_mode=int(self.metrics_spec.assignment_mode),
            wrong_window=float(self.metrics_spec.wrong_line_window_fwhm),
            # scoring may sample the ideal modulation amplitude less often than the plant advances.
            oracle_period=int(max(1, self.metrics_spec.oracle_period_ticks)),
            oracle_on=int(self._oracle_on),
            rec_i=packing_contiguous_kernel_array(rec.rec_i, np.int64),
            lock_ref_mode=int(self.metrics_spec.lock_reference_mode),
            au_max_pow=int(au_max_pow),
            au_max_det=float(pp.timing.max_detuning_step_m),
            au_pabs_tol=0.01,
            au_n_outer=int(n_outer_auto),
        )
        self.P = P
        # state arrays (KState)
        S_ = int(temp_hw.S)
        mon_cap = fifo_capacity(int(mon_hw.latency_ticks.max()), mon_hw.period_ticks, pop)
        ts_cap = max(
            [
                fifo_capacity(int(temp_hw.latency_ticks[:, i].max()), int(temp_hw.period_ticks[i]), pop)
                for i in range(S_)
            ]
            or [1]
        )
        # disabled readback uses a one-slot buffer to preserve the compiled state layout.
        rb_cap = fifo_capacity(int(rb_hw.latency_ticks.max()), rb_hw.period_ticks, pop) if rb_on else 1
        dp_cap = fifo_capacity(int(dp_hw.error_latency_ticks.max()), max(dp_hw.error_period_ticks, 1), pop)
        J = mon_hw.fl_coef.shape[1]
        # each temperature channel has its own filter coefficients and dynamical state.
        JT = temp_hw.fl_coef.shape[2]
        M = int(spec.samples_per_step)
        nk = scen_arr.cache0.shape[1]
        V = scen_arr.n_out
        A = max(self.maps.act_size, 1)
        # commands are pushed once per edge.
        # with a tick jitter of J ticks two edges can be period - J apart
        pcap = helper_command_queue_capacity(self.controller_latency_ticks, max(period - int(spec.tick_jitter_ticks), 1))
        R = max(rec.rec_i.shape[0], 1)
        nlm = L + int(las_hw.lines.helper_source_module_count)
        self._caps = {"monitor": mon_cap, "temp": ts_cap, "readback": rb_cap, "errors": dp_cap, "pipeline": pcap}
        S = kernel.KState(
            # per-ring and per-world state blocks (rows named by state_spec — RF_*, RI_*, ...)
            ring_float=np.zeros((B, kernel.NRF, N)),
            ring_int=np.zeros((B, kernel.NRI, N), np.int64),
            ring_int8=np.zeros((B, kernel.NR8, N), np.int8),
            ring_bool=np.zeros((B, kernel.NRB, N), np.bool_),
            world_int=np.zeros((B, kernel.NWI), np.int64),
            world_float=np.zeros((B, kernel.NWF)),
            line_float=np.zeros((B, kernel.NLF, L)),
            # laser drift cache, error-count FIFO, DAC latency FIFOs
            las_cache_j=np.full((B, 1), -1, np.int64),
            las_wlo=np.zeros((B, 2, nlm)),
            las_whi=np.zeros((B, 2, nlm)),
            dp_fv=np.zeros((B, N, dp_cap), np.int64),
            dp_fr=np.zeros((B, N, dp_cap), np.int64),
            dp_fm=np.zeros((B, N, 2), np.int64),
            bi_fifo=np.zeros((B, N, bias_prm.fifo_depth), np.int64),
            he_fifo=np.zeros((B, N, heater_prm.fifo_depth), np.int64),
            # thermal lag states and observers, self-heating rows, junction scratch
            th_x=sysm.helper_zero_state(B),
            # observer temperature combines the base temperature with the lag state contributions.
            th_t_obs=np.zeros((B, sysm.helper_observer_count)),
            th_g=np.zeros((B, sysm.helper_observer_count)),
            th_u0=np.zeros((B, sysm.helper_source_count)),
            th_u1=np.zeros((B, sysm.helper_source_count)),
            selfheat_float=packed_f0.copy(),
            junction=np.zeros((B, 3, N, 2)),
            # monitor channel state and FIFO, released sample block
            mo_sf=np.zeros((B, N, sensing.NSF)),
            mo_si=np.zeros((B, N, sensing.NSI), np.int64),
            mo_fx=np.zeros((B, N, J)),
            mo_fc=np.zeros((B, N, J)),
            mo_fv=np.zeros((B, N, mon_cap), np.int64),
            mo_fr=np.zeros((B, N, mon_cap), np.int64),
            mo_fm=np.zeros((B, N, 2), np.int64),
            mo_samples=np.zeros((B, N, M), np.int64),
            mo_ticks=np.zeros((B, N, M), np.int64),
            # temperature sensors
            ts_st=np.zeros((B, S_, 2)),
            ts_fx=np.zeros((B, S_, JT)),
            ts_fc=np.zeros((B, S_, JT)),
            ts_primed=np.zeros((B, S_), np.int64),
            ts_fv=np.zeros((B, S_, ts_cap), np.int64),
            ts_fr=np.zeros((B, S_, ts_cap), np.int64),
            ts_fm=np.zeros((B, S_, 2), np.int64),
            ts_latest=np.zeros((B, S_), np.int64),
            ts_new=np.zeros((B, S_), np.bool_),
            ts_sampled=np.zeros((B, S_), np.int8),
            ts_in=np.zeros((B, S_)),
            ts_in_prev=np.zeros((B, S_)),
            # heater readback
            rb_st=np.zeros((B, N, 3)),
            rb_fv=np.zeros((B, N, rb_cap), np.int64),
            rb_fr=np.zeros((B, N, rb_cap), np.int64),
            rb_fm=np.zeros((B, N, 2), np.int64),
            # scenario evaluation cache and values
            sc_cache=scen_arr.new_cache(),
            sc_v0=scen_arr.new_out(),
            sc_v1=scen_arr.new_out(),
            sc_va=scen_arr.new_out(),
            sc_vp=scen_arr.new_out(),
            # compiled controller rows (bound by bind_compiled), command and observation vectors, pipeline
            ctrl_p_i64=np.zeros((B, 1), np.int64),
            # the controller state uses separate integer and floating buffers to preserve its compiled layout.
            ctrl_p_f64=np.zeros((B, 1)),
            ctrl_s_i64=np.zeros((B, 1), np.int64),
            ctrl_s_f64=np.zeros((B, 1)),
            ctrl_s_i64_init=np.zeros((B, 1), np.int64),
            ctrl_s_f64_init=np.zeros((B, 1)),
            act=np.zeros((B, A), np.int64),
            act_popped=np.zeros((B, A), np.int64),
            obs=np.zeros((B, self.maps.obs_size), np.int64),
            pipe_vals=np.zeros((B, pcap, A), np.int64),
            pipe_ticks=np.zeros((B, pcap), np.int64),
            pipe_meta=np.zeros((B, 2), np.int64),
            sat=np.zeros((B, A), np.int64),
            tune=np.zeros((B, L), np.int64),
            fobs=np.zeros((B, fast_obs_size(N)), np.int64),
            fact=np.zeros((B, fast_act_size(N)), np.int64),
            # metrics accumulators, oracle scratch, Truth rows, records
            m_af=metrics_st.af,
            m_ai=metrics_st.ai,
            m_hist=metrics_st.hist,
            m_runhist=metrics_st.runhist,
            m_ref=metrics_st.ref,
            oracle_phi=np.zeros((B, oracle_pts)),
            oracle_k2t=np.zeros((B, oracle_pts)),
            oracle_k2d=np.zeros((B, oracle_pts)),
            oracle_amp=np.zeros((B, oracle_pts)),
            oracle_trt=np.zeros((B, oracle_pts)),
            oracle_psi=np.zeros((B, oracle_pts)),
            oracle_res0=np.zeros((B, optics.RING_RESPONSE_ROW_COUNT, oracle_pts)),
            oracle_res1=np.zeros((B, optics.RING_RESPONSE_ROW_COUNT, oracle_pts)),
            oracle_cw=np.zeros((B, optics.COMPLEX_WORKSPACE_ROW_COUNT, oracle_pts), np.complex128),
            oracle_fw=np.zeros((B, optics.REAL_WORKSPACE_ROW_COUNT, oracle_pts)),
            truth=np.zeros((B, N_TR, N)),
            truth_line=np.zeros((B, 3, L)),
            rec_acc=rec.acc,
            rec_cnt=rec.cnt,
            rec_idx=rec.idx,
            trace=rec.trace,
        )
        self.S = S
        self._run_block = None

    _build = assembly_engine_records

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
        self._reset(noise_seed, k0=k0, protocol=protocol, heater_code=heater_code, bias_code=bias_code)
        self.settle_info = None
        # a requested warm start needs a settled thermal history after resetting the stochastic and digital state.
        if settle:
            self.settle_info = self.settle(heater_code=heater_code, bias_code=bias_code)

    reset = assembly_reset_trajectory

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
    # g26 noise moves the fixed point by about 0.5 mK per tick.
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
    # first iterations can exceed it — about 100 K from branch_low or 240 K from branch_high in nominal g26.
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
                self.run(1, mode=kernel.MODE_OPEN)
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
        self._reset(None, k0=k0, protocol=None, heater_code=heater_code, bias_code=bias_code)
        # restore only the saved thermal history so digital queues start from their reset state.
        S = self.S
        # copy back each lag and observer buffer for all selected worlds.
        for name, val in kept_thermal_state.items():
            getattr(S, name)[...] = val
        S.ring_float[:, rows, :] = kept_ring_state
        S.ring_float[:, kernel.RF_T_BRANCH, :] = S.ring_float[:, kernel.RF_T_RING, :]
        self._init_t_adc()                                  # monitor_pd — the settled PD temperature
        return {"iterations": int(iteration), "iterations_per_world": world_iterations.copy(),
            "max_delta_k": float(np.max(world_delta_k)),
                "converged": bool(np.all(converged_worlds)), "converged_per_world": converged_worlds.copy(),
                "selfheat_not_converged_last": world_failed_solves.copy(),
                    "max_step_k": float(np.max(world_max_step_k)),
                "sh_dt_max_k": float(P0.dt_max_k)}

    settle = solver_settled_thermal_state

    # the body of `reset` (no settle).
    # axes - B = simulated worlds, N = rings or lanes.
    def assembly_reset_device_state(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
        noise_seed: int | None = None,  # noise_seed = seed_noise (1) - first world’s measurement-noise seed - type int scalar or None
        *,
        k0: int = 0,  # k0 = k_0 (ticks) - tick at which reset establishes the initial state - type int scalar
        protocol: str | None = None,  # protocol = protocol (1) - laser ramp or low or high temperature branch initialization - type str scalar or None
        heater_code: ArrayLike | None = None,  # heater_code = c_H0 (codes) - reset heater DAC command per ring - type array-like, broadcast to (B,N) or None
        bias_code: ArrayLike | None = None,  # bias_code = c_bias0 (codes) - reset bias DAC command per ring - type array-like, broadcast to (B,N) or None
    ) -> (
        None  # return = None - restore initial device state and clocks - type None
    ):
        # new measurement-noise seeds change stochastic streams independently of device fabrication.
        if noise_seed is not None and int(noise_seed) != self.noise_seed:
            self.noise_seed = int(noise_seed)
            self._rekey_noise()
        P, S = self.P, self.S
        B, N, L = self.B, self.N, self.L
        # an explicit initialization protocol can select a different thermal branch.
        if protocol is not None:
            codes = {"laser_ramp": 0, "branch_low": 1, "branch_high": 2}
            # reject unknown branch initialization before resetting any registers.
            if protocol not in codes:
                raise ValueError(f"reset protocol must be one of {tuple(codes)}")
            self.P = P = P._replace(reset_protocol=codes[protocol])
            self._run_block = None
        k0 = int(k0)
        self.tick = k0
        # the reset tick anchors converter clocks and observation times.
        self.k_reset = k0
        # clear the mutable numerical state before applying initial codes and thermal history.
        for a in (S.ring_float, S.ring_int, S.ring_int8, S.ring_bool, S.world_int, S.world_float, S.line_float, S.dp_fv,
                  S.dp_fr, S.dp_fm, S.th_x, S.th_g, S.th_u0, S.th_u1, S.junction, S.mo_sf, S.mo_si, S.mo_fx, S.mo_fc,
                  S.mo_fv, S.mo_fr, S.mo_fm, S.mo_samples, S.mo_ticks, S.ts_st, S.ts_fx, S.ts_fc, S.ts_primed, S.ts_fv,
                  S.ts_fr, S.ts_fm, S.ts_latest, S.ts_new, S.ts_sampled, S.rb_st, S.rb_fv, S.rb_fr, S.rb_fm,
                  S.pipe_vals, S.pipe_ticks, S.pipe_meta, S.sat, S.tune, S.fobs, S.fact, S.truth, S.truth_line,
                  S.las_wlo, S.las_whi, S.obs):
            a[...] = 0
        S.las_cache_j[...] = -1
        S.selfheat_float[...] = self._packed_f0
        # kernel caches keyed on their inputs — set keys that match nothing, so the first tick recomputes them
        S.ring_int[:, kernel.RI_HE_TCODE] = -1
        S.ring_int[:, kernel.RI_BI_TCODE] = -1
        S.line_float[:, kernel.LF_PDB_KEY] = np.nan
        S.world_float[:, kernel.WF_LOSS_KEY] = np.nan
        S.sc_cache[...] = self.scen_arrays.new_cache()
        # scenario values at k0 (signals without components keep their defaults)
        arr = self.scen_arrays
        out = arr.new_out()
        scen_eval(np.int64(k0), *arr.kernel_args(S.sc_cache), out)
        S.sc_v0[...] = out
        S.sc_v1[...] = out
        S.sc_vp[...] = out
        # use the scenario layout to locate the ambient and electrical conditions at the reset tick.
        lay = arr.layout
        t_amb = out[:, lay["thermal.t_base_k"][0]] + out[:, lay["thermal.xpu_rise_k"][0]]
        S.world_float[:, kernel.WF_T_BASE0] = t_amb
        S.world_float[:, kernel.WF_T_BASE1] = t_amb
        S.th_t_obs[...] = t_amb[:, None]
        rf, ri = S.ring_float, S.ring_int
        # start the coupled temperature estimates at the same physical ambient reference.
        for idx in (kernel.RF_T_RING, kernel.RF_T_HEATER, kernel.RF_T_BRANCH, kernel.RF_T_NEW, kernel.RF_T_PD):
            rf[:, idx, :] = t_amb[:, None]
        self._init_t_adc()
        # the scenario's ones density at k0 — a controller edge at k0 runs the bit-statistics window before the first interval sets RF_DENS (the window of the bits before k0, at the density sent at k0)
        o_dn = lay["data.ones_density"][0]
        rf[:, kernel.RF_DENS, :] = out[:, o_dn:o_dn + N]
        proto = int(P.reset_protocol)
        # the branch starting point determines which zero of the heating balance is reached first.
        if proto in (0, 1):
            rf[:, kernel.RF_T_BRANCH, :] = -np.inf                  # the cold branch
        else:
            rf[:, kernel.RF_T_BRANCH, :] = np.inf                   # the hot branch
        # fill installed temperature channels with the ambient baseline before the first conversion.
        S.ts_in[...] = t_amb[:, None] if S.ts_in.shape[1] else 0.0
        # heater DAC — registers, FIFO and drive at the initial code (default code_min)
        hp = self.heater_params
        # use each heater’s minimum code unless an explicit starting command is supplied.
        code0 = np.full((B, N), hp.code_lo, np.int64) if heater_code is None else\
            np.clip(np.broadcast_to(np.asarray(heater_code, np.int64), (B, N)), hp.code_lo, hp.code_hi)
        ri[:, kernel.RI_HE_REG] = code0
        ri[:, kernel.RI_HE_PEND] = code0
        ri[:, kernel.RI_HE_LAST] = _NEVER
        S.he_fifo[...] = code0[:, :, None]
        # convert the initial heater codes to physical drive before starting the analog state.
        u0 = np.zeros((B, N))
        # devices may have different DAC transfer curves for the same input codes.
        for b in range(B):
            electrical.physics_heater_drive_target_row(np.ascontiguousarray(code0[b]), P.he_bits, P.he_bit_err[b], P.he_bow[b], u0[b])
        rf[:, kernel.RF_HE_YS] = u0
        rf[:, kernel.RF_HE_YO] = u0
        rf[:, kernel.RF_HE_UT] = u0
        # bias DAC — the scenario's bias at k0 (or code 0 / the given code under controller ownership)
        bp = self.bias_params
        # an explicit bias code takes precedence over the reset scenario.
        if bias_code is not None:
            bcode = np.clip(np.broadcast_to(np.asarray(bias_code, np.int64), (B, N)), 0, bp.helper_maximum_bias_code)
        elif P.bias_ctrl == 0:
            # convert requested bias voltages to codes for a scenario-controlled bias DAC.
            vs = out[:, lay["tx.bias_v"][0]:lay["tx.bias_v"][0] + N]
            vs = np.where(np.isfinite(vs), vs, P.bi_vmin)
            bcode = np.clip(np.rint((vs - P.bi_vmin) / ((P.bi_vmax - P.bi_vmin) / bp.helper_maximum_bias_code)), 0,
                            bp.helper_maximum_bias_code).astype(np.int64)
        else:
            # controller-owned bias starts at the zero-code setting when no override is provided.
            bcode = np.zeros((B, N), np.int64)
        ri[:, kernel.RI_BI_REG] = bcode
        ri[:, kernel.RI_BI_PEND] = bcode
        ri[:, kernel.RI_BI_LAST] = _NEVER
        ri[:, kernel.RI_BI_CODE] = bcode
        # fill every bias delay slot so settling starts at the chosen reset voltage.
        S.bi_fifo[...] = bcode[:, :, None]
        v0 = np.zeros((B, N))
        # evaluate each device’s bias transfer at the initial code.
        for b in range(B):
            electrical.physics_bias_drive_target_row(np.ascontiguousarray(bcode[b]), P.bi_bits, P.bi_bit_err[b], P.bi_bow[b],
                                       P.bi_vmin[b], P.bi_vmax[b], v0[b])
        rf[:, kernel.RF_BI_YS] = v0
        rf[:, kernel.RF_BI_YO] = v0
        rf[:, kernel.RF_BI_VT] = v0
        # match initial average voltage to the fully settled end voltage.
        rf[:, kernel.RF_BI_VAVG] = v0
        # data path — PRBS phases use tick-zero draws, matching DatapathBank.assembly_reset_lane_counters
        if P.dp_period > 0:
            # derive reproducible starting phases separately for each device.
            for b in range(B):
                # lane-specific keys prevent different rings from transmitting the same PRBS segment.
                for n in range(N):
                    u = rng.uniform(P.dp_key_pat[b], n, 0, SLOT_PRBS_PHASE)
                    # map the uniform draw into the discrete PRBS period.
                    ri[b, kernel.RI_DP_BITPOS, n] = int(u * P.dp_period)
        # sensors — flags stay valid until a fault.
        # reset the fast-kernel cursor
        S.ring_bool[:, kernel.RB_MO_VALID, :] = True
        ri[:, kernel.RI_FAST_SEEN, :] = -1
        ri[:, kernel.RI_ASSIGN, :] = -1
        ri[:, kernel.RI_DECL, :] = P.ring_to_line[None, :]
        # held commands start from latched registers — mrm.control.api ABI rule
        S.act[...] = 0
        # only installed actuator channels need entries in the initial command vector.
        if self.maps.act_size:
            S.act[:, :self.maps.act_size] = self.maps.act_init
        # the registers of the non-DAC actuators start at their channel init values (they are the held command until the controller writes them)
        for i in range(self.maps.act_map.shape[0]):
            row = self.maps.act_map[i]
            dst, o, sz = int(row[AM_DST]), int(row[AM_OFFSET]), int(row[AM_SIZE])
            if dst == DST_HEATER:
                # make the controller’s held heater command agree with the physical register.
                S.act[:, o:o + sz] = code0
            elif dst == DST_BIAS:
                # initialize the corresponding bias command from its independent DAC.
                S.act[:, o:o + sz] = bcode
            elif dst == DST_ASSIGN:
                # copy wavelength ownership into the assignment register.
                ri[:, kernel.RI_ASSIGN] = S.act[:, o:o + sz]
            elif dst == DST_BS_THR:
                # the bit-statistics comparator needs its configured initial threshold.
                ri[:, kernel.RI_BS_THR] = S.act[:, o:o + sz]
            elif dst == DST_PGA:
                # apply the initial monitor gain selector before the first conversion.
                ri[:, kernel.RI_PGA] = S.act[:, o:o + sz]
            elif dst == DST_TUNE:
                # seed the laser tuning register before producing its first optical line.
                S.tune[:, :sz] = S.act[:, o:o + sz]
        # first controller edge at or after k0
        per, ph0 = int(P.period), int(P.phase)
        # round up to find the first controller edge at or after reset.
        j0 = 0 if k0 <= ph0 else -(-(k0 - ph0) // per)
        S.world_int[:, kernel.WI_EDGE_IDX] = j0
        # each device can have independently keyed scheduling jitter.
        for b in range(B):
            # deterministic schedules use a zero offset at every edge.
            jitter_ticks = int(helper_controller_edge_jitter(P, b, j0)) if P.jitter > 0 else 0
            # add the keyed jitter after locating the nominal edge on the integer time grid.
            S.world_int[b, kernel.WI_EDGE_NEXT] = ph0 + j0 * per + jitter_ticks
        S.world_int[:, kernel.WI_K_RESET] = k0
        S.world_int[:, kernel.WI_ORACLE_NEXT] = k0
        # the reset has no unfinished controller edge waiting to resume.
        S.world_int[:, kernel.WI_PENDING_EDGE] = -1
        S.world_int[:, kernel.WI_SAT_FIRST_TICK] = -1  # no command clipped yet (on_out_of_range — error)
        # a bound compiled controller restarts from its post-init state (kept by bind_compiled. it is also what fault.controller_reset restores), so an episode after reset() repeats the first one exactly
        if self._ctrl is not None:
            S.ctrl_s_i64[...] = S.ctrl_s_i64_init
            S.ctrl_s_f64[...] = S.ctrl_s_f64_init
        self.metrics_state.reset(k0, code0)
        self.records_state.reset()
        self.validator.reset()
        self._pending = False

    _reset = assembly_reset_device_state

    # set the ADC reference temperature at reset before the first thermal interval.
    # monitor_pd uses PD temperature.
    # package_base uses base temperature.
    # this matches the temperature written each interval, including when a controller edge occurs at the reset tick.
    def assembly_initial_adc_temperatures(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    ) -> (
        None  # return = None - initialize the converter temperature from its configured physical site - type None
    ):
        S = self.S
        # a monitor-referenced ADC follows the local photodiode temperature.
        if int(self.P.mo_adc_site) == sensing.ADC_REF_MONITOR_PD:
            S.ring_float[:, kernel.RF_T_ADC, :] = S.ring_float[:, kernel.RF_T_PD, :]
        else:
            # a package-referenced ADC instead sees the common base temperature of its world.
            S.ring_float[:, kernel.RF_T_ADC, :] = S.world_float[:, kernel.WF_T_BASE1][:, None]

    _init_t_adc = assembly_initial_adc_temperatures

    # replace noise-stream keys from noise_seed.
    # preserve device and scenario keys.
    def assembly_measurement_noise_streams(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    ) -> (
        None  # return = None - replace measurement-noise keys and invalidate the bound runner - type None
    ):
        B = self.B
        nseeds = rng.batch_seeds(self.noise_seed, B)
        self._nseeds = nseeds
        u64 = np.uint64
        mon_hw = self.monitor_hw
        self.P = self.P._replace(
            key_sched=packing_contiguous_kernel_array([rng.stream_key(int(s), int(rng.Stream.SCHEDULE)) for s in nseeds], u64),
            las_key_rin=packing_contiguous_kernel_array([rng.stream_key(int(s), int(rng.Stream.LASER_RIN)) for s in nseeds], u64),
            dp_key_pat=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "pattern"), u64),
            dp_key_dp=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "datapath"), u64),
            bi_key=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "dac_bias"), u64),
            mo_key_adc=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, mon_hw.stream), u64),
            mo_key_shot=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "shot_noise"), u64),
            ts_key=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "adc_temp"), u64),
            rb_key=packing_contiguous_kernel_array(sensing.assembly_sensor_stream_keys(nseeds, B, "adc_readback"), u64))
        # rebinding parameter buffers invalidates the cached engine specialization.
        self._run_block = None

    _rekey_noise = assembly_measurement_noise_streams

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

    bind_compiled = packing_bind_controller_buffers

    # restore a bound controller after its Python-side fault.controller_reset.
    # call after ctrl.reset(spec).
    # copy its new state into the engine arrays when shapes match.
    # otherwise bind new arrays and invalidate the compiled function cache.
    # Python step and fast_kernel must share state.
    # restore held heater and bias actions from latched DAC registers.
    # other actuators keep their held commands, matching the engine's _sync_act_a restart path.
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

    restart_compiled = packing_restore_controller_buffers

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
            self._run_block = kernel.get_run_block(self.P, self.S)
        return self._run_block

    _fn = cache_compiled_run_block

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
        fn = self._fn()
        # use the null controller at a missing callback slot while the plant still advances.
        fn(kernel.null_step if step_fn is None else step_fn, kernel.null_step if fast_fn is None else fast_fn,
           self.P, self.S, np.int64(self.tick), np.int64(n), np.int64(mode), np.int64(1 if resume else 0), done,
           n_threads=self.n_threads if n_threads is None else n_threads)
        # the Python clock can report only one tick count for the whole device batch.
        if np.any(done != done[0]):
            raise RuntimeError(f"worlds advanced by different tick counts {done}: the Python path needs edges shared "
                               "by every world (no tick jitter)")
        # the public tick advances by the work actually completed before the next edge.
        self.tick += int(done[0])
        return int(done[0])

    run = physics_run_ticks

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
            acts = self.validator.validate(dict(inputs))
            self.spec.layout.pack_act(acts, self.S.act[:, :self.maps.act_size])
            # apply the digital computation latency before any physical DAC dynamics.
            latch = np.int64(self.tick + self.controller_latency_ticks)
            # each sampled device has its own queue of pending actions.
            for b in range(self.B):
                # S is the plant state holding the actuator values and command queues.
                S = self.S
                # increase capacity before retrying so a burst of user commands cannot discard an older vector.
                if not io_enqueue_command_vector(S.pipe_vals[b], S.pipe_ticks[b], S.pipe_meta[b], S.act[b], latch):
                    self._grow_pipeline()
                    S = self.S
                    # retry the same command on the enlarged buffer before advancing physical time.
                    if not io_enqueue_command_vector(S.pipe_vals[b], S.pipe_ticks[b], S.pipe_meta[b], S.act[b], latch):
                        raise RuntimeError("controller pipeline: push failed after growing it")
        self.run(int(n_ticks), mode=kernel.MODE_OPEN)

    advance = physics_advance_with_commands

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

    _grow_pipeline = assembly_larger_command_queue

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
        _, _, sensors, new = self.spec.layout.unpack_obs(self.S.obs)
        return (
            sensors,
            new,
        )

    sample_sensors = io_sample_sensors

    # return the last released observation's tick from world zero.
    def helper_last_observation_tick(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    ) -> (
        int  # return = k_obs (ticks) - last released observation tick of world zero - type int scalar
    ):
        # the controller observation layout stores its released tick in the first slot.
        return int(self.S.obs[0, 0])

    observation_tick = helper_last_observation_tick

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
            conditions=self._conditions(),
        )

    truth = io_snapshot_physical_state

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

    _conditions = io_snapshot_device_conditions

    # summarize online accumulators since the last reset.
    def helper_summarize_metrics(
        self: Plant,  # self = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    ) -> (
        dict  # return = metrics (mixed units) - aggregated lock and modulation statistics - type dict
    ):
        # reduce online counters into drift, lock and modulation metrics since reset.
        return summarize(self.metrics_state)

    metrics = helper_summarize_metrics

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
        return self.records_state.traces(self.dt, self.k_reset)

    traces = io_recorded_traces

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

    diagnostics = io_run_diagnostics


# kernel array helpers
# make a writable C-contiguous copy for a compiled argument.
# numba types include dtype, dimensions, layout, and writability.
# consistent types reuse the compiled engine.
# a read-only or strided view would require another compilation.
def packing_contiguous_kernel_array(
    a: ArrayLike,  # a = v (input units) - numeric data to prepare for the kernel - type array-like, broadcast to (...)
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested NumPy element type - type DTypeLike
) -> (
    np.ndarray  # return = v (input units) - writable contiguous copy at the input shape - type numeric ndarray, shape (...)
):
    return np.array(a, dtype=dtype, order="C", copy=True)

_kernel_arr = packing_contiguous_kernel_array


# broadcast x to (B, N) with NumPy rules, then copy for the engine.
# a one-dimensional x is per ring, length N.
# per-world values require a trailing singleton axis.
# unlike sensing/datapath _arr_bn, this helper does not interpret a length-B vector as per world.
# axes - B = simulated worlds, N = rings or lanes.
def packing_ring_parameter_matrix(
    x: ArrayLike,  # x = v (input units) - numeric data to prepare for the kernel - type array-like, broadcast to (...)
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    N: int,  # N = N (1) - number of physical rings - type int scalar
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested NumPy element type - type DTypeLike
) -> (
    np.ndarray  # return = v (input units) - writable bank parameter values - type numeric ndarray, shape (B,N)
):
    # broadcast per-ring values over worlds before copying into writable engine memory.
    return packing_contiguous_kernel_array(np.broadcast_to(np.asarray(x, dtype=dtype), (B, N)), dtype)

_kernel_arr_bn = packing_ring_parameter_matrix


# copy x as an engine argument.
# broadcast a scalar or length-one input to (B,).
# flatten other inputs first.
# a length-B vector passes through.
# other lengths pass through unchanged.
def packing_world_parameter_vector(
    x: ArrayLike,  # x = v (input units) - numeric data to prepare for the kernel - type array-like, broadcast to (...)
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested NumPy element type - type DTypeLike
) -> (
    np.ndarray  # return = v (input units) - contiguous flat vector with a shared scalar expanded across worlds - type numeric ndarray, shape (...)
):
    flat_values = np.asarray(x, dtype=dtype).reshape(-1)
    # expand shared settings across devices and preserve explicitly sized vectors.
    return packing_contiguous_kernel_array(np.broadcast_to(flat_values, (B,)) if flat_values.size in (1, B) else flat_values, dtype)

_kernel_arr_b = packing_world_parameter_vector


# reject read-only or non-contiguous arrays before compiling the engine.
# these layouts change numba's argument types and can trigger minutes of avoidable recompilation.
def validation_check_kernel_storage(
    tup: kernel.KParams | kernel.KState,  # tup = buffers (mixed units) - compiled parameter or state record - type kernel.KParams | kernel.KState
    what: str,  # what = name (1) - record label for a storage error - type str scalar
) -> (
    None  # return = None - reject incompatible mutable kernel storage - type None
):
    # inspect named fields so invalid storage can be reported at its point of entry.
    for name, value in zip(tup._fields, tup):
        # a read-only or strided buffer changes the compiled signature or prevents in-place updates.
        if isinstance(value, np.ndarray) and not (value.flags.c_contiguous and value.flags.writeable):
            raise TypeError(f"kernel argument {what}.{name} must be a writeable C-contiguous array")

_check_kernel_arrays = validation_check_kernel_storage


# supply contiguous integer codes to the compiled action interface.
def packing_action_codes(
    a: ArrayLike,  # a = v (input units) - numeric data to prepare for the kernel - type array-like, broadcast to (...)
) -> (
    NDArray[np.int64]  # return = u (codes) - contiguous action codes preserving the supplied shape - type int64 ndarray, shape (...)
):
    return np.ascontiguousarray(a, dtype=np.int64)

_ensure_act = packing_action_codes


# return a length-N index map, filling absent entries with -1.
# axes - N = rings or lanes.
def helper_per_ring_index(
    idx: ArrayLike,  # idx = i (1) - supplied per-ring channel indices - type array-like, broadcast to (N,)
    N: int,  # N = N (1) - number of physical rings - type int scalar
) -> (
    NDArray[np.int64]  # return = i (1) - channel index per ring with minus one for missing entries - type int64 ndarray, shape (N,)
):
    indices = np.asarray(idx, np.int64).reshape(-1)
    # a complete map already identifies a sensor index for every ring.
    if indices.size == N:
        return indices
    ring_indices = np.full(N, -1, np.int64)
    ring_indices[:indices.size] = indices[:N]
    return ring_indices

_per_ring_index = helper_per_ring_index


# return controller edge j's tick jitter in world b from the schedule stream.
def helper_controller_edge_jitter(
    P: kernel.KParams,  # P = params (mixed units) - engine parameters containing the schedule stream and jitter limit - type kernel.KParams
    b: int,  # b = b (1) - world index - type int scalar
    j: int,  # j = j (1) - index of the controller clock edge - type int scalar
) -> (
    int  # return = delta_k (ticks) - reproducible scheduled-edge offset - type int scalar
):
    # key edge jitter by world and edge index to make resettable schedules reproducible.
    return edge_jitter(P.key_sched[b], np.int64(j), np.int64(P.jitter))

_edge_jitter_ticks = helper_controller_edge_jitter

__all__ += [
    "assembly_calibrated_scenario",
]
