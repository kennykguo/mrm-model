# run a batch of simulated worlds or survey their locked steady states.
# `run` loads inputs, builds the plant and controller, resets them, advances time, and collects results.
# experiments call it once per case.
# the controller specification comes from the unsampled config so it does not reveal the sampled device parameters.
# open-loop runs have no controller.
# compiled controllers step inside the kernel.
# Python controllers run when the kernel stops at shared controller edges.
# ordinary controllers receive released sensor channels.
# explicitly truth-fed validation controllers also receive plant truth.
# `solve_locked_steady_state` instead surveys ambient and bias points using static heat balance and stable optical targets.
# it does not simulate time.
# `warm_start_codes` uses that survey to choose initial heater codes.
from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mrm.core.device_inputs import helper_design_fingerprint
from mrm.control.api import (
    CompiledController,
    ControllerSpec,
    Observation,
    helper_controller_fast_kernel,
    helper_merge_round_robin,
)
from mrm.core.channels import OBS_ACTIVE_RING
from mrm.core.timing import validation_duration_ticks
from mrm.plant.plant import Plant, Truth
from mrm.sim import kernel
from mrm.sim.lock_conditions import DATA_STATE_KEYS
from mrm.sim.metrics import MetricsSpec
from mrm.sim.run_inputs import (
    assembly_run_controller,
    assembly_run_scenario,
    assembly_run_inputs,
)
from mrm.sim.steady_state import (
    LockedSteadyStateResult,
    solve_locked_steady_state,
)
from mrm.sim.warm_start import (
    WARM_START_ALIASES,
    WARM_START_MODES,
    _warm_start_codes,
    reset_data_state,
    warm_start_codes,
    warm_start_mode,
)

__all__ = [
    'DATA_STATE_KEYS',
    'LockedSteadyStateResult',
    'RunResult',
    'ScoreSplitWarning',
    'WARM_START_ALIASES',
    'WARM_START_MODES',
    'assembly_run_inputs',
    'reset_data_state',
    'run',
    'solve_locked_steady_state',
    'warm_start_codes',
    'warm_start_mode',
]


# ticks per kernel call of the compiled and open-loop paths (`run(..., chunk_ticks=)`)
DEFAULT_CHUNK_TICKS = 100_000


# one run
# metrics, optional traces, final truth, and provenance for one run.
# metrics contain per-ring `(B, N)` values and world summaries.
# traces contain sample times and recorded values with time as the leading axis.
# manifest inputs record config, scenario, controller, seeds, timing, and diagnostics.
# `wall_s` is elapsed execution time.
# `plant` supports interactive follow-up.
@dataclass
class RunResult:
    metrics: dict
    trace: dict | None
    truth_final: Truth
    manifest_inputs: dict
    diagnostics: dict = field(default_factory=dict)
    wall_s: float = 0.0
    plant: Any = None

    # simulated seconds per wall-clock second (inf when wall_s is 0).
    @property
    def sim_s_per_wall_s(self: RunResult) -> float:
        simulated_s = self.manifest_inputs.get("duration_s", 0.0)
        return simulated_s / self.wall_s if self.wall_s > 0 else math.inf


# a scoring split ends an automatic substep away from a controller edge.
# the extra boundary changes the valid substep sequence and can change the trajectory.
# see the scoring rules in `docs/ENGINE.md`.
class ScoreSplitWarning(UserWarning):
    pass


# run B worlds for a duration in seconds and return their results.
# `cfg_or_params` is a Config, preset name, YAML path string, or PlantParams.
# PlantParams input also needs `cfg` in options for the controller specification.
# `seeds` accepts an integer or base seeds for device, uncertainty, noise, and scenario streams.
# world b uses each base plus b.
# `batch` applies at realization.
# `controller` accepts None for open loop, a registry name or external class reference, or an existing controller.
# named controllers use `controller_params`.
# `scenario` accepts a registry name, Scenario, or None for the config's scenario.
# pending aggressor targets are calibrated against the plant before compilation.
# `record` selects Truth fields through RecordSpec objects or equivalent tuples.
# None keeps metrics without traces.
# `metrics` accepts MetricsSpec or config overrides.
# an oracle lock reference measures errors about its operating point.
# reset options include explicit `heater_code` arrays or a warm-start mode, `reset_protocol`, and `settle`.
# settling uses the reset inputs and requires a branch protocol, choosing branch_high by default.
# `factory_table` is loaded before controller reset and requires the controller's load_factory_cal method.
# `path` selects auto, compiled, or Python execution.
# each run updates the optical and thermal states on every plant tick.
# `uncertainty` and `variation` override the experiment sampling modes.
# `n_threads` controls plant threads.
# `chunk_ticks` sets kernel block size, default 100000.
# without jitter, blocks end on controller edges so chunk size does not change the automatic step sequence.
# `score_from_s` restarts metrics after startup while records and control continue.
# lock times are then relative to that split.
# `oracle`, `histogram` and `oracle_period_ticks` configure metric evaluation.
# `sh_tol_k` sets the self-heating root tolerance in K.
def run(
    cfg_or_params,
    controller=None,
    scenario=None,
    duration_s: float = 1e-3,
    batch: int = 1,
    seeds=None,
    record=None,
    metrics=None,
    **options,
) -> RunResult:
    if options.get("substep_policy") not in (None, "fixed"):
        raise ValueError("experiments advance the optical and thermal states on every plant tick (substep_policy=fixed)")
    return _run_with_timing("fixed", cfg_or_params, controller, scenario, duration_s, batch, seeds, record, metrics, **options)


# The golden soak reproduces its recorded multi-tick schedule. New experiments always pass "fixed".
def _run_with_timing(
    step_policy,
    cfg_or_params,
    controller=None,
    scenario=None,
    duration_s: float = 1e-3,
    batch: int = 1,
    seeds=None,
    record=None,
    metrics=None,
    **options,
) -> RunResult:

    if "optics_far_hold" in options:
        raise ValueError("optics_far_hold is retired - use the general ring calculation")
    started_at = time.perf_counter()
    # 1.
    # load worlds and build the scenario, controller interface, and metric settings
    cfg, plant_params, seed_bases = assembly_run_inputs(cfg_or_params, batch=batch, seeds=seeds,
        uncertainty=options.get("uncertainty"),
                                      variation=options.get("variation"), cfg=options.get("cfg"))
    B = int(plant_params.batch)
    dt_s = float(plant_params.timing.dt_s)
    n_ticks = validation_duration_ticks(float(duration_s), dt_s, "duration_s")
    scenario_object = assembly_run_scenario(scenario, cfg)
    controller_object = assembly_run_controller(controller, options.get("controller_params"))
    if isinstance(metrics, MetricsSpec):
        metrics_spec = metrics
    else:
        metric_overrides = dict(metrics or {})
        for k in ("oracle_period_ticks",):
            if k in options:
                metric_overrides[k] = options[k]
        metrics_spec = MetricsSpec.assembly_scoring_settings(cfg, **metric_overrides)
    controller_spec = ControllerSpec.assembly_from_config(cfg, n_batch=B, nominal=cfg, scenario_drives=scenario_object.helper_owned_actuators,
                                           scenario_offsets=scenario_object.helper_offset_actuators)
    latency_ticks = int(getattr(controller_object, "latency_ticks", 0) or 0) if controller_object is not None else 0
    fast_kernel = helper_controller_fast_kernel(controller_object) if controller_object is not None else None
    path = options.get("path", "auto")
    compiled = isinstance(controller_object, CompiledController) and path in ("auto", "compiled")
    if path == "compiled" and not isinstance(controller_object, CompiledController):
        raise TypeError("path='compiled' needs a CompiledController")
    if fast_kernel is not None and not isinstance(controller_object, CompiledController):
        raise TypeError("a fast_kernel needs the CompiledController state arrays (mrm.control.api)")
    plant = Plant(plant_params, scenario_object, controller_spec, controller_latency_ticks=latency_ticks,
        noise_seed=seed_bases["noise"],
                  scenario_seed=seed_bases["scenario"], metrics=metrics_spec, record=record, record_ticks=n_ticks,
                  substep_policy=step_policy,
                  auto_max_ticks=int(options.get("auto_max_ticks", 64)), fast_kernel=fast_kernel is not None,
                  oracle=options.get("oracle", True), histogram=options.get("histogram"),
                  **{k: options[k] for k in ("sh_tol_k",) if k in options})

    # 2.
    # reset at cold, supplied, or surveyed heater codes
    settle = bool(options.get("settle", False))
    protocol = options.get("reset_protocol") or ("branch_high" if settle else None)
    heater_code = options.get("heater_code")
    no_code = supply_limited = hopped = None
    warm_mode = warm_start_mode(heater_code) if isinstance(heater_code, str) else None
    if isinstance(heater_code, str):
        heater_code, no_code, supply_limited, hopped = _warm_start_codes(plant, cfg, heater_code)
    plant.assembly_reset_trajectory(protocol=protocol, heater_code=heater_code, settle=settle)
    n_threads = options.get("n_threads")
    plant.n_threads = n_threads
    if controller_object is not None:
        table = options.get("factory_table")
        if table is not None:
            if not hasattr(controller_object, "load_factory_cal"):
                raise TypeError(f"factory_table given but {type(controller_object).__name__} has no load_factory_cal")
            controller_object.load_factory_cal(table)
        controller_object.reset(controller_spec)

    # 3.
    # advance time, with an optional boundary where metric scoring restarts
    segments, score_tick = _score_segments(plant, n_ticks, dt_s, options.get("score_from_s"),
                                           python_path=controller_object is not None and not compiled)
    chunk_ticks = int(options.get("chunk_ticks", DEFAULT_CHUNK_TICKS))
    if chunk_ticks < 1:
        raise ValueError(f"chunk_ticks must be >= 1, got {chunk_ticks}")
    if controller_object is not None and not compiled and controller_spec.tick_jitter_ticks > 0:
        raise NotImplementedError("the Python controller path needs edges shared by every world (no tick "
                                  "jitter); use a CompiledController")
    if controller_object is not None and compiled:
        plant.packing_bind_controller_buffers(controller_object)
    for segment_index, segment_ticks in enumerate(segments):
        if segment_index == 1:
            # restart metric accumulators while preserving the trajectory, records, oracle lock reference, and previous controller latch.
            plant.metrics_state.packing_restart_scoring(plant.tick, np.ascontiguousarray(plant.S.ring_int[:, kernel.RI_HE_REG, :]))
        if controller_object is None:
            _run_open(plant, segment_ticks, n_threads, chunk=chunk_ticks)
            controller_name = None
        elif compiled:
            end_tick = plant.tick + segment_ticks
            while plant.tick < end_tick:
                plant.physics_run_ticks(_block_end(plant, end_tick, chunk_ticks) - plant.tick, mode=kernel.MODE_COMPILED,
                          step_fn=controller_object.step_fn, fast_fn=fast_kernel)
                if controller_spec.on_out_of_range == "error":
                    _raise_if_clipped(plant, controller_spec)
            controller_name = controller_object.name
        else:
            _run_python(plant, controller_object, controller_spec, segment_ticks, fast_kernel, bind=segment_index == 0)
            controller_name = getattr(controller_object, "name", type(controller_object).__name__)

    # 4.
    # results and the manifest inputs
    wall_s = time.perf_counter() - started_at
    summary = plant.helper_summarize_metrics()
    diagnostics = plant.io_run_diagnostics()
    if not compiled and controller_object is not None:
        diagnostics["saturation_counts_python"] = plant.validator.helper_saturation_counts()
    trace = plant.io_recorded_traces() if record else None
    manifest_inputs = {
        "config_fingerprint": helper_design_fingerprint(cfg),
        "config_hash": getattr(plant_params, "config_hash", None), "seeds": seed_bases, "batch": B,
            "n_rings": int(plant_params.n_rings),
        "n_lines": int(plant_params.n_lines), "dt_s": dt_s, "n_ticks": int(n_ticks), "duration_s": n_ticks * dt_s,
        "substep_policy": plant.substep_policy, "scenario": scenario_object.name,
        "scenario_fingerprint": scenario_object.helper_scenario_fingerprint(),
            "time_compression": float(scenario_object.time_compression),
        "aggressor_calibration": plant.aggressor_calibration, "controller": controller_name,
        "controller_path": None if controller_object is None else ("compiled" if compiled else "python"),
        "controller_latency_ticks": latency_ticks, "spec_fingerprint": controller_spec.helper_spec_fingerprint(),
        "metrics_settings": summary.get("settings"), "world": getattr(plant_params, "world", None),
        "world_choices": getattr(plant_params, "world_choices", None),
        "records": [r.packing_record_key for r in plant.records_state.specs], "diagnostics": diagnostics, "chunk_ticks": chunk_ticks,
        "warm_start": {"heater_code": None if heater_code is None else np.asarray(heater_code).tolist(),
                       "reset_protocol": protocol, "settle": plant.settle_info,
                       "factory_table": options.get("factory_table") is not None,
                       "no_code": None if no_code is None else no_code.tolist(),
                       "supply_limited": None if supply_limited is None else supply_limited.tolist(),
                       "mode": warm_mode,
                       "order_hopped": None if hopped is None else hopped.tolist()}}
    if scenario_object.time_compression != 1.0:
        manifest_inputs["compression_note"] = ("compressed result: report it only after mrm.scenarios."
                                               "validation_compression_certificate (the convergence test of a "
                                               "time-compressed scenario)")
    if score_tick is not None:
        manifest_inputs["score_from_tick"] = int(score_tick)
        manifest_inputs["score_from_s"] = float(score_tick * dt_s)
    return RunResult(metrics=summary, trace=trace, truth_final=plant.io_snapshot_physical_state(), manifest_inputs=manifest_inputs,
                     diagnostics=diagnostics, wall_s=wall_s, plant=plant)


# the kernel paths
# split run length into pre-score and scored ticks, or leave it as one segment.
# convert the split from seconds to integer ticks after reset.
# the Python path moves an edge split one tick later so it can resume correctly.
# warn when an automatic-policy split creates an extra substep boundary away from an edge.
def _score_segments(
    plant: Plant,
    n_ticks: int,
    dt: float,
    score_from_s,
    *,
    python_path: bool,
) -> tuple[
    list[int],
    int | None,
]:
    if score_from_s is None or float(score_from_s) == 0.0:
        return (
            [n_ticks],
            None,
        )
    n_before = validation_duration_ticks(float(score_from_s), dt, "score_from_s")
    if python_path:
        period, phase0 = int(plant.P.period), int(plant.P.phase)
        split_tick = plant.tick + n_before
        if period > 0 and split_tick >= phase0 and (split_tick - phase0) % period == 0:
            n_before += 1
    if not 0 < n_before < n_ticks:
        raise ValueError(f"score_from_s = {score_from_s} s must lie inside the run (0, {n_ticks * dt} s)")
    kernel_params = plant.P
    if int(kernel_params.policy) == kernel.POLICY_AUTO:
        # a controller edge already ends an automatic substep.
        # other split ticks add a boundary.
        # jitter gives different edge times in each world.
        period, phase0 = int(kernel_params.period), int(kernel_params.phase)
        split_tick = plant.tick + n_before
        on_edge = int(kernel_params.jitter) == 0 and period > 0 and split_tick >= phase0 and (split_tick - phase0) % period == 0
        if not on_edge:
            why = ("the controller edges differ per world (tick jitter)" if int(kernel_params.jitter) else
                   f"tick {split_tick} is not a controller edge (phase {phase0} + j x {period} ticks)"
                   + (", the Python controller path moved it one tick past one" if python_path else ""))
            warnings.warn(f"score_from_s = {score_from_s} s under the auto substep policy: {why}; the scoring split "
                          "ends a substep there, so the plant trajectory differs from the unscored run's (another "
                          "valid step sequence of the policy). Put the split on a controller edge to keep it "
                          "(docs/ENGINE.md, section 2 'Inputs')", ScoreSplitWarning, stacklevel=3)
    return (
        [n_before, n_ticks - n_before],
        n_before,
    )


# choose the next block end at or after the requested chunk, capped by k_end.
# without jitter, round forward to a controller edge.
# an automatic substep already ends there, so chunk size leaves its sequence unchanged.
# with jitter, world edges differ and the requested block boundary can shorten a substep.
def _block_end(
    plant: Plant,
    k_end: int,
    chunk: int,
) -> int:
    end = plant.tick + chunk
    if end >= k_end:
        return k_end
    kernel_params = plant.P
    period, phase0 = int(kernel_params.period), int(kernel_params.phase)
    if int(kernel_params.jitter) == 0 and period > 0:
        end = phase0 if end <= phase0 else phase0 + -(-(end - phase0) // period) * period
    return min(end, k_end)


# open loop — advance the plant n_ticks in kernel blocks (the sensors still release at the controller edges).
# n_threads is not used here — run() has already set plant.n_threads.
def _run_open(
    plant: Plant,
    n_ticks: int,
    n_threads=None,
    chunk: int = DEFAULT_CHUNK_TICKS,
) -> None:
    end_tick = plant.tick + n_ticks
    while plant.tick < end_tick:
        plant.physics_run_ticks(_block_end(plant, end_tick, chunk) - plant.tick, mode=kernel.MODE_OPEN)


# raise for the earliest out-of-range compiled-controller command.
# the kernel clips commands and records the first violation per world.
# inspect those records after the block finishes.
# use the same ActionRangeError as the Python validator.
# outputs after the offending step are not a successful run.
def _raise_if_clipped(
    plant: Plant,
    spec,
) -> None:
    from mrm.control.api import ActionRangeError
    world_int = plant.S.world_int
    first_tick = world_int[:, kernel.WI_SAT_FIRST_TICK]
    worlds_hit = np.flatnonzero(first_tick >= 0)
    if worlds_hit.size == 0:
        return
    world_index = int(worlds_hit[np.argmin(first_tick[worlds_hit])])
    element, value, tick = (int(world_int[world_index, kernel.WI_SAT_FIRST_ELEM]), int(world_int[world_index,
        kernel.WI_SAT_FIRST_VAL]),
                       int(first_tick[world_index]))
    action_field = next(f for f in spec.layout.act if f.offset <= element < f.offset + f.size)
    channel = spec.channels[action_field.name]
    indices = ([world_index, *(int(i) for i in np.unravel_index(element - action_field.offset,
        action_field.shape))] if action_field.shape
           else [world_index])
    raise ActionRangeError(f"{action_field.name}{indices} = {value} outside [{channel.min}, {channel.max}] ({channel.unit}) at "
                           f"tick {tick} (compiled path: the first out-of-range command; {int(worlds_hit.size)} of "
                           f"{world_int.shape[0]} worlds had one); set controller_interface.on_out_of_range: clip to "
                           f"saturate instead")


# step a Python controller at shared edges using released observations.
# the kernel pauses at an edge, then resumes after actions are validated and packed.
# round-robin edges apply per-ring commands only to the active ring.
# handle controller-reset faults and rebind compiled state when needed.
# `bind=False` continues an already bound controller after a scoring split.
def _run_python(
    plant: Plant,
    ctrl,
    spec,
    n_ticks: int,
    fast,
    bind: bool = True,
) -> None:
    end_tick = plant.tick + n_ticks
    resume = False
    truth_fed = bool(getattr(ctrl, "truth_fed", False))
    held = getattr(ctrl, "act", None) if isinstance(ctrl, CompiledController) else None
    if isinstance(ctrl, CompiledController) and bind:
        plant.packing_bind_controller_buffers(ctrl)
    action_width = plant.maps.act_size
    while plant.tick < end_tick:
        plant.physics_run_ticks(end_tick - plant.tick, mode=kernel.MODE_PYTHON, resume=resume,
                  step_fn=None, fast_fn=fast)
        resume = False
        if plant.tick >= end_tick:
            break
        if int(plant.S.world_int[0, kernel.WI_PENDING_EDGE]) != plant.tick:
            continue
        active_ring = int(plant.S.obs[0, OBS_ACTIVE_RING])          # edges are shared by every world on this path
        held_edge = plant.S.act[:, :action_width].copy() if active_ring >= 0 else None
        if np.any(plant.S.world_int[:, kernel.WI_CTRL_RESET]):      # scenario fault.controller_reset
            ctrl.reset(spec)
            plant.S.world_int[:, kernel.WI_CTRL_RESET] = 0
            if held is not None:
                # CompiledController.reset allocates new state and held-command arrays.
                # copy values into the kernel arrays, then bind the controller to those arrays.
                # refill the held command from latched registers, as in a kernel restart.
                # otherwise fast_kernel would continue to update the old controller state.
                # the held command is clipped from now on.
                plant.packing_restore_controller_buffers(ctrl)
                held = getattr(ctrl, "act", None)
        sensors, is_new = plant.io_sample_sensors()
        active = None
        if active_ring >= 0:
            active = np.zeros(spec.n_rings, dtype=bool)
            active[active_ring] = True
        observation = Observation(plant.tick, plant.dt, sensors, is_new, active)
        actions = ctrl.step(observation, truth=plant.io_snapshot_physical_state()) if truth_fed else ctrl.step(observation)
        if active_ring >= 0:
            # validate only the active ring's per-ring commands, matching kernel enforcement.
            actions = helper_merge_round_robin(spec, actions, held_edge, active_ring)
        checked = plant.validator.validation_actions(actions)
        spec.layout.packing_actions(checked, plant.S.act[:, :action_width])
        if held is not None and held is not plant.S.act:
            held[...] = plant.S.act[:, :action_width]
        resume = True
