# run a batch of simulated worlds or survey their locked steady states.
# `physics_run_scenario` loads inputs, builds the plant and controller, resets them, advances time, and collects results.
# experiments call it once per case.
# the controller specification comes from the unsampled config so it does not reveal the sampled device parameters.
# open-loop runs have no controller.
# compiled controllers step inside the kernel.
# Python controllers run when the kernel stops at shared controller edges.
# ordinary controllers receive released sensor channels.
# explicitly truth-fed validation controllers also receive plant truth.
# `solver_locked_steady_state` instead surveys ambient and bias points using static heat balance and stable optical targets.
# it does not simulate time.
# `solver_warm_start_codes` uses that survey to choose initial heater codes.
from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from mrm.core.device_inputs import helper_design_fingerprint
from mrm.control.api import (
    CompiledController,
    Controller,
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
    solver_locked_steady_state,
)
from mrm.sim.warm_start import (
    WARM_START_ALIASES,
    WARM_START_MODES,
    _solver_warm_start_codes_and_masks,
    helper_warm_start_mode_name,
    packing_reset_data_state,
    solver_warm_start_codes,
)
from mrm.params.config import Config
from mrm.params.realize import PlantParams
from mrm.scenarios.generators import Scenario

__all__ = [
    'DATA_STATE_KEYS',
    'LockedSteadyStateResult',
    'RunResult',
    'ScoreSplitWarning',
    'WARM_START_ALIASES',
    'WARM_START_MODES',
    'assembly_run_inputs',
    'helper_warm_start_mode_name',
    'packing_reset_data_state',
    'physics_run_scenario',
    'solver_locked_steady_state',
    'solver_warm_start_codes',
]


# ticks per kernel call of the compiled and open-loop paths (`physics_run_scenario(..., chunk_ticks=)`)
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
    def helper_simulated_seconds_per_wall_second(
        self: RunResult,  # self = result (mixed units) - metrics, traces and provenance of one run - type RunResult
    ) -> (
        float  # speed = speed (s/s) - simulated seconds per wall-clock second, inf when wall_s is 0 - type float scalar
    ):
        simulated_s = self.manifest_inputs.get("duration_s", 0.0)
        # divide simulated by elapsed seconds, and report inf when no wall time was measured.
        return simulated_s / self.wall_s if self.wall_s > 0 else math.inf


# a scoring split ends an automatic substep away from a controller edge.
# the extra boundary changes the valid substep sequence and can change the trajectory.
# see the scoring rules in `docs/reference/HOW-A-RUN-WORKS.md`.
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
def physics_run_scenario(
    cfg_or_params: Config | PlantParams | str | Path,  # cfg_or_params = device (1) - preset, configuration or realized bank - type Config, PlantParams, str or Path
    controller: Controller | str | None = None,  # controller = controller (1) - existing instance, registered name or open loop - type Controller, str or None
    scenario: Scenario | str | None = None,  # scenario = disturbance (1) - schedule, registered name or use the config - type Scenario, str or None
    duration_s: float = 1e-3,  # duration_s = t (s) - simulated run length - type float scalar
    batch: int = 1,  # batch = B (worlds) - number of complete banks to realize - type int scalar
    seeds: int | Mapping[str, int] | None = None,  # seeds = seeds (1) - shared or per-source base seeds - type int, mapping or None
    record: Any | None = None,  # record = records (mixed units) - trace names, sampling windows and reductions - type Any or None
    metrics: MetricsSpec | Mapping[str, Any] | None = None,  # metrics = metrics (mixed units) - scoring settings or config overrides - type MetricsSpec, mapping or None
    **options: Any,  # options = options (mixed units) - keyword run settings such as heater_code, path, chunk_ticks and score_from_s - type Any
) -> (
    RunResult  # result = result (mixed units) - metrics, optional traces, final truth and provenance of the run - type RunResult
):
    # new experiments advance on every plant tick, while the golden soak keeps its recorded multi-tick schedule.
    if options.get("substep_policy") not in (None, "fixed"):
        raise ValueError("experiments advance the optical and thermal states on every plant tick (substep_policy=fixed)")
    return _physics_run_with_step_policy("fixed", cfg_or_params, controller, scenario, duration_s, batch, seeds, record, metrics, **options)


# The golden soak reproduces its recorded multi-tick schedule. New experiments always pass "fixed".
def _physics_run_with_step_policy(
    step_policy: str,  # step_policy = policy (1) - fixed or automatic thermal step selection - type str scalar
    cfg_or_params: Config | PlantParams | str | Path,  # cfg_or_params = device (1) - preset, configuration or realized bank - type Config, PlantParams, str or Path
    controller: Controller | str | None = None,  # controller = controller (1) - existing instance, registered name or open loop - type Controller, str or None
    scenario: Scenario | str | None = None,  # scenario = disturbance (1) - schedule, registered name or use the config - type Scenario, str or None
    duration_s: float = 1e-3,  # duration_s = t (s) - simulated run length - type float scalar
    batch: int = 1,  # batch = B (worlds) - number of complete banks to realize - type int scalar
    seeds: int | Mapping[str, int] | None = None,  # seeds = seeds (1) - shared or per-source base seeds - type int, mapping or None
    record: Any | None = None,  # record = records (mixed units) - trace names, sampling windows and reductions - type Any or None
    metrics: MetricsSpec | Mapping[str, Any] | None = None,  # metrics = metrics (mixed units) - scoring settings or config overrides - type MetricsSpec, mapping or None
    **options: Any,  # options = options (mixed units) - keyword run settings such as heater_code, path, chunk_ticks and score_from_s - type Any
) -> (
    RunResult  # result = result (mixed units) - metrics, optional traces, final truth and provenance of the run - type RunResult
):

    # the retired optics_far_hold option is refused, since every ring now uses the general calculation.
    if "optics_far_hold" in options:
        raise ValueError("optics_far_hold is retired - use the general ring calculation")
    started_at = time.perf_counter()
    # 1.
    # load worlds and build the scenario, controller interface, and metric settings
    cfg, plant_params, seed_bases = assembly_run_inputs(cfg_or_params, batch=batch, seeds=seeds,
        uncertainty=options.get("uncertainty"),
                                      variation=options.get("variation"), cfg=options.get("cfg"))
    # B counts the complete banks (worlds) realized for this run.
    B = int(plant_params.batch)
    dt_s = float(plant_params.timing.dt_s)
    n_ticks = validation_duration_ticks(float(duration_s), dt_s, "duration_s")
    scenario_object = assembly_run_scenario(scenario, cfg)
    controller_object = assembly_run_controller(controller, options.get("controller_params"))
    # a MetricsSpec is used as given, while overrides build one from the config's scoring settings.
    if isinstance(metrics, MetricsSpec):
        metrics_spec = metrics
    else:
        # start from the caller's overrides, if any.
        metric_overrides = dict(metrics or {})
        # oracle_period_ticks may also arrive as a run option.
        for k in ("oracle_period_ticks",):
            # copy the option only when the caller set it.
            if k in options:
                metric_overrides[k] = options[k]
        metrics_spec = MetricsSpec.assembly_scoring_settings(cfg, **metric_overrides)
    controller_spec = ControllerSpec.assembly_from_config(cfg, n_batch=B, nominal=cfg, scenario_drives=scenario_object.helper_owned_actuators,
                                           scenario_offsets=scenario_object.helper_offset_actuators)
    # open loop has no controller latency.
    latency_ticks = int(getattr(controller_object, "latency_ticks", 0) or 0) if controller_object is not None else 0
    # only a controller can supply a per-sample fast kernel.
    fast_kernel = helper_controller_fast_kernel(controller_object) if controller_object is not None else None
    # auto runs a CompiledController in the kernel and every other controller on the Python path.
    path = options.get("path", "auto")
    compiled = isinstance(controller_object, CompiledController) and path in ("auto", "compiled")
    # a forced compiled path needs a compiled controller.
    if path == "compiled" and not isinstance(controller_object, CompiledController):
        raise TypeError("path='compiled' needs a CompiledController")
    # a fast kernel reads the compiled controller state arrays.
    if fast_kernel is not None and not isinstance(controller_object, CompiledController):
        raise TypeError("a fast_kernel needs the CompiledController state arrays (mrm.control.api)")
    # build the plant for these worlds with the controller interface, seeds, metrics and records.
    plant_factory = options.get("plant_factory", Plant)
    plant = plant_factory(plant_params, scenario_object, controller_spec, controller_latency_ticks=latency_ticks,
        noise_seed=seed_bases["noise"],
                  scenario_seed=seed_bases["scenario"], metrics=metrics_spec, record=record, record_ticks=n_ticks,
                  substep_policy=step_policy,
                  auto_max_ticks=int(options.get("auto_max_ticks", 64)), fast_kernel=fast_kernel is not None,
                  oracle=options.get("oracle", True), histogram=options.get("histogram"),
                  **{k: options[k] for k in ("sh_tol_k",) if k in options})

    # 2.
    # reset at cold, supplied, or surveyed heater codes
    settle = bool(options.get("settle", False))
    # settling requires a branch protocol, choosing branch_high by default.
    protocol = options.get("reset_protocol") or ("branch_high" if settle else None)
    heater_code = options.get("heater_code")
    no_code = supply_limited = hopped = None
    # a string heater_code names a warm-start mode instead of explicit codes.
    warm_mode = helper_warm_start_mode_name(heater_code) if isinstance(heater_code, str) else None
    # survey the warm-start codes for that mode before the reset.
    if isinstance(heater_code, str):
        heater_code, no_code, supply_limited, hopped = _solver_warm_start_codes_and_masks(plant, cfg, heater_code)
    plant.assembly_reset_trajectory(protocol=protocol, heater_code=heater_code, settle=settle)
    n_threads = options.get("n_threads")
    plant.n_threads = n_threads
    # a controller loads its factory table, then resets to the run's interface before time advances.
    if controller_object is not None:
        table = options.get("factory_table")
        # the factory table is loaded before the controller reset.
        if table is not None:
            # the table requires the controller's load_factory_cal method.
            if not hasattr(controller_object, "load_factory_cal"):
                raise TypeError(f"factory_table given but {type(controller_object).__name__} has no load_factory_cal")
            controller_object.load_factory_cal(table)
        controller_object.reset(controller_spec)

    # 3.
    # advance time, with an optional boundary where metric scoring restarts
    segments, score_tick = _helper_score_segments(plant, n_ticks, dt_s, options.get("score_from_s"),
                                                  python_path=controller_object is not None and not compiled)
    chunk_ticks = int(options.get("chunk_ticks", DEFAULT_CHUNK_TICKS))
    # a kernel block must advance at least one tick.
    if chunk_ticks < 1:
        raise ValueError(f"chunk_ticks must be >= 1, got {chunk_ticks}")
    # the Python path needs edges shared by every world, so tick jitter needs a compiled controller.
    if controller_object is not None and not compiled and controller_spec.tick_jitter_ticks > 0:
        raise NotImplementedError("the Python controller path needs edges shared by every world (no tick "
                                  "jitter); use a CompiledController")
    # compiled controllers step inside the kernel on buffers bound to the plant state.
    if controller_object is not None and compiled:
        plant.packing_bind_controller_buffers(controller_object)
    # run each scoring segment in turn on the selected controller path.
    for segment_index, segment_ticks in enumerate(segments):
        if segment_index == 1:
            # restart metric accumulators while preserving the trajectory, records, oracle lock reference, and previous controller latch.
            plant.metrics_state.packing_restart_scoring(plant.tick, np.ascontiguousarray(plant.S.ring_int[:, kernel.RI_HE_REG, :]))
        # open loop advances the plant without a controller.
        if controller_object is None:
            _physics_run_open_loop(plant, segment_ticks, n_threads, chunk=chunk_ticks)
            controller_name = None
        # compiled controllers step inside each kernel block.
        elif compiled:
            # the segment ends segment_ticks after the current tick.
            end_tick = plant.tick + segment_ticks
            # advance block by block, ending blocks on controller edges where possible.
            while plant.tick < end_tick:
                # advance from the current tick to the next block end.
                plant.physics_run_ticks(_helper_block_end_tick(plant, end_tick, chunk_ticks) - plant.tick, mode=kernel.MODE_COMPILED,
                          step_fn=controller_object.step_fn, fast_fn=fast_kernel)
                # with on_out_of_range error, a clipped command stops the run.
                if controller_spec.on_out_of_range == "error":
                    _validation_compiled_commands_in_range(plant, controller_spec)
            controller_name = controller_object.name
        else:
            # Python controllers step at shared edges, binding buffers only on the first segment.
            _physics_run_python_controller(plant, controller_object, controller_spec, segment_ticks, fast_kernel, bind=segment_index == 0)
            # name the controller, or its class when it has no name.
            controller_name = getattr(controller_object, "name", type(controller_object).__name__)

    # 4.
    # results and the manifest inputs
    wall_s = time.perf_counter() - started_at
    summary = plant.helper_summarize_metrics()
    diagnostics = plant.io_run_diagnostics()
    # the Python path counts saturation in its action validator.
    if not compiled and controller_object is not None:
        diagnostics["saturation_counts_python"] = plant.validator.helper_saturation_counts()
    # traces exist only when records were requested.
    trace = plant.io_recorded_traces() if record else None
    # record inputs, timing and warm-start choices, with None where an option was not used.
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
    # a time-compressed result carries a note that it needs the compression certificate.
    if scenario_object.time_compression != 1.0:
        manifest_inputs["compression_note"] = ("compressed result: report it only after mrm.scenarios."
                                               "validation_compression_certificate (the convergence test of a "
                                               "time-compressed scenario)")
    # with a scoring split, record where scoring restarted.
    if score_tick is not None:
        manifest_inputs["score_from_tick"] = int(score_tick)
        # derive seconds as tick*dt_s.
        manifest_inputs["score_from_s"] = float(score_tick * dt_s)
    return RunResult(metrics=summary, trace=trace, truth_final=plant.io_snapshot_physical_state(), manifest_inputs=manifest_inputs,
                     diagnostics=diagnostics, wall_s=wall_s, plant=plant)


# the kernel paths
# split run length into pre-score and scored ticks, or leave it as one segment.
# convert the split from seconds to integer ticks after reset.
# the Python path moves an edge split one tick later so it can resume correctly.
# warn when an automatic-policy split creates an extra substep boundary away from an edge.
def _helper_score_segments(
    plant: Plant,  # plant = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    n_ticks: int,  # n_ticks = n (ticks) - total run length - type int scalar
    dt: float,  # dt = dt (s) - duration of one plant tick - type float scalar
    score_from_s: float | None,  # score_from_s = t_score (s) - time after reset at which scoring restarts, or None or 0 for no split - type float or None
    *,
    python_path: bool,  # python_path = python (1) - whether a Python controller steps at shared edges - type bool scalar
) -> tuple[
    list[int],  # return[0] = segments (ticks) - tick count of each run segment - type list of int
    int | None,  # return[1] = n_before (ticks) - ticks before scoring restarts, or None without a split - type int or None
]:
    # without a split time, the whole run is one scored segment.
    if score_from_s is None or float(score_from_s) == 0.0:
        return (
            [n_ticks],
            None,
        )
    n_before = validation_duration_ticks(float(score_from_s), dt, "score_from_s")
    # the Python path moves an edge split one tick later so it can resume correctly.
    if python_path:
        period, phase0 = int(plant.P.period), int(plant.P.phase)
        # the split tick follows the pre-score ticks after reset.
        split_tick = plant.tick + n_before
        # nominal edges satisfy (k-phase)%period=0.
        if period > 0 and split_tick >= phase0 and (split_tick - phase0) % period == 0:
            n_before += 1
    # the split must leave ticks both before and after it.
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
        # warn when an automatic-policy split creates an extra substep boundary away from an edge.
        if not on_edge:
            # name the cause - per-world jitter or an off-edge split tick.
            why = ("the controller edges differ per world (tick jitter)" if int(kernel_params.jitter) else
                   f"tick {split_tick} is not a controller edge (phase {phase0} + j x {period} ticks)"
                   + (", the Python controller path moved it one tick past one" if python_path else ""))
            warnings.warn(f"score_from_s = {score_from_s} s under the auto substep policy: {why}; the scoring split "
                          "ends a substep there, so the plant trajectory differs from the unscored run's (another "
                          "valid step sequence of the policy). Put the split on a controller edge to keep it "
                          "(docs/reference/HOW-A-RUN-WORKS.md, section 1)", ScoreSplitWarning, stacklevel=3)
    # the pre-score segment is followed by the remaining scored ticks.
    return (
        [n_before, n_ticks - n_before],
        n_before,
    )


# choose the next block end at or after the requested chunk, capped by k_end.
# without jitter, round forward to a controller edge.
# an automatic substep already ends there, so chunk size leaves its sequence unchanged.
# with jitter, world edges differ and the requested block boundary can shorten a substep.
def _helper_block_end_tick(
    plant: Plant,  # plant = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    k_end: int,  # k_end = k_end (ticks) - tick at which the segment ends - type int scalar
    chunk: int,  # chunk = n_chunk (ticks) - requested ticks per kernel block - type int scalar
) -> (
    int  # end = k_block (ticks) - tick at which the next kernel block stops - type int scalar
):
    # the requested block ends chunk ticks after the current tick.
    end = plant.tick + chunk
    # a block cannot pass the segment end.
    if end >= k_end:
        return k_end
    kernel_params = plant.P
    period, phase0 = int(kernel_params.period), int(kernel_params.phase)
    # without jitter, round forward to a controller edge.
    if int(kernel_params.jitter) == 0 and period > 0:
        # before the first edge use phase0, otherwise the next phase0 + j*period by ceiling division.
        end = phase0 if end <= phase0 else phase0 + -(-(end - phase0) // period) * period
    return min(end, k_end)


# open loop — advance the plant n_ticks in kernel blocks (the sensors still release at the controller edges).
# n_threads is not used here — physics_run_scenario() has already set plant.n_threads.
def _physics_run_open_loop(
    plant: Plant,  # plant = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    n_ticks: int,  # n_ticks = n (ticks) - length of this segment - type int scalar
    n_threads: int | None = None,  # n_threads = n_thread (1) - unused kernel thread count, already set on the plant by physics_run_scenario() - type int scalar or None
    chunk: int = DEFAULT_CHUNK_TICKS,  # chunk = n_chunk (ticks) - requested ticks per kernel block - type int scalar
) -> (
    None  # return = None - advances the plant state in place - type None
):
    # the segment ends n_ticks after the current tick.
    end_tick = plant.tick + n_ticks
    # run kernel blocks until the segment end, stopping at controller edges where possible.
    while plant.tick < end_tick:
        # advance from the current tick to the next block end.
        plant.physics_run_ticks(_helper_block_end_tick(plant, end_tick, chunk) - plant.tick, mode=kernel.MODE_OPEN)


# raise for the earliest out-of-range compiled-controller command.
# the kernel clips commands and records the first violation per world.
# inspect those records after the block finishes.
# use the same ActionRangeError as the Python validator.
# outputs after the offending step are not a successful run.
def _validation_compiled_commands_in_range(
    plant: Plant,  # plant = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
) -> (
    None  # return = None - returns when no command was clipped and raises ActionRangeError otherwise - type None
):
    from mrm.control.api import ActionRangeError
    world_int = plant.S.world_int
    first_tick = world_int[:, kernel.WI_SAT_FIRST_TICK]
    # sat_first_tick is -1 in worlds without an out-of-range command.
    worlds_hit = np.flatnonzero(first_tick >= 0)
    # no world clipped a command, so the run continues.
    if worlds_hit.size == 0:
        return
    # report the world whose first violation came earliest.
    world_index = int(worlds_hit[np.argmin(first_tick[worlds_hit])])
    element, value, tick = (int(world_int[world_index, kernel.WI_SAT_FIRST_ELEM]), int(world_int[world_index,
        kernel.WI_SAT_FIRST_VAL]),
                       int(first_tick[world_index]))
    # find the action channel whose word range contains the clipped element.
    action_field = next(f for f in spec.layout.act if f.offset <= element < f.offset + f.size)
    channel = spec.channels[action_field.name]
    # per-ring channels add the unravelled element index after the world index.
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
def _physics_run_python_controller(
    plant: Plant,  # plant = plant (mixed units) - realized device parameters, mutable simulation state and controller interface - type Plant
    ctrl: Controller,  # ctrl = controller (1) - Python or compiled controller stepped at shared edges - type Controller
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    n_ticks: int,  # n_ticks = n (ticks) - length of this segment - type int scalar
    fast: Callable | None,  # fast = fast (mixed units) - the controller's per-sample fast kernel, or None - type callable or None
    bind: bool = True,  # bind = bind (1) - bind compiled state to the kernel arrays, False after a scoring split - type bool scalar
) -> (
    None  # return = None - advances the plant and steps the controller in place - type None
):
    # the segment ends n_ticks after the current tick.
    end_tick = plant.tick + n_ticks
    resume = False
    truth_fed = bool(getattr(ctrl, "truth_fed", False))
    # compiled controllers expose their held command vector as act.
    held = getattr(ctrl, "act", None) if isinstance(ctrl, CompiledController) else None
    # bind compiled state unless continuing an already bound controller.
    if isinstance(ctrl, CompiledController) and bind:
        plant.packing_bind_controller_buffers(ctrl)
    action_width = plant.maps.act_size
    # run until the kernel pauses at a controller edge or the segment ends.
    while plant.tick < end_tick:
        # request the remaining ticks; the Python path can stop early at a controller edge.
        plant.physics_run_ticks(end_tick - plant.tick, mode=kernel.MODE_PYTHON, resume=resume,
                  step_fn=None, fast_fn=fast)
        resume = False
        # the segment finished, so no edge is pending.
        if plant.tick >= end_tick:
            break
        # pending_edge holds the edge tick at which the kernel stopped for the Python controller.
        if int(plant.S.world_int[0, kernel.WI_PENDING_EDGE]) != plant.tick:
            continue
        active_ring = int(plant.S.obs[0, OBS_ACTIVE_RING])          # edges are shared by every world on this path
        # round-robin edges keep the held command so inactive rings retain it.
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
        # round-robin edges mark only the active ring as served.
        if active_ring >= 0:
            active = np.zeros(spec.n_rings, dtype=bool)
            active[active_ring] = True
        observation = Observation(plant.tick, plant.dt, sensors, is_new, active)
        # explicitly truth-fed validation controllers also receive plant truth.
        actions = ctrl.step(observation, truth=plant.io_snapshot_physical_state()) if truth_fed else ctrl.step(observation)
        if active_ring >= 0:
            # validate only the active ring's per-ring commands, matching kernel enforcement.
            actions = helper_merge_round_robin(spec, actions, held_edge, active_ring)
        checked = plant.validator.validation_actions(actions)
        spec.layout.packing_actions(checked, plant.S.act[:, :action_width])
        # the held command is the clipped one, as in the kernel.
        if held is not None and held is not plant.S.act:
            held[...] = plant.S.act[:, :action_width]
        resume = True
