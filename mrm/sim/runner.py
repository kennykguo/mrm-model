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
from typing import Any, Mapping

import numpy as np

from mrm.control.api import (CompiledController, ControllerSpec, Observation, controller_fast_kernel,
                             merge_round_robin)
from mrm.core.channels import OBS_ACTIVE_RING
from mrm.core.timing import validation_duration_ticks
from mrm.plant.plant import Plant, Truth
from mrm.sim import kernel
from mrm.sim.metrics import MetricsSpec

__all__ = ["run", "RunResult", "solve_locked_steady_state", "LockedSteadyStateResult", "load_inputs",
           "warm_start_codes", "WARM_START_MODES", "WARM_START_ALIASES", "warm_start_mode", "DATA_STATE_KEYS",
           "reset_data_state", "ScoreSplitWarning"]

# constants
# `run(..., heater_code=<mode>)` / `warm_start_codes` modes
WARM_START_MODES = ("locked_steady_state", "locked_steady_state_reachable")
# old mode names (before 2026-10-21), still accepted - {old: new}
WARM_START_ALIASES = {"quasi_static": "locked_steady_state",
                      "quasi_static_reachable": "locked_steady_state_reachable"}

# ticks per kernel call of the compiled and open-loop paths (`run(..., chunk_ticks=)`)
DEFAULT_CHUNK_TICKS = 100_000

# the data-path signals of solve_locked_steady_state's `data_state` (the scenario signals data.<key>)
DATA_STATE_KEYS = ("driver_enable", "swing_scale", "transition_density", "ones_density")

# outputs of mrm.plant.phase.physics_evaluate_ring_optical_inputs, each (N, L) - ring n at line l, for the NRZ levels 0 and 1.
# phi0 / phi1 - round-trip phase (rad) - a0 / a1 - round-trip amplitude transmission - e0 / e1 (eta) - the fraction of the ring loss that is absorbed (heat) - k2t / k2d - through and drop power coupling K^2 at the line - trt - round-trip group delay of level 0 (s).
_OPTICS_OUT_KEYS = ("phi0", "phi1", "a0", "a1", "e0", "e1", "k2t", "k2d", "trt")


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
    def sim_s_per_wall_s(self) -> float:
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
def run(cfg_or_params, controller=None, scenario=None, duration_s: float = 1e-3, batch: int = 1, seeds=None,
        record=None, metrics=None, **options) -> RunResult:
    if options.get("substep_policy") not in (None, "fixed"):
        raise ValueError("experiments advance the optical and thermal states on every plant tick (substep_policy=fixed)")
    return _run_with_timing("fixed", cfg_or_params, controller, scenario, duration_s, batch, seeds, record, metrics, **options)


# The golden soak reproduces its recorded multi-tick schedule. New experiments always pass "fixed".
def _run_with_timing(step_policy, cfg_or_params, controller=None, scenario=None, duration_s: float = 1e-3, batch: int = 1, seeds=None,
        record=None, metrics=None, **options) -> RunResult:

    if "optics_far_hold" in options:
        raise ValueError("optics_far_hold is retired - use the general ring calculation")
    started_at = time.perf_counter()
    # 1.
    # load worlds and build the scenario, controller interface, and metric settings
    cfg, plant_params, seed_bases = load_inputs(cfg_or_params, batch=batch, seeds=seeds,
        uncertainty=options.get("uncertainty"),
                                      variation=options.get("variation"), cfg=options.get("cfg"))
    B = int(plant_params.batch)
    dt_s = float(plant_params.timing.dt_s)
    n_ticks = validation_duration_ticks(float(duration_s), dt_s, "duration_s")
    scenario_object = _make_scenario(scenario, cfg)
    controller_object = _make_controller(controller, options.get("controller_params"))
    if isinstance(metrics, MetricsSpec):
        metrics_spec = metrics
    else:
        metric_overrides = dict(metrics or {})
        for k in ("oracle_period_ticks",):
            if k in options:
                metric_overrides[k] = options[k]
        metrics_spec = MetricsSpec.from_config(cfg, **metric_overrides)
    controller_spec = ControllerSpec.from_config(cfg, n_batch=B, nominal=cfg, scenario_drives=scenario_object.drives,
                                           scenario_offsets=scenario_object.offsets)
    latency_ticks = int(getattr(controller_object, "latency_ticks", 0) or 0) if controller_object is not None else 0
    fast_kernel = controller_fast_kernel(controller_object) if controller_object is not None else None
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
            plant.metrics_state.restart(plant.tick, np.ascontiguousarray(plant.S.ring_int[:, kernel.RI_HE_REG, :]))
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
        diagnostics["saturation_counts_python"] = plant.validator.saturation_counts()
    trace = plant.io_recorded_traces() if record else None
    manifest_inputs = {
        "config_fingerprint": cfg.fingerprint() if hasattr(cfg, "fingerprint") else None,
        "config_hash": getattr(plant_params, "config_hash", None), "seeds": seed_bases, "batch": B,
            "n_rings": int(plant_params.n_rings),
        "n_lines": int(plant_params.n_lines), "dt_s": dt_s, "n_ticks": int(n_ticks), "duration_s": n_ticks * dt_s,
        "substep_policy": plant.substep_policy, "scenario": scenario_object.name,
        "scenario_fingerprint": scenario_object.fingerprint(),
            "time_compression": float(scenario_object.time_compression),
        "aggressor_calibration": plant.aggressor_calibration, "controller": controller_name,
        "controller_path": None if controller_object is None else ("compiled" if compiled else "python"),
        "controller_latency_ticks": latency_ticks, "spec_fingerprint": controller_spec.fingerprint(),
        "metrics_settings": summary.get("settings"), "world": getattr(plant_params, "world", None),
        "world_choices": getattr(plant_params, "world_choices", None),
        "records": [r.key for r in plant.records_state.specs], "diagnostics": diagnostics, "chunk_ticks": chunk_ticks,
        "warm_start": {"heater_code": None if heater_code is None else np.asarray(heater_code).tolist(),
                       "reset_protocol": protocol, "settle": plant.settle_info,
                       "factory_table": options.get("factory_table") is not None,
                       "no_code": None if no_code is None else no_code.tolist(),
                       "supply_limited": None if supply_limited is None else supply_limited.tolist(),
                       "mode": warm_mode,
                       "order_hopped": None if hopped is None else hopped.tolist()}}
    if scenario_object.time_compression != 1.0:
        manifest_inputs["compression_note"] = ("compressed result: report it only after mrm.scenarios."
                                               "require_compression_validated (the convergence test of a "
                                               "time-compressed scenario)")
    if score_tick is not None:
        manifest_inputs["score_from_tick"] = int(score_tick)
        manifest_inputs["score_from_s"] = float(score_tick * dt_s)
    return RunResult(metrics=summary, trace=trace, truth_final=plant.io_snapshot_physical_state(), manifest_inputs=manifest_inputs,
                     diagnostics=diagnostics, wall_s=wall_s, plant=plant)


# return the config, realized plant parameters, and four base random seeds.
# use supplied PlantParams directly when their unsampled config is also supplied.
# otherwise realize `batch` worlds from the config.
# uncertainty and variation use experiment settings unless overridden.
def load_inputs(cfg_or_params, *, batch: int = 1, seeds=None, uncertainty: str | None = None,
                variation: str | None = None, cfg=None):
    from mrm import params
    seed_bases = _seeds(seeds)
    if hasattr(cfg_or_params, "timing") and hasattr(cfg_or_params, "thermal"):
        if cfg is None:
            raise ValueError("pass cfg= with a PlantParams (the ControllerSpec is built from the unsampled config)")
        return cfg, cfg_or_params, seed_bases
    config = params.load(cfg_or_params) if isinstance(cfg_or_params, str) else cfg_or_params

    def setting(key, default):
        try:
            value = config.get(key, None)
        except Exception:                                      # noqa: BLE001
            value = None
        return default if value is None else value
    uncertainty_mode = uncertainty or setting("experiment.uncertainty", "sample")
    variation_mode = variation or setting("experiment.variation", "sample")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        plant_params = params.realize(config, int(batch),
                            seeds={"device": seed_bases["device"], "uncertainty": seed_bases["uncertainty"]},
                            uncertainty=uncertainty_mode, variation=variation_mode)
    return config, plant_params, seed_bases


# the four base seeds {device, uncertainty, noise, scenario} from None (all 0), an int (all equal) or a mapping (the keys it gives. the others 0).
def _seeds(seeds) -> dict:
    out = {"device": 0, "uncertainty": 0, "noise": 0, "scenario": 0}
    if seeds is None:
        return out
    if isinstance(seeds, (int, np.integer)):
        return {k: int(seeds) for k in out}
    out.update({k: int(v) for k, v in dict(seeds).items()})
    return out


# the controller object — None and objects are returned as they are.
# a name is made by the registry.
def _make_controller(controller, controller_params):
    if controller is None or not isinstance(controller, str):
        return controller
    from mrm.control import registry
    return registry.create(controller, dict(controller_params or {}))     # create(name, params - Mapping)


# the Scenario object — from the config's scenario section (None), from the registry (a name), or as given.
def _make_scenario(scenario, cfg):
    from mrm.scenarios import registry as scenario_registry
    from mrm.scenarios.generators import Scenario
    if scenario is None:
        return scenario_registry.from_config(cfg)
    if isinstance(scenario, str):
        return scenario_registry.create(scenario)
    if not isinstance(scenario, Scenario):
        raise TypeError(f"scenario must be None, a name or a Scenario, got {type(scenario).__name__}")
    return scenario


# warm start
# the warm-start mode name of `mode` (an old alias of `WARM_START_ALIASES` becomes its new name).
def warm_start_mode(mode: str) -> str:
    return WARM_START_ALIASES.get(mode, mode)


# return integer heater codes shaped `(B, N)` from the static lock survey.
# `locked_steady_state` finds the best stable relOMA point on each assigned line at the world's reset ambient and mean bias.
# `locked_steady_state_reachable` also moves a ring to the next bluer order when its original lock would need negative heater power.
# repeat when added crosstalk forces another ring to hop.
# legacy quasi_static aliases map to these modes.
# use the reset data state, including missing traffic heat.
# omit aggressor power, scenario laser offsets, and transient filtering by unlocked rings.
# the survey assumes a locked bank.
# `settle=True` in run initializes the thermal state.
# warn when a ring lacks a finite code and replace it with code_min.
# warn when bank power exceeds the supply but retain those codes for the plant's droop law.
# a supply-limited bank cannot hold all requested locks.
# `return_no_code` also returns the boolean mask for rings without a code.
# the run manifest records this mask, supply limits, and order hops.
def warm_start_codes(plant: Plant, cfg, *, mode: str = "locked_steady_state", return_no_code: bool = False
                     ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    codes, no_code, _, _ = _warm_start_codes(plant, cfg, mode, stacklevel=3)
    return (codes, no_code) if return_no_code else codes


# return reset-tick data signals as `(B, N)` arrays for the static survey.
# read driver enable, swing scale, transition density, and ones density from the scenario values already evaluated during reset.
def reset_data_state(plant: Plant) -> dict:
    layout = plant.scen_arrays.layout
    reset_values = plant.S.sc_v0
    out = {}
    for k in DATA_STATE_KEYS:
        offset, width = layout[f"data.{k}"]
        out[k] = np.array(reset_values[:, offset:offset + width], float)
    return out


# return warm-start codes and masks for missing codes, supply limits, and order hops.
# survey distinct reset ambients and biases once, then select each world's point.
# codes, missing-code masks, and hop masks have shape `(B, N)`.
# supply-limit masks have shape `(B,)`.
# substitute code_min for a missing code.
def _warm_start_codes(plant: Plant, cfg, mode: str, stacklevel: int = 2
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mode = warm_start_mode(mode)
    if mode not in WARM_START_MODES:
        raise ValueError(f"heater_code mode must be one of {WARM_START_MODES}, got {mode!r}")
    plant_params = plant.pp
    B = int(plant_params.batch)
    t_base_c = plant.S.world_float[:, kernel.WF_T_BASE0] - 273.15
    bias_v = plant.S.ring_float[:, kernel.RF_BI_VT, :].mean(axis=1)
    # one survey on the grid of the distinct ambients x the distinct biases of the worlds - world b reads the grid point of its own ambient and bias
    ambients_c, ambient_indices = np.unique(np.round(t_base_c, 6), return_inverse=True)
    biases_v, bias_indices = np.unique(np.round(bias_v, 6), return_inverse=True)
    survey = solve_locked_steady_state(plant_params, cfg=cfg, ambient_c=ambients_c, bias_v=biases_v,
                                       order="reachable" if mode == "locked_steady_state_reachable" else "heater_up",
                                       data_state=reset_data_state(plant))
    codes = np.stack([survey.heater_code[ambient_indices[b], bias_indices[b], b] for b in range(B)])
    supply_limited = np.array([bool(survey.supply_limited[ambient_indices[b], bias_indices[b], b]) for b in range(B)])
    hopped = np.stack([survey.order_hopped[ambient_indices[b], bias_indices[b], b] for b in range(B)])
    if np.any(supply_limited):
        droop = [round(float(survey.supply_scale[ambient_indices[b], bias_indices[b], b]), 4)
                 for b in np.nonzero(supply_limited)[0]]
        warnings.warn(f"warm_start_codes: {int(supply_limited.sum())} of {B} worlds (worlds "
                      f"{np.nonzero(supply_limited)[0].tolist()}, droop factors {droop}) exceed the array heater "
                      f"supply limit at their lock codes: the plant droops every heater, so those rings cannot hold "
                      f"their locks", stacklevel=stacklevel)
    no_code = ~np.isfinite(codes)
    if np.any(no_code):
        warnings.warn(f"warm_start_codes: {int(no_code.sum())} of {no_code.size} rings have no locked-steady-state "
                      f"lock code (worlds {sorted(set(np.nonzero(no_code)[0].tolist()))}); they start at code_min",
                      stacklevel=stacklevel)
        codes = np.where(no_code, float(plant.heater_params.code_lo), codes)
    return np.rint(codes).astype(np.int64), no_code, supply_limited, hopped


# the kernel paths
# split run length into pre-score and scored ticks, or leave it as one segment.
# convert the split from seconds to integer ticks after reset.
# the Python path moves an edge split one tick later so it can resume correctly.
# warn when an automatic-policy split creates an extra substep boundary away from an edge.
def _score_segments(plant: Plant, n_ticks: int, dt: float, score_from_s, *, python_path: bool
                    ) -> tuple[list[int], int | None]:
    if score_from_s is None or float(score_from_s) == 0.0:
        return [n_ticks], None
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
    return [n_before, n_ticks - n_before], n_before


# choose the next block end at or after the requested chunk, capped by k_end.
# without jitter, round forward to a controller edge.
# an automatic substep already ends there, so chunk size leaves its sequence unchanged.
# with jitter, world edges differ and the requested block boundary can shorten a substep.
def _block_end(plant: Plant, k_end: int, chunk: int) -> int:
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
def _run_open(plant: Plant, n_ticks: int, n_threads=None, chunk: int = DEFAULT_CHUNK_TICKS) -> None:
    end_tick = plant.tick + n_ticks
    while plant.tick < end_tick:
        plant.physics_run_ticks(_block_end(plant, end_tick, chunk) - plant.tick, mode=kernel.MODE_OPEN)


# raise for the earliest out-of-range compiled-controller command.
# the kernel clips commands and records the first violation per world.
# inspect those records after the block finishes.
# use the same ActionRangeError as the Python validator.
# outputs after the offending step are not a successful run.
def _raise_if_clipped(plant: Plant, spec) -> None:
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
def _run_python(plant: Plant, ctrl, spec, n_ticks: int, fast, bind: bool = True) -> None:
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
            actions = merge_round_robin(spec, actions, held_edge, active_ring)
        checked = plant.validator.validate(actions)
        spec.layout.pack_act(checked, plant.S.act[:, :action_width])
        if held is not None and held is not plant.S.act:
            held[...] = plant.S.act[:, :action_width]
        resume = True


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
# other loading options follow `load_inputs`.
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
def solve_locked_steady_state(cfg_or_params, *, ambient_c=None, bias_v=None, batch: int = 1, seeds=None,
                              p_in_w=None, n_scan: int = 301, iterations: int = 4, cfg=None, uncertainty=None,
                              variation=None, order: str = "heater_up",
                              data_state: Mapping[str, Any] | None = None) -> LockedSteadyStateResult:
    from mrm.plant import electrical
    from mrm.plant import optics
    from mrm.plant import phase
    from mrm.plant import thermal
    from mrm.units import C0
    _, plant_params, _ = load_inputs(cfg_or_params, batch=batch, seeds=seeds, uncertainty=uncertainty,
                           variation=variation, cfg=cfg)
    B, N, L = int(plant_params.batch), int(plant_params.n_rings), int(plant_params.n_lines)
    ambient_grid_c = (np.linspace(0.0, 105.0, 22) if ambient_c is None
                      else np.atleast_1d(np.asarray(ambient_c, float)))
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
    p_chip_w = (np.asarray(plant_params.laser.power_w, float) * np.asarray(plant_params.laser.input_transmission,
        float).reshape(-1, 1)
                if p_in_w is None else np.broadcast_to(np.asarray(p_in_w, float), (B, L)).copy())
    bus_t2 = phase.physics_bus_segment_power_transmission(plant_params)              # (B, N) bus segment before each ring
    swing_pp_v = np.nan_to_num(np.asarray(plant_params.datapath.swing_pp_v, float)) * np.ones((B, N))
    level_convention = np.asarray(plant_params.datapath.level_convention).reshape(-1)
    fwhm_hz = np.asarray(plant_params.optics.fwhm_hz, float)
    transition_density_cfg = np.array([float(np.nan_to_num(plant_params.datapath.transition_density[b, 0], nan=0.5))
                                       for b in range(B)])
    data_arrays = _data_state_arrays(data_state, B, N, transition_density_cfg)

    # outputs
    grid_shape = (A, V, B, N)
    # out keys - det -> detuning_target_m, rel / relu -> reloma (stable / unrestricted, linear), t_ring -> t_ring_k, p_abs -> p_abs_w, p_h -> p_heater_w, code -> heater_code
    out = {k: np.full(grid_shape, np.nan) for k in ("det", "rel", "relu", "t_ring", "p_abs", "p_h", "code")}
    code_ok = np.zeros(grid_shape, bool)
    fsr_hop = np.zeros(grid_shape, bool)
    supply_scale = np.ones((A, V, B))
    hopped_all = np.zeros(grid_shape, bool)
    if order not in ("heater_up", "reachable"):
        raise ValueError(f"solve_locked_steady_state order must be 'heater_up' or 'reachable', got {order!r}")
    reachable = order == "reachable"
    supply_power_max_w = np.broadcast_to(np.asarray(heater_params.supply_power_max_w, float).reshape(-1), (B,))
    supply_current_max_a = np.broadcast_to(np.asarray(heater_params.supply_current_max_a, float).reshape(-1), (B,))
    wrong_line = np.zeros(grid_shape, np.int64)
    scan_fwhm = np.linspace(-1.5, 1.5, int(n_scan))          # scan positions about the resonance, in FWHM
    # per world - rp (N, N_RP) ring parameters (columns phase.RP_*), and the junction table row - the bias grid (V) and the dneff, alpha_fca, capacitance and r_series columns
    phase_rows = []
    for b in range(B):
        i_row = phase_params.helper_junction_table_row(b)
        phase_rows.append((phase_params.ring[b], phase_params.grid, phase_params.dneff[i_row],
                           phase_params.alpha_fca[i_row], phase_params.capacitance[i_row],
                           phase_params.r_series[i_row]))
    driver_src = np.asarray(thermal_system.driver_src)          # (N,) thermal source of each ring's driver (-1 - none)
    junction_src = np.asarray(thermal_system.junction_src)      # (N,) thermal source of each ring's junction (-1 - none)
    # use the same settled field calculation as the plant
    ring_fn = optics.physics_evaluate_exact_ring_response
    backscatter_rb = np.asarray(plant_params.optics.backscatter_rb)

    # backscatter coefficients of ring n in world b, or None when they are all zero.
    def rb_of(b, n):
        rb = backscatter_rb[b if backscatter_rb.shape[0] > 1 else 0, n]
        return rb if np.any(rb != 0) else None

    # the survey - every ambient, bias and world
    for ia, t_amb_c in enumerate(ambient_grid_c):
        t_amb_k = t_amb_c + 273.15
        for iv, v_bias in enumerate(bias_grid_v):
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
                for n in range(N):
                    l = int(ring_to_line[n])
                    phi_mean = 0.5 * (optics_outputs["phi0"][n, l] + optics_outputs["phi1"][n, l])
                    m_up[n] = math.ceil(phi_mean / (2 * math.pi))
                    # exact order-m_up resonance of the cold ring (mean of the two level shifts)
                    lam_cold_m[n] = line_wavelengths_m[b, l] + kernel.resonance_detuning(rp[n],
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
                for attempt in range(N + 1 if reachable else 1):
                    if attempt >= 1:
                        if not np.any(negative):
                            break
                        hopped |= negative
                        m_up[negative] += 1
                        for n in np.nonzero(negative)[0]:
                            l = int(ring_to_line[n])
                            lam_cold_m[n] = line_wavelengths_m[b, l] + kernel.resonance_detuning(
                                rp[n], line_wavelengths_m[b, l], 0.5 * (shift_cold[n, 0] + shift_cold[n, 1]),
                                    float(m_up[n]))
                        t_ring_k = np.full(N, t_amb_k)
                        t_heater_k = np.full(N, t_amb_k)
                    det_m = np.zeros(N)                      # lock detuning of each ring (mean resonance - line), m
                    reloma = np.zeros(N)                     # oracle relOMA over the stable points (linear)
                    reloma_unrestricted = np.zeros(N)                 # ... over every point
                    p_abs_w = np.zeros(N)
                    phi_opt = np.zeros(N)                    # mean phase of each ring's optimum (this iteration)
                    phi_lock = np.zeros(N)                   # ... of the last iteration (the target of det_m)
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
                        # d phi / d lambda_res at the shifted coordinate x = lambda_line - shift (mrm.sim.kernel dphi_dlamres) - 2 pi c t_rt / x^2, rad/m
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
                            phi_scan = 2 * math.pi * m + dphi_dlam[n, l] * scan_fwhm * fwhm_m
                            scan0 = ring_fn(phi_scan - 0.5 * dphi, optics_outputs["k2t"][n, l],
                                optics_outputs["k2d"][n, l],
                                            optics_outputs["a0"][n, l], optics_outputs["trt"][n, l], rb=rb_of(b, n))
                            scan1 = ring_fn(phi_scan + 0.5 * dphi, optics_outputs["k2t"][n, l],
                                optics_outputs["k2d"][n, l],
                                            optics_outputs["a1"][n, l], optics_outputs["trt"][n, l], rb=rb_of(b, n))
                            reloma_scan = np.abs(scan1.physics_through_port_power - scan0.physics_through_port_power)
                            # dP_abs / dlambda (W/m) and the thermo-optic slope s(T) = s0 (1 + beta (T - T0)) (m/K)
                            dpabs_dlam = p_bus_w[l] * 0.5 * (optics_outputs["e0"][n, l] * scan0.dloss_dphi
                                                             + optics_outputs["e1"][n,
                                                                 l] * scan1.dloss_dphi) * dphi_dlam[n, l]
                            dlam_dt = rp[n, phase.RING_PARAMETER_COLUMN_THERMAL_TUNING_SLOPE] * (1 + rp[n, phase.RING_PARAMETER_COLUMN_RELATIVE_THERMAL_TUNING_CURVATURE]
                                                            * (t_ring_k[n] - rp[n, phase.RING_PARAMETER_COLUMN_TUNING_EXPANSION_TEMPERATURE]))
                            stable = z_self[b, n] * dlam_dt * dpabs_dlam < 1.0
                            i_best_any = int(np.argmax(reloma_scan))
                            i_best = int(np.argmax(np.where(stable, reloma_scan, -1.0)))
                            reloma_unrestricted[n] = reloma_scan[i_best_any]
                            reloma[n] = reloma_scan[i_best] if stable[i_best] else 0.0
                            # refine the optimum by the parabola through it and its stable neighbours (the grid step is 0.01 FWHM, ~3 pm), and evaluate the ring there
                            x_best = scan_fwhm[i_best]
                            if (0 < i_best < scan_fwhm.size - 1 and stable[i_best - 1] and stable[i_best]
                                    and stable[i_best + 1]):
                                curvature = reloma_scan[i_best - 1] - 2.0 * reloma_scan[i_best] + reloma_scan[i_best + 1]
                                if curvature < 0.0:
                                    x_best = x_best + min(max(0.5 * (reloma_scan[i_best - 1] - reloma_scan[i_best + 1])
                                                              / curvature, -0.5), 0.5) * (scan_fwhm[1] - scan_fwhm[0])
                            phi_best = 2 * math.pi * m + dphi_dlam[n, l] * x_best * fwhm_m
                            phi_opt[n] = phi_best
                            best0 = ring_fn(np.array([phi_best - 0.5 * dphi]), optics_outputs["k2t"][n, l],
                                optics_outputs["k2d"][n, l],
                                            optics_outputs["a0"][n, l], optics_outputs["trt"][n, l], rb=rb_of(b, n))
                            best1 = ring_fn(np.array([phi_best + 0.5 * dphi]), optics_outputs["k2t"][n, l],
                                optics_outputs["k2d"][n, l],
                                            optics_outputs["a1"][n, l], optics_outputs["trt"][n, l], rb=rb_of(b, n))
                            # the optimum's exact detuning (order-m resonance minus line, mrm.sim.kernel cold_coordinate) - x_m - x(phase / 2 pi)
                            x_m = kernel.cold_coordinate(rp[n], line_wavelengths_m[b, l] - 0.5 * (shift[n,
                                0] + shift[n, 1]),
                                                         float(m))
                            det_m[n] = x_m - kernel.cold_coordinate(rp[n], x_m, phi_best / (2 * math.pi))
                            p_abs_w[n] = p_bus_w[l] * 0.5 * (optics_outputs["e0"][n, l] * float(best0.p_loss[0])
                                                             + optics_outputs["e1"][n, l] * float(best1.p_loss[0]))
                            # step 2 - find the temperature that puts mean resonance at det_m.
                            # d_now is the current mean detuning of the phase model's order-m resonance.
                            # invert the thermal tuning law locally using the slope at the current temperature.
                            d_now = kernel.resonance_detuning(rp[n], line_wavelengths_m[b, l], 0.5 * (shift[n,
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
                        for n in range(N):
                            if junction_src.size > n and junction_src[n] >= 0:
                                src_w[junction_src[n]] = p_junction_w[n]
                            if driver_src.size > n and driver_src[n] >= 0:
                                src_w[driver_src[n]] = p_driver_w[n]
                        gain_b = dc_gain[b if dc_gain.shape[0] > 1 else 0]
                        dt_heater_k = t_target_k - t_amb_k - gain_b[ring_obs] @ src_w     # rise the heaters must add
                        z_heater = gain_b[np.ix_(ring_obs, thermal_system.heater_src)]       # heater -> ring, K/W
                        p_heater_w = np.linalg.solve(z_heater, dt_heater_k)
                        src_w[thermal_system.heater_src] = p_heater_w
                        t_obs_k = t_amb_k + gain_b @ src_w
                        t_ring_k = t_obs_k[ring_obs]
                        t_heater_k = t_obs_k[heater_obs]
                        phi_lock[:] = phi_opt
                    if data_arrays["differs"][b]:
                        # the bank in the data state of the start (data_state) - the same target detuning (the traffic-on operating point, mean phase phi_lock), the heat balance of that state
                        p_abs_w, p_heater_w, t_ring_k, t_heater_k = _hold_in_data_state(
                            data_arrays, b, N, L, v_bias, swing_pp_v[b], int(level_convention[b]), rp, v_grid,
                            dneff_tab, alpha_tab, cap_tab, rs_tab, line_wavelengths_m[b], t_amb_k, t_ring_k,
                                t_heater_k, det_m,
                            phi_lock, m_up, bus_order, ring_to_line, bus_t2[b], p_chip_w[b], ring_fn,
                            lambda n_, b_=b: rb_of(b_, n_), thermal_system, dc_gain[b if dc_gain.shape[0] > 1 else 0],
                            ring_obs, heater_obs, junction_src, driver_src, plant_params, max(1, int(iterations)))
                    negative = p_heater_w < 0
                    if attempt == 0:
                        needs_hop = negative
                # after the iterations - the heater codes of the lock powers (a negative power has no code)
                code = np.full(N, np.nan)
                ok = np.zeros(N, bool)
                for n in range(N):
                    if p_heater_w[n] < 0:
                        continue
                    c = _code_for_power(heater_params, b, n, p_heater_w[n], t_heater_k[n])
                    if np.isfinite(c) and heater_params.code_lo <= c <= heater_params.code_hi:
                        code[n] = c
                        ok[n] = True
                # the shared supply scales every heater when total requested power or current exceeds its limit.
                # these codes then cannot hold the bank at its targets.
                total_power_w = total_current_a = 0.0
                for n in range(N):
                    if ok[n]:
                        ring_power_w, _, ring_current_a = _heater_drive(heater_params, b, n, code[n], t_heater_k[n])
                        total_power_w += ring_power_w
                        total_current_a += ring_current_a
                droop = 1.0
                if total_power_w > supply_power_max_w[b] and total_power_w > 0.0:
                    droop = min(droop, math.sqrt(supply_power_max_w[b] / total_power_w))
                if total_current_a > supply_current_max_a[b] and total_current_a > 0.0:
                    droop = min(droop, supply_current_max_a[b] / total_current_a)
                supply_scale[ia, iv, b] = droop
                if droop < 1.0:
                    ok[:] = False
                # count foreign laser lines crossed during a heater-up sweep to this target.
                # each crossing is a possible capture on the wrong line.
                for n in range(N):
                    l = int(ring_to_line[n])
                    lam_res_lock = line_wavelengths_m[b, l] + det_m[n]
                    fsr_m = rp[n, phase.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH] ** 2 / (rp[n, phase.RING_PARAMETER_COLUMN_GROUP_INDEX] * rp[n, phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH])
                    span = lam_res_lock - lam_cold_m[n]
                    crossings = 0
                    for foreign_line in range(L):
                        if foreign_line == l:
                            continue
                        # every order of the ring - offset of line ll from the cold resonance modulo one FSR
                        offset_m = (line_wavelengths_m[b, foreign_line] - lam_cold_m[n]) % fsr_m
                        while offset_m <= span:
                            if offset_m > 0:
                                crossings += 1
                            offset_m += fsr_m
                    wrong_line[ia, iv, b, n] = crossings
                out["det"][ia, iv, b] = det_m
                out["rel"][ia, iv, b] = reloma
                out["relu"][ia, iv, b] = reloma_unrestricted
                out["t_ring"][ia, iv, b] = t_ring_k
                out["p_abs"][ia, iv, b] = p_abs_w
                out["p_h"][ia, iv, b] = p_heater_w
                out["code"][ia, iv, b] = code
                code_ok[ia, iv, b] = ok
                fsr_hop[ia, iv, b] = needs_hop
                hopped_all[ia, iv, b] = hopped

    # summaries
    with np.errstate(divide="ignore"):
        rel_db = 10 * np.log10(out["rel"])
        relu_db = 10 * np.log10(out["relu"])
    coverage = code_ok.all(axis=3).mean(axis=(0, 1))                      # (B,)
    bank_db = 10 * np.log10(np.nanmean(out["rel"], axis=3))            # (A, V, B)
    reloma_variation_db = np.nanmax(bank_db, axis=0) - np.nanmin(bank_db, axis=0)     # (V, B)
    data_note = "data averaged with ones density 0.5 and transition density of the config"
    worlds_in_data_state = np.flatnonzero(data_arrays["differs"]).tolist()
    if worlds_in_data_state:
        # these worlds hold the traffic-on target in the given data_state (_hold_in_data_state)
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
                                   order_hopped=hopped_all)


# broadcast data-state inputs to `(B, N)` and compare them with traffic on.
# enable values at least 0.5 turn the driver on.
# clip ones density to zero through one, matching the kernel.
# `differs` marks worlds needing a second heat solve.
def _data_state_arrays(data_state, B: int, N: int, transition_density_cfg: np.ndarray) -> dict:
    given = dict(data_state or {})
    bad = sorted(set(given) - set(DATA_STATE_KEYS))
    if bad:
        raise ValueError(f"solve_locked_steady_state data_state keys must be among {DATA_STATE_KEYS}, got {bad}")
    ones = np.ones((B, N))
    default = {"driver_enable": ones, "swing_scale": ones, "transition_density": transition_density_cfg[:, None] * ones,
               "ones_density": 0.5 * ones}
    out = {}
    for k in DATA_STATE_KEYS:
        out[k] = np.broadcast_to(np.asarray(given.get(k, default[k]), float), (B, N)).copy()
    out["driver_enable"] = (out["driver_enable"] >= 0.5).astype(float)
    out["ones_density"] = np.clip(out["ones_density"], 0.0, 1.0)
    out["differs"] = np.zeros(B, bool)
    for k in DATA_STATE_KEYS:
        out["differs"] |= np.any(out[k] != default[k], axis=1)
    return out


# solve a bank's heat balance in its data state at the traffic-on target detuning.
# apply scaled junction swing and weight optics by ones density.
# compute that state's junction and driver heat.
# retain the single-pass bus and DC thermal map.
# iterate from the supplied temperatures.
# return absorbed power, heater power, ring temperature, and heater temperature, each with N values.
def _hold_in_data_state(data_arrays, b, N, L, v_bias, swing_b, level_b, rp, v_grid, dneff_tab, alpha_tab, cap_tab,
                        rs_tab, lam_b, t_amb_k, t_ring_k, t_heater_k, det_m, phi_lock, m_up, bus_order, ring_to_line,
                        bus_t2_b, p_chip_b, ring_fn, rb_fn, thermal_sys, gain_b, ring_obs, heater_obs, junction_src,
                        driver_src, pp, iterations):
    from mrm.plant import electrical
    from mrm.plant import phase
    driver_enable = data_arrays["driver_enable"][b]
    transition_density = data_arrays["transition_density"][b]
    ones_density = data_arrays["ones_density"][b]
    v_lo, v_hi, nrz_flags = np.zeros(N), np.zeros(N), np.zeros(N, np.int8)
    electrical.physics_binary_voltage_levels_row(np.full(N, v_bias), swing_b * data_arrays["swing_scale"][b], level_b,
                              electrical.JUNCTION_GRID_V_MIN, electrical.JUNCTION_GRID_V_MAX, v_lo, v_hi, nrz_flags)
    t_ring_k = np.array(t_ring_k, float)
    t_heater_k = np.array(t_heater_k, float)
    p_abs_w = np.zeros(N)
    p_heater_w = np.zeros(N)
    lam_line_m = np.ascontiguousarray(lam_b)
    bitrate = float(np.nan_to_num(pp.datapath.bitrate_hz[b, 0]))
    r_out = np.nan_to_num(np.asarray(pp.datapath.driver_output_resistance_ohm[b]))
    p_static = np.nan_to_num(np.asarray(pp.datapath.driver_static_power_w[b]))
    e_tr = np.nan_to_num(np.asarray(pp.datapath.driver_energy_per_transition_j[b]))
    z_heater = gain_b[np.ix_(ring_obs, thermal_sys.heater_src)]       # heater -> ring, K/W
    for _ in range(iterations):
        optics_outputs = {k: np.zeros((N, L)) for k in _OPTICS_OUT_KEYS}
        shift, c_junction, r_series, junction_flags = (np.zeros((N, 2)), np.zeros((N, 2)), np.zeros((N, 2)),
                                                       np.zeros(N, np.int8))
        phase.physics_evaluate_ring_optical_inputs(rp, lam_line_m, t_ring_k, t_heater_k, v_lo, v_hi, v_grid, dneff_tab, alpha_tab, cap_tab,
                              rs_tab, optics_outputs["phi0"], optics_outputs["phi1"], optics_outputs["a0"],
                                  optics_outputs["a1"], optics_outputs["e0"], optics_outputs["e1"],
                              optics_outputs["k2t"], optics_outputs["k2d"], optics_outputs["trt"], shift,
                                  c_junction, r_series, junction_flags)
        p_bus_w = p_chip_b.copy()
        t_target_k = np.zeros(N)
        for q in range(N):
            n = int(bus_order[q])
            l = int(ring_to_line[n])
            p_bus_w *= bus_t2_b[n]
            dphi = optics_outputs["phi1"][n, l] - optics_outputs["phi0"][n, l]
            level_zero = ring_fn(np.array([phi_lock[n] - 0.5 * dphi]), optics_outputs["k2t"][n, l],
                optics_outputs["k2d"][n, l], optics_outputs["a0"][n, l],
                           optics_outputs["trt"][n, l], rb=rb_fn(n))
            level_one = ring_fn(np.array([phi_lock[n] + 0.5 * dphi]), optics_outputs["k2t"][n, l],
                optics_outputs["k2d"][n, l], optics_outputs["a1"][n, l],
                           optics_outputs["trt"][n, l], rb=rb_fn(n))
            ones_fraction = float(ones_density[n])
            p_abs_w[n] = p_bus_w[l] * ((1.0 - ones_fraction) * optics_outputs["e0"][n, l] * float(level_zero.p_loss[0])
                                       + ones_fraction * optics_outputs["e1"][n, l] * float(level_one.p_loss[0]))
            dlam_dt = rp[n, phase.RING_PARAMETER_COLUMN_THERMAL_TUNING_SLOPE] * (1 + rp[n, phase.RING_PARAMETER_COLUMN_RELATIVE_THERMAL_TUNING_CURVATURE] * (t_ring_k[n] - rp[n, phase.RING_PARAMETER_COLUMN_TUNING_EXPANSION_TEMPERATURE]))
            d_now = kernel.resonance_detuning(rp[n], lam_b[l], 0.5 * (shift[n, 0] + shift[n, 1]), float(m_up[n]))
            t_target_k[n] = t_ring_k[n] + (det_m[n] - d_now) / dlam_dt
            p_bus_w[l] *= (1.0 - ones_fraction) * float(level_zero.physics_through_port_power[0]) + ones_fraction * float(level_one.physics_through_port_power[0])
        src_w = np.zeros(thermal_sys.helper_source_count)
        src_w[thermal_sys.wg_src] = p_abs_w
        p_junction_w, p_driver_w = np.zeros(N), np.zeros(N)
        c_swing = np.zeros(N)
        electrical.physics_effective_swing_capacitance_row(v_lo, v_hi, v_grid, cap_tab, rp[:, phase.RING_PARAMETER_COLUMN_JUNCTION_FILL_FRACTION],
                                                  rp[:, phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH], c_swing)
        electrical.physics_switching_heat_row(c_swing, v_hi - v_lo, bitrate, np.ascontiguousarray(transition_density),
                                          np.ascontiguousarray(driver_enable), 0.5 * (r_series[:, 0] + r_series[:, 1]),
                                          r_out, p_static, e_tr, 0, p_junction_w, p_driver_w)
        for n in range(N):
            if junction_src.size > n and junction_src[n] >= 0:
                src_w[junction_src[n]] = p_junction_w[n]
            if driver_src.size > n and driver_src[n] >= 0:
                src_w[driver_src[n]] = p_driver_w[n]
        dt_heater_k = t_target_k - t_amb_k - gain_b[ring_obs] @ src_w
        p_heater_w = np.linalg.solve(z_heater, dt_heater_k)
        src_w[thermal_sys.heater_src] = p_heater_w
        t_obs_k = t_amb_k + gain_b @ src_w
        t_ring_k = t_obs_k[ring_obs]
        t_heater_k = t_obs_k[heater_obs]
    return p_abs_w, p_heater_w, t_ring_k, t_heater_k


# return power in W, voltage in V, and current in A before supply droop.
# use the static heater driver law with DAC errors and resistance at t_heater_k.
# the thermal state already includes heating, so pass zero extra self-heating gain.
def _heater_drive(heater_params, b, n, code, t_heater_k) -> tuple[float, float, float]:
    from mrm.plant import electrical
    law = int(heater_params.law[b if heater_params.law.shape[0] > 1 else 0])
    bit_errors = heater_params.bit_err_lsb[min(b, heater_params.bit_err_lsb.shape[0] - 1)]
    bows = heater_params.inl_bow_lsb[min(b, heater_params.inl_bow_lsb.shape[0] - 1)]
    drive = np.array([electrical.physics_normalized_dac_drive(
        int(code), heater_params.bits, bit_errors[min(n, len(bit_errors) - 1)], bows[min(n, len(bows) - 1)],
    )])
    power_w = np.zeros(1)
    voltage_v = np.zeros(1)
    current_a = np.zeros(1)
    resistance_ohm = np.zeros(1)
    flags = np.zeros(1, np.int8)

    # the value of ring n in world b of a per-world, per-ring or scalar parameter, as a (1,) array.
    def row(a):
        a = np.asarray(a, float)
        a = a[min(b, a.shape[0] - 1)] if a.ndim == 2 else a
        return np.ascontiguousarray(a[n:n + 1] if a.size > 1 else a.reshape(1))
    electrical.solver_heater_power_row(drive, law, np.array([t_heater_k]), np.zeros(1), row(heater_params.r_cold_ohm),
                                row(heater_params.tcr_per_k), row(heater_params.tcr_ref_k),
                                row(heater_params.v_full_scale_v), row(heater_params.i_full_scale_a),
                                row(heater_params.p_full_scale_w), row(heater_params.compliance_v), power_w,
                                    voltage_v, current_a, resistance_ohm, flags)
    return float(power_w[0]), float(voltage_v[0]), float(current_a[0])


# find the smallest code reaching p_w at the solved heater temperature.
# bisect the monotone static code-to-power map, including resistance temperature dependence.
# return NaN when maximum code cannot reach the requested power.
def _code_for_power(heater_params, b, n, p_w, t_heater_k):
    def power(code):
        return _heater_drive(heater_params, b, n, code, t_heater_k)[0]
    low_code, high_code = int(heater_params.code_lo), int(heater_params.code_hi)
    if power(high_code) < p_w:
        return math.nan
    if power(low_code) >= p_w:
        return float(low_code)
    while high_code - low_code > 1:
        mid_code = (low_code + high_code) // 2
        if power(mid_code) >= p_w:
            high_code = mid_code
        else:
            low_code = mid_code
    return float(high_code)
