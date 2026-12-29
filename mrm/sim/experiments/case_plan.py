"""Turn an experiment into the ordered list of independent device runs."""
from __future__ import annotations

import itertools
from dataclasses import replace
from mrm.core.timing import validation_duration_ticks
from mrm.params.config import Config
from mrm.scenarios.definition import Scenario
from mrm.scenarios.registry import assembly_scenario_from_config
from .case_inputs import assembly_case_inputs, assembly_controller_entry, assembly_device_controller_entry, helper_case_controller_ticks, helper_case_start
from .cases import Case
from .configuration import Experiment
from .corners import helper_corner_name_and_alts, helper_experiment_corners
from .overrides import packing_override_argument
from .recording import assembly_experiment_records
from .settings import NAMED_CORNERS, ExperimentError


# Use the experiment duration when supplied, otherwise follow this scenario to its declared end.
def helper_case_duration(
    cfg: Config,  # cfg = device (mixed units) - resolved settings for this particular set of overrides and physical inputs - type Config
    scenario: Scenario,  # scenario = disturbance (mixed units) - waveform and reset that the resolved configuration will apply - type Scenario
    tick_s: float,  # tick_s = interval (s) - elapsed time between consecutive plant clock edges - type float scalar
) -> (
    float  # return = duration (s) - explicit experiment length or the compressed scenario length on this clock - type float scalar
):
    explicit = cfg.helper_device_value("experiment.duration_s")
    # An explicit run length truncates or extends the disturbance on the case clock.
    if explicit is not None:
        # Keep the requested seconds so validation can detect a fractional plant tick.
        return float(explicit)
    # Some disturbances have no natural final time, including a permanently static device.
    if scenario.duration_s is None:
        # The author must specify how long to observe such a state.
        raise ExperimentError("experiment.duration_s is required (the scenario declares no duration)")
    # Compression shortens the waveform in simulated seconds. Round its end to the nearest available tick.
    ticks = round(scenario.duration_s / scenario.time_compression / tick_s)
    # A compressed event can end before the device can take even one sample.
    if ticks < 1:
        # An empty physical interval would provide no waveform or score.
        raise ExperimentError("the scenario ends before one plant tick; choose a longer duration or a finer clock")
    # Convert the chosen number of plant clock intervals back to seconds for the runner.
    return ticks * tick_s


# (uncertainty, variation) of a case - the experiment's own values when the file or --set gives them, else the kind's defaults.
def helper_world_settings(
    exp: Experiment,  # exp = experiment (mixed units) - validated device file with the selected protocol and population settings - type Experiment
    *,
    default_unc: str,  # default_unc = uncertainty (1) - draw policy supplied by the experiment kind when the author omits one - type str scalar
    default_var: str,  # default_var = variation (1) - manufacturing variation policy supplied by the experiment kind - type str scalar
) -> tuple[
    str,  # return[0] = uncertainty (1) - resolved uncertainty sampling policy - type str scalar
    str,  # return[1] = variation (1) - resolved manufacturing variation policy - type str scalar
]:
    # Explicit uncertainty in the file takes precedence over the protocol's sampling design.
    u = exp.helper_device_value("experiment.uncertainty") if exp.validation_contains_input("experiment.uncertainty") else default_unc
    # Manufacturing variation has its own switch and can be chosen independently of uncertainty.
    v = exp.helper_device_value("experiment.variation") if exp.validation_contains_input("experiment.variation") else default_var
    return (
        str(u),
        str(v),
    )


# build the sweep grid's Cartesian product in grid-key order.
# ordinary keys set config paths in config units.
# `alt:<path>` selects a leaf alternative or uncertainty entry.
# `corner` merges a corner's alternatives.
# `controller` selects a controller entry.
# return one (assignment, overrides, alts, controller entry) tuple per point.
def assembly_sweep_grid(
    exp: Experiment,  # exp = experiment (mixed units) - validated device file with the selected protocol and population settings - type Experiment
) -> (
    list[tuple[dict, list[str], dict, dict | None]]  # return = points (mixed units) - ordered assignments with their device overrides, alternatives and optional controller - type list[tuple[dict, list[str], dict, dict | None]]
):
    grid = exp.helper_sweep_grid
    # A sweep needs at least one named input to vary deliberately.
    if not grid:
        # Explain how to supply the missing sweep axis in YAML.
        raise ExperimentError("experiment.kind sweep needs experiment.grid {key: [values]}")
    keys = list(grid)
    axis_values = []
    # Preserve the declared axis order so saved point labels are reproducible.
    for k in keys:
        v = grid[k]
        # Each axis needs one or more choices, including a single fixed reference value if desired.
        if not isinstance(v, (list, tuple)) or not v:
            # An empty axis would silently produce no device runs.
            raise ExperimentError(f"experiment.grid.{k}: a non-empty list of values")
        axis_values.append(list(v))
    points = []
    # Take every combination once, with the last listed axis changing fastest.
    for combo in itertools.product(*axis_values):
        overrides, alts, controller_entry = [], {}, None
        assignment = {}
        # Pair each selected value with the input named by its axis.
        for k, v in zip(keys, combo):
            assignment[k] = v
            # A corner selects a collection of physical hypotheses together.
            if k == "corner":
                alts.update(helper_corner_name_and_alts(exp, v)[1])
            # A controller axis selects a named implementation and may carry its own bindings.
            elif k == "controller":
                controller_entry = assembly_controller_entry(v)
            # An alternative axis selects a named value from that physical input's evidence.
            elif k.startswith("alt:"):
                alts[k[4:]] = str(v)
            else:
                # All other axes are ordinary device assignments in the units used by the preset.
                overrides.append(packing_override_argument(k, v))
        points.append((assignment, overrides, alts, controller_entry))
    return points


# Resolve the scenario reset, length and trace windows on this case's own clock.
def _assembly_case_schedule(
    exp: Experiment,  # exp = experiment (mixed units) - validated device file with the selected protocol and population settings - type Experiment
    case: Case,  # case = case (mixed units) - one planned batch with its controller, physical overrides and world choices - type Case
) -> (
    Case  # return = case (mixed units) - planned disturbance, reset, duration and recording windows on the case clock - type Case
):
    cfg, controller, _, _ = assembly_case_inputs(exp, case)
    # A grid can add a controller to a device whose base setup was open loop.
    if controller is None:
        controller = assembly_device_controller_entry(cfg)
    scenario = assembly_scenario_from_config(cfg)
    tick_s = float(cfg.helper_device_value("sim.dt_plant_s"))
    duration_s = helper_case_duration(cfg, scenario, tick_s)
    ticks = validation_duration_ticks(duration_s, tick_s, "experiment.duration_s")
    # Choose the recorder after resolving the clock and duration of this particular setup.
    requests = exp.helper_extension_option("record")
    population_metrics_only = case.meta.get("set") == "worlds" or bool(exp.source.get("formats") and case.group == "mc")
    records = None
    # A comparison's sampled population saves scores. Other conditions retain requested channels.
    if requests is not None and not population_metrics_only:
        records = assembly_experiment_records(requests, n_ticks=ticks, period_ticks=helper_case_controller_ticks(cfg))
    return replace(case, controller=controller, scenario=scenario, duration_s=duration_s,
                   start=helper_case_start(exp, controller, scenario), self_reference=exp.helper_extension_option("self_reference"),
                   record=records, record_default=exp.helper_experiment_kind == "run" and requests is None)


# Divide independent random draws into batches while keeping a Latin hypercube together.
def _assembly_sample_batches(
    exp: Experiment,  # exp = experiment (mixed units) - validated device file with the selected protocol and population settings - type Experiment
    controller: dict | None,  # controller = controller (mixed units) - controller entry shared by these worlds, or None for open loop - type dict | None
    uncertainty: str,  # uncertainty = uncertainty (1) - sampling design for uncertain device assumptions - type str scalar
    variation: str,  # variation = variation (1) - policy for drawing fabrication variation within each simulated bank - type str scalar
) -> (
    list[Case]  # return = batches (mixed units) - world batches with reproducible seeds and population offsets - type list[Case]
):
    count = exp.helper_monte_carlo_count or exp.helper_batch_size
    cap = int(exp.helper_extension_option("max_worlds_per_plant"))
    # A population of identical nominal parameter values cannot sample the requested uncertainty.
    if uncertainty == "nominal" and not exp.source.get("formats"):
        # Require the author to choose independent draws or a stratified Latin hypercube design.
        raise ExperimentError("experiment.kind mc needs experiment.uncertainty sample or lhs")
    # Latin hypercube strata depend on the full sample count.
    if uncertainty == "lhs" and count > cap:
        # Splitting the design would change the draws representing the devices.
        raise ExperimentError(f"a Latin hypercube of {count} worlds must run in one Plant (the design depends on "
                              f"B); raise experiment.max_worlds_per_plant above {cap} or use fewer worlds")
    cases = []
    # Each batch owns a contiguous range of global world numbers.
    for batch, first_world in enumerate(range(0, count, cap)):
        # Offsetting every base seed keeps a given world reproducible when independent draws are divided into batches.
        seeds = {name: seed + first_world for name, seed in exp.helper_experiment_seeds.items()}
        # A single batch uses the short label. Multiple batches need distinct paths for their saved scores.
        label = f"worlds_{batch:02d}" if count > cap else "worlds"
        cases.append(Case(label, controller=controller, batch=min(cap, count - first_world), seeds=seeds,
                          uncertainty=uncertainty, variation=variation, group="mc", meta={"first_world": first_world}))
    # Keep batch order so the first-world offsets also order the full population.
    return cases


# Give each controller the same nominal setup, named corners and sampled devices for comparison.
def _assembly_comparison_cases(
    exp: Experiment,  # exp = experiment (mixed units) - validated device file with the selected protocol and population settings - type Experiment
    controller: dict | None,  # controller = controller (mixed units) - controller entry shared by these worlds, or None for open loop - type dict | None
) -> (
    list[Case]  # return = conditions (mixed units) - nominal setups, named corners and sampled worlds grouped by controller - type list[Case]
):
    acceptance = exp.helper_experiment_kind == "acceptance"
    entries = [controller]
    # A comparison may name several alternatives to run on the same physical conditions.
    if exp.helper_experiment_kind == "compare":
        entries = [assembly_controller_entry(item) for item in exp.helper_device_value("experiment.controllers") or []]
        # With no comparison list, the device's own controller supplies the single alternative.
        if not entries:
            # Open loop supplies no controller name for this particular protocol to compare.
            if controller is None:
                # Identify the required selection before creating condition labels.
                raise ExperimentError("compare needs experiment.controllers (or a controller)")
            entries = [controller]
        labels = [entry["label"] for entry in entries]
        # The writer indexes results by the controller label.
        if len(set(labels)) != len(labels):
            # Two entries with that label would overwrite measurements in the same result group.
            raise ExperimentError(f"compare: duplicate controller labels {labels}; set label: on the entries")
    # A robustness study tests one controller as the device properties vary.
    elif exp.helper_experiment_kind == "robust" and controller is None:
        # Require the controller whose performance the study is supposed to measure.
        raise ExperimentError("robust needs a controller section")
    # Acceptance runs only requested corners. Comparison and robustness use the named LIGHTMATTER_2026 corners by default.
    corners = helper_experiment_corners(exp, () if acceptance else NAMED_CORNERS)
    # Use the explicit population size, else 256 for comparing controllers and zero for a simple acceptance case.
    count = exp.helper_monte_carlo_count if exp.helper_monte_carlo_count is not None else (0 if acceptance else 256)
    cases = []
    # Repeat the same physical conditions for each controller to make comparisons interpretable.
    for entry in entries:
        # An acceptance test can score open-loop physics and needs a label for that group.
        group = entry["label"] if entry is not None else "open_loop"
        # An acceptance run applies its criteria to the main device or batch specified by the author.
        if acceptance:
            uncertainty, variation = helper_world_settings(exp, default_unc="nominal", default_var="off")
            cases.append(Case("main", controller=entry, batch=exp.helper_batch_size, uncertainty=uncertainty, variation=variation,
                              group=group, meta={"set": "main"}))
        else:
            # The nominal comparison supplies one common baseline device with fabrication variation off.
            cases.append(Case(f"{group}/nominal", controller=entry, group=group, meta={"set": "nominal"}))
        # Keep every named physical corner identifiable in the saved case path.
        for name, alternatives in corners:
            cases.append(Case(f"{group}/corner/{name}", controller=entry, alts=alternatives, group=group,
                              meta={"set": "corner", "corner": name}))
        # A positive sample count adds a population to the deliberate corner tests.
        if count:
            uncertainty, variation = helper_world_settings(exp, default_unc="lhs", default_var=str(exp.helper_device_value("experiment.variation")))
            # Repeating nominal values would give no evidence about the population spread.
            if uncertainty == "nominal":
                # State which choices actually generate a distribution of devices.
                raise ExperimentError(f"{exp.helper_experiment_kind}: n_mc worlds need experiment.uncertainty lhs or sample")
            cases.append(Case(f"{group}/worlds", controller=entry, batch=count, uncertainty=uncertainty,
                              variation=variation, group=group, meta={"set": "worlds"}))
    return cases


# Plan the same ordered device conditions for a dry run and an actual experiment.
def assembly_experiment_cases(
    exp: Experiment,  # exp = experiment (mixed units) - validated device file with the selected protocol and population settings - type Experiment
) -> (
    list[Case]  # return = cases (mixed units) - chronologically independent conditions in the order used by the report and cost estimate - type list[Case]
):
    kind = exp.helper_experiment_kind
    controller = assembly_device_controller_entry(exp.cfg)
    uncertainty = str(exp.helper_device_value("experiment.uncertainty"))
    variation = str(exp.helper_device_value("experiment.variation"))
    # A replay describes one nominal bank. The population count describes sampled banks only.
    if exp.source.get("formats"):
        # The export promises the same channels to every viewer.
        if exp.helper_extension_option("record") is not None:
            # The legacy per-experiment list could hide a quantity required for replay.
            raise ExperimentError("v2 records the full nominal bank automatically; remove experiment.record")
        # Old study protocols still have readers, but cannot promise a nominal time trace.
        if kind not in ("run", "mc"):
            # Reject a forced CLI kind before planning any runs.
            raise ExperimentError("versioned experiments support run and mc")
        # A single trajectory has no sampled partners.
        if kind == "run":
            # A population must explicitly choose the Monte Carlo protocol.
            if exp.helper_batch_size != 1 or exp.helper_monte_carlo_count:
                # Silently dropping extra banks would misstate the scoring denominator.
                raise ExperimentError("use mc and n_mc for several banks")
            uncertainty, variation = helper_world_settings(exp, default_unc="nominal", default_var="off")
            # The visual baseline always represents the preset device.
            if (uncertainty, variation) != ("nominal", "off"):
                # A random draw cannot be labeled the nominal bank.
                raise ExperimentError("use mc to sample device properties")
        # Monte Carlo requires an explicit population in addition to its nominal bank.
        elif not exp.helper_monte_carlo_count or exp.helper_monte_carlo_count < 1:
            # Zero sampled banks cannot give a population result.
            raise ExperimentError("set n_mc to the number of sampled banks in addition to the nominal bank")
    # A steady-state survey solves a bias and ambient grid directly.
    if kind == "locked_steady_state":
        # It has no time-domain cases for the trajectory runner to plan.
        return []
    # A single run keeps all requested devices under the same disturbance and case label.
    if kind == "run":
        cases = [Case("main", controller=controller, batch=exp.helper_batch_size, uncertainty=uncertainty, variation=variation)]
    # An ordinary Monte Carlo run divides independent draws into reproducible world batches.
    elif kind == "mc":
        cases = _assembly_sample_batches(exp, controller, uncertainty, variation)
        # Sample zero is a draw. Simulate the separate baseline with the preset values and the same disturbance.
        if exp.source.get("formats"):
            cases.insert(0, Case("nominal", controller=controller, group="nominal"))
    # Each explicit set of parameter choices receives a separately identifiable grid point.
    elif kind == "sweep":
        cases = [Case(f"point_{i:03d}", controller=entry or controller, overrides=tuple(overrides), alts=alts,
                      batch=exp.helper_batch_size, uncertainty=uncertainty, variation=variation,
                      group="sweep", meta={"assignment": assignment})
                 for i, (assignment, overrides, alts, entry) in enumerate(assembly_sweep_grid(exp))]
    # These protocols use matched conditions for nominal, corner and sampled measurements.
    elif kind in ("compare", "robust", "acceptance"):
        cases = _assembly_comparison_cases(exp, controller)
    else:
        # Report an unrecognized protocol before trying to estimate or simulate it.
        raise ExperimentError(f"unknown experiment kind {kind!r}")
    # Resolve each actual device before choosing its time span, start state and recorder.
    return [_assembly_case_schedule(exp, case) for case in cases]
