# find scenario builders and assemble the scenario selected by a config.
# `assembly_named_scenario` accepts a registered name, short alias, or external module and callable separated by a colon.
# check keyword arguments against the builder's signature before calling it.
# `assembly_scenario_registration` adds a builder and optional aliases.
# `assembly_scenario_from_config` selects one scenario or stacks several.
# it can add an aggressor, set signal defaults, and compress slow disturbances.
# one scenario uses a flat parameter map or a map under its name.
# a stack uses one parameter map per name.
# check the compression rate before returning the scenario.

from __future__ import annotations

from mrm.core.device_inputs import helper_design_getter
from mrm.core.options import helper_option_value, packing_nested_options

import difflib
import importlib
import inspect
from functools import partial
from collections.abc import Callable, Mapping
from typing import Any

from mrm.scenarios import generators
from mrm.scenarios import library
from mrm.params.units import helper_to_si

__all__ = ["assembly_scenario_registration", "helper_scenario_builder", "assembly_named_scenario", "helper_scenario_names", "packing_builder_help", "assembly_scenario_from_config", "ALIASES"]

# registered name mapped to its scenario builder
ScenarioBuilder = Callable[..., generators.Scenario]
OptionReader = Callable[[str, Any], Any]
ScenarioIds = tuple[str, ...]
_REGISTRY: dict[str, ScenarioBuilder] = {}
# short aliases include textbook scenario IDs and common abbreviations
ALIASES: dict[str, str] = {}


# register a builder under a name and aliases.
# reject collisions unless overwrite is set.
def assembly_scenario_registration(
    name: str,  # name = identifier (1) - scenario name in YAML, short published ID or external module and callable - type str scalar
    *,
    aliases: ScenarioIds = (),  # aliases = identifiers (1) - alternative configuration spellings for the same registered experiment builder - type ScenarioIds
    overwrite: bool = False,  # overwrite = replace (1) - allow the registration to replace an existing builder or short ID - type bool scalar
) -> (
    Callable[[ScenarioBuilder], ScenarioBuilder]  # return = decorator (1) - registration operation waiting for the builder to install - type Callable[[ScenarioBuilder], ScenarioBuilder]
):
    # Bind the requested names now. The decorated callable is installed when its definition becomes available.
    return partial(_assembly_registered_builder, name, aliases, overwrite)


# Install the builder only after checking every name so a failed registration leaves the catalogue intact.
def _assembly_registered_builder(
    name: str,  # name = identifier (1) - scenario name in YAML, short published ID or external module and callable - type str scalar
    aliases: ScenarioIds,  # aliases = identifiers (1) - alternative configuration spellings for the same registered experiment builder - type ScenarioIds
    overwrite: bool,  # overwrite = replace (1) - allow the registration to replace an existing builder or short ID - type bool scalar
    builder: ScenarioBuilder,  # builder = builder (1) - callable constructing the configured disturbance - type ScenarioBuilder
) -> (
    ScenarioBuilder  # return = builder (1) - the registered callable retained under its original Python name - type ScenarioBuilder
):
    canonical = name.strip()
    short_names = [alias.strip().lower() for alias in aliases]
    # Every selectable name must identify a specific builder in an experiment.
    if not canonical or any(not alias for alias in short_names):
        # An empty string cannot serve as a configuration reference.
        raise ValueError("a scenario needs a nonempty name and nonempty aliases")
    # Short IDs share a namespace with registered builder names.
    if canonical.lower() in ALIASES and not overwrite:
        # A new primary name would silently redirect that existing ID.
        raise ValueError(f"scenario name {canonical!r} is already registered as an alias")
    # Installing the same builder again is harmless. Replacing a different definition requires an explicit overwrite.
    if canonical in _REGISTRY and _REGISTRY[canonical] is not builder and not overwrite:
        # A previous experiment must keep its builder unless the change was requested.
        raise ValueError(f"scenario name {canonical!r} is already registered")
    # Check every new short name before updating either lookup table.
    for alias in short_names:
        # A short ID must not hide an existing primary name.
        if alias in _REGISTRY and alias != canonical:
            # Both spellings would otherwise lead to competing physical scenarios.
            raise ValueError(f"scenario alias {alias!r} would hide a registered name")
        # Reusing a short ID for a different builder can change the meaning of an existing setup.
        if alias in ALIASES and ALIASES[alias] != canonical and not overwrite:
            # Report the collision while all earlier registrations are still intact.
            raise ValueError(f"scenario alias {alias!r} is already registered")
    _REGISTRY[canonical] = builder
    ALIASES.pop(canonical.lower(), None)
    # Install the verified short IDs after the primary builder is present.
    for alias in short_names:
        # A primary name already resolves directly, so it needs no additional lookup.
        if alias != canonical:
            ALIASES[alias] = canonical
    return builder


# the library scenarios and aliases

for _name, _fn, _al in (
        ("static", library.assembly_static, ("none",)),
        ("nearby_heater_cycle", library.assembly_nearby_heater_cycle, ("a1", "a1_slide10_aggressor")),
        ("periodic_heater_ramp", library.assembly_periodic_heater_ramp, ("a2", "a2_808_aggressor")),
        # monitor-heating stress cases at a site 5 um from PD0 in lightmatter_2026_eight_ring_transmitter.
        # these layouts test dark-current runaway and are not realistic devices.
        ("monitor_heater_cycle", library.assembly_monitor_heater_cycle, ("a1_pd_adjacent", "a1_slide10_aggressor_pd_adjacent")),
        ("monitor_heater_ramp", library.assembly_monitor_heater_ramp, ("a2_pd_adjacent", "a2_808_aggressor_pd_adjacent")),
        ("laser_sweep_emulation", library.assembly_laser_sweep_emulation, ("a3",)),
        ("soak", library.assembly_soak, ("a4",)),
        ("connector_remate", library.assembly_connector_remate, ("a6",)),
        ("reloma_plane", library.assembly_reloma_plane, ("a7",)),
        ("squelch", library.assembly_squelch, ("b1",)),
        ("laser_failover", library.assembly_laser_failover, ("b2",)),
        ("xpu_power_step", library.assembly_xpu_power_step, ("b3",)),
        ("cold_start", library.assembly_cold_start, ("b5",)),
        ("warm_start", library.assembly_warm_start, ()),
        ("laser_drift", library.assembly_laser_drift, ()),
        ("fibre_loss_step", library.assembly_fibre_loss_step, ()),
        ("traffic_start_stop", library.assembly_traffic_start_stop, ("traffic",)),
        ("idle", library.assembly_idle, ()),
        ("training_pattern", library.assembly_training_pattern, ("training",)),
        ("ones_density_steps", library.assembly_ones_density_steps, ("sun_ones_density",)),
        ("bias_ripple", library.assembly_bias_ripple, ()),
        ("bias_step", library.assembly_bias_step, ()),
        ("line_enable", library.assembly_line_enable, ()),
        ("aggressor_direct", library.assembly_aggressor_direct, ())):
    assembly_scenario_registration(_name, aliases=_al)(_fn)


# look-up

# return the builder for a name, alias, or external module reference.
# registered names match exactly after whitespace is stripped.
# aliases also match lowercase input.
# reject missing or non-callable external builders.
def helper_scenario_builder(
    name: str,  # name = identifier (1) - scenario name in YAML, short published ID or external module and callable - type str scalar
) -> (
    ScenarioBuilder  # return = builder (1) - callable selected by the registered name, published ID or import path - type ScenarioBuilder
):
    # A scenario selection names a builder installed locally or imported from a Python module.
    if not isinstance(name, str) or not name.strip():
        # An empty or nonstring reference cannot select a callable.
        raise generators.ScenarioError(f"scenario name must be a non-empty string, got {name!r}")
    key = name.strip()
    # Use an exact registered name before considering shorthand or external imports.
    if key in _REGISTRY:
        # The catalogue entry already identifies the requested builder.
        return _REGISTRY[key]
    # Published disturbance IDs such as nearby heater cycle or processor power step are matched regardless of capitalization.
    if key.lower() in ALIASES:
        # A short ID points back to one primary catalogue entry.
        return _REGISTRY[ALIASES[key.lower()]]
    # An external builder is written as module:callable in the experiment file.
    if ":" in key:
        module_name, attribute_name = key.split(":", 1)
        # Older saved setups addressed a shipped scenario by module and YAML name.
        if module_name == library.__name__ and attribute_name in _REGISTRY:
            # Resolve that recorded ID through the catalogue, which has one Python builder for each disturbance.
            return _REGISTRY[attribute_name]
        # Import the chosen module and select exactly that named object.
        try:
            builder = getattr(importlib.import_module(module_name), attribute_name)
        # A missing module or attribute leaves the setup without a waveform builder.
        except (ImportError, AttributeError) as e:
            # Include the complete external reference so the author can locate the failed import.
            raise generators.ScenarioError(f"cannot import scenario builder {key!r}: {e}") from None
        # The named object must accept the experiment options and construct a scenario.
        if not callable(builder):
            # A table or constant cannot produce a disturbance definition.
            raise generators.ScenarioError(f"{key!r} is not callable")
        # The imported callable will receive the same option checks as a shipped builder.
        return builder
    # Compare the unknown selection with primary names and published short IDs.
    suggestions = difflib.get_close_matches(key, helper_scenario_names() + sorted(ALIASES), n=3)
    # Suggest the nearest known spelling or list the choices when there is no close match.
    raise generators.ScenarioError(f"unknown scenario {name!r}" + (f"; did you mean {suggestions}?" if suggestions else
                                                                  f"; known: {helper_scenario_names()}"))


# registered scenario names (without aliases).
def helper_scenario_names(
) -> (
    list[str]  # return = names (1) - registered primary names sorted for display - type list[str]
):
    # Sorting the primary keys gives experiment authors a repeatable list independent of registration order.
    return sorted(_REGISTRY)


# show the builder's description and signature, including its default arguments.
def packing_builder_help(
    name: str,  # name = identifier (1) - scenario name in YAML, short published ID or external module and callable - type str scalar
) -> (
    str  # return = help (1) - builder signature and description for an author choosing scenario parameters - type str scalar
):
    builder = helper_scenario_builder(name)
    description = inspect.getdoc(builder)
    # External builders can provide a docstring. Package functions explain their inputs in source comments.
    if not description:
        comments = inspect.getcomments(builder) or ""
        # Remove the comment prefix while retaining the order of the source explanation.
        description = "\n".join(line.lstrip("# ").rstrip() for line in comments.splitlines())
    # Show the callable’s declared keywords so that the YAML options can be copied accurately.
    return f"{getattr(builder, '__name__', name)}{inspect.signature(builder)}\n\n{description}"


# check builder arguments, call the builder, and require a Scenario result.
# turn invalid keyword arguments into a ScenarioError with the expected signature.
# skip signature validation only when the callable has no inspectable signature.
def assembly_named_scenario(
    name: str,  # name = identifier (1) - scenario name in YAML, short published ID or external module and callable - type str scalar
    **params: Any,  # params = options (builder units) - named settings passed to the selected scenario builder - type Any
) -> (
    generators.Scenario  # return = scenario (mixed units) - checked disturbance definition returned by the chosen builder - type generators.Scenario
):
    builder = helper_scenario_builder(name)
    # Inspect the signature separately from checking the supplied values.
    try:
        signature = inspect.signature(builder)
    except (TypeError, ValueError):
        # Some extension callables expose no Python signature but can still implement a builder.
        signature = None
    # An inspectable signature can detect misspelled or missing options before running the builder.
    if signature is not None:
        # Bind the keywords exactly as Python will bind them during construction.
        try:
            signature.bind(**params)
        # An incompatible keyword set cannot describe an invocation of this builder.
        except TypeError as error:
            # Report the invalid option together with the accepted signature.
            raise generators.ScenarioError(f"scenario {name!r}: {error}; signature {name}{signature}") from None
    scenario = builder(**params)
    # The engine compiles Scenario objects, including those supplied by external modules.
    if not isinstance(scenario, generators.Scenario):
        # A different return type has no disturbance contract for the runner.
        raise generators.ScenarioError(f"builder {name!r} returned {type(scenario).__name__}, not a Scenario")
    return scenario


# config entry point

# return a dotted-path reader for a Config or mapping.
# mapping input may use dotted keys or nested dictionaries.
# unwrap physical leaf mappings to return their value.
# return the supplied default when absent.
def _helper_configuration_reader(
    cfg: Any,  # cfg = setup (mixed units) - resolved device or nested or dotted input mapping for this experiment - type Any
) -> (
    OptionReader  # return = reader (1) - callable that reads one experiment input in its native units - type OptionReader
):
    get = helper_design_getter(cfg)
    # A resolved device carries physical leaves and a native-unit lookup method.
    if get is not None and hasattr(cfg, "leaves"):
        # Use the device’s own lookup so parameter inheritance and explicit overrides remain visible.
        return get
    # A plain mapping may combine nested YAML and flat command-line paths.
    if isinstance(cfg, Mapping):
        # Bind this mapping to the reader that assembles the same option groups.
        return partial(_helper_mapping_setting, cfg)
    # Other objects have no supported source for experiment settings.
    raise TypeError("cfg must be a resolved device or a mapping")


# Read a physical input in its native units or an experiment setting from a plain mapping.
def _helper_mapping_setting(
    cfg: Mapping[str, Any],  # cfg = settings (mixed units) - nested or dotted fields from the experiment input - type Mapping[str, Any]
    path: str,  # path = key (1) - config address for the physical input or scenario setting - type str scalar
    default: Any = None,  # default = fallback (requested units) - value to return when the mapping contains no such setting - type Any
) -> (
    Any  # return = value (option units) - setting at the requested address or its fallback - type Any
):
    value = helper_option_value(cfg, path, default)
    # A physical YAML leaf wraps its number with the evidence describing that number.
    if isinstance(value, Mapping) and "value" in value and "provenance" in value:
        # Return the native-unit value. The caller applies the corresponding unit conversion.
        return value["value"]
    return value


# build and stack the config's selected scenarios, or use static when none is selected.
# `scenario.name` selects one builder.
# `scenario.stack` selects several.
# `scenario.params` holds their options.
# aggressor and target maps can add another local heater disturbance.
# ambient temperature, bias, bias offset, and transition density set signal defaults after unit conversion.
# an absolute component, such as a soak profile, replaces a default during evaluation.
# `scenario.time_compression` must agree with any builder-specific compression.
# reject excessive compressed rates now, before the later compilation check.
def assembly_scenario_from_config(
    cfg: Any,  # cfg = setup (mixed units) - resolved device or nested or dotted input mapping for this experiment - type Any
) -> (
    generators.Scenario  # return = scenario (mixed units) - combined disturbances and defaults ready to compile for the chosen device - type generators.Scenario
):
    get = _helper_configuration_reader(cfg)
    name = get("scenario.name")
    stack_names = get("scenario.stack")
    # A single name and a list of simultaneous disturbances are two conflicting scenario selections.
    if name and stack_names:
        # Reject the ambiguity rather than dropping one of the requested disturbances.
        raise generators.ScenarioError("give scenario.name or scenario.stack, not both")
    # A stack lists complete builder names. A string would be iterated one character at a time.
    if stack_names is not None and (not isinstance(stack_names, (tuple, list)) or not all(isinstance(n, str) for n in stack_names)):
        # Each entry must resolve to one scenario builder.
        raise generators.ScenarioError("scenario.stack needs a sequence of builder names")
    # A single selection has one string identifier.
    if name is not None and not isinstance(name, str):
        # Other types cannot identify a catalogue entry or import.
        raise generators.ScenarioError("scenario.name needs one builder name")
    # Preserve the declared order for stacked drives. An absent name and stack select the static fallback.
    names = list(stack_names or ([name] if name else []))
    params = packing_nested_options(get("scenario.params"), literal_keys=names)
    # Builder-specific options require a named recipient.
    if params and not names:
        # Silently ignoring these values would run a different scenario from the one the author entered.
        raise generators.ScenarioError("scenario.params needs a scenario.name or scenario.stack")
    parts: list[generators.Scenario] = []
    # Instantiate each requested disturbance with its own option map.
    for builder_name in names:
        # In a stack the outer option keys identify the individual builders.
        if stack_names:
            builder_params = params.get(builder_name, {})
        else:
            # A single builder can receive a flat option map or one nested under its configuration name.
            canonical = ALIASES.get(str(builder_name).lower(), builder_name)
            named_params = params.get(builder_name, params.get(canonical))
            # Unwrap a named map only if it is the entire option block, so no sibling setting disappears.
            builder_params = named_params if isinstance(named_params, dict) and len(params) == 1 else params
        # All named arguments must be stored in a mapping.
        if not isinstance(builder_params, dict):
            # A scalar under a builder name cannot supply its keyword arguments.
            raise generators.ScenarioError(f"scenario.params for {builder_name!r} must be a mapping")
        parts.append(assembly_named_scenario(builder_name, **builder_params))
    # Each option group in a stack needs a matching named disturbance.
    if stack_names:
        # Subtract the selected names from the supplied groups to find settings no builder consumes.
        extra = set(params) - set(stack_names)
        # Unmatched groups would otherwise have no effect on the running experiment.
        if extra:
            # Report each unused group so the author can correct its target.
            raise generators.ScenarioError(
                f"scenario.params keys {sorted(extra)} are not in scenario.stack {stack_names}")
    aggressor_options = packing_nested_options(get("scenario.aggressor") or {})
    target_options = packing_nested_options(get("scenario.target") or {})
    # An explicit heat source or victim-ring target adds a local heater disturbance.
    if aggressor_options or target_options:
        parts.append(library.assembly_aggressor_from_config(aggressor_options, target_options))
    # When no disturbance was selected, start with the ordinary static scenario.
    scenario = generators.assembly_scenario_stack(parts, name="+".join(names) or None) if parts else library.assembly_static()
    defaults = dict(scenario.defaults)
    # Connect the four configuration-level starting values to their physical signal names.
    for key, signal_name in (("scenario.ambient_c", "thermal.t_base_k"), ("scenario.bias_v", "tx.bias_v"),
                     ("scenario.bias_offset_v", "tx.bias_offset_v"),
                     ("datapath.transition_density", "data.transition_density")):
        value = get(key)
        # Only supplied inputs replace a builder’s defaults.
        if value is not None:
            # Convert the declared units once at the scenario boundary, including Celsius to kelvin.
            defaults[signal_name] = helper_to_si(key, value)
    compression = get("scenario.time_compression")
    # A non-unit global factor changes the speed of slow disturbances.
    if compression is not None and float(compression) != 1.0:
        # A builder that already fixed its own compression must agree with the experiment.
        if scenario.time_compression not in (1.0, float(compression)):
            # Two distinct factors would assign two different times to the same disturbance.
            raise generators.CompressionError(
                "scenario.time_compression disagrees with the scenario's own compression")
        scenario = scenario.assembly_scenario_variant(time_compression=float(compression))
    scenario = scenario.assembly_scenario_variant(defaults=defaults)
    # Check the rate limit on the completed scenario, including stacked heating and the chosen compression.
    generators.validation_compression_rates(scenario)             # check rates before compilation
    return scenario
