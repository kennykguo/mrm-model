"""Follow a parameter back to the measured, fitted or assumed inputs used by the nominal device."""
from __future__ import annotations

from typing import Any
import numpy as np
from mrm.params import schema
from mrm.params.config import Config, ConfigError, _assembly_hypothesis_choices
from mrm.params.derive import assembly_nominal_diagnostics
from mrm.params.inspection.evidence import DIAGNOSTIC_UNITS, Derived, helper_value_evidence
from mrm.params.units import helper_from_si
from .display import helper_unit_label, packing_display_value


# list resolved inputs with units, provenance, selections, and uncertainty entries.
def packing_device_inputs(
    cfg: Config,  # cfg = preset (declared units) - resolved device properties, settings and source labels - type Config
) -> (
    str  # return = inputs (1) - configured values with units, source labels and uncertainty definitions - type str scalar
):
    lines = [f"# {cfg.name} ({cfg.kind}); files: {', '.join(cfg.files)}", f"# config hash {cfg.helper_device_fingerprint()[:12]}"]
    # Take the union so configured physical fields, settings and experiment-specific inputs all appear.
    paths = sorted(set(cfg.leaves) | set(cfg.settings) | set(cfg.open_values))
    # A stable path order lets a reader compare two displays directly.
    for path in paths:
        # Physical fields carry measurement metadata beside their values.
        if path in cfg.leaves:
            leaf = cfg.leaves[path]
            # A free field gets its numerical value only when the device equations are solved.
            if leaf.helper_needs_relation:
                lines.append(f"{path} = <derived>")
                # Save the placeholder and leave the numerical explanation to the solved-device view.
                continue
            tag = ", ".join(str(x) for x in (leaf.provenance, leaf.generation, leaf.source) if x)
            # Include the name of the alternative only when a source actually supplied one.
            alt = f" (alt: {leaf.selected_alt})" if leaf.selected_alt else ""
            unit = helper_unit_label(path)
            # A physical unit is displayed when the path declares one.
            lines.append(f"{path} = {packing_display_value(leaf.value)}{' ' + unit if unit else ''}  [{tag}]{alt}")
        # A device setting has a resolved choice but no measured physical magnitude.
        elif path in cfg.settings:
            lines.append(f"{path} = {packing_display_value(cfg.settings[path])}")
        else:
            # Scenario-specific open settings retain their user-supplied names and values.
            lines.append(f"{path} = {packing_display_value(cfg.open_values[path])}  (open)")
    # Shared uncertainty is specified separately from fixed device properties.
    for name, entry in sorted(cfg.uncertainty.items()):
        # A pin identifies the choice all worlds will use instead of sampling this entry.
        pin = f" pinned={entry.pinned}" if entry.pinned is not None else ""
        lines.append(f"uncertainty.{name}: {entry.fields.get("kind")} target={entry.fields.get("target")}{pin}")
    # Manufacturing variation describes the spread around the selected device design.
    for path, entry in sorted(cfg.variation.items()):
        # Print its spatial and distribution settings together so local and die-wide spread remain distinguishable.
        lines.append(f"variation.{path}: " + ", ".join(f"{k}={v}" for k, v in entry.fields.items()
                                                       if k not in ("provenance", "generation", "source", "note")))
    # A geometry distribution can perturb dimensions shared by several optical properties.
    if cfg.geometry:
        # List the actual varying dimensions so the device author can find the relevant slopes.
        lines.append("variation.geometry: " + ", ".join(k for k in cfg.geometry if k in
                                                        ("width", "thickness", "slab", "gap_through", "gap_drop")))
    # Return the resolved inputs in a form that can also be saved as a text report.
    return "\n".join(lines)


# append a value and recursively explain its inputs with indentation.
# stop at a given leaf, the maximum depth, or a dependency cycle.
# convert derived values to config units when their schema key defines those units.
def packing_derivation_chain(
    path: str,  # path = key (1) - full device, derived, diagnostic or uncertainty name to inspect - type str scalar
    cfg: Config,  # cfg = preset (declared units) - resolved device properties, settings and source labels - type Config
    d: Derived,  # d = nominal (SI and display units) - one solved device and the source chain for its diagnostics - type Derived
    depth: int,  # depth = level (1) - number of equations traversed from the original query - type int scalar
    max_depth: int,  # max_depth = limit (1) - maximum number of dependency levels to expand - type int scalar
    lines: list[str],  # lines = report (1) - destination for the indented evidence chain - type list[str]
    stack: frozenset,  # stack = ancestors (1) - parameter paths on the current branch, used to detect cycles - type frozenset
) -> (
    None  # return = None - append the local value, its physical equation and the explanations of its inputs - type None
):
    # Indentation indicates how many input equations separate this value from the original query.
    pad = "  " * depth
    derivation = d.params.derivations.get(path)
    value = d.params.values.get(path)
    # A supplied measurement with no replacement equation is a source of the calculation.
    if derivation is None and path in cfg.leaves and not cfg.leaves[path].helper_needs_relation:
        leaf = cfg.leaves[path]
        lines.append(f"{pad}{path} = {packing_display_value(leaf.value)} {helper_unit_label(path)}  "
                     f"[{leaf.provenance}, {leaf.generation}, {leaf.source}]")
        # The measurement and its citation end this branch of the evidence chain.
        return
    # A missing derivation leaves no equation to explain.
    if derivation is None:
        lines.append(f"{pad}{path}: (not set)")
        # Stop this branch at the explicitly missing source.
        return
    # Convert a solved value back to the units in its preset key for comparison with the input.
    if schema.SCHEMA.get(path) is not None and value is not None:
        shown = f"{packing_display_value(np.asarray(helper_from_si(path, np.asarray(value, float))).ravel())} {helper_unit_label(path)}"
    else:
        # Intermediate quantities without a schema unit retain their stored SI value when available.
        shown = f"{packing_display_value(np.asarray(value).ravel())} SI" if value is not None else "?"
    # Report the weakest input source after following the actual derivation.
    provenance = helper_value_evidence(path, cfg, d.params.derivations)
    lines.append(f"{pad}{path} = {shown}  [derived by {derivation.relation}; provenance {provenance} (weakest input)]")
    lines.append(f"{pad}  formula: {derivation.formula}")
    # A qualification can identify a measurement tolerance or a held geometry assumption.
    if derivation.note:
        lines.append(f"{pad}  note: {derivation.note}")
    # A repeated key would create a cycle. The depth limit controls the amount shown for a long chain.
    if depth >= max_depth or path in stack:
        # The current value has been reported even when its ancestors are omitted.
        return
    # Each independent input can have its own measurement or derivation.
    for i in derivation.inputs:
        # Only recorded physical inputs can be expanded into further source lines.
        if i in cfg.leaves or i in d.params.derivations:
            # Extend this branch's ancestry while keeping the paths taken by neighboring inputs independent.
            packing_derivation_chain(i, cfg, d, depth + 1, max_depth, lines, stack | {path})


# explain a physical leaf, derived value, diagnostic, or uncertainty entry.
# given leaves show metadata and their source history.
# derived values and diagnostics show the nominal calculation and recursively list their inputs.
# `max_depth` limits that trace.
# reject unknown paths with a name suggestion.
def packing_parameter_explanation(
    cfg: Config,  # cfg = preset (declared units) - resolved device properties, settings and source labels - type Config
    path: str,  # path = key (1) - full device, derived, diagnostic or uncertainty name to inspect - type str scalar
    *,
    max_depth: int = 6,  # max_depth = limit (1) - maximum number of dependency levels to expand - type int scalar
    thermal_hook: Any = 'auto',  # thermal_hook = heat model (1) - auto for the live thermal assembly, None for its parameter-only check or a supplied assembly - type Any
) -> (
    str  # return = explanation (1) - the value, source and traceable calculation for the requested parameter - type str scalar
):
    lines: list[str] = []
    # An uncertainty query asks how a world is drawn rather than how a physical number was calculated.
    if path.startswith("uncertainty."):
        entry = cfg.uncertainty.get(path[len("uncertainty."):])
        # The requested world draw must have a definition in this preset.
        if entry is None:
            # Identify the missing entry before attempting to print its distribution.
            raise ConfigError(f"no uncertainty entry {path!r}")
        # A pinned draw always uses the named alternative, regardless of its sampling weight.
        lines.append(f"{path}: {entry.fields.get("kind")}" + (f", pinned to {entry.pinned}" if entry.pinned is not None else ""))
        # Include the range, weights and evidence fields supplied by this device definition.
        for k, v in entry.fields.items():
            lines.append(f"  {k}: {packing_display_value(v)}")
        lines.append(f"  set in: {', '.join(entry.origin)}")
        # These distribution settings and their file of origin complete the explanation of a world draw.
        return "\n".join(lines)
    leaf = cfg.leaves.get(path)
    # An explicitly supplied physical value has source metadata recorded in the preset.
    if leaf is not None and not leaf.helper_needs_relation:
        key = schema.SCHEMA.get(path)
        # A redundant preset value can be replaced by stronger evidence in the nominal solve.
        if key and any("tolerance_rel" in cfg.relations_cfg.get(name, {}) for name in key.relation):
            nominal = assembly_nominal_diagnostics(cfg, thermal_hook=thermal_hook)
            # A replacement derivation gives the value the simulator actually used alongside the original input.
            if path in nominal.params.derivations:
                packing_derivation_chain(path, cfg, nominal, 0, max_depth, lines, frozenset())
                lines.append("Original preset input")
        lines.append(f"{path} = {packing_display_value(leaf.value)} {helper_unit_label(path)}")
        # Keep the evidence label from before a command-line override when the loader retained it.
        lines.append(f"  provenance: {leaf.provenance}" + (f" (before override: {leaf.base_provenance})"
                                                            if leaf.base_provenance else ""))
        # The hardware generation, study and identifiability metadata explain where this measurement applies.
        for f in ("generation", "source", "range", "note", "textbook", "disagrees", "targets", "residual",
                  "identifiable"):
            v = getattr(leaf, f)
            # Only metadata supplied for this value should appear in the user's explanation.
            if v is not None:
                # Leave source notes readable as prose and format numeric or structured metadata as values.
                lines.append(f"  {f}: {packing_display_value(v) if not isinstance(v, str) else v}")
        # Offline solver artifacts identify the source file, selected field and hash of the imported result.
        if leaf.artefact:
            a = leaf.artefact
            lines.append(f"  artefact: {a.get('file')}:{a.get('key')} sha256 {str(a.get('sha256'))[:12]}... "
                         f"(sidecar {a.get('sidecar')})")
        # Alternatives can carry different physical assumptions and measurements.
        if leaf.alternatives:
            # Print each alternative with its source, in a stable order.
            for n, a in sorted(leaf.alternatives.items()):
                # Identify the alternative selected for the current device.
                mark = " <- selected" if n == leaf.selected_alt else ""
                # An alternative can supply a value directly or select a field from an offline result.
                alternative_value = a.get("value") if "value" in a else a.get("from")
                lines.append(f"  alternative {n}: {packing_display_value(alternative_value)} ({a.get('provenance',
                    leaf.provenance)}){mark}")
        # List inherited files in precedence order so the final value can be traced to its edit location.
        lines.append("  chain: " + " -> ".join(leaf.origin))
        key = schema.SCHEMA.get(path)
        # A relation name connects the supplied value to the quantities it influences.
        if key is not None and key.relation:
            lines.append(f"  member of: {', '.join(key.relation)}")
        # Several world hypotheses can affect a single physical path.
        for n, entry in sorted(cfg.uncertainty.items()):
            # Both direct draws and bundled device hypotheses can replace this input.
            if entry.fields.get("target") == path or (entry.fields.get("kind") == "hypothesis"
                                    and any(path in m for m in _assembly_hypothesis_choices(entry).values())):
                lines.append(f"  varied per world by uncertainty.{n} ({entry.fields.get("kind")})")
        # A per-device manufacturing draw can further perturb the selected value.
        if path in cfg.variation:
            lines.append(f"  varied per device by variation.{path}")
        # The metadata, relationships and variation together describe the supplied property.
        return "\n".join(lines)
    nominal_view = assembly_nominal_diagnostics(cfg, thermal_hook=thermal_hook)
    # A diagnostic is calculated on the nominal device and has its own physical meaning and display units.
    if path in nominal_view.diagnostics:
        v = nominal_view.diagnostics[path]
        lines.append(f"{path} = {packing_display_value(np.asarray(v).ravel())} {DIAGNOSTIC_UNITS.get(path, '')}  "
                     f"[diagnostic; provenance {nominal_view.provenance.get(path)} (weakest input)]")
        # Follow all recorded inputs of the diagnostic back into its evidence chain.
        for i in nominal_view.inputs.get(path, []):
            # Expand only source paths represented by actual parameter or equation records.
            if i in cfg.leaves or i in nominal_view.params.derivations:
                packing_derivation_chain(i, cfg, nominal_view, 1, max_depth, lines, frozenset())
        # The completed diagnostic explanation includes its reference state and contributing inputs.
        return "\n".join(lines)
    # An intermediate value may belong only to the solved device.
    if path in nominal_view.params.derivations:
        packing_derivation_chain(path, cfg, nominal_view, 0, max_depth, lines, frozenset())
        # A known intermediate quantity has a complete explanation even without an explicit preset leaf.
        return "\n".join(lines)
    suggestions = schema.helper_suggest_fields(path)
    # A close field name helps the author correct an unrecognized query.
    raise ConfigError(f"{path!r} is not a leaf, derived quantity or diagnostic of this config"
                      + (f" (did you mean {', '.join(suggestions)}?)" if suggestions else ""))
