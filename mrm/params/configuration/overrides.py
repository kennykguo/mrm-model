# Apply the experiment author's final changes to physical inputs, device variation and run settings.
from __future__ import annotations

from typing import Any

from mrm.core.options import assembly_option_override

from mrm.params import schema
from mrm.params.configuration.choices import _assembly_hypothesis_choices
from mrm.params.configuration.definitions import _VARIATION_FIELDS
from mrm.params.configuration.pins import _assembly_hold_overridden_leaf, _assembly_restrict_world_choices
from mrm.params.configuration.records import Config, Leaf, VariationEntry


# apply a final value to an entry field, open value, physical leaf, or setting.
# match entry names from longest to shortest because names can contain dots.
# tag physical values as overrides and hold them across world draws.
def _assembly_apply_override(
    cfg: Config,  # cfg = device (mixed units) - resolved device whose inputs and selection history are being assembled - type Config
    path: str,  # path = key (1) - dotted name of the input or uncertainty entry in the preset - type str scalar
    v: Any,  # v = replacement (input units) - value given in the units of the device field - type Any
    errs: list[str],  # errs = problems (1) - destination for diagnostics across the whole device - type list[str]
) -> (
    None  # return = None - update the resolved device and record any inconsistent selections - type None
):
    # An uncertainty override changes a property of the distribution before any draws are made.
    if path.startswith("uncertainty."):
        rest = path[len("uncertainty."):]
        # Prefer the longest name because an entry name can itself contain dots.
        for entry_name in sorted(cfg.uncertainty, key=len, reverse=True):
            # The separator prevents matching a different entry whose name merely shares a prefix.
            if rest.startswith(entry_name + "."):
                # Remove the entry name and its separator, preserving dots within the field path.
                field_path = rest[len(entry_name) + 1:]
                cfg.uncertainty[entry_name].fields[field_path] = v
                cfg.uncertainty[entry_name].origin.append(f"override {field_path}={v!r}")
                cfg.overrides_applied[path] = v
                # The matching entry owns the whole remaining field path.
                return
        errs.append(f"override {path!r}: no uncertainty entry; known: {sorted(cfg.uncertainty)}")
        # An unrecognized distribution has no physical target to modify.
        return
    # Variation entries describe manufacturing spread around each realized world.
    if path.startswith("variation."):
        rest = path[len("variation."):]
        # Geometry spread is nested by dimension and can affect several physical inputs.
        if rest.startswith("geometry."):
            parts = rest.split(".")[1:]
            # A new geometry entry starts with an empty mapping and can be filled by several overrides.
            node = cfg.geometry if cfg.geometry is not None else {}
            cfg.geometry = node
            # Follow the geometry keys to the exact parameter of the fabrication error.
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = v
            cfg.overrides_applied[path] = v
            # A geometry override has no separate path-keyed variation entry.
            return
        # Use the longest matching physical key to find an existing variation declaration.
        for variation_path in sorted(cfg.variation, key=len, reverse=True):
            # A field following that key modifies the existing device-variation record.
            if rest.startswith(variation_path + "."):
                # The suffix after this complete device path names the spread field to change.
                field_name = rest[len(variation_path) + 1:]
                cfg.variation[variation_path].fields[field_name] = v
                cfg.variation[variation_path].origin.append(f"override {field_name}={v!r}")
                cfg.overrides_applied[path] = v
                # The resolved record already contains the replacement for this spread.
                return
        field_path = rest.rsplit(".", 1)
        # A recognized variation field can introduce a spread for a previously unvaried input.
        if len(field_path) == 2 and field_path[1] in _VARIATION_FIELDS:
            cfg.variation[field_path[0]] = VariationEntry(field_path[0], {field_path[1]: v,
                "provenance": "override"}, ["override"])
            cfg.overrides_applied[path] = v
            # The new declaration will receive the same validation as an inherited one.
            return
        errs.append(f"override {path!r}: not a variation entry field")
        # An unknown variation field cannot define a device distribution.
        return
    key = schema.SCHEMA.get(path)
    # Open maps accept application-specific data such as controller template parameters.
    if schema.helper_is_open_field(path):
        # A later assignment to a whole group replaces any earlier dotted overrides below that group.
        remaining = {key: value for key, value in cfg.open_values.items() if not key.startswith(path + ".")}
        # Native storage uses full schema paths. Update an existing parent mapping without mutating the preset.
        parent = next((root for root in schema.OPEN_PREFIXES if path.startswith(root + ".") and root in remaining), None)
        if parent is None:
            # A new standalone open value retains its original address in the run record.
            remaining[path] = v
        else:
            # Dotted overrides beneath a declared map must also reach callers that read the entire map.
            try:
                # Strip the parent's name and its separator before updating the child inside that map.
                remaining[parent] = assembly_option_override(remaining[parent], path[len(parent) + 1:], v)
            except (TypeError, ValueError) as error:
                # A scalar parent cannot contain the requested option. Preserve its original value and report the conflict.
                errs.append(f"override {path!r}: {error}")
                # The invalid override must not become part of the experiment record.
                return
        cfg.open_values = remaining
        cfg.overrides_applied[path] = v
        # An open-map value has no separate physical or schema setting to update.
        return
    # A physical or fixed setting outside the schema cannot enter the device.
    if key is None:
        msg = schema.DELETED.get(path)
        # Removed settings carry an explanation of their replacement.
        if msg:
            errs.append(f"override {path!r}: {msg}")
        else:
            # For an unfamiliar path, suggest nearby names from the current schema.
            suggestions = schema.helper_suggest_fields(path)
            # A nearby valid key makes it possible to correct a mistyped experiment setting.
            errs.append(f"override {path!r}: unknown key" + (f" (did you mean {', '.join(suggestions)}?)" if suggestions else ""))
        # Leave unknown keys out of the resolved experiment.
        return
    # Physical overrides replace the evidence status of the value the plant will use.
    if key.physical:
        leaf = cfg.leaves.get(path)
        # Both the mapping form and a direct scalar can supply the replacement value.
        value = v["value"] if isinstance(v, dict) and "value" in v else v
        # A newly added physical input begins its history with this explicit override.
        if leaf is None:
            cfg.leaves[path] = Leaf(path=path, value=value, provenance="override", origin=["override"])
        else:
            # Keep the old value and evidence label in the history of an existing input.
            leaf.base_provenance = leaf.base_provenance or leaf.provenance
            leaf.origin.append(f"override (was {leaf.value!r}, {leaf.provenance})")
            leaf.value = value
            leaf.provenance = "override"
            # A user-supplied value no longer comes from the previous named alternative or solver file.
            leaf.selected_alt = None
            leaf.artefact = None
        _assembly_hold_overridden_leaf(cfg, path)
    else:
        # A plain run setting has a value without a physical evidence record.
        cfg.settings[path] = v
        # A switch that varies by world must remain consistent with discrete hypotheses.
        if key.per_world:
            # keep choices that agree with the user's switch value.
            # if none agree, use the nominal hypothesis for its other leaves and preserve this switch override.
            for entry in cfg.uncertainty.values():
                # Numeric distributions cannot assign switch choices.
                if entry.fields.get("kind") != "hypothesis":
                    continue
                choice_map = _assembly_hypothesis_choices(entry)
                touching = {c: m[path] for c, m in choice_map.items() if path in m}
                # Hypotheses that never assign this switch need no restriction.
                if not touching:
                    continue
                matching_choices = [c for c, a in touching.items() if a == v]
                # The same world must satisfy any physical alternatives already selected.
                if matching_choices:
                    _assembly_restrict_world_choices(entry, matching_choices, f"{path}={v!r}", errs)
                else:
                    # If no choice matches, keep the user’s switch and use nominal settings for the other members.
                    cfg.warnings.append(f"override {path}={v!r} is not a choice of hypothesis "
                                        f"uncertainty.{entry.name}; the hypothesis is pinned to its nominal and "
                                        f"{path} keeps the override")
                    # Remember the overridden member so realization cannot undo the explicit switch.
                    entry.pinned = entry.fields.get("nominal")
                    override_paths = sorted(set(entry.fields.get("_override_paths", [])) | {path})
                    entry.fields = dict(entry.fields, _override_paths=override_paths)
    cfg.overrides_applied[path] = v
