# Read the experiment and its parent files, resolve overrides and freeze the inputs used for reproduction.
from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from mrm.params.config import Config, _helper_parse_alternatives, helper_parse_overrides
from mrm.sim.experiments.source_files import io_prepare_experiment_inputs
from mrm.sim.experiments.overrides import packing_override_arguments, packing_routed_overrides
from mrm.sim.experiments.options import packing_device_run_options, validation_run_options
from mrm.sim.experiments.settings import (
    _EXTENSION_BY_NAME,
    EXTENSION_KEYS,
    KIND_ALIASES,
    ExperimentError,
)


# hold the resolved config, validated options and input provenance.
# `source` records the original path, stripped temporary path, overrides, alternatives and parent hash chain.
# copied inputs are captured when the experiment loads.
# `_cache` holds configs for corners and sweep points.
@dataclass
class Experiment:
    cfg: Config
    options: dict
    source: dict
    _cache: dict = field(default_factory=dict, repr=False)

    record_replay: bool = False
    _input_origins: dict[Path, str] = field(default_factory=dict, repr=False, compare=False)

    # config access
    # the experiment's Config with extra overrides and alternatives (a corner, a sweep point, a controller entry's bindings) - cached.
    def io_load_device_variant(
        self: Experiment,  # self = experiment (1) - loaded experiment whose stripped entry file, overrides and alternatives are reused - type Experiment
        overrides: Sequence[str] = (),  # overrides = arguments (field units) - extra path=value replacements for one corner, sweep point or controller entry - type Sequence[str]
        alts: Mapping[str, str] | None = None,  # alts = choices (1) - extra alternative name for each config path, applied over the experiment's own - type Mapping[str, str] | None
    ) -> (
        Config  # return = device (mixed units) - the experiment's own Config, or a cached reload with the extra inputs - type Config
    ):
        # With no extra inputs the experiment's own resolved device already answers the request.
        if not overrides and not alts:
            return self.cfg
        # Sort the alternatives so the same request in another order shares one cache entry.
        key = (tuple(overrides), tuple(sorted((alts or {}).items())))
        # Reload once per distinct request and reuse the cached device afterwards.
        if key not in self._cache:
            from mrm import params
            src = self.source.get("stripped")
            base_ov = list(self.source.get("param_overrides") or [])
            # The extra alternatives replace the experiment's own choice for the same path.
            base_alts = dict(self.source.get("alts") or {})
            base_alts.update(alts or {})
            # A device built from a Config alone has no stripped entry file to reload.
            if src is None:
                raise ExperimentError("this experiment has no source file; corners and sweeps need one")
            # The extra overrides follow the experiment's own, so they win for a repeated path.
            self._cache[key] = params.io_load_device(src, overrides=helper_parse_overrides(base_ov + list(overrides)),
                                           alts=base_alts, _input_origins=self._input_origins)
        return self._cache[key]

    # Resolved extension option (the given value or its default).
    def helper_extension_option(
        self: Experiment,  # self = experiment (1) - loaded experiment holding the validated run options - type Experiment
        name: str,  # name = option (1) - extension key such as n_threads, corners or histogram - type str scalar
    ) -> (
        Any  # return = value (option units) - value given for this run, or the registered default when unset - type Any
    ):
        v = self.options.get(name)
        # An omitted option and an explicit null both select the registered default.
        return _EXTENSION_BY_NAME[name].default if v is None else v

    # core settings
    # a setting of the experiment's config (mrm.params Config.helper_device_value).
    def helper_device_value(
        self: Experiment,  # self = experiment (1) - loaded experiment whose resolved device is queried - type Experiment
        key: str,  # key = path (1) - dotted device input name in the preset - type str scalar
        default: Any = None,  # default = fallback (requested units) - value supplied by the caller for a missing input - type Any
    ) -> (
        Any  # return = value (preset units) - selected physical input, setting, open subtree or fallback - type Any
    ):
        return self.cfg.helper_device_value(key, default)

    # the protocol named by experiment.kind, such as run, sweep, mc or compare.
    @property
    def helper_experiment_kind(
        self: Experiment,  # self = experiment (1) - loaded experiment whose device holds the protocol setting - type Experiment
    ) -> (
        str  # return = kind (1) - protocol name from KINDS that selects the runner - type str scalar
    ):
        # A device without a protocol setting is treated as a single run.
        return str(self.helper_device_value("experiment.kind", "run"))

    # the experiment name written to progress lines, the manifest and metrics.json.
    @property
    def helper_experiment_name(
        self: Experiment,  # self = experiment (1) - loaded experiment whose Config carries the name - type Experiment
    ) -> (
        str  # return = name (1) - Config name taken from meta.name or the file stem - type str scalar
    ):
        # The run records store the name as text.
        return str(self.cfg.name)

    # the four random seed streams of the experiment, with zero for an unset seed.
    @property
    def helper_experiment_seeds(
        self: Experiment,  # self = experiment (1) - loaded experiment whose device holds experiment.seeds - type Experiment
    ) -> (
        dict  # return = seeds (1) - integer seed for the device, uncertainty, noise and scenario streams - type dict
    ):
        out = {}
        # Report every stream so the manifest lists all four seeds, including unset ones as zero.
        for k in ("device", "uncertainty", "noise", "scenario"):
            out[k] = int(self.helper_device_value(f"experiment.seeds.{k}", 0) or 0)
        return out

    # the number of worlds simulated together in each case.
    @property
    def helper_batch_size(
        self: Experiment,  # self = experiment (1) - loaded experiment whose device holds experiment.batch - type Experiment
    ) -> (
        int  # return = worlds (1) - number of devices simulated together in one case - type int scalar
    ):
        # An unset or empty batch simulates one world.
        return int(self.helper_device_value("experiment.batch", 1) or 1)

    # the requested Monte Carlo population size, or None when the file omits it.
    @property
    def helper_monte_carlo_count(
        self: Experiment,  # self = experiment (1) - loaded experiment whose device holds experiment.n_mc - type Experiment
    ) -> (
        int | None  # return = worlds (1) - number of sampled devices, or None when the protocol chooses its own size - type int | None
    ):
        v = self.helper_device_value("experiment.n_mc", None)
        # An omitted count stays None so the case planner can apply the protocol's default population size.
        return None if v is None else int(v)

    # the requested experiment length in seconds, or None when the file omits it.
    @property
    def helper_duration_s(
        self: Experiment,  # self = experiment (1) - loaded experiment whose device holds experiment.duration_s - type Experiment
    ) -> (
        float | None  # return = duration (s) - explicit experiment length, or None to follow the scenario's declared end - type float | None
    ):
        v = self.helper_device_value("experiment.duration_s", None)
        # Leave an omitted duration unset so the case planner can use the scenario’s end time.
        return None if v is None else float(v)

    # True when the config sets `key` explicitly (not the schema default).
    def validation_contains_input(
        self: Experiment,  # self = experiment (1) - loaded experiment whose resolved device is queried - type Experiment
        key: str,  # key = path (1) - dotted device input name in the preset - type str scalar
    ) -> (
        bool  # return = present (1) - whether the input has an explicit declaration in this device - type bool scalar
    ):
        # The device answers from its explicit declarations, so a schema default reads as absent.
        return bool(self.cfg.validation_contains_input(key))

    # experiment.grid with --set experiment.grid.<path>=...
    # overrides merged in (they win).
    @property
    def helper_sweep_grid(
        self: Experiment,  # self = experiment (1) - loaded experiment whose device holds the sweep grid - type Experiment
    ) -> (
        dict  # return = grid (declared units) - list of values for each swept device path or corner axis - type dict
    ):
        g = self.cfg.open_values.get("experiment.grid")
        # Start from the file's grid mapping, or from no axes when the file gives none.
        out = dict(g) if isinstance(g, Mapping) else {}
        # A dotted override names one axis below experiment.grid and replaces the file's values for it.
        for k, v in self.cfg.open_values.items():
            # Other open values belong to settings outside the sweep grid.
            if k.startswith("experiment.grid."):
                out[k[len("experiment.grid."):]] = v
        return out

    # the number of kernel worker threads used by each case.
    @property
    def helper_thread_count(
        self: Experiment,  # self = experiment (1) - loaded experiment holding the n_threads option - type Experiment
    ) -> (
        int  # return = threads (1) - kernel worker threads, defaulting to the processor count - type int scalar
    ):
        v = self.helper_extension_option("n_threads")
        # An unset count uses every processor, or one when Python cannot report the processor count.
        return int(v) if v else int(os.cpu_count() or 1)

    # sha256 of the resolved config, the resolved extension options and the contents of the corners that the experiment runs (the hash8 of the run directory).
    # the config part is `helper_config_fingerprint_without_options` - the extension keys are hashed once, as resolved options, whether mrm.params validated them or this module stripped them.
    # so the hash of an experiment did not change when the keys moved into the schema, and recorded run directories still rerun.
    # corner files sit outside the config tree, so hash each executed corner's name and alternatives.
    # _helper_hashed_corner_contents covers experiment.corners, named compare/robust corners, and a grid corner axis.
    # without corners, retain the existing hash.
    # an edit of a corner preset changes the hash, and rerun refuses.
    @property
    def helper_experiment_fingerprint(
        self: Experiment,  # self = experiment (1) - loaded experiment with resolved device, options and corner choices - type Experiment
    ) -> (
        str  # return = digest (1) - hexadecimal SHA-256 of the experiment inputs - type str scalar
    ):
        return self._helper_fingerprint_for_kind()

    # the hash this experiment had under each old name of its kind (`KIND_ALIASES`) - a run directory recorded before the rename still reruns (`rerun`).
    def helper_legacy_fingerprints(
        self: Experiment,  # self = experiment (1) - loaded experiment whose current kind may have retired names - type Experiment
    ) -> (
        list[str]  # return = digests (1) - hexadecimal SHA-256 computed with each retired name of this kind - type list[str]
    ):
        return [self._helper_fingerprint_for_kind(kind_word=old) for old, new in KIND_ALIASES.items() if new == self.helper_experiment_kind]

    # `helper_experiment_fingerprint`, with `kind_word` as experiment.kind when given (`helper_legacy_fingerprints`).
    def _helper_fingerprint_for_kind(
        self: Experiment,  # self = experiment (1) - loaded experiment with resolved device, options and corner choices - type Experiment
        kind_word: str | None = None,  # kind_word = name (1) - retired experiment.kind word hashed in place of the current kind, or None to keep it - type str | None
    ) -> (
        str  # return = digest (1) - hexadecimal SHA-256 of the config, resolved options and corner alternatives - type str scalar
    ):
        # Hash each extension option at its resolved value, so an omitted option matches its stated default.
        opts = {k.name: self.helper_extension_option(k.name) for k in EXTENSION_KEYS}
        from mrm.sim.manifest import packing_json_value
        blob_d: dict = {"config": helper_config_fingerprint_without_options(self.cfg, kind_word=kind_word),
                        "options": packing_json_value(opts)}
        # Versioned exports promise different records even when the physical inputs match.
        if self.source.get("formats"):
            blob_d["formats"] = {k: self.source["formats"][k] for k in ("setup_version", "export_version")}
        from .corners import helper_hashed_corner_contents
        corners = helper_hashed_corner_contents(self)
        # Without corners the field is omitted, so the existing hash is retained.
        if corners:
            blob_d["corner_alts"] = packing_json_value(corners)
        # Sorted keys keep dictionary insertion order from changing an otherwise identical experiment's hash.
        blob = json.dumps(blob_d, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    # every extension option with its default filled in, and whether it was given.
    def helper_resolved_extension_options(
        self: Experiment,  # self = experiment (1) - loaded experiment holding the validated run options - type Experiment
    ) -> (
        dict  # return = options (option units) - resolved value and given flag for each extension key - type dict
    ):
        return {k.name: {"value": self.helper_extension_option(k.name), "given": self.options.get(k.name) is not None}
                for k in EXTENSION_KEYS}


# load a YAML path, preset name, Config or Experiment as an Experiment.
# `overrides` accepts {path: value} or ["path=value", ...].
# Extension paths set experiment options.
# Other paths go to mrm.params.
# `alts` maps config paths to alternatives.
# `corner_files` maps a recorded corner name or path to its copied file for `rerun`.
# Extra overrides and alternatives reload an existing Experiment.
def io_load_experiment(
    source: str | Path | Config | Experiment,  # source = input (1) - YAML path, preset name, resolved Config or loaded Experiment; a parsed mapping is refused - type str | Path | Config | Experiment
    overrides: Mapping[str, Any] | Iterable[str] | None = None,  # overrides = replacements (field units) - {path: value} mapping or path=value arguments, read once even from a one-pass iterator - type Mapping[str, Any] | Iterable[str] | None
    alts: Mapping[str, str] | Iterable[str] | None = None,  # alts = choices (1) - alternative name per config path as a mapping or path=name arguments - type Mapping[str, str] | Iterable[str] | None
    *,
    corner_files: Mapping[str, str | Path] | None = None,  # corner_files = files (1) - copied corner file keyed by its recorded corner name or path, supplied by a rerun - type Mapping[str, str | Path] | None
    options: Mapping | None = None,  # options = settings (option units) - extension options from Python that take precedence over the file, such as {"n_threads": 4} - type Mapping | None
) -> (
    Experiment  # return = experiment (1) - resolved device, validated options and captured input copies - type Experiment
):
    from mrm import params
    from mrm.params.config import _io_find_preset
    from .corners import io_capture_corner_inputs
    # Capture a command-line iterator once so the manifest receives the same overrides as the run.
    replacements = helper_parse_overrides(overrides)
    choices = _helper_parse_alternatives(alts)
    # A loaded Experiment already holds a resolved device and the input copies captured when it loaded.
    if isinstance(source, Experiment):
        # Without new device inputs the loaded device can be reused.
        if not replacements and not choices:
            # An already loaded experiment owns the corner files it has seen. Options may request a different set.
            if options is None and corner_files is None:
                return source
            updated = replace(source, options=validation_run_options({**source.options, **dict(options or {})}),
                              source=dict(source.source), _cache={})
            io_capture_corner_inputs(updated, corner_files)
            # The copy carries the merged options and its own corner selection, leaving the original unchanged.
            return updated
        # New overrides or alternatives need the original file because the loaded device is already resolved.
        if source.source.get("path") is None:
            raise ExperimentError("cannot re-load an experiment without a source file")
        # Append the new overrides after the recorded ones, so the new value wins for a repeated path.
        ov = list(source.source.get("overrides") or []) + packing_override_arguments(replacements)
        al = dict(source.source.get("alts") or {})
        al.update(choices)
        # Load the combined request from the original file as a new experiment.
        return io_load_experiment(source.source["path"], ov, al, corner_files=corner_files, options=options)
    # A Config has already applied its overrides and alternatives.
    if isinstance(source, Config):
        # Only a file can be reloaded with further overrides or alternatives.
        if replacements or choices:
            raise ExperimentError("pass a file path to apply overrides; a Config is already resolved")
        # Wrap the resolved device with its extension options.
        return assembly_experiment_from_config(source, options)
    # A parsed mapping has no file for parent references or for the copy a rerun needs.
    if isinstance(source, Mapping):
        raise ExperimentError("an experiment needs a file (extends: and run reproduction); write the mapping to a "
                              "YAML file")
    # Any other source names a preset or YAML file. Separate its extension keys and capture its input copies.
    path = _io_find_preset(source)
    stripped, ext, inputs = io_prepare_experiment_inputs(path)
    plain, ext_ov = packing_routed_overrides(replacements)
    cfg = params.io_load_device(stripped, overrides=helper_parse_overrides(plain), alts=choices,
                                _input_origins=inputs.origins)
    opts = packing_device_run_options(cfg)
    # Extension keys written in the file replace the options read from the device.
    for k, v in ext.items():
        opts[k] = v
    # Extension overrides from the caller then replace the file's values.
    for k, v in ext_ov.items():
        # A nested override such as one field of self_reference keeps the file's other fields.
        if isinstance(v, dict) and isinstance(opts.get(k), dict):
            merged = dict(opts[k])
            merged.update(v)
            opts[k] = merged
        else:
            # A whole option, or a mapping replacing a non-mapping value, replaces the earlier value outright.
            opts[k] = v
    # Options passed from Python take precedence over the file and the overrides.
    resolved = validation_run_options({**opts, **dict(options or {})})
    exp = Experiment(cfg=cfg, options=resolved,
                     source={"path": str(path), "stripped": str(stripped), "overrides": packing_override_arguments(
                         replacements), "param_overrides": plain, "alts": dict(choices), "chain": inputs.chain,
                         "input_copies": inputs.copies, "formats": inputs.formats}, _input_origins=inputs.origins)
    io_capture_corner_inputs(exp, corner_files)
    return exp


# an Experiment from a loaded Config (`mrm.io_run_experiment(mrm.params.io_load_device('exp.yaml'))` - extension options from `options` or their defaults).
# Corners and sweeps reload the config's last file with its applied overrides and alternatives.
def assembly_experiment_from_config(
    cfg: Config,  # cfg = device (mixed units) - resolved device loaded by mrm.params with its applied overrides and alternatives - type Config
    options: Mapping | None = None,  # options = settings (option units) - extension options from Python that take precedence over those in the device - type Mapping | None
) -> (
    Experiment  # return = experiment (1) - wrapper whose source names the config's last file when that file can still be read - type Experiment
):
    opts = validation_run_options({**packing_device_run_options(cfg), **dict(options or {})})
    src: dict = {"path": None, "stripped": None, "overrides": [], "param_overrides": [],
                 "alts": dict(getattr(cfg, "alts_applied", {}) or {}), "chain": []}
    # Skip placeholder names such as <mapping>, which mark a device that was not read from a file.
    files = [f for f in getattr(cfg, "files", []) if f and not f.startswith("<")]
    origins = {}
    # Without a source file the experiment has nothing to reload for corners and sweeps.
    if files:
        from mrm.params.config import _io_find_preset
        # Corners and sweeps reload the config's last file.
        try:
            last = _io_find_preset(files[-1])
        except Exception:                                       # noqa: BLE001
            # A file that cannot be located leaves the experiment without a reloadable source.
            last = None
        # Record the file as the source only when it can still be read.
        if last is not None and last.exists():
            ov = packing_override_arguments(getattr(cfg, "overrides_applied", {}) or {})
            stripped, ext, inputs = io_prepare_experiment_inputs(last)
            # A file with extension keys must go through io_load_experiment, which routes those keys to the run options.
            if ext:
                raise ExperimentError(f"{last} uses experiment extension keys; load it with "
                                      f"mrm.sim.experiment.io_load_experiment (or mrm.io_run_experiment(path))")
            src.update(path=str(last), stripped=str(stripped), overrides=ov, param_overrides=ov, chain=inputs.chain,
                       input_copies=inputs.copies, formats=inputs.formats)
            origins = inputs.origins
    exp = Experiment(cfg=cfg, options=opts, source=src, _input_origins=origins)
    # Capture the selected corner files now so planning, hashing and reruns use the same inputs.
    from .corners import io_capture_corner_inputs
    io_capture_corner_inputs(exp)
    return exp


# hash the resolved config without the keys in `EXTENSION_KEYS`.
# use the Config.helper_device_fingerprint serialization.
# Extension options enter Experiment.helper_experiment_fingerprint separately, so they count once.
# this also preserves hashes from run directories made before these keys entered mrm/params/schema.py.
# `kind_word` substitutes an old experiment.kind name for Experiment.helper_legacy_fingerprints.
def helper_config_fingerprint_without_options(
    cfg: Config,  # cfg = device (mixed units) - resolved device whose plain tree is hashed - type Config
    *,
    kind_word: str | None = None,  # kind_word = name (1) - retired experiment.kind word hashed in place of the current kind, or None to keep it - type str | None
) -> (
    str  # return = digest (1) - hexadecimal SHA-256 of the device tree without extension options - type str scalar
):
    tree = copy.deepcopy(cfg.packing_device_tree())
    sec = tree.get("experiment")
    # A retired kind name reproduces the hash recorded before the rename.
    if kind_word is not None and isinstance(sec, dict) and "kind" in sec:
        sec["kind"] = kind_word
    # Extension options enter the experiment hash separately, so they are removed here.
    if isinstance(sec, dict):
        # Remove each extension key whether or not the file declared it.
        for k in EXTENSION_KEYS:
            sec.pop(k.name, None)
        # An emptied section is dropped so the tree matches a config that never had one.
        if not sec:
            tree.pop("experiment")
    return hashlib.sha256(json.dumps(tree, sort_keys=True, default=str).encode()).hexdigest()
