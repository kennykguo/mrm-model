# Read the experiment and its parent files, resolve overrides and freeze the inputs used for reproduction.
from __future__ import annotations

import copy
import hashlib
import json
import os
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from mrm.params.config import Config, helper_parse_overrides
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
    cfg: Any
    options: dict
    source: dict
    _cache: dict = field(default_factory=dict, repr=False)

    _input_origins: dict[Path, str] = field(default_factory=dict, repr=False, compare=False)

    # config access
    # the experiment's Config with extra overrides and alternatives (a corner, a sweep point, a controller entry's bindings) - cached.
    def io_load_device_variant(
        self: Experiment,
        overrides: Sequence[str] = (),
        alts: Mapping[str, str] | None = None,
    ):
        if not overrides and not alts:
            return self.cfg
        key = (tuple(overrides), tuple(sorted((alts or {}).items())))
        if key not in self._cache:
            from mrm import params
            src = self.source.get("stripped")
            base_ov = list(self.source.get("param_overrides") or [])
            base_alts = dict(self.source.get("alts") or {})
            base_alts.update(alts or {})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)
                if src is None:
                    raise ExperimentError("this experiment has no source file; corners and sweeps need one")
                self._cache[key] = params.io_load_device(src, overrides=helper_parse_overrides(base_ov + list(overrides)),
                                               alts=base_alts, _input_origins=self._input_origins)
        return self._cache[key]

    # Resolved extension option (the given value or its default).
    def helper_extension_option(
        self: Experiment,
        name: str,
    ) -> Any:
        v = self.options.get(name)
        return _EXTENSION_BY_NAME[name].default if v is None else v

    # core settings
    # a setting of the experiment's config (mrm.params Config.helper_device_value).
    def helper_device_value(
        self: Experiment,
        key: str,
        default: Any = None,
    ) -> Any:
        return self.cfg.helper_device_value(key, default)

    @property
    def helper_experiment_kind(self: Experiment) -> str:
        return str(self.helper_device_value("experiment.kind", "run"))

    @property
    def helper_experiment_name(self: Experiment) -> str:
        return str(self.cfg.name)

    @property
    def helper_experiment_seeds(self: Experiment) -> dict:
        out = {}
        for k in ("device", "uncertainty", "noise", "scenario"):
            out[k] = int(self.helper_device_value(f"experiment.seeds.{k}", 0) or 0)
        return out

    @property
    def helper_batch_size(self: Experiment) -> int:
        return int(self.helper_device_value("experiment.batch", 1) or 1)

    @property
    def helper_monte_carlo_count(self: Experiment) -> int | None:
        v = self.helper_device_value("experiment.n_mc", None)
        return None if v is None else int(v)

    @property
    def helper_duration_s(self: Experiment) -> float | None:
        v = self.helper_device_value("experiment.duration_s", None)
        return None if v is None else float(v)

    # True when the config sets `key` explicitly (not the schema default).
    def validation_contains_input(
        self: Experiment,
        key: str,
    ) -> bool:
        return bool(self.cfg.validation_contains_input(key))

    # experiment.grid with --set experiment.grid.<path>=...
    # overrides merged in (they win).
    @property
    def helper_sweep_grid(self: Experiment) -> dict:
        g = self.cfg.open_values.get("experiment.grid")
        out = dict(g) if isinstance(g, Mapping) else {}
        for k, v in self.cfg.open_values.items():
            if k.startswith("experiment.grid."):
                out[k[len("experiment.grid."):]] = v
        return out

    @property
    def helper_thread_count(self: Experiment) -> int:
        v = self.helper_extension_option("n_threads")
        return int(v) if v else int(os.cpu_count() or 1)

    # sha256 of the resolved config, the resolved extension options and the contents of the corners that the experiment runs (the hash8 of the run directory).
    # the config part is `helper_config_fingerprint_without_options` - the extension keys are hashed once, as resolved options, whether mrm.params validated them or this module stripped them.
    # so the hash of an experiment did not change when the keys moved into the schema, and recorded run directories still rerun.
    # corner files sit outside the config tree, so hash each executed corner's name and alternatives.
    # _helper_hashed_corner_contents covers experiment.corners, named compare/robust corners, and a grid corner axis.
    # without corners, retain the existing hash.
    # an edit of a corner preset changes the hash, and rerun refuses.
    @property
    def helper_experiment_fingerprint(self: Experiment) -> str:
        return self._helper_fingerprint_for_kind()

    # the hash this experiment had under each old name of its kind (`KIND_ALIASES`) - a run directory recorded before the rename still reruns (`rerun`).
    def helper_legacy_fingerprints(self: Experiment) -> list[str]:
        return [self._helper_fingerprint_for_kind(kind_word=old) for old, new in KIND_ALIASES.items() if new == self.helper_experiment_kind]

    # `helper_experiment_fingerprint`, with `kind_word` as experiment.kind when given (`helper_legacy_fingerprints`).
    def _helper_fingerprint_for_kind(
        self: Experiment,
        kind_word: str | None = None,
    ) -> str:
        opts = {k.name: self.helper_extension_option(k.name) for k in EXTENSION_KEYS}
        from mrm.sim.manifest import packing_json_value
        blob_d: dict = {"config": helper_config_fingerprint_without_options(self.cfg, kind_word=kind_word),
                        "options": packing_json_value(opts)}
        from .corners import helper_hashed_corner_contents
        corners = helper_hashed_corner_contents(self)
        if corners:
            blob_d["corner_alts"] = packing_json_value(corners)
        blob = json.dumps(blob_d, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    # every extension option with its default filled in, and whether it was given.
    def helper_resolved_extension_options(self: Experiment) -> dict:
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
    source,
    overrides=None,
    alts=None,
    *,
    corner_files: Mapping[str, str | Path] | None = None,
    options: Mapping | None = None,
) -> Experiment:
    from mrm import params
    from mrm.params.config import _io_find_preset
    from .corners import io_capture_corner_inputs
    # Capture a command-line iterator once so the manifest receives the same overrides as the run.
    replacements = helper_parse_overrides(overrides)
    if isinstance(source, Experiment):
        if not replacements and not alts:
            # An already loaded experiment owns the corner files it has seen. Options may request a different set.
            if options is None and corner_files is None:
                return source
            updated = replace(source, options=validation_run_options({**source.options, **dict(options or {})}),
                              source=dict(source.source), _cache={})
            io_capture_corner_inputs(updated, corner_files)
            return updated
        if source.source.get("path") is None:
            raise ExperimentError("cannot re-load an experiment without a source file")
        ov = list(source.source.get("overrides") or []) + packing_override_arguments(replacements)
        al = dict(source.source.get("alts") or {})
        al.update(dict(alts or {}))
        return io_load_experiment(source.source["path"], ov, al, corner_files=corner_files, options=options)
    if isinstance(source, Config):
        if replacements or alts:
            raise ExperimentError("pass a file path to apply overrides; a Config is already resolved")
        return assembly_experiment_from_config(source, options)
    if isinstance(source, Mapping):
        raise ExperimentError("an experiment needs a file (extends: and run reproduction); write the mapping to a "
                              "YAML file")
    path = _io_find_preset(source)
    stripped, ext, inputs = io_prepare_experiment_inputs(path)
    plain, ext_ov = packing_routed_overrides(replacements)
    alts_d = {}
    if alts:
        from mrm.params.config import _helper_parse_alternatives
        alts_d = _helper_parse_alternatives(alts)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        cfg = params.io_load_device(stripped, overrides=helper_parse_overrides(plain), alts=alts_d,
                                    _input_origins=inputs.origins)
    opts = packing_device_run_options(cfg)
    for k, v in ext.items():
        opts[k] = v
    for k, v in ext_ov.items():
        if isinstance(v, dict) and isinstance(opts.get(k), dict):
            merged = dict(opts[k])
            merged.update(v)
            opts[k] = merged
        else:
            opts[k] = v
    resolved = validation_run_options({**opts, **dict(options or {})})
    exp = Experiment(cfg=cfg, options=resolved,
                     source={"path": str(path), "stripped": str(stripped), "overrides": packing_override_arguments(
                         replacements), "param_overrides": plain, "alts": dict(alts_d), "chain": inputs.chain,
                         "input_copies": inputs.copies}, _input_origins=inputs.origins)
    io_capture_corner_inputs(exp, corner_files)
    return exp


# an Experiment from a loaded Config (`mrm.io_run_experiment(mrm.params.io_load_device('exp.yaml'))` - extension options from `options` or their defaults).
# Corners and sweeps reload the config's last file with its applied overrides and alternatives.
def assembly_experiment_from_config(
    cfg,
    options: Mapping | None = None,
) -> Experiment:
    opts = validation_run_options({**packing_device_run_options(cfg), **dict(options or {})})
    src: dict = {"path": None, "stripped": None, "overrides": [], "param_overrides": [],
                 "alts": dict(getattr(cfg, "alts_applied", {}) or {}), "chain": []}
    files = [f for f in getattr(cfg, "files", []) if f and not f.startswith("<")]
    origins = {}
    if files:
        from mrm.params.config import _io_find_preset
        try:
            last = _io_find_preset(files[-1])
        except Exception:                                       # noqa: BLE001
            last = None
        if last is not None and last.exists():
            ov = packing_override_arguments(getattr(cfg, "overrides_applied", {}) or {})
            stripped, ext, inputs = io_prepare_experiment_inputs(last)
            if ext:
                raise ExperimentError(f"{last} uses experiment extension keys; load it with "
                                      f"mrm.sim.experiment.io_load_experiment (or mrm.io_run_experiment(path))")
            src.update(path=str(last), stripped=str(stripped), overrides=ov, param_overrides=ov, chain=inputs.chain,
                       input_copies=inputs.copies)
            origins = inputs.origins
    exp = Experiment(cfg=cfg, options=opts, source=src, _input_origins=origins)
    from .corners import io_capture_corner_inputs
    io_capture_corner_inputs(exp)
    return exp


# hash the resolved config without the keys in `EXTENSION_KEYS`.
# use the Config.helper_device_fingerprint serialization.
# Extension options enter Experiment.helper_experiment_fingerprint separately, so they count once.
# this also preserves hashes from run directories made before these keys entered mrm/params/schema.py.
# `kind_word` substitutes an old experiment.kind name for Experiment.helper_legacy_fingerprints.
def helper_config_fingerprint_without_options(
    cfg,
    *,
    kind_word: str | None = None,
) -> str:
    tree = copy.deepcopy(cfg.packing_device_tree())
    sec = tree.get("experiment")
    if kind_word is not None and isinstance(sec, dict) and "kind" in sec:
        sec["kind"] = kind_word
    if isinstance(sec, dict):
        for k in EXTENSION_KEYS:
            sec.pop(k.name, None)
        if not sec:
            tree.pop("experiment")
    return hashlib.sha256(json.dumps(tree, sort_keys=True, default=str).encode()).hexdigest()
