# Read the experiment and its parent files, resolve overrides and freeze the inputs used for reproduction.
from __future__ import annotations

import copy
import hashlib
import json
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from mrm.params.config import Config, helper_parse_overrides
from mrm.sim.experiments.source_files import helper_is_shipped_preset, helper_unique_input_name, io_prepare_experiment_inputs
from mrm.sim.experiments.overrides import packing_override_arguments, packing_routed_overrides
from mrm.sim.experiments.options import packing_device_run_options, validation_run_options
from mrm.sim.experiments.settings import (
    _EXTENSION_BY_NAME,
    EXTENSION_KEYS,
    KIND_ALIASES,
    NAMED_CORNERS,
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
        corners = _helper_hashed_corner_contents(self)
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
) -> Experiment:
    from mrm import params
    from mrm.params.config import _io_find_preset
    # Capture a command-line iterator once so the manifest receives the same overrides as the run.
    replacements = helper_parse_overrides(overrides)
    if isinstance(source, Experiment):
        if not replacements and not alts:
            return source
        if source.source.get("path") is None:
            raise ExperimentError("cannot re-load an experiment without a source file")
        ov = list(source.source.get("overrides") or []) + packing_override_arguments(replacements)
        al = dict(source.source.get("alts") or {})
        al.update(dict(alts or {}))
        return io_load_experiment(source.source["path"], ov, al)
    if isinstance(source, Config):
        if replacements or alts:
            raise ExperimentError("pass a file path to apply overrides; a Config is already resolved")
        return assembly_experiment_from_config(source)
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
    options = validation_run_options(opts)
    exp = Experiment(cfg=cfg, options=options,
                     source={"path": str(path), "stripped": str(stripped), "overrides": packing_override_arguments(
                         replacements), "param_overrides": plain, "alts": dict(alts_d), "chain": inputs.chain,
                         "input_copies": inputs.copies}, _input_origins=inputs.origins)
    _io_snapshot_corner_files(exp, corner_files)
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
    if src.get("path"):
        _io_snapshot_corner_files(exp)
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


# the parsed YAML of a corner file (preset or path).
def _io_read_corner_file(path) -> dict:
    import yaml
    return yaml.safe_load(Path(path).read_text()) or {}


# return the original path and parsed YAML for a corner.
# read non-preset files from the snapshot taken at load time.
# read presets from their current files.
def _io_read_corner_source(
    exp: Experiment,
    given: str,
) -> tuple[
    Path,
    dict,
]:
    import yaml
    snap = (exp.source.get("corner_copies") or {}).get(str(given))
    if snap is not None:
        return (
            Path(snap["original"]),
            yaml.safe_load(snap["text"]) or {},
        )
    from mrm.params.config import _io_find_preset
    p = _io_find_preset(str(given))
    return (
        p,
        _io_read_corner_file(p),
    )


# every corner given by name or path (experiment.corners, a grid `corner` axis), in order.
def _helper_corner_references(exp: Experiment) -> list[str]:
    out = [str(it) for it in (exp.helper_extension_option("corners") or []) if not isinstance(it, Mapping)]
    g = exp.helper_sweep_grid.get("corner")
    if isinstance(g, (list, tuple)):
        out += [str(v) for v in g if not isinstance(v, Mapping)]
    return list(dict.fromkeys(out))


# snapshot non-preset corner files so the run directory can reproduce them elsewhere.
# fill exp.source['corner_copies'] and add an inputs/ entry `_corner_<i>_<name>` for each file.
# Take copies now so edits during a run cannot change its inputs.
# `corner_files` redirects recorded names to rerun copies.
def _io_snapshot_corner_files(
    exp: Experiment,
    corner_files: Mapping[str, str | Path] | None = None,
) -> None:
    from mrm.params.config import _io_find_preset
    copies = exp.source.setdefault("input_copies", [])
    snaps = exp.source.setdefault("corner_copies", {})
    for given in _helper_corner_references(exp):
        if given in snaps:
            continue
        src = (corner_files or {}).get(given)
        try:
            p = Path(src) if src is not None else _io_find_preset(given)
        except Exception:                                       # noqa: BLE001 - _helper_experiment_corners reports a missing corner
            continue
        if src is None and helper_is_shipped_preset(p):
            continue
        raw = p.read_bytes()
        name = helper_unique_input_name(f"_corner_{len(copies)}_{p.name}", copies)
        c = {"name": name, "text": raw.decode(), "original": str(p.resolve()),
             "sha256": hashlib.sha256(raw).hexdigest(), "corner": given}
        copies.append(c)
        snaps[given] = c


# (name, alts) of one experiment.corners item - a {name, alts} mapping, a corner preset name or a corner file.
def _helper_corner_name_and_alts(
    exp: Experiment,
    it,
) -> tuple[
    str,
    dict,
]:
    if isinstance(it, Mapping):
        if "name" not in it or "alts" not in it:
            raise ExperimentError(f"corner {it!r}: needs name and alts")
        return (
            str(it["name"]),
            dict(it["alts"]),
        )
    p, data = _io_read_corner_source(exp, str(it))
    if (data.get("meta") or {}).get("kind") != "corner" or set(data) - {"extends", "meta", "alts"}:
        raise ExperimentError(f"corner {it!r}: {p} is not a corner preset (meta.kind corner, only alts)")
    return (
        str(it),
        dict(data.get("alts") or {}),
    )


# [(name, alts)] of experiment.corners (preset names, corner files or {name, alts}), or the defaults.
def _helper_experiment_corners(
    exp: Experiment,
    default: Sequence[str],
) -> list[tuple[str, dict]]:
    spec = exp.helper_extension_option("corners")
    items = list(default) if spec is None else list(spec)
    return [_helper_corner_name_and_alts(exp, it) for it in items]


# [[name, alts]] of every corner a case of the experiment runs (Experiment.helper_experiment_fingerprint) - experiment.corners or the NAMED_CORNERS (compare, robust), and a sweep's grid `corner` axis.
def _helper_hashed_corner_contents(exp: Experiment) -> list[list]:
    kind = exp.helper_experiment_kind
    out: list[list] = []
    if kind in ("compare", "robust", "acceptance", "locked_steady_state"):
        out += [[n, a] for n, a in _helper_experiment_corners(exp, NAMED_CORNERS if kind in ("compare", "robust") else ())]
    if kind == "sweep":
        g = exp.helper_sweep_grid.get("corner")
        if isinstance(g, (list, tuple)):
            out += [[n, a] for n, a in _helper_grid_axis_corners(g, exp)]
    return out


# [(name, alts)] of a grid `corner` axis (corner preset names or corner files).
def _helper_grid_axis_corners(
    names,
    exp: Experiment,
) -> list[tuple[str, dict]]:
    out = []
    for n in names:
        _, data = _io_read_corner_source(exp, str(n))
        if (data.get("meta") or {}).get("kind") != "corner":
            raise ExperimentError(f"grid corner {n!r} is not a corner preset")
        out.append((str(n), dict(data.get("alts") or {})))
    return out
