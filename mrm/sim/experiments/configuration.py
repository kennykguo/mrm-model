# Read the experiment and its parent files, resolve overrides and freeze the inputs used for reproduction.
from __future__ import annotations

import atexit
import copy
import hashlib
import json
import os
import shutil
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from mrm.params.config import Config
from mrm.sim.experiments.recording import assembly_experiment_records
from mrm.sim.experiments.scoring import assembly_criteria
from mrm.sim.experiments.settings import (
    _EXTENSION_BY_NAME,
    EXTENSION_KEYS,
    KIND_ALIASES,
    NAMED_CORNERS,
    RANKABLE,
    ExperimentError,
    _validation_experiment_key,
    _validation_option_value,
    _helper_external_option,
)


# set d[parts[0]][parts[1]]...[parts[-1]] = v, creating the inner dicts.
def _set_nested(
    d: dict,
    parts: Sequence[str],
    v: Any,
) -> None:
    for p in parts[:-1]:
        d = d.setdefault(p, {})
        if not isinstance(d, dict):
            raise ExperimentError(f"cannot set {'.'.join(parts)}: {p} is not a mapping")
    d[parts[-1]] = v


# loading
_TMP_DIR: Path | None = None                    # temp folder of the stripped experiment files (made on first use)


# the temp folder of this process (deleted at exit).
def _tmpdir() -> Path:
    global _TMP_DIR
    if _TMP_DIR is None:
        _TMP_DIR = Path(tempfile.mkdtemp(prefix="mrm-exp-"))
        atexit.register(shutil.rmtree, _TMP_DIR, True)
    return _TMP_DIR


# True when `p` lies in mrm/params/presets.
def _is_preset_file(p: Path) -> bool:
    from mrm.params.config import PRESET_DIR
    try:
        p.resolve().relative_to(PRESET_DIR.resolve())
        return True
    except ValueError:
        return False


# copy a config to a temporary YAML file without unsupported extension keys.
# make `extends` paths absolute and strip non-preset parents recursively.
# return the temporary path, merged extension options and the input hash chain.
# Merge parents first so the child's options win.
def _strip_file(
    path: Path,
    stack: tuple = (),
) -> tuple[
    Path,
    dict,
    list[dict],
]:
    import yaml

    from mrm.params.config import _io_find_preset, io_read_yaml
    from mrm.sim.manifest import io_sha256_file
    path = Path(path).resolve()
    if path in stack:
        raise ExperimentError(f"extends cycle at {path}")
    text = path.read_text()
    data = io_read_yaml(text) or {}
    if not isinstance(data, dict):
        raise ExperimentError(f"{path}: top level must be a mapping")
    chain = [{"file": str(path), "sha256": io_sha256_file(path)}]
    ext: dict = {}
    exp_sec = data.get("experiment")
    if isinstance(exp_sec, dict):
        for k in list(exp_sec):
            if "." not in str(k):
                _validation_experiment_key(str(k), str(path))
            if _helper_external_option(str(k)):
                ext[str(k)] = exp_sec.pop(k)
        if not exp_sec:
            data.pop("experiment")
    parents = data.get("extends")
    plist = [parents] if isinstance(parents, str) else list(parents or [])
    new_par: list[str] = []
    ext_par: dict = {}
    for par in plist:
        pp = _io_find_preset(par, path.parent)
        if _is_preset_file(pp):
            new_par.append(str(pp))
            chain.append({"file": str(pp), "sha256": io_sha256_file(pp)})
        else:
            sp, pe, pc = _strip_file(pp, stack + (path,))
            ext_par.update(pe)
            new_par.append(str(sp))
            chain.extend(pc)
    if plist:
        data["extends"] = new_par if isinstance(parents, list) else new_par[0]
    meta = data.get("meta")
    if not isinstance(meta, dict):
        meta = {}
        data["meta"] = meta
    meta.setdefault("name", path.stem)
    out_text = yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=120)
    out = _tmpdir() / f"{path.stem}.{hashlib.sha256(out_text.encode()).hexdigest()[:16]}.yaml"
    if not out.exists():
        out.write_text(out_text)
    _STRIPPED_ORIGIN[str(out.resolve())] = str(path)
    return (
        out,
        {**ext_par, **ext},
        chain,
    )


# stripped temp file -> the experiment file it was made from (Config.files shows the originals)
_STRIPPED_ORIGIN: dict[str, str] = {}


# snapshot the experiment and its non-preset parents for a reproducible run directory.
# return a list of {name, text, original, sha256} mappings.
# the experiment comes first.
# Name each non-preset parent `_extends_<i>_<name>` and point copied `extends` entries to those copies.
# Replace preset paths with preset names.
# keep a file byte-identical when its parents are already preset names.
# take the copies at load time so later edits cannot change the recorded inputs.
# each sha256 covers the original bytes, even when the copied text needs new `extends` entries.
def _input_copies(path: Path) -> list[dict]:
    import yaml

    from mrm.params.config import PRESET_DIR, _io_find_preset, io_read_yaml
    out: list[dict | None] = []

    def visit(
        p: Path,
        name: str,
        stack: tuple,
    ) -> None:
        if p in stack:
            raise ExperimentError(f"extends cycle at {p}")
        slot = len(out)
        out.append(None)
        raw = p.read_bytes()
        text = raw.decode()
        data = io_read_yaml(text) or {}
        parents = data.get("extends") if isinstance(data, dict) else None
        plist = [parents] if isinstance(parents, str) else list(parents or [])
        new, changed = [], False
        for par in plist:
            pp = _io_find_preset(par, p.parent).resolve()
            if _is_preset_file(pp):
                if str(par).endswith((".yaml", ".yml")):
                    new.append(str(pp.relative_to(PRESET_DIR.resolve()).with_suffix("")))
                    changed = True
                else:
                    new.append(par)
            else:
                pname = f"_extends_{len(out)}_{pp.name}"
                visit(pp, pname, stack + (p,))
                new.append(pname)
                changed = True
        if changed:
            data["extends"] = new if isinstance(parents, list) else new[0]
            text = ("# copied by mrm.sim.experiment: extends: names the copies in this folder (or preset names)\n"
                    + yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=120))
        out[slot] = {"name": name, "text": text, "original": str(p), "sha256": hashlib.sha256(raw).hexdigest()}

    p0 = Path(path).resolve()
    visit(p0, p0.name, ())
    return out  # type: ignore[return-value]


# recover an enum word that YAML 1.1 read as a boolean.
# words such as off and on need quotes in YAML 1.1.
# Recover the intended word only when the enum contains exactly one match for the boolean, as in `--set experiment.variation=off`.
def _enum_word(
    path: str,
    v: Any,
) -> Any:
    from mrm.params import schema
    key = schema.SCHEMA.get(path)
    if isinstance(v, bool) and key is not None and key.type == "enum" and v not in key.enum:
        words = [w for w in key.enum if isinstance(w, str) and w in (("on", "yes", "true") if v else
                                                                        ("off", "no", "false"))]
        if len(words) == 1:
            return words[0]
    return v


# 'path=value' strings -> {path: value} for mrm.params.io_load_device (values parsed once, enum words kept).
def _param_overrides(items: Sequence[str]) -> dict:
    from mrm.params.config import helper_parse_overrides
    return {p: _enum_word(p, v) for p, v in helper_parse_overrides(list(items)).items()}


# 'path=value' with the value as YAML flow text (JSON for numbers, lists and maps - strings as they are).
def _override_str(
    path: str,
    v: Any,
) -> str:
    if isinstance(v, str):
        return f"{path}={v}"
    from mrm.sim.manifest import packing_json_value
    return f"{path}={json.dumps(packing_json_value(v))}"


# Split overrides into mrm.params overrides ("path=value" strings) and extension options (nested dict).
def _route_overrides(overrides) -> tuple[
    list[str],
    dict,
]:
    from mrm.params.config import helper_parse_overrides
    po = helper_parse_overrides(overrides)
    plain: list[str] = []
    ext: dict = {}
    for p, v in po.items():
        parts = p.split(".")
        v = _enum_word(p, v)
        if len(parts) >= 2 and parts[0] == "experiment":
            _validation_experiment_key(parts[1], f"override {p!r}")
            if len(parts) == 2 and parts[1] in _EXTENSION_BY_NAME:
                # this module's strict check and messages, whether or not mrm.params knows the key
                _validation_option_value(_EXTENSION_BY_NAME[parts[1]], v)
        if len(parts) >= 2 and parts[0] == "experiment" and _helper_external_option(parts[1]):
            _set_nested(ext, parts[1:], v)
        else:
            plain.append(_override_str(p, v))
    return (
        plain,
        ext,
    )


# Normalize overrides to a list of "path=value" strings (the form manifests store).
def _plain_override_list(overrides) -> list[str]:
    from mrm.params.config import helper_parse_overrides
    return [_override_str(p, v) for p, v in helper_parse_overrides(overrides).items()]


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

    # config access
    # the experiment's Config with extra overrides and alternatives (a corner, a sweep point, a controller entry's bindings) - cached.
    def config(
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
                self._cache[key] = params.io_load_device(src, overrides=_param_overrides(base_ov + list(overrides)),
                                               alts=base_alts)
        return self._cache[key]

    # Resolved extension option (the given value or its default).
    def option(
        self: Experiment,
        name: str,
    ) -> Any:
        v = self.options.get(name)
        return _EXTENSION_BY_NAME[name].default if v is None else v

    # core settings
    # a setting of the experiment's config (mrm.params Config.helper_device_value).
    def get(
        self: Experiment,
        key: str,
        default: Any = None,
    ) -> Any:
        return self.cfg.helper_device_value(key, default)

    @property
    def kind(self: Experiment) -> str:
        return str(self.get("experiment.kind", "run"))

    @property
    def name(self: Experiment) -> str:
        return str(self.cfg.name)

    @property
    def seeds(self: Experiment) -> dict:
        out = {}
        for k in ("device", "uncertainty", "noise", "scenario"):
            out[k] = int(self.get(f"experiment.seeds.{k}", 0) or 0)
        return out

    @property
    def batch(self: Experiment) -> int:
        return int(self.get("experiment.batch", 1) or 1)

    @property
    def n_mc(self: Experiment) -> int | None:
        v = self.get("experiment.n_mc", None)
        return None if v is None else int(v)

    @property
    def duration_s(self: Experiment) -> float | None:
        v = self.get("experiment.duration_s", None)
        return None if v is None else float(v)

    # True when the config sets `key` explicitly (not the schema default).
    def given(
        self: Experiment,
        key: str,
    ) -> bool:
        return bool(self.cfg.validation_contains_input(key))

    # experiment.grid with --set experiment.grid.<path>=...
    # overrides merged in (they win).
    @property
    def grid(self: Experiment) -> dict:
        g = self.cfg.open_values.get("experiment.grid")
        out = dict(g) if isinstance(g, Mapping) else {}
        for k, v in self.cfg.open_values.items():
            if k.startswith("experiment.grid."):
                out[k[len("experiment.grid."):]] = v
        return out

    @property
    def n_threads(self: Experiment) -> int:
        v = self.option("n_threads")
        return int(v) if v else int(os.cpu_count() or 1)

    # sha256 of the resolved config, the resolved extension options and the contents of the corners that the experiment runs (the hash8 of the run directory).
    # the config part is `config_hash_without_options` - the extension keys are hashed once, as resolved options, whether mrm.params validated them or this module stripped them.
    # so the hash of an experiment did not change when the keys moved into the schema, and recorded run directories still rerun.
    # corner files sit outside the config tree, so hash each executed corner's name and alternatives.
    # _corner_contents covers experiment.corners, named compare/robust corners, and a grid corner axis.
    # without corners, retain the existing hash.
    # an edit of a corner preset changes the hash, and rerun refuses.
    @property
    def hash(self: Experiment) -> str:
        return self._hash()

    # the hash this experiment had under each old name of its kind (`KIND_ALIASES`) - a run directory recorded before the rename still reruns (`rerun`).
    def legacy_hashes(self: Experiment) -> list[str]:
        return [self._hash(kind_word=old) for old, new in KIND_ALIASES.items() if new == self.kind]

    # `hash`, with `kind_word` as experiment.kind when given (`legacy_hashes`).
    def _hash(
        self: Experiment,
        kind_word: str | None = None,
    ) -> str:
        opts = {k.name: self.option(k.name) for k in EXTENSION_KEYS}
        from mrm.sim.manifest import packing_json_value
        blob_d: dict = {"config": config_hash_without_options(self.cfg, kind_word=kind_word),
                        "options": packing_json_value(opts)}
        corners = _corner_contents(self)
        if corners:
            blob_d["corner_alts"] = packing_json_value(corners)
        blob = json.dumps(blob_d, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    # every extension option with its default filled in, and whether it was given.
    def resolved_options(self: Experiment) -> dict:
        return {k.name: {"value": self.option(k.name), "given": self.options.get(k.name) is not None}
                for k in EXTENSION_KEYS}


# load a YAML path, preset name, Config or Experiment as an Experiment.
# `overrides` accepts {path: value} or ["path=value", ...].
# Extension paths set experiment options.
# Other paths go to mrm.params.
# `alts` maps config paths to alternatives.
# `corner_files` maps a recorded corner name or path to its copied file for `rerun`.
# Extra overrides and alternatives reload an existing Experiment.
def load(
    source,
    overrides=None,
    alts=None,
    *,
    corner_files: Mapping[str, str | Path] | None = None,
) -> Experiment:
    from mrm import params
    from mrm.params.config import _io_find_preset
    if isinstance(source, Experiment):
        if not overrides and not alts:
            return source
        if source.source.get("path") is None:
            raise ExperimentError("cannot re-load an experiment without a source file")
        ov = list(source.source.get("overrides") or []) + _plain_override_list(overrides)
        al = dict(source.source.get("alts") or {})
        al.update(dict(alts or {}))
        return load(source.source["path"], ov, al)
    if isinstance(source, Config):
        if overrides or alts:
            raise ExperimentError("pass a file path to apply overrides; a Config is already resolved")
        return from_config(source)
    if isinstance(source, Mapping):
        raise ExperimentError("an experiment needs a file (extends: and run reproduction); write the mapping to a "
                              "YAML file")
    path = _io_find_preset(source)
    stripped, ext, chain = _strip_file(path)
    plain, ext_ov = _route_overrides(overrides)
    alts_d = {}
    if alts:
        from mrm.params.config import _helper_parse_alternatives
        alts_d = _helper_parse_alternatives(alts)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        cfg = params.io_load_device(stripped, overrides=_param_overrides(plain), alts=alts_d)
    cfg.files = [_STRIPPED_ORIGIN.get(str(Path(f).resolve()), f) if Path(f).is_absolute() else f
                 for f in cfg.files]
    opts = _options_from_cfg(cfg)
    for k, v in ext.items():
        opts[k] = v
    for k, v in ext_ov.items():
        if isinstance(v, dict) and isinstance(opts.get(k), dict):
            merged = dict(opts[k])
            merged.update(v)
            opts[k] = merged
        else:
            opts[k] = v
    options = _validate_options(opts)
    exp = Experiment(cfg=cfg, options=options,
                     source={"path": str(path), "stripped": str(stripped), "overrides": _plain_override_list(
                         overrides), "param_overrides": plain, "alts": dict(alts_d), "chain": chain,
                         "input_copies": _input_copies(path)})
    _snapshot_corners(exp, corner_files)
    return exp


# an Experiment from a loaded Config (`mrm.run(mrm.params.io_load_device('exp.yaml'))` - extension options from `options` or their defaults).
# Corners and sweeps reload the config's last file with its applied overrides and alternatives.
def from_config(
    cfg,
    options: Mapping | None = None,
) -> Experiment:
    opts = _validate_options({**_options_from_cfg(cfg), **dict(options or {})})
    src: dict = {"path": None, "stripped": None, "overrides": [], "param_overrides": [],
                 "alts": dict(getattr(cfg, "alts_applied", {}) or {}), "chain": []}
    files = [f for f in getattr(cfg, "files", []) if f and not f.startswith("<")]
    if files:
        from mrm.params.config import _io_find_preset
        try:
            last = _io_find_preset(files[-1])
        except Exception:                                       # noqa: BLE001
            last = None
        if last is not None and last.exists():
            ov = _plain_override_list(getattr(cfg, "overrides_applied", {}) or {})
            stripped, ext, chain = _strip_file(last)
            if ext:
                raise ExperimentError(f"{last} uses experiment extension keys; load it with "
                                      f"mrm.sim.experiment.load (or mrm.run(path))")
            src.update(path=str(last), stripped=str(stripped), overrides=ov, param_overrides=ov, chain=chain,
                       input_copies=_input_copies(last))
    exp = Experiment(cfg=cfg, options=opts, source=src)
    if src.get("path"):
        _snapshot_corners(exp)
    return exp


# `over` merged into a copy of `base` (nested mappings merged, other values replaced).
def _deep_merge(
    base: dict,
    over: Mapping,
) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge(dict(out[k]), v)
        else:
            out[k] = v
    return out


# hash the resolved config without the keys in `EXTENSION_KEYS`.
# use the Config.helper_device_fingerprint serialization.
# Extension options enter Experiment.hash separately, so they count once.
# this also preserves hashes from run directories made before these keys entered mrm/params/schema.py.
# `kind_word` substitutes an old experiment.kind name for Experiment.legacy_hashes.
def config_hash_without_options(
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


# read schema-validated extension options back from the Config.
def _options_from_cfg(cfg) -> dict:
    from mrm.params import schema
    out = {}
    for k in EXTENSION_KEYS:
        path = f"experiment.{k.name}"
        if schema.SCHEMA.get(path) is None and not schema.helper_is_open_field(path):
            continue
        base = cfg.helper_device_value(path) if cfg.validation_contains_input(path) else None
        if base is None:
            continue
        if k.type == "int" and isinstance(base, float) and base.is_integer():
            base = int(base)                    # mrm.params accepts 4.0 for an int setting
        out[k.name] = base
    return out


# check every extension option (type, enum, self_reference keys, record syntax, criteria, rank metrics, compression factors) and return the normalized values.
# Unknown keys raise ExperimentError.
def _validate_options(opts: Mapping) -> dict:
    out = {}
    for k, v in opts.items():
        if k not in _EXTENSION_BY_NAME:
            import difflib
            near = difflib.get_close_matches(str(k), list(_EXTENSION_BY_NAME), n=1)
            raise ExperimentError(f"unknown experiment key experiment.{k}" + (f" (did you mean {near[0]!r}?)"
                                                                              if near else ""))
        out[k] = _validation_option_value(_EXTENSION_BY_NAME[k], v)
    if out.get("self_reference") is not None:
        sr = out["self_reference"]
        bad = set(sr) - {"duration_s", "window_s"}
        if bad:
            raise ExperimentError(f"experiment.self_reference: unknown keys {sorted(bad)} (duration_s, window_s)")
        vals = {"duration_s": 0.02, "window_s": 0.005}
        for k in ("duration_s", "window_s"):
            v = sr.get(k)
            if v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not v > 0:
                raise ExperimentError(f"experiment.self_reference.{k}: a positive number of seconds, got {v!r}")
            vals[k] = float(v)
        if vals["window_s"] > vals["duration_s"]:
            raise ExperimentError(f"experiment.self_reference: window_s {vals['window_s']} s exceeds the pre-run "
                                  f"duration_s {vals['duration_s']} s")
    if out.get("record") is not None:
        assembly_experiment_records(out["record"], n_ticks=1000, period_ticks=10)   # syntax check only
    if out.get("acceptance") is not None:
        assembly_criteria(out["acceptance"])
    if out.get("rank_metrics") is not None:
        bad = [str(k) for k in out["rank_metrics"] if k not in RANKABLE]
        if bad or not out["rank_metrics"]:
            raise ExperimentError(f"experiment.rank_metrics: {bad or 'empty'}; a ranking uses world metrics where "
                                  f"lower is better: {list(RANKABLE)}")
    if out.get("compression_factors") is not None:
        cf = [float(x) for x in out["compression_factors"]]
        if not cf or not all(np.isfinite(factor) and factor >= 1.0 for factor in cf):
            raise ExperimentError("experiment.compression_factors must be finite and >= 1")
        out["compression_factors"] = cf
    return out


# the parsed YAML of a corner file (preset or path).
def _corner_file_data(path) -> dict:
    import yaml
    return yaml.safe_load(Path(path).read_text()) or {}


# return the original path and parsed YAML for a corner.
# read non-preset files from the snapshot taken at load time.
# read presets from their current files.
def _corner_data(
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
        _corner_file_data(p),
    )


# every corner given by name or path (experiment.corners, a grid `corner` axis), in order.
def _corner_strings(exp: Experiment) -> list[str]:
    out = [str(it) for it in (exp.option("corners") or []) if not isinstance(it, Mapping)]
    g = exp.grid.get("corner")
    if isinstance(g, (list, tuple)):
        out += [str(v) for v in g if not isinstance(v, Mapping)]
    return list(dict.fromkeys(out))


# snapshot non-preset corner files so the run directory can reproduce them elsewhere.
# fill exp.source['corner_copies'] and add an inputs/ entry `_corner_<i>_<name>` for each file.
# Take copies now so edits during a run cannot change its inputs.
# `corner_files` redirects recorded names to rerun copies.
def _snapshot_corners(
    exp: Experiment,
    corner_files: Mapping[str, str | Path] | None = None,
) -> None:
    from mrm.params.config import _io_find_preset
    copies = exp.source.setdefault("input_copies", [])
    snaps = exp.source.setdefault("corner_copies", {})
    for given in _corner_strings(exp):
        if given in snaps:
            continue
        src = (corner_files or {}).get(given)
        try:
            p = Path(src) if src is not None else _io_find_preset(given)
        except Exception:                                       # noqa: BLE001 - _corners reports a missing corner
            continue
        if src is None and _is_preset_file(p):
            continue
        raw = p.read_bytes()
        c = {"name": f"_corner_{len(copies)}_{p.name}", "text": raw.decode(), "original": str(p.resolve()),
             "sha256": hashlib.sha256(raw).hexdigest(), "corner": given}
        copies.append(c)
        snaps[given] = c


# (name, alts) of one experiment.corners item - a {name, alts} mapping, a corner preset name or a corner file.
def _corner_entry(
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
    p, data = _corner_data(exp, str(it))
    if (data.get("meta") or {}).get("kind") != "corner" or set(data) - {"extends", "meta", "alts"}:
        raise ExperimentError(f"corner {it!r}: {p} is not a corner preset (meta.kind corner, only alts)")
    return (
        str(it),
        dict(data.get("alts") or {}),
    )


# [(name, alts)] of experiment.corners (preset names, corner files or {name, alts}), or the defaults.
def _corners(
    exp: Experiment,
    default: Sequence[str],
) -> list[tuple[str, dict]]:
    spec = exp.option("corners")
    items = list(default) if spec is None else list(spec)
    return [_corner_entry(exp, it) for it in items]


# [[name, alts]] of every corner a case of the experiment runs (Experiment.hash) - experiment.corners or the NAMED_CORNERS (compare, robust), and a sweep's grid `corner` axis.
def _corner_contents(exp: Experiment) -> list[list]:
    kind = exp.kind
    out: list[list] = []
    if kind in ("compare", "robust", "acceptance", "locked_steady_state"):
        out += [[n, a] for n, a in _corners(exp, NAMED_CORNERS if kind in ("compare", "robust") else ())]
    if kind == "sweep":
        g = exp.grid.get("corner")
        if isinstance(g, (list, tuple)):
            out += [[n, a] for n, a in _corners_from_names(g, exp)]
    return out


# [(name, alts)] of a grid `corner` axis (corner preset names or corner files).
def _corners_from_names(
    names,
    exp: Experiment,
) -> list[tuple[str, dict]]:
    out = []
    for n in names:
        _, data = _corner_data(exp, str(n))
        if (data.get("meta") or {}).get("kind") != "corner":
            raise ExperimentError(f"grid corner {n!r} is not a corner preset")
        out.append((str(n), dict(data.get("alts") or {})))
    return out
