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

from mrm.sim.experiments.scoring import (
    _criteria,
    parse_records,
)
from mrm.sim.experiments.settings import (
    _EXT,
    EXTENSION_KEYS,
    NAMED_CORNERS,
    RANKABLE,
    ExperimentError,
    _check_experiment_key,
    _check_option,
    _is_extension,
)


def _set_nested(d: dict, parts: Sequence[str], v: Any) -> None:
    for p in parts[:-1]:
        d = d.setdefault(p, {})
        if not isinstance(d, dict):
            raise ExperimentError(f"cannot set {'.'.join(parts)}: {p} is not a mapping")
    d[parts[-1]] = v


# ================================================================================================ loading
_TMP_DIR: Path | None = None


def _tmpdir() -> Path:
    global _TMP_DIR
    if _TMP_DIR is None:
        _TMP_DIR = Path(tempfile.mkdtemp(prefix="mrm-exp-"))
        atexit.register(shutil.rmtree, _TMP_DIR, True)
    return _TMP_DIR


def _is_preset_file(p: Path) -> bool:
    from mrm.params.config import PRESET_DIR
    try:
        p.resolve().relative_to(PRESET_DIR.resolve())
        return True
    except ValueError:
        return False


def _strip_file(path: Path, stack: tuple = ()) -> tuple[Path, dict, list[dict]]:
    """Copy ``path`` without its extension keys (written to a temp file with every ``extends:`` parent made
    absolute; non-preset parents are stripped too). Returns (stripped path, extension options (parents first,
    the child wins), chain [{file, sha256}])."""
    import yaml

    from mrm.params.config import _resolve_file, yaml_load
    from mrm.sim.manifest import file_sha256
    path = Path(path).resolve()
    if path in stack:
        raise ExperimentError(f"extends cycle at {path}")
    text = path.read_text()
    data = yaml_load(text) or {}
    if not isinstance(data, dict):
        raise ExperimentError(f"{path}: top level must be a mapping")
    chain = [{"file": str(path), "sha256": file_sha256(path)}]
    ext: dict = {}
    exp_sec = data.get("experiment")
    if isinstance(exp_sec, dict):
        for k in list(exp_sec):
            if "." not in str(k):
                _check_experiment_key(str(k), str(path))
            if _is_extension(str(k)):
                ext[str(k)] = exp_sec.pop(k)
        if not exp_sec:
            data.pop("experiment")
    parents = data.get("extends")
    plist = [parents] if isinstance(parents, str) else list(parents or [])
    new_par: list[str] = []
    ext_par: dict = {}
    for par in plist:
        pp = _resolve_file(par, path.parent)
        if _is_preset_file(pp):
            new_par.append(str(pp))
            chain.append({"file": str(pp), "sha256": file_sha256(pp)})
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
    return out, {**ext_par, **ext}, chain


#: stripped temp file -> the experiment file it was made from (Config.files shows the originals)
_STRIPPED_ORIGIN: dict[str, str] = {}


def _input_copies(path: Path) -> list[dict]:
    """The files of runs/<id>/inputs/ (07 P1-17: a run is reproduced from its directory alone): the experiment file
    first, then every file of its ``extends:`` chain that is not a preset, as ``_extends_<i>_<name>``. Each copy's
    ``extends:`` names the copies of its non-preset parents (a preset given by path is named by its preset name), so
    the run directory reruns, and can be sent elsewhere, without the original files. A file whose parents are all
    preset names is copied byte for byte. Returns [{name, text, original, sha256 (of the original's bytes)}]. Taken
    when the experiment is loaded (an edit of the file during a long run must not change what the run records)."""
    import yaml

    from mrm.params.config import PRESET_DIR, _resolve_file, yaml_load
    out: list[dict | None] = []

    def visit(p: Path, name: str, stack: tuple) -> None:
        if p in stack:
            raise ExperimentError(f"extends cycle at {p}")
        slot = len(out)
        out.append(None)
        raw = p.read_bytes()
        text = raw.decode()
        data = yaml_load(text) or {}
        parents = data.get("extends") if isinstance(data, dict) else None
        plist = [parents] if isinstance(parents, str) else list(parents or [])
        new, changed = [], False
        for par in plist:
            pp = _resolve_file(par, p.parent).resolve()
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


def _enum_word(path: str, v: Any) -> Any:
    """YAML 1.1 reads off / on / no / yes as booleans; for an enum setting whose words include exactly one of them,
    the word is meant (``--set experiment.variation=off``)."""
    from mrm.params import schema as sch
    key = sch.lookup(path)
    if isinstance(v, bool) and key is not None and key.type == "enum" and v not in key.enum:
        words = [w for w in key.enum if isinstance(w, str) and w in (("on", "yes", "true") if v else
                                                                        ("off", "no", "false"))]
        if len(words) == 1:
            return words[0]
    return v


def _param_overrides(items: Sequence[str]) -> dict:
    """'path=value' strings -> {path: value} for mrm.params.load (values parsed once, enum words kept)."""
    from mrm.params.config import parse_overrides
    return {p: _enum_word(p, v) for p, v in parse_overrides(list(items)).items()}


def _ov_str(path: str, v: Any) -> str:
    """'path=value' with the value as YAML flow text (JSON for numbers, lists and maps; strings as they are)."""
    if isinstance(v, str):
        return f"{path}={v}"
    from mrm.sim.manifest import to_jsonable
    return f"{path}={json.dumps(to_jsonable(v))}"


def _route_overrides(overrides) -> tuple[list[str], dict]:
    """Split overrides into mrm.params overrides ("path=value" strings) and extension options (nested dict)."""
    from mrm.params.config import parse_overrides
    po = parse_overrides(overrides)
    plain: list[str] = []
    ext: dict = {}
    for p, v in po.items():
        parts = p.split(".")
        v = _enum_word(p, v)
        if len(parts) >= 2 and parts[0] == "experiment":
            _check_experiment_key(parts[1], f"override {p!r}")
            if len(parts) == 2 and parts[1] in _EXT:
                _check_option(_EXT[parts[1]], v)     # this module's strict check and messages, in both states
        if len(parts) >= 2 and parts[0] == "experiment" and _is_extension(parts[1]):
            _set_nested(ext, parts[1:], v)
        else:
            plain.append(_ov_str(p, v))
    return plain, ext


def _plain_override_list(overrides) -> list[str]:
    """Normalize overrides to a list of "path=value" strings (the form manifests store)."""
    from mrm.params.config import parse_overrides
    return [_ov_str(p, v) for p, v in parse_overrides(overrides).items()]


@dataclass
class Experiment:
    """A loaded experiment: the validated Config, the extension options and where they came from.

    ``source``: {path (the experiment file or None), stripped (the temp file mrm.params loaded), overrides (list of
    "path=value"), alts ({path: name}), chain ([{file, sha256}] of the file and its parents)}.
    """
    cfg: Any
    options: dict
    source: dict
    _cache: dict = field(default_factory=dict, repr=False)

    # ---------------------------------------------------------------------------------------- config access
    def config(self, overrides: Sequence[str] = (), alts: Mapping[str, str] | None = None):
        """The experiment's Config with extra overrides and alternatives (a corner, a sweep point, a controller
        entry's bindings); cached."""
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
                self._cache[key] = params.load(src, overrides=_param_overrides(base_ov + list(overrides)),
                                               alts=base_alts)
        return self._cache[key]

    def option(self, name: str) -> Any:
        """Resolved extension option (the given value or its default)."""
        v = self.options.get(name)
        return _EXT[name].default if v is None else v

    # ---------------------------------------------------------------------------------------- core settings
    def get(self, key: str, default: Any = None) -> Any:
        """A setting of the experiment's config (mrm.params Config.get)."""
        return self.cfg.get(key, default)

    @property
    def kind(self) -> str:
        return str(self.get("experiment.kind", "run"))

    @property
    def name(self) -> str:
        return str(self.cfg.name)

    @property
    def seeds(self) -> dict:
        out = {}
        for k in ("device", "uncertainty", "noise", "scenario"):
            out[k] = int(self.get(f"experiment.seeds.{k}", 0) or 0)
        return out

    @property
    def batch(self) -> int:
        return int(self.get("experiment.batch", 1) or 1)

    @property
    def n_mc(self) -> int | None:
        v = self.get("experiment.n_mc", None)
        return None if v is None else int(v)

    @property
    def duration_s(self) -> float | None:
        v = self.get("experiment.duration_s", None)
        return None if v is None else float(v)

    def given(self, key: str) -> bool:
        """True when the config sets ``key`` explicitly (not the schema default)."""
        return bool(self.cfg.has(key))

    @property
    def grid(self) -> dict:
        """experiment.grid with --set experiment.grid.<path>=... overrides merged in (they win)."""
        g = self.cfg.open_values.get("experiment.grid")
        out = dict(g) if isinstance(g, Mapping) else {}
        for k, v in self.cfg.open_values.items():
            if k.startswith("experiment.grid."):
                out[k[len("experiment.grid."):]] = v
        return out

    @property
    def n_threads(self) -> int:
        v = self.option("n_threads")
        return int(v) if v else int(os.cpu_count() or 1)

    @property
    def hash(self) -> str:
        """sha256 of the resolved config, the resolved extension options and the contents of the corners the
        experiment runs (the run directory's hash8).

        The config part is :func:`config_hash_without_options`: the extension keys are hashed once, as resolved
        options, whether mrm.params validated them (they are in mrm/params/schema.py since 2026-10-10) or this
        module stripped them (before); so the hash of an experiment did not change when the keys moved into the
        schema, and recorded run directories still rerun. A corner is a separate file that the config tree does not
        hold, so the (name, alts) of every corner a case runs (:func:`_corner_contents`: experiment.corners, the
        NAMED_CORNERS of compare / robust, a grid ``corner`` axis) are hashed too, only when there are any (an
        experiment without corners keeps its former hash): an edit of a corner preset changes the hash, and rerun
        refuses."""
        opts = {k.name: self.option(k.name) for k in EXTENSION_KEYS}
        from mrm.sim.manifest import to_jsonable
        blob_d: dict = {"config": config_hash_without_options(self.cfg), "options": to_jsonable(opts)}
        corners = _corner_contents(self)
        if corners:
            blob_d["corner_alts"] = to_jsonable(corners)
        blob = json.dumps(blob_d, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def resolved_options(self) -> dict:
        """Every extension option with its default filled in, and whether it was given."""
        return {k.name: {"value": self.option(k.name), "given": self.options.get(k.name) is not None}
                for k in EXTENSION_KEYS}


def load(source, overrides=None, alts=None, *, corner_files: Mapping[str, str | Path] | None = None) -> Experiment:
    """Load an experiment from a YAML path (or preset name), a Config, or an Experiment (returned with the extra
    overrides/alts applied).

    ``overrides``: {path: value} or ["path=value", ...]; ``experiment.<extension>`` paths set extension options,
    the rest are mrm.params overrides. ``alts``: {path: alternative} as for mrm.params.load. ``corner_files``:
    {corner as given: file to read it from} (rerun: the copies in inputs/).
    """
    from mrm import params
    from mrm.params.config import Config, _resolve_file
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
    path = _resolve_file(source)
    stripped, ext, chain = _strip_file(path)
    plain, ext_ov = _route_overrides(overrides)
    alts_d = {}
    if alts:
        from mrm.params.config import _parse_alts
        alts_d = _parse_alts(alts)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        cfg = params.load(stripped, overrides=_param_overrides(plain), alts=alts_d)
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


def from_config(cfg, options: Mapping | None = None) -> Experiment:
    """An Experiment from a loaded Config (``mrm.run(mrm.params.load('exp.yaml'))``; extension options from
    ``options`` or their defaults). Corners and sweeps reload the config's last file with its applied overrides
    and alternatives."""
    opts = _validate_options({**_options_from_cfg(cfg), **dict(options or {})})
    src: dict = {"path": None, "stripped": None, "overrides": [], "param_overrides": [],
                 "alts": dict(getattr(cfg, "alts_applied", {}) or {}), "chain": []}
    files = [f for f in getattr(cfg, "files", []) if f and not f.startswith("<")]
    if files:
        from mrm.params.config import _resolve_file
        try:
            last = _resolve_file(files[-1])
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


def _deep_merge(base: dict, over: Mapping) -> dict:
    """``over`` merged into a copy of ``base`` (nested mappings merged, other values replaced)."""
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge(dict(out[k]), v)
        else:
            out[k] = v
    return out


def config_hash_without_options(cfg) -> str:
    """sha256 of ``cfg``'s resolved tree without the experiment-layer keys of :data:`EXTENSION_KEYS` (the same
    serialization as mrm.params Config.hash). It equals the Config hash of the same file with those keys stripped,
    which is how experiments were loaded before the keys entered mrm/params/schema.py."""
    tree = copy.deepcopy(cfg.resolved_tree())
    sec = tree.get("experiment")
    if isinstance(sec, dict):
        for k in EXTENSION_KEYS:
            sec.pop(k.name, None)
        if not sec:
            tree.pop("experiment")
    return hashlib.sha256(json.dumps(tree, sort_keys=True, default=str).encode()).hexdigest()


def _options_from_cfg(cfg) -> dict:
    """Extension options that mrm.params validated (they are mrm/params/schema.py keys since 2026-10-10, so they stay
    in the Config instead of being stripped): read back from the Config so they are never ignored. A map option
    (self_reference) set in the file and refined by dotted overrides (``--set experiment.self_reference.window_s=...``,
    stored flattened by mrm.params) gets both, the overrides winning."""
    from mrm.params import schema as sch
    out = {}
    open_values = getattr(cfg, "open_values", {}) or {}
    for k in EXTENSION_KEYS:
        path = f"experiment.{k.name}"
        if sch.lookup(path) is None and not sch.is_open(path):
            continue
        base = cfg.get(path) if cfg.has(path) else None
        sub = {kk[len(path) + 1:]: v for kk, v in open_values.items() if kk.startswith(path + ".")}
        if sub:
            from mrm.scenarios.registry import unflatten
            over = unflatten(sub)
            if base is None:
                base = over
            elif isinstance(base, Mapping):
                base = _deep_merge(dict(base), over)
            else:
                raise ExperimentError(f"experiment.{k.name}: dotted overrides {sorted(sub)} need a mapping, the "
                                      f"config has {base!r}")
        if base is None:
            continue
        if k.type == "int" and isinstance(base, float) and base.is_integer():
            base = int(base)                    # mrm.params accepts 4.0 for an int setting
        out[k.name] = base
    return out


def _validate_options(opts: Mapping) -> dict:
    out = {}
    for k, v in opts.items():
        if k not in _EXT:
            import difflib
            near = difflib.get_close_matches(str(k), list(_EXT), n=1)
            raise ExperimentError(f"unknown experiment key experiment.{k}" + (f" (did you mean {near[0]!r}?)"
                                                                              if near else ""))
        out[k] = _check_option(_EXT[k], v)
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
        parse_records(out["record"], n_ticks=1000, period_ticks=10)   # syntax check only
    if out.get("acceptance") is not None:
        _criteria(out["acceptance"])
    if out.get("rank_metrics") is not None:
        bad = [str(k) for k in out["rank_metrics"] if k not in RANKABLE]
        if bad or not out["rank_metrics"]:
            raise ExperimentError(f"experiment.rank_metrics: {bad or 'empty'}; a ranking uses world metrics where "
                                  f"lower is better: {list(RANKABLE)}")
    if out.get("compression_factors") is not None:
        cf = [float(x) for x in out["compression_factors"]]
        if not cf or min(cf) < 1.0:
            raise ExperimentError("experiment.compression_factors must be >= 1")
        out["compression_factors"] = cf
    return out


def _corner_file_data(path) -> dict:
    """The parsed YAML of a corner file (preset or path)."""
    import yaml
    return yaml.safe_load(Path(path).read_text()) or {}


def _corner_data(exp: Experiment, given: str) -> tuple[Path, dict]:
    """(file, parsed YAML) of a corner named or given by path: a corner file that is not a preset is read from the
    copy taken when the experiment was loaded (runs/<id>/inputs/_corner_<i>_<name>), a preset from its file."""
    import yaml
    snap = (exp.source.get("corner_copies") or {}).get(str(given))
    if snap is not None:
        return Path(snap["original"]), yaml.safe_load(snap["text"]) or {}
    from mrm.params.config import _resolve_file
    p = _resolve_file(str(given))
    return p, _corner_file_data(p)


def _corner_strings(exp: Experiment) -> list[str]:
    """Every corner given by name or path (experiment.corners, a grid ``corner`` axis), in order."""
    out = [str(it) for it in (exp.option("corners") or []) if not isinstance(it, Mapping)]
    g = exp.grid.get("corner")
    if isinstance(g, (list, tuple)):
        out += [str(v) for v in g if not isinstance(v, Mapping)]
    return list(dict.fromkeys(out))


def _snapshot_corners(exp: Experiment, corner_files: Mapping[str, str | Path] | None = None) -> None:
    """Copy every corner file given by path that is not a preset (07 P1-17: the run directory reruns, and can be
    sent elsewhere, without the original files): ``exp.source['corner_copies']`` {given: copy} and one more
    inputs/ entry ``_corner_<i>_<name>`` each, taken now (an edit during a long run must not change what runs).
    ``corner_files`` maps a corner as given to the file to read instead (rerun: the copies of the recorded run)."""
    from mrm.params.config import _resolve_file
    copies = exp.source.setdefault("input_copies", [])
    snaps = exp.source.setdefault("corner_copies", {})
    for given in _corner_strings(exp):
        if given in snaps:
            continue
        src = (corner_files or {}).get(given)
        try:
            p = Path(src) if src is not None else _resolve_file(given)
        except Exception:                                       # noqa: BLE001 - _corners reports a missing corner
            continue
        if src is None and _is_preset_file(p):
            continue
        raw = p.read_bytes()
        c = {"name": f"_corner_{len(copies)}_{p.name}", "text": raw.decode(), "original": str(p.resolve()),
             "sha256": hashlib.sha256(raw).hexdigest(), "corner": given}
        copies.append(c)
        snaps[given] = c


def _corner_entry(exp: Experiment, it) -> tuple[str, dict]:
    if isinstance(it, Mapping):
        if "name" not in it or "alts" not in it:
            raise ExperimentError(f"corner {it!r}: needs name and alts")
        return str(it["name"]), dict(it["alts"])
    p, data = _corner_data(exp, str(it))
    if (data.get("meta") or {}).get("kind") != "corner" or set(data) - {"extends", "meta", "alts"}:
        raise ExperimentError(f"corner {it!r}: {p} is not a corner preset (meta.kind corner, only alts)")
    return str(it), dict(data.get("alts") or {})


def _corners(exp: Experiment, default: Sequence[str]) -> list[tuple[str, dict]]:
    """[(name, alts)] of experiment.corners (preset names, corner files or {name, alts}), or the defaults."""
    spec = exp.option("corners")
    items = list(default) if spec is None else list(spec)
    return [_corner_entry(exp, it) for it in items]


def _corner_contents(exp: Experiment) -> list[list]:
    """[[name, alts]] of every corner a case of the experiment runs (Experiment.hash): experiment.corners or the
    NAMED_CORNERS (compare, robust), and a sweep's grid ``corner`` axis."""
    kind = exp.kind
    out: list[list] = []
    if kind in ("compare", "robust", "acceptance", "quasi_static"):
        out += [[n, a] for n, a in _corners(exp, NAMED_CORNERS if kind in ("compare", "robust") else ())]
    if kind == "sweep":
        g = exp.grid.get("corner")
        if isinstance(g, (list, tuple)):
            out += [[n, a] for n, a in _corners_from_names(g, exp)]
    return out


def _corners_from_names(names, exp: Experiment) -> list[tuple[str, dict]]:
    """[(name, alts)] of a grid ``corner`` axis (corner preset names or corner files)."""
    out = []
    for n in names:
        _, data = _corner_data(exp, str(n))
        if (data.get("meta") or {}).get("kind") != "corner":
            raise ExperimentError(f"grid corner {n!r} is not a corner preset")
        out.append((str(n), dict(data.get("alts") or {})))
    return out
