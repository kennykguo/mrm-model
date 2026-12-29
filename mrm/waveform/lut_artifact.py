# saved waveform LUT - the table object, its npz and JSON sidecar files and its build-configuration hash.
# the normalized model and the table axes are described at the top of lut.py.
from __future__ import annotations

import datetime
import hashlib
import json
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from mrm.core.files import io_sha256_file
from mrm.waveform.lut_interpolation import (
    N_F6,
    N_F7,
    N_OUT,
    _STATUS_NAMES,
    _TAB6_AXES,
    LutDomainError,
    helper_interpolate_lut_corrections,
)

SCHEMA = "waveform_lut/1"
EXTRACTED_DIR = Path(__file__).resolve().parents[1] / "data" / "extracted"


# table object
# lookup tables, axes, build configuration, and validity evidence.
# tab6 stores mean energy and drop OMA.
# tab7 adds through OMA versus r_e.
# tables are flattened in C order for the compiled lookup.
# loaded values are converted to contiguous float64 arrays.
# saved tables use float32.
@dataclass
class WaveformLUT:

    axes: dict
    tab6: np.ndarray
    tab7: np.ndarray
    config: dict
    config_hash: str
    validation: dict = field(default_factory=dict)
    path: str | None = None
    sha256: str | None = None

    # convert the axes and tables to contiguous float64 arrays and check that every axis increases.
    def __post_init__(
        self: WaveformLUT,  # self = table (mixed units) - axes, tables and metadata given to the constructor - type WaveformLUT
    ) -> None:  # return = None - store contiguous float64 axes and flattened tables or raise ValueError - type None
        self.axes = {k: np.ascontiguousarray(np.asarray(v, dtype=float)) for k, v in self.axes.items()}
        # each of the seven axes needs at least two strictly increasing nodes.
        for k in _TAB6_AXES + ("re",):
            axis = self.axes[k]
            # interpolation cells need two increasing nodes.
            if axis.ndim != 1 or axis.size < 2 or np.any(np.diff(axis) <= 0):
                raise ValueError(f"axis {k} must be strictly increasing with >= 2 nodes")
        # n6 is the number of tab6 nodes, and tab7 has n_re values per node.
        n6 = int(np.prod([self.axes[k].size for k in _TAB6_AXES]))
        self.tab6 = np.ascontiguousarray(np.asarray(self.tab6, dtype=np.float64).reshape(N_F6, n6))
        self.tab7 = np.ascontiguousarray(np.asarray(self.tab7, dtype=np.float64).reshape(N_F7,
                                                                                        n6 * self.axes["re"].size))

    # validity domain {key — [lo, hi]} (plus the feasibility rule td <= 2 min(p1, 1 - p1)).
    @property
    def helper_validity_domain(
        self: WaveformLUT,  # self = table (mixed units) - lookup table with its axes - type WaveformLUT
    ) -> dict:  # return = domain (1) - [lo, hi] of abs_xc, w, p1, td, tr_ui, tau_ui and r_e - type dict
        axes = self.axes
        return {"abs_xc": [0.0, float(axes["xc"][-1])], "w": [0.0, float(axes["w"][-1])],
                "p1": [float(axes["p1"][0]), float(axes["p1"][-1])], "td": [0.0, float(axes["td"][-1])],
                "tr_ui": [float(axes["tr"][0]), float(axes["tr"][-1])], "tau_ui": [float(axes["tau"][0]),
                    float(axes["tau"][-1])],
                "r_e": [float(axes["re"][0]), float(axes["re"][-1])]}

    # (ax_xc, ax_w, ax_p1, ax_td, ax_tr, ax_tau, ax_re, tab6, tab7) — the leading arguments of helper_interpolate_lut_corrections.
    def packing_kernel_arguments(
        self: WaveformLUT,  # self = table (mixed units) - lookup table with its axes - type WaveformLUT
    ) -> tuple:  # return = args (1) - seven axis arrays followed by tab6 and tab7 - type tuple of nine float64 arrays
        axes = self.axes
        return (
            axes["xc"],
            axes["w"],
            axes["p1"],
            axes["td"],
            axes["tr"],
            axes["tau"],
            axes["re"],
            self.tab6,
            self.tab7,
        )

    # python lookup.
    # with `strict`, raises LutDomainError outside the domain and names the keys.
    # else returns
    # the clamped values with "status".
    # Keys — c_mean, c_oma_thru, d_oma_thru, c_oma_drop, d_oma_drop, d_mean_u, status.
    def helper_lookup_corrections(
        self: WaveformLUT,  # self = table (mixed units) - lookup table with its axes - type WaveformLUT
        x0: float,  # x0 = x_0 (1) - static detuning 2 Delta/kappa of NRZ level 0 - type float scalar
        x1: float,  # x1 = x_1 (1) - static detuning 2 Delta/kappa of NRZ level 1 - type float scalar
        p1: float,  # p1 = p1 (1) - mark density of level 1 - type float scalar
        td: float,  # td = td (1) - transition density - type float scalar
        tr_ui: float,  # tr_ui = t_r/UI (1) - rise time in unit intervals - type float scalar
        tau_ui: float,  # tau_ui = tau_p/UI (1) - photon lifetime in unit intervals - type float scalar
        r_e: float = 0.5,  # r_e = kappa_e/kappa (1) - bus share of the total decay - type float scalar
        *,
        strict: bool = True,  # strict = flag (1) - raise LutDomainError outside the domain instead of clamping - type bool scalar
    ) -> dict:  # return = corrections (1 or normalized units) - c_mean, c_oma_thru, d_oma_thru, c_oma_drop, d_oma_drop, d_mean_u and status - type dict
        out = np.zeros(N_OUT)
        status = helper_interpolate_lut_corrections(*self.packing_kernel_arguments(), float(x0), float(x1), float(p1), float(td), float(tr_ui),
                             float(tau_ui), float(r_e), out)
        # with `strict`, raises LutDomainError outside the domain and names the keys.
        if status and strict:
            outside_keys = [name for bit, name in _STATUS_NAMES.items() if status & bit]  # names of the set status bits
            # the message gives the query, the domain and the table hash.
            raise LutDomainError(f"waveform LUT query outside the validity domain: {', '.join(outside_keys)} "
                                 f"(query x0={x0}, x1={x1}, p1={p1}, td={td}, tr/UI={tr_ui}, tau_p/UI={tau_ui}, "
                                 f"r_e={r_e}; domain {self.helper_validity_domain}; LUT {self.config_hash[:12]})")
        # else returns the clamped values with "status", in OUT_* order.
        keys = ("c_mean", "c_oma_thru", "d_oma_thru", "c_oma_drop", "d_oma_drop", "d_mean_u")
        result = {k: float(out[i]) for i, k in enumerate(keys)}
        result["status"] = int(status)
        return result

    # artefact
    # write waveform_lut_<name>.npz (float32 tables, compressed) and its sidecar waveform_lut_<name>.json.
    def io_save_artifact(
        self: WaveformLUT,  # self = table (mixed units) - lookup table with its axes, configuration and validation - type WaveformLUT
        name: str,  # name = name (1) - artefact name inserted into the file names - type str scalar
        out_dir: Path | None = None,  # out_dir = directory (1) - output directory, or None for EXTRACTED_DIR - type Path or None
    ) -> tuple[
        Path,  # return[0] = path (1) - written table archive - type Path
        Path,  # return[1] = side_path (1) - written JSON sidecar - type Path
    ]:
        # the extracted data directory is the default destination.
        directory = Path(out_dir) if out_dir is not None else EXTRACTED_DIR
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"waveform_lut_{name}.npz"  # table archive inside the destination
        arrays = {f"ax_{k}": v for k, v in self.axes.items()}
        # saved tables use float32.
        np.savez_compressed(path, tab6=self.tab6.astype(np.float32), tab7=self.tab7.astype(np.float32),
                            config_json=np.array(json.dumps(self.config, sort_keys=True)),
                            config_hash=np.array(self.config_hash), **arrays)
        sidecar = {
            "schema": SCHEMA, "file": path.name, "sha256": io_sha256_file(path),
            "description": "Normalized-coordinate data-modulation LUT: time-domain corrections, relative to "
                           "the two-level static average, of the mean stored energy (drop, loss, heat; through by "
                           "energy conservation) and of the through and drop OMA, from the single-mode TCMT in "
                           "normalized time (mrm/waveform/lut.py docstring).",
            "fields6": ["u_td"], "fields6_extra": ["oma_drop_td"], "fields7": ["oma_thru_td"],
            "static_parts": "analytic: u_st = p L(x1) + (1 - p) L(x0), oma_drop_st = |L(x1) - L(x0)|, "
                            "oma_thru_st = 4 r_e (1 - r_e) oma_drop_st, L(x) = 1/(1 + x^2)",
            "storage": "float32, C order over (xc, w, p1, td, tr, tau[, re])",
            "axes": {k: v.tolist() for k, v in self.axes.items()},
            "axes_meaning": {"xc": "(x0 + x1)/2, detuning/HWHM at the level midpoint (x_c >= 0 stored; symmetry)",
                             "w": "|x1 - x0|/2 = resonance swing / FWHM", "p1": "mark density of the higher-x level",
                             "td": "transition density (cyclic)", "tr": "10-90 % rise of the junction-charge edge / UI",
                             "tau": "photon energy lifetime 1/kappa / UI", "re": "kappa_e/kappa"},
            "domain": self.helper_validity_domain, "config": self.config, "config_hash": self.config_hash,
            "validation": self.validation, "inputs": {"model": "normalized single-mode TCMT, g = 0, q = 0",
                                                      "code": "mrm/waveform/lut.py"},
            "tool_versions": _helper_tool_versions(),
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        side_path = directory / f"waveform_lut_{name}.json"  # sidecar beside the table archive
        side_path.write_text(json.dumps(sidecar, indent=1, sort_keys=False))
        self.path, self.sha256 = str(path), sidecar["sha256"]
        return (
            path,
            side_path,
        )


# load waveform_lut_<name>.npz (or a path), and verify its sha256 against the sidecar and its config hash.
# the artefact rules are in docs/reference/ARCHITECTURE.md, "Saved solver tables".
def io_load_lut(
    name_or_path: str | Path = "nrz",  # name_or_path = artefact (1) - artefact name or path to a .npz table - type str or Path
    *,
    verify: bool = True,  # verify = flag (1) - compare the table sha256 with the sidecar - type bool scalar
) -> WaveformLUT:  # return = table (mixed units) - verified lookup table with float64 axes and tables - type WaveformLUT
    path = Path(name_or_path)
    # a bare name refers to waveform_lut_<name>.npz in the extracted data directory.
    if path.suffix != ".npz":
        path = EXTRACTED_DIR / f"waveform_lut_{name_or_path}.npz"  # extracted artefact path
    side_path = path.with_suffix(".json")
    # a missing table tells the caller how to build it.
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (build it with python -m mrm.waveform.lut --name <name>)")
    # the sidecar holds the hashes and validity evidence.
    if not side_path.exists():
        raise FileNotFoundError(f"sidecar {side_path.name} missing")
    sidecar = json.loads(side_path.read_text())
    # only the current schema can be read.
    if sidecar.get("schema") != SCHEMA:
        raise ValueError(f"{side_path.name}: schema {sidecar.get('schema')!r} is not {SCHEMA}")
    digest = io_sha256_file(path)
    # with verify, the stored table must match its sidecar hash.
    if verify and sidecar.get("sha256") != digest:
        raise ValueError(f"{path.name}: sha256 does not match its sidecar")
    # read the axes, configuration and tables without unpickling objects.
    with np.load(path, allow_pickle=False) as archive:
        axes = {k[3:]: archive[k] for k in archive.files if k.startswith("ax_")}
        config = json.loads(str(archive["config_json"]))
        lut = WaveformLUT(axes, archive["tab6"], archive["tab7"], config, str(archive["config_hash"]),
                          validation=sidecar.get("validation", {}), path=str(path), sha256=digest)
    # the stored, sidecar and recomputed build hashes must agree.
    if lut.config_hash != sidecar.get("config_hash") or _io_config_hash(config) != lut.config_hash:
        raise ValueError(f"{path.name}: config hash mismatch")
    return lut


# python, platform, numpy, numba and scipy versions, for the sidecar.
def _helper_tool_versions(
) -> dict:  # return = versions (1) - python, platform, numpy, numba and scipy version strings - type dict
    from importlib.metadata import PackageNotFoundError, version
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    # record the installed version of each numerical package.
    for p in ("numpy", "numba", "scipy"):
        # ask the installed package metadata for the version.
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            # a package that is not installed is recorded as None.
            out[p] = None
    return out


# sha256 (hex) of the canonical JSON of the build config.
def _io_config_hash(
    config: dict,  # config = configuration (mixed units) - build configuration of the table - type dict
) -> str:  # return = hash (1) - hexadecimal sha256 of the canonical JSON - type str scalar
    # sorted keys and compact separators make the JSON canonical.
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
