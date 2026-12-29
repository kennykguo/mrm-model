# Read and write response arrays, measurement scales and their supporting evidence.
from __future__ import annotations

from mrm.core.files import io_sha256_file

import datetime
import json
import pathlib
import platform
from typing import Any
import numpy as np
from mrm import materials

from mrm.params.extraction.heat_study.device import OBSERVERS, OUT_DIR, SCHEMA, SOURCES, ThermalConfig
from mrm.params.extraction.heat_study.reduction import FitResult


# diagnostics - measured heater efficiency against the FEM
# Heater tuning-efficiency hypotheses, nm/mW.
# the fsr_* entries are FSR / P_FSR, with the FSR in nm at 1.31 um named
# by the key and P_FSR = 25.45 mW (the LIGHTMATTER_2025 60-die median, printed).
# printed_0p44 is the printed 0.44 nm/mW -
# swept_device_0p348 is the swept device at 1.195 V (docs/results/HARDWARE-COMPARISON.md, 'closure-heater-efficiency').
# the keys are saved in the sidecars.
HEATER_EFFICIENCY_NM_PER_MW = {
    "printed_0p44": 0.44,
    "fsr_1p80thz_window_b": 10.30 / 25.45,
    "fsr_1p40thz_window_a": 8.01 / 25.45,
    "fsr_1p53thz_lightmatter_2025_cluster": 8.76 / 25.45,
    "fsr_1p60thz_pdk_size": 9.16 / 25.45,
    "swept_device_0p348": 0.348,
}


# dlambda/dT hypotheses in pm/K at about 25 C, each with its source.
# H_solver comes from the modes artefact of the same film when it exists (else the proxy H_solver_proxy).
def physics_dlambda_dt_hypotheses(
    film_nm: float,  # film_nm = t_film (nm) - Si film thickness that selects the modes artefact - type float scalar
) -> (
    dict  # return = hypotheses (pm/K) - records with pm_per_k and source, keyed by hypothesis name - type dict
):
    hyp = {"H86": {"pm_per_k": 85.9, "source": "LIGHTMATTER_2026 ~15 GHz/C aside (printed), the required robustness corner"},
           "materials_ceiling": {"pm_per_k": float(materials.physics_ring_thermal_shift_ceiling(1.31e-6, 298.15)[0]),
                                 "source": "mrm.materials dlambda_dt_ceiling_pm_per_k (n_eff/n_g = 0.6), 298 K"},
           "bench_62p5": {"pm_per_k": 62.5, "source": "Lightmatter bench equivalence (inferred); imec 62.54"}}
    # try the modes artefact named for this film first, then other modes artefacts naming the film, without sidecars.
    cand = [OUT_DIR / f"modes_rib{int(film_nm)}.json"] + sorted(
        c for c in OUT_DIR.glob(f"modes_*{int(film_nm)}*.json") if not c.name.endswith(".sidecar.json"))
    cand = [c for c in cand if c.exists()]
    # the first candidate that supplies a dlambda/dT curve becomes H_solver.
    for c in cand:
        # a candidate that cannot be read or lacks the curve falls through to the next one.
        try:
            # d is the parsed modes artefact.
            d = json.loads(c.read_text())
            # v is its dlambda/dT record, stored at the top level or under data.
            v = d.get("dlambda_dt_pm_per_k") or d.get("data", {}).get("dlambda_dt_pm_per_k")
            tc, val = np.asarray(v["t_c"], float), np.asarray(v["value"], float)
            # interpolate the solver curve to 25 C, the temperature of the other hypotheses.
            hyp["H_solver"] = {"pm_per_k": float(np.interp(25.0, tc, val)), "source": f"{c.name} at 25 C",
                               "sha256": io_sha256_file(c)}
            # one readable artefact is enough.
            break
        except Exception:      # noqa: BLE001 - optional input - fall back below
            # this optional artefact is unusable, so try the next candidate.
            continue
    # without a usable modes artefact, record the proxy H_solver_proxy instead.
    if "H_solver" not in hyp:
        hyp["H_solver_proxy"] = {"pm_per_k": 67.5,
                                 "source": "docs/research/06_TEXTBOOK_AUDIT.md 2.7: femwell 66-69 pm/K at 22 C "
                                           "(400x200 strip); modes artefact not available when this ran"}
    return hyp


# Diagnostic - how far the FEM heater-to-ring gain is from what the measured heater efficiency needs.
# rom_dc_scale = efficiency_measured / (Z_FEM * dlambda/dT), for every pair of a dlambda/dT hypothesis and an efficiency hypothesis.
# 1 means that the FEM reproduces the measurement.
# a value outside [0.5, 2] is flagged (warn).
# Also the heater-to-ring gain (K/mW) each pair requires.
# z_heater_ring_k_per_w - the FEM DC gain, K/W.
def physics_rom_dc_scale(
    z_heater_ring_k_per_w: float,  # z_heater_ring_k_per_w = Z_FEM (K/W) - FEM DC heater-to-ring gain - type float scalar
    film_nm: float,  # film_nm = t_film (nm) - Si film thickness that selects the dlambda/dT hypotheses - type float scalar
) -> (
    dict  # return = diagnostic (mixed units) - Z_FEM in K/mW, the hypotheses and the per-pair scale table - type dict
):
    # z is Z_FEM converted from K/W to K/mW.
    z = z_heater_ring_k_per_w * 1e-3     # K/mW
    hyp = physics_dlambda_dt_hypotheses(film_nm)
    tab = {}
    # evaluate every pair of a dlambda/dT hypothesis and an efficiency hypothesis.
    for hyp_key, hyp_rec in hyp.items():
        # pair this dlambda/dT hypothesis with each heater-efficiency hypothesis.
        for eff_key, eff_nm_per_mw in HEATER_EFFICIENCY_NM_PER_MW.items():
            # rom_dc_scale = efficiency / (Z_FEM * dlambda/dT), with nm/mW converted to pm/mW.
            scale = eff_nm_per_mw * 1e3 / (z * hyp_rec["pm_per_k"])
            # the required gain is efficiency / (dlambda/dT) in K/mW, and scales outside [0.5, 2] are flagged.
            tab[f"{hyp_key}|{eff_key}"] = {
                "rom_dc_scale": float(scale),
                "required_z_k_per_mw": float(eff_nm_per_mw * 1e3 / hyp_rec["pm_per_k"]),
                "warn": bool(scale < 0.5 or scale > 2.0)}
    return {"z_fem_heater_ring_k_per_mw": float(z), "dlambda_dt_hypotheses": hyp,
            "efficiency_nm_per_mw": HEATER_EFFICIENCY_NM_PER_MW,
            "table": tab, "definition": "efficiency_measured / (Z_FEM(0) * dlambda/dT)"}


# artefact files
# Python and solver package versions, for the sidecar.
def helper_tool_versions() -> (
    dict  # return = versions (1) - version strings keyed by package name, None for an unavailable optional package - type dict
):
    import gmsh
    import scipy
    import skfem
    out = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
           "scikit-fem": skfem.__version__, "gmsh": gmsh.__version__}
    # optional packages are recorded when they import and report a version.
    for mod in ("femwell", "pyamg", "meshio"):
        # read the version of this optional package.
        try:
            out[mod] = __import__(mod).__version__
        except Exception:      # noqa: BLE001
            # an optional package that is missing or has no version is recorded as None.
            out[mod] = None
    return out




# (npz path, sidecar json path) of the ROM artefact of a family and film (nm).
def io_artefact_paths(
    family: str,  # family = heater family (1) - heater-family hypothesis named in the file stem - type str
    film_nm: float,  # film_nm = t_film (nm) - Si film thickness named in the file stem - type float scalar
    out_dir: str | pathlib.Path = OUT_DIR,  # out_dir = directory (1) - artefact directory, the committed data directory by default - type str | pathlib.Path
) -> tuple[
    pathlib.Path,  # return[0] = npz (1) - path of the thermal_rom/1 array file - type pathlib.Path
    pathlib.Path,  # return[1] = sidecar (1) - path of its json sidecar - type pathlib.Path
]:
    out_dir = pathlib.Path(out_dir)
    stem = f"thermal_rom_{family}_{int(film_nm)}"
    # the array file and its sidecar share the family-and-film stem.
    return (
        out_dir / f"{stem}.npz",
        out_dir / f"{stem}.json",
    )


# convert containers and numpy values to JSON-compatible types.
# map non-finite Python floats to None.
def _helper_jsonable(
    x: Any,  # x = value (mixed units) - dict, list, tuple, numpy array, numpy scalar or plain value to convert - type Any
) -> (
    Any  # return = value (mixed units) - the same content as dicts with str keys, lists and Python scalars - type Any
):
    # convert dict keys to str and each value recursively.
    if isinstance(x, dict):
        return {str(k): _helper_jsonable(v) for k, v in x.items()}
    # convert lists and tuples item by item into lists.
    if isinstance(x, (list, tuple)):
        return [_helper_jsonable(v) for v in x]
    # convert an array through its nested-list form.
    if isinstance(x, np.ndarray):
        return _helper_jsonable(x.tolist())
    # convert a numpy floating scalar to a Python float.
    if isinstance(x, (np.floating,)):
        return float(x)
    # convert a numpy integer scalar to a Python int.
    if isinstance(x, (np.integer,)):
        return int(x)
    # convert a numpy Boolean scalar to a Python bool.
    if isinstance(x, (np.bool_,)):
        return bool(x)
    # store a non-finite Python float as None.
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


# write the thermal_rom/1 .npz and its sidecar .json.
# returns both paths.
# the poles are stored fastest first (taus_s increasing).
# if a sidecar already exists, the stage records, the k_temp_scaling and the superposition_* validation keys are kept - they come from the FEM, not from this fit.
def io_write_artefact(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - configuration naming the family, film and site offsets - type ThermalConfig
    fr: FitResult,  # fr = fit (mixed units) - common-pole Foster fit with residues and DC gains in K/W - type FitResult
    sidecar: dict,  # sidecar = record (mixed units) - sidecar fields to write beside the arrays - type dict
    out_dir: str | pathlib.Path = OUT_DIR,  # out_dir = directory (1) - artefact directory, the committed data directory by default - type str | pathlib.Path
) -> tuple[
    pathlib.Path,  # return[0] = npz (1) - path of the written thermal_rom/1 array file - type pathlib.Path
    pathlib.Path,  # return[1] = sidecar (1) - path of the written json sidecar - type pathlib.Path
]:
    npz_path, js_path = io_artefact_paths(cfg.family, cfg.film_nm, out_dir)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    names = list(cfg.site_offsets_um)
    order = np.argsort(fr.taus)            # the runtime reader wants taus_s strictly increasing
    np.savez(npz_path,
             taus_s=fr.taus[order],
             sources=np.array(SOURCES),
             observers=np.array(OBSERVERS),
             self_res=fr.self_res[..., order],
             cross_r_um=fr.cross_r,
             cross_res=fr.cross_res[..., order],
             site_offset_names=np.array(names),
             site_offsets_um=np.array([cfg.site_offsets_um[n] for n in names], float),
             dc_self_k_per_w=fr.dc_self,
             dc_cross_k_per_w=fr.dc_cross,
             family=np.array(cfg.family),
             film_nm=np.array(float(cfg.film_nm)),
             schema=np.array(SCHEMA))
    sidecar = dict(sidecar)
    # an existing sidecar holds FEM stage results that this fit does not reproduce.
    if js_path.exists():
        # stage results merged earlier do not depend on the Foster fit (they come from the FEM) - keep them
        old = json.loads(js_path.read_text())
        for k in ("stages", "k_temp_scaling"):
            # keep an earlier record unless the new sidecar supplies its own.
            if k in old and k not in sidecar:
                sidecar[k] = old[k]
        # the bank result does not depend on this artefact's fit - keep every superposition_* key (rel_err, note, target, pass), so a re-extraction does not drop the target/pass flags the runtime and the tests read
        for k, v in (old.get("validation") or {}).items():
            # keep an earlier superposition value unless the new sidecar supplies its own.
            if k.startswith("superposition_") and v is not None and sidecar.get("validation", {}).get(k) is None:
                sidecar.setdefault("validation", {})[k] = v
        sidecar["previous_sha256"] = old.get("sha256")
    sidecar["site_offsets_um"] = {n: list(map(float, cfg.site_offsets_um[n])) for n in names}
    sidecar.update({"schema": SCHEMA, "file": npz_path.name, "sha256": io_sha256_file(npz_path),
                    "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    js_path.write_text(json.dumps(_helper_jsonable(sidecar), indent=1))
    return (
        npz_path,
        js_path,
    )


# Merge a stage result into an existing sidecar (the npz and its sha256 are unchanged).
# section "validation" merges into validation, "top" into the top level, any other name replaces stages.<section>.
# returns False when the sidecar does not exist.
def io_update_sidecar(
    family: str,  # family = heater family (1) - heater-family hypothesis of the artefact - type str
    film_nm: float,  # film_nm = t_film (nm) - Si film thickness of the artefact - type float scalar
    section: str,  # section = section (1) - validation, top, or the name of a stage record - type str
    payload: dict,  # payload = result (mixed units) - stage result to merge into the sidecar - type dict
    out_dir: str | pathlib.Path = OUT_DIR,  # out_dir = directory (1) - artefact directory, the committed data directory by default - type str | pathlib.Path
) -> (
    bool  # return = updated (1) - True when the sidecar existed and was rewritten - type bool
):
    _, js = io_artefact_paths(family, film_nm, out_dir)
    # there is no sidecar to merge into.
    if not js.exists():
        return False
    d = json.loads(js.read_text())
    # validation results merge key by key into the validation record.
    if section == "validation":
        d.setdefault("validation", {}).update(_helper_jsonable(payload))
    # top-level results merge into the sidecar itself.
    elif section == "top":
        d.update(_helper_jsonable(payload))
    else:
        # any other section replaces its own stage record.
        d.setdefault("stages", {})[section] = _helper_jsonable(payload)
    d["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    js.write_text(json.dumps(d, indent=1))
    return True


# load an artefact as a dict of its arrays plus "sidecar".
# raises ValueError if the sha256 does not match.
# this is the same integrity check that the runtime reader makes before it uses an artefact.
def io_load_rom_artefact(
    family: str,  # family = heater family (1) - heater-family hypothesis of the artefact - type str
    film_nm: float,  # film_nm = t_film (nm) - Si film thickness of the artefact - type float scalar
    out_dir: str | pathlib.Path = OUT_DIR,  # out_dir = directory (1) - artefact directory, the committed data directory by default - type str | pathlib.Path
) -> (
    dict  # return = artefact (mixed units) - arrays keyed by name plus the parsed sidecar under "sidecar" - type dict
):
    npz, js = io_artefact_paths(family, film_nm, out_dir)
    side = json.loads(js.read_text())
    # reject an array file whose contents differ from the hash recorded in its sidecar.
    if io_sha256_file(npz) != side["sha256"]:
        raise ValueError(f"{npz.name}: sha256 does not match its sidecar")
    # copy every array out before the npz file closes.
    with np.load(npz, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    data["sidecar"] = side
    return data
