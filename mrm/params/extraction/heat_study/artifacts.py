# Read and write response arrays, measurement scales and their supporting evidence.
from __future__ import annotations

from mrm.core.files import io_sha256_file

import datetime
import json
import pathlib
import platform
import numpy as np
from mrm import materials

from mrm.params.extraction.heat_study.device import OBSERVERS, OUT_DIR, SCHEMA, SOURCES, ThermalConfig
from mrm.params.extraction.heat_study.reduction import FitResult


# diagnostics - measured heater efficiency against the FEM
# Heater tuning-efficiency hypotheses, nm/mW.
# the fsr_* entries are FSR / P_FSR, with the FSR in nm at 1.31 um named
# by the key and P_FSR = 25.45 mW (the G25 60-die median, printed).
# printed_0p44 is the printed 0.44 nm/mW -
# swept_device_0p348 is the swept device at 1.195 V (docs/VALIDATION.md, 'closure-heater-efficiency').
# the keys are saved in the sidecars.
HEATER_EFFICIENCY_NM_PER_MW = {
    "printed_0p44": 0.44,
    "fsr_1p80thz_window_b": 10.30 / 25.45,
    "fsr_1p40thz_window_a": 8.01 / 25.45,
    "fsr_1p53thz_g25_cluster": 8.76 / 25.45,
    "fsr_1p60thz_pdk_size": 9.16 / 25.45,
    "swept_device_0p348": 0.348,
}


# dlambda/dT hypotheses in pm/K at about 25 C, each with its source.
# H_solver comes from the modes artefact of the same film when it exists (else the proxy H_solver_proxy).
def physics_dlambda_dt_hypotheses(
    film_nm: float,
) -> dict:
    hyp = {"H86": {"pm_per_k": 85.9, "source": "G26 ~15 GHz/C aside (printed), the required robustness corner"},
           "materials_ceiling": {"pm_per_k": float(materials.physics_ring_thermal_shift_ceiling(1.31e-6, 298.15)[0]),
                                 "source": "mrm.materials dlambda_dt_ceiling_pm_per_k (n_eff/n_g = 0.6), 298 K"},
           "bench_62p5": {"pm_per_k": 62.5, "source": "Lightmatter bench equivalence (inferred); imec 62.54"}}
    cand = [OUT_DIR / f"modes_rib{int(film_nm)}.json"] + sorted(
        c for c in OUT_DIR.glob(f"modes_*{int(film_nm)}*.json") if not c.name.endswith(".sidecar.json"))
    cand = [c for c in cand if c.exists()]
    for c in cand:
        try:
            d = json.loads(c.read_text())
            v = d.get("dlambda_dt_pm_per_k") or d.get("data", {}).get("dlambda_dt_pm_per_k")
            tc, val = np.asarray(v["t_c"], float), np.asarray(v["value"], float)
            hyp["H_solver"] = {"pm_per_k": float(np.interp(25.0, tc, val)), "source": f"{c.name} at 25 C",
                               "sha256": io_sha256_file(c)}
            break
        except Exception:      # noqa: BLE001 - optional input - fall back below
            continue
    if "H_solver" not in hyp:
        hyp["H_solver_proxy"] = {"pm_per_k": 67.5,
                                 "source": "docs/research/06_textbook_audit.md 2.7: femwell 66-69 pm/K at 22 C "
                                           "(400x200 strip); modes artefact not available when this ran"}
    return hyp


# Diagnostic - how far the FEM heater-to-ring gain is from what the measured heater efficiency needs.
# rom_dc_scale = efficiency_measured / (Z_FEM * dlambda/dT), for every pair of a dlambda/dT hypothesis and an efficiency hypothesis.
# 1 means that the FEM reproduces the measurement.
# a value outside [0.5, 2] is flagged (warn).
# Also the heater-to-ring gain (K/mW) each pair requires.
# z_heater_ring_k_per_w - the FEM DC gain, K/W.
def physics_rom_dc_scale(
    z_heater_ring_k_per_w: float,
    film_nm: float,
) -> dict:
    z = z_heater_ring_k_per_w * 1e-3     # K/mW
    hyp = physics_dlambda_dt_hypotheses(film_nm)
    tab = {}
    for hyp_key, hyp_rec in hyp.items():
        for eff_key, eff_nm_per_mw in HEATER_EFFICIENCY_NM_PER_MW.items():
            scale = eff_nm_per_mw * 1e3 / (z * hyp_rec["pm_per_k"])
            tab[f"{hyp_key}|{eff_key}"] = {
                "rom_dc_scale": float(scale),
                "required_z_k_per_mw": float(eff_nm_per_mw * 1e3 / hyp_rec["pm_per_k"]),
                "warn": bool(scale < 0.5 or scale > 2.0)}
    return {"z_fem_heater_ring_k_per_mw": float(z), "dlambda_dt_hypotheses": hyp,
            "efficiency_nm_per_mw": HEATER_EFFICIENCY_NM_PER_MW,
            "table": tab, "definition": "efficiency_measured / (Z_FEM(0) * dlambda/dT)"}


# artefact files
# Python and solver package versions, for the sidecar.
def helper_tool_versions() -> dict:
    import gmsh
    import scipy
    import skfem
    out = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
           "scikit-fem": skfem.__version__, "gmsh": gmsh.__version__}
    for mod in ("femwell", "pyamg", "meshio"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:      # noqa: BLE001
            out[mod] = None
    return out




# (npz path, sidecar json path) of the ROM artefact of a family and film (nm).
def io_artefact_paths(
    family: str,
    film_nm: float,
    out_dir=OUT_DIR,
):
    out_dir = pathlib.Path(out_dir)
    stem = f"thermal_rom_{family}_{int(film_nm)}"
    return (
        out_dir / f"{stem}.npz",
        out_dir / f"{stem}.json",
    )


# convert containers and numpy values to JSON-compatible types.
# map non-finite Python floats to None.
def _helper_jsonable(
    x,
):
    if isinstance(x, dict):
        return {str(k): _helper_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_helper_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _helper_jsonable(x.tolist())
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


# write the thermal_rom/1 .npz and its sidecar .json.
# returns both paths.
# the poles are stored fastest first (taus_s increasing).
# if a sidecar already exists, the stage records, the k_temp_scaling and the superposition_* validation keys are kept - they come from the FEM, not from this fit.
def io_write_artefact(
    cfg: ThermalConfig,
    fr: FitResult,
    sidecar: dict,
    out_dir=OUT_DIR,
):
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
    if js_path.exists():
        # stage results merged earlier do not depend on the Foster fit (they come from the FEM) - keep them
        old = json.loads(js_path.read_text())
        for k in ("stages", "k_temp_scaling"):
            if k in old and k not in sidecar:
                sidecar[k] = old[k]
        # the bank result does not depend on this artefact's fit - keep every superposition_* key (rel_err, note, target, pass), so a re-extraction does not drop the target/pass flags the runtime and the tests read
        for k, v in (old.get("validation") or {}).items():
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
    family: str,
    film_nm: float,
    section: str,
    payload: dict,
    out_dir=OUT_DIR,
) -> bool:
    _, js = io_artefact_paths(family, film_nm, out_dir)
    if not js.exists():
        return False
    d = json.loads(js.read_text())
    if section == "validation":
        d.setdefault("validation", {}).update(_helper_jsonable(payload))
    elif section == "top":
        d.update(_helper_jsonable(payload))
    else:
        d.setdefault("stages", {})[section] = _helper_jsonable(payload)
    d["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    js.write_text(json.dumps(d, indent=1))
    return True


# load an artefact as a dict of its arrays plus "sidecar".
# raises ValueError if the sha256 does not match.
# this is the same integrity check that the runtime reader makes before it uses an artefact.
def io_load_rom_artefact(
    family: str,
    film_nm: float,
    out_dir=OUT_DIR,
) -> dict:
    npz, js = io_artefact_paths(family, film_nm, out_dir)
    side = json.loads(js.read_text())
    if io_sha256_file(npz) != side["sha256"]:
        raise ValueError(f"{npz.name}: sha256 does not match its sidecar")
    with np.load(npz, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    data["sidecar"] = side
    return data
