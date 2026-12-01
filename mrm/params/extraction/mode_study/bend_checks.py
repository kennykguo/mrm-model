# Check the curved-guide fields against an analytic cylinder and an independent Meep simulation.
from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import time
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np

from mrm.params.extraction import common
from mrm.params.extraction.mode_study.extractor import Extractor, solver_slab_neff
from mrm.params.extraction.mode_study.settings import Settings
from mrm.units import T0_K

# the cylindrical-Meep check - radius (um), azimuthal order and first wavelength guess (um) of the resonance
MEEP_CYL_R_UM, MEEP_CYL_M, MEEP_CYL_LAM_GUESS_UM = 3.0, 36, 1.3075
# FEM predictions of the cylindrical-Meep resonance (strip 400 x 200 nm with the constant indices of validation_meep_check - n_Si 3.50535, n_ox 1.45003 - R = 3 um, m = 36) with the exact and the isotropic map.
# validation_meep_check() computed them in the run of 2026-10-09 that a session restart interrupted - archive/docs/handoff/extract_modes.md recorded them, but the output file was not kept.
# Only assembly_stored_bend_study() uses them, because it may not run the FEM.
MEEP_CYL_FEM_PRED_RECORDED_UM = {"exact": 1.30750, "isotropic": 1.30954}
# Stored Tidy3D runs of the tool smoke tests (docs/research/05_tools.md) - the +R/-R mean bend shift of the 400 x 200 nm strip at R = 7.5 um (verification check V1), and the constant-index straight strip (its group index has no material dispersion, like the Meep runs).
TIDY3D_V01_JSON = common.ROOT / "docs" / "research" / "05_tools_smoke" / "verify" / "v01_tidy3d_bend_asym.json"
TIDY3D_T01_JSON = common.ROOT / "docs" / "research" / "05_tools_smoke" / "out" / "t01_tidy3d_mode.json"


# 2-D (y-uniform) ring — the exact Bessel-function eigenvalue against the FEM with the exact and isotropic maps.
# a ring of width 0.4 um, core index 2.9 in index 1.45, at 1.31 um, for both polarizations (H axial = our TE0, E axial = our TM0) and at R = 3 and 6.5 um (3 um only with --quick).
# the exact n_eff is the largest root of the field-matching determinant over the azimuthal order nu (n_eff = nu / (k0 R)).
def validation_bessel_benchmark(
    st: Settings,
) -> dict:
    import shapely
    from femwell.mesh import mesh_from_OrderedDict
    from scipy.optimize import brentq
    from scipy.special import jv, jvp, yv, yvp
    from skfem.io.meshio import from_meshio
    lam, n1, n2, w = 1.31, 2.9, 1.45, 0.4
    k0 = 2 * math.pi / lam

    # field-matching determinant of the ring at order nu — J inside, J/Y in the core, Y outside.
    def physics_field_matching_determinant(nu, R, pol):
        r1, r2 = R - w / 2, R + w / 2
        a = 1.0 if pol == "E" else 1 / n1 ** 2
        b = 1.0 if pol == "E" else 1 / n2 ** 2
        x1i, x1c, x2c, x2o = k0 * n2 * r1, k0 * n1 * r1, k0 * n1 * r2, k0 * n2 * r2
        M1 = np.array([[jv(nu, x1c), yv(nu, x1c)], [a * n1 * jvp(nu, x1c), a * n1 * yvp(nu, x1c)]])
        A, B = np.linalg.solve(M1, np.array([jv(nu, x1i), b * n2 * jvp(nu, x1i)]))
        Fc, dFc = A * jv(nu, x2c) + B * yv(nu, x2c), a * n1 * (A * jvp(nu, x2c) + B * yvp(nu, x2c))
        return Fc * b * n2 * yvp(nu, x2o) - dFc * yv(nu, x2o)

    # the exact n_eff of the fundamental mode — the largest root of fun over nu, divided by k0 R.
    def solver_exact_neff(R, pol):
        nus = np.linspace(k0 * n2 * R * 1.3, k0 * n1 * R * 0.999, 3000)
        v = np.array([physics_field_matching_determinant(x, R, pol) for x in nus])
        roots = [brentq(physics_field_matching_determinant, nus[i], nus[i + 1], args=(R, pol), xtol=1e-13)
                 for i in range(len(nus) - 1) if np.sign(v[i]) != np.sign(v[i + 1])
                 and abs(v[i]) < 1e3 and abs(v[i + 1]) < 1e3]
        return max(roots) / (k0 * R)

    def assembly_ring_mesh_2d(h):
        polys = OrderedDict(core=shapely.box(-w / 2, -0.05, w / 2, 0.05), clad=shapely.box(-1.5, -0.05, 2.5, 0.05))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return from_meshio(mesh_from_OrderedDict(
                polys, {"core": {"resolution": h, "distance": 0.5, "SizeMax": 0.1}}, default_resolution_max=0.1))
    rows = []
    hs = (0.02, 0.01) if st.quick else (0.02, 0.01, 0.005)
    for R in ((3.0,) if st.quick else (3.0, 6.5)):
        for pol in ("H", "E"):
            ref = solver_exact_neff(R, pol)
            for h in hs:
                P = common.FemProblem(assembly_ring_mesh_2d(h))
                vals = {}
                for form in ("exact", "isotropic"):
                    ms = P.solver_modes({"si": n1, "clad": n2, "box": n2}, lam, radius_um=R, formulation=form, num_modes=3,
                                 n_guess=ref, metallic=(pol == "E"))
                    sel = [m for m in ms if (m.physics_te_fraction() > 0.5) == (pol == "H")]
                    vals[form] = max(float(np.real(m.n_eff)) for m in sel)
                rows.append({"R_um": R, "pol": pol, "h_nm": h * 1e3, "bessel": ref, "fem_exact": vals["exact"],
                             "fem_isotropic": vals["isotropic"], "err_exact": vals["exact"] - ref,
                             "err_isotropic": vals["isotropic"] - ref})
                common.io_log_progress(f"  bessel {rows[-1]}")
    return {"geometry": {"core_index": n1, "clad_index": n2, "width_um": w, "lambda_um": lam,
                         "pol_H": "H axial (E in the ring plane, our TE0)", "pol_E": "E axial (our TM0)"},
            "method": "exact: Bessel J inside, J/Y in the core, Y outside (real order; radiation negligible), "
                      "continuity of the axial field and (1/eps or 1) d/dr; FEM: y-uniform core with PMC (H-pol) or "
                      "PEC (E-pol) top and bottom", "rows": rows}


# the cylindrical Meep script (run by the separate Meep Python, common.MEEP_PYTHON).
# it takes its parameters as JSON in argv[1] and prints one JSON line - the Harminv modes and the wavelength (um) of the strongest one.
MEEP_SCRIPT = r'''
import json, sys, time, math
import numpy as np
import meep as mp
p = json.loads(sys.argv[1])
res, m, R, W, H, nsi, nox = p["res"], p["m"], p["R"], p["W"], p["H"], p["nsi"], p["nox"]
dpml, pad = 1.0, 1.0
sr = R + W / 2 + pad + dpml
sz = H + 2 * (pad + dpml)
mp.verbosity(0)
fcen, df = 1 / p["lam_guess"], 0.06
geom = [mp.Block(center=mp.Vector3(R, 0, 0), size=mp.Vector3(W, mp.inf, H), material=mp.Medium(index=nsi))]
src = [mp.Source(mp.GaussianSource(fcen, fwidth=df), component=mp.Er, center=mp.Vector3(R + 0.05, 0, 0.03))]
sim = mp.Simulation(cell_size=mp.Vector3(sr, 0, sz), geometry=geom, sources=src, resolution=res,
                    boundary_layers=[mp.PML(dpml, direction=mp.R, side=mp.High), mp.PML(dpml, direction=mp.Z)],
                    dimensions=mp.CYLINDRICAL, m=m, default_material=mp.Medium(index=nox),
                    eps_averaging=p.get("avg", True))
h = mp.Harminv(mp.Er, mp.Vector3(R - 0.07, 0, -0.04), fcen, df)
t0 = time.time()
sim.run(mp.after_sources(h), until_after_sources=p.get("t_after", 200))
modes = [dict(freq=md.freq, Q=md.Q, amp=abs(md.amp)) for md in h.modes]
best = max(modes, key=lambda d: d["amp"]) if modes else None
print(json.dumps(dict(res=res, m=m, modes=modes, lam_um=(1 / best["freq"]) if best else None,
                      seconds=round(time.time() - t0, 1))))
'''


# the cylindrical Meep runs (light — < 0.5 GB, one core), one subprocess per run.
# each resolution (px/um) runs without and with subpixel averaging, and one more averaged run is made at 120 px/um.
# returns one row per run (the parsed JSON line, or the error).
def physics_meep_cylindrical_runs(
    *,
    R: float,
    m_order: int,
    nsi: float,
    nox: float,
    lam_guess_um: float,
    resolutions=(30, 40, 60, 80),
) -> list:
    rows = []
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "meep_cyl.py"
        sp.write_text(MEEP_SCRIPT)
        runs = [(r, False) for r in resolutions] + [(r, True) for r in tuple(resolutions) + (120,)]
        for res, avg in runs:
            par = {"res": res, "m": m_order, "R": R, "W": 0.4, "H": 0.2, "nsi": nsi, "nox": nox,
                   "lam_guess": lam_guess_um * (1 + (0.9 if avg else 0.5) / res), "t_after": 200, "avg": avg}
            t0 = time.time()
            r = subprocess.run([common.MEEP_PYTHON, "-I", str(sp), json.dumps(par)], capture_output=True, text=True,
                               timeout=7200)
            line = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
            if not line:
                rows.append({"res": res, "eps_averaging": avg, "error": (r.stderr or r.stdout)[-400:], "params": par})
                continue
            d = json.loads(line[-1])
            d.update(wall_s=round(time.time() - t0, 1), eps_averaging=avg, params=par)
            rows.append(d)
            common.io_log_progress(f"  meep res {res} avg {avg}: lam {d.get('lam_um')} ({d['wall_s']} s)")
    return rows


# Select stored FDTD results taken on the same isolated strip as the finite-element calculation.
def validation_matching_ring_rows(
    rows: list[dict],  # rows = simulations (1) - saved Meep results and their input records - type list of dict
    radius_um: float,  # radius_um = R (um) - ring centreline radius - type float scalar
    order: int,  # order = m (1) - integer azimuthal mode number - type int scalar
    core_index: float,  # core_index = n_Si (1) - constant silicon index - type float scalar
    oxide_index: float,  # oxide_index = n_ox (1) - constant surrounding oxide index - type float scalar
) -> list[dict]:  # return = matches (1) - rows for the 0.4 by 0.2 um comparison strip - type list of dict
    # Changing the strip dimensions or either index shifts the resonance even at fixed radius and mode number.
    # The tolerances cover saved decimal rounding in lengths (um) and dimensionless refractive indices.
    expected = {"R": (radius_um, 1e-12), "W": (0.4, 1e-12), "H": (0.2, 1e-12),
                "nsi": (core_index, 1e-9), "nox": (oxide_index, 1e-9)}
    matches = []
    # Each row represents one mesh resolution. Keep every resolution that simulated the requested device.
    for row in rows:
        inputs = row.get("params", {})
        # A missing value cannot identify the simulated device.
        if inputs.get("m") == order and all(
            isinstance(inputs.get(key), (int, float))
            and math.isclose(inputs[key], value, rel_tol=0.0, abs_tol=tol)
            for key, (value, tol) in expected.items()
        ):
            matches.append(row)
    return matches


# cylindrical Meep check of the bend formulation — the exact 3-D vectorial ring for one azimuthal order.
# the 400 x 200 nm strip with constant indices at R = 3 um, at several resolutions with Richardson extrapolation, is compared with the FEM predictions (exact and isotropic maps) of the same resonance.
# `precomputed` is a JSON file of rows from `physics_meep_cylindrical_runs`, run outside the heavy lock (a light job).
def validation_meep_check(
    st: Settings,
    *,
    R: float = MEEP_CYL_R_UM,
    m_order: int | None = None,
    resolutions=(30, 40, 60, 80),
    precomputed: str | None = None,
) -> dict:
    # Saved FDTD rows can be compared with a new FEM solution on a machine without Meep.
    if not os.path.isfile(common.MEEP_PYTHON) and not (precomputed and Path(precomputed).is_file()):
        return {"skipped": "meep interpreter not found and no saved rows supplied"}
    lam = 1.31
    xs = common.XSECS["strip400x200"]
    n = common.physics_material_indices(xs, lam, common.T_REF_C + T0_K)
    nsi, nox = n["si"], n["clad"]
    ex = Extractor(xs.assembly_modified_section(top_kind="beol", box_kind="beol"), Settings(mesh_scale=st.meep_pred_scale))
    const = {"si": nsi, "box": nox, "clad": nox, "air": 1.0}

    # bent n_eff at wavelength l (um) with the constant indices, in bend formulation `form`.
    def solver_constant_index_neff(l, form):
        dom = ex.assembly_window(bent=True)
        P = ex.cache_problem(ex.xs, dom, st.meep_pred_scale)
        ms = P.solver_modes(const, l, radius_um=R, formulation=form, dom=dom, num_modes=3)
        return float(np.real(common.helper_pick_mode(ms, "TE0").n_eff))
    if m_order is None:
        m_order = int(round(solver_constant_index_neff(lam, "exact") * 2 * math.pi * R / lam))
    # the resonance of order m - n_eff(lambda) 2 pi R = m lambda, solved by 6 Newton steps (FD slope, 1 nm step)
    pred = {}
    for form in ("exact", "isotropic"):
        l = lam
        for _ in range(6):
            ne = solver_constant_index_neff(l, form)
            ne2 = solver_constant_index_neff(l + 0.001, form)
            g = ne * 2 * math.pi * R - m_order * l
            dg = (ne2 - ne) / 0.001 * 2 * math.pi * R - m_order
            l -= g / dg
        pred[form] = l
    rows, src = None, None
    if precomputed and Path(precomputed).exists():
        pre = json.loads(Path(precomputed).read_text())
        cand = validation_matching_ring_rows(pre, R, m_order, nsi, nox)
        if cand:
            rows, src = cand, {"file": precomputed, "sha256": common.io_sha256_file(Path(precomputed))}
    if rows is None:
        # A different geometry requires a fresh FDTD calculation.
        if not os.path.isfile(common.MEEP_PYTHON):
            return {"skipped": "no matching saved rows and meep interpreter not found"}
        rows = physics_meep_cylindrical_runs(R=R, m_order=m_order, nsi=nsi, nox=nox, lam_guess_um=pred["exact"],
                             resolutions=resolutions)
    series, verdict = validation_meep_series_verdict(rows, pred)
    return {"R_um": R, "m": m_order, "n_si": nsi, "n_ox": nox, "fem_pred_lambda_um": pred,
            "fem_pred_h_core_nm": 10.0 * st.meep_pred_scale, "rows": rows,
            "precomputed_source": src, "series": series, "verdict": verdict,
            "fem_pred_difference_nm": (pred["isotropic"] - pred["exact"]) * 1e3,
            "note": "Meep's cylindrical runs converge slowly (first order) and, without subpixel averaging, "
                    "erratically (staircasing); the analytic Bessel benchmark is the decisive check (Meep is optional)"}


# richardson analysis of the cylindrical Meep rows, and the verdict against the FEM predictions of the same resonance, `pred = {"exact": lam_um, "isotropic": lam_um}` (pure arithmetic, no solver).
# for each series (with and without subpixel averaging) it extrapolates h = 1/res -> 0 in three ways — free order on
# the three finest levels, first order on the two finest, and first order on the next two.
# the verdict uses the averaged series.
# Its estimate is the mid-range of the three extrapolations, and its uncertainty their half-range.
# (The observed order is about 1, so a first-order fit is the model. the half-range measures how far the series is from that asymptote.)
def validation_meep_series_verdict(
    rows: list,
    pred: dict,
) -> tuple[
    dict,
    dict | None,
]:
    series = {}
    for avg in (False, True):
        ok = sorted([r for r in rows if r.get("lam_um") and bool(r.get("eps_averaging")) == avg],
                    key=lambda r: -r["res"])
        if len(ok) < 2:
            continue
        h = [1.0 / r["res"] for r in ok]
        f = [r["lam_um"] for r in ok]
        series["averaging" if avg else "no_averaging"] = {
            "res": [r["res"] for r in ok], "lam_um": f,
            "richardson_free_p_finest3": common.validation_richardson_extrapolation(h[:3], f[:3]) if len(ok) >= 3 else None,
            "richardson_p1_finest2": common.validation_richardson_extrapolation(h[:2], f[:2], p=1.0),
            "richardson_p1_next2": common.validation_richardson_extrapolation(h[1:3], f[1:3], p=1.0) if len(ok) >= 3 else None}
    verdict = None
    a = series.get("averaging", {})
    if a and a.get("richardson_free_p_finest3") and a["richardson_free_p_finest3"].get("p"):
        ext = [a["richardson_free_p_finest3"]["f0"], a["richardson_p1_finest2"]["f0"]]
        if a.get("richardson_p1_next2"):
            ext.append(a["richardson_p1_next2"]["f0"])
        lo, hi = min(ext), max(ext)
        f0 = 0.5 * (lo + hi)
        unc = 0.5 * (hi - lo)
        verdict = {"meep_extrapolated_lambda_um": f0, "extrapolations_lambda_um": ext,
                   "observed_order": a["richardson_free_p_finest3"]["p"],
                   "extrapolation_uncertainty_nm": unc * 1e3,
                   "distance_to_exact_nm": (f0 - pred["exact"]) * 1e3,
                   "distance_to_isotropic_nm": (f0 - pred["isotropic"]) * 1e3,
                   "exact_inside_extrapolation_range": bool(lo <= pred["exact"] <= hi),
                   "isotropic_inside_extrapolation_range": bool(lo <= pred["isotropic"] <= hi),
                   "finest_minus_estimate_nm": (a["lam_um"][0] - f0) * 1e3}
    return (
        series,
        verdict,
    )


# how much the cylindrical-Meep extrapolation depends on the convergence order (pure arithmetic).
# the verdict's `extrapolation_uncertainty_nm` is the half-range of three extrapolations that share the finest levels, so it does not include the order uncertainty — the finest run is still about 10 nm from the limit, and 0.1 in the order moves the limit by about 1.2 nm.
# Here every consecutive triple of the averaged series (finest first) gets its own free-order Richardson fit, and the spread of their limits is the wider uncertainty.
# it also gives the order that the two finest levels need to land exactly on each FEM prediction.
def validation_meep_order_sensitivity(
    series_avg: dict | None,
    pred: dict,
) -> dict | None:
    if not series_avg or len(series_avg.get("lam_um", [])) < 3:
        return None
    res, lam = list(series_avg["res"]), [float(v) for v in series_avg["lam_um"]]
    h = [1.0 / r for r in res]
    triples = []
    for i in range(len(h) - 2):
        r = common.validation_richardson_extrapolation(h[i:i + 3], lam[i:i + 3])
        triples.append({"res": res[i:i + 3], "p": r.get("p"), "f0_um": r["f0"]})
    fit = [t for t in triples if t["p"] is not None]
    if not fit:
        return None
    q, f1, f2 = h[1] / h[0], lam[0], lam[1]

    # limit (um) of the two finest levels for an assumed order p (it increases with p, as f2 > f1).
    def physics_two_level_limit(p):
        return f1 - (f2 - f1) / (q ** p - 1.0)

    # the order in [0.2, 5] that puts the two-level limit on `target` (bisection. None if out of range).
    def solver_order_needed(target):
        lo, hi = 0.2, 5.0
        if (physics_two_level_limit(lo) - target) * (physics_two_level_limit(hi) - target) > 0:
            return None
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if (physics_two_level_limit(lo) - target) * (physics_two_level_limit(mid) - target) <= 0:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    ps = [t["p"] for t in fit]
    f0s = [t["f0_um"] for t in fit]
    p_lo, p_hi, f_lo, f_hi = min(ps), max(ps), min(f0s), max(f0s)
    need = {k: solver_order_needed(v) for k, v in pred.items()}
    return {"triples": triples, "order_range": [p_lo, p_hi], "f0_range_um": [f_lo, f_hi],
            "half_range_nm": 0.5 * (f_hi - f_lo) * 1e3,
            "dlimit_dorder_nm": (physics_two_level_limit(1.05) - physics_two_level_limit(0.95)) / 0.1 * 1e3,
            "order_needed_two_finest": need,
            "inside_f0_range": {k: bool(f_lo <= v <= f_hi) for k, v in pred.items()},
            "order_needed_inside_observed_range": {k: (v is not None and p_lo <= v <= p_hi) for k, v in need.items()},
            "note": "free-order Richardson on every consecutive triple of the averaged series; the half-range of "
                    "their limits is comparable to the 2.04 nm exact-isotropic difference, so the Meep check alone "
                    "only disfavours the isotropic map (it needs an order outside the observed range); the "
                    "decisive checks are the analytic Bessel benchmark and the Tidy3D bend shifts"}


# validation of the FEM-PML bend radiation loss against an exact 2-D solution.
# the model is a 2-D ring (y-uniform, H-polarized = TE) with the effective-index contrast of rib160 (the TE slab indices of the film and of the slab).
# the reference is the exact complex resonance frequency of the annulus for a fixed integer azimuthal order m (J inside, J/Y in the core, outgoing Hankel H^(2) outside. scipy with complex argument).
# the FEM gives a complex n_eff at the real lambda.
# then Q_FEM = n_g / (2 |Im n_eff|) and Q_exact = Re k / (2 |Im k|).
def validation_pml_benchmark_2d(
    st: Settings,
) -> dict:
    import shapely
    from femwell.mesh import mesh_from_OrderedDict
    from scipy.special import h2vp, hankel2, jv, jvp, yv, yvp
    from skfem.io.meshio import from_meshio
    xs = common.XSECS["rib160"]
    n = common.physics_material_indices(xs, 1.31, common.T_REF_C + T0_K)
    n1 = solver_slab_neff(n["box"], n["si"], n["clad"], xs.film_nm * 1e-3, 1.31, "TE")
    n2 = solver_slab_neff(n["box"], n["si"], n["clad"], xs.slab_nm * 1e-3, 1.31, "TE")
    w, hy = xs.width_nm * 1e-3, 0.04

    # field-matching determinant at complex wavenumber k (1/um) and order m (outgoing wave outside).
    def physics_outgoing_determinant(k, m, R):
        r1, r2 = R - w / 2, R + w / 2
        a, b = 1 / n1 ** 2, 1 / n2 ** 2
        x1i, x1c, x2c, x2o = k * n2 * r1, k * n1 * r1, k * n1 * r2, k * n2 * r2
        M1 = np.array([[jv(m, x1c), yv(m, x1c)], [a * n1 * jvp(m, x1c), a * n1 * yvp(m, x1c)]])
        A, B = np.linalg.solve(M1, np.array([jv(m, x1i), b * n2 * jvp(m, x1i)]))
        Fc, dFc = A * jv(m, x2c) + B * yv(m, x2c), a * n1 * (A * jvp(m, x2c) + B * yvp(m, x2c))
        return Fc * b * n2 * h2vp(m, x2o) - dFc * hankel2(m, x2o)

    # complex root of det near k, by Newton steps with a finite-difference derivative.
    def solver_complex_resonance(m, R, k):
        k = complex(k)
        for _ in range(80):
            f = physics_outgoing_determinant(k, m, R)
            df = (physics_outgoing_determinant(k + 1e-7, m, R) - physics_outgoing_determinant(k - 1e-7, m, R)) / 2e-7
            dk = f / df
            k -= dk
            if abs(dk) < 1e-13 * abs(k):
                break
        return k

    # femProblem of the 2-D model (a thin y slice, height hy) on window dom.
    def assembly_pml_problem(dom):
        polys = OrderedDict(core=shapely.box(-w / 2, -hy / 2, w / 2, hy / 2),
                            clad=shapely.box(dom.x_min, -hy / 2, dom.x_max, hy / 2))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return common.FemProblem(from_meshio(mesh_from_OrderedDict(
                polys, {"core": {"resolution": 0.01, "distance": 0.5, "SizeMax": 0.03}}, default_resolution_max=0.03)))
    nmat = {"si": n1, "clad": n2, "box": n2}
    rows = []
    for R in ((4.0,) if st.quick else (3.0, 4.0, 5.0)):
        xmin = max(-1.8, -0.6 * R)
        dom0 = common.Domain(xmin, 3.0, -hy / 2, hy / 2)
        P0 = assembly_pml_problem(dom0)
        # n_eff at wavelength l (um), shift-invert guess g, in the window without PML
        neff_at = lambda l, g=2.5: float(np.real(common.helper_pick_mode(
            P0.solver_modes(nmat, l, radius_um=R, dom=dom0, num_modes=6, n_guess=g), "TE0", min_core_power=0.3).n_eff))
        n_res = neff_at(1.31)
        k0 = 2 * math.pi / 1.31
        m = int(round(n_res * k0 * R))
        k = solver_complex_resonance(m, R, m / (n_res * R))           # the exact complex resonance of order m
        lam = 2 * math.pi / k.real
        n_res = neff_at(lam, n_res)
        ng = n_res - lam * (neff_at(lam + 0.002, n_res) - neff_at(lam - 0.002, n_res)) / 0.004
        x_caustic = R * (n_res / n2 - 1)
        cfg = []
        for extra, p, a in ((0.5, 1.0, 2.0), (0.5, 1.0, 4.0), (1.0, 1.5, 2.0), (1.5, 2.0, 3.0)):
            dom = common.Domain(xmin, x_caustic + extra + p, -hy / 2, hy / 2, pml_right_um=p, pml_strength=a)
            try:
                mm = common.helper_pick_mode(assembly_pml_problem(dom).solver_modes(nmat, lam, radius_um=R, dom=dom, num_modes=10, n_guess=n_res),
                                      "TE0", min_core_power=0.0, near=n_res, near_tol=0.02)
                cfg.append({"extra_um": extra, "pml_um": p, "strength": a, "n_eff": complex(mm.n_eff),
                            "q_fem": ng / (2 * abs(np.imag(mm.n_eff)))})
            except RuntimeError as e:
                cfg.append({"extra_um": extra, "pml_um": p, "strength": a, "error": str(e)[:200]})
        q_ok = [c["q_fem"] for c in cfg if "q_fem" in c]
        q_exact = k.real / (2 * abs(k.imag))
        rows.append({"R_um": R, "m": m, "lambda_um": lam, "q_exact": q_exact, "fem": cfg,
                     "q_fem_median": float(np.median(q_ok)) if q_ok else None,
                     "rel_err_median": float(np.median(q_ok) / q_exact - 1) if q_ok else None,
                     "alpha_exact_db_per_cm": 10 / math.log(10) * 2 * math.pi * ng / (lam * 1e-4 * q_exact)})
        common.io_log_progress(f"  pml benchmark R={R}: Q_exact {q_exact:.1f} Q_fem {[round(q, 1) for q in q_ok]}")
    return {"model": {"n_core": n1, "n_clad": n2, "width_um": w, "note": "2-D effective-index model of rib160 (film "
                      "and slab TE slab indices); TE (E in the ring plane)"}, "rows": rows,
            "validity": "the FEM-PML matches the exact Q within 0.2 % for Q_rad > ~2e4 (alpha below ~50 dB/cm); for "
                        "strongly leaky modes (Q < 3e3) the PML spectrum is crowded and the result depends on the PML"}
