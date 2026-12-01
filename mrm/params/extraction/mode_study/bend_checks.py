# Check the curved-guide fields against an analytic cylinder and an independent Meep simulation.
from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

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


# field-matching determinant of the 2-D ring at order nu — J inside, J/Y in the core, Y outside.
def physics_field_matching_determinant(
    nu: float,  # nu = nu (1) - real azimuthal order - type float scalar
    R: float,  # R = R (um) - ring centreline radius - type float scalar
    pol: str,  # pol = polarization (1) - "E" for E axial, any other value H axial - type str
    w: float,  # w = w (um) - ring core width - type float scalar
    n1: float,  # n1 = n1 (1) - core index - type float scalar
    n2: float,  # n2 = n2 (1) - index inside and outside the core - type float scalar
    k0: float,  # k0 = k0 (rad/um) - vacuum wavenumber 2 pi / lambda - type float scalar
) -> (
    float  # return = det (1) - field-matching residual at the outer core edge - type float scalar
):
    from scipy.special import jv, jvp, yv, yvp
    # r1 and r2 are the inner and outer core radii.
    r1, r2 = R - w / 2, R + w / 2
    # a is the core d/dr weight - 1 for E axial and 1/n1^2 for H axial.
    a = 1.0 if pol == "E" else 1 / n1 ** 2
    # b is the cladding d/dr weight - 1 for E axial and 1/n2^2 for H axial.
    b = 1.0 if pol == "E" else 1 / n2 ** 2
    # Bessel arguments k0 n r at both edges, inside and outside the core.
    x1i, x1c, x2c, x2o = k0 * n2 * r1, k0 * n1 * r1, k0 * n1 * r2, k0 * n2 * r2
    # M1 holds the core J and Y values and weighted derivatives at r1.
    M1 = np.array([[jv(nu, x1c), yv(nu, x1c)], [a * n1 * jvp(nu, x1c), a * n1 * yvp(nu, x1c)]])
    # A is the core J amplitude and B is the core Y amplitude that match the inner J field at r1.
    A, B = np.linalg.solve(M1, np.array([jv(nu, x1i), b * n2 * jvp(nu, x1i)]))
    # the core field and its weighted derivative at r2.
    Fc, dFc = A * jv(nu, x2c) + B * yv(nu, x2c), a * n1 * (A * jvp(nu, x2c) + B * yvp(nu, x2c))
    # mismatch with an outside Y field at r2.
    return Fc * b * n2 * yvp(nu, x2o) - dFc * yv(nu, x2o)


# the exact n_eff of the 2-D ring's fundamental mode — the largest root of the determinant over nu, divided by k0 R.
def solver_exact_neff(
    R: float,  # R = R (um) - ring centreline radius - type float scalar
    pol: str,  # pol = polarization (1) - "E" or "H" axial field - type str
    w: float,  # w = w (um) - ring core width - type float scalar
    n1: float,  # n1 = n1 (1) - core index - type float scalar
    n2: float,  # n2 = n2 (1) - index inside and outside the core - type float scalar
    k0: float,  # k0 = k0 (rad/um) - vacuum wavenumber 2 pi / lambda - type float scalar
) -> (
    float  # return = n_eff (1) - exact effective index at the centreline - type float scalar
):
    from scipy.optimize import brentq
    # 3000 orders from 1.3 k0 n2 R to 0.999 k0 n1 R.
    nus = np.linspace(k0 * n2 * R * 1.3, k0 * n1 * R * 0.999, 3000)
    v = np.array([physics_field_matching_determinant(x, R, pol, w, n1, n2, k0) for x in nus])
    # Brent roots at each sign change whose bracketing values are below 1e3.
    roots = [brentq(physics_field_matching_determinant, nus[i], nus[i + 1], args=(R, pol, w, n1, n2, k0), xtol=1e-13)
             for i in range(len(nus) - 1) if np.sign(v[i]) != np.sign(v[i + 1])
             and abs(v[i]) < 1e3 and abs(v[i + 1]) < 1e3]
    # n_eff = nu / (k0 R) of the largest root.
    return max(roots) / (k0 * R)


# y-uniform 2-D ring mesh - a core of width w and the cladding, 0.1 um tall, core size h.
def assembly_ring_mesh_2d(
    h: float,  # h = h (um) - element size in the core - type float scalar
    w: float,  # w = w (um) - ring core width - type float scalar
) -> (
    Any  # return = mesh (um) - scikit-fem triangle mesh with core and clad subdomains - type skfem Mesh
):
    import shapely
    from femwell.mesh import mesh_from_OrderedDict
    from skfem.io.meshio import from_meshio
    # core from -w/2 to w/2 and cladding from -1.5 to 2.5 um.
    polys = OrderedDict(core=shapely.box(-w / 2, -0.05, w / 2, 0.05), clad=shapely.box(-1.5, -0.05, 2.5, 0.05))
    # mesh the polygons and convert to scikit-fem.
    return from_meshio(mesh_from_OrderedDict(
        polys, {"core": {"resolution": h, "distance": 0.5, "SizeMax": 0.1}}, default_resolution_max=0.1))


# 2-D (y-uniform) ring — the exact Bessel-function eigenvalue against the FEM with the exact and isotropic maps.
# a ring of width 0.4 um, core index 2.9 in index 1.45, at 1.31 um, for both polarizations (H axial = our TE0, E axial = our TM0) and at R = 3 and 6.5 um (3 um only with --quick).
# the exact n_eff is the largest root of the field-matching determinant over the azimuthal order nu (n_eff = nu / (k0 R)).
def validation_bessel_benchmark(
    st: Settings,  # st = settings (mixed units) - study settings, of which only quick is read - type Settings
) -> (
    dict  # return = benchmark (mixed units) - geometry, method and rows of exact and FEM n_eff per radius, polarization and mesh - type dict
):
    # wavelength in um, core and cladding indices, and ring width in um.
    lam, n1, n2, w = 1.31, 2.9, 1.45, 0.4
    # k0 = 2 pi / lambda in rad/um.
    k0 = 2 * math.pi / lam
    rows = []
    # a quick run uses two mesh sizes in um instead of three.
    hs = (0.02, 0.01) if st.quick else (0.02, 0.01, 0.005)
    # a quick run uses only R = 3 um.
    for R in ((3.0,) if st.quick else (3.0, 6.5)):
        # loop over both polarizations.
        for pol in ("H", "E"):
            ref = solver_exact_neff(R, pol, w, n1, n2, k0)
            # each mesh size.
            for h in hs:
                P = common.FemProblem(assembly_ring_mesh_2d(h, w))
                vals = {}
                # both bend formulations.
                for form in ("exact", "isotropic"):
                    # E axial uses PEC walls, H axial the natural boundary.
                    ms = P.solver_modes({"si": n1, "clad": n2, "box": n2}, lam, radius_um=R, formulation=form, num_modes=3,
                                 n_guess=ref, metallic=(pol == "E"))
                    # keep the modes of this polarization and take the highest n_eff.
                    sel = [m for m in ms if (m.physics_te_fraction() > 0.5) == (pol == "H")]
                    vals[form] = max(float(np.real(m.n_eff)) for m in sel)
                # errors are FEM - exact, and h is recorded in nm.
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
    R: float,  # R = R (um) - ring radius - type float scalar
    m_order: int,  # m_order = m (1) - azimuthal order - type int scalar
    nsi: float,  # nsi = n_Si (1) - constant Si index - type float scalar
    nox: float,  # nox = n_ox (1) - constant oxide index - type float scalar
    lam_guess_um: float,  # lam_guess_um = lambda_guess (um) - first guess of the resonance wavelength - type float scalar
    resolutions: tuple = (30, 40, 60, 80),  # resolutions = resolution (px/um) - Meep resolutions - type tuple of int
) -> (
    list  # return = rows (mixed units) - parsed run record or error for each run - type list of dict
):
    rows = []
    # the script lives in a temporary directory for the duration of the runs.
    with tempfile.TemporaryDirectory() as td:
        # sp is the script path inside the temporary directory.
        sp = Path(td) / "meep_cyl.py"
        sp.write_text(MEEP_SCRIPT)
        # every resolution without averaging, then with averaging plus 120 px/um.
        runs = [(r, False) for r in resolutions] + [(r, True) for r in tuple(resolutions) + (120,)]
        # one subprocess per run.
        for res, avg in runs:
            # the guess is raised by 0.9/res with averaging and 0.5/res without.
            par = {"res": res, "m": m_order, "R": R, "W": 0.4, "H": 0.2, "nsi": nsi, "nox": nox,
                   "lam_guess": lam_guess_um * (1 + (0.9 if avg else 0.5) / res), "t_after": 200, "avg": avg}
            t0 = time.time()
            # r is the finished Meep subprocess, limited to 7200 s.
            r = subprocess.run([common.MEEP_PYTHON, "-I", str(sp), json.dumps(par)], capture_output=True, text=True,
                               timeout=7200)
            # the result is the JSON line of the output.
            line = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
            # a run without a JSON line records its last 400 characters of output.
            if not line:
                rows.append({"res": res, "eps_averaging": avg, "error": (r.stderr or r.stdout)[-400:], "params": par})
                # move on to the next run.
                continue
            # d is the parsed run record from the last JSON line.
            d = json.loads(line[-1])
            # add the wall time in s and the inputs.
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
) -> (
    list[dict]  # return = matches (1) - rows for the 0.4 by 0.2 um comparison strip - type list of dict
):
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


# bent n_eff at wavelength l (um) with the constant indices, in bend formulation `form`.
def solver_constant_index_neff(
    l: float,  # l = lambda (um) - wavelength - type float scalar
    form: str,  # form = formulation (1) - "exact" or "isotropic" bend transform - type str
    *,
    ex: Extractor,  # ex = extractor (mixed units) - mode solver of the Meep comparison strip - type Extractor
    st: Settings,  # st = settings (mixed units) - study settings, of which meep_pred_scale is read - type Settings
    R: float,  # R = R (um) - ring radius - type float scalar
    const: dict,  # const = n (1) - constant index keyed by material - type dict
) -> (
    float  # return = n_eff (1) - real TE0 effective index - type float scalar
):
    dom = ex.assembly_window(bent=True)
    P = ex.cache_problem(ex.xs, dom, st.meep_pred_scale)
    ms = P.solver_modes(const, l, radius_um=R, formulation=form, dom=dom, num_modes=3)
    # Re(n_eff) of the TE0 mode.
    return float(np.real(common.helper_pick_mode(ms, "TE0").n_eff))


# cylindrical Meep check of the bend formulation — the exact 3-D vectorial ring for one azimuthal order.
# the 400 x 200 nm strip with constant indices at R = 3 um, at several resolutions with Richardson extrapolation, is compared with the FEM predictions (exact and isotropic maps) of the same resonance.
# `precomputed` is a JSON file of rows from `physics_meep_cylindrical_runs`, run outside the heavy lock (a light job).
def validation_meep_check(
    st: Settings,  # st = settings (mixed units) - study settings with the FEM prediction mesh scale - type Settings
    *,
    R: float = MEEP_CYL_R_UM,  # R = R (um) - ring radius - type float scalar
    m_order: int | None = None,  # m_order = m (1) - azimuthal order, or None to take it from the FEM n_eff - type int | None
    resolutions: tuple = (30, 40, 60, 80),  # resolutions = resolution (px/um) - Meep resolutions of fresh runs - type tuple of int
    precomputed: str | None = None,  # precomputed = rows file (1) - path of saved Meep rows, or None - type str | None
) -> (
    dict  # return = check (mixed units) - FEM predictions in um, Meep rows, series, verdict, or a skipped note - type dict
):
    # Saved FDTD rows can be compared with a new FEM solution on a machine without Meep.
    if not os.path.isfile(common.MEEP_PYTHON) and not (precomputed and Path(precomputed).is_file()):
        return {"skipped": "meep interpreter not found and no saved rows supplied"}
    # wavelength in um.
    lam = 1.31
    xs = common.XSECS["strip400x200"]
    # constant Si and oxide indices at 1.31 um and T_ref in K.
    n = common.physics_material_indices(xs, lam, common.T_REF_C + T0_K)
    nsi, nox = n["si"], n["clad"]
    ex = Extractor(xs.assembly_modified_section(top_kind="beol", box_kind="beol"), Settings(mesh_scale=st.meep_pred_scale))
    const = {"si": nsi, "box": nox, "clad": nox, "air": 1.0}
    # without an order, take the nearest integer m = n_eff 2 pi R / lambda.
    if m_order is None:
        # m = round(n_eff 2 pi R / lambda).
        m_order = int(round(solver_constant_index_neff(lam, "exact", ex=ex, st=st, R=R, const=const) * 2 * math.pi * R / lam))
    # the resonance of order m - n_eff(lambda) 2 pi R = m lambda, solved by 6 Newton steps (FD slope, 1 nm step)
    pred = {}
    # predict the resonance with each formulation.
    for form in ("exact", "isotropic"):
        l = lam
        # take 6 Newton steps from lambda = 1.31 um.
        for _ in range(6):
            # ne and ne2 are n_eff at lambda and at lambda + 1 nm.
            ne = solver_constant_index_neff(l, form, ex=ex, st=st, R=R, const=const)
            ne2 = solver_constant_index_neff(l + 0.001, form, ex=ex, st=st, R=R, const=const)
            # g = n_eff 2 pi R - m lambda.
            g = ne * 2 * math.pi * R - m_order * l
            # dg/dlambda = (dn_eff/dlambda) 2 pi R - m, with the slope from a 1 nm step.
            dg = (ne2 - ne) / 0.001 * 2 * math.pi * R - m_order
            # Newton update lambda -= g / dg.
            l -= g / dg
        pred[form] = l
    rows, src = None, None
    # use saved rows when the file exists.
    if precomputed and Path(precomputed).exists():
        pre = json.loads(Path(precomputed).read_text())
        cand = validation_matching_ring_rows(pre, R, m_order, nsi, nox)
        # keep them only when some match this ring, recording their file and hash.
        if cand:
            rows, src = cand, {"file": precomputed, "sha256": common.io_sha256_file(Path(precomputed))}
    if rows is None:
        # A different geometry requires a fresh FDTD calculation.
        if not os.path.isfile(common.MEEP_PYTHON):
            return {"skipped": "no matching saved rows and meep interpreter not found"}
        rows = physics_meep_cylindrical_runs(R=R, m_order=m_order, nsi=nsi, nox=nox, lam_guess_um=pred["exact"],
                             resolutions=resolutions)
    series, verdict = validation_meep_series_verdict(rows, pred)
    # the FEM h_core = 10 nm x scale, and the isotropic - exact difference in nm.
    return {"R_um": R, "m": m_order, "n_si": nsi, "n_ox": nox, "fem_pred_lambda_um": pred,
            "fem_pred_h_core_nm": 10.0 * st.meep_pred_scale, "rows": rows,
            "precomputed_source": src, "series": series, "verdict": verdict,
            "fem_pred_difference_nm": (pred["isotropic"] - pred["exact"]) * 1e3,
            "note": "Meep's cylindrical runs converge slowly (first order) and, without subpixel averaging, "
                    "erratically (staircasing); the analytic Bessel benchmark is the decisive check (Meep is optional)"}


# sort key that puts the highest Meep resolution, the finest mesh, first.
def helper_finest_first(
    row: dict,  # row = Meep row (mixed units) - run record with res in px/um - type dict
) -> (
    float  # return = key (um/px) - negated resolution -res - type float scalar
):
    # the negated resolution sorts the finest run first.
    return -row["res"]


# richardson analysis of the cylindrical Meep rows, and the verdict against the FEM predictions of the same resonance, `pred = {"exact": lam_um, "isotropic": lam_um}` (pure arithmetic, no solver).
# for each series (with and without subpixel averaging) it extrapolates h = 1/res -> 0 in three ways — free order on
# the three finest levels, first order on the two finest, and first order on the next two.
# the verdict uses the averaged series.
# Its estimate is the mid-range of the three extrapolations, and its uncertainty their half-range.
# (The observed order is about 1, so a first-order fit is the model. the half-range measures how far the series is from that asymptote.)
def validation_meep_series_verdict(
    rows: list,  # rows = Meep rows (mixed units) - run records with res in px/um and lam_um in um - type list of dict
    pred: dict,  # pred = predictions (um) - FEM resonance wavelength keyed by exact and isotropic - type dict
) -> tuple[
    dict,  # return[0] = series (mixed units) - resolutions, wavelengths and three extrapolations per averaging setting - type dict
    dict | None,  # return[1] = verdict (mixed units) - Meep estimate and distances in nm, or None without a free-order fit - type dict | None
]:
    series = {}
    # analyse the runs without and with subpixel averaging.
    for avg in (False, True):
        # successful runs of this setting, finest first.
        ok = sorted([r for r in rows if r.get("lam_um") and bool(r.get("eps_averaging")) == avg],
                    key=helper_finest_first)
        # an extrapolation needs two runs.
        if len(ok) < 2:
            continue
        # h = 1/res in um.
        h = [1.0 / r["res"] for r in ok]
        f = [r["lam_um"] for r in ok]
        # free order on the three finest, first order on the two finest and on the next two, the three-level fits needing three runs.
        series["averaging" if avg else "no_averaging"] = {
            "res": [r["res"] for r in ok], "lam_um": f,
            "richardson_free_p_finest3": common.validation_richardson_extrapolation(h[:3], f[:3]) if len(ok) >= 3 else None,
            "richardson_p1_finest2": common.validation_richardson_extrapolation(h[:2], f[:2], p=1.0),
            "richardson_p1_next2": common.validation_richardson_extrapolation(h[1:3], f[1:3], p=1.0) if len(ok) >= 3 else None}
    verdict = None
    # the verdict uses the averaged series.
    a = series.get("averaging", {})
    # it needs a free-order fit with a fitted order.
    if a and a.get("richardson_free_p_finest3") and a["richardson_free_p_finest3"].get("p"):
        # ext holds the limits of the extrapolations that exist.
        ext = [a["richardson_free_p_finest3"]["f0"], a["richardson_p1_finest2"]["f0"]]
        # add the next-two first-order limit when it exists.
        if a.get("richardson_p1_next2"):
            ext.append(a["richardson_p1_next2"]["f0"])
        lo, hi = min(ext), max(ext)
        # the estimate is the mid-range of the limits.
        f0 = 0.5 * (lo + hi)
        # the uncertainty is their half-range.
        unc = 0.5 * (hi - lo)
        # distances and uncertainty converted from um to nm.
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


# limit (um) of the two finest levels for an assumed order p (it increases with p, as f2 > f1).
def physics_two_level_limit(
    p: float,  # p = p (1) - assumed convergence order - type float scalar
    q: float,  # q = q (1) - step ratio h2 / h1 of the two finest levels - type float scalar
    f1: float,  # f1 = f1 (um) - wavelength of the finest level - type float scalar
    f2: float,  # f2 = f2 (um) - wavelength of the next level - type float scalar
) -> (
    float  # return = f0 (um) - two-level Richardson limit - type float scalar
):
    # f0 = f1 - (f2 - f1) / (q^p - 1).
    return f1 - (f2 - f1) / (q ** p - 1.0)


# the order in [0.2, 5] that puts the two-level limit on `target` (bisection. None if out of range).
def solver_order_needed(
    target: float,  # target = lambda (um) - limit to reach - type float scalar
    q: float,  # q = q (1) - step ratio h2 / h1 of the two finest levels - type float scalar
    f1: float,  # f1 = f1 (um) - wavelength of the finest level - type float scalar
    f2: float,  # f2 = f2 (um) - wavelength of the next level - type float scalar
) -> (
    float | None  # return = p (1) - required order, or None outside [0.2, 5] - type float | None
):
    lo, hi = 0.2, 5.0
    # no sign change means no order in range reaches the target.
    if (physics_two_level_limit(lo, q, f1, f2) - target) * (physics_two_level_limit(hi, q, f1, f2) - target) > 0:
        return None
    # 200 bisection steps.
    for _ in range(200):
        # mid is the interval midpoint.
        mid = 0.5 * (lo + hi)
        # keep the half that still brackets the target.
        if (physics_two_level_limit(lo, q, f1, f2) - target) * (physics_two_level_limit(mid, q, f1, f2) - target) <= 0:
            hi = mid
        else:
            # the target lies in the upper half.
            lo = mid
    # the order is the final midpoint.
    return 0.5 * (lo + hi)


# how much the cylindrical-Meep extrapolation depends on the convergence order (pure arithmetic).
# the verdict's `extrapolation_uncertainty_nm` is the half-range of three extrapolations that share the finest levels, so it does not include the order uncertainty — the finest run is still about 10 nm from the limit, and 0.1 in the order moves the limit by about 1.2 nm.
# Here every consecutive triple of the averaged series (finest first) gets its own free-order Richardson fit, and the spread of their limits is the wider uncertainty.
# it also gives the order that the two finest levels need to land exactly on each FEM prediction.
def validation_meep_order_sensitivity(
    series_avg: dict | None,  # series_avg = averaged series (mixed units) - res in px/um and lam_um in um, finest first, or None - type dict | None
    pred: dict,  # pred = predictions (um) - FEM resonance wavelength keyed by exact and isotropic - type dict
) -> (
    dict | None  # return = sensitivity (mixed units) - triple fits, order and limit ranges, dlimit/dorder and needed orders, or None - type dict | None
):
    # consecutive triples need at least three runs.
    if not series_avg or len(series_avg.get("lam_um", [])) < 3:
        return None
    res, lam = list(series_avg["res"]), [float(v) for v in series_avg["lam_um"]]
    # h = 1/res in um.
    h = [1.0 / r for r in res]
    triples = []
    # a free-order fit of each consecutive triple.
    for i in range(len(h) - 2):
        # r is the free-order fit of levels i to i + 2.
        r = common.validation_richardson_extrapolation(h[i:i + 3], lam[i:i + 3])
        triples.append({"res": res[i:i + 3], "p": r.get("p"), "f0_um": r["f0"]})
    fit = [t for t in triples if t["p"] is not None]
    # without a fitted order there is no range to report.
    if not fit:
        return None
    # q = h2 / h1 is the step ratio of the two finest levels, with their wavelengths f1 and f2.
    q, f1, f2 = h[1] / h[0], lam[0], lam[1]
    # ranges of the fitted orders and limits.
    ps = [t["p"] for t in fit]
    f0s = [t["f0_um"] for t in fit]
    p_lo, p_hi, f_lo, f_hi = min(ps), max(ps), min(f0s), max(f0s)
    need = {k: solver_order_needed(v, q, f1, f2) for k, v in pred.items()}
    # half-range in nm, and dlimit/dorder by a central difference over p = 0.95 to 1.05 in nm.
    return {"triples": triples, "order_range": [p_lo, p_hi], "f0_range_um": [f_lo, f_hi],
            "half_range_nm": 0.5 * (f_hi - f_lo) * 1e3,
            "dlimit_dorder_nm": (physics_two_level_limit(1.05, q, f1, f2) - physics_two_level_limit(0.95, q, f1, f2)) / 0.1 * 1e3,
            "order_needed_two_finest": need,
            "inside_f0_range": {k: bool(f_lo <= v <= f_hi) for k, v in pred.items()},
            "order_needed_inside_observed_range": {k: (v is not None and p_lo <= v <= p_hi) for k, v in need.items()},
            "note": "free-order Richardson on every consecutive triple of the averaged series; the half-range of "
                    "their limits is comparable to the 2.04 nm exact-isotropic difference, so the Meep check alone "
                    "only disfavours the isotropic map (it needs an order outside the observed range); the "
                    "decisive checks are the analytic Bessel benchmark and the Tidy3D bend shifts"}


# field-matching determinant of the 2-D ring at complex wavenumber k (1/um) and order m (outgoing wave outside).
def physics_outgoing_determinant(
    k: complex,  # k = k (1/um) - complex vacuum wavenumber - type complex scalar
    m: int,  # m = m (1) - azimuthal order - type int scalar
    R: float,  # R = R (um) - ring centreline radius - type float scalar
    w: float,  # w = w (um) - ring core width - type float scalar
    n1: float,  # n1 = n1 (1) - core index - type float scalar
    n2: float,  # n2 = n2 (1) - index inside and outside the core - type float scalar
) -> (
    complex  # return = det (1) - field-matching residual with an outgoing wave outside - type complex scalar
):
    from scipy.special import h2vp, hankel2, jv, jvp, yv, yvp
    # r1 and r2 are the inner and outer core radii.
    r1, r2 = R - w / 2, R + w / 2
    # a is the core d/dr weight 1/n1^2 and b is the cladding weight 1/n2^2, for H polarization.
    a, b = 1 / n1 ** 2, 1 / n2 ** 2
    # Bessel arguments k n r at both edges, inside and outside the core.
    x1i, x1c, x2c, x2o = k * n2 * r1, k * n1 * r1, k * n1 * r2, k * n2 * r2
    # M1 holds the core J and Y values and weighted derivatives at r1.
    M1 = np.array([[jv(m, x1c), yv(m, x1c)], [a * n1 * jvp(m, x1c), a * n1 * yvp(m, x1c)]])
    # A is the core J amplitude and B is the core Y amplitude that match the inner J field at r1.
    A, B = np.linalg.solve(M1, np.array([jv(m, x1i), b * n2 * jvp(m, x1i)]))
    # the core field and its weighted derivative at r2.
    Fc, dFc = A * jv(m, x2c) + B * yv(m, x2c), a * n1 * (A * jvp(m, x2c) + B * yvp(m, x2c))
    # mismatch with an outgoing Hankel H^(2) field at r2.
    return Fc * b * n2 * h2vp(m, x2o) - dFc * hankel2(m, x2o)


# complex root of the outgoing-wave determinant near k, by Newton steps with a finite-difference derivative.
def solver_complex_resonance(
    m: int,  # m = m (1) - azimuthal order - type int scalar
    R: float,  # R = R (um) - ring centreline radius - type float scalar
    k: complex,  # k = k (1/um) - starting wavenumber - type complex scalar
    w: float,  # w = w (um) - ring core width - type float scalar
    n1: float,  # n1 = n1 (1) - core index - type float scalar
    n2: float,  # n2 = n2 (1) - index inside and outside the core - type float scalar
) -> (
    complex  # return = k (1/um) - complex resonance wavenumber - type complex scalar
):
    k = complex(k)
    # at most 80 Newton steps.
    for _ in range(80):
        f = physics_outgoing_determinant(k, m, R, w, n1, n2)
        # central difference with step 1e-7 in k.
        df = (physics_outgoing_determinant(k + 1e-7, m, R, w, n1, n2) - physics_outgoing_determinant(k - 1e-7, m, R, w, n1, n2)) / 2e-7
        # Newton step dk = f / f'.
        dk = f / df
        k -= dk
        # stop once the step is below 1e-13 of |k|.
        if abs(dk) < 1e-13 * abs(k):
            # the root has converged.
            break
    # k is the converged root, or the last iterate after 80 steps.
    return k


# femProblem of the 2-D model (a thin y slice, height hy) on window dom.
def assembly_pml_problem(
    dom: common.Domain,  # dom = window (um) - window with any PML - type common.Domain
    w: float,  # w = w (um) - ring core width - type float scalar
    hy: float,  # hy = h_y (um) - height of the y slice - type float scalar
) -> (
    common.FemProblem  # return = problem (mixed units) - FEM problem of the slice - type common.FemProblem
):
    import shapely
    from femwell.mesh import mesh_from_OrderedDict
    from skfem.io.meshio import from_meshio
    # the core and the cladding across the window, both hy tall.
    polys = OrderedDict(core=shapely.box(-w / 2, -hy / 2, w / 2, hy / 2),
                        clad=shapely.box(dom.x_min, -hy / 2, dom.x_max, hy / 2))
    # mesh the polygons and build the problem.
    return common.FemProblem(from_meshio(mesh_from_OrderedDict(
        polys, {"core": {"resolution": 0.01, "distance": 0.5, "SizeMax": 0.03}}, default_resolution_max=0.03)))


# n_eff at wavelength l (um), shift-invert guess g, in the window without PML.
def solver_window_neff(
    l: float,  # l = lambda (um) - wavelength - type float scalar
    g: float = 2.5,  # g = n_guess (1) - shift-invert index guess - type float scalar
    *,
    problem: common.FemProblem,  # problem = problem (mixed units) - FEM problem of the slice without PML - type common.FemProblem
    nmat: dict,  # nmat = n (1) - effective index keyed by material - type dict
    R: float,  # R = R (um) - ring centreline radius - type float scalar
    dom: common.Domain,  # dom = window (um) - window without PML - type common.Domain
) -> (
    float  # return = n_eff (1) - real TE0 effective index - type float scalar
):
    # Re(n_eff) of the TE0 mode with at least 0.3 of its power in the core.
    return float(np.real(common.helper_pick_mode(
        problem.solver_modes(nmat, l, radius_um=R, dom=dom, num_modes=6, n_guess=g), "TE0", min_core_power=0.3).n_eff))


# validation of the FEM-PML bend radiation loss against an exact 2-D solution.
# the model is a 2-D ring (y-uniform, H-polarized = TE) with the effective-index contrast of rib160 (the TE slab indices of the film and of the slab).
# the reference is the exact complex resonance frequency of the annulus for a fixed integer azimuthal order m (J inside, J/Y in the core, outgoing Hankel H^(2) outside. scipy with complex argument).
# the FEM gives a complex n_eff at the real lambda.
# then Q_FEM = n_g / (2 |Im n_eff|) and Q_exact = Re k / (2 |Im k|).
def validation_pml_benchmark_2d(
    st: Settings,  # st = settings (mixed units) - study settings, of which only quick is read - type Settings
) -> (
    dict  # return = benchmark (mixed units) - model indices, rows of exact and FEM Q per radius, and the validity note - type dict
):
    xs = common.XSECS["rib160"]
    # material indices at 1.31 um and T_ref in K.
    n = common.physics_material_indices(xs, 1.31, common.T_REF_C + T0_K)
    # n1 is the TE slab index of the film and n2 that of the slab, thicknesses converted from nm to um.
    n1 = solver_slab_neff(n["box"], n["si"], n["clad"], xs.film_nm * 1e-3, 1.31, "TE")
    n2 = solver_slab_neff(n["box"], n["si"], n["clad"], xs.slab_nm * 1e-3, 1.31, "TE")
    # w is the core width in um and hy the slice height in um.
    w, hy = xs.width_nm * 1e-3, 0.04
    nmat = {"si": n1, "clad": n2, "box": n2}
    rows = []
    # a quick run uses only R = 4 um.
    for R in ((4.0,) if st.quick else (3.0, 4.0, 5.0)):
        # the inner window edge is at -0.6 R, no further than -1.8 um.
        xmin = max(-1.8, -0.6 * R)
        # the window without PML reaches 3 um on the outer side.
        dom0 = common.Domain(xmin, 3.0, -hy / 2, hy / 2)
        P0 = assembly_pml_problem(dom0, w, hy)
        n_res = solver_window_neff(1.31, problem=P0, nmat=nmat, R=R, dom=dom0)
        # k0 = 2 pi / lambda in rad/um.
        k0 = 2 * math.pi / 1.31
        # m = round(n_eff k0 R), the nearest integer order.
        m = int(round(n_res * k0 * R))
        # start the root search at k = m / (n_eff R).
        k = solver_complex_resonance(m, R, m / (n_res * R), w, n1, n2)           # the exact complex resonance of order m
        # the resonance wavelength 2 pi / Re k in um.
        lam = 2 * math.pi / k.real
        n_res = solver_window_neff(lam, n_res, problem=P0, nmat=nmat, R=R, dom=dom0)
        # n_g = n_eff - lambda dn_eff/dlambda by a +/-2 nm central difference.
        ng = n_res - lam * (solver_window_neff(lam + 0.002, n_res, problem=P0, nmat=nmat, R=R, dom=dom0)
                            - solver_window_neff(lam - 0.002, n_res, problem=P0, nmat=nmat, R=R, dom=dom0)) / 0.004
        # caustic distance x = R (n_eff / n2 - 1) in um.
        x_caustic = R * (n_res / n2 - 1)
        cfg = []
        # (extra window in um, PML thickness in um, strength a) of each configuration.
        for extra, p, a in ((0.5, 1.0, 2.0), (0.5, 1.0, 4.0), (1.0, 1.5, 2.0), (1.5, 2.0, 3.0)):
            # the outer edge is the caustic plus the extra room and the PML.
            dom = common.Domain(xmin, x_caustic + extra + p, -hy / 2, hy / 2, pml_right_um=p, pml_strength=a)
            # a missing mode is recorded instead of stopping the benchmark.
            try:
                mm = common.helper_pick_mode(assembly_pml_problem(dom, w, hy).solver_modes(nmat, lam, radius_um=R, dom=dom, num_modes=10, n_guess=n_res),
                                      "TE0", min_core_power=0.0, near=n_res, near_tol=0.02)
                # Q_FEM = n_g / (2 |Im n_eff|).
                cfg.append({"extra_um": extra, "pml_um": p, "strength": a, "n_eff": complex(mm.n_eff),
                            "q_fem": ng / (2 * abs(np.imag(mm.n_eff)))})
            except RuntimeError as e:
                # store the first 200 characters of the error.
                cfg.append({"extra_um": extra, "pml_um": p, "strength": a, "error": str(e)[:200]})
        q_ok = [c["q_fem"] for c in cfg if "q_fem" in c]
        # Q_exact = Re k / (2 |Im k|).
        q_exact = k.real / (2 * abs(k.imag))
        # median FEM Q and its relative error, and alpha = (10 / ln 10) 2 pi n_g / (lambda Q) with lambda converted to cm.
        rows.append({"R_um": R, "m": m, "lambda_um": lam, "q_exact": q_exact, "fem": cfg,
                     "q_fem_median": float(np.median(q_ok)) if q_ok else None,
                     "rel_err_median": float(np.median(q_ok) / q_exact - 1) if q_ok else None,
                     "alpha_exact_db_per_cm": 10 / math.log(10) * 2 * math.pi * ng / (lam * 1e-4 * q_exact)})
        common.io_log_progress(f"  pml benchmark R={R}: Q_exact {q_exact:.1f} Q_fem {[round(q, 1) for q in q_ok]}")
    return {"model": {"n_core": n1, "n_clad": n2, "width_um": w, "note": "2-D effective-index model of rib160 (film "
                      "and slab TE slab indices); TE (E in the ring plane)"}, "rows": rows,
            "validity": "the FEM-PML matches the exact Q within 0.2 % for Q_rad > ~2e4 (alpha below ~50 dB/cm); for "
                        "strongly leaky modes (Q < 3e3) the PML spectrum is crowded and the result depends on the PML"}
