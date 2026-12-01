# method C of the coupling extraction - 2-D full-wave validation.
# `validation_meep2d_coupling` compares methods A and B with full-wave Meep on the same reduced 2-D effective-index geometry.
# solver lengths use um.
# `coupling.py` calls these functions from its extraction and command line.
from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from collections import OrderedDict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mrm.params.extraction import common, coupler_fields
from mrm.params.extraction import modes


# the 2-D Meep script (run by the separate Meep Python, common.MEEP_PYTHON) - a ring arc and a bus in the 2-D effective-index model.
# it takes its parameters as JSON in argv[1] and prints one JSON line with K^2 and t^2 of the bus input at five frequencies about lambda.
MEEP2D_SCRIPT = r'''
import json, sys, time, math
import numpy as np
import meep as mp
p = json.loads(sys.argv[1])
res, R, w, g, n1, n2, lam = p["res"], p["R"], p["w"], p["gap"], p["n1"], p["n2"], p["lam"]
dpml = 1.0
D = R + w + g                       # ring centre at x = -D (bus centre at x = 0, along y)
xmin, xmax = -D - 1.5, 1.5 + w / 2
ymin, ymax = -R - 2.0, R + 2.0
sx, sy = xmax - xmin + 2 * dpml, ymax - ymin + 2 * dpml
cx, cy = 0.5 * (xmin + xmax), 0.0
mp.verbosity(0)
core, clad = mp.Medium(index=n1), mp.Medium(index=n2)
geom = [mp.Block(center=mp.Vector3(0 - cx, 0), size=mp.Vector3(w, mp.inf), material=core),
        mp.Cylinder(radius=R + w / 2, center=mp.Vector3(-D - cx, 0), material=core),
        mp.Cylinder(radius=R - w / 2, center=mp.Vector3(-D - cx, 0), material=clad),
        # the far half of the ring is removed: the arc leaves through straight guides into the PML on the left
        mp.Block(center=mp.Vector3(-D - cx - (R + 2) / 2 - 0.0, 0), size=mp.Vector3(R + 2, 2 * R + 2 * w + 0.2),
                 material=clad),
        mp.Block(center=mp.Vector3(-D - cx - (R + 4) / 2, R), size=mp.Vector3(R + 4, w), material=core),
        mp.Block(center=mp.Vector3(-D - cx - (R + 4) / 2, -R), size=mp.Vector3(R + 4, w), material=core)]
fcen = 1 / lam
df = 0.15 * fcen
src = [mp.EigenModeSource(mp.GaussianSource(fcen, fwidth=df), center=mp.Vector3(0 - cx, ymin + 0.5),
                          size=mp.Vector3(w + 2.0, 0), direction=mp.Y, eig_band=1, eig_parity=mp.EVEN_Z)]
# EVEN_Z = TE in 2-D (Ex, Ey, Hz; E in the plane), the polarization of the rib's TE0 in the effective-index model
sim = mp.Simulation(cell_size=mp.Vector3(sx, sy), geometry=geom, sources=src, resolution=res,
                    boundary_layers=[mp.PML(dpml)], default_material=clad)
nf = 5
freqs = [fcen * (1 + k) for k in np.linspace(-0.04, 0.04, nf)]
fin = sim.add_mode_monitor(freqs, mp.ModeRegion(center=mp.Vector3(0 - cx, ymin + 1.0), size=mp.Vector3(w + 2.0, 0)))
fbus = sim.add_mode_monitor(freqs, mp.ModeRegion(center=mp.Vector3(0 - cx, ymax - 0.5), size=mp.Vector3(w + 2.0, 0)))
fring = sim.add_mode_monitor(freqs, mp.ModeRegion(center=mp.Vector3(-D - cx - 0.75, R), size=mp.Vector3(0, w + 2.0)))
t0 = time.time()
# the pulse must reach the arc exit (~ (R + 2 + pi R / 2) * n_g) before any decay test
t_min = (R + 2.0 + math.pi * R / 2 + 2.0) * 3.5 + 40.0
sim.run(until_after_sources=t_min)
sim.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Hz, mp.Vector3(-D - cx - 0.75, R), 1e-6))
ci = sim.get_eigenmode_coefficients(fin, [1], eig_parity=mp.EVEN_Z).alpha[0, :, 0]
cb = sim.get_eigenmode_coefficients(fbus, [1], eig_parity=mp.EVEN_Z).alpha[0, :, 0]
cr = sim.get_eigenmode_coefficients(fring, [1], eig_parity=mp.EVEN_Z).alpha[0, :, 1]
pin = np.abs(ci) ** 2
print(json.dumps({"res": res, "gap": g, "freqs": freqs, "lam_um": [1 / f for f in freqs],
                  "kappa2": (np.abs(cr) ** 2 / pin).tolist(), "t2": (np.abs(cb) ** 2 / pin).tolist(),
                  "seconds": round(time.time() - t0, 1)}))
'''


# the Meep 2-D runs of method C (light — < 0.3 GB, one core), one subprocess per (gap, resolution).
# indices n1 (core), n2 (cladding).
# width w, radius R, wavelength lam and gaps in um.
# resolutions in px/um.
# each row holds K^2 and t^2 at the centre frequency and K^2 against wavelength.
def physics_meep2d_coupling(
    *,
    n1: float,  # n1 = n_core (1) - core index of the 2-D effective-index model - type float scalar
    n2: float,  # n2 = n_clad (1) - cladding index of the 2-D effective-index model - type float scalar
    w: float,  # w = w (um) - ring and bus width - type float scalar
    R: float,  # R = R (um) - ring centreline radius - type float scalar
    lam: float,  # lam = lambda (um) - centre wavelength - type float scalar
    gaps_um: Sequence[float],  # gaps_um = g (um) - edge gaps to simulate - type sequence of float
    resolutions: Sequence[int],  # resolutions = res (px/um) - Meep grid resolutions for each gap - type sequence of int
) -> list:  # return = rows (mixed units) - one Meep result or error record per gap and resolution, gaps in nm - type list of dict
    out = []
    # without the separate Meep interpreter no run is possible, so report the missing interpreter.
    if not os.path.exists(common.MEEP_PYTHON):
        return [{"error": "meep interpreter not found"}]
    # the script runs from a temporary directory that is removed after the runs.
    with tempfile.TemporaryDirectory() as td:
        # sp is the script path inside that directory.
        sp = Path(td) / "meep2d.py"
        sp.write_text(MEEP2D_SCRIPT)
        for gp in gaps_um:  # one subprocess per gap and resolution.
            for res in resolutions:  # each resolution of this gap runs separately.
                par = {"res": res, "R": R, "w": w, "gap": gp, "n1": n1, "n2": n2, "lam": lam}
                # r is the isolated Meep subprocess, limited to 7200 s.
                r = subprocess.run([common.MEEP_PYTHON, "-I", str(sp), json.dumps(par)], capture_output=True,
                                   text=True, timeout=7200)
                # the result is the last stdout line that starts a JSON object.
                line = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
                if line:  # a JSON line means the run printed its result.
                    # d is the decoded result row.
                    d = json.loads(line[-1])
                    # mid indexes the centre frequency of the samples.
                    mid = len(d["kappa2"]) // 2
                    # K^2 and t^2 at the centre frequency, with the gap converted from um to nm.
                    out.append({"gap_nm": gp * 1e3, "res": res, "kappa2": d["kappa2"][mid], "t2": d["t2"][mid],
                                "kappa2_vs_lam": d["kappa2"], "lam_um": d["lam_um"], "seconds": d["seconds"],
                                "params": par})
                else:
                    # without a JSON line keep the last 300 characters of the error output.
                    out.append({"gap_nm": gp * 1e3, "res": res, "error": (r.stderr or r.stdout)[-300:], "params": par})
                common.io_log_progress(f"  meep2d gap {gp} res {res}: {out[-1].get('kappa2')}")
    return out


# 2-D effective-index model of a cross-section — (core index, cladding index).
# the core is the TE slab index of the film.
# the cladding is the TE slab index of the slab (rib) or the cladding index (strip).
def physics_effective_index_model_indices(
    xs: common.XSec,  # xs = cross-section (mixed units) - cross-section reduced to the 2-D model - type common.XSec
    lam: float,  # lam = lambda (um) - wavelength - type float scalar
    t_k: float,  # t_k = T (K) - temperature of the material indices - type float scalar
) -> tuple[
    float,  # return[0] = n1 (1) - core index of the 2-D effective-index model - type float scalar
    float,  # return[1] = n2 (1) - cladding index of the 2-D effective-index model - type float scalar
]:
    # n is the refractive index of each material at lam and t_k.
    n = common.physics_material_indices(xs, lam, t_k)
    # n1 is the TE slab index of the full film, with its thickness converted from nm to um.
    n1 = modes.solver_slab_neff(n["box"], n["si"], n["clad"], xs.film_nm * 1e-3, lam, "TE")
    # a rib uses the TE slab index of its slab as cladding, and a strip uses the cladding index.
    n2 = (modes.solver_slab_neff(n["box"], n["si"], n["clad"], xs.slab_nm * 1e-3, lam, "TE") if xs.validation_is_rib else n["clad"])
    return (
        n1,
        n2,
    )


# gaps of the 2-D validation per cross-section, um
MEEP2D_GAPS_UM = {"rib160": (0.15, 0.30), "rib200": (0.15, 0.30), "strip400x200": (0.10, 0.20)}


# mesh of the single 2-D guide (core width w) on x in [xl, xr] (um), with element size h (um) at the core.
def _assembly_guide_mesh_2d(
    w: float,  # w = w (um) - core width - type float scalar
    hy: float,  # hy = h_y (um) - height of the thin y slice of the y-uniform model - type float scalar
    xl: float,  # xl = x_left (um) - left edge of the cladding - type float scalar
    xr: float,  # xr = x_right (um) - right edge of the cladding - type float scalar
    h: float = 0.005,  # h = h (um) - element size at the core - type float scalar
) -> Any:  # return = mesh (um) - scikit-fem mesh of the core and cladding slice - type Any
    import shapely
    from femwell.mesh import mesh_from_OrderedDict
    from skfem.io.meshio import from_meshio
    # a core of width w inside cladding from xl to xr, both one slice of height hy.
    polys = OrderedDict(core=shapely.box(-w / 2, -hy / 2, w / 2, hy / 2), clad=shapely.box(xl, -hy / 2, xr, hy / 2))
    return from_meshio(mesh_from_OrderedDict(  # the converted mesh is the result of this helper.
        polys, {"core": {"resolution": h, "distance": 0.5, "SizeMax": 0.02}}, default_resolution_max=0.02))


# method C — the 2-D full-wave K^2 (Meep) against methods A and B on the same 2-D effective-index model.
# the 2-D modes come from the y-uniform FEM (PMC top and bottom gives the H-polarized TE mode with E in the plane).
# `meep_rows` are stored Meep rows to use instead of new runs.
def validation_meep2d_coupling(
    st: coupler_fields.CmtSettings,  # st = settings (mixed units) - overlap grid steps of method A - type coupler_fields.CmtSettings
    *,
    n1: float,  # n1 = n_core (1) - core index of the 2-D effective-index model - type float scalar
    n2: float,  # n2 = n_clad (1) - cladding index of the 2-D effective-index model - type float scalar
    w: float,  # w = w (um) - ring and bus width - type float scalar
    R: float,  # R = R (um) - ring centreline radius - type float scalar
    lam: float,  # lam = lambda (um) - wavelength - type float scalar
    gaps_um: Sequence[float],  # gaps_um = g (um) - validation gaps - type sequence of float
    resolutions: Sequence[int] = (30, 40, 60),  # resolutions = res (px/um) - Meep grid resolutions for new runs - type sequence of int
    meep_rows: list | None = None,  # meep_rows = stored rows (mixed units) - Meep rows to use instead of new runs, or None to run Meep - type list of dict or None
) -> dict:  # return = validation (mixed units) - model indices, 2-D n_eff and the Meep, A and B rows - type dict
    import shapely
    from femwell.mesh import mesh_from_OrderedDict
    from skfem.io.meshio import from_meshio
    rows = {"meep": [], "A": [], "B": []}
    hy = 0.04                           # height of the thin y slice of the y-uniform model, um
    # mesh the single guide with cladding from x = -2.2 to 2.6 um.
    P = common.FemProblem(_assembly_guide_mesh_2d(w, hy, -2.2, 2.6))
    nmat = {"si": n1, "clad": n2, "box": n2, "air": 1.0}
    # pick the TE0 bus and ring modes, starting the search just below the core index.
    bus_mode = common.helper_pick_mode(P.solver_modes(nmat, lam, num_modes=3, n_guess=n1 * 0.95), "TE0")
    ring_mode = common.helper_pick_mode(P.solver_modes(nmat, lam, radius_um=R, num_modes=3, n_guess=n1 * 0.95), "TE0")
    # a slab-free 2-D section with width w and height hy converted from um to nm.
    xs2 = common.XSec("2d", width_nm=w * 1e3, film_nm=hy * 1e3, slab_nm=0.0)
    geom2d = coupler_fields.CouplerGeom(xs2, R, w, w, nmat, (-hy, hy), two_d=True)
    y = np.array([0.0])
    dx_um = st.dx_um
    x_bus = np.arange(-2.0 + dx_um / 2, 2.0, dx_um)

    # direct 1-D sampling (fields are y-uniform) - probe at y = 0, d/dy = 0
    bus = _packing_sample_1d(bus_mode, "bus", x_bus, geom2d.physics_bus_permittivity)
    u_ring = np.arange(-w / 2 - 0.5 + st.du_um / 2, 2.4, st.du_um)
    ring = _packing_sample_1d(ring_mode, "ring", u_ring, geom2d.physics_ring_permittivity_local)
    for gp in gaps_um:  # method A at each validation gap, recorded with the gap in nm.
        a = coupler_fields.physics_coupling_from_field_overlap(bus, ring, geom2d, gp, dz=st.dz_um)
        rows["A"].append({"gap_nm": gp * 1e3, "kappa2": a["kappa2"], "power_out_over_in": a["power_out_over_in"]})
    # method B in 2-D - supermodes of two parallel 2-D guides
    kappa_rows = []
    for gp in sorted(set(list(gaps_um) + [min(gaps_um) * 0.8, max(gaps_um) * 1.2])):  # tabulate each gap and 0.8 x the smallest and 1.2 x the largest.
        # guide centres at -xc and +xc leave an edge gap gp.
        xc = (w + gp) / 2
        polys = OrderedDict(core0=shapely.box(-xc - w / 2, -hy / 2, -xc + w / 2, hy / 2),
                            core1=shapely.box(xc - w / 2, -hy / 2, xc + w / 2, hy / 2),
                            clad=shapely.box(-xc - w / 2 - 2.0, -hy / 2, xc + w / 2 + 2.0, hy / 2))
        mm = from_meshio(mesh_from_OrderedDict(
            polys, {"core0": {"resolution": 0.005, "distance": 0.5, "SizeMax": 0.02},
                    "core1": {"resolution": 0.005, "distance": 0.5, "SizeMax": 0.02}},
            default_resolution_max=0.02))
        PP = common.FemProblem(mm)
        ms = PP.solver_modes(nmat, lam, num_modes=4, n_guess=n1 * 0.95)  # start just below the core index.
        te = sorted([m for m in ms if m.physics_te_fraction() > 0.5], key=coupler_fields.helper_descending_index_key)
        # kappa = pi (n_even - n_odd) / lambda in 1/um from the two highest-index TE modes.
        kappa_rows.append({"gap_nm": gp * 1e3,
                           "kappa_per_um": math.pi * float(np.real(te[0].n_eff - te[1].n_eff)) / lam})
    for gp in gaps_um:  # method B at each validation gap, with both phase references.
        b = coupler_fields.physics_integrated_supermode_coupling(kappa_rows, R, w, gp, float(np.real(bus_mode.n_eff)), float(np.real(ring_mode.n_eff)), lam)
        # record the gap in nm with the centreline and outer-edge results.
        rows["B"].append({"gap_nm": gp * 1e3, "kappa2": b["kappa2"],
                          "kappa2_outer_edge_ref": coupler_fields.physics_integrated_supermode_coupling(kappa_rows, R, w, gp, float(np.real(bus_mode.n_eff)),
                                                                 float(np.real(ring_mode.n_eff)), lam,
                                                                 phase_ref="outer_edge")["kappa2"]})
    # stored Meep rows replace new runs.
    if meep_rows is not None:
        rows["meep"] = list(meep_rows)
    else:  # without stored rows Meep runs for each gap and resolution.
        rows["meep"] = physics_meep2d_coupling(n1=n1, n2=n2, w=w, R=R, lam=lam, gaps_um=gaps_um, resolutions=resolutions)
    return {"model": {"n_core": n1, "n_clad": n2, "width_um": w, "R_um": R, "lambda_um": lam,
                      "note": "2-D effective-index ring arc + bus (TE, E in plane); the arc leaves the coupler into "
                              "straight guides that end in the PML, so there is no resonance"},
            "n_eff_bus": float(np.real(bus_mode.n_eff)), "n_eff_ring_bent": float(np.real(ring_mode.n_eff)), **rows}


# sample a y-uniform (2-D model) mode along y = 0, power-normalized per unit height.
# the y extent is one cell of unit height, so the integrals of `physics_coupling_from_field_overlap` are per unit height.
# d/dy = 0.
def _packing_sample_1d(
    m: common.ModeSol,  # m = mode (mixed units) - y-uniform FEM eigenmode of the 2-D model - type common.ModeSol
    kind: str,  # kind = kind (1) - "bus" for u = x or "ring" for u = r - R - type str
    u: np.ndarray,  # u = u (um) - uniform lateral grid nodes - type float ndarray, shape (n_u,)
    eps_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],  # eps_fn = eps(u, y) (1) - relative permittivity of this guide's structure alone - type callable
) -> coupler_fields.Sampled:  # return = sampled (mixed units) - power-normalized fields per unit height on a one-row grid - type coupler_fields.Sampled
    k0, beta = m.physics_vacuum_wavenumber, m.physics_propagation_constant
    R = m.radius_um if kind == "ring" else None  # only the ring sample has a bend radius.
    Ex, Ey, Es = coupler_fields._helper_interpolate_mode_fields(m, u, np.zeros_like(u))
    # du is the uniform grid step for the finite-difference derivatives in u.
    du = u[1] - u[0]
    dEs = np.gradient(Es, du)
    dEy = np.gradient(Ey, du)
    rho = (1 + u / R) if R else np.ones_like(u)  # rho = 1 + u / R is the bend metric factor, and 1 for the straight bus.
    # eta0 H from the curl of E with d/dy = 0.
    Hx = 1j / (k0 * rho) * (1j * beta * Ey)
    Hy = 1j / (k0 * rho) * (-1j * beta * Ex - dEs)
    Hs = 1j * rho / k0 * dEy
    E3, H3 = Es / rho, Hs / rho
    # normalize so that 1/2 Re int (E x H*) . s du = 1 per unit height.
    power = 0.5 * float(np.real(np.sum(Ex * np.conj(Hy) - Ey * np.conj(Hx)) * du))
    norm = 1.0 / math.sqrt(power)
    E = tuple((a * norm)[None, :] for a in (Ex, Ey, E3))
    H = tuple((a * norm)[None, :] for a in (Hx, Hy, H3))
    eps = eps_fn(u[None, :], np.zeros((1, len(u))))
    # the one-row grid has unit height, so power_grid = 1 and the overlap integrals are per unit height.
    return coupler_fields.Sampled(kind, u, np.array([0.0]), E, H, beta, R, eps, m.n_eff, 1.0, 1.0)
