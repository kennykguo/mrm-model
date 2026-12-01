# Compute an independent local mode with Tidy3D.
from __future__ import annotations

import functools
import math
import time
import warnings
from typing import Any, Mapping

import numpy as np

from mrm.params.extraction.mode_study.geometry import XSec, physics_material_indices
from mrm.units import C0


# 1-D grid lines from lo to hi, um.
# on [fine_lo, fine_hi] the spacing is a uniform dl, with lines at offset + k dl.
# offset = 0 puts lines on the interfaces that are multiples of dl.
# offset = dl/2 puts those interfaces at cell centres.
# Outside, the cells grow
# geometrically (x growth per cell, up to dl_coarse).
# axes - G = grid lines.
def _assembly_grid_boundaries(
    lo: float,  # lo = x_lo (um) - lower end of the grid - type float scalar
    hi: float,  # hi = x_hi (um) - upper end of the grid - type float scalar
    fine_lo: float,  # fine_lo = x_fine_lo (um) - lower end of the uniform region - type float scalar
    fine_hi: float,  # fine_hi = x_fine_hi (um) - upper end of the uniform region - type float scalar
    dl: float,  # dl = dl (um) - uniform spacing - type float scalar
    dl_coarse: float,  # dl_coarse = dl_coarse (um) - largest graded spacing - type float scalar
    offset: float = 0.0,  # offset = offset (um) - shift of the uniform lines from multiples of dl - type float scalar
    growth: float = 1.2,  # growth = growth (1) - spacing ratio of neighbouring graded cells - type float scalar
) -> (
    np.ndarray  # return = lines (um) - increasing grid-line positions - type float ndarray, shape (G,)
):
    # k0 and k1 are the first and last uniform line indices covering [fine_lo, fine_hi].
    k0 = math.floor((fine_lo - offset) / dl)
    k1 = math.ceil((fine_hi - offset) / dl)
    # the uniform lines offset + k dl.
    core = offset + dl * np.arange(k0, k1 + 1)
    left, d, x = [], dl, core[0]
    # grow the cells leftwards while the next line stays above lo.
    while x - d * growth > lo:
        # the spacing grows by growth per cell up to dl_coarse.
        d = min(d * growth, dl_coarse)
        x -= d
        left.append(x)
    right, d, x = [], dl, core[-1]
    # grow the cells rightwards while the next line stays below hi.
    while x + d * growth < hi:
        # the spacing grows by growth per cell up to dl_coarse.
        d = min(d * growth, dl_coarse)
        x += d
        right.append(x)
    # left lines in increasing order, the uniform lines, then the right lines.
    return np.array(left[::-1] + core.tolist() + right)


# a Tidy3D medium of permittivity n^2.
def assembly_tidy3d_medium(
    nn: float,  # nn = n (1) - refractive index - type float scalar
) -> (
    Any  # return = medium (1) - medium with permittivity n^2 - type tidy3d Medium
):
    import tidy3d as td
    # the medium's permittivity is the square of the index n.
    return td.Medium(permittivity=float(nn) ** 2)


# solve the Tidy3D local mode at signed radius R, or straight for None, and return its complex n_eff.
def solver_tidy3d_neff(
    R: float | None,  # R = R (um) - signed bend radius, or None for a straight guide - type float | None
    *,
    sim: Any,  # sim = simulation (um) - Tidy3D simulation with the structures, grid and PML - type tidy3d Simulation
    plane: Any,  # plane = plane (um) - mode plane covering the y-z window at x = 0 - type tidy3d Box
    n: Mapping[str, float],  # n = n (1) - index keyed by region si, box, clad and air - type Mapping[str, float]
    lam_um: float,  # lam_um = lambda (um) - free-space wavelength - type float scalar
    num_modes: int,  # num_modes = modes (1) - modes to solve - type int scalar
    num_pml: tuple[int, int],  # num_pml = PML cells (1) - mode-solver PML cells in the two plane directions - type tuple[int, int]
    family: str,  # family = family (1) - TE or TM mode family name - type str
    target_neff: float | None,  # target_neff = n_target (1) - effective index to search near, or None - type float | None
) -> (
    complex  # return = n_eff (1) - complex effective index of the selected mode - type complex scalar
):
    import tidy3d as td
    from tidy3d.plugins.mode import ModeSolver
    # TE families filter for TE polarization, any other family for TM.
    kw = dict(num_modes=num_modes, num_pml=num_pml, precision="double",
              filter_pol="te" if family.startswith("TE") else "tm")
    # a given target sets the search point.
    if target_neff is not None:
        kw["target_neff"] = float(target_neff)
    elif family.startswith("TE"):
        # TE searches start at 0.95 n_Si.
        kw["target_neff"] = float(n["si"]) * 0.95
    # a radius bends the plane about axis 1.
    if R is not None:
        kw.update(bend_radius=R, bend_axis=1)
    # solve at the frequency c / lambda, with lambda converted from um to m.
    ms = ModeSolver(simulation=sim, plane=plane, mode_spec=td.ModeSpec(**kw), freqs=[C0 / (lam_um * 1e-6)])
    # every warning raised by the Tidy3D mode solve is ignored.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # d is the mode data, and ne the complex n_eff of each solved mode.
        d = ms.solve()
    ne = np.asarray(d.n_complex.values[0, :])
    # with a target and several modes, choose by distance and loss.
    if target_neff is not None and len(ne) > 1:
        # PML runs return box/PML modes too - take the mode closest to the expected index with the least loss
        score = np.abs(np.real(ne) - target_neff) + 10.0 * np.abs(np.imag(ne))
        # the lowest score wins.
        return complex(ne[int(np.argmin(score))])
    # otherwise take the first mode.
    return complex(ne[0])


# tE0 (or TM0) n_eff from the Tidy3D LOCAL mode solver (ModeSolver.solve(), no web call).
# the plane is Tidy3D's y (lateral, our x) by z (vertical, our y).
# Grid lines sit on every material interface, because no subpixel smoothing is available locally.
# for a bend (radius_um), +R and -R are both solved and averaged — the difference between them is a 1/R grid artefact.
# both values are returned.
# Lengths in um.
def solver_tidy3d_mode(
    xs: XSec,  # xs = cross-section (mixed units) - widths and thicknesses in nm, BOX in um and claddings - type XSec
    lam_um: float,  # lam_um = lambda (um) - free-space wavelength - type float scalar
    t_k: float,  # t_k = T (K) - material temperature - type float scalar
    *,
    radius_um: float | None = None,  # radius_um = R (um) - bend radius, or None for a straight guide - type float | None
    dl_fine_um: float = 0.005,  # dl_fine_um = dl (um) - uniform grid step near the core - type float scalar
    dl_coarse_um: float = 0.08,  # dl_coarse_um = dl_coarse (um) - largest graded grid step - type float scalar
    half_width_um: float = 2.0,  # half_width_um = half width (um) - lateral half-size of the plane - type float scalar
    half_height_um: float = 1.5,  # half_height_um = half height (um) - vertical half-size of the plane - type float scalar
    outer_extra_um: float = 0.0,  # outer_extra_um = extra width (um) - additional room on the +y side - type float scalar
    num_pml: tuple[int, int] = (0, 0),  # num_pml = PML cells (1) - mode-solver PML cells in the two plane directions - type tuple[int, int]
    num_modes: int = 2,  # num_modes = modes (1) - modes to solve - type int scalar
    family: str = "TE0",  # family = family (1) - TE or TM mode family name - type str
    n_by_material: Mapping[str, float] | None = None,  # n_by_material = n (1) - index keyed by region, or None for mrm.materials - type Mapping[str, float] | None
    target_neff: float | None = None,  # target_neff = n_target (1) - effective index to search near, or None - type float | None
) -> (
    dict  # return = result (mixed units) - complex n_eff, the +/-R values for a bend, grid and timing records - type dict
):
    import tidy3d as td
    td.config.logging.level = "ERROR"
    # given indices replace the mrm.materials values.
    n = dict(n_by_material) if n_by_material else physics_material_indices(xs, lam_um, t_k)
    # dimensions converted from nm to um.
    width_um, film_um, slab_um = xs.width_nm * 1e-3, xs.film_nm * 1e-3, xs.slab_nm * 1e-3
    # grid lines can sit on vertical sidewalls only.
    if xs.sidewall_deg < 89.999:
        raise NotImplementedError("tidy3d cross-check implemented for vertical sidewalls only")
    # the plane spans +/-half_width_um laterally plus the outer extra, and +/-half_height_um vertically.
    y_lo, y_hi = -half_width_um, half_width_um + outer_extra_um
    z_lo, z_hi = -half_height_um, half_height_um
    # Interfaces - sidewalls on y grid lines (E_y, the dominant TE component, sits at y cell centres) - horizontal interfaces at z cell centres (E_y sits on z grid lines, so it never samples an interface).
    # Uniform dl within 0.15 um of the core, graded outside (no subpixel smoothing locally).
    yb = _assembly_grid_boundaries(y_lo, y_hi, -width_um / 2 - 0.15, width_um / 2 + 0.15, dl_fine_um, dl_coarse_um, offset=0.0)
    zb = _assembly_grid_boundaries(z_lo, z_hi, -0.15, film_um + 0.15, dl_fine_um, dl_coarse_um, offset=0.5 * dl_fine_um)
    # (yc, zc) is the plane centre and Ly, Lz its size, in um.
    yc, zc = 0.5 * (yb[0] + yb[-1]), 0.5 * (zb[0] + zb[-1])
    Ly, Lz = yb[-1] - yb[0], zb[-1] - zb[0]
    # big is a 100 um thickness standing in for a half-space.
    big = 100.0
    # the BOX fills everything below z = 0.
    structs = [td.Structure(geometry=td.Box(center=(0, 0, -big / 2), size=(td.inf, td.inf, big)), medium=assembly_tidy3d_medium(n["box"]))]
    # air replaces the BOX below its thickness when the substrate is removed.
    if xs.below_box == "air":
        # the air half-space starts at z = -box_um.
        structs.append(td.Structure(geometry=td.Box(center=(0, 0, -xs.box_um - big / 2), size=(td.inf, td.inf, big)),
                                    medium=assembly_tidy3d_medium(n["air"])))
    # a rib adds a laterally infinite slab.
    if slab_um > 0:
        # the slab spans z = 0 to slab_um.
        structs.append(td.Structure(geometry=td.Box(center=(0, 0, slab_um / 2), size=(td.inf, td.inf, slab_um)),
                                    medium=assembly_tidy3d_medium(n["si"])))
    # the core of width_um and height film_um.
    structs.append(td.Structure(geometry=td.Box(center=(0, 0, film_um / 2), size=(td.inf, width_um, film_um)),
                                medium=assembly_tidy3d_medium(n["si"])))
    # the custom y and z lines, with cladding everywhere else and PML on all sides.
    grid = td.GridSpec(grid_x=td.UniformGrid(dl=0.05),
                       grid_y=td.CustomGridBoundaries(coords=tuple(yb.tolist())),
                       grid_z=td.CustomGridBoundaries(coords=tuple(zb.tolist())))
    sim = td.Simulation(center=(0, yc, zc), size=(1.0, Ly, Lz), grid_spec=grid, structures=structs,
                        medium=assembly_tidy3d_medium(n["clad"]), run_time=1e-12,
                        boundary_spec=td.BoundarySpec.all_sides(boundary=td.PML()))
    # the mode plane covers the y-z window at x = 0.
    plane = td.Box(center=(0, yc, zc), size=(0, Ly, Lz))
    out = {"grid_cells": [int(len(yb) - 1), int(len(zb) - 1)], "dl_fine_um": dl_fine_um,
           "plane_um": [float(Ly), float(Lz)], "num_pml": list(num_pml)}

    # the per-radius solve bound to this simulation, plane, indices and mode search.
    neff_at_radius = functools.partial(solver_tidy3d_neff, sim=sim, plane=plane, n=n, lam_um=lam_um, num_modes=num_modes,
                                       num_pml=num_pml, family=family, target_neff=target_neff)
    t0 = time.time()
    # a straight guide needs one solve.
    if radius_um is None:
        out["n_eff"] = neff_at_radius(None)
    else:
        # a bend solves +R first.
        npos = neff_at_radius(+radius_um)
        # an asymmetric window keeps the +R value only.
        if outer_extra_um > 0:
            out["n_eff_plus"] = npos
            out["n_eff"] = npos       # asymmetric window - only +R has the extra room on its outer side
        else:
            # a symmetric window averages +R and -R, whose difference is a 1/R grid artefact.
            nneg = neff_at_radius(-radius_um)
            out["n_eff_plus"], out["n_eff_minus"] = npos, nneg
            out["n_eff"] = 0.5 * (npos + nneg)
    # wall time of the solves in s.
    out["seconds"] = round(time.time() - t0, 2)
    return out
