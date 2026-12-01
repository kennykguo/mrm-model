# Compute an independent local mode with Tidy3D.
from __future__ import annotations

import math
import time
import warnings
from typing import Mapping

import numpy as np

from mrm.params.extraction.mode_study.geometry import XSec, physics_material_indices
from mrm.units import C0


# 1-D grid lines from lo to hi, um.
# on [fine_lo, fine_hi] the spacing is a uniform dl, with lines at offset + k dl.
# offset = 0 puts lines on the interfaces that are multiples of dl.
# offset = dl/2 puts those interfaces at cell centres.
# Outside, the cells grow
# geometrically (x growth per cell, up to dl_coarse).
def _assembly_grid_boundaries(
    lo: float,
    hi: float,
    fine_lo: float,
    fine_hi: float,
    dl: float,
    dl_coarse: float,
    offset: float = 0.0,
    growth: float = 1.2,
) -> np.ndarray:
    k0 = math.floor((fine_lo - offset) / dl)
    k1 = math.ceil((fine_hi - offset) / dl)
    core = offset + dl * np.arange(k0, k1 + 1)
    left, d, x = [], dl, core[0]
    while x - d * growth > lo:
        d = min(d * growth, dl_coarse)
        x -= d
        left.append(x)
    right, d, x = [], dl, core[-1]
    while x + d * growth < hi:
        d = min(d * growth, dl_coarse)
        x += d
        right.append(x)
    return np.array(left[::-1] + core.tolist() + right)


# tE0 (or TM0) n_eff from the Tidy3D LOCAL mode solver (ModeSolver.solve(), no web call).
# the plane is Tidy3D's y (lateral, our x) by z (vertical, our y).
# Grid lines sit on every material interface, because no subpixel smoothing is available locally.
# for a bend (radius_um), +R and -R are both solved and averaged — the difference between them is a 1/R grid artefact.
# both values are returned.
# Lengths in um.
def solver_tidy3d_mode(
    xs: XSec,
    lam_um: float,
    t_k: float,
    *,
    radius_um: float | None = None,
    dl_fine_um: float = 0.005,
    dl_coarse_um: float = 0.08,
    half_width_um: float = 2.0,
    half_height_um: float = 1.5,
    outer_extra_um: float = 0.0,
    num_pml: tuple[int, int] = (0, 0),
    num_modes: int = 2,
    family: str = "TE0",
    n_by_material: Mapping[str, float] | None = None,
    target_neff: float | None = None,
) -> dict:
    import tidy3d as td
    from tidy3d.plugins.mode import ModeSolver
    td.config.logging.level = "ERROR"
    n = dict(n_by_material) if n_by_material else physics_material_indices(xs, lam_um, t_k)
    width_um, film_um, slab_um = xs.width_nm * 1e-3, xs.film_nm * 1e-3, xs.slab_nm * 1e-3
    if xs.sidewall_deg < 89.999:
        raise NotImplementedError("tidy3d cross-check implemented for vertical sidewalls only")
    y_lo, y_hi = -half_width_um, half_width_um + outer_extra_um
    z_lo, z_hi = -half_height_um, half_height_um
    # Interfaces - sidewalls on y grid lines (E_y, the dominant TE component, sits at y cell centres) - horizontal interfaces at z cell centres (E_y sits on z grid lines, so it never samples an interface).
    # Uniform dl within 0.15 um of the core, graded outside (no subpixel smoothing locally).
    yb = _assembly_grid_boundaries(y_lo, y_hi, -width_um / 2 - 0.15, width_um / 2 + 0.15, dl_fine_um, dl_coarse_um, offset=0.0)
    zb = _assembly_grid_boundaries(z_lo, z_hi, -0.15, film_um + 0.15, dl_fine_um, dl_coarse_um, offset=0.5 * dl_fine_um)
    yc, zc = 0.5 * (yb[0] + yb[-1]), 0.5 * (zb[0] + zb[-1])
    Ly, Lz = yb[-1] - yb[0], zb[-1] - zb[0]
    med = lambda nn: td.Medium(permittivity=float(nn) ** 2)
    big = 100.0
    structs = [td.Structure(geometry=td.Box(center=(0, 0, -big / 2), size=(td.inf, td.inf, big)), medium=med(n["box"]))]
    if xs.below_box == "air":
        structs.append(td.Structure(geometry=td.Box(center=(0, 0, -xs.box_um - big / 2), size=(td.inf, td.inf, big)),
                                    medium=med(n["air"])))
    if slab_um > 0:
        structs.append(td.Structure(geometry=td.Box(center=(0, 0, slab_um / 2), size=(td.inf, td.inf, slab_um)),
                                    medium=med(n["si"])))
    structs.append(td.Structure(geometry=td.Box(center=(0, 0, film_um / 2), size=(td.inf, width_um, film_um)),
                                medium=med(n["si"])))
    grid = td.GridSpec(grid_x=td.UniformGrid(dl=0.05),
                       grid_y=td.CustomGridBoundaries(coords=tuple(yb.tolist())),
                       grid_z=td.CustomGridBoundaries(coords=tuple(zb.tolist())))
    sim = td.Simulation(center=(0, yc, zc), size=(1.0, Ly, Lz), grid_spec=grid, structures=structs,
                        medium=med(n["clad"]), run_time=1e-12,
                        boundary_spec=td.BoundarySpec.all_sides(boundary=td.PML()))
    plane = td.Box(center=(0, yc, zc), size=(0, Ly, Lz))
    out = {"grid_cells": [int(len(yb) - 1), int(len(zb) - 1)], "dl_fine_um": dl_fine_um,
           "plane_um": [float(Ly), float(Lz)], "num_pml": list(num_pml)}

    def solver_tidy3d_neff(R):
        kw = dict(num_modes=num_modes, num_pml=num_pml, precision="double",
                  filter_pol="te" if family.startswith("TE") else "tm")
        if target_neff is not None:
            kw["target_neff"] = float(target_neff)
        elif family.startswith("TE"):
            kw["target_neff"] = float(n["si"]) * 0.95
        if R is not None:
            kw.update(bend_radius=R, bend_axis=1)
        ms = ModeSolver(simulation=sim, plane=plane, mode_spec=td.ModeSpec(**kw), freqs=[C0 / (lam_um * 1e-6)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = ms.solve()
        ne = np.asarray(d.n_complex.values[0, :])
        if target_neff is not None and len(ne) > 1:
            # PML runs return box/PML modes too - take the mode closest to the expected index with the least loss
            score = np.abs(np.real(ne) - target_neff) + 10.0 * np.abs(np.imag(ne))
            return complex(ne[int(np.argmin(score))])
        return complex(ne[0])

    t0 = time.time()
    if radius_um is None:
        out["n_eff"] = solver_tidy3d_neff(None)
    else:
        npos = solver_tidy3d_neff(+radius_um)
        if outer_extra_um > 0:
            out["n_eff_plus"] = npos
            out["n_eff"] = npos       # asymmetric window - only +R has the extra room on its outer side
        else:
            nneg = solver_tidy3d_neff(-radius_um)
            out["n_eff_plus"], out["n_eff_minus"] = npos, nneg
            out["n_eff"] = 0.5 * (npos + nneg)
    out["seconds"] = round(time.time() - t0, 2)
    return out
