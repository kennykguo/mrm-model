# Build the three-dimensional mesh and solve for temperatures across the bank.
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from mrm import materials
from mrm.params.extraction import mor

from mrm.params.extraction.heat_study.device import ThermalConfig, io_log_progress, physics_material_table
from mrm.params.extraction.heat_study.diffusion import helper_repeat_per_quadrature_point
from mrm.params.extraction.heat_study.observations import ModeWeight


# 3-D model and the 8-ring bank
# one region of the 3-D model (lengths in um).
# Where shapes overlap, the higher `priority` wins.
# kind and par -
# "box" - (x0, x1, y0, y1, z0, z1).
# "annulus" - (cx, cy, r0, r1, z0, z1), centred at (cx, cy).
# r0 = 0 gives a disk.
# "sector" - (cx, cy, r0, r1, z0, z1, th0, dth), the part of an annulus from angle th0 to th0 + dth (rad).
@dataclass
class Shape3:
    name: str
    kind: str          # box | annulus | sector
    par: tuple         # see the comments
    material: str
    priority: int = 0

    # Boolean mask of the points (x, y, z) inside the shape (edges included).
    # axes - N = points.
    def helper_contains_points(
        self: Shape3,  # self = shape (um) - box, annulus or sector with its parameters - type Shape3
        x: np.ndarray,  # x = x (um) - point x coordinates - type float ndarray, shape (N,)
        y: np.ndarray,  # y = y (um) - point y coordinates - type float ndarray, shape (N,)
        z: np.ndarray,  # z = z (um) - point heights from the BOX top - type float ndarray, shape (N,)
    ) -> (
        np.ndarray  # return = inside (1) - True where the point lies inside or on the shape - type bool ndarray, shape (N,)
    ):
        # a box contains a point when all three coordinates lie within its closed limits.
        if self.kind == "box":
            x0, x1, y0, y1, z0, z1 = self.par
            # inside when x, y and z all lie within the closed box limits.
            return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1)
        # a sector also needs the angle, measured from th0, to lie within dth.
        if self.kind == "sector":
            cx, cy, r0, r1, z0, z1, th0, dth = self.par
            # r is the distance from the sector centre.
            r = np.hypot(x - cx, y - cy)
            # th is the angle from th0, wrapped to [0, 2 pi).
            th = np.mod(np.arctan2(y - cy, x - cx) - th0, 2 * np.pi)
            # inside when the radius, height and angle all lie within the sector limits.
            return (r >= r0) & (r <= r1) & (z >= z0) & (z <= z1) & (th <= dth)
        # any other kind is an annulus - radius between r0 and r1 and height between z0 and z1.
        cx, cy, r0, r1, z0, z1 = self.par
        r = np.hypot(x - cx, y - cy)
        return (r >= r0) & (r <= r1) & (z >= z0) & (z <= z1)


# 3-D stack with rings at the given (x, y) centres, um.
# returns (shapes, (x0, x1, y0, y1) of the box).
# each ring has its heater-family annuli, slab, rib and metal keep-out.
# for the bank test, `leads` adds the heater leads (a via and an M1 Cu line to +y) and `bus` a straight bus waveguide along x.
# `arcs` = [(centre angle, span)] in rad splits each heater annulus into resistor arcs.
# the box extends margin_um beyond the rings.
def assembly_bank_geometry_3d(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - stack, ring, heater-family and keep-out geometry - type ThermalConfig
    centres: list,  # centres = (x, y) (um) - ring centres - type list of 2-tuples of float
    margin_um: float = 400.0,  # margin_um = margin (um) - box extension beyond the rings - type float scalar
    leads: bool = True,  # leads = leads flag (1) - True adds the heater vias and M1 Cu lines - type bool
    bus: bool = True,  # bus = bus flag (1) - True adds the straight bus waveguide along x - type bool
    arcs: list | None = None,  # arcs = arcs (rad) - (centre angle, span) of each resistor arc, or None for full heater annuli - type list of 2-tuples | None
) -> tuple[
    list[Shape3],  # return[0] = shapes (um) - stack, ring, heater, lead and bus shapes - type list of Shape3
    tuple[  # return[1] = box (um) - lateral boundaries of the model - type 4-tuple of float
        float,  # return[1][0] = x0 (um) - lowest x coordinate of the box - type float scalar
        float,  # return[1][1] = x1 (um) - highest x coordinate of the box - type float scalar
        float,  # return[1][2] = y0 (um) - lowest y coordinate of the box - type float scalar
        float,  # return[1][3] = y1 (um) - highest y coordinate of the box - type float scalar
    ],
]:
    # the box spans margin_um beyond the outermost ring centres in x and +/-margin_um in y.
    xs = [c[0] for c in centres]
    x0, x1 = min(xs) - margin_um, max(xs) + margin_um
    y0, y1 = -margin_um, margin_um
    # R is the ring radius, w the rib width, tf the film and ts the slab thickness, all in um.
    R, w, tf, ts = cfg.radius_um, cfg.helper_rib_width_um, cfg.helper_film_thickness_um, cfg.helper_slab_thickness_um
    # the laterally uniform stack from the substrate bottom to the passivation top.
    shapes = [Shape3("sub", "box", (x0, x1, y0, y1, cfg.helper_substrate_bottom_um, -cfg.box_um), "si_sub"),
              Shape3("box", "box", (x0, x1, y0, y1, -cfg.box_um, 0.0), "box"),
              Shape3("clad", "box", (x0, x1, y0, y1, 0.0, cfg.helper_lower_beol_bottom_um), "clad"),
              Shape3("beol_lo", "box", (x0, x1, y0, y1, cfg.helper_lower_beol_bottom_um, cfg.helper_beol_boundary_um), "beol_lo"),
              Shape3("beol_hi", "box", (x0, x1, y0, y1, cfg.helper_beol_boundary_um, cfg.helper_upper_beol_top_um), "beol_hi"),
              Shape3("pass", "box", (x0, x1, y0, y1, cfg.helper_upper_beol_top_um, cfg.helper_stack_top_um), "pass")]
    s_in, s_out = cfg.helper_slab_extents()
    # add the structures of each ring at its centre.
    for i, (cx, cy) in enumerate(centres):
        # the metal keep-out reaches keepout_um beyond the ring radius.
        keepout_r = R + cfg.keepout_um
        # keep-out disks in both BEOL levels, then the slab and the rib, in rising priority.
        shapes += [
            Shape3(f"ko_lo{i}", "annulus", (cx, cy, 0.0, keepout_r, cfg.helper_lower_beol_bottom_um, cfg.helper_beol_boundary_um), "beol_lo_ko", 1),
            Shape3(f"ko_hi{i}", "annulus", (cx, cy, 0.0, keepout_r, cfg.helper_beol_boundary_um, cfg.helper_upper_beol_top_um), "beol_hi_ko", 1),
            Shape3(f"slab{i}", "annulus", (cx, cy, R - w / 2 - s_in, R + w / 2 + s_out, 0.0, ts), "si_slab", 2),
            Shape3(f"rib{i}", "annulus", (cx, cy, R - w / 2, R + w / 2, 0.0, tf), "si_film", 3)]
        # add each heater annulus of the family.
        for k, (r0, r1, z0, z1, m) in enumerate(cfg.assembly_heater_rects()):
            # without arcs, the heater is a full annulus.
            if arcs is None:
                shapes.append(Shape3(f"heater{i}_{k}", "annulus", (cx, cy, r0, r1, z0, z1), m, 5))
            else:       # resistor arcs (centre angle, span) in rad, each a separate body of the same heater
                # each arc is a sector starting half its span before its centre angle.
                for a, (thc, dth) in enumerate(arcs):
                    # start angle thc - dth/2 and span dth.
                    shapes.append(Shape3(f"heater{i}_{k}_arc{a}", "sector",
                                         (cx, cy, r0, r1, z0, z1, thc - dth / 2, dth), m, 5))
        # the silicide_undercut family adds its air cavity below the BOX.
        if cfg.family == "silicide_undercut":
            # the cavity spans the axis to the undercut radius and undercut_depth_um below the BOX bottom.
            shapes.append(Shape3(f"undercut{i}", "annulus", (cx, cy, 0.0, cfg.helper_undercut_radius_um(),
                                                              -cfg.box_um - cfg.undercut_depth_um, -cfg.box_um),
                                 "air", 6))
        if leads:
            # two leads at +/-10 deg from +y on the first heater annulus - a 0.4 um via up to the first BEOL level, then a 0.6 um wide, 0.2 um thick Cu line that runs 60 um past the ring in +y
            r0, r1, z0, z1, m = cfg.assembly_heater_rects()[0]
            # the via sits at the mid-radius of the first heater annulus.
            r_via = 0.5 * (r0 + r1)
            # one lead on each side of +y.
            for sgn in (-1, 1):
                # ang is the lead angle, 10 deg either side of +y.
                ang = np.pi / 2 + sgn * np.radians(10.0)
                # (vx, vy) is the via centre.
                vx, vy = cx + r_via * np.cos(ang), cy + r_via * np.sin(ang)
                # both heater materials start the via at the heater top z1.
                zv0 = z1 if m != "metal" else z1
                # the via is 0.4 um square, then the Cu line is 0.6 um wide and 0.2 um thick.
                shapes.append(Shape3(f"via{i}_{sgn}", "box",
                                     (vx - 0.2, vx + 0.2, vy - 0.2, vy + 0.2, zv0, cfg.helper_lower_beol_bottom_um), "cu", 6))
                shapes.append(Shape3(f"m1_{i}_{sgn}", "box",
                                     (vx - 0.3, vx + 0.3, vy - 0.2, cy + R + 60.0, cfg.helper_lower_beol_bottom_um, cfg.helper_lower_beol_bottom_um + 0.2),
                                     "cu", 6))
    if bus:
        # the bus runs along x below the first ring, with a 0.2 um gap to the rib
        y_bus = centres[0][1] - (R + w / 2 + 0.2 + w / 2)
        # the bus spans the box in x with the rib width and film thickness.
        shapes.append(Shape3("bus", "box", (x0, x1, y_bus - w / 2, y_bus + w / 2, 0.0, tf), "si_film", 3))
    # return the shapes and the lateral extent of the box.
    return (
        shapes,
        (x0, x1, y0, y1),
    )


# Conforming tetrahedral mesh of the shapes (gmsh OCC fragment), um.
# Size field - h_ring in a box around the film of each ring, 3 h_ring in a wider box from 1 um into the BOX to 0.4 um above the pre-metal oxide, and elsewhere 4 h_ring + `growth` per um of distance from the row of rings, capped at h_far.
# Leads and bus get their own size boxes.
# returns p (3, N), t (4, E) and the shape index of each tetrahedron (by its centroid, highest priority wins).
# axes - N = mesh nodes, E = tetrahedra.
def assembly_mesh_3d(
    shapes: list,  # shapes = shapes (um) - model shapes in priority order - type list of Shape3
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - ring radius, slab extent, film and BEOL heights - type ThermalConfig
    centres: list,  # centres = (x, y) (um) - ring centres - type list of 2-tuples of float
    h_ring: float,  # h_ring = h_ring (um) - element size at the rings - type float scalar
    h_far: float = 60.0,  # h_far = h_far (um) - largest element size - type float scalar
    growth: float = 0.25,  # growth = growth (1) - far-field size increase per um of distance from the rings - type float scalar
    verbose: bool = False,  # verbose = verbose (1) - True prints gmsh output to the terminal - type bool
) -> tuple[
    np.ndarray,  # return[0] = p (um) - node coordinates (x, y, z) - type float ndarray, shape (3, N)
    np.ndarray,  # return[1] = t (1) - node indices of each tetrahedron - type int ndarray, shape (4, E)
    np.ndarray,  # return[2] = reg (1) - index into shapes of each tetrahedron - type int ndarray, shape (E,)
]:
    import gmsh

    gmsh.initialize()
    # finalize gmsh even when building or meshing fails.
    try:
        # a single thread, with terminal output only when verbose.
        gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.model.add("bank3d")
        occ = gmsh.model.occ
        tags = []
        # build one OCC solid per shape.
        for shp in shapes:
            # a box from its corner and its three side lengths.
            if shp.kind == "box":
                x0, x1, y0, y1, z0, z1 = shp.par
                # side lengths x1 - x0, y1 - y0 and z1 - z0.
                tags.append(occ.addBox(x0, y0, z0, x1 - x0, y1 - y0, z1 - z0))
            elif shp.kind == "sector":
                # a sector is an outer wedge of angle dth minus the inner wedge, rotated by th0 about its vertical axis.
                cx, cy, r0, r1, z0, z1, th0, dth = shp.par
                outer = occ.addCylinder(cx, cy, z0, 0, 0, z1 - z0, r1, angle=dth)
                inner = occ.addCylinder(cx, cy, z0, 0, 0, z1 - z0, r0, angle=dth)
                res, _ = occ.cut([(3, outer)], [(3, inner)])
                occ.rotate(res, cx, cy, z0, 0, 0, 1, th0)
                tags.append(res[0][1])
            else:
                # an annulus is the outer cylinder of height z1 - z0.
                cx, cy, r0, r1, z0, z1 = shp.par
                outer = occ.addCylinder(cx, cy, z0, 0, 0, z1 - z0, r1)
                # a positive inner radius cuts out the inner cylinder.
                if r0 > 0:
                    # subtract the inner cylinder of radius r0.
                    inner = occ.addCylinder(cx, cy, z0, 0, 0, z1 - z0, r0)
                    res, _ = occ.cut([(3, outer)], [(3, inner)])
                    tags.append(res[0][1])
                else:
                    # r0 = 0 keeps the full disk.
                    tags.append(outer)
        # fragment every solid against the others so the mesh conforms at all interfaces.
        occ.fragment([(3, tags[0])], [(3, t) for t in tags[1:]])
        occ.synchronize()
        fl = gmsh.model.mesh.field
        fids = []
        # xc is the centre and half the half-length of the row of ring centres, in um.
        xs = [c[0] for c in centres]
        xc, half = 0.5 * (min(xs) + max(xs)), 0.5 * (max(xs) - min(xs))
        R = cfg.radius_um
        # far field - 4 h_ring + growth * (distance from a stadium of radius R + 4 um around the line of ring centres, at film mid-height)
        f = fl.add("MathEval")
        fl.setString(f, "F", f"{1.0 * h_ring / 0.25} + {growth} * Sqrt(Max(Sqrt(Max(Abs(x-{xc})-{half},0)^2 + y^2)"
                             f" - {R + 4.0}, 0)^2 + (z - {cfg.helper_film_thickness_um / 2})^2)")
        fids.append(f)
        # two size boxes around each ring.
        for (cx, cy) in centres:
            # h_ring around the film and slab, then 3 h_ring from 1 um into the BOX to 0.4 um above the pre-metal oxide.
            for (rr, z0, z1, h) in [(R + cfg.slab_out_um + 0.6, -0.1, cfg.helper_film_thickness_um + 0.1, h_ring),
                                    (R + 6.0, -1.0, cfg.helper_lower_beol_bottom_um + 0.4, 3.0 * h_ring)]:
                # size h inside the box and 1e9 outside, so only the inside takes part in the minimum.
                f = fl.add("Box")
                fl.setNumber(f, "VIn", h)
                fl.setNumber(f, "VOut", 1e9)
                # the box spans rr either side of the ring centre in x and y.
                fl.setNumber(f, "XMin", cx - rr)
                fl.setNumber(f, "XMax", cx + rr)
                fl.setNumber(f, "YMin", cy - rr)
                fl.setNumber(f, "YMax", cy + rr)
                # and z0 to z1 in height, with a 2 um transition.
                fl.setNumber(f, "ZMin", z0)
                fl.setNumber(f, "ZMax", z1)
                fl.setNumber(f, "Thickness", 2.0)
                fids.append(f)
        # leads and bus get their own size boxes.
        for shp in shapes:
            # only the M1 lines, vias and bus.
            if shp.name.startswith("m1_") or shp.name.startswith("via") or shp.name == "bus":
                x0, x1, y0, y1, z0, z1 = shp.par
                f = fl.add("Box")
                # leads use the larger of 2 h_ring and 1.5 times their thickness capped at 0.5 um, the bus uses 2 h_ring.
                fl.setNumber(f, "VIn", max(2 * h_ring, min(0.5, (z1 - z0) * 1.5)) if shp.name != "bus" else 2 * h_ring)
                fl.setNumber(f, "VOut", 1e9)
                # the box extends 0.3 um beyond the shape laterally and 0.2 um vertically.
                for nm, v in zip(("XMin", "XMax", "YMin", "YMax", "ZMin", "ZMax"),
                                 (x0 - 0.3, x1 + 0.3, y0 - 0.3, y1 + 0.3, z0 - 0.2, z1 + 0.2)):
                    fl.setNumber(f, nm, v)
                fl.setNumber(f, "Thickness", 1.0)
                fids.append(f)
        # the background size is the minimum over all fields.
        fmin = fl.add("Min")
        fl.setNumbers(fmin, "FieldsList", fids)
        fl.setAsBackgroundMesh(fmin)
        # sizes come only from the background field, capped at h_far, with the gmsh algorithms and optimization set here.
        for k, v in (("Mesh.MeshSizeExtendFromBoundary", 0), ("Mesh.MeshSizeFromPoints", 0),
                     ("Mesh.MeshSizeFromCurvature", 0), ("Mesh.MeshSizeMax", h_far), ("Mesh.Algorithm", 6),
                     ("Mesh.Algorithm3D", 1), ("Mesh.Optimize", 1)):
            gmsh.option.setNumber(k, v)
        # generate the 3-D mesh and read its nodes and volume elements.
        gmsh.model.mesh.generate(3)
        ntags, coords, _ = gmsh.model.mesh.getNodes()
        etypes, _, enodes = gmsh.model.mesh.getElements(3)
    finally:
        # release gmsh in every case.
        gmsh.finalize()
    # tet is the node tags of the 4-node tetrahedra (gmsh element type 4), one row per element.
    tet = np.asarray(enodes[list(etypes).index(4)], np.int64).reshape(-1, 4)
    # renumber the node tags used by tetrahedra as 0 .. N-1.
    used = np.unique(tet)
    idx = np.full(int(ntags.max()) + 1, -1, np.int64)
    idx[used] = np.arange(used.size)
    # pos maps a node tag to its row in coords.
    pos = np.full(int(ntags.max()) + 1, -1, np.int64)
    pos[np.asarray(ntags, np.int64)] = np.arange(ntags.size)
    # p holds the coordinates of the used nodes and t the renumbered tetrahedra.
    p = np.asarray(coords).reshape(-1, 3)[pos[used]].T.copy()
    t = idx[tet].T.copy()
    # classify each tetrahedron by its centroid.
    cen = p[:, t].mean(axis=1)
    reg = np.full(t.shape[1], -1, int)
    # start below every priority so any containing shape wins.
    best = np.full(t.shape[1], -10 ** 9)
    # a later shape with equal or higher priority replaces the earlier choice.
    for i, shp in enumerate(shapes):
        # m marks centroids inside this shape at equal or higher priority.
        m = shp.helper_contains_points(*cen) & (shp.priority >= best)
        reg[m] = i
        best[m] = shp.priority
    # every tetrahedron must lie inside some shape.
    if np.any(reg < 0):
        raise RuntimeError("unclassified tetrahedra")
    return (
        p,
        t,
        reg,
    )


# return solve(X) for a symmetric positive-definite matrix A.
# solve each right-hand-side column with conjugate gradients at relative tolerance 1e-11.
# stiffness-dominated matrices use pyamg smoothed aggregation if its operator complexity is small.
# otherwise use Jacobi.
# large 3-D Krylov reductions pass this callable as their factor factory.
def solver_amg_factory(
    A: sp.spmatrix,  # A = A (matrix units) - symmetric positive-definite sparse matrix, K or a shifted pencil from the Krylov reduction - type scipy sparse matrix
) -> (
    Callable[[np.ndarray], np.ndarray]  # return = solve (1) - callable returning A^-1 X for X of shape (n,) or (n, m) - type Callable[[np.ndarray], np.ndarray]
):
    import pyamg

    A = sp.csr_matrix(A)
    # compare each diagonal with the sum of off-diagonal magnitudes, then take the median across rows.
    diagonal = A.diagonal()
    off_diagonal_magnitude = np.asarray(abs(A).sum(axis=1)).ravel() - np.abs(diagonal)
    dominance = float(np.median(diagonal / np.maximum(off_diagonal_magnitude, 1e-300)))
    preconditioner = None
    # a median dominance below 1.05 marks a stiffness-dominated matrix, which tries smoothed-aggregation AMG.
    if dominance < 1.05:
        # mass-dominated shifts can make AMG aggregation too costly.
        # use Jacobi for those matrices.
        # it converges quickly when the matrix is diagonally dominant.
        multilevel = pyamg.smoothed_aggregation_solver(A, symmetry="symmetric", max_coarse=2000, max_levels=12)
        # keep the AMG V-cycle only when its operator complexity is below 2.5.
        if multilevel.operator_complexity() < 2.5:
            preconditioner = multilevel.aspreconditioner(cycle="V")
        del multilevel
    # otherwise fall back to the Jacobi preconditioner 1/diag(A).
    if preconditioner is None:
        # Jacobi scales each row by the inverse diagonal.
        preconditioner = sp.diags(1.0 / diagonal)
    # hand back the solve callable bound to A and its preconditioner.
    return partial(_solver_conjugate_gradient_columns, A, preconditioner)


# solve A x = X for one right-hand side (n,) or each column of (n, m) by preconditioned CG.
# axes - N_rows = matrix rows, M_rhs = right-hand-side columns.
def _solver_conjugate_gradient_columns(
    A: sp.spmatrix,  # A = A (matrix units) - symmetric positive-definite sparse matrix in CSR form - type scipy sparse matrix, shape (N_rows, N_rows)
    preconditioner: spla.LinearOperator | sp.spmatrix,  # preconditioner = M (inverse matrix units) - AMG V-cycle or Jacobi 1/diag(A) - type scipy LinearOperator or sparse matrix
    X: np.ndarray,  # X = X (rhs units) - right-hand sides - type float ndarray, shape (N_rows,) or (N_rows, M_rhs)
) -> (
    np.ndarray  # return = x (solution units) - solutions with the shape of X - type float ndarray, shape (N_rows,) or (N_rows, M_rhs)
):
    X = np.asarray(X, float)
    # treat a single vector as one column.
    single_rhs = X.ndim == 1
    # a vector becomes one column, a matrix is used as is.
    rhs_columns = X[:, None] if single_rhs else X
    out = np.zeros_like(rhs_columns)
    # solve each column separately.
    for j in range(rhs_columns.shape[1]):
        # rhs is column j and rhs_norm its 2-norm.
        rhs = rhs_columns[:, j]
        rhs_norm = np.linalg.norm(rhs)
        # a zero right-hand side has the zero solution already stored in out.
        if rhs_norm == 0:
            continue
        x, info = spla.cg(A, rhs, rtol=1e-11, maxiter=2000, M=preconditioner)
        # a nonzero info means CG stopped without reaching the tolerance.
        if info != 0:
            raise RuntimeError(f"CG did not converge (info {info})")
        out[:, j] = x
    # return a vector for a vector input and a matrix otherwise.
    return out[:, 0] if single_rhs else out


# conduction weak form with k_x = k_y = k_r and k_z.
def _physics_conduction_form_3d(
    u: Any,  # u = u (K) - trial temperature field at the quadrature points - type skfem DiscreteField
    v: Any,  # v = v (1) - test function at the quadrature points - type skfem DiscreteField
    w: Any,  # w = w (mixed units) - quadrature data with the kr and kz conductivities - type skfem FormExtraParams
) -> (
    Any  # return = integrand (mixed units) - conduction integrand at each quadrature point, before the 1e-6 unit factor - type skfem integrand
):
    # k_r (du/dx dv/dx + du/dy dv/dy) + k_z du/dz dv/dz per unit volume.
    return w.kr * (u.grad[0] * v.grad[0] + u.grad[1] * v.grad[1]) + w.kz * u.grad[2] * v.grad[2]


# heat-capacity weak form.
def _physics_capacity_form_3d(
    u: Any,  # u = u (K) - trial temperature field at the quadrature points - type skfem DiscreteField
    v: Any,  # v = v (1) - test function at the quadrature points - type skfem DiscreteField
    w: Any,  # w = w (mixed units) - quadrature data with the rc heat capacity - type skfem FormExtraParams
) -> (
    Any  # return = integrand (mixed units) - heat-capacity integrand at each quadrature point, before the 1e-18 unit factor - type skfem integrand
):
    # rho_c u v per unit volume.
    return w.rc * u * v


# Robin boundary weak form on the bottom facets.
def _physics_robin_form_3d(
    h_bottom: float,  # h_bottom = h (W/(m^2 K)) - bottom contact conductance - type float scalar
    u: Any,  # u = u (K) - trial temperature field on the bottom facets - type skfem DiscreteField
    v: Any,  # v = v (1) - test function on the bottom facets - type skfem DiscreteField
    w: Any,  # w = w (um) - facet quadrature data - type skfem FormExtraParams
) -> (
    Any  # return = integrand (mixed units) - contact-conductance integrand at each facet quadrature point, h converted for areas in um^2 - type skfem integrand
):
    # h u v per unit area, with h converted for areas in um^2.
    return h_bottom * 1e-12 * u * v      # h in W/(m^2 K), area in um^2


# indicator load weak form.
def _physics_region_load_form_3d(
    v: Any,  # v = v (1) - test function at the quadrature points - type skfem DiscreteField
    w: Any,  # w = w (1) - quadrature data with the shape indicator ind - type skfem FormExtraParams
) -> (
    Any  # return = integrand (1) - indicator load integrand at each quadrature point - type skfem integrand
):
    # ind v per unit volume.
    return w.ind * v


# mark the facet midpoints that lie on the substrate bottom z = z_bot.
# axes - F = facets.
def _helper_bottom_facet_3d(
    z_bot: float,  # z_bot = z_bot (um) - height of the substrate bottom - type float scalar
    x: np.ndarray,  # x = x (um) - facet midpoint coordinates (x, y, z) - type float ndarray, shape (3, F)
) -> (
    np.ndarray  # return = on_bottom (1) - True where the facet midpoint lies at z_bot - type bool ndarray, shape (F,)
):
    # use an absolute tolerance so translating the mesh cannot change which faces touch the sink.
    return np.isclose(x[2], z_bot, rtol=0.0, atol=1e-9)


# P1 tetrahedral heat conduction with k_x = k_y = k_r and independent k_z.
# coordinates are in um.
# K is in W/K and M is in J/K on free DOFs.
# temperatures are rises above the sink in K.
# boundaries match AxisymFEM, without its 2 pi r volume factor.
# assembly_region_vector and assembly_point_vector return free-DOF vectors, whereas the AxisymFEM versions return full-DOF vectors.
class Fem3D:

    # build the P1 basis, assemble K and M and remove fixed-temperature DOFs.
    # axes - N = mesh nodes, E = tetrahedra.
    def __init__(
        self: Fem3D,  # self = fem (mixed units) - 3-D heat model being built - type Fem3D
        p: np.ndarray,  # p = p (um) - node coordinates (x, y, z) - type float ndarray, shape (3, N)
        t: np.ndarray,  # t = t (1) - node indices of each tetrahedron - type int ndarray, shape (4, E)
        reg: np.ndarray,  # reg = reg (1) - index into shapes of each tetrahedron - type int ndarray, shape (E,)
        shapes: list,  # shapes = shapes (um) - model shapes named by reg - type list of Shape3
        mats: dict,  # mats = table (mixed units) - (k_r W/(m K), k_z W/(m K), rho_c J/(m^3 K)) keyed by material - type dict of 3-tuples
        z_bot: float,  # z_bot = z_bot (um) - height of the substrate bottom - type float scalar
        bc: str = "dirichlet",  # bc = bottom condition (1) - "robin" contact conductance or "dirichlet" zero temperature rise - type str
        h_bottom: float = 2e4,  # h_bottom = h (W/(m^2 K)) - bottom contact conductance for the Robin condition - type float scalar
    ) -> (
        None  # return = None - set the mesh, basis, free DOFs and the free-DOF K and M - type None
    ):
        from skfem import Basis, BilinearForm, ElementTetP1, FacetBasis, MeshTet

        # keep the mesh, the shape of each tetrahedron and the shapes.
        self.mesh = MeshTet(np.ascontiguousarray(p), np.ascontiguousarray(t))
        self.reg = reg
        self.shapes = shapes
        self.basis = Basis(self.mesh, ElementTetP1())
        nq = self.basis.quadrature[0].shape[1]
        # per-element k_r, k_z (W/(m K)) and rho c (J/(m^3 K)), repeated over the quadrature points
        kr = np.array([mats[shapes[i].material][0] for i in reg])
        kz = np.array([mats[shapes[i].material][1] for i in reg])
        rc = np.array([mats[shapes[i].material][2] for i in reg])

        # the forms are in um (dV in um^3, gradients in 1/um) - 1e-6 and 1e-18 turn them into W/K and J/K.
        K = BilinearForm(_physics_conduction_form_3d).assemble(
            self.basis, kr=helper_repeat_per_quadrature_point(kr, nq) * 1e-6,
            kz=helper_repeat_per_quadrature_point(kz, nq) * 1e-6)
        M = BilinearForm(_physics_capacity_form_3d).assemble(
            self.basis, rc=helper_repeat_per_quadrature_point(rc, nq) * 1e-18)
        # only the external bottom face exchanges heat with the sink.
        bottom = self.mesh.facets_satisfying(partial(_helper_bottom_facet_3d, z_bot), boundaries_only=True)
        # a Robin bottom adds the contact conductance on the bottom facets and keeps every DOF free.
        if bc == "robin":
            fb = FacetBasis(self.mesh, ElementTetP1(), facets=bottom)
            # add the bottom contact conductance to K.
            K = K + BilinearForm(_physics_robin_form_3d).partial(h_bottom).assemble(fb)
            self.free = np.arange(self.basis.N)
        elif bc == "dirichlet":
            # the sink pins the bottom temperature, so those degrees of freedom leave the solve.
            D = self.basis.get_dofs(facets=bottom).all()
            self.free = np.setdiff1d(np.arange(self.basis.N), D)
        else:
            # a misspelled boundary condition would silently attach the device to a different heat sink.
            raise ValueError("bc must be robin or dirichlet")
        # keep the free rows and columns of K and M.
        self.K = K.tocsr()[self.free][:, self.free].tocsr()
        self.M = M.tocsr()[self.free][:, self.free].tocsr()
        self.n = self.free.size

    # Uniform load over the named shapes, normalized to sum 1 (a 1 W source or a volume-average observer).
    # axes - N_free = free DOFs.
    def assembly_region_vector(
        self: Fem3D,  # self = fem (mixed units) - 3-D heat model with shapes and free DOFs - type Fem3D
        names: list,  # names = shape names (1) - names of the shapes that carry the load - type list of str
    ) -> (
        np.ndarray  # return = b (1) - free-DOF load vector divided by the full-DOF sum - type float ndarray, shape (N_free,)
    ):
        from skfem import LinearForm
        nq = self.basis.quadrature[0].shape[1]
        # ind is 1 in the named shapes and 0 elsewhere, at every quadrature point.
        ids = [i for i, s_ in enumerate(self.shapes) if s_.name in names]
        ind = np.repeat(np.isin(self.reg, ids).astype(float)[:, None], nq, axis=1)
        b = LinearForm(_physics_region_load_form_3d).assemble(self.basis, ind=ind)
        # keep the free entries and normalize by the sum over all DOFs.
        return b[self.free] / b.sum()

    # Observer row v_i = sum_p w_p phi_i(x_p), with the weights normalized to sum 1.
    # pts (3, N) in um.
    # P1 interpolation, with a memory-bounded tetrahedron locator (a KD-tree of the centroids, batched barycentric tests over growing candidate lists. see `helper_locate_tets`).
    # axes - N = points, N_free = free DOFs.
    def assembly_point_vector(
        self: Fem3D,  # self = fem (mixed units) - 3-D heat model with mesh, basis and free DOFs - type Fem3D
        pts: np.ndarray,  # pts = x_p (um) - point coordinates (x, y, z) - type float ndarray, shape (3, N)
        wts: np.ndarray,  # wts = w_p (1) - positive point weights before normalization - type float ndarray, shape (N,)
    ) -> (
        np.ndarray  # return = v (1) - free-DOF observer row - type float ndarray, shape (N_free,)
    ):
        pts = np.asarray(pts, float)
        # normalize the weights to sum one.
        w = np.asarray(wts, float)
        w = w / w.sum()
        elem, bary = helper_locate_tets(self.mesh.p, self.mesh.t, pts, tree=self._cache_tree())
        # add w_p times each P1 basis value, the barycentric coordinate, to the four nodes of its tetrahedron.
        v = np.zeros(self.basis.N)
        np.add.at(v, self.mesh.t[:, elem].T.ravel(), (bary * w[:, None]).ravel())
        return v[self.free]

    # KD-tree of the tetrahedron centroids (built once).
    def _cache_tree(
        self: Fem3D,  # self = fem (mixed units) - 3-D heat model whose centroid tree is cached - type Fem3D
    ) -> (
        cKDTree  # return = centroid tree (um) - KD-tree of the tetrahedron centroids, built on first use - type scipy.spatial.cKDTree
    ):
        # build the tree on first use only.
        if not hasattr(self, "_ctree"):
            self._ctree = cKDTree(self.mesh.p[:, self.mesh.t].mean(axis=1).T)
        return self._ctree


# return containing element indices (n,) and barycentric coordinates (n, 4) for pts (3, n).
# mesh p and pts use the same length unit, um in this module.
# search the k0 nearest centroids first.
# multiply the candidate count by four for unlocated points, up to 3072.
# tol is the allowed negative barycentric coordinate.
# if no candidate contains a point, use the best tested candidate and clip its negative coordinates before normalizing.
# axes - N_node = mesh nodes, E = tetrahedra, P = query points.
def helper_locate_tets(
    p: np.ndarray,  # p = p (um) - node coordinates (x, y, z) - type float ndarray, shape (3, N_node)
    t: np.ndarray,  # t = t (1) - node indices of each tetrahedron - type int ndarray, shape (4, E)
    pts: np.ndarray,  # pts = x_p (um) - query point coordinates - type float ndarray, shape (3, P)
    tree: cKDTree | None = None,  # tree = centroid tree (um) - KD-tree of the tetrahedron centroids, or None to build one - type scipy.spatial.cKDTree | None
    k0: int = 12,  # k0 = k0 (1) - nearest centroids searched first - type int scalar
    tol: float = 1e-9,  # tol = tol (1) - allowed negative barycentric coordinate - type float scalar
) -> tuple[
    np.ndarray,  # return[0] = elem (1) - containing tetrahedron of each point - type int64 ndarray, shape (P,)
    np.ndarray,  # return[1] = bary (1) - barycentric coordinates of each point in that tetrahedron - type float ndarray, shape (P, 4)
]:
    # build the centroid tree when none is given.
    tree = tree or cKDTree(p[:, t].mean(axis=1).T)
    n_points = pts.shape[1]
    # results, -1 until a point is located.
    elem = np.full(n_points, -1, np.int64)
    bary = np.zeros((n_points, 4))
    # the best candidate so far of each point, ranked by its smallest barycentric coordinate.
    best_element = np.zeros(n_points, np.int64)
    best_min_coordinate = np.full(n_points, -np.inf)
    best_barycentric = np.zeros((n_points, 4))
    # every point starts unlocated with k0 candidates.
    pending_points = np.arange(n_points)
    n_candidates = k0
    n_elements = t.shape[1]
    # search until every point is located or the candidate count passes 3072.
    while pending_points.size and n_candidates <= 3072:
        # the nearest centroids of each unlocated point, at most every element.
        _, candidate_elements = tree.query(pts[:, pending_points].T, k=min(n_candidates, n_elements))
        candidate_elements = np.atleast_2d(candidate_elements)
        # test the j-th nearest candidate of every unlocated point at once.
        for j in range(candidate_elements.shape[1]):
            # stop once every point is located.
            if not pending_points.size:
                break
            # use column j only while the candidate rows match the unlocated points.
            candidate_element = candidate_elements[:, j] if candidate_elements.shape[0] == pending_points.size else None
            # rows that no longer match end this candidate list.
            if candidate_element is None:
                break
            # v0 is the first vertex, and the edge matrix holds the three edges from it.
            v0 = p[:, t[0, candidate_element]].T
            edge_matrix = np.stack([p[:, t[1, candidate_element]].T - v0,
                                    p[:, t[2, candidate_element]].T - v0,
                                    p[:, t[3, candidate_element]].T - v0], axis=2)
            # solve edges * lambda = x - v0 for the last three barycentric coordinates.
            local_coordinates = np.linalg.solve(edge_matrix, (pts[:, pending_points].T - v0)[:, :, None])[:, :, 0]
            # the first coordinate is 1 minus the sum of the other three.
            candidate_barycentric = np.column_stack([1 - local_coordinates.sum(axis=1), local_coordinates])
            # remember the candidate with the largest smallest coordinate as the fallback.
            min_coordinate = candidate_barycentric.min(axis=1)
            better_candidate = min_coordinate > best_min_coordinate[pending_points]
            best_min_coordinate[pending_points[better_candidate]] = min_coordinate[better_candidate]
            best_element[pending_points[better_candidate]] = candidate_element[better_candidate]
            best_barycentric[pending_points[better_candidate]] = candidate_barycentric[better_candidate]
            # a point is inside when no coordinate is below -tol.
            inside = min_coordinate >= -tol
            elem[pending_points[inside]] = candidate_element[inside]
            bary[pending_points[inside]] = candidate_barycentric[inside]
            # keep only the unlocated points and their candidates.
            keep = ~inside
            pending_points = pending_points[keep]
            candidate_elements = candidate_elements[keep]
        # four times more candidates for the next pass.
        n_candidates *= 4
    # points still unlocated take their best candidate.
    if pending_points.size:
        elem[pending_points] = best_element[pending_points]
        # clip its negative coordinates to zero, then normalize them to sum one.
        clipped_barycentric = np.clip(best_barycentric[pending_points], 0, None)
        bary[pending_points] = clipped_barycentric / clipped_barycentric.sum(axis=1, keepdims=True)
    return (
        elem,
        bary,
    )


# the ring_mode_weighted observer of a ring centred at (cx, cy), um - the mode-weight cross-section swept around the ring at nphi angles.
# returns points (3, N), um, and weights w_obs r.
# axes - Q = mode-weight points times nphi.
def helper_ring_observer_points_3d(
    mw_coarse: ModeWeight,  # mw_coarse = mode weight (mixed units) - coarse cross-section points (r, z) in um and weights w_obs - type ModeWeight
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - ring configuration, not read by this function - type ThermalConfig
    cx: float,  # cx = c_x (um) - ring centre x - type float scalar
    cy: float,  # cy = c_y (um) - ring centre y - type float scalar
    nphi: int = 48,  # nphi = n_phi (1) - sweep angles around the ring - type int scalar
) -> tuple[
    np.ndarray,  # return[0] = pts (um) - swept point coordinates (x, y, z) - type float ndarray, shape (3, Q)
    np.ndarray,  # return[1] = wts (1) - weights w_obs r of each swept point - type float ndarray, shape (Q,)
]:
    # nphi angles phi at the midpoints of equal sectors.
    phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    # r is the cross-section radius of each point, one row per point.
    r = mw_coarse.r[:, None]
    # sweep each point around the ring centre.
    x = cx + r * np.cos(phi)[None, :]
    y = cy + r * np.sin(phi)[None, :]
    z = np.broadcast_to(mw_coarse.z[:, None], x.shape)
    # the weights w_obs are multiplied by r for the volume element, the same at every angle.
    w = np.broadcast_to((mw_coarse.w_obs * mw_coarse.r)[:, None], x.shape)
    return (
        np.vstack([x.ravel(), y.ravel(), z.ravel()]),
        w.ravel(),
    )


# list the heater bodies of ring i, the shapes named heater{i}_*.
def _helper_heater_shape_names(
    shapes: list,  # shapes = shapes (um) - model shapes of the bank - type list of Shape3
    i: int,  # i = ring (1) - index of the ring in the bank - type int scalar
) -> (
    list  # return = names (1) - names of the heater shapes of ring i, in shape order - type list of str
):
    # heater shapes of ring i carry the prefix heater{i}_.
    return [s_.name for s_ in shapes if s_.name.startswith(f"heater{i}_")]


# build, mesh and reduce a 3-D model.
# returns the exact DC gains (O, S) in K/W, the modal ROM and mesh info.
# Sources - the heaters of the rings `driven` (indices into `centres`).
# Observers, in row order - ring_mode_weighted of every ring, heater_resistor of every ring, then ring_mode_weighted at every `victims` position (probe only - no ring structure there).
# h_ring - element size at the rings, um.
# axes - O = observer rows, S = driven rings.
def physics_three_d_response(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - stack, ring, heater family, materials and bottom condition - type ThermalConfig
    centres: list,  # centres = (x, y) (um) - ring centres - type list of 2-tuples of float
    driven: list,  # driven = driven rings (1) - indices into centres of the heated rings - type list of int
    h_ring: float,  # h_ring = h_ring (um) - element size at the rings - type float scalar
    mw_coarse: ModeWeight,  # mw_coarse = mode weight (mixed units) - coarse ring cross-section points in um and weights - type ModeWeight
    leads: bool,  # leads = leads flag (1) - True adds the heater vias and M1 Cu lines - type bool
    bus: bool,  # bus = bus flag (1) - True adds the bus waveguide - type bool
    per_decade: float = 2.0,  # per_decade = shifts (1/decade) - Krylov shifts per frequency decade - type float scalar
    margin: float = 400.0,  # margin = margin (um) - box extension beyond the rings - type float scalar
    arcs: list | None = None,  # arcs = arcs (rad) - (centre angle, span) of each resistor arc, or None for full annuli - type list of 2-tuples | None
    victims: list | tuple = (),  # victims = (x, y) (um) - probe-only ring observer positions - type list or tuple of 2-tuples of float
) -> tuple[
    np.ndarray,  # return[0] = dc (K/W) - exact DC gains C K^-1 B - type float ndarray, shape (O, S)
    mor.Foster,  # return[1] = rom (K/W) - Galerkin modal Foster ROM with residues of shape (O, S, r) - type mor.Foster
    dict,  # return[2] = info (mixed units) - mesh size, timings in s, ROM order and DC error - type dict
]:
    t0 = time.time()
    shapes, _ = assembly_bank_geometry_3d(cfg, centres, margin_um=margin, leads=leads, bus=bus, arcs=arcs)
    # victim probes need the box to reach them.
    if victims:
        # widen the margin to 400 um beyond the farthest victim in x, then rebuild the shapes.
        margin = max(margin, max(abs(v[0]) for v in victims) + 400.0)
        shapes, _ = assembly_bank_geometry_3d(cfg, centres, margin_um=margin, leads=leads, bus=bus, arcs=arcs)
    mats = dict(physics_material_table(cfg))
    # isotropic Cu - k_r = k_z = the BEOL Cu conductivity, and the Cu rho_c.
    mats["cu"] = ((float(materials.physics_metal_conductivity("cu_beol", cfg.t_k)),) * 2
                  + (float(materials.physics_volumetric_heat_capacity("cu", cfg.t_k)),))       # the solid Cu of the leads
    # p is the node coordinates, t is the tetrahedra and reg the shape of each tetrahedron.
    p, t, reg = assembly_mesh_3d(shapes, cfg, centres, h_ring)
    # meshing time in s.
    t_mesh = time.time() - t0
    fem = Fem3D(p, t, reg, shapes, mats, cfg.helper_substrate_bottom_um, cfg.bottom_bc, cfg.h_bottom_w_per_m2_k)
    # B is the source matrix, one 1 W heater column per driven ring.
    B = np.column_stack([fem.assembly_region_vector(_helper_heater_shape_names(shapes, i)) for i in driven])
    # observer rows - the ring observer of every ring, then the heater of every ring, then the victim probes.
    rows = [fem.assembly_point_vector(*helper_ring_observer_points_3d(mw_coarse, cfg, cx, cy)) for (cx, cy) in centres]
    # append the heater observer of every ring.
    rows += [fem.assembly_region_vector(_helper_heater_shape_names(shapes, i)) for i in range(len(centres))]
    # append the probe-only ring observers at the victim positions.
    rows += [fem.assembly_point_vector(*helper_ring_observer_points_3d(mw_coarse, cfg, vx, vy)) for (vx, vy) in victims]   # probe-only rings
    # C is the observer matrix, one row per observer.
    C = np.vstack(rows)
    # Krylov shifts from 10 mHz to 100 MHz plus zero, with AMG-preconditioned CG solves.
    shifts = mor.helper_log_shifts(1e-2, 1e8, per_decade)
    # V is the orthonormal Krylov basis, and fm the Galerkin modal ROM on it.
    V = mor.assembly_rational_krylov_basis(fem.K, fem.M, B, shifts, n_moments=2, factor=solver_amg_factory)
    fm = mor.assembly_galerkin_modal(fem.K, fem.M, B, C, V)
    # exact DC gains C K^-1 B in K/W.
    dc = np.asarray(C @ solver_amg_factory(fem.K)(B))
    # record the mesh, timings and the largest relative ROM DC error |H_rom(0) - H(0)| / |H(0)|.
    info = {"nodes": int(fem.mesh.nvertices), "tets": int(fem.mesh.nelements), "h_ring_um": h_ring,
            "mesh_seconds": round(t_mesh, 1), "total_seconds": round(time.time() - t0, 1),
            "rom_order": int(fm.taus.size),
            "rom_dc_rel_err": float(np.max(np.abs(fm.physics_dc_gain - dc) / np.abs(dc))), "leads": leads, "bus": bus,
            "margin_um": margin}
    io_log_progress(f"3-D model ({len(centres)} rings, h {h_ring}): {info}")
    return (
        dc,
        fm,
        info,
    )
