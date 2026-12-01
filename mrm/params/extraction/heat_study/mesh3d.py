# Build the three-dimensional mesh and solve for temperatures across the bank.
from __future__ import annotations

import time
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from mrm import materials
from mrm.params.extraction import mor

from mrm.params.extraction.heat_study.device import ThermalConfig, io_log_progress, physics_material_table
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
    def helper_contains_points(
        self: Shape3,
        x,
        y,
        z,
    ):
        if self.kind == "box":
            x0, x1, y0, y1, z0, z1 = self.par
            return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1)
        if self.kind == "sector":
            cx, cy, r0, r1, z0, z1, th0, dth = self.par
            r = np.hypot(x - cx, y - cy)
            th = np.mod(np.arctan2(y - cy, x - cx) - th0, 2 * np.pi)
            return (r >= r0) & (r <= r1) & (z >= z0) & (z <= z1) & (th <= dth)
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
    cfg: ThermalConfig,
    centres,
    margin_um: float = 400.0,
    leads: bool = True,
    bus: bool = True,
    arcs=None,
) -> tuple:
    xs = [c[0] for c in centres]
    x0, x1 = min(xs) - margin_um, max(xs) + margin_um
    y0, y1 = -margin_um, margin_um
    R, w, tf, ts = cfg.radius_um, cfg.helper_rib_width_um, cfg.helper_film_thickness_um, cfg.helper_slab_thickness_um
    shapes = [Shape3("sub", "box", (x0, x1, y0, y1, cfg.helper_substrate_bottom_um, -cfg.box_um), "si_sub"),
              Shape3("box", "box", (x0, x1, y0, y1, -cfg.box_um, 0.0), "box"),
              Shape3("clad", "box", (x0, x1, y0, y1, 0.0, cfg.helper_lower_beol_bottom_um), "clad"),
              Shape3("beol_lo", "box", (x0, x1, y0, y1, cfg.helper_lower_beol_bottom_um, cfg.helper_beol_boundary_um), "beol_lo"),
              Shape3("beol_hi", "box", (x0, x1, y0, y1, cfg.helper_beol_boundary_um, cfg.helper_upper_beol_top_um), "beol_hi"),
              Shape3("pass", "box", (x0, x1, y0, y1, cfg.helper_upper_beol_top_um, cfg.helper_stack_top_um), "pass")]
    s_in, s_out = cfg.helper_slab_extents()
    for i, (cx, cy) in enumerate(centres):
        keepout_r = R + cfg.keepout_um
        shapes += [
            Shape3(f"ko_lo{i}", "annulus", (cx, cy, 0.0, keepout_r, cfg.helper_lower_beol_bottom_um, cfg.helper_beol_boundary_um), "beol_lo_ko", 1),
            Shape3(f"ko_hi{i}", "annulus", (cx, cy, 0.0, keepout_r, cfg.helper_beol_boundary_um, cfg.helper_upper_beol_top_um), "beol_hi_ko", 1),
            Shape3(f"slab{i}", "annulus", (cx, cy, R - w / 2 - s_in, R + w / 2 + s_out, 0.0, ts), "si_slab", 2),
            Shape3(f"rib{i}", "annulus", (cx, cy, R - w / 2, R + w / 2, 0.0, tf), "si_film", 3)]
        for k, (r0, r1, z0, z1, m) in enumerate(cfg.assembly_heater_rects()):
            if arcs is None:
                shapes.append(Shape3(f"heater{i}_{k}", "annulus", (cx, cy, r0, r1, z0, z1), m, 5))
            else:       # resistor arcs (centre angle, span) in rad, each a separate body of the same heater
                for a, (thc, dth) in enumerate(arcs):
                    shapes.append(Shape3(f"heater{i}_{k}_arc{a}", "sector",
                                         (cx, cy, r0, r1, z0, z1, thc - dth / 2, dth), m, 5))
        if cfg.family == "silicide_undercut":
            shapes.append(Shape3(f"undercut{i}", "annulus", (cx, cy, 0.0, cfg.helper_undercut_radius_um(),
                                                              -cfg.box_um - cfg.undercut_depth_um, -cfg.box_um),
                                 "air", 6))
        if leads:
            # two leads at +/-10 deg from +y on the first heater annulus - a 0.4 um via up to the first BEOL level, then a 0.6 um wide, 0.2 um thick Cu line that runs 60 um past the ring in +y
            r0, r1, z0, z1, m = cfg.assembly_heater_rects()[0]
            r_via = 0.5 * (r0 + r1)
            for sgn in (-1, 1):
                ang = np.pi / 2 + sgn * np.radians(10.0)
                vx, vy = cx + r_via * np.cos(ang), cy + r_via * np.sin(ang)
                zv0 = z1 if m != "metal" else z1
                shapes.append(Shape3(f"via{i}_{sgn}", "box",
                                     (vx - 0.2, vx + 0.2, vy - 0.2, vy + 0.2, zv0, cfg.helper_lower_beol_bottom_um), "cu", 6))
                shapes.append(Shape3(f"m1_{i}_{sgn}", "box",
                                     (vx - 0.3, vx + 0.3, vy - 0.2, cy + R + 60.0, cfg.helper_lower_beol_bottom_um, cfg.helper_lower_beol_bottom_um + 0.2),
                                     "cu", 6))
    if bus:
        # the bus runs along x below the first ring, with a 0.2 um gap to the rib
        y_bus = centres[0][1] - (R + w / 2 + 0.2 + w / 2)
        shapes.append(Shape3("bus", "box", (x0, x1, y_bus - w / 2, y_bus + w / 2, 0.0, tf), "si_film", 3))
    return (
        shapes,
        (x0, x1, y0, y1),
    )


# Conforming tetrahedral mesh of the shapes (gmsh OCC fragment), um.
# Size field - h_ring in a box around the film of each ring, 3 h_ring in a wider box from 1 um into the BOX to 0.4 um above the pre-metal oxide, and elsewhere 4 h_ring + `growth` per um of distance from the row of rings, capped at h_far.
# Leads and bus get their own size boxes.
# returns p (3, N), t (4, E) and the shape index of each tetrahedron (by its centroid, highest priority wins).
def assembly_mesh_3d(
    shapes: list,
    cfg: ThermalConfig,
    centres,
    h_ring: float,
    h_far: float = 60.0,
    growth: float = 0.25,
    verbose: bool = False,
):
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.model.add("bank3d")
        occ = gmsh.model.occ
        tags = []
        for shp in shapes:
            if shp.kind == "box":
                x0, x1, y0, y1, z0, z1 = shp.par
                tags.append(occ.addBox(x0, y0, z0, x1 - x0, y1 - y0, z1 - z0))
            elif shp.kind == "sector":
                cx, cy, r0, r1, z0, z1, th0, dth = shp.par
                outer = occ.addCylinder(cx, cy, z0, 0, 0, z1 - z0, r1, angle=dth)
                inner = occ.addCylinder(cx, cy, z0, 0, 0, z1 - z0, r0, angle=dth)
                res, _ = occ.cut([(3, outer)], [(3, inner)])
                occ.rotate(res, cx, cy, z0, 0, 0, 1, th0)
                tags.append(res[0][1])
            else:
                cx, cy, r0, r1, z0, z1 = shp.par
                outer = occ.addCylinder(cx, cy, z0, 0, 0, z1 - z0, r1)
                if r0 > 0:
                    inner = occ.addCylinder(cx, cy, z0, 0, 0, z1 - z0, r0)
                    res, _ = occ.cut([(3, outer)], [(3, inner)])
                    tags.append(res[0][1])
                else:
                    tags.append(outer)
        occ.fragment([(3, tags[0])], [(3, t) for t in tags[1:]])
        occ.synchronize()
        fl = gmsh.model.mesh.field
        fids = []
        xs = [c[0] for c in centres]
        xc, half = 0.5 * (min(xs) + max(xs)), 0.5 * (max(xs) - min(xs))
        R = cfg.radius_um
        # far field - 4 h_ring + growth * (distance from a stadium of radius R + 4 um around the line of ring centres, at film mid-height)
        f = fl.add("MathEval")
        fl.setString(f, "F", f"{1.0 * h_ring / 0.25} + {growth} * Sqrt(Max(Sqrt(Max(Abs(x-{xc})-{half},0)^2 + y^2)"
                             f" - {R + 4.0}, 0)^2 + (z - {cfg.helper_film_thickness_um / 2})^2)")
        fids.append(f)
        for (cx, cy) in centres:
            for (rr, z0, z1, h) in [(R + cfg.slab_out_um + 0.6, -0.1, cfg.helper_film_thickness_um + 0.1, h_ring),
                                    (R + 6.0, -1.0, cfg.helper_lower_beol_bottom_um + 0.4, 3.0 * h_ring)]:
                f = fl.add("Box")
                fl.setNumber(f, "VIn", h)
                fl.setNumber(f, "VOut", 1e9)
                fl.setNumber(f, "XMin", cx - rr)
                fl.setNumber(f, "XMax", cx + rr)
                fl.setNumber(f, "YMin", cy - rr)
                fl.setNumber(f, "YMax", cy + rr)
                fl.setNumber(f, "ZMin", z0)
                fl.setNumber(f, "ZMax", z1)
                fl.setNumber(f, "Thickness", 2.0)
                fids.append(f)
        for shp in shapes:
            if shp.name.startswith("m1_") or shp.name.startswith("via") or shp.name == "bus":
                x0, x1, y0, y1, z0, z1 = shp.par
                f = fl.add("Box")
                fl.setNumber(f, "VIn", max(2 * h_ring, min(0.5, (z1 - z0) * 1.5)) if shp.name != "bus" else 2 * h_ring)
                fl.setNumber(f, "VOut", 1e9)
                for nm, v in zip(("XMin", "XMax", "YMin", "YMax", "ZMin", "ZMax"),
                                 (x0 - 0.3, x1 + 0.3, y0 - 0.3, y1 + 0.3, z0 - 0.2, z1 + 0.2)):
                    fl.setNumber(f, nm, v)
                fl.setNumber(f, "Thickness", 1.0)
                fids.append(f)
        fmin = fl.add("Min")
        fl.setNumbers(fmin, "FieldsList", fids)
        fl.setAsBackgroundMesh(fmin)
        for k, v in (("Mesh.MeshSizeExtendFromBoundary", 0), ("Mesh.MeshSizeFromPoints", 0),
                     ("Mesh.MeshSizeFromCurvature", 0), ("Mesh.MeshSizeMax", h_far), ("Mesh.Algorithm", 6),
                     ("Mesh.Algorithm3D", 1), ("Mesh.Optimize", 1)):
            gmsh.option.setNumber(k, v)
        gmsh.model.mesh.generate(3)
        ntags, coords, _ = gmsh.model.mesh.getNodes()
        etypes, _, enodes = gmsh.model.mesh.getElements(3)
    finally:
        gmsh.finalize()
    tet = np.asarray(enodes[list(etypes).index(4)], np.int64).reshape(-1, 4)
    used = np.unique(tet)
    idx = np.full(int(ntags.max()) + 1, -1, np.int64)
    idx[used] = np.arange(used.size)
    pos = np.full(int(ntags.max()) + 1, -1, np.int64)
    pos[np.asarray(ntags, np.int64)] = np.arange(ntags.size)
    p = np.asarray(coords).reshape(-1, 3)[pos[used]].T.copy()
    t = idx[tet].T.copy()
    cen = p[:, t].mean(axis=1)
    reg = np.full(t.shape[1], -1, int)
    best = np.full(t.shape[1], -10 ** 9)
    for i, shp in enumerate(shapes):
        m = shp.helper_contains_points(*cen) & (shp.priority >= best)
        reg[m] = i
        best[m] = shp.priority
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
    A,
):
    import pyamg

    A = sp.csr_matrix(A)
    # compare each diagonal with the sum of off-diagonal magnitudes, then take the median across rows.
    diagonal = A.diagonal()
    off_diagonal_magnitude = np.asarray(abs(A).sum(axis=1)).ravel() - np.abs(diagonal)
    dominance = float(np.median(diagonal / np.maximum(off_diagonal_magnitude, 1e-300)))
    preconditioner = None
    if dominance < 1.05:
        # mass-dominated shifts can make AMG aggregation too costly.
        # use Jacobi for those matrices.
        # it converges quickly when the matrix is diagonally dominant.
        multilevel = pyamg.smoothed_aggregation_solver(A, symmetry="symmetric", max_coarse=2000, max_levels=12)
        if multilevel.operator_complexity() < 2.5:
            preconditioner = multilevel.aspreconditioner(cycle="V")
        del multilevel
    if preconditioner is None:
        preconditioner = sp.diags(1.0 / diagonal)

    def solver_conjugate_gradient_columns(X):
        X = np.asarray(X, float)
        single_rhs = X.ndim == 1
        rhs_columns = X[:, None] if single_rhs else X
        out = np.zeros_like(rhs_columns)
        for j in range(rhs_columns.shape[1]):
            rhs = rhs_columns[:, j]
            rhs_norm = np.linalg.norm(rhs)
            if rhs_norm == 0:
                continue
            x, info = spla.cg(A, rhs, rtol=1e-11, maxiter=2000, M=preconditioner)
            if info != 0:
                raise RuntimeError(f"CG did not converge (info {info})")
            out[:, j] = x
        return out[:, 0] if single_rhs else out
    return solver_conjugate_gradient_columns


# P1 tetrahedral heat conduction with k_x = k_y = k_r and independent k_z.
# coordinates are in um.
# K is in W/K and M is in J/K on free DOFs.
# temperatures are rises above the sink in K.
# boundaries match AxisymFEM, without its 2 pi r volume factor.
# assembly_region_vector and assembly_point_vector return free-DOF vectors, whereas the AxisymFEM versions return full-DOF vectors.
class Fem3D:

    def __init__(
        self: Fem3D,
        p,
        t,
        reg,
        shapes,
        mats,
        z_bot,
        bc: str = "dirichlet",
        h_bottom: float = 2e4,
    ) -> None:
        from skfem import Basis, BilinearForm, ElementTetP1, FacetBasis, LinearForm, MeshTet  # noqa: F401

        self.mesh = MeshTet(np.ascontiguousarray(p), np.ascontiguousarray(t))
        self.reg = reg
        self.shapes = shapes
        self.basis = Basis(self.mesh, ElementTetP1())
        nq = self.basis.quadrature[0].shape[1]
        kr = np.array([mats[shapes[i].material][0] for i in reg])
        kz = np.array([mats[shapes[i].material][1] for i in reg])
        rc = np.array([mats[shapes[i].material][2] for i in reg])
        per_qp = lambda a: np.repeat(a[:, None], nq, axis=1)  # noqa: E731

        @BilinearForm
        def physics_conduction_form(u, v, w):
            return w.kr * (u.grad[0] * v.grad[0] + u.grad[1] * v.grad[1]) + w.kz * u.grad[2] * v.grad[2]

        @BilinearForm
        def physics_capacity_form(u, v, w):
            return w.rc * u * v

        K = physics_conduction_form.assemble(self.basis, kr=per_qp(kr) * 1e-6, kz=per_qp(kz) * 1e-6)
        M = physics_capacity_form.assemble(self.basis, rc=per_qp(rc) * 1e-18)
        bottom = self.mesh.facets_satisfying(lambda x: np.isclose(x[2], z_bot, atol=1e-9))
        if bc == "robin":
            fb = FacetBasis(self.mesh, ElementTetP1(), facets=bottom)

            @BilinearForm
            def physics_robin_form(
                u,
                v,
                w,
            ):
                return h_bottom * 1e-12 * u * v

            K = K + physics_robin_form.assemble(fb)
            self.free = np.arange(self.basis.N)
        else:
            D = self.basis.get_dofs(facets=bottom).all()
            self.free = np.setdiff1d(np.arange(self.basis.N), D)
        self.K = K.tocsr()[self.free][:, self.free].tocsr()
        self.M = M.tocsr()[self.free][:, self.free].tocsr()
        self.n = self.free.size

    # Uniform load over the named shapes, normalized to sum 1 (a 1 W source or a volume-average observer).
    def assembly_region_vector(
        self: Fem3D,
        names,
    ) -> np.ndarray:
        from skfem import LinearForm
        nq = self.basis.quadrature[0].shape[1]
        ids = [i for i, s_ in enumerate(self.shapes) if s_.name in names]
        ind = np.repeat(np.isin(self.reg, ids).astype(float)[:, None], nq, axis=1)

        @LinearForm
        def physics_region_load_form(v, w):
            return w.ind * v

        b = physics_region_load_form.assemble(self.basis, ind=ind)
        return b[self.free] / b.sum()

    # Observer row v_i = sum_p w_p phi_i(x_p), with the weights normalized to sum 1.
    # pts (3, N) in um.
    # P1 interpolation, with a memory-bounded tetrahedron locator (a KD-tree of the centroids, batched barycentric tests over growing candidate lists. see `helper_locate_tets`).
    def assembly_point_vector(
        self: Fem3D,
        pts,
        wts,
    ) -> np.ndarray:
        pts = np.asarray(pts, float)
        w = np.asarray(wts, float)
        w = w / w.sum()
        elem, bary = helper_locate_tets(self.mesh.p, self.mesh.t, pts, tree=self._cache_tree())
        v = np.zeros(self.basis.N)
        np.add.at(v, self.mesh.t[:, elem].T.ravel(), (bary * w[:, None]).ravel())
        return v[self.free]

    # KD-tree of the tetrahedron centroids (built once).
    def _cache_tree(
        self: Fem3D,
    ):
        from scipy.spatial import cKDTree
        if not hasattr(self, "_ctree"):
            self._ctree = cKDTree(self.mesh.p[:, self.mesh.t].mean(axis=1).T)
        return self._ctree


# return containing element indices (n,) and barycentric coordinates (n, 4) for pts (3, n).
# mesh p and pts use the same length unit, um in this module.
# search the k0 nearest centroids first.
# multiply the candidate count by four for unlocated points, up to 3072.
# tol is the allowed negative barycentric coordinate.
# if no candidate contains a point, use the best tested candidate and clip its negative coordinates before normalizing.
def helper_locate_tets(
    p,
    t,
    pts,
    tree=None,
    k0: int = 12,
    tol: float = 1e-9,
):
    from scipy.spatial import cKDTree
    tree = tree or cKDTree(p[:, t].mean(axis=1).T)
    n_points = pts.shape[1]
    elem = np.full(n_points, -1, np.int64)
    bary = np.zeros((n_points, 4))
    best_element = np.zeros(n_points, np.int64)
    best_min_coordinate = np.full(n_points, -np.inf)
    best_barycentric = np.zeros((n_points, 4))
    pending_points = np.arange(n_points)
    n_candidates = k0
    n_elements = t.shape[1]
    while pending_points.size and n_candidates <= 3072:
        _, candidate_elements = tree.query(pts[:, pending_points].T, k=min(n_candidates, n_elements))
        candidate_elements = np.atleast_2d(candidate_elements)
        for j in range(candidate_elements.shape[1]):
            if not pending_points.size:
                break
            candidate_element = candidate_elements[:, j] if candidate_elements.shape[0] == pending_points.size else None
            if candidate_element is None:
                break
            v0 = p[:, t[0, candidate_element]].T
            edge_matrix = np.stack([p[:, t[1, candidate_element]].T - v0,
                                    p[:, t[2, candidate_element]].T - v0,
                                    p[:, t[3, candidate_element]].T - v0], axis=2)
            local_coordinates = np.linalg.solve(edge_matrix, (pts[:, pending_points].T - v0)[:, :, None])[:, :, 0]
            candidate_barycentric = np.column_stack([1 - local_coordinates.sum(axis=1), local_coordinates])
            min_coordinate = candidate_barycentric.min(axis=1)
            better_candidate = min_coordinate > best_min_coordinate[pending_points]
            best_min_coordinate[pending_points[better_candidate]] = min_coordinate[better_candidate]
            best_element[pending_points[better_candidate]] = candidate_element[better_candidate]
            best_barycentric[pending_points[better_candidate]] = candidate_barycentric[better_candidate]
            inside = min_coordinate >= -tol
            elem[pending_points[inside]] = candidate_element[inside]
            bary[pending_points[inside]] = candidate_barycentric[inside]
            keep = ~inside
            pending_points = pending_points[keep]
            candidate_elements = candidate_elements[keep]
        n_candidates *= 4
    if pending_points.size:
        elem[pending_points] = best_element[pending_points]
        clipped_barycentric = np.clip(best_barycentric[pending_points], 0, None)
        bary[pending_points] = clipped_barycentric / clipped_barycentric.sum(axis=1, keepdims=True)
    return (
        elem,
        bary,
    )


# the ring_mode_weighted observer of a ring centred at (cx, cy), um - the mode-weight cross-section swept around the ring at nphi angles.
# returns points (3, N), um, and weights w_obs r.
def helper_ring_observer_points_3d(
    mw_coarse: ModeWeight,
    cfg: ThermalConfig,
    cx: float,
    cy: float,
    nphi: int = 48,
):
    phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    r = mw_coarse.r[:, None]
    x = cx + r * np.cos(phi)[None, :]
    y = cy + r * np.sin(phi)[None, :]
    z = np.broadcast_to(mw_coarse.z[:, None], x.shape)
    w = np.broadcast_to((mw_coarse.w_obs * mw_coarse.r)[:, None], x.shape)
    return (
        np.vstack([x.ravel(), y.ravel(), z.ravel()]),
        w.ravel(),
    )


# build, mesh and reduce a 3-D model.
# returns the exact DC gains (O, S) in K/W, the modal ROM and mesh info.
# Sources - the heaters of the rings `driven` (indices into `centres`).
# Observers, in row order - ring_mode_weighted of every ring, heater_resistor of every ring, then ring_mode_weighted at every `victims` position (probe only - no ring structure there).
# h_ring - element size at the rings, um.
def physics_three_d_response(
    cfg: ThermalConfig,
    centres,
    driven,
    h_ring,
    mw_coarse,
    leads,
    bus,
    per_decade: float = 2.0,
    margin: float = 400.0,
    arcs=None,
    victims=(),
):
    t0 = time.time()
    shapes, _ = assembly_bank_geometry_3d(cfg, centres, margin_um=margin, leads=leads, bus=bus, arcs=arcs)
    if victims:
        margin = max(margin, max(abs(v[0]) for v in victims) + 400.0)
        shapes, _ = assembly_bank_geometry_3d(cfg, centres, margin_um=margin, leads=leads, bus=bus, arcs=arcs)
    mats = dict(physics_material_table(cfg))
    mats["cu"] = ((float(materials.physics_metal_conductivity("cu_beol", cfg.t_k)),) * 2
                  + (float(materials.physics_volumetric_heat_capacity("cu", cfg.t_k)),))       # the solid Cu of the leads
    p, t, reg = assembly_mesh_3d(shapes, cfg, centres, h_ring)
    t_mesh = time.time() - t0
    fem = Fem3D(p, t, reg, shapes, mats, cfg.helper_substrate_bottom_um, cfg.bottom_bc, cfg.h_bottom_w_per_m2_k)
    heater_names = lambda i: [s_.name for s_ in shapes if s_.name.startswith(f"heater{i}_")]  # noqa: E731
    B = np.column_stack([fem.assembly_region_vector(heater_names(i)) for i in driven])
    rows = [fem.assembly_point_vector(*helper_ring_observer_points_3d(mw_coarse, cfg, cx, cy)) for (cx, cy) in centres]
    rows += [fem.assembly_region_vector(heater_names(i)) for i in range(len(centres))]
    rows += [fem.assembly_point_vector(*helper_ring_observer_points_3d(mw_coarse, cfg, vx, vy)) for (vx, vy) in victims]   # probe-only rings
    C = np.vstack(rows)
    shifts = mor.helper_log_shifts(1e-2, 1e8, per_decade)
    V = mor.assembly_rational_krylov_basis(fem.K, fem.M, B, shifts, n_moments=2, factor=solver_amg_factory)
    fm = mor.assembly_galerkin_modal(fem.K, fem.M, B, C, V)
    dc = np.asarray(C @ solver_amg_factory(fem.K)(B))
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
