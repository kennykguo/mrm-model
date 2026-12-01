# Materials and interfaces in the two-dimensional axisymmetric mesh.
from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
import numpy as np

from mrm.params.extraction.heat_study.device import CROSS_R_UM, ThermalConfig


# geometry (axisymmetric rectangles in r, z)
# one material rectangle in (r, z), with all four limits in um.
# overlapping rectangles are allowed.
# classify selects the highest priority, then the later entry on a tie.
# priorities are stack 0, metal keep-out 1, slab 2, rib 3, heater shell 4, heater 5 and cavity 6.
@dataclass
class Rect:
    name: str
    r0: float
    r1: float
    z0: float
    z1: float
    material: str
    priority: int = 0

    # Boolean mask of the points (r, z) inside the rect (edges included).
    # axes - N = points.
    def helper_contains_points(
        self: Rect,  # self = rect (um) - material rectangle with limits r0, r1, z0, z1 - type Rect
        r: np.ndarray,  # r = r (um) - radial point coordinates - type float ndarray, shape (N,), broadcast with z
        z: np.ndarray,  # z = z (um) - vertical point coordinates from the BOX top - type float ndarray, shape (N,), broadcast with r
    ) -> (
        np.ndarray  # return = inside (1) - True where the point lies inside or on the rectangle - type bool ndarray, shape (N,)
    ):
        # a point is inside when both coordinates lie within the closed limits.
        return (r >= self.r0) & (r <= self.r1) & (z >= self.z0) & (z <= self.z1)


# build model A - a ring rib, slabs, heater and optional cavity in the full stack.
# the ring sits at cfg.radius_um from the axis.
# overlapping rectangles encode material priority.
def assembly_ring_geometry(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - ring, heater-family and stack geometry - type ThermalConfig
) -> (
    list[Rect]  # return = rects (um) - stack, slab, rib, heater, shell and cavity rectangles - type list of Rect
):
    R, w, tf, ts = cfg.radius_um, cfg.helper_rib_width_um, cfg.helper_film_thickness_um, cfg.helper_slab_thickness_um
    Rd = cfg.helper_die_radius_um
    # the BEOL metal keep-out extends keepout_um beyond the ring radius.
    rects = _assembly_stack_rects(cfg, keepout_r=R + cfg.keepout_um)
    s_in, s_out = cfg.helper_slab_extents()
    # the slabs extend s_in inside and s_out outside the rib edges at R -/+ w/2.
    rects += [Rect("slab_in", R - w / 2 - s_in, R - w / 2, 0.0, ts, "si_slab", 2),
              Rect("slab_out", R + w / 2, R + w / 2 + s_out, 0.0, ts, "si_slab", 2),
              Rect("rib", R - w / 2, R + w / 2, 0.0, tf, "si_film", 3)]
    # add each heater annulus at heater priority.
    for i, (r0, r1, z0, z1, m) in enumerate(cfg.assembly_heater_rects()):
        rects.append(Rect(f"heater{i}", r0, r1, z0, z1, m, 5))
        if m == "metal" and cfg.tbr_shell_um > 0:
            # a metal heater gets a boundary-resistance shell tbr_shell_um thick on every side.
            d = cfg.tbr_shell_um
            rects.append(Rect(f"tbr{i}", r0 - d, r1 + d, z0 - d, z1 + d, "tbr", 4))
    if cfg.family == "silicide_undercut":
        # the silicide family adds an air cavity under the ring, undercut_depth_um into the substrate below the BOX.
        rects.append(Rect("undercut", 0.0, cfg.helper_undercut_radius_um(), -cfg.box_um - cfg.undercut_depth_um, -cfg.box_um,
                          "air", 6))
    assert all(r.r1 <= Rd for r in rects)
    return rects


# build model B - coaxial driver and aggressor source disks in the plain stack.
# both sources use the CMOS film at r = 0.
# the driver heats the inner disk.
# the aggressor heats both the inner disk and the outer annulus.
# their separate physical sites enter through observer distances.
def assembly_site_geometry(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - stack geometry, CMOS film thickness and source-disk radii - type ThermalConfig
) -> (
    list[Rect]  # return = rects (um) - stack rectangles plus the driver disk and aggressor annulus - type list of Rect
):
    # convert the CMOS film thickness from nm to um.
    tc = cfg.cmos_film_nm * 1e-3
    rects = _assembly_stack_rects(cfg, keepout_r=None)
    rects += [Rect("drv", 0.0, cfg.driver_radius_um, 0.0, tc, "si_cmos", 2),
              Rect("agg", cfg.driver_radius_um, cfg.aggressor_radius_um, 0.0, tc, "si_cmos", 2)]
    return rects


# build stack rectangles across the full die radius.
# keepout_r in um replaces BEOL metal with dielectric inside that radius.
# None disables the keep-out.
def _assembly_stack_rects(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - stack layer thicknesses, die size and keep-out setting - type ThermalConfig
    keepout_r: float | None,  # keepout_r = r_keepout (um) - radius of the metal keep-out, or None to disable it - type float | None
) -> (
    list[Rect]  # return = rects (um) - substrate, BOX, cladding, two BEOL levels, passivation and keep-out rectangles - type list of Rect
):
    Rd = cfg.helper_die_radius_um
    rects = [Rect("sub", 0.0, Rd, cfg.helper_substrate_bottom_um, -cfg.box_um, "si_sub"),
             Rect("box", 0.0, Rd, -cfg.box_um, 0.0, "box"),
             Rect("clad", 0.0, Rd, 0.0, cfg.helper_lower_beol_bottom_um, "clad"),
             Rect("beol_lo", 0.0, Rd, cfg.helper_lower_beol_bottom_um, cfg.helper_beol_boundary_um, "beol_lo"),
             Rect("beol_hi", 0.0, Rd, cfg.helper_beol_boundary_um, cfg.helper_upper_beol_top_um, "beol_hi"),
             Rect("pass", 0.0, Rd, cfg.helper_upper_beol_top_um, cfg.helper_stack_top_um, "pass")]
    # replace the BEOL metal fill by plain dielectric inside keepout_r when a keep-out applies.
    if keepout_r is not None and cfg.keepout_um > 0:
        rects += [Rect("ko_lo", 0.0, keepout_r, cfg.helper_lower_beol_bottom_um, cfg.helper_beol_boundary_um, "beol_lo_ko", 1),
                  Rect("ko_hi", 0.0, keepout_r, cfg.helper_beol_boundary_um, cfg.helper_upper_beol_top_um, "beol_hi_ko", 1)]
    return rects


# return the containing rectangle index for each (r, z) point in um.
# highest priority wins.
# a later rectangle wins a tie.
# points outside every rectangle receive -1.
# axes - N = points.
def helper_classify_points(
    rects: list[Rect],  # rects = rects (um) - material rectangles in priority order of the geometry - type list of Rect
    r: np.ndarray,  # r = r (um) - radial point coordinates - type float ndarray, shape (N,)
    z: np.ndarray,  # z = z (um) - vertical point coordinates from the BOX top - type float ndarray, shape (N,)
) -> (
    np.ndarray  # return = region (1) - index of the winning rectangle, -1 outside all - type int ndarray, shape (N,)
):
    r = np.asarray(r)
    z = np.asarray(z)
    region_indices = np.full(r.shape, -1, int)
    # start below every priority so any containing rectangle wins.
    best_priority = np.full(r.shape, -10 ** 9)
    for i, rect in enumerate(rects):
        # a later rectangle with equal or higher priority replaces the earlier choice.
        matches = rect.helper_contains_points(r, z) & (rect.priority >= best_priority)
        region_indices[matches] = i
        best_priority[matches] = rect.priority
    return region_indices


# meshing
# element-size controls in um for axisymmetric meshes.
# the size field takes the minimum of h_near * scale + growth * distance from centre and each box's h * scale.
# h_max caps the result.
# growth and h_max do not scale with the convergence level.
@dataclass
class MeshSpec:
    h_core: float = 0.050               # around the rib
    h_film: float = 0.040               # in the film structures (slab, heater)
    h_shell: float = 0.020              # around the metal-heater boundary shell
    h_near: float = 0.25                # at ``centre``
    growth: float = 0.20                # size increase per um of distance from ``centre`` (not scaled)
    h_max: float = 150.0                # largest element (not scaled)
    scale: float = 1.0
    centre: tuple = (7.5, 0.08)         # (r, z) of the finest region, um
    boxes: list = field(default_factory=list)       # [(r0, r1, z0, z1, h)]


# Mesh controls for model "ring" or "site" - size boxes around the rib, the film structures, the heater (and its shell) and the site disks, plus a band through the thin layers.
def assembly_mesh_spec(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - ring, film, stack and site geometry - type ThermalConfig
    rects: list[Rect],  # rects = rects (um) - material rectangles of the same model - type list of Rect
    scale: float,  # scale = scale (1) - mesh-convergence level multiplying the element sizes - type float scalar
    model: str,  # model = model (1) - "ring" for model A, any other value for the site model B - type str
) -> (
    MeshSpec  # return = spec (um) - element-size controls and refinement boxes - type MeshSpec
):
    spec = MeshSpec(scale=scale)
    tf = cfg.helper_film_thickness_um
    # the ring model refines the rib, the film structures, the heater shell, the metal heater and the cavity edge.
    if model == "ring":
        R, w = cfg.radius_um, cfg.helper_rib_width_um
        # centre the finest region on the rib at mid film height.
        spec.centre = (R, tf / 2)
        # refine the rib with h_core in a box 0.25 um wider on each side and 0.15 um taller above and below.
        spec.boxes.append((R - w / 2 - 0.25, R + w / 2 + 0.25, -0.15, tf + 0.15, spec.h_core))
        film_r = [rect for rect in rects if rect.material in ("si_slab", "si_film", "si_heater")]
        r0 = min(rect.r0 for rect in film_r)
        r1 = max(rect.r1 for rect in film_r)
        # cap the film size at the slab thickness / 1.5, so at least 1.5 elements span the slab.
        h_film = min(spec.h_film, cfg.helper_slab_thickness_um / 1.5)
        spec.boxes.append((r0 - 0.2, r1 + 0.2, -0.1, tf + 0.1, h_film))
        # add a refinement box for each shell, metal heater and cavity rectangle.
        for rect in rects:
            if rect.material == "tbr":
                # refine 0.05 um around the boundary-resistance shell with h_shell.
                spec.boxes.append((rect.r0 - 0.05, rect.r1 + 0.05, rect.z0 - 0.05, rect.z1 + 0.05, spec.h_shell))
            if rect.material == "metal":
                # refine the metal heater with at most twice h_shell and at most its own thickness.
                spec.boxes.append((rect.r0, rect.r1, rect.z0, rect.z1, min(spec.h_shell * 2, rect.z1 - rect.z0)))
            if rect.material == "air":
                # refine the outer cavity wall with 0.25 um elements.
                spec.boxes.append((rect.r1 - 1.0, rect.r1 + 1.0, rect.z0 - 1.0, rect.z1 + 0.5, 0.25))
    else:
        # the site model centres the finest region on the CMOS disks at the axis.
        tc = cfg.cmos_film_nm * 1e-3
        spec.centre = (0.0, tc / 2)
        spec.boxes.append((0.0, cfg.aggressor_radius_um + 0.5, -0.1, tc + 0.1, min(spec.h_film, tc / 1.5) * 1.5))
    # thin-layer band (BOX, cladding, BEOL) out to the last cross-term distance - keep elements near-isotropic
    r_band = min(cfg.helper_die_radius_um, max(CROSS_R_UM) + 100.0)
    spec.boxes.append((0.0, r_band, -cfg.box_um - 0.3, cfg.helper_stack_top_um, 2.0))
    return spec


# mesh the rectangle union with conforming gmsh triangles.
# return p with shape (2, N) for node coordinates (r, z) in um, t with shape (3, E) for counter-clockwise node indices, and region with shape (E,) for rectangle indices.
# classify assigns material by centroid.
# axes - N = mesh nodes, E = triangles.
def assembly_axisym_mesh(
    rects: list[Rect],  # rects = rects (um) - material rectangles to mesh - type list of Rect
    spec: MeshSpec,  # spec = spec (um) - element-size controls and refinement boxes - type MeshSpec
    verbose: bool = False,  # verbose = verbose (1) - print gmsh messages and allow its default threading - type bool
) -> tuple[
    np.ndarray,  # return[0] = p (um) - node coordinates (r, z) - type float ndarray, shape (2, N)
    np.ndarray,  # return[1] = t (1) - counter-clockwise node indices of each triangle - type int64 ndarray, shape (3, E)
    np.ndarray,  # return[2] = region (1) - rectangle index of each triangle - type int ndarray, shape (E,)
]:
    import gmsh

    # run gmsh on one thread unless verbose output is requested.
    gmsh.initialize(["-nt", "1"] if not verbose else [])
    # gmsh is finalized below even when meshing fails.
    try:
        # print gmsh messages only in verbose mode.
        gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
        gmsh.model.add("axisym")
        occ = gmsh.model.occ
        # add each rectangle by its corner, width and height, then fragment them into conforming faces.
        tags = [occ.addRectangle(rect.r0, rect.z0, 0.0, rect.r1 - rect.r0, rect.z1 - rect.z0) for rect in rects]
        occ.fragment([(2, tags[0])], [(2, t) for t in tags[1:]])
        occ.removeAllDuplicates()
        occ.synchronize()
        # the background size grows from h_near*scale at the centre by growth per um of distance.
        scale = spec.scale
        mesh_fields = gmsh.model.mesh.field
        field_ids = []
        rc0, zc0 = spec.centre
        # MathEval field - h_near*scale + growth * distance from the centre (r, z).
        field_id = mesh_fields.add("MathEval")
        mesh_fields.setString(field_id, "F",
                              f"{spec.h_near * scale} + {spec.growth} * Sqrt((x-{rc0})^2 + (y-{zc0})^2)")
        field_ids.append(field_id)
        for (r0, r1, z0, z1, h) in spec.boxes:
            # each box sets h*scale inside and leaves the size unconstrained (1e9) outside.
            field_id = mesh_fields.add("Box")
            mesh_fields.setNumber(field_id, "VIn", h * scale)
            mesh_fields.setNumber(field_id, "VOut", 1e9)
            # gmsh x and y carry the mesh r and z coordinates.
            mesh_fields.setNumber(field_id, "XMin", r0)
            mesh_fields.setNumber(field_id, "XMax", r1)
            mesh_fields.setNumber(field_id, "YMin", z0)
            mesh_fields.setNumber(field_id, "YMax", z1)
            # the box edge transition spans ten box elements, at least 0.3 um.
            mesh_fields.setNumber(field_id, "Thickness", max(10 * h * scale, 0.3))
            field_ids.append(field_id)
        # the element size is the minimum over all fields.
        minimum_field_id = mesh_fields.add("Min")
        mesh_fields.setNumbers(minimum_field_id, "FieldsList", field_ids)
        mesh_fields.setAsBackgroundMesh(minimum_field_id)
        # sizes come only from the background field, capped at h_max.
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMax", spec.h_max)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 1e-4)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        # generate the 2-D mesh and read its nodes and elements.
        gmsh.model.mesh.generate(2)
        node_tags, coords, _ = gmsh.model.mesh.getNodes()
        element_types, _, element_nodes = gmsh.model.mesh.getElements(2)
    finally:
        # release the gmsh session whether or not meshing succeeded.
        gmsh.finalize()
    triangle_tags = None
    for element_type, node_tags_for_type in zip(element_types, element_nodes):
        # keep the 3-node triangles, gmsh element type 2.
        if element_type == 2:
            triangle_tags = np.asarray(node_tags_for_type, np.int64).reshape(-1, 3)
    # the FEM needs triangles.
    if triangle_tags is None:
        raise RuntimeError("gmsh produced no triangles")
    # gmsh tags need not be consecutive.
    # map used tags to compact node indices and coordinate rows.
    node_index_by_tag = np.full(int(node_tags.max()) + 1, -1, np.int64)
    used_node_tags = np.unique(triangle_tags)
    node_index_by_tag[used_node_tags] = np.arange(used_node_tags.size)
    coordinates_um = np.asarray(coords).reshape(-1, 3)
    coordinate_row_by_tag = np.full(int(node_tags.max()) + 1, -1, np.int64)
    coordinate_row_by_tag[np.asarray(node_tags, np.int64)] = np.arange(node_tags.size)
    # keep (r, z) of the used nodes and renumber the triangles to them.
    p = coordinates_um[coordinate_row_by_tag[used_node_tags], :2].T.copy()
    t = node_index_by_tag[triangle_tags].T.copy()
    # negative signed area means clockwise order - swap two nodes to make the triangle counter-clockwise.
    a = p[:, t[1]] - p[:, t[0]]
    b = p[:, t[2]] - p[:, t[0]]
    clockwise = (a[0] * b[1] - a[1] * b[0]) < 0
    t[1, clockwise], t[2, clockwise] = t[2, clockwise].copy(), t[1, clockwise].copy()
    # assign each triangle the material rectangle that contains its centroid.
    centroids_um = p[:, t].mean(axis=1)
    region = helper_classify_points(rects, centroids_um[0], centroids_um[1])
    # every triangle must lie inside some rectangle.
    if np.any(region < 0):
        raise RuntimeError("unclassified elements")
    return (
        p,
        t,
        region,
    )
