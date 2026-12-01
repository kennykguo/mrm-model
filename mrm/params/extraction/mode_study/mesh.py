# Discretize a waveguide and its surrounding materials for the field solve.
from __future__ import annotations

import dataclasses
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Sequence

from mrm.params.extraction.mode_study.geometry import XSec, assembly_si_polygon


# computational window, um — x in [x_min, x_max], y in [y_min, y_max], with an optional lateral PML.
@dataclass
class Domain:
    x_min: float = -2.0
    x_max: float = 2.0
    y_min: float = -1.5
    y_max: float = 1.5
    pml_left_um: float = 0.0           # PML thickness inside the window at the x_min side
    pml_right_um: float = 0.0          # PML thickness inside the window at the x_max side
    pml_strength: float = 2.0          # a in the stretch s(x) = 1 - j a u^2, u = depth into the PML / its thickness

    # copy every window field into a plain dict for the artefact records.
    def packing_artefact_record(
        self: Domain,  # self = window (um) - window limits, PML thicknesses and PML strength - type Domain
    ) -> (
        dict  # return = record (mixed units) - field values keyed by field name - type dict
    ):
        return dataclasses.asdict(self)


# mesh controls, um.
# `scale` multiplies every element size (it is the mesh-convergence parameter).
@dataclass
class MeshSpec:
    h_core: float = 0.010              # element size in the core
    h_slab: float = 0.020              # element size in the slab
    h_max: float = 0.20                # largest element size
    core_dist: float = 0.40            # distance from the core over which the size grows to h_max
    slab_dist: float = 0.15            # the same for the slab
    scale: float = 1.0

    # copy every mesh field into a plain dict for the artefact records, with the effective core size.
    def packing_artefact_record(
        self: MeshSpec,  # self = mesh spec (um) - element sizes, grading distances and scale - type MeshSpec
    ) -> (
        dict  # return = record (mixed units) - field values keyed by field name plus h_core_eff_nm in nm - type dict
    ):
        record = dataclasses.asdict(self)
        # effective core element size h_core * scale, converted from um to nm.
        record["h_core_eff_nm"] = self.h_core * self.scale * 1e3
        return record


# graded triangle mesh (skfem.Mesh) with the subdomains core* (one per guide), slab, box, clad and (if any) air.
# guides — [(x_centre_um, width_nm), ...].
# the default is one guide at x = 0 with the width of `xs`.
# with two guides
# and slab_in_gap=False, the slab between the guides is removed (a fully etched gap).
def assembly_mesh(
    xs: XSec,  # xs = cross-section (mixed units) - widths and thicknesses in nm, BOX in um, below-BOX medium - type XSec
    dom: Domain,  # dom = window (um) - computational window limits - type Domain
    ms: MeshSpec,  # ms = mesh spec (um) - element sizes, grading distances and scale - type MeshSpec
    *,
    guides: Sequence[tuple[float, float]] | None = None,  # guides = guides (um, nm) - (x centre in um, width in nm) of each guide, or None for one guide at x = 0 with the xs width - type Sequence[tuple[float, float]] | None
    slab_in_gap: bool = True,  # slab_in_gap = slab flag (1) - False removes the slab between two guides - type bool
) -> (
    Any  # return = mesh (um) - scikit-fem triangle mesh with the named subdomains - type skfem Mesh
):
    import shapely
    from femwell.mesh import mesh_from_OrderedDict
    from skfem.io.meshio import from_meshio
    # without guides, use one guide at x = 0 with the cross-section width.
    if guides is None:
        guides = [(0.0, xs.width_nm)]
    scale = ms.scale
    polys: "OrderedDict[str, Any]" = OrderedDict()
    sizes: dict[str, dict] = {}
    # add the Si polygon and the core mesh size of each guide.
    for i, (xc, wn) in enumerate(guides):
        # a single guide is named core, several guides core0, core1 and so on.
        name = "core" if len(guides) == 1 else f"core{i}"
        polys[name] = assembly_si_polygon(xs, xc, wn)
        # core element size and largest size, both multiplied by the mesh scale.
        sizes[name] = {"resolution": ms.h_core * scale, "distance": ms.core_dist, "SizeMax": ms.h_max * scale}
    # film and slab thicknesses converted from nm to um.
    film_um, slab_um = xs.film_nm * 1e-3, xs.slab_nm * 1e-3
    # a rib adds the slab across the window.
    if slab_um > 0:
        slab = shapely.box(dom.x_min, 0.0, dom.x_max, slab_um)
        # two guides with a fully etched gap remove the slab between them.
        if len(guides) == 2 and not slab_in_gap:
            (x1, w1), (x2, w2) = sorted(guides)
            # w * 5e-4 = half the width in um (w in nm) - cut the slab between the two guide edges
            slab = slab.difference(shapely.box(x1 + w1 * 5e-4, 0.0, x2 - w2 * 5e-4, slab_um))
        polys["slab"] = slab
        # slab element size and largest size, both multiplied by the mesh scale.
        sizes["slab"] = {"resolution": ms.h_slab * scale, "distance": ms.slab_dist,
                         "SizeMax": ms.h_max * scale}
    # with air below the BOX, the BOX stops at its thickness, otherwise it fills to the window bottom.
    y_box_bottom = max(dom.y_min, -xs.box_um) if xs.below_box == "air" else dom.y_min
    polys["box"] = shapely.box(dom.x_min, y_box_bottom, dom.x_max, 0.0)
    # air fills the window below a BOX that ends inside it.
    if xs.below_box == "air" and dom.y_min < -xs.box_um:
        polys["air"] = shapely.box(dom.x_min, dom.y_min, dom.x_max, -xs.box_um)
    # the cladding fills the window above the BOX top.
    polys["clad"] = shapely.box(dom.x_min, 0.0, dom.x_max, dom.y_max)
    # mesh the polygons with the default largest size h_max * scale.
    m = mesh_from_OrderedDict(polys, sizes, default_resolution_max=ms.h_max * scale)
    return from_meshio(m)


# material key of a mesh subdomain — every core and the slab are 'si'.
# other regions are their own material.
def helper_region_material(
    name: str,  # name = region (1) - mesh subdomain name - type str
) -> (
    str  # return = material (1) - material key of the region - type str
):
    # every core and the slab are Si.
    if name.startswith("core") or name == "slab":
        return "si"
    # the box, clad and air regions name their own material.
    return name
