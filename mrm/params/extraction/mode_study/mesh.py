# Discretize a waveguide and its surrounding materials for the field solve.
from __future__ import annotations

import dataclasses
import warnings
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

    def packing_artefact_record(
        self: Domain,
    ) -> dict:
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

    def packing_artefact_record(
        self: MeshSpec,
    ) -> dict:
        record = dataclasses.asdict(self)
        record["h_core_eff_nm"] = self.h_core * self.scale * 1e3
        return record


# graded triangle mesh (skfem.Mesh) with the subdomains core* (one per guide), slab, box, clad and (if any) air.
# guides — [(x_centre_um, width_nm), ...].
# the default is one guide at x = 0 with the width of `xs`.
# with two guides
# and slab_in_gap=False, the slab between the guides is removed (a fully etched gap).
def assembly_mesh(
    xs: XSec,
    dom: Domain,
    ms: MeshSpec,
    *,
    guides: Sequence[tuple[float, float]] | None = None,
    slab_in_gap: bool = True,
):
    import shapely
    from femwell.mesh import mesh_from_OrderedDict
    from skfem.io.meshio import from_meshio
    if guides is None:
        guides = [(0.0, xs.width_nm)]
    scale = ms.scale
    polys: "OrderedDict[str, Any]" = OrderedDict()
    sizes: dict[str, dict] = {}
    for i, (xc, wn) in enumerate(guides):
        name = "core" if len(guides) == 1 else f"core{i}"
        polys[name] = assembly_si_polygon(xs, xc, wn)
        sizes[name] = {"resolution": ms.h_core * scale, "distance": ms.core_dist, "SizeMax": ms.h_max * scale}
    film_um, slab_um = xs.film_nm * 1e-3, xs.slab_nm * 1e-3
    if slab_um > 0:
        slab = shapely.box(dom.x_min, 0.0, dom.x_max, slab_um)
        if len(guides) == 2 and not slab_in_gap:
            (x1, w1), (x2, w2) = sorted(guides)
            # w * 5e-4 = half the width in um (w in nm) - cut the slab between the two guide edges
            slab = slab.difference(shapely.box(x1 + w1 * 5e-4, 0.0, x2 - w2 * 5e-4, slab_um))
        polys["slab"] = slab
        sizes["slab"] = {"resolution": ms.h_slab * scale, "distance": ms.slab_dist,
                         "SizeMax": ms.h_max * scale}
    y_box_bottom = max(dom.y_min, -xs.box_um) if xs.below_box == "air" else dom.y_min
    polys["box"] = shapely.box(dom.x_min, y_box_bottom, dom.x_max, 0.0)
    if xs.below_box == "air" and dom.y_min < -xs.box_um:
        polys["air"] = shapely.box(dom.x_min, dom.y_min, dom.x_max, -xs.box_um)
    polys["clad"] = shapely.box(dom.x_min, 0.0, dom.x_max, dom.y_max)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = mesh_from_OrderedDict(polys, sizes, default_resolution_max=ms.h_max * scale)
    return from_meshio(m)


# material key of a mesh subdomain — every core and the slab are 'si'.
# other regions are their own material.
def helper_region_material(
    name: str,
) -> str:
    if name.startswith("core") or name == "slab":
        return "si"
    return name
