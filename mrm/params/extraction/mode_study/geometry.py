# Define the candidate waveguide cross-sections and their material indices.
from __future__ import annotations

import dataclasses
import math
import os
import sys
from importlib.util import find_spec
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[4]     # repository root
DATA_DIR = ROOT / "mrm" / "data" / "extracted"  # where the committed artefacts live
LAM0_UM = 1.31                  # design wavelength, um
T_REF_C = 25.0                  # reference temperature of the extractions, C
FSR_DESIGN_HZ = 1.8e12          # G25 design FSR, Hz (printed in LM-P, section 2)
R_PDK_UM = 7.5                  # GF PDK MRM radius, um (printed, source GF-ECIO) - also the "15 um diameter"
# Meep can live in its own environment. MRM_MEEP_PYTHON selects that interpreter for the offline studies.
MEEP_PYTHON = os.environ.get("MRM_MEEP_PYTHON") or (
    sys.executable if find_spec("meep") else str(Path.home() / "photonics-simulations/.meep/bin/python")
)

# cross-sections


# one waveguide cross-section hypothesis.
# width_nm — the rib or strip width at mid-height of the etched sidewall (so the area does not depend on the sidewall angle).
# film_nm — the Si film thickness.
# slab_nm — the slab that stays after the partial etch (0 = strip).
# sidewall_deg — the sidewall angle from the substrate plane (90 = vertical).
# Claddings — the BOX (`box_kind`) below, `top_kind` above and beside the rib.
# `box_um` and `below_box` can describe a thin BOX on air (substrate removed, as in de Cea 2019).
# lam0_um — the design wavelength, um.
# provenance — "printed" or "assumed" (with its source) per field.
# saved in the sidecars.
# ranges_nm — the assumed (min, max) of each ranged field, nm.
# they are saved in the artefacts, and the Jacobians and `realize` propagate them (see `packing_unranged_assumptions` for the fields without a range).
@dataclass(frozen=True)
class XSec:

    name: str
    width_nm: float
    film_nm: float
    slab_nm: float
    sidewall_deg: float = 90.0
    box_um: float = 2.0
    top_kind: str = "beol"
    box_kind: str = "thermal"
    below_box: str = "sio2"            # "sio2" - BOX continues to the domain edge - "air" - substrate removed
    lam0_um: float = LAM0_UM
    provenance: Mapping[str, Any] = field(default_factory=dict)
    ranges_nm: Mapping[str, Sequence[float]] = field(default_factory=dict)

    # true for a rib (a slab stays beside the core), False for a strip.
    @property
    def validation_is_rib(
        self: XSec,
    ) -> bool:
        return self.slab_nm > 0.0

    # a copy with some fields changed (for sweeps and Jacobians).
    def assembly_modified_section(
        self: XSec,
        **kw,
    ) -> "XSec":
        return dataclasses.replace(self, **kw)

    # the cross-section as the `xsec` record of the artefacts.
    def packing_artefact_record(
        self: XSec,
    ) -> dict:
        return {"name": self.name, "width_nm": self.width_nm, "film_nm": self.film_nm, "slab_nm": self.slab_nm,
                "sidewall_deg": self.sidewall_deg, "clad": {"top": f"SiO2 ({self.top_kind})",
                                                           "box": f"SiO2 ({self.box_kind}), {self.box_um} um",
                                                           "below_box": self.below_box},
                "width_definition": "mid-height of the etched sidewall", "lam0_nm": self.lam0_um * 1e3,
                "provenance": dict(self.provenance), "ranges_nm": {k: list(v) for k, v in self.ranges_nm.items()}}


# Provenance note of the rib geometry.
# it is saved in the sidecars, so its text is part of the data.
_GEOM_NOTE = ("GF 45SPCLO photonics SOI 160 nm and BOX 2 um are printed (GF-IMAPS); the partial-etch "
              "(slab) depth, the rib width of Lightmatter's MRM and the sidewall angle are NOT public. Width 400 nm: "
              "Lightmatter SMTAI render (400 x 200 nm, printed for an unspecified product) and the BU 45CLO rib ring "
              "(w = 410 nm, R = 8 um, printed, Al Qubaisi et al. CLEO 2021). Slab: assumed, 60 nm on 160 and 80 nm on "
              "200 (slab/film 0.375-0.4, typical foundry ribs such as 220/90 and 220/70 nm), swept for the Jacobian and in slab_sweep.")

XSECS: dict[str, XSec] = {
    "rib160": XSec(
        "rib160", width_nm=400.0, film_nm=160.0, slab_nm=60.0,
        provenance={"film_nm": "printed (GF-IMAPS)", "width_nm": "assumed (SMTAI render 400; BU 45CLO 410)",
                    "slab_nm": "assumed", "sidewall_deg": "assumed", "box_um": "printed (GF-IMAPS)",
                    "note": _GEOM_NOTE},
        ranges_nm={"width_nm": (360.0, 450.0), "film_nm": (150.0, 170.0), "slab_nm": (40.0, 100.0)}),
    "rib200": XSec(
        "rib200", width_nm=400.0, film_nm=200.0, slab_nm=80.0,
        provenance={"film_nm": "printed (SMTAI render, conflicts with GF 160 nm; a film hypothesis)",
                    "width_nm": "printed (SMTAI render)", "slab_nm": "assumed", "sidewall_deg": "assumed",
                    "box_um": "printed (GF-IMAPS)", "note": _GEOM_NOTE},
        ranges_nm={"width_nm": (360.0, 450.0), "film_nm": (190.0, 210.0), "slab_nm": (50.0, 120.0)}),
    "strip400x200": XSec(
        "strip400x200", width_nm=400.0, film_nm=200.0, slab_nm=0.0,
        provenance={"film_nm": "printed (SMTAI render; textbook REF.waveguideLmNm)", "width_nm": "printed",
                    "note": "the textbook's reference strip (06 audit, 05 smoke tests); oxide-clad, vertical walls"},
        ranges_nm={"width_nm": (380.0, 420.0), "film_nm": (190.0, 210.0)}),
    # VAL-7 replication (group index, confinement and self-heating of a published ring) - de Cea, Atabaki, Ram, Opt.
    # Express 27, 24274 (2019), Table 1 and section 3 (printed) - zero-change 45 nm SOI CMOS ring, outer radius 10 um, 1.7 um wide, "roughly 100 nm thick", lambda0 1545.2 nm.
    # BOX ~145 nm on a locally removed substrate and an oxide top are ASSUMED from the platform (Orcutt 2012).
    "decea2019": XSec(
        "decea2019", width_nm=1700.0, film_nm=100.0, slab_nm=0.0, box_um=0.145, below_box="air",
        top_kind="beol", lam0_um=1.5452,
        provenance={"width_nm": "printed (de Cea 2019 section 3)", "film_nm": "printed as 'roughly 100 nm'",
                    "box_um": "assumed (zero-change 45 nm SOI BOX ~145 nm, substrate removed below the ring)",
                    "note": "outer radius 10 um printed; centreline radius 9.15 um"},
        ranges_nm={"film_nm": (80.0, 120.0), "width_nm": (1600.0, 1800.0)}),
}


# materials


# refractive index of each region at (lambda in um, T in K), from `mrm.materials` (the only allowed source).
# Regions — si (core and slab), box, clad (top cladding), air.
# `dn` adds a perturbation to some regions (used for the index weights dn_eff/dn_i).
def physics_material_indices(
    xs: XSec,
    lam_um: float,
    t_k: float,
    *,
    si_level: str = "frey",
    dn: Mapping[str, float] | None = None,
) -> dict[str, float]:
    from mrm import materials
    lam_m = lam_um * 1e-6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", materials.MaterialRangeWarning)
        from mrm.material_properties.silicon import physics_li_silicon_index
        index_for_study = {"frey": materials.physics_silicon_index, "li": physics_li_silicon_index}[si_level]
        index_by_material = {"si": float(index_for_study(lam_m, t_k)),
             "box": float(materials.physics_oxide_index(lam_m, t_k, kind=xs.box_kind)),
             "clad": float(materials.physics_oxide_index(lam_m, t_k, kind=xs.top_kind)),
             "air": 1.0}
    if dn:
        for k, v in dn.items():
            index_by_material[k] = index_by_material[k] + v
    return index_by_material


# material group index n_g,i = n - lambda dn/dlambda of each region (same models as `physics_material_indices`).
def physics_material_group_indices(
    xs: XSec,
    lam_um: float,
    t_k: float,
    *,
    si_level: str = "frey",
) -> dict[str, float]:
    from mrm import materials
    lam_m = lam_um * 1e-6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", materials.MaterialRangeWarning)
        from mrm.material_properties.comparisons import physics_li_silicon_group_index
        index_for_study = {"frey": materials.physics_silicon_group_index, "li": physics_li_silicon_group_index}[si_level]
        return {"si": float(index_for_study(lam_m, t_k)),
                "box": float(materials.physics_oxide_group_index(lam_m, t_k, kind=xs.box_kind)),
                "clad": float(materials.physics_oxide_group_index(lam_m, t_k, kind=xs.top_kind)), "air": 1.0}


# thermo-optic coefficient dn_i/dT of each region, 1/K (from mrm.materials).
def physics_material_thermo_optic_slopes(
    xs: XSec,
    lam_um: float,
    t_k: float,
) -> dict[str, float]:
    from mrm import materials
    lam_m = lam_um * 1e-6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", materials.MaterialRangeWarning)
        return {"si": float(materials.physics_silicon_thermo_optic_slope(lam_m, t_k)),
                "box": float(materials.physics_oxide_thermo_optic_slope(t_k, xs.box_kind)),
                "clad": float(materials.physics_oxide_thermo_optic_slope(t_k, xs.top_kind)), "air": 0.0}


# geometry and mesh


# the Si polygon (shapely) of a rib or strip centred at x0_um, with the film bottom at y = 0.
# units — um.
# the width is taken at mid-height of the sidewall, so a sloped wall widens the bottom and narrows the top by the same amount.
def assembly_si_polygon(
    xs: XSec,
    x0_um: float = 0.0,
    width_nm: float | None = None,
):
    import shapely
    width_um = (xs.width_nm if width_nm is None else width_nm) * 1e-3
    film_um, slab_um = xs.film_nm * 1e-3, xs.slab_nm * 1e-3
    etch_um = film_um - slab_um
    # horizontal run of one sloped sidewall over the etch depth (0 for a vertical wall)
    run_um = 0.0 if xs.sidewall_deg >= 89.999 else etch_um / math.tan(math.radians(xs.sidewall_deg))
    w_bot_um, w_top_um = width_um + run_um, width_um - run_um      # at the slab top and at the film top
    if w_top_um <= 0:
        raise ValueError(f"{xs.name}: sidewall too shallow for the width")
    if slab_um > 0:
        pts = [(x0_um - w_bot_um / 2, 0.0), (x0_um + w_bot_um / 2, 0.0), (x0_um + w_bot_um / 2, slab_um),
               (x0_um + w_top_um / 2, film_um), (x0_um - w_top_um / 2, film_um), (x0_um - w_bot_um / 2, slab_um)]
    else:
        pts = [(x0_um - w_bot_um / 2, 0.0), (x0_um + w_bot_um / 2, 0.0), (x0_um + w_top_um / 2, film_um),
               (x0_um - w_top_um / 2, film_um)]
    return shapely.Polygon(pts)
