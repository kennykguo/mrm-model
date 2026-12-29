# Geometry, material properties, units and file locations shared by the offline studies.
from __future__ import annotations

import dataclasses
import pathlib
import time
from typing import Any
from dataclasses import dataclass
from dataclasses import field
import numpy as np
from mrm import materials


SCHEMA = "thermal_rom/1"                # format of the ROM artefacts (docs/reference/ARCHITECTURE.md, '5.3 Heat response')
SCHEMA_VAL8 = "thermal_val8/1"          # format of thermal_val8_imec.json (the VAL-8 replication)
SOURCES = ("heater", "waveguide_absorption", "junction", "driver", "aggressor")      # heat sources, in artefact order
OBSERVERS = ("ring_mode_weighted", "heater_resistor", "monitor_pd", "temp_sensor")   # observers, in artefact order
FAMILIES = ("inring_noundercut", "silicide_undercut", "metal_above")                 # heater-family hypotheses
FILMS = (160, 200)                      # Si film hypotheses, nm
RING_SOURCES = ("heater", "waveguide_absorption", "junction")   # sources on the ring (model A)
SITE_SOURCES = ("driver", "aggressor")                          # sources at their own sites (model B)
# centre-to-centre distances of the cross-term table (cross_r_um), um
CROSS_R_UM = (20.0, 25.0, 30.0, 35.0, 40.0, 50.0, 60.0, 70.0, 80.0, 100.0, 120.0, 150.0, 200.0, 250.0, 300.0, 400.0,
              500.0, 700.0, 1000.0, 1500.0, 2000.0)
OUT_DIR = pathlib.Path(__file__).resolve().parents[3] / "data" / "extracted"     # committed artefacts
REPO = pathlib.Path(__file__).resolve().parents[4]                               # repository root
# cavity air is outside mrm.materials - assumed handbook values at 300 K.
# it carries < 1 % of the heat.
AIR_K_W_PER_M_K = 0.026                 # W/(m K)
AIR_RHO_C_J_PER_M3_K = 1.2e3            # J/(m^3 K)

_LOG_T0 = time.time()
PERMC = "MMD_AT_PLUS_A"     # symmetric fill-reducing ordering for SuperLU (the pencils are symmetric)


# Print a progress line with the seconds since the module was imported.
def io_log_progress(
    msg: str,  # msg = message (1) - progress text to print after the elapsed time - type str
) -> (
    None  # return = None - print one flushed progress line to standard output - type None
):
    # prefix the message with the seconds elapsed since this module was imported.
    print(f"[thermal_fem {time.time() - _LOG_T0:7.1f}s] {msg}", flush=True)


# distance of a tabulated cross distance from the ring pitch, the sort key that picks the nearest neighbour.
def helper_distance_from_pitch(
    pitch_um: float,  # pitch_um = pitch (um) - ring pitch that the cross distance is compared with - type float scalar
    distance_um: float,  # distance_um = d (um) - tabulated centre-to-centre cross distance - type float scalar
) -> (
    float  # return = |d - pitch| (um) - absolute difference between the cross distance and the pitch - type float scalar
):
    # |d - pitch| ranks the cross distances by how close they are to the pitch.
    return abs(distance_um - pitch_um)


# default (x, y) offset of each site from its ring centre, um, as a new dict for every configuration.
def _assembly_default_site_offsets(
) -> (
    dict  # return = offsets (um) - (x, y) offset of each site from its ring centre, keyed by site name - type dict of 2-item lists
):
    # build a new dict on each call so that no two configurations share their offsets.
    return {"monitor_pd": [0.0, 25.0], "temp_sensor": [40.0, 0.0],
            "driver": [0.0, -30.0], "aggressor": [60.0, 0.0]}


# configuration
# geometry, material temperature and boundary assumptions for the thermal model.
# lengths are in um unless a field names another unit.
# z = 0 is the BOX top and the Si film bottom.
# ASSUMPTIONS records which dimensions are printed.
# the heater family is a hypothesis because the LIGHTMATTER_2026 heater type is not published.
# from bottom to top, the stack is Si substrate, BOX, patterned Si film, pre-metal oxide, two effective BEOL levels and passivation.
# the two BEOL levels represent nine metal levels with anisotropic Cu fill.
# the cylindrical die has the area of the square die.
# its edge and top are adiabatic.
# the bottom either fixes the temperature rise to zero or conducts heat to the sink through h_bottom_w_per_m2_k.
# the default 775 um substrate represents an un-thinned wafer.
# the 5 mm die side is the printed 45SPCLO MPW block size, assumed for LIGHTMATTER_2025/LIGHTMATTER_2026.
# the 7.5 um ring radius agrees with Lightmatter's approximate 15 um diameter and the GF PDK ring.
# film thickness hypotheses are 160 nm (45SPCLO) and 200 nm (SMTAI render).
# all other assumptions and sweeps remain explicit in the fields and sidecar.
@dataclass
class ThermalConfig:
    family: str = "inring_noundercut"   # heater family, one of FAMILIES
    film_nm: float = 160.0              # Si film thickness, nm
    t_k: float = 300.0                  # temperature of the material values, K
    lam_m: float = 1.31e-6              # wavelength of the mode weight, m
    # ring cross-section
    radius_um: float = 7.5              # ring radius at the rib centre
    width_nm: float = 400.0             # rib width, nm
    slab_nm: float = 60.0               # slab thickness, nm
    slab_out_um: float = 2.0            # slab extent outside the rib (outer contact region)
    slab_in_um: float = 2.0             # slab extent inside the rib (extended to the heater for in-ring families)
    contact_offset_um: float = 1.0      # lateral current path in the slab on each side (junction heat)
    # stack
    box_um: float = 2.0                 # BOX thickness
    sub_um: float = 775.0               # substrate thickness
    die_side_mm: float = 5.0            # side of the square die (modelled as a cylinder of the same area)
    bottom_bc: str = "robin"            # robin | dirichlet
    h_bottom_w_per_m2_k: float = 2e4    # contact conductance under the substrate (robin only), W/(m^2 K)
    clad_um: float = 1.5                # BOX top to the first BEOL level
    beol_lo_um: float = 2.5             # lower BEOL level (thin Cu, low-k)
    beol_hi_um: float = 5.0             # upper BEOL level (thick Cu, TEOS)
    pass_um: float = 1.0                # passivation
    fill_lo: float = 0.15               # in-plane metal area fraction, lower (thin Cu, low-k) BEOL
    fill_hi: float = 0.30               # upper (thick Cu, TEOS) BEOL
    via_ratio: float = 0.10             # vertical via area fraction / in-plane fill
    keepout_um: float = 5.0             # BEOL metal keep-out radius beyond the ring radius
    # in-ring doped-Si heater
    heater_gap_um: float = 2.0          # rib edge to heater edge
    heater_width_um: float = 1.0        # radial width of the heater annulus
    heater_doping_factor: float = 0.8   # k of 1e19-1e20 cm^-3 Si relative to undoped film (mrm.materials note)
    # silicide + undercut
    sil_gap_um: float = 1.5             # rib edge to silicide resistor edge (inside and outside)
    sil_width_um: float = 1.0           # radial width of each silicide resistor annulus
    undercut_margin_um: float = 4.0     # cavity radius = outer silicide edge + margin
    undercut_depth_um: float = 15.0     # cavity depth into the substrate
    air_k_w_per_m_k: float = AIR_K_W_PER_M_K   # k of the air in the undercut cavity, W/(m K)
    # metal above
    metal_gap_um: float = 0.8           # Si top to heater bottom
    metal_width_um: float = 1.0         # radial width of the metal heater annulus
    metal_thick_um: float = 0.1         # metal heater thickness
    metal: str = "tin_film"             # metal key of mrm.materials
    tbr_shell_um: float = 0.02          # shell that carries the metal/dielectric boundary resistance (0 = none)
    # sites
    driver_radius_um: float = 5.0       # driver heat-source disk
    aggressor_radius_um: float = 10.0   # aggressor heat-source disk
    cmos_film_nm: float = 88.0          # CMOS SOI film of the driver and aggressor disks, nm
    pd_radius_um: float = 3.0           # monitor-PD observer disk
    sensor_radius_um: float = 2.0       # temperature-sensor observer disk
    # (x, y) offset of each site from its ring centre, um
    site_offsets_um: dict = field(default_factory=_assembly_default_site_offsets)
    pitch_um: float = 50.0              # ring pitch (summary numbers and the 3-D bank)
    # numerics
    mode_weight: str = "femwell"       # femwell | uniform_core
    mode_bent: bool = True             # femwell mode solved bent at radius_um (False - straight)

    # derived
    # Si film thickness, um.
    @property
    def helper_film_thickness_um(
        self: ThermalConfig,  # self = cfg (mixed units) - thermal geometry, material and boundary assumptions - type ThermalConfig
    ) -> (
        float  # return = t_film (um) - Si film thickness - type float scalar
    ):
        # convert the film thickness from nm to um.
        return self.film_nm * 1e-3

    # Slab thickness, um.
    @property
    def helper_slab_thickness_um(
        self: ThermalConfig,  # self = cfg (mixed units) - thermal geometry, material and boundary assumptions - type ThermalConfig
    ) -> (
        float  # return = t_slab (um) - slab thickness - type float scalar
    ):
        # convert the slab thickness from nm to um.
        return self.slab_nm * 1e-3

    # Rib width, um.
    @property
    def helper_rib_width_um(
        self: ThermalConfig,  # self = cfg (mixed units) - thermal geometry, material and boundary assumptions - type ThermalConfig
    ) -> (
        float  # return = w (um) - rib width - type float scalar
    ):
        # convert the rib width from nm to um.
        return self.width_nm * 1e-3

    # Radius of the cylinder with the same area as the square die, um.
    @property
    def helper_die_radius_um(
        self: ThermalConfig,  # self = cfg (mixed units) - thermal geometry, material and boundary assumptions - type ThermalConfig
    ) -> (
        float  # return = r_die (um) - radius of the equal-area cylindrical die - type float scalar
    ):
        # equal area - pi r_die^2 = side^2 gives r_die = side/sqrt(pi), with the side converted from mm to um.
        return self.die_side_mm * 1e3 / np.sqrt(np.pi)

    # Bottom of the substrate, um.
    @property
    def helper_substrate_bottom_um(
        self: ThermalConfig,  # self = cfg (mixed units) - thermal geometry, material and boundary assumptions - type ThermalConfig
    ) -> (
        float  # return = z_sub (um) - height of the substrate bottom relative to the BOX top - type float scalar
    ):
        # the BOX and then the substrate lie below z = 0 at the BOX top.
        return -self.box_um - self.sub_um

    # Top of the pre-metal oxide = bottom of the lower BEOL level, um.
    @property
    def helper_lower_beol_bottom_um(
        self: ThermalConfig,  # self = cfg (mixed units) - thermal geometry, material and boundary assumptions - type ThermalConfig
    ) -> (
        float  # return = z_beol_lo (um) - height of the lower BEOL bottom relative to the BOX top - type float scalar
    ):
        return self.clad_um

    # Boundary between the lower and the upper BEOL level, um.
    @property
    def helper_beol_boundary_um(
        self: ThermalConfig,  # self = cfg (mixed units) - thermal geometry, material and boundary assumptions - type ThermalConfig
    ) -> (
        float  # return = z_beol_mid (um) - height of the lower-to-upper BEOL boundary relative to the BOX top - type float scalar
    ):
        # stack the lower BEOL level on the pre-metal oxide.
        return self.clad_um + self.beol_lo_um

    # Top of the upper BEOL level = bottom of the passivation, um.
    @property
    def helper_upper_beol_top_um(
        self: ThermalConfig,  # self = cfg (mixed units) - thermal geometry, material and boundary assumptions - type ThermalConfig
    ) -> (
        float  # return = z_beol_hi (um) - height of the upper BEOL top relative to the BOX top - type float scalar
    ):
        # stack both BEOL levels on the pre-metal oxide.
        return self.clad_um + self.beol_lo_um + self.beol_hi_um

    # Top of the passivation (the adiabatic top surface), um.
    @property
    def helper_stack_top_um(
        self: ThermalConfig,  # self = cfg (mixed units) - thermal geometry, material and boundary assumptions - type ThermalConfig
    ) -> (
        float  # return = z_top (um) - height of the passivation top relative to the BOX top - type float scalar
    ):
        # the passivation sits on the upper BEOL level.
        return self.helper_upper_beol_top_um + self.pass_um

    # return heater annuli as (r0, r1, z0, z1, material), with lengths in um.
    # r is measured from the ring centre.
    # z is measured from the BOX top.
    # inring_noundercut places a doped-Si annulus inside the rib, joined by the slab.
    # silicide_undercut replaces four GF-PDK-like resistor arcs with two full annuli and adds a substrate cavity in assembly_ring_geometry.
    # metal_above places a metal annulus above the film.
    # assembly_ring_geometry adds its boundary-resistance shell.
    # imec_w_above uses the same shape as metal_above.
    # assembly_imec_config selects metal_above.
    def assembly_heater_rects(
        self: ThermalConfig,  # self = cfg (mixed units) - thermal geometry, material and boundary assumptions - type ThermalConfig
    ) -> (
        list  # return = heaters (um) - (r0, r1, z0, z1, material) for each heater annulus, material as a table key - type list of tuples
    ):
        R, w, tf = self.radius_um, self.helper_rib_width_um, self.helper_film_thickness_um
        # inring_noundercut - one doped-Si annulus inside the rib, joined by the slab.
        if self.family == "inring_noundercut":
            # the heater outer edge sits heater_gap_um inside the rib inner edge.
            r1 = R - w / 2 - self.heater_gap_um
            # the annulus spans heater_width_um inward through the film thickness.
            return [(r1 - self.heater_width_um, r1, 0.0, tf, "si_heater")]
        # silicide_undercut - two full annuli replace the four resistor arcs, one inside and one outside the rib.
        if self.family == "silicide_undercut":
            # each resistor edge sits sil_gap_um from its rib edge.
            ri = R - w / 2 - self.sil_gap_um
            ro = R + w / 2 + self.sil_gap_um
            # each annulus is sil_width_um wide, extending away from the rib through the film thickness.
            return [(ri - self.sil_width_um, ri, 0.0, tf, "si_heater"),
                    (ro, ro + self.sil_width_um, 0.0, tf, "si_heater")]
        # metal_above - one metal annulus above the film.
        if self.family == "metal_above":
            # the heater bottom sits metal_gap_um above the Si top.
            z0 = tf + self.metal_gap_um
            # the annulus is centred on the ring radius, metal_width_um wide and metal_thick_um thick.
            return [(R - self.metal_width_um / 2, R + self.metal_width_um / 2, z0, z0 + self.metal_thick_um, "metal")]
        # imec_w_above uses the same shape as metal_above.
        if self.family == "imec_w_above":
            # the heater bottom sits metal_gap_um above the Si top.
            z0 = tf + self.metal_gap_um
            # the annulus is centred on the ring radius, metal_width_um wide and metal_thick_um thick.
            return [(R - self.metal_width_um / 2, R + self.metal_width_um / 2, z0, z0 + self.metal_thick_um, "metal")]
        raise ValueError(f"unknown family {self.family!r}")

    # (inner, outer) slab extent from the rib edges, um.
    # the in-ring families extend the slab to the heater.
    def helper_slab_extents(
        self: ThermalConfig,  # self = cfg (mixed units) - thermal geometry, material and boundary assumptions - type ThermalConfig
    ) -> tuple[
        float,  # return[0] = s_in (um) - slab extent inside the rib - type float scalar
        float,  # return[1] = s_out (um) - slab extent outside the rib - type float scalar
    ]:
        s_in, s_out = self.slab_in_um, self.slab_out_um
        # the in-ring doped heater is joined by the slab, so the inner slab reaches the heater.
        if self.family == "inring_noundercut":
            s_in = max(s_in, self.heater_gap_um)
        # the silicide resistors sit on both sides of the rib, so both slabs reach them.
        if self.family == "silicide_undercut":
            s_in = max(s_in, self.sil_gap_um)
            s_out = max(s_out, self.sil_gap_um)
        return (
            s_in,
            s_out,
        )

    # Radius of the air cavity under the ring (silicide_undercut), um - outer silicide edge + margin.
    def helper_undercut_radius_um(
        self: ThermalConfig,  # self = cfg (mixed units) - thermal geometry, material and boundary assumptions - type ThermalConfig
    ) -> (
        float  # return = r_cavity (um) - radius of the undercut air cavity - type float scalar
    ):
        # outer silicide edge R + w/2 + sil_gap + sil_width, plus the cavity margin.
        return self.radius_um + self.helper_rib_width_um / 2 + self.sil_gap_um + self.sil_width_um + self.undercut_margin_um

    # copy every configuration field into a plain dict for the sidecar and stage records.
    def packing_config_record(
        self: ThermalConfig,  # self = cfg (mixed units) - thermal geometry, material and boundary assumptions - type ThermalConfig
    ) -> (
        dict  # return = config (mixed units) - every ThermalConfig field keyed by name - type dict
    ):
        return dataclasses.asdict(self)


# the default ThermalConfig of a family and film (nm), with any field overridden by `kw`.
def assembly_default_config(
    family: str = "inring_noundercut",  # family = heater family (1) - heater-family hypothesis, one of FAMILIES or imec_w_above - type str
    film_nm: float = 160.0,  # film_nm = t_film (nm) - Si film thickness hypothesis - type float scalar
    **kw: Any,  # kw = overrides (field units) - ThermalConfig field names and replacement values - type Any
) -> (
    ThermalConfig  # return = cfg (mixed units) - configuration with defaults except the given fields - type ThermalConfig
):
    # every field not named here keeps its ThermalConfig default.
    return ThermalConfig(family=family, film_nm=float(film_nm), **kw)


# provenance strings below are stored in sidecars and checked by tests/verification/test_thermal_rom.py.
# source tags name entries in mrm/params/sources.yaml.
# preserve their text when editing documentation.
# the stored reference "01 4.2" means docs/research/01_LIGHTMATTER_PUBLIC.md, section "Public stack data".
# the stored "hypothesis D21" means the waveguide cross-section choice in docs/research/07_DESIGN_CRITIQUE.md.
ASSUMPTIONS = {
    "radius_um": ("printed", "Lightmatter '~15 um diameter' (HC, LM26-S); GF PDK MRM R = 7.5 um (GF-ECIO)"),
    "film_nm": ("printed", "45SPCLO 160 nm photonics SOI (GF-IMAPS); 200 nm = SMTAI render (hypothesis D21)"),
    "box_um": ("printed", "45SPCLO 2 um BOX (GF-IMAPS)"),
    "die_side_mm": ("assumed", "5 x 5 mm = 45SPCLO MPW block (Europractice, printed); the LIGHTMATTER_2025/LIGHTMATTER_2026 die is not printed"),
    "width_nm": ("assumed", "rib width; BU 45CLO ring 410 nm"),
    "slab_nm": ("assumed", "partial-etch depth not public (01 4.2)"),
    "sub_um": ("assumed", "un-thinned 300 mm wafer"),
    "h_bottom_w_per_m2_k": ("assumed", "die attach + package to a TEC-held plate (R'' = 5e-5 m^2 K/W)"),
    "clad_um": ("assumed", "pre-metal dielectric thickness"),
    "beol_lo_um": ("assumed", "9-level BEOL printed, total thickness not public"),
    "beol_hi_um": ("assumed", "9-level BEOL printed, total thickness not public"),
    "fill_lo": ("assumed", "effective Cu area fraction of the thin levels"),
    "fill_hi": ("assumed", "effective Cu area fraction of the thick levels"),
    "via_ratio": ("assumed", "via area fraction relative to the line fill"),
    "keepout_um": ("assumed", "metal no-fill zone beyond the ring radius (imec: tiling costs up to 60 %)"),
    "heater_gap_um": ("assumed", "in-ring heater placement ('heater and PN inside the ring', LM26-S schematic)"),
    "heater_width_um": ("assumed", "in-ring heater width"),
    "sil_gap_um": ("assumed", "GF PDK: four silicide resistors, two inside, two outside (GF-ECIO); spacing assumed"),
    "undercut_depth_um": ("assumed", "isotropic Si undercut depth; imec UCUT ~27 x 45 um^2 (CO22-JLT)"),
    "metal_gap_um": ("assumed", "metal heater height above the film"),
    "metal_width_um": ("assumed", "metal heater width"),
    "pitch_um": ("assumed", "ring pitch on the TX bus not published (04 open question 2)"),
    "site_offsets_um": ("assumed", "PD near the drop port, sensor, monolithic driver, aggressor (LIGHTMATTER_2026: heater adjacent "
                                   "to the MRM)"),
}


# materials
# in-plane conductivity of a Si film, W/(m K), at t_k (K) and thickness_nm (nm).
# the mrm.materials fit is valid for 150-300 nm, so thinner films (the slab, the CMOS film) are clamped to 150 nm.
# Ju & Goodson measured ~74 W/(m K) at 74 nm, above the fit's 45, which motivates using the fit endpoint as a thin-film estimate.
# the uncertainty recorded for it is +/-25 %.
def _physics_film_conductivity(
    t_k: float,  # t_k = T (K) - temperature of the material value - type float scalar
    thickness_nm: float,  # thickness_nm = t_film (nm) - Si film thickness before the 150 nm clamp - type float scalar
) -> (
    float  # return = k_film (W/(m K)) - in-plane Si film conductivity - type float scalar
):
    # clamp thinner films to the 150 nm endpoint because the fit has no thinner-film data.
    return float(materials.physics_silicon_film_conductivity(t_k, max(float(thickness_nm), 150.0)))


# mix Cu with dielectric conductivity k_d and volumetric heat capacity rc_d.
# fill is the dimensionless in-plane Cu area fraction.
# via_ratio sets the vertical via fraction.
def _physics_beol_effective_medium(
    fill: float,  # fill = fill (1) - in-plane Cu area fraction of the BEOL level - type float scalar
    k_d: float,  # k_d = k_d (W/(m K)) - conductivity of the dielectric between the Cu lines - type float scalar
    rc_d: float,  # rc_d = rho_c_d (J/(m^3 K)) - volumetric heat capacity of the dielectric - type float scalar
    via_ratio: float,  # via_ratio = via ratio (1) - vertical via area fraction per unit in-plane fill - type float scalar
    k_cu: float,  # k_cu = k_Cu (W/(m K)) - conductivity of the BEOL Cu - type float scalar
    rc_cu: float,  # rc_cu = rho_c_Cu (J/(m^3 K)) - volumetric heat capacity of Cu - type float scalar
) -> tuple[
    float,  # return[0] = k_r (W/(m K)) - in-plane effective conductivity - type float scalar
    float,  # return[1] = k_z (W/(m K)) - vertical effective conductivity - type float scalar
    float,  # return[2] = rho_c (J/(m^3 K)) - effective volumetric heat capacity - type float scalar
]:
    # vertical via area fraction = via_ratio times the in-plane fill.
    fill_via = via_ratio * fill
    kr = fill * k_cu + (1 - fill) * k_d                     # lines in plane - parallel
    kz = fill_via * k_cu + k_d / max(1 - fill, 1e-6)               # vias + dielectric gaps between levels
    # heat capacity weighted by area fraction - fill*rc_cu + (1 - fill)*rc_d.
    rc = fill * rc_cu + (1 - fill) * rc_d
    # return the radial and vertical conductivities and the heat capacity of the mixed level.
    return (
        kr,
        kz,
        rc,
    )


# return material-keyed (k_r, k_z, rho_c) values at t_k, defaulting to cfg.t_k.
# k_r and k_z are radial and vertical conductivities in W/(m K).
# rho_c is volumetric heat capacity in J/(m^3 K).
# only the effective BEOL levels are anisotropic.
# mrm.materials supplies the values except the assumed cavity-air values and BEOL metal fill.
# each FEM solve holds these values fixed.
def physics_material_table(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - geometry, fill fractions, metal key and default temperature - type ThermalConfig
    t_k: float | None = None,  # t_k = T (K) - material temperature, or None to use cfg.t_k - type float | None
) -> (
    dict  # return = table (mixed units) - (k_r W/(m K), k_z W/(m K), rho_c J/(m^3 K)) keyed by material name - type dict of 3-tuples
):
    # default to the configuration temperature when no temperature is given.
    temperature_k = float(cfg.t_k if t_k is None else t_k)
    # Si film conductivities for the ring film, the slab and the CMOS film.
    k_film = _physics_film_conductivity(temperature_k, cfg.film_nm)
    k_slab = _physics_film_conductivity(temperature_k, cfg.slab_nm)
    k_cmos = _physics_film_conductivity(temperature_k, cfg.cmos_film_nm)
    # bulk, oxide, low-k and BEOL Cu conductivities in W/(m K).
    k_sub = float(materials.physics_bulk_silicon_conductivity(temperature_k))
    k_box = float(materials.physics_oxide_conductivity(temperature_k, "thermal"))
    k_ox = float(materials.physics_oxide_conductivity(temperature_k, "pecvd"))
    k_lowk = float(materials.physics_dielectric_conductivity(temperature_k, "dense"))
    k_cu = float(materials.physics_metal_conductivity("cu_beol", temperature_k))
    # volumetric heat capacities rho_c in J/(m^3 K).
    rc_si = float(materials.physics_volumetric_heat_capacity("si", temperature_k))
    rc_ox = float(materials.physics_volumetric_heat_capacity("sio2", temperature_k))
    rc_lowk = float(materials.physics_volumetric_heat_capacity("low_k", temperature_k))
    rc_cu = float(materials.physics_volumetric_heat_capacity("cu", temperature_k))
    # heater-metal properties and the metal/dielectric boundary resistance.
    metal = cfg.metal
    k_metal = float(materials.physics_metal_conductivity(metal, temperature_k))
    rc_metal = float(materials.physics_volumetric_heat_capacity(metal, temperature_k))
    tbr = materials.physics_interface_heat_resistance("metal_dielectric")

    # the shell adds metal/dielectric boundary resistance tbr in m^2 K/W to the oxide resistance.
    # its conductivity k_shell is in W/(m K).
    # shell_thickness_m / k_shell equals tbr + shell_thickness_m / k_ox.
    shell_thickness_m = 1e-6 * cfg.tbr_shell_um
    # solve shell_thickness_m / k_shell = tbr + shell_thickness_m / k_ox for k_shell.
    k_shell = shell_thickness_m / (tbr + shell_thickness_m / k_ox)
    # the doped heater scales the film conductivity by heater_doping_factor.
    table = {
        "si_sub": (k_sub, k_sub, rc_si),
        "box": (k_box, k_box, rc_ox),
        "clad": (k_ox, k_ox, rc_ox),
        "si_film": (k_film, k_film, rc_si),
        "si_slab": (k_slab, k_slab, rc_si),
        "si_heater": (k_film * cfg.heater_doping_factor, k_film * cfg.heater_doping_factor, rc_si),
        "si_cmos": (k_cmos, k_cmos, rc_si),
        "beol_lo": _physics_beol_effective_medium(cfg.fill_lo, k_lowk, rc_lowk, cfg.via_ratio, k_cu, rc_cu),
        "beol_hi": _physics_beol_effective_medium(cfg.fill_hi, k_ox, rc_ox, cfg.via_ratio, k_cu, rc_cu),
        "beol_lo_ko": (k_lowk, k_lowk, rc_lowk),
        "beol_hi_ko": (k_ox, k_ox, rc_ox),
        "pass": (k_ox, k_ox, rc_ox),
        "air": (cfg.air_k_w_per_m_k, cfg.air_k_w_per_m_k, AIR_RHO_C_J_PER_M3_K),
        "metal": (k_metal, k_metal, rc_metal),
        "tbr": (k_shell, k_shell, rc_ox),
    }
    return table
