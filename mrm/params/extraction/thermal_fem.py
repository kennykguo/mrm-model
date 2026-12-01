# Heat-conduction FEM of a ring modulator in its chip stack, reduced to the thermal ROM that the simulator reads.
# what does the simulator need?
# each source-to-observer temperature response in K/W, stored as a Foster sum with time constants shared by all pairs - sum_k r_k (1 - exp(-t / tau_k)).
# residues r_k are in K/W and time constants tau_k are in s.
# see docs/ARCHITECTURE.md, '5.3 Thermal ROM'.
# start with extract for one heater family and film thickness.
# mode_weight locates the optical mode.
# build_ring_model and build_site_model assemble the axisymmetric FEMs.
# convergence_study checks the mesh.
# build_roms and fit_models reduce the FEMs and fit common poles.
# verify checks the fit against the full FEM.
# write_artefact saves the ROM and its sidecar.
# runtime code does not import this module.
# main selects the extraction, uncertainty, analytic, 3d, val8 and propagate stages.
# the analytic stage checks an exact layered solution.
# the 3d stage checks the eight-ring bank.
# VAL-8 replicates the imec measurements.
# propagate refreshes sidecar diagnostics without a solver.
# run solver jobs through tools/memguard.py --heavy.
# see docs/handoff/extract_thermal.md, 'Memory cap', for the committed meshes and memory limits.
# read ThermalConfig for geometry and boundary assumptions, AxisymFEM for the heat equation and unit conversion, and ModelSet for source-column and observer-row meanings.
# lengths inside the FEM are in um.
# each source supplies 1 W.
# each observer averages temperature with weights that sum to one.
# material values are fixed at cfg.t_k within a solve.
# uncertainty records their quasi-static temperature scaling separately.
# examples -
# python -m mrm.params.extraction.thermal_fem --family inring_noundercut --film 160
# python -m mrm.params.extraction.thermal_fem --quick
# python -m mrm.params.extraction.thermal_fem --stage val8
# python -m mrm.params.extraction.thermal_fem --stage propagate
# python -m mrm.params.extraction.thermal_fem --stage 3d --h3d-levels 0.5 0.35 0.25 --h3d-bank 0.25
from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import pathlib
import platform
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from mrm import materials
from mrm.params.extraction import mor

SCHEMA = "thermal_rom/1"                # format of the ROM artefacts (docs/ARCHITECTURE.md, '5.3 Thermal ROM')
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
OUT_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "extracted"     # committed artefacts
REPO = pathlib.Path(__file__).resolve().parents[3]                               # repository root
# cavity air is outside mrm.materials - assumed handbook values at 300 K.
# it carries < 1 % of the heat.
AIR_K_W_PER_M_K = 0.026                 # W/(m K)
AIR_RHO_C_J_PER_M3_K = 1.2e3            # J/(m^3 K)

_LOG_T0 = time.time()
PERMC = "MMD_AT_PLUS_A"     # symmetric fill-reducing ordering for SuperLU (the pencils are symmetric)


# Print a progress line with the seconds since the module was imported.
def log(msg: str) -> None:
    print(f"[thermal_fem {time.time() - _LOG_T0:7.1f}s] {msg}", flush=True)


# configuration
# geometry, material temperature and boundary assumptions for the thermal model.
# lengths are in um unless a field names another unit.
# z = 0 is the BOX top and the Si film bottom.
# ASSUMPTIONS records which dimensions are printed.
# the heater family is a hypothesis because the G26 heater type is not published.
# from bottom to top, the stack is Si substrate, BOX, patterned Si film, pre-metal oxide, two effective BEOL levels and passivation.
# the two BEOL levels represent nine metal levels with anisotropic Cu fill.
# the cylindrical die has the area of the square die.
# its edge and top are adiabatic.
# the bottom either fixes the temperature rise to zero or conducts heat to the sink through h_bottom_w_per_m2_k.
# the default 775 um substrate represents an un-thinned wafer.
# the 5 mm die side is the printed 45SPCLO MPW block size, assumed for G25/G26.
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
    site_offsets_um: dict = field(default_factory=lambda: {"monitor_pd": [0.0, 25.0], "temp_sensor": [40.0, 0.0],
                                                           "driver": [0.0, -30.0], "aggressor": [60.0, 0.0]})
    pitch_um: float = 50.0              # ring pitch (summary numbers and the 3-D bank)
    # numerics
    mode_weight: str = "femwell"       # femwell | uniform_core
    mode_bent: bool = True             # femwell mode solved bent at radius_um (False - straight)

    # derived
    # Si film thickness, um.
    @property
    def film_thick_um(self) -> float:
        return self.film_nm * 1e-3

    # Slab thickness, um.
    @property
    def slab_thick_um(self) -> float:
        return self.slab_nm * 1e-3

    # Rib width, um.
    @property
    def rib_width_um(self) -> float:
        return self.width_nm * 1e-3

    # Radius of the cylinder with the same area as the square die, um.
    @property
    def die_radius_um(self) -> float:
        return self.die_side_mm * 1e3 / np.sqrt(np.pi)

    # Bottom of the substrate, um.
    @property
    def z_bot(self) -> float:
        return -self.box_um - self.sub_um

    # Top of the pre-metal oxide = bottom of the lower BEOL level, um.
    @property
    def z_beol0(self) -> float:
        return self.clad_um

    # Boundary between the lower and the upper BEOL level, um.
    @property
    def z_beol1(self) -> float:
        return self.clad_um + self.beol_lo_um

    # Top of the upper BEOL level = bottom of the passivation, um.
    @property
    def z_beol2(self) -> float:
        return self.clad_um + self.beol_lo_um + self.beol_hi_um

    # Top of the passivation (the adiabatic top surface), um.
    @property
    def z_top(self) -> float:
        return self.z_beol2 + self.pass_um

    # return heater annuli as (r0, r1, z0, z1, material), with lengths in um.
    # r is measured from the ring centre.
    # z is measured from the BOX top.
    # inring_noundercut places a doped-Si annulus inside the rib, joined by the slab.
    # silicide_undercut replaces four GF-PDK-like resistor arcs with two full annuli and adds a substrate cavity in ring_geometry.
    # metal_above places a metal annulus above the film.
    # ring_geometry adds its boundary-resistance shell.
    # imec_w_above uses the same shape as metal_above.
    # imec_config selects metal_above.
    def heater_rects(self):
        R, w, tf = self.radius_um, self.rib_width_um, self.film_thick_um
        if self.family == "inring_noundercut":
            r1 = R - w / 2 - self.heater_gap_um
            return [(r1 - self.heater_width_um, r1, 0.0, tf, "si_heater")]
        if self.family == "silicide_undercut":
            ri = R - w / 2 - self.sil_gap_um
            ro = R + w / 2 + self.sil_gap_um
            return [(ri - self.sil_width_um, ri, 0.0, tf, "si_heater"),
                    (ro, ro + self.sil_width_um, 0.0, tf, "si_heater")]
        if self.family == "metal_above":
            z0 = tf + self.metal_gap_um
            return [(R - self.metal_width_um / 2, R + self.metal_width_um / 2, z0, z0 + self.metal_thick_um, "metal")]
        if self.family == "imec_w_above":
            z0 = tf + self.metal_gap_um
            return [(R - self.metal_width_um / 2, R + self.metal_width_um / 2, z0, z0 + self.metal_thick_um, "metal")]
        raise ValueError(f"unknown family {self.family!r}")

    # (inner, outer) slab extent from the rib edges, um.
    # the in-ring families extend the slab to the heater.
    def slab_extents(self):
        s_in, s_out = self.slab_in_um, self.slab_out_um
        if self.family == "inring_noundercut":
            s_in = max(s_in, self.heater_gap_um)
        if self.family == "silicide_undercut":
            s_in = max(s_in, self.sil_gap_um)
            s_out = max(s_out, self.sil_gap_um)
        return s_in, s_out

    # Radius of the air cavity under the ring (silicide_undercut), um - outer silicide edge + margin.
    def undercut_radius_um(self) -> float:
        return self.radius_um + self.rib_width_um / 2 + self.sil_gap_um + self.sil_width_um + self.undercut_margin_um

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# the default ThermalConfig of a family and film (nm), with any field overridden by `kw`.
def default_config(family: str = "inring_noundercut", film_nm: float = 160.0, **kw) -> ThermalConfig:
    return ThermalConfig(family=family, film_nm=float(film_nm), **kw)


# provenance strings below are stored in sidecars and checked by tests/verification/test_thermal_rom.py.
# source tags name entries in mrm/params/sources.yaml.
# preserve their text when editing documentation.
# the stored reference "01 4.2" means docs/research/01_lightmatter_public.md, section "Public stack data".
# the stored "hypothesis D21" means the waveguide cross-section choice in docs/research/07_design_critique.md.
ASSUMPTIONS = {
    "radius_um": ("printed", "Lightmatter '~15 um diameter' (HC, LM26-S); GF PDK MRM R = 7.5 um (GF-ECIO)"),
    "film_nm": ("printed", "45SPCLO 160 nm photonics SOI (GF-IMAPS); 200 nm = SMTAI render (hypothesis D21)"),
    "box_um": ("printed", "45SPCLO 2 um BOX (GF-IMAPS)"),
    "die_side_mm": ("assumed", "5 x 5 mm = 45SPCLO MPW block (Europractice, printed); the G25/G26 die is not printed"),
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
    "site_offsets_um": ("assumed", "PD near the drop port, sensor, monolithic driver, aggressor (G26: heater adjacent "
                                   "to the MRM)"),
}


# materials
# in-plane conductivity of a Si film, W/(m K), at t_k (K) and thickness_nm (nm).
# the mrm.materials fit is valid for 150-300 nm, so thinner films (the slab, the CMOS film) are clamped to 150 nm.
# Ju & Goodson measured ~74 W/(m K) at 74 nm, above the fit's 45, so the clamp is the better estimate.
# the uncertainty recorded for it is +/-25 %.
def _film_k(t_k: float, thickness_nm: float) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", materials.MaterialRangeWarning)
        return float(materials.k_si_film_w_per_m_k(t_k, max(float(thickness_nm), 150.0)))


# return material-keyed (k_r, k_z, rho_c) values at t_k, defaulting to cfg.t_k.
# k_r and k_z are radial and vertical conductivities in W/(m K).
# rho_c is volumetric heat capacity in J/(m^3 K).
# only the effective BEOL levels are anisotropic.
# mrm.materials supplies the values except the assumed cavity-air values and BEOL metal fill.
# each FEM solve holds these values fixed.
def material_table(cfg: ThermalConfig, t_k: float | None = None) -> dict:
    temperature_k = float(cfg.t_k if t_k is None else t_k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", materials.MaterialRangeWarning)
        k_film = _film_k(temperature_k, cfg.film_nm)
        k_slab = _film_k(temperature_k, cfg.slab_nm)
        k_cmos = _film_k(temperature_k, cfg.cmos_film_nm)
        k_sub = float(materials.k_si_bulk_w_per_m_k(temperature_k))
        k_box = float(materials.k_sio2_w_per_m_k(temperature_k, "thermal"))
        k_ox = float(materials.k_sio2_w_per_m_k(temperature_k, "pecvd"))
        k_lowk = float(materials.k_low_k_w_per_m_k(temperature_k, "dense"))
        k_cu = float(materials.k_metal_w_per_m_k("cu_beol", temperature_k))
        rc_si = float(materials.rho_c_j_per_m3_k("si", temperature_k))
        rc_ox = float(materials.rho_c_j_per_m3_k("sio2", temperature_k))
        rc_lowk = float(materials.rho_c_j_per_m3_k("low_k", temperature_k))
        rc_cu = float(materials.rho_c_j_per_m3_k("cu", temperature_k))
        metal = cfg.metal
        k_metal = float(materials.k_metal_w_per_m_k(metal, temperature_k))
        rc_metal = float(materials.rho_c_j_per_m3_k(metal, temperature_k))
        tbr = materials.thermal_boundary_resistance_m2_k_per_w("metal_dielectric")

    # mix Cu with dielectric conductivity k_d and volumetric heat capacity rc_d.
    # fill is the dimensionless in-plane Cu area fraction.
    # cfg.via_ratio sets the vertical via fraction.
    def beol(fill, k_d, rc_d):
        fill_via = cfg.via_ratio * fill
        kr = fill * k_cu + (1 - fill) * k_d                     # lines in plane - parallel
        kz = fill_via * k_cu + k_d / max(1 - fill, 1e-6)               # vias + dielectric gaps between levels
        rc = fill * rc_cu + (1 - fill) * rc_d
        return kr, kz, rc

    # the shell adds metal/dielectric boundary resistance tbr in m^2 K/W to the oxide resistance.
    # its conductivity k_shell is in W/(m K).
    # shell_thickness_m / k_shell equals tbr + shell_thickness_m / k_ox.
    shell_thickness_m = 1e-6 * cfg.tbr_shell_um
    k_shell = shell_thickness_m / (tbr + shell_thickness_m / k_ox)
    table = {
        "si_sub": (k_sub, k_sub, rc_si),
        "box": (k_box, k_box, rc_ox),
        "clad": (k_ox, k_ox, rc_ox),
        "si_film": (k_film, k_film, rc_si),
        "si_slab": (k_slab, k_slab, rc_si),
        "si_heater": (k_film * cfg.heater_doping_factor, k_film * cfg.heater_doping_factor, rc_si),
        "si_cmos": (k_cmos, k_cmos, rc_si),
        "beol_lo": beol(cfg.fill_lo, k_lowk, rc_lowk),
        "beol_hi": beol(cfg.fill_hi, k_ox, rc_ox),
        "beol_lo_ko": (k_lowk, k_lowk, rc_lowk),
        "beol_hi_ko": (k_ox, k_ox, rc_ox),
        "pass": (k_ox, k_ox, rc_ox),
        "air": (cfg.air_k_w_per_m_k, cfg.air_k_w_per_m_k, AIR_RHO_C_J_PER_M3_K),
        "metal": (k_metal, k_metal, rc_metal),
        "tbr": (k_shell, k_shell, rc_ox),
    }
    return table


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
    def contains(self, r, z):
        return (r >= self.r0) & (r <= self.r1) & (z >= self.z0) & (z <= self.z1)


# build model A - a ring rib, slabs, heater and optional cavity in the full stack.
# the ring sits at cfg.radius_um from the axis.
# overlapping rectangles encode material priority.
def ring_geometry(cfg: ThermalConfig) -> list[Rect]:
    R, w, tf, ts = cfg.radius_um, cfg.rib_width_um, cfg.film_thick_um, cfg.slab_thick_um
    Rd = cfg.die_radius_um
    rects = _stack_rects(cfg, keepout_r=R + cfg.keepout_um)
    s_in, s_out = cfg.slab_extents()
    rects += [Rect("slab_in", R - w / 2 - s_in, R - w / 2, 0.0, ts, "si_slab", 2),
              Rect("slab_out", R + w / 2, R + w / 2 + s_out, 0.0, ts, "si_slab", 2),
              Rect("rib", R - w / 2, R + w / 2, 0.0, tf, "si_film", 3)]
    for i, (r0, r1, z0, z1, m) in enumerate(cfg.heater_rects()):
        rects.append(Rect(f"heater{i}", r0, r1, z0, z1, m, 5))
        if m == "metal" and cfg.tbr_shell_um > 0:
            d = cfg.tbr_shell_um
            rects.append(Rect(f"tbr{i}", r0 - d, r1 + d, z0 - d, z1 + d, "tbr", 4))
    if cfg.family == "silicide_undercut":
        rects.append(Rect("undercut", 0.0, cfg.undercut_radius_um(), -cfg.box_um - cfg.undercut_depth_um, -cfg.box_um,
                          "air", 6))
    assert all(r.r1 <= Rd for r in rects)
    return rects


# build model B - coaxial driver and aggressor source disks in the plain stack.
# both sources use the CMOS film at r = 0.
# the driver heats the inner disk.
# the aggressor heats both the inner disk and the outer annulus.
# their separate physical sites enter through observer distances.
def site_geometry(cfg: ThermalConfig) -> list[Rect]:
    tc = cfg.cmos_film_nm * 1e-3
    rects = _stack_rects(cfg, keepout_r=None)
    rects += [Rect("drv", 0.0, cfg.driver_radius_um, 0.0, tc, "si_cmos", 2),
              Rect("agg", cfg.driver_radius_um, cfg.aggressor_radius_um, 0.0, tc, "si_cmos", 2)]
    return rects


# build stack rectangles across the full die radius.
# keepout_r in um replaces BEOL metal with dielectric inside that radius.
# None disables the keep-out.
def _stack_rects(cfg: ThermalConfig, keepout_r) -> list[Rect]:
    Rd = cfg.die_radius_um
    rects = [Rect("sub", 0.0, Rd, cfg.z_bot, -cfg.box_um, "si_sub"),
             Rect("box", 0.0, Rd, -cfg.box_um, 0.0, "box"),
             Rect("clad", 0.0, Rd, 0.0, cfg.z_beol0, "clad"),
             Rect("beol_lo", 0.0, Rd, cfg.z_beol0, cfg.z_beol1, "beol_lo"),
             Rect("beol_hi", 0.0, Rd, cfg.z_beol1, cfg.z_beol2, "beol_hi"),
             Rect("pass", 0.0, Rd, cfg.z_beol2, cfg.z_top, "pass")]
    if keepout_r is not None and cfg.keepout_um > 0:
        rects += [Rect("ko_lo", 0.0, keepout_r, cfg.z_beol0, cfg.z_beol1, "beol_lo_ko", 1),
                  Rect("ko_hi", 0.0, keepout_r, cfg.z_beol1, cfg.z_beol2, "beol_hi_ko", 1)]
    return rects


# return the containing rectangle index for each (r, z) point in um.
# highest priority wins.
# a later rectangle wins a tie.
# points outside every rectangle receive -1.
def classify(rects: list[Rect], r, z) -> np.ndarray:
    r = np.asarray(r)
    z = np.asarray(z)
    region_indices = np.full(r.shape, -1, int)
    best_priority = np.full(r.shape, -10 ** 9)
    for i, rect in enumerate(rects):
        matches = rect.contains(r, z) & (rect.priority >= best_priority)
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
def mesh_spec_for(cfg: ThermalConfig, rects: list[Rect], scale: float, model: str) -> MeshSpec:
    spec = MeshSpec(scale=scale)
    tf = cfg.film_thick_um
    if model == "ring":
        R, w = cfg.radius_um, cfg.rib_width_um
        spec.centre = (R, tf / 2)
        spec.boxes.append((R - w / 2 - 0.25, R + w / 2 + 0.25, -0.15, tf + 0.15, spec.h_core))
        film_r = [rect for rect in rects if rect.material in ("si_slab", "si_film", "si_heater")]
        r0 = min(rect.r0 for rect in film_r)
        r1 = max(rect.r1 for rect in film_r)
        h_film = min(spec.h_film, cfg.slab_thick_um / 1.5)
        spec.boxes.append((r0 - 0.2, r1 + 0.2, -0.1, tf + 0.1, h_film))
        for rect in rects:
            if rect.material == "tbr":
                spec.boxes.append((rect.r0 - 0.05, rect.r1 + 0.05, rect.z0 - 0.05, rect.z1 + 0.05, spec.h_shell))
            if rect.material == "metal":
                spec.boxes.append((rect.r0, rect.r1, rect.z0, rect.z1, min(spec.h_shell * 2, rect.z1 - rect.z0)))
            if rect.material == "air":
                spec.boxes.append((rect.r1 - 1.0, rect.r1 + 1.0, rect.z0 - 1.0, rect.z1 + 0.5, 0.25))
    else:
        tc = cfg.cmos_film_nm * 1e-3
        spec.centre = (0.0, tc / 2)
        spec.boxes.append((0.0, cfg.aggressor_radius_um + 0.5, -0.1, tc + 0.1, min(spec.h_film, tc / 1.5) * 1.5))
    # thin-layer band (BOX, cladding, BEOL) out to the last cross-term distance - keep elements near-isotropic
    r_band = min(cfg.die_radius_um, max(CROSS_R_UM) + 100.0)
    spec.boxes.append((0.0, r_band, -cfg.box_um - 0.3, cfg.z_top, 2.0))
    return spec


# mesh the rectangle union with conforming gmsh triangles.
# return p with shape (2, N) for node coordinates (r, z) in um, t with shape (3, E) for counter-clockwise node indices, and region with shape (E,) for rectangle indices.
# classify assigns material by centroid.
def mesh_axisym(rects: list[Rect], spec: MeshSpec, verbose: bool = False):
    import gmsh

    gmsh.initialize(["-nt", "1"] if not verbose else [])
    try:
        gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
        gmsh.model.add("axisym")
        occ = gmsh.model.occ
        tags = [occ.addRectangle(rect.r0, rect.z0, 0.0, rect.r1 - rect.r0, rect.z1 - rect.z0) for rect in rects]
        occ.fragment([(2, tags[0])], [(2, t) for t in tags[1:]])
        occ.removeAllDuplicates()
        occ.synchronize()
        scale = spec.scale
        mesh_fields = gmsh.model.mesh.field
        field_ids = []
        rc0, zc0 = spec.centre
        field_id = mesh_fields.add("MathEval")
        mesh_fields.setString(field_id, "F",
                              f"{spec.h_near * scale} + {spec.growth} * Sqrt((x-{rc0})^2 + (y-{zc0})^2)")
        field_ids.append(field_id)
        for (r0, r1, z0, z1, h) in spec.boxes:
            field_id = mesh_fields.add("Box")
            mesh_fields.setNumber(field_id, "VIn", h * scale)
            mesh_fields.setNumber(field_id, "VOut", 1e9)
            mesh_fields.setNumber(field_id, "XMin", r0)
            mesh_fields.setNumber(field_id, "XMax", r1)
            mesh_fields.setNumber(field_id, "YMin", z0)
            mesh_fields.setNumber(field_id, "YMax", z1)
            mesh_fields.setNumber(field_id, "Thickness", max(10 * h * scale, 0.3))
            field_ids.append(field_id)
        minimum_field_id = mesh_fields.add("Min")
        mesh_fields.setNumbers(minimum_field_id, "FieldsList", field_ids)
        mesh_fields.setAsBackgroundMesh(minimum_field_id)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMax", spec.h_max)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 1e-4)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.model.mesh.generate(2)
        node_tags, coords, _ = gmsh.model.mesh.getNodes()
        element_types, _, element_nodes = gmsh.model.mesh.getElements(2)
    finally:
        gmsh.finalize()
    triangle_tags = None
    for element_type, node_tags_for_type in zip(element_types, element_nodes):
        if element_type == 2:
            triangle_tags = np.asarray(node_tags_for_type, np.int64).reshape(-1, 3)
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
    p = coordinates_um[coordinate_row_by_tag[used_node_tags], :2].T.copy()
    t = node_index_by_tag[triangle_tags].T.copy()
    # negative signed area means clockwise order - swap two nodes to make the triangle counter-clockwise.
    a = p[:, t[1]] - p[:, t[0]]
    b = p[:, t[2]] - p[:, t[0]]
    clockwise = (a[0] * b[1] - a[1] * b[0]) < 0
    t[1, clockwise], t[2, clockwise] = t[2, clockwise].copy(), t[1, clockwise].copy()
    centroids_um = p[:, t].mean(axis=1)
    region = classify(rects, centroids_um[0], centroids_um[1])
    if np.any(region < 0):
        raise RuntimeError("unclassified elements")
    return p, t, region


# axisymmetric FEM
# axisymmetric heat conduction on P2 triangles, or P1 when order is not 2.
# the linear system is M dT/dt + K T = B P.
# T is the temperature rise above the sink in K.
# P contains
# source powers in W.
# K is conductance in W/K and M is heat capacity in J/K, both on free degrees of freedom (DOFs).
# mesh coordinates are (r, z) in um.
# region assigns one material rectangle per triangle.
# the axisymmetric volume element is 2 pi r dA.
# the bottom at z_bot uses either a Robin contact conductance h_bottom in W/(m^2 K), or a Dirichlet temperature rise of zero.
# the axis, die edge and top are adiabatic.
# material properties are fixed for each solve.
class AxisymFEM:

    def __init__(self, p, t, region, rects: list[Rect], mats: dict, z_bot: float, bc: str = "robin",
                 h_bottom: float = 2e4, order: int = 2):
        from skfem import Basis, ElementTriP1, ElementTriP2, FacetBasis, MeshTri, BilinearForm
        from skfem.helpers import dot, grad  # noqa: F401

        self.mesh = MeshTri(np.ascontiguousarray(p), np.ascontiguousarray(t))
        self.region = np.asarray(region)
        self.rects = rects
        self.region_names = [r.name for r in rects]
        self.mats = mats
        elem = ElementTriP2() if order == 2 else ElementTriP1()
        self.basis = Basis(self.mesh, elem)
        nq = self.basis.quadrature[0].shape[1]
        # per-element k_r, k_z (W/(m K)) and rho c (J/(m^3 K)), repeated over the quadrature points
        kr = np.array([mats[rects[i].material][0] for i in self.region])
        kz = np.array([mats[rects[i].material][1] for i in self.region])
        rc = np.array([mats[rects[i].material][2] for i in self.region])
        per_qp = lambda a: np.repeat(a[:, None], nq, axis=1)  # noqa: E731

        @BilinearForm
        def stiff(u, v, w):
            return 2 * np.pi * w.x[0] * (w.kr * u.grad[0] * v.grad[0] + w.kz * u.grad[1] * v.grad[1])

        @BilinearForm
        def mass(u, v, w):
            return 2 * np.pi * w.x[0] * w.rc * u * v

        # the forms are in um (2 pi r dA in um^3, gradients in 1/um) - 1e-6 and 1e-18 turn them into W/K and J/K
        K = stiff.assemble(self.basis, kr=per_qp(kr) * 1e-6, kz=per_qp(kz) * 1e-6)
        M = mass.assemble(self.basis, rc=per_qp(rc) * 1e-18)
        bottom = self.mesh.facets_satisfying(lambda x: np.isclose(x[1], z_bot, atol=1e-9))
        self.bc = bc
        if bc == "robin":
            fb = FacetBasis(self.mesh, elem, facets=bottom)

            @BilinearForm
            def robin(u, v, w):
                return 2 * np.pi * w.x[0] * h_bottom * 1e-12 * u * v      # h in W/(m^2 K), area in um^2

            K = K + robin.assemble(fb)
            self.free = np.arange(self.basis.N)
        elif bc == "dirichlet":
            D = self.basis.get_dofs(facets=bottom).all()
            self.free = np.setdiff1d(np.arange(self.basis.N), D)
        else:
            raise ValueError("bc must be robin or dirichlet")
        self.K = K.tocsr()[self.free][:, self.free].tocsc()
        self.M = M.tocsr()[self.free][:, self.free].tocsc()
        self.n = self.free.size
        self._lu0 = None

    # functionals
    # Density per element from {region name: density} (0 outside the named regions).
    def _elem_weights(self, regions: dict) -> np.ndarray:
        dens = np.zeros(self.mesh.nelements)
        for name, d in regions.items():
            ids = [i for i, n in enumerate(self.region_names) if n == name]
            if not ids:
                raise KeyError(f"no region {name!r}")
            dens[np.isin(self.region, ids)] = d
        return dens

    # return a full-DOF vector for the specified region densities, normalized to sum one.
    # used as a source column, the vector distributes 1 W.
    # used as an observer row, it gives the same volume-weighted temperature average.
    # restrict removes fixed-temperature DOFs before a solve.
    def region_vector(self, regions: dict) -> np.ndarray:
        from skfem import LinearForm

        nq = self.basis.quadrature[0].shape[1]
        dens = np.repeat(self._elem_weights(regions)[:, None], nq, axis=1)

        @LinearForm
        def lf(v, w):
            return 2 * np.pi * w.x[0] * w.d * v

        b = lf.assemble(self.basis, d=dens)
        return b / b.sum()

    # Observer row of point weights - v_i = sum_p w_p phi_i(x_p), with the weights normalized to sum 1.
    # pts (2, N) - the points (r, z), um.
    # wts (N,) - positive weights.
    # returns the full-DOF vector.
    def point_vector(self, pts, wts) -> np.ndarray:
        pts = np.asarray(pts, float)
        w = np.asarray(wts, float)
        w = w / w.sum()
        v = np.zeros(self.basis.N)
        for i in range(0, pts.shape[1], 256):      # skfem's locator is O(points x candidates) - bound its memory
            P = self.basis.probes(pts[:, i:i + 256]).tocsr()
            v += np.asarray(P.T @ w[i:i + 256]).ravel()
        return v

    # Full-DOF vectors (N,) or (N, m) -> free DOFs.
    def restrict(self, V) -> np.ndarray:
        V = np.asarray(V)
        return V[self.free] if V.ndim == 1 else V[self.free, :]

    # solvers
    # exact DC gains C K^-1 B, (O, S) in K/W.
    # B (n, S) and C (O, n) are on the free DOFs.
    # the factorization of K is cached until `release`.
    def dc(self, B, C) -> np.ndarray:
        if self._lu0 is None:
            self._lu0 = spla.splu(self.K, permc_spec=PERMC)
        X = self._lu0.solve(np.asarray(B, float))
        return np.asarray(C @ X)

    # drop the cached DC factorization (memory).
    def release(self) -> None:
        self._lu0 = None

    # return C (K + j omega M)^-1 B in K/W at frequencies f_hz.
    # B has shape (n_free, S), C has shape (O, n_free), and the complex result has shape (O, S, F).
    # omega = 2 pi f in rad/s.
    # each nonzero frequency requires a separate sparse LU factorization.
    def freq(self, B, C, f_hz, log_fn=None) -> np.ndarray:
        B = np.asarray(B, complex)
        out = np.zeros((C.shape[0], B.shape[1], len(f_hz)), complex)
        for i, f in enumerate(f_hz):
            if f == 0:
                out[:, :, i] = self.dc(B.real, C)
                continue
            lu = spla.splu((self.K + (2j * np.pi * f) * self.M).tocsc(), permc_spec=PERMC)
            out[:, :, i] = C @ lu.solve(B)
            del lu
        return out

    # compute full-FEM unit-step responses with the second-order, L-stable TR-BDF2 scheme.
    # dt0 and t_end are in s.
    # the time step doubles after each n_per_level steps.
    # the final level runs all its steps, so the returned times can exceed t_end.
    # return times with shape (T,) in s and responses with shape (O, S, T) in K/W.
    # both start at zero.
    # each step first uses the trapezoidal rule to reach t + g dt, then BDF2 to reach t + dt.
    # g = 2 - sqrt(2) makes both stages use M + a dt K, where a = g/2.
    # one LU serves each step-size level.
    def step(self, B, C, dt0: float = 0.25e-9, n_per_level: int = 40, t_end: float = 2e-2, log_fn=None):
        g = 2.0 - np.sqrt(2.0)
        a = g / 2.0
        c1 = 1.0 / (g * (2.0 - g))
        c2 = (1.0 - g) ** 2 / (g * (2.0 - g))
        B = np.asarray(B, float)
        T = np.zeros_like(B)
        ts, ys = [0.0], [np.zeros((C.shape[0], B.shape[1]))]
        t, dt = 0.0, dt0
        K, M = self.K, self.M
        lu = None
        while t < t_end * (1 - 1e-12):
            del lu
            lu = spla.splu((M + (a * dt) * K).tocsc(), permc_spec=PERMC)
            for _ in range(n_per_level):
                MT = M @ T
                Tg = lu.solve(MT - (a * dt) * (K @ T) + (g * dt) * B)        # trapezoidal stage
                T = lu.solve(c1 * (M @ Tg) - c2 * MT + (a * dt) * B)         # BDF2 stage
                t += dt
                ts.append(t)
                ys.append(np.asarray(C @ T))
            if log_fn:
                log_fn(f"  step: t = {t:.3e} s (dt {dt:.2e})")
            dt *= 2.0
        return np.array(ts), np.moveaxis(np.array(ys), 0, -1)

    # reduce M dT/dt + K T to a rational-Krylov Galerkin ROM in Foster form.
    # residues have shape (O, S, r) in K/W.
    # real shifts span f_lo to f_hi in Hz, with per_decade shifts per decade plus a zero shift.
    # mor.py builds the basis and projects the matrices.
    def krylov_modal(self, B, C, f_lo: float = 1e-3, f_hi: float = 3e9, per_decade: float = 3.0,
                     n_moments: int = 2, log_fn=None) -> mor.Foster:
        shifts = mor.log_shifts(f_lo, f_hi, per_decade)
        V = mor.rational_krylov_basis(self.K, self.M, np.asarray(B, float), shifts, n_moments=n_moments)
        fm = mor.galerkin_modal(self.K, self.M, B, C, V)
        fm.meta.update({"shift_f_lo_hz": f_lo, "shift_f_hi_hz": f_hi, "shifts_per_decade": per_decade,
                        "n_moments": n_moments, "n_shifts": int(shifts.size)})
        return fm


# mode weight (where the light is)
# Si film pieces of the cross-section, relative to the rib centre - [(x0, x1, y0, y1, name)], um.
# x = r - R, y = z.
# the pieces are the core, the two slabs and the doped-Si heater strips (if any).
def film_structures(cfg: ThermalConfig):
    w, tf, ts = cfg.rib_width_um, cfg.film_thick_um, cfg.slab_thick_um
    s_in, s_out = cfg.slab_extents()
    out = [(-w / 2, w / 2, 0.0, tf, "core"),
           (-w / 2 - s_in, -w / 2, 0.0, ts, "slab_in"),
           (w / 2, w / 2 + s_out, 0.0, ts, "slab_out")]
    for i, (r0, r1, z0, z1, m) in enumerate(cfg.heater_rects()):
        if m == "si_heater":
            out.append((r0 - cfg.radius_um, r1 - cfg.radius_um, z0, z1, f"heater{i}"))
    return out


# TE0 mode weights at cross-section points (r, z) in um.
# w_obs = n * dn/dT * |E|^2 dA weights the temperature that shifts the resonance.
# w_src = |E|^2 dA in Si weights free-carrier absorption heat.
# both are unnormalized.
# model builders multiply them by r for the axisymmetric volume element.
# point_vector then normalizes them, so the common 2 pi factor cancels.
# info records the method.
@dataclass
class ModeWeight:
    r: np.ndarray
    z: np.ndarray
    w_obs: np.ndarray
    w_src: np.ndarray
    info: dict

    # Re-bin onto an h_um x h_um grid (weighted centroids).
    # Used for the victim annulus of the cross terms.
    def coarse(self, h_um: float) -> "ModeWeight":
        return _bin_points(self.r, self.z, self.w_obs, self.w_src, h_um, dict(self.info, bin_um=h_um))


# combine point weights in square cells of side bin_um, in um.
# place each cell at the centroid weighted by w_obs + w_src.
# sum source and observer weights separately.
# discard cells below 1e-7 of the largest combined weight.
def _bin_points(r, z, w_obs, w_src, bin_um, info):
    radial_cells = np.floor((r - r.min()) / bin_um).astype(int)
    height_cells = np.floor((z - z.min()) / bin_um).astype(int)
    cell_keys = radial_cells * (height_cells.max() + 1) + height_cells
    unique_cells, point_cell_indices = np.unique(cell_keys, return_inverse=True)
    total_weights = np.bincount(point_cell_indices, weights=w_obs + w_src)
    keep_cells = total_weights > 1e-7 * total_weights.max()
    safe_total_weights = np.maximum(total_weights, 1e-300)
    centroid_r_um = np.bincount(point_cell_indices, weights=r * (w_obs + w_src)) / safe_total_weights
    centroid_z_um = np.bincount(point_cell_indices, weights=z * (w_obs + w_src)) / safe_total_weights
    observer_weights = np.bincount(point_cell_indices, weights=w_obs)
    source_weights = np.bincount(point_cell_indices, weights=w_src)
    return ModeWeight(centroid_r_um[keep_cells], centroid_z_um[keep_cells], observer_weights[keep_cells], source_weights[keep_cells], info)


# return TE0 source and observer point weights for the ring cross-section.
# res_um sets the core mesh size and bin_um sets the weight-cell size, both in um.
# the femwell solve runs in a short-lived subprocess.
# this releases its memory peak before the thermal FEM starts.
# uniform_core uses the analytic rib-weight fallback without a subprocess.
def mode_weight(cfg: ThermalConfig, res_um: float = 0.02, bin_um: float = 0.02) -> ModeWeight:
    if cfg.mode_weight == "uniform_core":
        return _mode_weight_impl(cfg, res_um, bin_um)
    import concurrent.futures as cf
    import multiprocessing as mp
    with cf.ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
        r, z, wo, ws, info = ex.submit(_mode_weight_arrays, cfg, res_um, bin_um).result()
    return ModeWeight(r, z, wo, ws, info)


# the ModeWeight as plain arrays (what the subprocess returns).
def _mode_weight_arrays(cfg, res_um, bin_um):
    mw = _mode_weight_impl(cfg, res_um, bin_um)
    return mw.r, mw.z, mw.w_obs, mw.w_src, mw.info


# solve the TE0 cross-section with femwell and convert it to point weights.
# cfg.mode_bent applies femwell's conformal map at the ring radius.
# uniform_core instead uses uniform rib weights for quick runs and sensitivity checks.
# select the TE mode with the most core power.
def _mode_weight_impl(cfg: ThermalConfig, res_um: float = 0.02, bin_um: float = 0.02) -> ModeWeight:
    R, tf = cfg.radius_um, cfg.film_thick_um
    if cfg.mode_weight == "uniform_core":
        w = cfg.rib_width_um
        nx, nz = 21, 9
        xs = (np.arange(nx) + 0.5) / nx * w - w / 2
        zs = (np.arange(nz) + 0.5) / nz * tf
        X, Z = np.meshgrid(xs, zs, indexing="ij")
        one = np.full(X.size, 1.0 / X.size)
        return ModeWeight(R + X.ravel(), Z.ravel(), one, one.copy(), {"method": "uniform_core"})
    from collections import OrderedDict

    import shapely
    from femwell.maxwell.waveguide import compute_modes
    from femwell.mesh import mesh_from_OrderedDict
    from skfem import Basis, ElementTriP0
    from skfem.io.meshio import from_meshio

    lam_um = cfg.lam_m * 1e6
    T = cfg.t_k
    n_si = float(materials.n_si(cfg.lam_m, T))
    n_ox = float(materials.n_sio2(cfg.lam_m, T, "thermal"))
    dn_si = float(materials.dn_dt_si_per_k(cfg.lam_m, T))
    dn_ox = float(materials.dn_dt_sio2_per_k(T, "thermal"))
    # the optical cross-section is the rib and its slabs.
    # doped heater strips (>= 1.5 um away, outside the evanescent field) are left out because a full-thickness strip guides its own, higher-index mode
    pieces = [piece for piece in film_structures(cfg) if not piece[4].startswith("heater")]
    x_lo = min(p[0] for p in pieces) - 1.0
    x_hi = max(p[1] for p in pieces) + 1.5
    polys = OrderedDict()
    for (x0, x1, y0, y1, name) in pieces:
        polys[name] = shapely.box(x0, y0, x1, y1)
    polys["clad"] = shapely.box(x_lo, -1.0, x_hi, tf + 1.0)
    resd = {k: {"resolution": res_um if k == "core" else 2 * res_um, "distance": 0.5} for k in polys if k != "clad"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = from_meshio(mesh_from_OrderedDict(polys, resd, default_resolution_max=0.2))
        b0 = Basis(m, ElementTriP0())
        eps = b0.zeros() + n_ox ** 2
        si_names = [p[4] for p in pieces]
        for nm in si_names:
            eps[b0.get_dofs(elements=nm)] = n_si ** 2
        radius = R if cfg.mode_bent else np.inf
        modes = compute_modes(b0, eps, wavelength=lam_um, num_modes=6, order=2, radius=radius)
        te_modes = [mode for mode in modes if mode.te_fraction > 0.5]
        core_power = [float(np.real(mode.calculate_power(elements="core"))) for mode in te_modes]
    mode = te_modes[int(np.argmax(core_power))]
    if max(core_power) < 0.3:
        raise RuntimeError(f"no TE mode confined in the rib (core power fractions {core_power})")
    (Et, Ez) = mode.basis.interpolate(mode.E)
    E2 = np.abs(Et.value[0]) ** 2 + np.abs(Et.value[1]) ** 2 + np.abs(Ez.value) ** 2
    X = mode.basis.global_coordinates().value
    dx = mode.basis.dx
    eps_q = mode.basis_epsilon_r.interpolate(mode.epsilon_r).value.real
    is_si = eps_q > (n_si ** 2 + n_ox ** 2) / 2
    n_q = np.sqrt(eps_q)
    dndt = np.where(is_si, dn_si, dn_ox)
    w_obs = (n_q * dndt * E2 * dx).ravel()
    w_src = (E2 * dx * is_si).ravel()
    p_core = float(np.real(mode.calculate_power(elements="core")))
    info = {"method": "femwell", "bent": bool(cfg.mode_bent), "radius_um": R if cfg.mode_bent else None,
            "n_eff": float(mode.n_eff.real), "te_fraction": float(mode.te_fraction), "power_fraction_core": p_core,
            "mesh_res_um": res_um, "bin_um": bin_um, "lambda_um": lam_um, "n_si": n_si, "n_sio2": n_ox,
            "si_obs_weight_fraction": float(w_obs[is_si.ravel()].sum() / w_obs.sum())}
    r = R + X[0].ravel()
    z = X[1].ravel()
    return _bin_points(r, z, w_obs, w_src, bin_um, info)


# observers at a distance
# Points of a victim annulus whose centre is at distance d (um) from the source axis.
# the victim is given by its cross-section points (r_p, z_p), um, measured from the victim centre, with weights w_p.
# each point is swept around the victim centre at nphi angles phi.
# returns the axisymmetric coordinates (rho, z) about the source axis, rho = sqrt(d^2 + r_p^2 + 2 d r_p cos phi), and the volume weights w_p r_p.
def _annulus_points(r_p, z_p, w_p, d: float, nphi: int = 24):
    phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    rho = np.sqrt(d ** 2 + r_p[:, None] ** 2 + 2 * d * r_p[:, None] * np.cos(phi[None, :]))
    zz = np.broadcast_to(z_p[:, None], rho.shape)
    ww = np.broadcast_to((w_p * r_p)[:, None], rho.shape)
    return np.vstack([rho.ravel(), zz.ravel()]), ww.ravel()


# Midpoints (r, z) of an nr x nz grid on each heater rect, um, with their area weights, um^2.
def _heater_section_points(cfg: ThermalConfig, nr: int = 5, nz: int = 3):
    rs, zs, ws = [], [], []
    for (r0, r1, z0, z1, _m) in cfg.heater_rects():
        rr = r0 + (np.arange(nr) + 0.5) / nr * (r1 - r0)
        zz = z0 + (np.arange(nz) + 0.5) / nz * (z1 - z0)
        R_, Z_ = np.meshgrid(rr, zz, indexing="ij")
        rs.append(R_.ravel())
        zs.append(Z_.ravel())
        ws.append(np.full(R_.size, (r1 - r0) * (z1 - z0) / R_.size))
    return np.concatenate(rs), np.concatenate(zs), np.concatenate(ws)


# Disk of radius a (um) at height z (um), centred at distance d (um) from the source axis.
# returns the axisymmetric coordinates (rho, z) of a polar grid on the disk, and weights proportional to the area element r dr dtheta (r only - dr and dtheta are uniform, and point_vector normalizes the weights).
def _disk_points(d: float, a: float, z: float, nr: int = 4, nth: int = 16):
    rr = (np.arange(nr) + 0.5) / nr * a
    th = (np.arange(nth) + 0.5) * 2 * np.pi / nth
    R_, T_ = np.meshgrid(rr, th, indexing="ij")
    x = d + R_ * np.cos(T_)
    y = R_ * np.sin(T_)
    rho = np.sqrt(x ** 2 + y ** 2)
    return np.vstack([rho.ravel(), np.full(rho.size, z)]), R_.ravel()


# return (pts, wts) for observer obs at centre distance d in um from the source axis.
# ring observers average a victim annulus.
# monitor_pd and temp_sensor average disks at film level.
# pts has shape (2, N) in um.
# wts has shape (N,) and point_vector normalizes it.
# cross terms assume a radially symmetric source field and use centre distances greater than twice the ring radius.
def observer_points(cfg: ThermalConfig, obs: str, d: float, mw_coarse: ModeWeight):
    if obs == "ring_mode_weighted":
        return _annulus_points(mw_coarse.r, mw_coarse.z, mw_coarse.w_obs, d)
    if obs == "heater_resistor":
        r, z, w = _heater_section_points(cfg)
        return _annulus_points(r, z, w, d)
    if obs == "monitor_pd":
        return _disk_points(d, cfg.pd_radius_um, cfg.film_thick_um / 2)
    if obs == "temp_sensor":
        return _disk_points(d, cfg.sensor_radius_um, cfg.film_thick_um / 2)
    raise KeyError(obs)


# Distance between sites a and b, um, from their offsets to the ring centre (b None - the ring centre itself).
def _site_dist(cfg: ThermalConfig, a: str, b: str | None) -> float:
    oa = np.array(cfg.site_offsets_um[a], float)
    ob = np.zeros(2) if b is None else np.array(cfg.site_offsets_um[b], float)
    return float(np.hypot(*(oa - ob)))


# model builders
# a FEM with 1 W source columns B and temperature-average observer rows C.
# B has shape (n_free, S).
# C has shape (O, n_free).
# their transfer matrix C (K + s M)^-1 B is in K/W.
# keys identify rows - ("self", observer) for the ring model, ("self", source, observer) for site sources, and ("cross", observer, d_um) at another centre.
# d_um is source-centre to observer-centre distance in um.
# ring channels use the ring centre.
# site channels use their own site centre.
@dataclass
class ModelSet:
    name: str               # "ring" (model A) or "site" (model B)
    fem: AxisymFEM
    sources: list           # source names, one per column of B
    B: np.ndarray           # (n_free, S) source columns, each a 1 W source
    keys: list              # one key per row of C
    C: np.ndarray           # (O, n_free) observer rows, each a weighted average
    info: dict              # mesh size record for the sidecar

    # Row of C for an observer key.
    def row(self, key) -> int:
        return self.keys.index(key)


# Model A - one ring at the origin with the sources heater, waveguide_absorption and junction.
# mw - the mode weight (source and own-ring observer).
# mw_coarse - its coarse copy (victim-ring observers).
# cross_r - centre distances of the cross rows, um.
# t_k - material temperature, K (default cfg.t_k).
# bc - bottom boundary condition (default cfg.bottom_bc).
def build_ring_model(cfg: ThermalConfig, scale: float, mw: ModeWeight, mw_coarse: ModeWeight,
                     cross_r=CROSS_R_UM, t_k: float | None = None, bc: str | None = None) -> ModelSet:
    rects = ring_geometry(cfg)
    # junction heat - the slab within contact_offset of the rib edges (same material, split regions)
    R, w, ts, contact_um = cfg.radius_um, cfg.rib_width_um, cfg.slab_thick_um, cfg.contact_offset_um
    rects += [Rect("jslab_in", R - w / 2 - contact_um, R - w / 2, 0.0, ts, "si_slab", 2),
              Rect("jslab_out", R + w / 2, R + w / 2 + contact_um, 0.0, ts, "si_slab", 2)]
    spec = mesh_spec_for(cfg, rects, scale, "ring")
    p, t, reg = mesh_axisym(rects, spec)
    fem = AxisymFEM(p, t, reg, rects, material_table(cfg, t_k), cfg.z_bot, bc or cfg.bottom_bc,
                    cfg.h_bottom_w_per_m2_k)
    heater_regions = {r.name: 1.0 for r in rects if r.name.startswith("heater")}
    b_heater = fem.region_vector(heater_regions)
    b_absorption = fem.point_vector(np.vstack([mw.r, mw.z]), mw.w_src * mw.r)
    # junction heat density ~ 1/t^2 (t - local Si thickness) - the lateral current I through a section of thickness t has J ~ I/t, so the Joule density J^2 rho ~ 1/t^2
    b_junction = fem.region_vector({"jslab_in": 1.0 / cfg.slab_thick_um ** 2,
                                    "jslab_out": 1.0 / cfg.slab_thick_um ** 2,
                                    "rib": 1.0 / cfg.film_thick_um ** 2})
    B = np.column_stack([fem.restrict(b) for b in (b_heater, b_absorption, b_junction)])
    keys, rows = [], []
    rows.append(fem.point_vector(np.vstack([mw.r, mw.z]), mw.w_obs * mw.r))
    keys.append(("self", "ring_mode_weighted"))
    rows.append(fem.region_vector(heater_regions))
    keys.append(("self", "heater_resistor"))
    for o in ("monitor_pd", "temp_sensor"):
        rows.append(fem.point_vector(*observer_points(cfg, o, _site_dist(cfg, o, None), mw_coarse)))
        keys.append(("self", o))
    for d in cross_r:
        for o in OBSERVERS:
            rows.append(fem.point_vector(*observer_points(cfg, o, d, mw_coarse)))
            keys.append(("cross", o, float(d)))
    C = np.vstack([fem.restrict(r) for r in rows])
    info = {"nodes": int(fem.mesh.nvertices), "elements": int(fem.mesh.nelements), "dofs": int(fem.n),
            "scale": scale, "h_core_um": spec.h_core * scale, "element": "P2 triangle, axisymmetric"}
    return ModelSet("ring", fem, list(RING_SOURCES), B, keys, C, info)


# Model B - the driver and aggressor disks at the origin, in the plain stack.
# the aggressor column heats the whole disk of aggressor_radius_um (the inner "drv" disk and the outer "agg" annulus).
# Its own-site rows sit at the site distances of site_offsets_um.
def build_site_model(cfg: ThermalConfig, scale: float, mw_coarse: ModeWeight, cross_r=CROSS_R_UM,
                     t_k: float | None = None, bc: str | None = None) -> ModelSet:
    rects = site_geometry(cfg)
    spec = mesh_spec_for(cfg, rects, scale, "site")
    p, t, reg = mesh_axisym(rects, spec)
    fem = AxisymFEM(p, t, reg, rects, material_table(cfg, t_k), cfg.z_bot, bc or cfg.bottom_bc,
                    cfg.h_bottom_w_per_m2_k)
    b_drv = fem.region_vector({"drv": 1.0})
    b_agg = fem.region_vector({"drv": 1.0, "agg": 1.0})
    B = np.column_stack([fem.restrict(b_drv), fem.restrict(b_agg)])
    keys, rows = [], []
    for src in SITE_SOURCES:
        for o in OBSERVERS:
            other = None if o in ("ring_mode_weighted", "heater_resistor") else o
            d = _site_dist(cfg, src, other)
            rows.append(fem.point_vector(*observer_points(cfg, o, d, mw_coarse)))
            keys.append(("self", src, o))
    for d in cross_r:
        for o in OBSERVERS:
            rows.append(fem.point_vector(*observer_points(cfg, o, d, mw_coarse)))
            keys.append(("cross", o, float(d)))
    C = np.vstack([fem.restrict(r) for r in rows])
    info = {"nodes": int(fem.mesh.nvertices), "elements": int(fem.mesh.nelements), "dofs": int(fem.n),
            "scale": scale, "element": "P2 triangle, axisymmetric"}
    return ModelSet("site", fem, list(SITE_SOURCES), B, keys, C, info)


# return (source index, observer index, distance, row, column) for each valid model pair.
# source and observer indices use SOURCES and OBSERVERS.
# distance is in um, or None for a self pair.
# row indexes C and column indexes B.
# site self rows apply only to their named source.
def pair_list(ms: ModelSet):
    pairs = []
    for column, src in enumerate(ms.sources):
        source_index = SOURCES.index(src)
        for row, key in enumerate(ms.keys):
            if key[0] == "self":
                if ms.name == "site" and key[1] != src:
                    continue
                observer_index = OBSERVERS.index(key[-1])
                pairs.append((source_index, observer_index, None, row, column))
            else:
                pairs.append((source_index, OBSERVERS.index(key[1]), key[2], row, column))
    return pairs


# Foster fit and verification against the full FEM
F_FIT_HZ = np.logspace(-3, 9.5, 126)    # frequency samples of the fit (from the Krylov ROM), Hz
T_FIT_S = np.logspace(-10, 1, 111)      # step-response samples of the fit, s
# frequencies of the exact full-FEM check, Hz
F_VER_HZ = np.array([0.0, 0.1, 1.0, 10.0, 100.0, 1e3, 3e3, 1e4, 3e4, 1e5, 2e5, 5e5, 1e6, 3e6, 1e7, 1e8])
# non-collocated pairs (every pair except a ring source to ring_mode_weighted or heater_resistor of the same ring) -
# the frequency check counts only where |H| >= 1e-3 |H(0)| (-60 dB)
NONCOLLOCATED_BAND_FLOOR = 1e-3
# residue conditioning bounds, max_k |r_k| / |H(0)| - self pairs are nearly driving-point (little cancellation needed) - non-collocated cross pairs carry a diffusion delay that real poles can only build from mixed-sign residues
CANCEL_SELF, CANCEL_CROSS = 8.0, 25.0


# the common-pole Foster fit of every pair - the arrays of the thermal_rom/1 artefact.
# _fit_from_responses also attaches _roms and _dcs (the Krylov ROMs and the exact DC gains, which `verify` uses) and _meta (the flattened pair list).
@dataclass
class FitResult:
    taus: np.ndarray        # (K,) shared time constants, s, slowest first
    self_res: np.ndarray    # (S, O, K) residues of the self pairs, K/W
    cross_res: np.ndarray   # (S, O, D, K) residues of the cross pairs at cross_r, K/W
    dc_self: np.ndarray     # (S, O) exact FEM DC gains, K/W
    dc_cross: np.ndarray    # (S, O, D) exact FEM DC gains, K/W
    cross_r: np.ndarray     # (D,) centre distances, um
    validation: dict
    fit_info: dict


# flatten model pairs into fit data without changing their iteration order.
# return metadata (model, source, observer, distance, row, column), complex frequency responses with shape (n_pairs, len(F_FIT_HZ)), step responses with shape (n_pairs, len(T_FIT_S)), and exact DC gains with shape (n_pairs,).
# all response values are in K/W.
def _responses(models: list, roms: dict, dcs: dict):
    meta, Hf, Yt, dc = [], [], [], []
    for ms in models:
        fm = roms[ms.name]
        H = fm.freq(F_FIT_HZ)
        Y = fm.step(T_FIT_S)
        for (s, o, d, i, j) in pair_list(ms):
            meta.append((ms.name, s, o, d, i, j))
            Hf.append(H[i, j])
            Yt.append(Y[i, j])
            dc.append(dcs[ms.name][i, j])
    return meta, np.array(Hf), np.array(Yt), np.array(dc)


# Krylov ROM and exact DC gains of each model (the ROM supplies the dense fit data).
# returns (roms, dcs, rom_info), dicts keyed by model name.
def build_roms(models: list, per_decade: float = 3.0):
    roms, dcs, rom_info = {}, {}, {}
    for ms in models:
        t0 = time.time()
        roms[ms.name] = ms.fem.krylov_modal(ms.B, ms.C, per_decade=per_decade)
        dcs[ms.name] = ms.fem.dc(ms.B, ms.C)
        ms.fem.release()
        rom_dc = roms[ms.name].dc
        rom_info[ms.name] = dict(roms[ms.name].meta, seconds=round(time.time() - t0, 1),
                                 dc_rel_err_max=float(np.max(np.abs(rom_dc - dcs[ms.name]) / np.abs(dcs[ms.name]))))
        log(f"ROM {ms.name}: order {roms[ms.name].taus.size}, {rom_info[ms.name]['seconds']} s")
    return roms, dcs, rom_info


# fit one shared set of Foster poles to every source-observer pair.
# build a Krylov ROM per model unless roms supplies the (roms, dcs, rom_info) tuple from build_roms.
# n_poles starts the fit across tau_min to tau_max in s.
# polish uses self pairs and cross distances polish_d in um.
# min_ratio limits the ratio of adjacent time constants.
# return a FitResult.
def fit_models(models: list, n_poles: int = 20, tau_min: float = 3e-9, tau_max: float = 3.0, per_decade: float = 3.0,
               polish: bool = True, cross_r=CROSS_R_UM, polish_d=(20.0, 50.0, 100.0, 300.0, 1000.0),
               min_ratio: float = 1.5, roms=None) -> FitResult:
    if roms is not None:
        roms, dcs, rom_info = roms
        meta, Hf, Yt, dc = _responses(models, roms, dcs)
        return _fit_from_responses(models, roms, dcs, rom_info, meta, Hf, Yt, dc, n_poles, tau_min, tau_max, polish,
                                   cross_r, polish_d, min_ratio)
    roms, dcs, rom_info = {}, {}, {}
    for ms in models:
        t0 = time.time()
        roms[ms.name] = ms.fem.krylov_modal(ms.B, ms.C, per_decade=per_decade)
        dcs[ms.name] = ms.fem.dc(ms.B, ms.C)
        ms.fem.release()
        rom_dc = roms[ms.name].dc
        rom_info[ms.name] = dict(roms[ms.name].meta, seconds=round(time.time() - t0, 1),
                                 dc_rel_err_max=float(np.max(np.abs(rom_dc - dcs[ms.name]) / np.abs(dcs[ms.name]))))
        log(f"ROM {ms.name}: order {roms[ms.name].taus.size}, {rom_info[ms.name]['seconds']} s")
    meta, Hf, Yt, dc = _responses(models, roms, dcs)
    return _fit_from_responses(models, roms, dcs, rom_info, meta, Hf, Yt, dc, n_poles, tau_min, tau_max, polish,
                               cross_r, polish_d, min_ratio)


# the common-pole fit of the flattened responses (see `fit_models`), sorted back into a FitResult.
def _fit_from_responses(models, roms, dcs, rom_info, meta, Hf, Yt, dc, n_poles, tau_min, tau_max, polish, cross_r,
                        polish_d, min_ratio) -> FitResult:
    polish_rows = [k for k, m in enumerate(meta) if m[3] is None or m[3] in polish_d]
    # driving-point pairs (source weight = observer weight, or nearly - the absorption density and the resonance weight differ only by the ~1 % oxide share) have positive modal residues - fit them non-negative
    driving_point = {(SOURCES.index("heater"), OBSERVERS.index("heater_resistor")),
                     (SOURCES.index("waveguide_absorption"), OBSERVERS.index("ring_mode_weighted"))}
    nonneg = np.array([m[3] is None and (m[1], m[2]) in driving_point for m in meta])
    taus, res, info = mor.fit_common_foster(F_FIT_HZ, Hf, T_FIT_S, Yt, dc, n_poles, tau_min, tau_max,
                                            polish_idx=polish_rows, polish=polish, nonneg=nonneg, min_ratio=min_ratio,
                                            log=log)
    info["nonneg_pairs"] = [f"{SOURCES[s]}->{OBSERVERS[o]}" for (s, o) in sorted(driving_point)]
    # residue cancellation - max_k |r_k| / |H(0)|.
    # large values mean large residues of opposite sign that cancel
    cancel = np.abs(res).max(axis=1) / np.abs(dc)
    info["residue_cancellation"] = {
        "definition": "max_k |r_k| / |H(0)| per pair (1 = no cancellation)",
        "max_self": float(max(c for c, m in zip(cancel, meta) if m[3] is None)),
        "max_cross": float(max((c for c, m in zip(cancel, meta) if m[3] is not None), default=0.0)),
        "max_cross_d_le_300um": float(max((c for c, m in zip(cancel, meta) if m[3] is not None and m[3] <= 300),
                                          default=0.0))}
    K = taus.size
    D = len(cross_r)
    self_res = np.zeros((len(SOURCES), len(OBSERVERS), K))
    cross_res = np.zeros((len(SOURCES), len(OBSERVERS), D, K))
    dc_self = np.zeros((len(SOURCES), len(OBSERVERS)))
    dc_cross = np.zeros((len(SOURCES), len(OBSERVERS), D))
    for k, (mname, s, o, d, i, j) in enumerate(meta):
        if d is None:
            self_res[s, o] = res[k]
            dc_self[s, o] = dc[k]
        else:
            di = list(cross_r).index(d)
            cross_res[s, o, di] = res[k]
            dc_cross[s, o, di] = dc[k]
    info.update({"roms": rom_info, "n_pairs": len(meta), "n_polish_pairs": len(polish_rows),
                 "f_fit_hz": [float(F_FIT_HZ[0]), float(F_FIT_HZ[-1]), int(F_FIT_HZ.size)],
                 "t_fit_s": [float(T_FIT_S[0]), float(T_FIT_S[-1]), int(T_FIT_S.size)]})
    fr = FitResult(taus, self_res, cross_res, dc_self, dc_cross, np.asarray(cross_r, float), {}, info)
    fr._roms, fr._dcs, fr._meta = roms, dcs, meta
    return fr


# the fitted Foster model of one pair (d None - the self pair).
def _pair_model(fr: FitResult, s: int, o: int, d) -> mor.Foster:
    if d is None:
        return mor.Foster(fr.taus, fr.self_res[s, o])
    return mor.Foster(fr.taus, fr.cross_res[s, o, list(fr.cross_r).index(d)])


# True for a ring source to a ring observer of the same ring.
# these pairs get the full-band frequency check.
def _collocated(s: int, o: int, d) -> bool:
    return d is None and SOURCES[s] in RING_SOURCES and OBSERVERS[o] in ("ring_mode_weighted", "heater_resistor")


# compute full-FEM frequency responses and optional TR-BDF2 step responses.
# frequency samples use F_VER_HZ.
# dt0 and t_end are in s.
# each model's record contains Hex with shape (O, S, F), and, when time_check is true, tt in s and Y with shape (O, S, T) in K/W.
# step_error_estimate repeats time stepping with twice the step size.
# one third of the response difference estimates the fine-grid error for this second-order scheme, normalized by the DC gain.
def reference_data(models: list, n_per_level: int = 40, dt0: float = 0.25e-9, t_end: float = 2e-2,
                   step_error_estimate: bool = True, time_check: bool = True) -> dict:
    ref = {}
    for ms in models:
        t0 = time.time()
        d = {"Hex": ms.fem.freq(ms.B, ms.C, F_VER_HZ), "freq_seconds": round(time.time() - t0, 1)}
        if time_check:
            t0 = time.time()
            tt, Y = ms.fem.step(ms.B, ms.C, dt0=dt0, n_per_level=n_per_level, t_end=t_end)
            err = None
            if step_error_estimate:
                tt2, Y2 = ms.fem.step(ms.B, ms.C, dt0=2 * dt0, n_per_level=n_per_level // 2, t_end=t_end)
                Yi = np.array([[np.interp(np.log(tt[1:]), np.log(tt2[1:]), Y2[i, j, 1:])
                                for j in range(Y.shape[1])] for i in range(Y.shape[0])])
                m = (tt[1:] >= 1e-8) & (tt[1:] <= 1e-2)
                dcm = ms.fem.dc(ms.B, ms.C)
                ms.fem.release()
                err = float(np.max(np.abs(Yi[..., m] - Y[..., 1:][..., m]) / np.abs(dcm[..., None]))) / 3.0
            d.update(tt=tt, Y=Y, disc_err=err, n_steps=int(tt.size - 1), step_seconds=round(time.time() - t0, 1))
            log(f"FEM time stepping {ms.name}: {tt.size - 1} steps, {d['step_seconds']} s, discretization error ~ "
                f"{err}")
        ref[ms.name] = d
    return ref


# Errors of the common-pole Foster model against the FULL FEM - exact frequency solves and TR-BDF2 time stepping.
# Frequency - |dB| and |deg| from DC to 1 MHz (collocated self pairs over the whole band. non-collocated pairs only where |H| >= NONCOLLOCATED_BAND_FLOOR |H(0)|).
# Time - max |dy| / y(inf) over 10 ns .. 10 ms.
# the summaries
# (self, nearest neighbour at the pitch, all pairs) pass when they are below the thresholds of the ROM accuracy rule (docs/ARCHITECTURE.md, '5.3 Thermal ROM') - < 2 % of the steady state in time, < 0.3 dB and < 3 deg.
def verify(fr: FitResult, models: list, pitch_um: float, time_check: bool = True, n_per_level: int = 40,
           dt0: float = 0.25e-9, t_end: float = 2e-2, step_error_estimate: bool = True, ref: dict | None = None) -> dict:
    out = {"pitch_um": pitch_um, "f_ver_hz": F_VER_HZ.tolist(), "nn_band_floor": NONCOLLOCATED_BAND_FLOOR,
           "time_window_s": [1e-8, 1e-2]}
    fv = F_VER_HZ[F_VER_HZ <= 1e6]
    per_pair = []
    rom_err = {}
    if ref is None:
        ref = reference_data(models, n_per_level, dt0, t_end, step_error_estimate, time_check)
    for ms in models:
        ref_m = ref[ms.name]
        Hex = ref_m["Hex"]
        Hrom = fr._roms[ms.name].freq(F_VER_HZ)
        dc = fr._dcs[ms.name][:, :, None]
        rel = np.abs(Hrom - Hex) / np.abs(dc)
        rom_err[ms.name] = {"max_abs_err_frac_of_dc": float(rel.max()), "seconds": ref_m["freq_seconds"]}
        if time_check:
            tt, Y = ref_m["tt"], ref_m["Y"]
            rom_err[ms.name]["fem_time_steps"] = ref_m["n_steps"]
            rom_err[ms.name]["fem_step_seconds"] = ref_m["step_seconds"]
            rom_err[ms.name]["fem_time_discretization_err_frac_of_dc"] = ref_m["disc_err"]
        for (s, o, d, i, j) in pair_list(ms):
            fm = _pair_model(fr, s, o, d)
            dc0 = fr._dcs[ms.name][i, j]
            collocated = _collocated(s, o, d)
            mask_f = F_VER_HZ <= 1e6
            db, deg, fmax = mor.freq_errors(fm, F_VER_HZ[mask_f], Hex[i, j, mask_f],
                                            band_floor=None if collocated else NONCOLLOCATED_BAND_FLOOR, dc_ref=dc0)
            rec = {"model": ms.name, "source": SOURCES[s], "observer": OBSERVERS[o], "d_um": d,
                   "dc_k_per_w": float(dc0), "freq_db": float(db), "freq_deg": float(deg),
                   "freq_band_max_hz": float(fmax), "collocated": collocated}
            if time_check:
                rec["time_err"] = float(mor.time_errors(fm, tt, Y[i, j], dc0)[()])
            per_pair.append(rec)
    out["rom_vs_fem"] = rom_err

    # Worst errors (and worst pairs) over the pair records selected by `sel`.
    def summ(sel):
        rs = [r for r in per_pair if sel(r)]
        d = {"n_pairs": len(rs), "max_db": max(r["freq_db"] for r in rs), "max_deg": max(r["freq_deg"] for r in rs)}
        if time_check:
            d["max_time_err_frac_of_dc"] = max(r["time_err"] for r in rs)
            worst = max(rs, key=lambda r: r["time_err"])
            d["worst_time_pair"] = f"{worst['source']}->{worst['observer']}@{worst['d_um']}"
        worst = max(rs, key=lambda r: r["freq_deg"])
        d["worst_phase_pair"] = f"{worst['source']}->{worst['observer']}@{worst['d_um']}"
        return d

    pitch = min(fr.cross_r, key=lambda x: abs(x - pitch_um))
    out["self"] = summ(lambda r: r["d_um"] is None)
    out["self_collocated"] = summ(lambda r: r["collocated"])
    out["nearest_neighbour"] = summ(lambda r: r["d_um"] == pitch)
    out["nearest_neighbour"]["d_um"] = float(pitch)
    out["all_pairs"] = summ(lambda r: True)
    out["key_pairs"] = [r for r in per_pair if (r["d_um"] is None or r["d_um"] == pitch)
                        and r["source"] in ("heater", "waveguide_absorption", "aggressor")]
    thr_time, thr_db, thr_deg = 0.02, 0.3, 3.0
    out["thresholds"] = {"time_err_frac_of_dc": thr_time, "db": thr_db, "deg": thr_deg}
    ok = lambda d: (d["max_db"] < thr_db and d["max_deg"] < thr_deg  # noqa: E731
                    and (not time_check or d["max_time_err_frac_of_dc"] < thr_time))
    out["pass_self"] = bool(ok(out["self"]))
    out["pass_nearest_neighbour"] = bool(ok(out["nearest_neighbour"]))
    out["pass_all_pairs"] = bool(ok(out["all_pairs"]))
    # flat keys that mrm.plant.thermal.io_load_rom reads - the worst of the self and nearest-neighbour terms.
    # superposition_rel_err is filled in by the 3-D stage (the 8-ring bank).
    self_and_nn = [out["self"], out["nearest_neighbour"]]
    out["step_max_rel_err"] = max(d.get("max_time_err_frac_of_dc", np.nan) for d in self_and_nn)
    out["freq_max_db_err"] = max(d["max_db"] for d in self_and_nn)
    out["freq_max_deg_err"] = max(d["max_deg"] for d in self_and_nn)
    out["superposition_rel_err"] = None
    out["_per_pair"] = per_pair
    return out


# mesh convergence
CONV_CROSS = (50.0, 300.0)      # cross distances (um) whose DC gain the convergence study also tracks


# Scalar outputs tracked by the mesh-convergence study and the Jacobians (DC gains in K/mW, times in s).
# t63 and t10 - the times at which a step response reaches 63 % and 10 % of its DC value.
# xt - crosstalk to the ring at the cross distance nearest pitch_um.
def key_metrics(ring_model: ModelSet, site_model: ModelSet | None, pitch_um: float, per_decade: float = 2.0) -> dict:
    dc_ring = ring_model.fem.dc(ring_model.B, ring_model.C)
    ring_model.fem.release()
    rom = ring_model.fem.krylov_modal(ring_model.B, ring_model.C, per_decade=per_decade)
    t63 = rom.t_frac()
    t10 = rom.t_frac(0.1)
    col_heater, col_wg, col_junction = 0, 1, 2          # source columns of the ring model (RING_SOURCES order)
    row_ring, row_heater = ring_model.row(("self", "ring_mode_weighted")), ring_model.row(("self", "heater_resistor"))
    d_pitch = min([k[2] for k in ring_model.keys if k[0] == "cross"], key=lambda x: abs(x - pitch_um))
    row_xt = ring_model.row(("cross", "ring_mode_weighted", d_pitch))
    metrics = {"z_heater_ring_k_per_mw": dc_ring[row_ring, col_heater] * 1e-3,
               "z_heater_heater_k_per_mw": dc_ring[row_heater, col_heater] * 1e-3,
               "z_opt_ring_k_per_mw": dc_ring[row_ring, col_wg] * 1e-3,
               "z_junction_ring_k_per_mw": dc_ring[row_ring, col_junction] * 1e-3,
               "z_heater_pd_k_per_mw": dc_ring[ring_model.row(("self", "monitor_pd")), col_heater] * 1e-3,
               "xt_frac_at_pitch": dc_ring[row_xt, col_heater] / dc_ring[row_ring, col_heater],
               "t63_heater_ring_s": t63[row_ring, col_heater], "t63_opt_ring_s": t63[row_ring, col_wg],
               "t63_heater_heater_s": t63[row_heater, col_heater],
               "t10_opt_ring_s": t10[row_ring, col_wg], "t63_xt_at_pitch_s": t63[row_xt, col_heater]}
    for dd in CONV_CROSS:
        key = ("cross", "ring_mode_weighted", dd)
        if key in ring_model.keys:
            metrics[f"z_heater_ring_at_{int(dd)}um_k_per_mw"] = dc_ring[ring_model.row(key), col_heater] * 1e-3
    if site_model is not None:
        dc_site = site_model.fem.dc(site_model.B, site_model.C)
        site_model.fem.release()
        metrics["z_driver_ring_k_per_mw"] = (
            dc_site[site_model.row(("self", "driver", "ring_mode_weighted")), 0] * 1e-3)
        metrics["z_aggressor_ring_k_per_mw"] = (
            dc_site[site_model.row(("self", "aggressor", "ring_mode_weighted")), 1] * 1e-3)
    return {k: float(v) for k, v in metrics.items()}


# estimate mesh error from the last three coarse-to-fine samples at refinement ratio ratio.
# infer the order p from successive changes, then clamp p to [1, 6] for extrapolation.
# gci_rel is the relative error estimate times a safety factor of 1.25.
# zero or non-finite final changes return without gci_rel.
# convergence_study supplies that field for its tracked metrics.
def richardson(values, ratio: float) -> dict:
    samples = np.asarray(values, float)
    coarse, medium, fine = samples[-3:]
    coarse_change, fine_change = medium - coarse, fine - medium
    out = {"values": samples.tolist()}
    if fine_change == 0 or not np.isfinite(fine_change):
        out.update(order=None, extrapolated=float(fine), rel_err_est=0.0)
        return out
    change_ratio = coarse_change / fine_change
    if change_ratio > 1.0 + 1e-9:
        order = float(np.log(change_ratio) / np.log(ratio))
        bounded_order = min(max(order, 1.0), 6.0)
        extrapolated = fine + fine_change / (ratio ** bounded_order - 1.0)
        out.update(order=order, extrapolated=float(extrapolated),
                   rel_err_est=float(abs(fine - extrapolated) / abs(extrapolated)),
                   method="richardson")
    else:
        # oscillatory or stalled convergence - take the larger of the last two changes as the error (conservative)
        out.update(order=None, extrapolated=float(fine),
                   rel_err_est=float(max(abs(fine_change), abs(coarse_change)) / abs(fine)),
                   method="last-change")
    out["gci_rel"] = 1.25 * out["rel_err_est"]
    return out


# Key metrics at every mesh level `scales` (the production models `prod` are reused at prod_scale).
# returns the levels, a Richardson estimate per metric (the error of the production level against the extrapolated value) and, with three or more levels, the conservative bound of `conservative_mesh_bound`.
def convergence_study(cfg: ThermalConfig, mw: ModeWeight, mw_coarse: ModeWeight, scales, prod: tuple | None = None,
                      prod_scale: float | None = None) -> dict:
    levels = []
    for i, s in enumerate(scales):
        t0 = time.time()
        if prod is not None and prod_scale is not None and abs(s - prod_scale) < 1e-9:
            ring_model, site_model = prod
        else:
            ring_model = build_ring_model(cfg, s, mw, mw_coarse, cross_r=sorted(set(CONV_CROSS + (cfg.pitch_um,))))
            site_model = build_site_model(cfg, s, mw_coarse, cross_r=(cfg.pitch_um,))
        metrics = key_metrics(ring_model, site_model, cfg.pitch_um)
        levels.append({"scale": s, "h_core_um": 0.05 * s, "dofs_ring": ring_model.fem.n,
                       "dofs_site": site_model.fem.n, **metrics, "seconds": round(time.time() - t0, 1)})
        log(f"convergence level {s}: dofs {ring_model.fem.n}/{site_model.fem.n}, "
            f"Z_hr {metrics['z_heater_ring_k_per_mw']:.5f} K/mW, t63 {metrics['t63_heater_ring_s']:.4e} s")
    ratio = scales[0] / scales[1]
    est = {}
    i_prod = len(scales) - 1 if prod_scale is None else int(np.argmin(np.abs(np.array(scales) - prod_scale)))
    if len(scales) >= 3:
        for k in levels[0]:
            if k in ("scale", "h_core_um", "dofs_ring", "dofs_site", "seconds"):
                continue
            rich = richardson([lv[k] for lv in levels], ratio)
            # error of the PRODUCTION level against the extrapolated value
            f_prod = levels[i_prod][k]
            rich["production_value"] = f_prod
            rich["rel_err_est"] = float(max(abs(f_prod - rich["extrapolated"]) / abs(rich["extrapolated"]),
                                            rich["rel_err_est"] if i_prod == len(scales) - 1 else 0.0))
            rich["gci_rel"] = 1.25 * rich["rel_err_est"]
            est[k] = rich
    worst = max(est.items(), key=lambda kv: kv[1]["rel_err_est"]) if est else (None, {"rel_err_est": None})
    out = {"levels": levels, "refinement_ratio": ratio, "richardson": est, "production_scale": scales[i_prod],
           "max_rel_err_est": worst[1]["rel_err_est"], "worst_metric": worst[0],
           "note": "rel_err_est is |f(production level) - f(Richardson extrapolation)| / |f_extrapolated| from the "
                   "last three levels (or the last change when convergence is not monotone)"}
    if est:
        out["conservative_bound"] = conservative_mesh_bound(out)
    return out


MESH_NOISE_REL = 1e-4      # level-to-level changes below this are gmsh re-meshing noise (4-level studies)


# bound production-mesh error from stored convergence levels without a solver.
# normalize successive changes by the absolute production value.
# if the last two changes have the same sign and shrink above noise, sum their geometric tail.
# add the change already seen between the production and finest levels.
# otherwise use the largest of those three changes.
# never report less than the Richardson estimate.
# Richardson clamps the observed order to at least one, which can understate error when convergence is slower.
# noise is a relative change threshold.
def conservative_mesh_bound(conv: dict, noise: float = MESH_NOISE_REL) -> dict:
    levels = conv["levels"]
    scales = [lv["scale"] for lv in levels]
    i_prod = int(np.argmin(np.abs(np.array(scales) - conv["production_scale"])))
    per_metric = {}
    for k, r in conv["richardson"].items():
        f = np.array([lv[k] for lv in levels], float)
        f_prod_abs = abs(f[i_prod])
        c_prev, c_last = (f[-2] - f[-3]) / f_prod_abs, (f[-1] - f[-2]) / f_prod_abs
        after = (f[-1] - f[i_prod]) / f_prod_abs
        if c_prev * c_last > 0 and abs(c_last) < abs(c_prev) and abs(c_last) > noise:
            q = c_last / c_prev
            b, kind = abs(after + c_last * q / (1 - q)), f"geometric tail, q = {q:.3f}"
        else:
            b, kind = max(abs(c_prev), abs(c_last), abs(after)), "largest of the last two changes"
        per_metric[k] = {"bound": float(max(b, r["rel_err_est"])), "method": kind,
                  "observed_order": r.get("order"), "rel_err_est": r["rel_err_est"]}
    worst = max(per_metric, key=lambda k: per_metric[k]["bound"])
    return {"per_metric": per_metric, "max_bound": per_metric[worst]["bound"], "worst_metric": worst,
            "noise_rel": noise,
            "note": "bound on |f(production) - f(converged)| / |f(production)| from the stored levels: geometric tail "
                    "of the changes when they shrink monotonically above the re-meshing noise, else the largest of "
                    "the last two changes; never below rel_err_est. It exceeds rel_err_est where the observed order "
                    "is < 1 (Richardson clamps the order to >= 1)"}


# diagnostics - measured heater efficiency against the FEM
# Heater tuning-efficiency hypotheses, nm/mW.
# the fsr_* entries are FSR / P_FSR, with the FSR in nm at 1.31 um named
# by the key and P_FSR = 25.45 mW (the G25 60-die median, printed).
# printed_0p44 is the printed 0.44 nm/mW -
# swept_device_0p348 is the swept device at 1.195 V (docs/VALIDATION.md, 'closure-heater-efficiency').
# the keys are saved in the sidecars.
HEATER_EFFICIENCY_NM_PER_MW = {
    "printed_0p44": 0.44,
    "fsr_1p80thz_window_b": 10.30 / 25.45,
    "fsr_1p40thz_window_a": 8.01 / 25.45,
    "fsr_1p53thz_g25_cluster": 8.76 / 25.45,
    "fsr_1p60thz_pdk_size": 9.16 / 25.45,
    "swept_device_0p348": 0.348,
}


# dlambda/dT hypotheses in pm/K at about 25 C, each with its source.
# H_solver comes from the modes artefact of the same film when it exists (else the proxy H_solver_proxy).
def dlambda_dt_hypotheses(film_nm: float) -> dict:
    hyp = {"H86": {"pm_per_k": 85.9, "source": "G26 ~15 GHz/C aside (printed), the required robustness corner"},
           "materials_ceiling": {"pm_per_k": float(materials.dlambda_dt_ceiling_pm_per_k(1.31e-6, 298.15)[0]),
                                 "source": "mrm.materials dlambda_dt_ceiling_pm_per_k (n_eff/n_g = 0.6), 298 K"},
           "bench_62p5": {"pm_per_k": 62.5, "source": "Lightmatter bench equivalence (inferred); imec 62.54"}}
    cand = [OUT_DIR / f"modes_rib{int(film_nm)}.json"] + sorted(
        c for c in OUT_DIR.glob(f"modes_*{int(film_nm)}*.json") if not c.name.endswith(".sidecar.json"))
    cand = [c for c in cand if c.exists()]
    for c in cand:
        try:
            d = json.loads(c.read_text())
            v = d.get("dlambda_dt_pm_per_k") or d.get("data", {}).get("dlambda_dt_pm_per_k")
            tc, val = np.asarray(v["t_c"], float), np.asarray(v["value"], float)
            hyp["H_solver"] = {"pm_per_k": float(np.interp(25.0, tc, val)), "source": f"{c.name} at 25 C",
                               "sha256": sha256_file(c)}
            break
        except Exception:      # noqa: BLE001 - optional input - fall back below
            continue
    if "H_solver" not in hyp:
        hyp["H_solver_proxy"] = {"pm_per_k": 67.5,
                                 "source": "docs/research/06_textbook_audit.md 2.7: femwell 66-69 pm/K at 22 C "
                                           "(400x200 strip); modes artefact not available when this ran"}
    return hyp


# Diagnostic - how far the FEM heater-to-ring gain is from what the measured heater efficiency needs.
# rom_dc_scale = efficiency_measured / (Z_FEM * dlambda/dT), for every pair of a dlambda/dT hypothesis and an efficiency hypothesis.
# 1 means that the FEM reproduces the measurement.
# a value outside [0.5, 2] is flagged (warn).
# Also the heater-to-ring gain (K/mW) each pair requires.
# z_heater_ring_k_per_w - the FEM DC gain, K/W.
def rom_dc_scale(z_heater_ring_k_per_w: float, film_nm: float) -> dict:
    z = z_heater_ring_k_per_w * 1e-3     # K/mW
    hyp = dlambda_dt_hypotheses(film_nm)
    tab = {}
    for hyp_key, hyp_rec in hyp.items():
        for eff_key, eff_nm_per_mw in HEATER_EFFICIENCY_NM_PER_MW.items():
            scale = eff_nm_per_mw * 1e3 / (z * hyp_rec["pm_per_k"])
            tab[f"{hyp_key}|{eff_key}"] = {
                "rom_dc_scale": float(scale),
                "required_z_k_per_mw": float(eff_nm_per_mw * 1e3 / hyp_rec["pm_per_k"]),
                "warn": bool(scale < 0.5 or scale > 2.0)}
    return {"z_fem_heater_ring_k_per_mw": float(z), "dlambda_dt_hypotheses": hyp,
            "efficiency_nm_per_mw": HEATER_EFFICIENCY_NM_PER_MW,
            "table": tab, "definition": "efficiency_measured / (Z_FEM(0) * dlambda/dT)"}


# artefact files
# Python and solver package versions, for the sidecar.
def tool_versions() -> dict:
    import gmsh
    import scipy
    import skfem
    out = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
           "scikit-fem": skfem.__version__, "gmsh": gmsh.__version__}
    for mod in ("femwell", "pyamg", "meshio"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:      # noqa: BLE001
            out[mod] = None
    return out


# SHA-256 hex digest of a file (read in 1 MiB chunks).
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# (npz path, sidecar json path) of the ROM artefact of a family and film (nm).
def artefact_paths(family: str, film_nm: float, out_dir=OUT_DIR):
    out_dir = pathlib.Path(out_dir)
    stem = f"thermal_rom_{family}_{int(film_nm)}"
    return out_dir / f"{stem}.npz", out_dir / f"{stem}.json"


# convert containers and numpy values to JSON-compatible types.
# map non-finite Python floats to None.
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


# write the thermal_rom/1 .npz and its sidecar .json.
# returns both paths.
# the poles are stored fastest first (taus_s increasing).
# if a sidecar already exists, the stage records, the k_temp_scaling and the superposition_* validation keys are kept - they come from the FEM, not from this fit.
def write_artefact(cfg: ThermalConfig, fr: FitResult, sidecar: dict, out_dir=OUT_DIR):
    npz_path, js_path = artefact_paths(cfg.family, cfg.film_nm, out_dir)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    names = list(cfg.site_offsets_um)
    order = np.argsort(fr.taus)            # the runtime reader wants taus_s strictly increasing
    np.savez(npz_path,
             taus_s=fr.taus[order],
             sources=np.array(SOURCES),
             observers=np.array(OBSERVERS),
             self_res=fr.self_res[..., order],
             cross_r_um=fr.cross_r,
             cross_res=fr.cross_res[..., order],
             site_offset_names=np.array(names),
             site_offsets_um=np.array([cfg.site_offsets_um[n] for n in names], float),
             dc_self_k_per_w=fr.dc_self,
             dc_cross_k_per_w=fr.dc_cross,
             family=np.array(cfg.family),
             film_nm=np.array(float(cfg.film_nm)),
             schema=np.array(SCHEMA))
    sidecar = dict(sidecar)
    if js_path.exists():
        # stage results merged earlier do not depend on the Foster fit (they come from the FEM) - keep them
        old = json.loads(js_path.read_text())
        for k in ("stages", "k_temp_scaling"):
            if k in old and k not in sidecar:
                sidecar[k] = old[k]
        # the bank result does not depend on this artefact's fit - keep every superposition_* key (rel_err, note, target, pass), so a re-extraction does not drop the target/pass flags the runtime and the tests read
        for k, v in (old.get("validation") or {}).items():
            if k.startswith("superposition_") and v is not None and sidecar.get("validation", {}).get(k) is None:
                sidecar.setdefault("validation", {})[k] = v
        sidecar["previous_sha256"] = old.get("sha256")
    sidecar["site_offsets_um"] = {n: list(map(float, cfg.site_offsets_um[n])) for n in names}
    sidecar.update({"schema": SCHEMA, "file": npz_path.name, "sha256": sha256_file(npz_path),
                    "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    js_path.write_text(json.dumps(_jsonable(sidecar), indent=1))
    return npz_path, js_path


# Merge a stage result into an existing sidecar (the npz and its sha256 are unchanged).
# section "validation" merges into validation, "top" into the top level, any other name replaces stages.<section>.
# returns False when the sidecar does not exist.
def update_sidecar(family: str, film_nm: float, section: str, payload: dict, out_dir=OUT_DIR) -> bool:
    _, js = artefact_paths(family, film_nm, out_dir)
    if not js.exists():
        return False
    d = json.loads(js.read_text())
    if section == "validation":
        d.setdefault("validation", {}).update(_jsonable(payload))
    elif section == "top":
        d.update(_jsonable(payload))
    else:
        d.setdefault("stages", {})[section] = _jsonable(payload)
    d["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    js.write_text(json.dumps(d, indent=1))
    return True


# load an artefact as a dict of its arrays plus "sidecar".
# raises ValueError if the sha256 does not match.
# this is the same integrity check that the runtime reader makes before it uses an artefact.
def load_rom(family: str, film_nm: float, out_dir=OUT_DIR) -> dict:
    npz, js = artefact_paths(family, film_nm, out_dir)
    side = json.loads(js.read_text())
    if sha256_file(npz) != side["sha256"]:
        raise ValueError(f"{npz.name}: sha256 does not match its sidecar")
    with np.load(npz, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    data["sidecar"] = side
    return data


# extraction driver
# run settings of every stage (the defaults are the production run. quick_options is the test run).
@dataclass
class RunOptions:
    quick: bool = False
    scales: tuple = (2.0, 2.0 / np.sqrt(2), 1.0, 1.0 / np.sqrt(2))   # mesh-convergence levels (MeshSpec.scale)
    n_poles: int = 20                   # poles of the first common-pole fit (the fit ladder adds more)
    prod_scale: float = 1.0             # mesh level of the production models
    per_decade: float = 3.0             # Krylov shifts per decade
    n_per_level: int = 40               # time steps per dt level of the full-FEM step response
    step_error_estimate: bool = True    # second time-stepping run at twice the step (discretization error)
    cross_r: tuple = CROSS_R_UM         # cross distances, um
    polish: bool = True                 # variable-projection polish of the poles
    # 3-D stage mesh sizes at the rings, um.
    # the defaults reproduce the committed crosscheck_3d record (made under the earlier 3 GB cap).
    # Under the 6 GB heavy cap, (0.5, 0.35, 0.25) / 0.25 is estimated to fit (bank ~1.5 M tets, <= 5.4 GB. docs/handoff/extract_thermal.md, "Memory cap").
    h3d_levels: tuple = (0.5, 0.35)
    h3d_bank: float = 0.4

    # the cheap settings of --quick (coarse meshes, few poles and distances, no step-error run).
    @classmethod
    def quick_options(cls) -> "RunOptions":
        return cls(quick=True, scales=(2.5, 2.5 / np.sqrt(2)), prod_scale=2.5 / np.sqrt(2), n_poles=14,
                   per_decade=2.0, n_per_level=12,
                   step_error_estimate=False, cross_r=(20.0, 50.0, 100.0, 300.0, 1000.0, 2000.0), polish=True)


# Saved in the sidecar as rom.taus_note.
TAUS_NOTE = ("taus_vf_s are the vector-fitting poles before the variable-projection polish (rom.varpro) and the "
             "pole separation; the final shared poles are taus_s in the .npz (strictly increasing)")


# Adaptive common-pole fit - try the rungs of `ladder` in order and keep the first one that passes.
# ladder - [(number of poles, minimum pole ratio)].
# a rung passes the accuracy rule when the self and the nearest-neighbour pairs are within < 2 % in time, < 0.3 dB and < 3 deg of the full FEM (verify), and the residues are well conditioned (max |r_k| / |H(0)| <= CANCEL_SELF for self pairs, <= CANCEL_CROSS for cross pairs up to 300 um).
# if no rung passes, the rung with the lowest score is kept.
# the score is the largest ratio of an error or a residue bound to its limit.
# the nearest-neighbour time error is not in it.
# returns (fit, validation, attempts) - the FitResult and the verify() report of the kept rung, and one record per rung tried.
def fit_ladder(models: list, ladder: list, opts: RunOptions, pitch_um: float, ref: dict, roms) -> tuple:
    attempts, best = [], None
    for (n_poles_try, min_ratio_try) in ladder:
        fr_i = fit_models(models, n_poles=n_poles_try, polish=opts.polish, cross_r=opts.cross_r,
                          min_ratio=min_ratio_try, roms=roms)
        val_i = verify(fr_i, models, pitch_um, ref=ref)
        cancel = fr_i.fit_info["residue_cancellation"]
        ok = val_i["pass_self"] and val_i["pass_nearest_neighbour"] and cancel["max_self"] <= CANCEL_SELF and \
            cancel["max_cross_d_le_300um"] <= CANCEL_CROSS
        score = max(val_i["self"]["max_db"] / 0.3, val_i["self"]["max_deg"] / 3.0,
                    val_i["self"]["max_time_err_frac_of_dc"] / 0.02, val_i["nearest_neighbour"]["max_db"] / 0.3,
                    val_i["nearest_neighbour"]["max_deg"] / 3.0, cancel["max_self"] / CANCEL_SELF,
                    cancel["max_cross_d_le_300um"] / CANCEL_CROSS)
        attempts.append({"n_poles": n_poles_try, "min_ratio": min_ratio_try, "pass": bool(ok), "score": float(score),
                         "self": {k: val_i["self"][k] for k in ("max_db", "max_deg", "max_time_err_frac_of_dc")},
                         "nearest_neighbour": {k: val_i["nearest_neighbour"][k] for k in
                                               ("max_db", "max_deg", "max_time_err_frac_of_dc")},
                         "residue_cancellation": cancel})
        log(f"fit rung K={n_poles_try} ratio={min_ratio_try}: pass {ok}, score {score:.3f}")
        if ok:
            # keep the passing rung even if a failed rung before it scored lower (that can happen - the score leaves out the nearest-neighbour time error)
            best = (fr_i, val_i, score)
            break
        if best is None or score < best[2]:
            best = (fr_i, val_i, score)
    return best[0], best[1], attempts


# Full extraction of one artefact - mode weight, mesh convergence, production ROM fit, full-FEM verification.
# cfg_over overrides ThermalConfig fields.
# Writes the .npz and its sidecar into out_dir and returns their paths, the summary numbers and the validation record.
def extract(family: str, film_nm: float, opts: RunOptions, out_dir=OUT_DIR, cfg_over: dict | None = None) -> dict:
    t_start = time.time()
    cfg = default_config(family, film_nm, **(cfg_over or {}))
    if opts.quick:
        cfg.mode_weight = "uniform_core"
    log(f"=== extract {family} {film_nm} nm ({'quick' if opts.quick else 'full'})")
    mw = mode_weight(cfg)
    mw_coarse = mw.coarse(0.1)
    log(f"mode weight: {mw.info.get('method')}, n_eff {mw.info.get('n_eff')}, {mw.r.size} points")
    s_prod = opts.prod_scale
    ring_model = build_ring_model(cfg, s_prod, mw, mw_coarse, cross_r=opts.cross_r)
    site_model = build_site_model(cfg, s_prod, mw_coarse, cross_r=opts.cross_r)
    log(f"production models: ring {ring_model.info['dofs']} dofs, site {site_model.info['dofs']} dofs")
    # reciprocity check - the FEM is symmetric, so Z(heater -> ring observer) must equal Z(a source with the ring-observer weights -> heater observer)
    row_ring, row_heater = ring_model.row(("self", "ring_mode_weighted")), ring_model.row(("self", "heater_resistor"))
    z_fwd = float(ring_model.fem.dc(ring_model.B[:, :1], ring_model.C[row_ring][None, :])[0, 0])
    z_rev = float(ring_model.fem.dc(ring_model.C[row_ring][:, None], ring_model.C[row_heater][None, :])[0, 0])
    recip = {"z_heater_to_ring_k_per_w": z_fwd, "z_ringweight_to_heater_k_per_w": z_rev,
             "rel_err": abs(z_fwd - z_rev) / abs(z_fwd),
             "heater_source_equals_heater_observer": bool(np.allclose(ring_model.B[:, 0], ring_model.C[row_heater],
                                                                      rtol=1e-12, atol=0))}
    ring_model.fem.release()
    log(f"reciprocity: {recip}")
    conv = convergence_study(cfg, mw, mw_coarse, opts.scales, prod=(ring_model, site_model), prod_scale=s_prod)
    roms = build_roms([ring_model, site_model], per_decade=opts.per_decade)
    ref = reference_data([ring_model, site_model], n_per_level=opts.n_per_level,
                         step_error_estimate=opts.step_error_estimate)
    # Adaptive common-pole fit - a ladder of (number of poles, minimum pole ratio), tried in order (fit_ladder)
    ladder = [(opts.n_poles, 1.5)] if opts.quick else [(opts.n_poles, 1.5), (opts.n_poles + 2, 1.5),
                                                        (opts.n_poles + 4, 1.5), (opts.n_poles + 4, 1.4),
                                                        (opts.n_poles + 6, 1.4)]
    fr, val, attempts = fit_ladder([ring_model, site_model], ladder, opts, cfg.pitch_um, ref, roms)
    fr.fit_info["attempts"] = attempts
    log(f"Foster fit: {fr.taus.size} poles, tau {fr.taus.min():.3e} .. {fr.taus.max():.3e} s")
    log(f"verification: self {val['self']}, nn {val['nearest_neighbour']}")
    per_pair = val.pop("_per_pair")
    # summary numbers (DC gains in K/mW, times in s)
    src_heater, src_wg, src_junction = (SOURCES.index("heater"), SOURCES.index("waveguide_absorption"),
                                        SOURCES.index("junction"))
    obs_ring, obs_heater = OBSERVERS.index("ring_mode_weighted"), OBSERVERS.index("heater_resistor")
    fm_self = mor.Foster(fr.taus, fr.self_res)
    t63 = fm_self.t_frac()
    t10 = fm_self.t_frac(0.1)
    i_pitch = list(fr.cross_r).index(min(fr.cross_r, key=lambda x: abs(x - cfg.pitch_um)))
    fm_xt = mor.Foster(fr.taus, fr.cross_res[:, :, i_pitch])
    summary = {
        "z_heater_ring_k_per_mw": fr.dc_self[src_heater, obs_ring] * 1e-3,
        "z_heater_heater_k_per_mw": fr.dc_self[src_heater, obs_heater] * 1e-3,
        "z_opt_ring_k_per_mw": fr.dc_self[src_wg, obs_ring] * 1e-3,
        "z_junction_ring_k_per_mw": fr.dc_self[src_junction, obs_ring] * 1e-3,
        "z_ratio_opt_heater": fr.dc_self[src_wg, obs_ring] / fr.dc_self[src_heater, obs_ring],
        "heater_to_ring_coupling": fr.dc_self[src_heater, obs_ring] / fr.dc_self[src_heater, obs_heater],
        "t63_heater_ring_s": t63[src_heater, obs_ring], "t10_heater_ring_s": t10[src_heater, obs_ring],
        "t63_heater_heater_s": t63[src_heater, obs_heater], "t63_opt_ring_s": t63[src_wg, obs_ring],
        "t10_opt_ring_s": t10[src_wg, obs_ring],
        "pitch_um": float(fr.cross_r[i_pitch]),
        "xt_frac_heater_ring_at_pitch": fr.dc_cross[src_heater, obs_ring, i_pitch] / fr.dc_self[src_heater, obs_ring],
        "t63_xt_heater_ring_at_pitch_s": fm_xt.t_frac()[src_heater, obs_ring],
        "xt_frac_heater_ring_at_1000um": (fr.dc_cross[src_heater, obs_ring, list(fr.cross_r).index(1000.0)]
                                          / fr.dc_self[src_heater, obs_ring]) if 1000.0 in fr.cross_r else None,
        # the resistance of the bottom contact alone, 1 / (h A_die), K/mW (0 for a Dirichlet bottom)
        "package_floor_k_per_mw": (1.0 / (cfg.h_bottom_w_per_m2_k * np.pi * (cfg.die_radius_um * 1e-6) ** 2) * 1e-3
                                   if cfg.bottom_bc == "robin" else 0.0),
        "share_of_dc_in_poles_below_1us_opt_ring": float(fr.self_res[src_wg, obs_ring][fr.taus < 1e-6].sum()
                                                         / fr.dc_self[src_wg, obs_ring]),
        "share_of_dc_in_poles_above_1ms_heater_ring": float(fr.self_res[src_heater, obs_ring][fr.taus > 1e-3].sum()
                                                            / fr.dc_self[src_heater, obs_ring]),
    }
    side = {
        "family": family, "film_nm": float(film_nm), "quick": bool(opts.quick),
        "description": "Common-pole Foster thermal ROM (ARCHITECTURE 5.3): step response sum_k r_k (1 - exp(-t/tau_k)),"
                       " residues in K/W, sources normalized to 1 W, observers are weighted averages.",
        "units": {"taus_s": "s", "self_res": "K/W", "cross_res": "K/W", "cross_r_um": "um", "site_offsets_um": "um"},
        "conventions": {
            "self": "source of ring i -> observer of ring i; site observers/sources at site_offsets_um",
            "cross_distance": "source centre (ring centre, or site centre for driver/aggressor) to observer centre "
                              "(ring centre for ring_mode_weighted/heater_resistor, site centre for monitor_pd/"
                              "temp_sensor); radially symmetric approximation, valid d > 2R",
            "observer_weights": {"ring_mode_weighted": "n dn/dT |E|^2 of TE0 (femwell) x 2 pi r",
                                 "heater_resistor": "volume average of the heater body",
                                 "monitor_pd": f"disk r = {cfg.pd_radius_um} um at film mid-plane",
                                 "temp_sensor": f"disk r = {cfg.sensor_radius_um} um at film mid-plane"},
            "source_weights": {"heater": "uniform in the heater body",
                               "waveguide_absorption": "|E|^2 of TE0 in Si (free-carrier absorption) x 2 pi r",
                               "junction": f"density ~ 1/t^2 in the rib and the slab within {cfg.contact_offset_um} "
                                           "um of the rib (lateral series-resistance current path)",
                               "driver": f"uniform disk r = {cfg.driver_radius_um} um in the {cfg.cmos_film_nm} nm "
                                         "CMOS film",
                               "aggressor": f"uniform disk r = {cfg.aggressor_radius_um} um in the CMOS film"}},
        "summary": summary,
        "inputs": {"config": cfg.to_dict(), "assumptions": ASSUMPTIONS,
                   "assumption_ranges": assumption_ranges(family, film_nm),
                   "materials": materials.materials_provenance(),
                   "material_values_k_r_k_z_rho_c": material_table(cfg),
                   "material_notes": ["air (undercut) k = 0.026 W/(m K), rho c = 1.2e3 J/(m^3 K): handbook, not in "
                                      "mrm.materials", "slab and CMOS film k clamped to the 150 nm value of "
                                      "k_si_film_w_per_m_k (fit valid 150-300 nm)",
                                      "BEOL effective medium: k_r = f k_Cu + (1-f) k_d, k_z = f_via k_Cu + "
                                      "k_d/(1-f) (assumed)"],
                   "mode_weight": mw.info},
        "tool_versions": tool_versions(),
        "mesh": {"ring_model": ring_model.info, "site_model": site_model.info, "convergence": conv,
                 "production_scale": s_prod},
        "rom": _jsonable(fr.fit_info) | {"taus_note": TAUS_NOTE},
        "validation": val,
        "validation_per_pair_summary": {"n": len(per_pair),
                                        "max_time_err": max(r.get("time_err", 0) for r in per_pair)},
        "rom_dc_scale": rom_dc_scale(fr.dc_self[src_heater, obs_ring], film_nm),
        "reciprocity": recip,
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    npz, js = write_artefact(cfg, fr, side, out_dir)
    log(f"wrote {npz} and {js.name} in {side['runtime_seconds']} s")
    return {"npz": str(npz), "json": str(js), "summary": summary, "validation": val}


# Stage "extract" - `extract` for every family and film.
def stage_extract(fams, films, opts, out):
    res = {}
    for fam in fams:
        for film in films:
            res[f"{fam}_{film}"] = extract(fam, film, opts, out)
    return res


# uncertainty stage
# Geometry Jacobian - (ThermalConfig field, finite-difference step, assumed 1-sigma), both in the unit of the field.
# the sigmas are assumptions about unpublished geometry.
JAC_COMMON = [("width_nm", 50.0, 30.0), ("slab_nm", 20.0, 20.0), ("slab_out_um", 1.0, 1.0), ("box_um", 0.2, 0.1),
              ("clad_um", 0.5, 0.5), ("fill_lo", 0.10, 0.10), ("fill_hi", 0.10, 0.15), ("via_ratio", 0.10, 0.05),
              ("keepout_um", 5.0, 5.0), ("beol_hi_um", 2.0, 2.0), ("radius_um", -1.0, 0.5),
              ("contact_offset_um", 0.5, 0.5)]
JAC_FAMILY = {
    "inring_noundercut": [("heater_gap_um", -1.0, 0.75), ("heater_width_um", 0.5, 0.5),
                          ("heater_doping_factor", -0.2, 0.15)],
    "silicide_undercut": [("sil_gap_um", -0.5, 0.5), ("sil_width_um", 0.5, 0.5), ("undercut_depth_um", -7.5, 5.0),
                          ("undercut_margin_um", 4.0, 3.0)],
    "metal_above": [("metal_gap_um", -0.3, 0.3), ("metal_width_um", 0.5, 0.5), ("metal_thick_um", 0.1, 0.05)],
}
# Named sweeps of the boundary and stack choices - each variant overrides some ThermalConfig fields.
SWEEPS = {"bottom": [{"bottom_bc": "dirichlet"}, {"h_bottom_w_per_m2_k": 1e5}, {"h_bottom_w_per_m2_k": 5e3}],
          "substrate": [{"sub_um": 100.0}, {"sub_um": 300.0}],
          "die": [{"die_side_mm": 3.0}, {"die_side_mm": 10.0}],
          "beol_metal": [{"fill_lo": 0.0, "fill_hi": 0.0}, {"fill_lo": 0.3, "fill_hi": 0.5}],
          "mode_weight": [{"mode_weight": "uniform_core"}, {"mode_bent": False}],
          "air_k": [{"air_k_w_per_m_k": 1e-4}]}
T_SCALE_K = (300.0, 325.0, 350.0, 375.0, 400.0)     # temperatures of the quasi-static k(T) scaling, K
# assumed values that no Jacobian or sweep explores - a plausible range (labelled, never used in a computation), so every assumption carries one.
# their sensitivity is unknown (docs/handoff/extract_thermal.md, "Not done")
NOT_SWEPT_RANGES = {
    "slab_in_um": ((1.0, 3.0), "slab extent inside the rib (in-ring/undercut families extend it to the heater)"),
    "beol_lo_um": ((1.5, 4.0), "lower (thin-Cu, low-k) BEOL level thickness; 9 levels printed, total not public"),
    "pass_um": ((0.5, 2.0), "passivation thickness"),
    "cmos_film_nm": ((70.0, 100.0), "CMOS SOI film under the driver and aggressor sites"),
    "driver_radius_um": ((2.0, 10.0), "driver heat-source disk radius"),
    "aggressor_radius_um": ((5.0, 20.0), "aggressor heat-source disk radius"),
    "pd_radius_um": ((2.0, 5.0), "monitor-PD observer disk radius"),
    "sensor_radius_um": ((1.0, 5.0), "temperature-sensor observer disk radius"),
}
# ThermalConfig fields that belong to one heater family only (left out of the other families' assumption ranges).
FAMILY_FIELDS = {"inring_noundercut": ("heater_gap_um", "heater_width_um", "heater_doping_factor"),
                 "silicide_undercut": ("sil_gap_um", "sil_width_um", "undercut_margin_um", "undercut_depth_um",
                                       "air_k_w_per_m_k"),
                 "metal_above": ("metal_gap_um", "metal_width_um", "metal_thick_um", "metal", "tbr_shell_um")}


# every geometry, boundary and site value of ThermalConfig, with its provenance, its range and where its sensitivity is recorded.
# Pure bookkeeping (no solver).
# how records the source of each uncertainty value.
# jacobian uses assumed JAC_COMMON or JAC_FAMILY sigma and derivatives in stages.uncertainty.jacobian.
# sweep uses SWEEPS variants and ratios in stages.uncertainty.sweeps.
# table covers pitch and site offsets through the radial cross_res table.
# not swept uses NOT_SWEPT_RANGES where available, with unknown sensitivity.
# numerical marks tbr_shell_um as a numerical shell thickness rather than physical geometry.
def assumption_ranges(family: str, film_nm: float) -> dict:
    cfg = default_config(family, film_nm)
    jac = {p: (step, sig) for p, step, sig in JAC_COMMON + JAC_FAMILY[family]}
    sweep_vals: dict = {}
    for name, variants in SWEEPS.items():
        for over in variants:
            for p, v in over.items():
                sweep_vals.setdefault(p, {"sweep": name, "values": []})["values"].append(v)
    other_fam = {f for fam, fs in FAMILY_FIELDS.items() if fam != family for f in fs} - set(FAMILY_FIELDS[family])
    skip = {"family", "t_k", "lam_m", "film_nm", "mode_weight", "mode_bent"}
    out = {}
    for fld in dataclasses.fields(ThermalConfig):
        p = fld.name
        if p in skip or p in other_fam:
            continue
        base = getattr(cfg, p)
        prov, note = ASSUMPTIONS.get(p, ("assumed", ""))
        rec = {"value": base, "provenance": prov}
        if note:
            rec["note"] = note
        if p == "bottom_bc":
            rec.update(how="sweep", sweep="bottom", variants=sweep_vals[p]["values"] + [
                {"h_bottom_w_per_m2_k": v} for v in sweep_vals["h_bottom_w_per_m2_k"]["values"]],
                range=["robin h 5e3 .. 1e5 W/(m^2 K)", "dirichlet"])
        elif p in jac:
            step, sig = jac[p]
            rec.update(how="jacobian", sigma_1=sig, range_1sigma=[round(base - sig, 12), round(base + sig, 12)],
                       fd_step=step)
            if p in sweep_vals:
                rec.update(sweep=sweep_vals[p]["sweep"], variants=sweep_vals[p]["values"])
        elif p in sweep_vals:
            vals = sweep_vals[p]["values"]
            num = [v for v in vals + [base] if isinstance(v, (int, float))]
            rec.update(how="sweep", sweep=sweep_vals[p]["sweep"], variants=vals,
                       range=[min(num), max(num)] if num else None)
        elif p == "pitch_um":
            rec.update(how="table", range=[CROSS_R_UM[0], CROSS_R_UM[-1]],
                       note="unpublished; only the summary and the 3-D bank use it (50 um); the runtime uses the "
                            "radial cross_res table at any distance in this range")
        elif p == "site_offsets_um":
            rec.update(how="table", range=[CROSS_R_UM[0], CROSS_R_UM[-1]],
                       note=note + "; self_res holds the sites at these offsets, any other site position uses the "
                                   "radial cross_res table (d >= 20 um)")
        elif p in NOT_SWEPT_RANGES:
            rng, why = NOT_SWEPT_RANGES[p]
            rec.update(how="not swept", range=list(rng), note=why + "; plausible range, not explored by any run "
                                                                     "(sensitivity unknown)")
        elif p == "metal":
            rec.update(how="not swept", range=["tin_film", "w"], note="metal_above heater material (assumed TiN)")
        elif p == "tbr_shell_um":
            rec.update(how="numerical", range=None, note="thickness of the shell that carries the metal/dielectric "
                                                         "boundary resistance of mrm.materials (not a geometry)")
        else:
            rec.update(how="not swept", range=None, note=(note + "; " if note else "") + "no range recorded")
        out[p] = rec
    return {"family": family, "film_nm": float(film_nm), "params": out,
            "note": "1-sigma ranges are the assumed sigmas of the geometry Jacobian (stages.uncertainty.jacobian); sweep "
                    "ranges are the variants of stages.uncertainty.sweeps; 'not swept' ranges are plausible values no "
                    "run has explored (their sensitivity is unknown); 'printed' values carry the Jacobian sigma of the "
                    "reading (radius) or of the process (BOX)"}


# key_metrics of one configuration at mesh level `scale` (a new mode weight unless `mw` is given).
def _metrics_for(cfg: ThermalConfig, scale: float, t_k=None, mw=None):
    mw = mw or mode_weight(cfg)
    mw_coarse = mw.coarse(0.1)
    ring_model = build_ring_model(cfg, scale, mw, mw_coarse, cross_r=(cfg.pitch_um,), t_k=t_k)
    site_model = build_site_model(cfg, scale, mw_coarse, cross_r=(cfg.pitch_um,), t_k=t_k)
    return key_metrics(ring_model, site_model, cfg.pitch_um)


# estimate geometry sensitivity and material-temperature scaling for one family and film.
# compute finite differences d ln(metric)/d param, boundary and stack sweeps, and the G25 grid of choices that can reproduce measured heater efficiency.
# recompute DC gains and 63 % times at T_SCALE_K, in K, and store ratios to 300 K.
# this holds material values fixed within each solve.
# use a coarse mesh because ratios converge faster than absolute metrics.
def uncertainty(family: str, film_nm: float, opts: RunOptions) -> dict:
    scale = 2.0 if not opts.quick else 3.0
    base_cfg = default_config(family, film_nm)
    if opts.quick:
        base_cfg.mode_weight = "uniform_core"
    mw0 = mode_weight(base_cfg)
    base = _metrics_for(base_cfg, scale, mw=mw0)
    log(f"uncertainty {family} {film_nm}: base Z_hr {base['z_heater_ring_k_per_mw']:.4f} K/mW")
    params = JAC_COMMON + JAC_FAMILY[family]
    if opts.quick:
        params = params[:2]
    # jac - d ln(metric) / d param per parameter.
    # contrib - |d ln(metric)/d param| x sigma (1-sigma share in ln)
    jac, contrib = {}, {}
    for (pname, step, sig) in params:
        cfg = default_config(family, film_nm, **{pname: getattr(base_cfg, pname) + step})
        cfg.mode_weight = base_cfg.mode_weight
        mw = mw0 if pname not in ("width_nm", "slab_nm", "radius_um", "slab_out_um") else None   # new mode if moved
        m = _metrics_for(cfg, scale, mw=mw)
        d = {k: (np.log(abs(m[k])) - np.log(abs(base[k]))) / step for k in base if base[k] and m.get(k)}
        jac[pname] = {"step": step, "sigma_assumed": sig, "base_value": getattr(base_cfg, pname), "d_ln_dparam": d}
        contrib[pname] = {k: abs(v) * sig for k, v in d.items()}
        log(f"  jac {pname}: dlnZ_hr {d['z_heater_ring_k_per_mw']:+.4f}, dln t63 {d['t63_heater_ring_s']:+.4f}")
    sig_tot = {k: float(np.sqrt(sum(c[k] ** 2 for c in contrib.values() if k in c))) for k in base}   # root sum square
    dominant = {k: max(contrib, key=lambda p: contrib[p].get(k, 0.0)) for k in base}
    sweeps = {}
    sweep_set = SWEEPS if not opts.quick else {"bottom": SWEEPS["bottom"][:1]}
    for name, variants in sweep_set.items():
        recs = []
        for over in variants:
            cfg = default_config(family, film_nm, **over)
            if opts.quick:
                cfg.mode_weight = "uniform_core"
            m = _metrics_for(cfg, scale)
            recs.append({"override": over, "metrics": m,
                         "ratio_to_base": {k: m[k] / base[k] for k in base if base[k] and m.get(k)}})
            log(f"  sweep {over}: Z_hr ratio {recs[-1]['ratio_to_base']['z_heater_ring_k_per_mw']:.4f}")
        sweeps[name] = recs
    # G25 consistency - which unpublished choices reach the measured heater efficiency, and at what time constants
    g25 = []
    if not opts.quick:
        fam_knob = {"inring_noundercut": ("heater_gap_um", (0.5, 1.0, 2.0)),
                    "silicide_undercut": ("sil_gap_um", (0.5, 1.5)),
                    "metal_above": ("metal_gap_um", (0.3, 0.8))}[family]
        for v in fam_knob[1]:
            for fill in ((0.15, 0.30), (0.0, 0.0)):
                for ko in (5.0, 20.0):
                    over = {fam_knob[0]: v, "fill_lo": fill[0], "fill_hi": fill[1], "keepout_um": ko}
                    cfg = default_config(family, film_nm, **over)
                    m = _metrics_for(cfg, scale, mw=mw0)
                    req = {h: HEATER_EFFICIENCY_NM_PER_MW["fsr_1p80thz_window_b"] * 1e3 / dv["pm_per_k"] for h, dv in
                           dlambda_dt_hypotheses(film_nm).items()}
                    g25.append({"override": over, "z_heater_ring_k_per_mw": m["z_heater_ring_k_per_mw"],
                                "t63_heater_ring_s": m["t63_heater_ring_s"], "xt_frac_at_pitch": m["xt_frac_at_pitch"],
                                "z_opt_ring_k_per_mw": m["z_opt_ring_k_per_mw"],
                                "rom_dc_scale_by_hypothesis": {h: r / m["z_heater_ring_k_per_mw"]
                                                               for h, r in req.items()}})
        log(f"  G25 consistency: Z_hr range {min(g['z_heater_ring_k_per_mw'] for g in g25):.3f} .. "
            f"{max(g['z_heater_ring_k_per_mw'] for g in g25):.3f} K/mW")
    temps = T_SCALE_K if not opts.quick else (300.0, 400.0)
    k_temp_points = []
    for T in temps:
        m = base if T == 300.0 else _metrics_for(base_cfg, scale, t_k=T, mw=mw0)
        k_temp_points.append({"t_k": T, "ratio_to_300k": {k: m[k] / base[k] for k in base if base[k] and m.get(k)}})
    # suggested ranges for the preset's uncertainty.thermal block - +/- 2 sigma of the geometry Jacobian propagation
    suggestion = {
        "z_heater_ring_scale_2sigma": [float(np.exp(-2 * sig_tot["z_heater_ring_k_per_mw"])),
                                       float(np.exp(2 * sig_tot["z_heater_ring_k_per_mw"]))],
        "time_scale_fast_2sigma": [float(np.exp(-2 * sig_tot["t63_heater_ring_s"])),
                                   float(np.exp(2 * sig_tot["t63_heater_ring_s"]))],
        "selfheat_tau_scale_2sigma": [float(np.exp(-2 * sig_tot["t10_opt_ring_s"])),
                                      float(np.exp(2 * sig_tot["t10_opt_ring_s"]))],
        "crosstalk_scale_2sigma": [float(np.exp(-2 * sig_tot["xt_frac_at_pitch"])),
                                   float(np.exp(2 * sig_tot["xt_frac_at_pitch"]))],
        "z_ratio_opt_heater_base": base["z_opt_ring_k_per_mw"] / base["z_heater_ring_k_per_mw"],
        "note": "independent Gaussian parameters with the assumed sigmas; bottom/substrate/die choices are in sweeps",
    }
    return {"mesh_scale": scale, "base_metrics": base, "jacobian": jac, "sigma_ln_total": sig_tot,
            "dominant_parameter": dominant, "sweeps": sweeps,
            "k_temp_scaling": {"method": "quasi-static: DC gains and 63 % times recomputed with k(T) and "
                                         "rho c(T) of mrm.materials; the runtime scales residues by the DC ratio "
                                         "and taus by the t63 ratio", "points": k_temp_points},
            "uncertainty_thermal_suggestion": suggestion,
            "g25_consistency": {"efficiency_nm_per_mw": HEATER_EFFICIENCY_NM_PER_MW["fsr_1p80thz_window_b"],
                                "dlambda_dt_hypotheses": dlambda_dt_hypotheses(film_nm),
                                "note": "rom_dc_scale = (FSR/P_FSR) / (Z * dlambda/dT) per variant; 1 means the "
                                        "variant reproduces the G25 median efficiency under that hypothesis",
                                "variants": g25}}


# Stage "uncertainty" - run `uncertainty` for every family and film and merge it into the sidecars.
# it also writes the top-level k_temp_scaling record - per pair, the DC ratio and the tau ratio against T (K).
def stage_uncertainty(fams, films, opts, out):
    res = {}
    for fam in fams:
        for film in films:
            u = uncertainty(fam, film, opts)
            update_sidecar(fam, film, "uncertainty", u, out)
            pts = u["k_temp_scaling"]["points"]
            kts = {"t_k": [p_["t_k"] for p_ in pts],
                   "dc_ratio": {"heater->ring_mode_weighted": [p_["ratio_to_300k"]["z_heater_ring_k_per_mw"] for p_ in pts],
                                "heater->heater_resistor": [p_["ratio_to_300k"]["z_heater_heater_k_per_mw"] for p_ in pts],
                                "waveguide_absorption->ring_mode_weighted":
                                    [p_["ratio_to_300k"]["z_opt_ring_k_per_mw"] for p_ in pts],
                                "heater->ring_mode_weighted@pitch":
                                    [p_["ratio_to_300k"]["xt_frac_at_pitch"] * p_["ratio_to_300k"]["z_heater_ring_k_per_mw"]
                                     for p_ in pts]},
                   "tau_ratio": {"heater->ring_mode_weighted": [p_["ratio_to_300k"]["t63_heater_ring_s"] for p_ in pts],
                                 "waveguide_absorption->ring_mode_weighted":
                                     [p_["ratio_to_300k"]["t63_opt_ring_s"] for p_ in pts]},
                   "note": "quasi-static scaling: multiply residues by dc_ratio(T) and taus by tau_ratio(T) "
                           "(T = mean temperature of the conduction path, K); k(T), rho c(T) from mrm.materials"}
            update_sidecar(fam, film, "top", {"k_temp_scaling": kts}, out)
            res[f"{fam}_{film}"] = {"sigma_ln_total": u["sigma_ln_total"],
                                    "suggestion": u["uncertainty_thermal_suggestion"]}
    return res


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
    def contains(self, x, y, z):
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
def bank_geometry3d(cfg: ThermalConfig, centres, margin_um: float = 400.0, leads: bool = True,
                    bus: bool = True, arcs=None) -> tuple:
    xs = [c[0] for c in centres]
    x0, x1 = min(xs) - margin_um, max(xs) + margin_um
    y0, y1 = -margin_um, margin_um
    R, w, tf, ts = cfg.radius_um, cfg.rib_width_um, cfg.film_thick_um, cfg.slab_thick_um
    shapes = [Shape3("sub", "box", (x0, x1, y0, y1, cfg.z_bot, -cfg.box_um), "si_sub"),
              Shape3("box", "box", (x0, x1, y0, y1, -cfg.box_um, 0.0), "box"),
              Shape3("clad", "box", (x0, x1, y0, y1, 0.0, cfg.z_beol0), "clad"),
              Shape3("beol_lo", "box", (x0, x1, y0, y1, cfg.z_beol0, cfg.z_beol1), "beol_lo"),
              Shape3("beol_hi", "box", (x0, x1, y0, y1, cfg.z_beol1, cfg.z_beol2), "beol_hi"),
              Shape3("pass", "box", (x0, x1, y0, y1, cfg.z_beol2, cfg.z_top), "pass")]
    s_in, s_out = cfg.slab_extents()
    for i, (cx, cy) in enumerate(centres):
        keepout_r = R + cfg.keepout_um
        shapes += [
            Shape3(f"ko_lo{i}", "annulus", (cx, cy, 0.0, keepout_r, cfg.z_beol0, cfg.z_beol1), "beol_lo_ko", 1),
            Shape3(f"ko_hi{i}", "annulus", (cx, cy, 0.0, keepout_r, cfg.z_beol1, cfg.z_beol2), "beol_hi_ko", 1),
            Shape3(f"slab{i}", "annulus", (cx, cy, R - w / 2 - s_in, R + w / 2 + s_out, 0.0, ts), "si_slab", 2),
            Shape3(f"rib{i}", "annulus", (cx, cy, R - w / 2, R + w / 2, 0.0, tf), "si_film", 3)]
        for k, (r0, r1, z0, z1, m) in enumerate(cfg.heater_rects()):
            if arcs is None:
                shapes.append(Shape3(f"heater{i}_{k}", "annulus", (cx, cy, r0, r1, z0, z1), m, 5))
            else:       # resistor arcs (centre angle, span) in rad, each a separate body of the same heater
                for a, (thc, dth) in enumerate(arcs):
                    shapes.append(Shape3(f"heater{i}_{k}_arc{a}", "sector",
                                         (cx, cy, r0, r1, z0, z1, thc - dth / 2, dth), m, 5))
        if cfg.family == "silicide_undercut":
            shapes.append(Shape3(f"undercut{i}", "annulus", (cx, cy, 0.0, cfg.undercut_radius_um(),
                                                              -cfg.box_um - cfg.undercut_depth_um, -cfg.box_um),
                                 "air", 6))
        if leads:
            # two leads at +/-10 deg from +y on the first heater annulus - a 0.4 um via up to the first BEOL level, then a 0.6 um wide, 0.2 um thick Cu line that runs 60 um past the ring in +y
            r0, r1, z0, z1, m = cfg.heater_rects()[0]
            r_via = 0.5 * (r0 + r1)
            for sgn in (-1, 1):
                ang = np.pi / 2 + sgn * np.radians(10.0)
                vx, vy = cx + r_via * np.cos(ang), cy + r_via * np.sin(ang)
                zv0 = z1 if m != "metal" else z1
                shapes.append(Shape3(f"via{i}_{sgn}", "box",
                                     (vx - 0.2, vx + 0.2, vy - 0.2, vy + 0.2, zv0, cfg.z_beol0), "cu", 6))
                shapes.append(Shape3(f"m1_{i}_{sgn}", "box",
                                     (vx - 0.3, vx + 0.3, vy - 0.2, cy + R + 60.0, cfg.z_beol0, cfg.z_beol0 + 0.2),
                                     "cu", 6))
    if bus:
        # the bus runs along x below the first ring, with a 0.2 um gap to the rib
        y_bus = centres[0][1] - (R + w / 2 + 0.2 + w / 2)
        shapes.append(Shape3("bus", "box", (x0, x1, y_bus - w / 2, y_bus + w / 2, 0.0, tf), "si_film", 3))
    return shapes, (x0, x1, y0, y1)


# Conforming tetrahedral mesh of the shapes (gmsh OCC fragment), um.
# Size field - h_ring in a box around the film of each ring, 3 h_ring in a wider box from 1 um into the BOX to 0.4 um above the pre-metal oxide, and elsewhere 4 h_ring + `growth` per um of distance from the row of rings, capped at h_far.
# Leads and bus get their own size boxes.
# returns p (3, N), t (4, E) and the shape index of each tetrahedron (by its centroid, highest priority wins).
def mesh_3d(shapes: list, cfg: ThermalConfig, centres, h_ring: float, h_far: float = 60.0, growth: float = 0.25,
            verbose: bool = False):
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
                             f" - {R + 4.0}, 0)^2 + (z - {cfg.film_thick_um / 2})^2)")
        fids.append(f)
        for (cx, cy) in centres:
            for (rr, z0, z1, h) in [(R + cfg.slab_out_um + 0.6, -0.1, cfg.film_thick_um + 0.1, h_ring),
                                    (R + 6.0, -1.0, cfg.z_beol0 + 0.4, 3.0 * h_ring)]:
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
        m = shp.contains(*cen) & (shp.priority >= best)
        reg[m] = i
        best[m] = shp.priority
    if np.any(reg < 0):
        raise RuntimeError("unclassified tetrahedra")
    return p, t, reg


# return solve(X) for a symmetric positive-definite matrix A.
# solve each right-hand-side column with conjugate gradients at relative tolerance 1e-11.
# stiffness-dominated matrices use pyamg smoothed aggregation if its operator complexity is small.
# otherwise use Jacobi.
# large 3-D Krylov reductions pass this callable as their factor factory.
def amg_factory(A):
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

    def solve(X):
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
    return solve


# P1 tetrahedral heat conduction with k_x = k_y = k_r and independent k_z.
# coordinates are in um.
# K is in W/K and M is in J/K on free DOFs.
# temperatures are rises above the sink in K.
# boundaries match AxisymFEM, without its 2 pi r volume factor.
# region_vector and point_vector return free-DOF vectors, whereas the AxisymFEM versions return full-DOF vectors.
class Fem3D:

    def __init__(self, p, t, reg, shapes, mats, z_bot, bc="dirichlet", h_bottom=2e4):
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
        def stiff(u, v, w):
            return w.kr * (u.grad[0] * v.grad[0] + u.grad[1] * v.grad[1]) + w.kz * u.grad[2] * v.grad[2]

        @BilinearForm
        def mass(u, v, w):
            return w.rc * u * v

        K = stiff.assemble(self.basis, kr=per_qp(kr) * 1e-6, kz=per_qp(kz) * 1e-6)
        M = mass.assemble(self.basis, rc=per_qp(rc) * 1e-18)
        bottom = self.mesh.facets_satisfying(lambda x: np.isclose(x[2], z_bot, atol=1e-9))
        if bc == "robin":
            fb = FacetBasis(self.mesh, ElementTetP1(), facets=bottom)

            @BilinearForm
            def robin(u, v, w):
                return h_bottom * 1e-12 * u * v

            K = K + robin.assemble(fb)
            self.free = np.arange(self.basis.N)
        else:
            D = self.basis.get_dofs(facets=bottom).all()
            self.free = np.setdiff1d(np.arange(self.basis.N), D)
        self.K = K.tocsr()[self.free][:, self.free].tocsr()
        self.M = M.tocsr()[self.free][:, self.free].tocsr()
        self.n = self.free.size

    # Uniform load over the named shapes, normalized to sum 1 (a 1 W source or a volume-average observer).
    def region_vector(self, names) -> np.ndarray:
        from skfem import LinearForm
        nq = self.basis.quadrature[0].shape[1]
        ids = [i for i, s_ in enumerate(self.shapes) if s_.name in names]
        ind = np.repeat(np.isin(self.reg, ids).astype(float)[:, None], nq, axis=1)

        @LinearForm
        def lf(v, w):
            return w.ind * v

        b = lf.assemble(self.basis, ind=ind)
        return b[self.free] / b.sum()

    # Observer row v_i = sum_p w_p phi_i(x_p), with the weights normalized to sum 1.
    # pts (3, N) in um.
    # P1 interpolation, with a memory-bounded tetrahedron locator (a KD-tree of the centroids, batched barycentric tests over growing candidate lists. see `locate_tets`).
    def point_vector(self, pts, wts) -> np.ndarray:
        pts = np.asarray(pts, float)
        w = np.asarray(wts, float)
        w = w / w.sum()
        elem, bary = locate_tets(self.mesh.p, self.mesh.t, pts, tree=self._tree())
        v = np.zeros(self.basis.N)
        np.add.at(v, self.mesh.t[:, elem].T.ravel(), (bary * w[:, None]).ravel())
        return v[self.free]

    # KD-tree of the tetrahedron centroids (built once).
    def _tree(self):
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
def locate_tets(p, t, pts, tree=None, k0: int = 12, tol: float = 1e-9):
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
    return elem, bary


# the ring_mode_weighted observer of a ring centred at (cx, cy), um - the mode-weight cross-section swept around the ring at nphi angles.
# returns points (3, N), um, and weights w_obs r.
def ring_points_3d(mw_coarse: ModeWeight, cfg: ThermalConfig, cx: float, cy: float, nphi: int = 48):
    phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    r = mw_coarse.r[:, None]
    x = cx + r * np.cos(phi)[None, :]
    y = cy + r * np.sin(phi)[None, :]
    z = np.broadcast_to(mw_coarse.z[:, None], x.shape)
    w = np.broadcast_to((mw_coarse.w_obs * mw_coarse.r)[:, None], x.shape)
    return np.vstack([x.ravel(), y.ravel(), z.ravel()]), w.ravel()


# build, mesh and reduce a 3-D model.
# returns the exact DC gains (O, S) in K/W, the modal ROM and mesh info.
# Sources - the heaters of the rings `driven` (indices into `centres`).
# Observers, in row order - ring_mode_weighted of every ring, heater_resistor of every ring, then ring_mode_weighted at every `victims` position (probe only - no ring structure there).
# h_ring - element size at the rings, um.
def run_3d(cfg: ThermalConfig, centres, driven, h_ring, mw_coarse, leads, bus, per_decade=2.0, margin=400.0, arcs=None,
           victims=()):
    t0 = time.time()
    shapes, _ = bank_geometry3d(cfg, centres, margin_um=margin, leads=leads, bus=bus, arcs=arcs)
    if victims:
        margin = max(margin, max(abs(v[0]) for v in victims) + 400.0)
        shapes, _ = bank_geometry3d(cfg, centres, margin_um=margin, leads=leads, bus=bus, arcs=arcs)
    mats = dict(material_table(cfg))
    mats["cu"] = ((float(materials.k_metal_w_per_m_k("cu_beol", cfg.t_k)),) * 2
                  + (float(materials.rho_c_j_per_m3_k("cu", cfg.t_k)),))       # the solid Cu of the leads
    p, t, reg = mesh_3d(shapes, cfg, centres, h_ring)
    t_mesh = time.time() - t0
    fem = Fem3D(p, t, reg, shapes, mats, cfg.z_bot, cfg.bottom_bc, cfg.h_bottom_w_per_m2_k)
    heater_names = lambda i: [s_.name for s_ in shapes if s_.name.startswith(f"heater{i}_")]  # noqa: E731
    B = np.column_stack([fem.region_vector(heater_names(i)) for i in driven])
    rows = [fem.point_vector(*ring_points_3d(mw_coarse, cfg, cx, cy)) for (cx, cy) in centres]
    rows += [fem.region_vector(heater_names(i)) for i in range(len(centres))]
    rows += [fem.point_vector(*ring_points_3d(mw_coarse, cfg, vx, vy)) for (vx, vy) in victims]   # probe-only rings
    C = np.vstack(rows)
    shifts = mor.log_shifts(1e-2, 1e8, per_decade)
    V = mor.rational_krylov_basis(fem.K, fem.M, B, shifts, n_moments=2, factor=amg_factory)
    fm = mor.galerkin_modal(fem.K, fem.M, B, C, V)
    dc = np.asarray(C @ amg_factory(fem.K)(B))
    info = {"nodes": int(fem.mesh.nvertices), "tets": int(fem.mesh.nelements), "h_ring_um": h_ring,
            "mesh_seconds": round(t_mesh, 1), "total_seconds": round(time.time() - t0, 1),
            "rom_order": int(fm.taus.size),
            "rom_dc_rel_err": float(np.max(np.abs(fm.dc - dc) / np.abs(dc))), "leads": leads, "bus": bus,
            "margin_um": margin}
    log(f"3-D model ({len(centres)} rings, h {h_ring}): {info}")
    return dc, fm, info


# Limit on the superposition error of the 8-ring bank - max |y_bank(t) - y_ROM(t)| / y_ROM(inf) of the crosstalk.
SUPERPOSITION_TARGET = 0.10


# the flat sidecar keys (validation.superposition_*) from a crosscheck_3d stage record (the default family's).
# the error is the step metric max_step_err_frac_all (max over 10 ns .. 10 ms of |y_bank - y_ax| / y_ax(inf)) - records written before that metric existed carry max_residue_l1_rel_err_all only (not used - ill-posed).
# y_ax is the axisymmetric single-ring Krylov ROM for the same variant at the exact bank distances.
# this comparison excludes Foster-fit and cross_r_um distance-interpolation errors.
# record those errors separately in validation.all_pairs and stages.crosscheck_3d.distance_interpolation.
def superposition_record(c3d: dict) -> dict:
    bank = c3d["bank"]
    err = float(bank["max_step_err_frac_all"])
    h = bank.get("h_ring_um", (bank.get("info") or {}).get("h_ring_um"))
    v = c3d.get("variant", {})
    di = c3d.get("distance_interpolation") or {}
    di_max = max((abs(x.get("rel_err", 0.0)) for x in di.values()), default=None)
    return {"superposition_rel_err": err, "superposition_target": SUPERPOSITION_TARGET,
            "superposition_pass": bool(err < SUPERPOSITION_TARGET),
            "superposition_note": (
                f"max over pairs and over t in [10 ns, 10 ms] of |y_bank(t) - y_ax(t)| / y_ax(inf) for the "
                f"{bank['n_rings']}-ring 3-D bank (inring_noundercut 160, pitch {c3d.get('pitch_um')} um, "
                f"{v.get('bottom_bc', 'dirichlet')} bottom under {v.get('sub_um', 200.0)} um substrate, 3-D mesh "
                f"{h} um at the rings); y_ax = the axisymmetric single-ring FEM of the same variant at the exact bank "
                f"distances, so the Foster-fit error (validation.all_pairs) and the distance-interpolation error of "
                f"the cross_r_um grid (log-log, max {di_max if di_max is None else round(di_max, 4)} at the bank "
                f"distances; stages.crosscheck_3d.distance_interpolation of thermal_rom_inring_noundercut_160.json) "
                f"come on top; measured on the default family only; it mixes 3-D discretization error and multibody "
                f"effects (decomposition keys max_discretization_dc_rel_all / max_multibody_step_err_frac_all in "
                f"stages.crosscheck_3d.bank{'' if 'max_multibody_step_err_frac_all' in bank else ' are pending'})")}


# indices of the driven rings in the 3-D bank of n_bank rings - the first ring and ring n_bank // 2 - 1 (one in the middle), each driven once.
# for n_bank <= 3 both are ring 0, so only ring 0 is driven.
def bank_driven_rings(n_bank: int) -> list:
    return sorted({0, n_bank // 2 - 1}) if n_bank > 2 else [0]


# run the 3-D checks on inring_noundercut with a 160 nm film.
# compare a single ring without leads to the axisymmetric model at opts.h3d_levels.
# add leads and a bus to measure their effect.
# then compare an eight-ring bank with the axisymmetric single-ring responses at exact bank distances.
# report cross_r_um distance-interpolation error separately.
# full runs also compare four silicide resistor arcs with two complete annuli.
# all comparisons use a Dirichlet bottom under 200 um of substrate to limit lateral truncation error.
# save results in crosscheck_3d and copy validation.superposition_* into every artefact sidecar.
def stage_three_d(fams, films, opts, out):
    fam, film = "inring_noundercut", 160.0
    cfg = default_config(fam, film, bottom_bc="dirichlet", sub_um=200.0)
    if opts.quick:
        cfg.mode_weight = "uniform_core"
    mw = mode_weight(cfg)
    mw_coarse = mw.coarse(0.1)
    pitch = cfg.pitch_um
    n_bank = 8 if not opts.quick else 3
    d_list = [pitch * k for k in range(1, n_bank)]
    # axisymmetric reference with the same physics and exact distances
    ax_scale = 1.0 if not opts.quick else 2.0
    ax_model = build_ring_model(cfg, ax_scale, mw, mw_coarse, cross_r=tuple(d_list))
    dc_ax = ax_model.fem.dc(ax_model.B, ax_model.C)
    rom_ax = ax_model.fem.krylov_modal(ax_model.B, ax_model.C, per_decade=3.0)
    row_ring, row_heater = ax_model.row(("self", "ring_mode_weighted")), ax_model.row(("self", "heater_resistor"))
    ax_ref = {"z_heater_ring": dc_ax[row_ring, 0], "z_heater_heater": dc_ax[row_heater, 0],
              "xt": {d: dc_ax[ax_model.row(("cross", "ring_mode_weighted", d)), 0] for d in d_list}}
    t_grid = np.logspace(-8, -2, 61)
    res = {"variant": {"bottom_bc": "dirichlet", "sub_um": 200.0}, "pitch_um": pitch, "axisym_scale": ax_scale}
    # single-ring DC rows - 0 is the ring observer, 1 the heater, and 2 + k the victim probe k.
    levels = tuple(opts.h3d_levels) if not opts.quick else (0.6,)
    single = []
    victims = [(d, 0.0) for d in d_list]
    for h in levels:
        dc, fm, info = run_3d(cfg, [(0.0, 0.0)], [0], h, mw_coarse, leads=False, bus=False, victims=victims)
        t63 = fm.t_frac()
        single.append({"h_ring_um": h, "info": info, "z_heater_ring": dc[0, 0], "z_heater_heater": dc[1, 0],
                       "t63_heater_ring_s": t63[0, 0],
                       "xt_dc": {str(d): float(dc[2 + k, 0]) for k, d in enumerate(d_list)},
                       "xt_dc_rel_to_axisym": {str(d): float(dc[2 + k, 0] / ax_ref["xt"][d] - 1)
                                               for k, d in enumerate(d_list)}})
        fm_single = fm
    t63_ax = rom_ax.t_frac()[row_ring, 0]
    res["single_ring_no_leads"] = {
        "levels": single, "axisym_z_heater_ring": ax_ref["z_heater_ring"],
        "axisym_z_heater_heater": ax_ref["z_heater_heater"],
        "axisym_t63_heater_ring_s": t63_ax,
        "rel_diff_z_heater_ring": single[-1]["z_heater_ring"] / ax_ref["z_heater_ring"] - 1,
        "rel_diff_z_heater_heater": single[-1]["z_heater_heater"] / ax_ref["z_heater_heater"] - 1,
        "rel_diff_t63": single[-1]["t63_heater_ring_s"] / t63_ax - 1,
        "mesh_change_last_level": (single[-1]["z_heater_ring"] / single[-2]["z_heater_ring"] - 1) if len(single) > 1
        else None}
    if len(single) >= 3:        # three or more levels - Richardson estimate of the 3-D discretization error
        ratio = levels[-2] / levels[-1]
        res["single_ring_no_leads"]["richardson"] = {
            k: richardson([lv[k] for lv in single], ratio) for k in ("z_heater_ring", "z_heater_heater",
                                                                     "t63_heater_ring_s")}
        res["single_ring_no_leads"]["richardson_note"] = (f"refinement ratio taken as {ratio:.3f} (levels "
                                                          f"{list(levels)} um are not exactly geometric)")
    h_bank = float(opts.h3d_bank) if not opts.quick else 0.6
    dc, fm, info = run_3d(cfg, [(0.0, 0.0)], [0], h_bank, mw_coarse, leads=True, bus=True, victims=victims)
    same = [lv for lv in single if abs(lv["h_ring_um"] - h_bank) < 1e-9]
    ref_nl = same[0] if same else single[-1]      # the lead effect is clean only at equal mesh size
    res["single_ring_with_leads"] = {"info": info, "z_heater_ring": dc[0, 0], "z_heater_heater": dc[1, 0],
                                     "lead_effect_z_heater_ring": dc[0, 0] / ref_nl["z_heater_ring"] - 1,
                                     "lead_effect_z_heater_heater": dc[1, 0] / ref_nl["z_heater_heater"] - 1,
                                     "lead_effect_reference_h_um": ref_nl["h_ring_um"],
                                     "lead_effect_equal_mesh": bool(same),
                                     "xt_dc": {str(d): float(dc[2 + k, 0]) for k, d in enumerate(d_list)}}
    steps_single = fm.step(t_grid)        # 3-D single ring with leads, victims probed (no victim structures)
    dc_single = dc
    # bank comparison - place n_bank rings along x and drive the first ring and one near the middle.
    centres = [(pitch * k, 0.0) for k in range(n_bank)]
    driven = bank_driven_rings(n_bank)
    # cache of the bank solve (temp dir) - keyed by everything that enters it, so a changed config, mode weight, materials file or mesh is never served a stale bank result
    cache_key = hashlib.sha256(json.dumps(_jsonable({
        "cfg": cfg.to_dict(), "mode": mw_coarse.info, "materials": materials.materials_provenance(), "n_bank": n_bank,
        "pitch": pitch, "h_b": h_bank, "driven": driven}),
        sort_keys=True).encode()).hexdigest()[:16]
    cache = pathlib.Path(tempfile.gettempdir()) / f"mrm_thermal_bank3d_{cache_key}.npz"
    if cache.exists():
        cached = np.load(cache, allow_pickle=False)
        dc_bank, steps_bank, info_bank = cached["dcB"], cached["yB"], json.loads(str(cached["info"]))
        info_bank["cached"] = True
        log(f"3-D bank: reusing {cache.name}")
    else:
        dc_bank, rom_bank, info_bank = run_3d(cfg, centres, driven, h_bank, mw_coarse, leads=True, bus=True)
        steps_bank = rom_bank.step(t_grid)
        np.savez(cache, dcB=dc_bank, yB=steps_bank, info=np.array(json.dumps(_jsonable(info_bank))))
    steps_ax = rom_ax.step(t_grid)
    # every driven ring i to every other ring j - the bank against the axisymmetric ROM at the same distance, split into the 3-D discretization part (single ring vs axisymmetric) and the multibody part (bank vs single ring)
    pairs = []
    for jcol, i in enumerate(driven):
        for j in range(n_bank):
            if j == i:
                continue
            d = abs(j - i) * pitch
            row = ax_model.row(("cross", "ring_mode_weighted", d))
            y_ax = steps_ax[row, 0]
            y_3d = steps_bank[j, jcol]
            k_s = d_list.index(d)
            y_s = steps_single[2 + k_s, 0]          # 3-D single ring, same victim position, no victim structures
            pairs.append({"driven": i, "victim": j, "d_um": d, "dc_3d_bank": dc_bank[j, jcol],
                          "dc_axisym": dc_ax[row, 0],
                          "dc_3d_single": float(dc_single[2 + k_s, 0]),
                          "dc_rel_err": dc_bank[j, jcol] / dc_ax[row, 0] - 1,
                          "step_max_err_frac_of_dc": float(np.max(np.abs(y_3d - y_ax)) / dc_ax[row, 0]),
                          "multibody_dc_rel": dc_bank[j, jcol] / dc_single[2 + k_s, 0] - 1,
                          "multibody_step_err_frac": float(np.max(np.abs(y_3d - y_s)) / dc_single[2 + k_s, 0]),
                          "discretization_dc_rel": dc_single[2 + k_s, 0] / dc_ax[row, 0] - 1})
    selfs = [{"driven": i, "z_heater_ring_3d_bank": dc_bank[i, jc],
              "rel_to_axisym": dc_bank[i, jc] / ax_ref["z_heater_ring"] - 1,
              "rel_to_3d_single_with_leads": dc_bank[i, jc] / res["single_ring_with_leads"]["z_heater_ring"] - 1}
             for jc, i in enumerate(driven)]
    nearest = [p_ for p_ in pairs if p_["d_um"] == pitch]
    res["bank"] = {"n_rings": n_bank, "driven": driven, "info": info_bank, "pairs": pairs, "self": selfs,
                   "max_dc_rel_err_nearest": max(abs(p_["dc_rel_err"]) for p_ in nearest),
                   "max_dc_rel_err_all": max(abs(p_["dc_rel_err"]) for p_ in pairs),
                   "max_step_err_frac_nearest": max(p_["step_max_err_frac_of_dc"] for p_ in nearest),
                   "max_step_err_frac_all": max(p_["step_max_err_frac_of_dc"] for p_ in pairs),
                   "max_multibody_step_err_frac_all": max(p_["multibody_step_err_frac"] for p_ in pairs),
                   "max_multibody_dc_rel_all": max(abs(p_["multibody_dc_rel"]) for p_ in pairs),
                   "max_discretization_dc_rel_all": max(abs(p_["discretization_dc_rel"]) for p_ in pairs),
                   "metric": "max over t in [10 ns, 10 ms] of |y_bank(t) - y_ROM(t)| / y_ROM(inf) for each crosstalk "
                             "pair; it bounds the error of any output built from the crosstalk residues (a residue-"
                             "by-residue comparison is ill-posed: smooth curves have non-unique real-pole residues)",
                   "decomposition": "dc_rel_err = (1 + discretization_dc_rel)(1 + multibody_dc_rel) - 1: discretization"
                                    " = 3-D single ring (leads, bus, probe-only victim) vs the axisymmetric ROM; "
                                    "multibody = the bank (victim structures, keep-outs, leads, bus) vs that 3-D "
                                    "single ring on the same mesh settings",
                   "target": "superposition error < 10 % on the crosstalk", "h_ring_um": h_bank}
    res["bank"]["pass_target"] = bool(res["bank"]["max_step_err_frac_all"] < 0.10)
    res["bank"]["pass_target_multibody_only"] = bool(res["bank"]["max_multibody_step_err_frac_all"] < 0.10)
    # distance interpolation error of the artefact grid - log-log between grid points, and linear in d (the scheme mrm.plant.thermal uses on the residues. at DC both act on the DC table)
    grid = np.array(CROSS_R_UM)
    grid_model = build_ring_model(cfg, ax_scale, mw, mw_coarse, cross_r=tuple(grid))
    dc_grid = grid_model.fem.dc(grid_model.B, grid_model.C)
    gvals = np.array([dc_grid[grid_model.row(("cross", "ring_mode_weighted", float(d))), 0] for d in grid])
    interp = {}
    for d in d_list:
        v = float(np.exp(np.interp(np.log(d), np.log(grid), np.log(gvals))))
        vl = float(np.interp(d, grid, gvals))
        interp[str(d)] = {"interp": v, "exact": ax_ref["xt"][d], "rel_err": v / ax_ref["xt"][d] - 1,
                          "interp_linear_runtime": vl, "rel_err_linear_runtime": vl / ax_ref["xt"][d] - 1}
    res["distance_interpolation"] = interp
    prev = {}
    _, js_prev = artefact_paths(fam, int(film), out)
    if js_prev.exists():
        prev = json.loads(js_prev.read_text()).get("stages", {}).get("crosscheck_3d", {})
    prev_arcs_h = (prev.get("silicide_arcs", {}).get("info_full") or {}).get("h_ring_um")
    # update_sidecar replaces the stage record - keep the memory-cap record, and the arithmetic derived from the previous levels only when this run used the same 3-D meshes (otherwise it is stale)
    if "memory_cap" in prev:
        res["memory_cap"] = prev["memory_cap"]
    prev_levels = [lv.get("h_ring_um") for lv in (prev.get("single_ring_no_leads") or {}).get("levels", [])]
    prev_hb = ((prev.get("bank") or {}).get("info") or {}).get("h_ring_um")
    if "derived_equal_mesh" in prev and prev_levels == list(levels) and prev_hb == h_bank:
        res["derived_equal_mesh"] = prev["derived_equal_mesh"]
    if not opts.quick and "silicide_arcs" in prev and prev_arcs_h is not None and abs(prev_arcs_h - levels[-1]) < 1e-9:
        res["silicide_arcs"] = prev["silicide_arcs"]          # unchanged inputs and mesh - reuse the earlier result
    elif not opts.quick:
        # non-axisymmetric family - four silicide arcs (GF PDK) against two full annuli, same total power
        cfg_sil = default_config("silicide_undercut", film, bottom_bc="dirichlet", sub_um=200.0)
        mw_sil = mode_weight(cfg_sil).coarse(0.1)
        arcs = [(0.0, np.radians(140.0)), (np.pi, np.radians(140.0))]
        dc_full, rom_full, info_full = run_3d(cfg_sil, [(0.0, 0.0)], [0], levels[-1], mw_sil, leads=False, bus=False)
        dc_arcs, rom_arcs, info_arcs = run_3d(cfg_sil, [(0.0, 0.0)], [0], levels[-1], mw_sil, leads=False, bus=False,
                                              arcs=arcs)
        sil_model = build_ring_model(cfg_sil, ax_scale, mode_weight(cfg_sil), mw_sil, cross_r=(pitch,))
        dc_sil = sil_model.fem.dc(sil_model.B, sil_model.C)
        sil_model.fem.release()
        rom_sil = sil_model.fem.krylov_modal(sil_model.B, sil_model.C, per_decade=3.0)
        row_sil_ring = sil_model.row(("self", "ring_mode_weighted"))
        res["silicide_arcs"] = {
            "arcs_deg": [[np.degrees(a), np.degrees(b)] for a, b in arcs], "coverage": 2 * 140.0 / 360.0,
            "z_heater_ring_full_3d": dc_full[0, 0], "z_heater_ring_arcs_3d": dc_arcs[0, 0],
            "z_heater_ring_axisym": dc_sil[row_sil_ring, 0],
            "arcs_vs_full_rel": dc_arcs[0, 0] / dc_full[0, 0] - 1,
            "full3d_vs_axisym_rel": dc_full[0, 0] / dc_sil[row_sil_ring, 0] - 1,
            "t63_full_3d_s": float(rom_full.t_frac()[0, 0]), "t63_arcs_3d_s": float(rom_arcs.t_frac()[0, 0]),
            "t63_axisym_s": float(rom_sil.t_frac()[row_sil_ring, 0]),
            "z_heater_heater_arcs_vs_full_rel": dc_arcs[1, 0] / dc_full[1, 0] - 1, "info_full": info_full,
            "info_arcs": info_arcs,
            "note": "the ring observer is the full-ring mode-weighted average; arcs leave the coupler regions free"}
        log(f"3-D silicide arcs: {res['silicide_arcs']['arcs_vs_full_rel']:+.3%} vs full annuli")
    log(f"3-D: single-ring dZ {res['single_ring_no_leads']['rel_diff_z_heater_ring']:+.3%}, leads "
        f"{res['single_ring_with_leads']['lead_effect_z_heater_ring']:+.3%}, bank step err "
        f"{res['bank']['max_step_err_frac_all']:.3%} (multibody {res['bank']['max_multibody_step_err_frac_all']:.3%})")
    update_sidecar(fam, int(film), "crosscheck_3d", res, out)
    sup = superposition_record(res)
    for f2 in FAMILIES:
        for fl in FILMS:
            if (f2, fl) != (fam, int(film)):
                update_sidecar(f2, fl, "crosscheck_3d", {"see": f"thermal_rom_{fam}_{int(film)}.json",
                                                          "note": "3-D bank run on the default family only"}, out)
            update_sidecar(f2, fl, "validation", sup, out)
    _write_aux(out, "crosscheck_3d", res)
    return {k: v for k, v in res.items() if k != "bank"} | {"bank_summary": {k: v for k, v in res["bank"].items()
                                                                              if k not in ("pairs",)}}


# exact layered solution (analytic check)
# exact temperature response of a laterally infinite anisotropic stack, independent of the FEM.
# use a Hankel transform in radius and thermal transmission lines in height.
# layers run bottom to top as (thickness_m, k_r, k_z, rho_c).
# conductivities are in W/(m K) and heat capacity in J/(m^3 K).
# the bottom is Dirichlet or Robin.
# the top is adiabatic.
# response averages uniform annular source and observer volumes and returns their Laplace-domain transfer function in K/W.
class LayeredAnalytic:

    # layers - [(thickness_m, k_r, k_z, rho_c)] from the bottom up (SI).
    # bottom - 'dirichlet' or 'robin' with the contact conductance h, W/(m^2 K).
    # z_if - the interface heights, m, from the bottom (0) to the top.
    def __init__(self, layers, bottom="dirichlet", h=None):
        self.layers = [tuple(map(float, L)) for L in layers]
        self.bottom = bottom
        self.h = h
        self.z_if = np.concatenate([[0.0], np.cumsum([L[0] for L in self.layers])])

    # Sub-layers between all interfaces and the requested planes - (z0, z1, k_r, k_z, rho_c).
    def _split(self, planes):
        zs = np.unique(np.concatenate([self.z_if, np.asarray(planes, float)]))
        out = []
        for z0, z1 in zip(zs[:-1], zs[1:]):
            i = min(np.searchsorted(self.z_if, 0.5 * (z0 + z1)) - 1, len(self.layers) - 1)
            _, kr, kz, rc = self.layers[i]
            out.append((z0, z1, kr, kz, rc))
        return zs, out

    # return the Hankel-domain Green response from source height z_s to observer height z_o.
    # heights are in m from the stack bottom.
    # xi is the radial wavenumber array in 1/m.
    # s is the scalar Laplace frequency in 1/s.
    # each layer uses gamma = sqrt((k_r xi^2 + s rho_c) / k_z) and characteristic admittance Y_c = k_z gamma.
    # the source sees downward and upward admittances in parallel, so theta(z_s) = 1/(Y_down + Y_up).
    # each layer transforms its load Y_L as Y_in = Y_c (Y_L + Y_c tanh(gamma d)) /
    # (Y_c + Y_L tanh(gamma d)).
    # propagation to the observer uses sech(gamma d) / (1 + (Y_L/Y_c) tanh(gamma d)).
    # d is layer thickness in m.
    def green(self, xi, s, z_s, z_o):
        zs, sub = self._split([z_s, z_o])
        n = len(sub)
        gamma = [np.sqrt((kr * xi ** 2 + s * rc) / kz + 0j) for (_, _, kr, kz, rc) in sub]
        y_c = [kz * gg for (_, _, _, kz, _), gg in zip(sub, gamma)]
        tanh_gd = [np.tanh(gg * (z1 - z0)) for (z0, z1, *_), gg in zip(sub, gamma)]
        # admittance looking down at each plane zs[i].
        # at the bottom - infinite (T = 0) or h (Robin)
        y_down = [None] * (n + 1)
        if self.bottom == "dirichlet":
            y_down[0] = np.full(xi.shape, 1e30 + 0j)
        else:
            y_down[0] = np.full(xi.shape, self.h + 0j)
        for i in range(n):
            y_load = y_down[i]
            y_down[i + 1] = y_c[i] * (y_load + y_c[i] * tanh_gd[i]) / (y_c[i] + y_load * tanh_gd[i])
        # admittance looking up at each plane zs[i].
        # the top is adiabatic (zero admittance)
        y_up = [None] * (n + 1)
        y_up[n] = np.zeros(xi.shape, complex)
        for i in range(n - 1, -1, -1):
            y_load = y_up[i + 1]
            y_up[i] = y_c[i] * (y_load + y_c[i] * tanh_gd[i]) / (y_c[i] + y_load * tanh_gd[i])
        i_s = int(np.argmin(np.abs(zs - z_s)))
        i_o = int(np.argmin(np.abs(zs - z_o)))
        theta = 1.0 / (y_down[i_s] + y_up[i_s])
        # cosh(gamma d) with Re(gamma d) clipped at 600 against overflow (the temperature there is ~0 anyway)
        if i_o > i_s:
            for i in range(i_s, i_o):
                cosh_gd = np.cosh(np.minimum(gamma[i].real * (zs[i + 1] - zs[i]), 600)
                                  + 1j * gamma[i].imag * (zs[i + 1] - zs[i]))
                theta = theta / (cosh_gd * (1 + y_up[i + 1] / y_c[i] * tanh_gd[i]))
        elif i_o < i_s:
            for i in range(i_s - 1, i_o - 1, -1):
                cosh_gd = np.cosh(np.minimum(gamma[i].real * (zs[i + 1] - zs[i]), 600)
                                  + 1j * gamma[i].imag * (zs[i + 1] - zs[i]))
                theta = theta / (cosh_gd * (1 + y_down[i] / y_c[i] * tanh_gd[i]))
        return theta

    # return the normalized Hankel transform of a uniform annulus a1 < r < a2.
    # radii a1 and a2 are in m.
    # xi is in 1/m.
    # a1 <= 0 selects a disk.
    # the transform tends to one at zero.
    # for an annulus, O(xi) = 2 (a2 J1(xi a2) - a1 J1(xi a1)) / (xi (a2^2 - a1^2)).
    @staticmethod
    def annulus_transform(xi, a1, a2):
        from scipy.special import j1
        x = np.maximum(xi, 1e-30)
        if a1 <= 0:
            return 2 * a2 * j1(x * a2) / (x * a2 ** 2)
        return 2 * (a2 * j1(x * a2) - a1 * j1(x * a1)) / (x * (a2 ** 2 - a1 ** 2))

    # return H(s) in K/W from a uniform annular source to a volume-average annular observer.
    # src and obs are (inner radius, outer radius, bottom height, top height) in m.
    # heights start at the stack bottom.
    # d is the centre distance in m.
    # s is the Laplace frequency in 1/s.
    # integrate O_src O_obs J0(xi d) G xi / (2 pi) over radial wavenumber xi in 1/m.
    # the Bessel factor averages the displaced victim annulus.
    # use a log lead-in, a linear oscillation-resolving grid, then a log tail.
    # average source and observer heights with n_gauss-point Gauss-Legendre rules.
    def response(self, s, src, obs, d=0.0, n_gauss=4, xi_max=None):
        from scipy.special import j0
        a_max = max(src[1], obs[1], d)
        t_min = min(src[3] - src[2], obs[3] - obs[2])
        xi_max = xi_max or 60.0 / max(t_min, 1e-9)
        gap = d - (src[1] + obs[1])
        if gap > 0:     # separated annuli - spatial detail finer than gap/200 does not reach the observer
            xi_max = min(xi_max, 200.0 / gap)
        dxi = np.pi / (20.0 * (src[1] + obs[1] + d))
        n_lin = int(min(xi_max, 400.0 / (min(src[1] - src[0], obs[1] - obs[0]) + 1e-12)) / dxi) + 1
        n_lin = min(n_lin, 400000)
        # log lead-in (the stack-depth scale 1/L sets the low-xi shape), then a linear grid that resolves the Bessel oscillations, then a log tail up to the film-thickness cutoff
        x0 = 1e-3 / self.z_if[-1]
        xi = np.concatenate([np.geomspace(x0, dxi, 600, endpoint=False), np.linspace(dxi, n_lin * dxi, n_lin),
                             np.geomspace(n_lin * dxi * 1.001, max(xi_max, n_lin * dxi * 1.01), 2000)])
        w = self.annulus_transform(xi, *src[:2]) * self.annulus_transform(xi, *obs[:2]) * j0(xi * d) * xi / (2 * np.pi)
        gx, gw = np.polynomial.legendre.leggauss(n_gauss)
        zs_pts = src[2] + (gx + 1) / 2 * (src[3] - src[2])
        zo_pts = obs[2] + (gx + 1) / 2 * (obs[3] - obs[2])
        G = np.zeros(xi.shape, complex)
        for zs_, ws_ in zip(zs_pts, gw / 2):
            for zo_, wo_ in zip(zo_pts, gw / 2):
                G += ws_ * wo_ * self.green(xi, s, zs_, zo_)
        return complex(np.trapezoid(w * G, xi))


# a laterally uniform stack (a continuous film layer) for the FEM-vs-analytic check.
# robin False - a Dirichlet bottom under a 200 um substrate and a die radius of 600 um.
def layered_check_config(robin: bool):
    cfg = default_config("inring_noundercut", 160.0)
    if not robin:
        cfg.bottom_bc, cfg.sub_um, cfg.die_side_mm = "dirichlet", 200.0, 600.0 * np.sqrt(np.pi) / 1e3
    return cfg


# Rects of the layered check - the plain stack, a continuous Si film, the source annulus "src" (the rib) and an observer annulus "htr" 2-3 um inside it.
def _layered_rects(cfg: ThermalConfig):
    Rd = cfg.die_radius_um
    R, w, tf = cfg.radius_um, cfg.rib_width_um, cfg.film_thick_um
    rects = _stack_rects(cfg, keepout_r=None)
    rects += [Rect("film", 0.0, Rd, 0.0, tf, "si_film", 1),
              Rect("src", R - w / 2, R + w / 2, 0.0, tf, "si_film", 2),
              Rect("htr", R - w / 2 - 3.0, R - w / 2 - 2.0, 0.0, tf, "si_film", 2)]
    return rects


# 1-D nodes through every break point, spacing h_fn(x) inside each interval (stretched to fit exactly).
def _graded_nodes(breaks, h_fn):
    breaks = np.unique(np.asarray(breaks, float))
    out = [breaks[0]]
    for a, b in zip(breaks[:-1], breaks[1:]):
        xs = [a]
        while xs[-1] < b:
            xs.append(xs[-1] + h_fn(xs[-1]))
        n = max(len(xs) - 1, 1)
        if len(xs) > 2 and (xs[-1] - b) > 0.5 * (xs[-1] - xs[-2]):
            n = max(n - 1, 1)
        xs = np.asarray(xs[:n + 1]) if len(xs) > n else np.asarray(xs)
        u = (xs - a) / (xs[-1] - a) if xs[-1] > a else np.linspace(0, 1, n + 1)
        out.extend(list(a + (b - a) * u[1:]))
    return np.unique(np.round(np.array(out), 9))


# Structured, interface-aligned P2-ready triangle mesh for the layered check (independent of gmsh).
def layered_tensor_mesh(cfg: ThermalConfig, rects, scale: float):
    from skfem import MeshTri
    R, w, tf = cfg.radius_um, cfg.rib_width_um, cfg.film_thick_um
    r_lo, r_hi = R - w / 2 - 3.2, R + w / 2 + 0.2
    h0r = 0.04 * scale

    def hr(x):
        dist = max(r_lo - x, x - r_hi, 0.0)
        return min(h0r + 0.15 * dist, 0.02 * cfg.die_radius_um + 1.0)
    rb = [0.0, cfg.die_radius_um] + [rect.r0 for rect in rects] + [rect.r1 for rect in rects]
    rn = _graded_nodes([x for x in rb if 0 <= x <= cfg.die_radius_um], hr)
    h0z = 0.02 * scale

    def hz(x):
        dist = max(-x, x - tf, 0.0)
        return min(h0z + 0.25 * dist, 25.0)
    zb = [rect.z0 for rect in rects] + [rect.z1 for rect in rects]
    zn = _graded_nodes(zb, hz)
    m = MeshTri.init_tensor(rn, zn)
    cen = m.p[:, m.t].mean(axis=1)
    return m.p, m.t, classify(rects, cen[0], cen[1])


# check the axisymmetric FEM against the exact layered solution at DC and in frequency.
# use a structured mesh aligned with the interfaces to make this check independent of gmsh.
# compare the Dirichlet stack at every listed frequency.
# compare the Robin stack only at f >= 100 Hz, where the finite die edge has little effect relative to the laterally infinite analytic stack.
def stage_analytic(fams, films, opts, out):
    results = {}
    f_list = [0.0, 10.0, 1e3, 1e4, 1e5, 1e6, 1e7] if not opts.quick else [0.0, 1e4, 1e6]
    dists = [0.0, 20.0, 50.0, 100.0, 300.0] if not opts.quick else [0.0, 50.0]
    scales = (2.0, 1.0, 0.5) if not opts.quick else (2.0,)
    for case in ("dirichlet_sub200", "robin_sub775"):
        robin = case.startswith("robin")
        cfg = layered_check_config(robin)
        mats = material_table(cfg)
        layers = []
        for (th, m) in [(cfg.sub_um, "si_sub"), (cfg.box_um, "box"), (cfg.film_thick_um, "si_film"),
                        (cfg.clad_um - cfg.film_thick_um, "clad"), (cfg.beol_lo_um, "beol_lo"),
                        (cfg.beol_hi_um, "beol_hi"), (cfg.pass_um, "pass")]:
            layers.append((th * 1e-6, *mats[m]))
        analytic = LayeredAnalytic(layers, "dirichlet" if not robin else "robin", cfg.h_bottom_w_per_m2_k)
        z0 = (cfg.sub_um + cfg.box_um) * 1e-6
        R, w, tf = cfg.radius_um * 1e-6, cfg.rib_width_um * 1e-6, cfg.film_thick_um * 1e-6
        src = (R - w / 2, R + w / 2, z0, z0 + tf)
        htr = (R - w / 2 - 3e-6, R - w / 2 - 2e-6, z0, z0 + tf)
        rects = _layered_rects(cfg)
        fem_vals, dofs = {}, {}
        for sc in scales:
            p, t, reg = layered_tensor_mesh(cfg, rects, sc)
            fem = AxisymFEM(p, t, reg, rects, mats, cfg.z_bot, cfg.bottom_bc, cfg.h_bottom_w_per_m2_k)
            B = fem.restrict(fem.region_vector({"src": 1.0}))[:, None]
            rows = [fem.region_vector({"src": 1.0}), fem.region_vector({"htr": 1.0})]
            r_c = cfg.radius_um - cfg.rib_width_um / 2 + (np.arange(8) + 0.5) / 8 * cfg.rib_width_um
            z_c = (np.arange(4) + 0.5) / 4 * cfg.film_thick_um
            rr, zz = np.meshgrid(r_c, z_c, indexing="ij")
            for d in dists[1:]:
                pts, wts = _annulus_points(rr.ravel(), zz.ravel(), np.ones(rr.size), d, nphi=64)
                rows.append(fem.point_vector(pts, wts))      # area weights r dr dphi (in _annulus_points)
            C = np.vstack([fem.restrict(r) for r in rows])
            fem_vals[sc] = fem.freq(B, C, f_list)[:, 0, :]
            dofs[sc] = int(fem.n)
            log(f"analytic check {case}: FEM scale {sc} done ({fem.n} dofs)")
        recs = []
        Hf = fem_vals[scales[-1]]
        for k, f in enumerate(f_list):
            if robin and f < 100.0:
                continue
            s = 2j * np.pi * f
            for i, (nm, obs, d) in enumerate([("self", src, 0.0), ("heater_annulus", htr, 0.0)]
                                            + [(f"victim@{int(dd)}um", src, dd * 1e-6) for dd in dists[1:]]):
                Ha = analytic.response(s, src, obs, d=d)
                rec = {"case": case, "f_hz": f, "pair": nm, "analytic_k_per_w": [Ha.real, Ha.imag],
                       "fem_k_per_w": [Hf[i, k].real, Hf[i, k].imag],
                       "rel_err": float(abs(Hf[i, k] - Ha) / abs(Ha)),
                       "rel_err_of_self_dc": float(abs(Hf[i, k] - Ha) / abs(fem_vals[scales[-1]][0, 0]))}
                if len(scales) > 1:
                    rec["fem_mesh_change"] = float(abs(fem_vals[scales[-2]][i, k] - Hf[i, k]) / abs(Hf[i, k]))
                recs.append(rec)
        results[case] = {"max_rel_err": max(r["rel_err"] for r in recs),
                         "max_err_of_self_dc": max(r["rel_err_of_self_dc"] for r in recs),
                         "max_rel_err_self_and_heater": max(r["rel_err"] for r in recs if r["pair"] in
                                                            ("self", "heater_annulus")),
                         "fem_dofs": dofs, "records": recs}
        log(f"analytic check {case}: max rel err {results[case]['max_rel_err']:.2e}, "
            f"max err / self DC {results[case]['max_err_of_self_dc']:.2e}")
    payload = {"method": "FEM (structured interface-aligned P2 mesh) vs exact layered Hankel-Laplace solution "
                         "(LayeredAnalytic); laterally uniform stack with a continuous 160 nm Si film; annular volume "
                         "source in the film; observers: the same annulus, an annulus 2-3 um inside, victim annuli "
                         "at distance d", "results": results}
    for fam in fams:
        for film in films:
            update_sidecar(fam, film, "crosscheck_analytic", payload, out)
    _write_aux(out, "crosscheck_analytic", payload)
    return {k: {kk: vv for kk, vv in v.items() if kk != "records"} for k, v in results.items()}


# Stage results are recorded in the sidecars.
# this keeps a copy outside the artefact folder for debugging.
def _write_aux(out, name: str, payload: dict):
    d = pathlib.Path(tempfile.gettempdir()) / "mrm_thermal_stage_cache"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(_jsonable(payload), indent=1))


# VAL-8 - replication of the imec ring
# VAL-8 replicates a published thermal model and measurement of a ring modulator with the machinery of this file.
# Source - Coenen et al., "Thermal modelling of silicon photonic ring modulator with substrate undercut", JLT 40(13), 2022 (author copy, read 2026-10-09. source tag CO22-JLT).
#
# printed in the source -
# the device - a 15 um diameter C-band depletion ring modulator.
# a W metal heater above the Si waveguide, in the oxide below the M1/M2 Cu.
# Table I (k W/(m K), rho kg/m^3, c_p J/(kg K)) - Si 150/2320/700, BOX and SiO2 1/2200/635, W 100/10930/134, Cu 400/8960/390, passivation 10/2200/2300.
# Boundaries - top convection 10 W/(m^2 K), bottom 1e11 W/(m^2 K) (isothermal), adiabatic sides.
# the domain is 16 ring diameters.
# the model has M1, M2 and vias.
# results - heater R_h 5.40 C/mW.
# waveguide eta_h 3.16 C/mW.
# measured 222 +/- 10 pm/mW (2.99 C/mW).
# full UCUT 843 +/- 55 pm/mW. 63 % time constants - heater 4.92 us and waveguide 10.38 us (model), 5 and 10 us (measured) - full UCUT (27 x 45 um^2) 18.1 and 38.1 us (simulated).
# Without Cu in the model, eta_h is 18 % higher (no UCUT).
# CO22-TCPMT - a two-pole fit of a different imec ring (a 14 um double-ring filter, simulated) - 3.18 us (42.7 %) + 13.01 us (57.3 %).
#
# VAL-8a..e freeze the heater/waveguide times, tuning efficiencies and two-pole check in mrm/validation/targets/validation.yaml.
# use mrm.materials for replication.
# imec Table I is a separate variant.
#
# NOT printed (assumed here, and swept) - Si 220 nm, rib 450 nm, slab 70 nm (iSiPP).
# BOX 2 um.
# heater 0.6 um wide (imec CO-EM W heater), 0.1 um thick, 0.45 um above the Si.
# oxide to M1 1.2 um.
# M1-M2 level 1.5 um.
# passivation 1 um.
# substrate 240 um.
# Cu effective fill 0.15 in the M1-M2 level outside a 2 um keep-out.
IMEC_TARGETS = {"VAL-8a_tau_heater_us": 5.0, "VAL-8b_tau_wg_us": 10.0, "VAL-8c_eff_no_ucut_pm_per_mw": 222.0,
                "VAL-8d_eff_full_ucut_pm_per_mw": 843.0,
                "VAL-8e_two_pole": {"tau_us": [3.18, 13.01], "share": [0.427, 0.573]},
                "tolerance": {"VAL-8a": 0.30, "VAL-8b": 0.30, "VAL-8c": 0.25, "VAL-8d": 0.30, "VAL-8e": 0.30},
                "imec_model": {"tau_heater_us": 4.92, "tau_wg_us": 10.38, "eta_h_c_per_mw": 3.16, "r_h_c_per_mw": 5.40,
                               "coupling": 0.584, "ucut_tau_heater_us": 18.1, "ucut_tau_wg_us": 38.1,
                               "ucut_eta_h_c_per_mw": 9.73, "no_cu_eta_ratio": 1.18}}
# (radius, depth) of the full undercut, um - the cylinder with the area of the 27 x 45 um^2 UCUT, 17.5 um deep
IMEC_UCUT = (float(np.sqrt(27.0 * 45.0 / np.pi)), 17.5)


# ThermalConfig of the imec ring (the assumed geometry listed above), with any field overridden by `over`.
def imec_config(**over) -> ThermalConfig:
    base = dict(family="metal_above", film_nm=220.0, lam_m=1.55e-6, width_nm=450.0, slab_nm=70.0, slab_in_um=1.5,
                slab_out_um=1.5, box_um=2.0, sub_um=240.0, die_side_mm=0.24, bottom_bc="dirichlet",
                clad_um=1.2 + 0.22, beol_lo_um=1.5, beol_hi_um=0.5, pass_um=1.0, fill_lo=0.15, fill_hi=0.0,
                via_ratio=0.1, keepout_um=2.0, metal_gap_um=0.45, metal_width_um=0.6, metal_thick_um=0.1,
                metal="w_film", tbr_shell_um=0.0, mode_weight="femwell", undercut_margin_um=0.0)
    base.update(over)
    return ThermalConfig(**base)


# the material table from Table I of Coenen 2022 (CO22-JLT), in the form of `material_table`.
# a variant only - the nominal replication uses mrm.materials.
def imec_material_table(cfg: ThermalConfig) -> dict:
    rc = lambda rho, cp: rho * cp  # noqa: E731
    si = (150.0, 150.0, rc(2320, 700))
    ox = (1.0, 1.0, rc(2200, 635))
    cu = (400.0, rc(8960, 390))
    f = cfg.fill_lo
    beol = (f * cu[0] + (1 - f) * ox[0], cfg.via_ratio * f * cu[0] + ox[0] / max(1 - f, 1e-6),
            f * cu[1] + (1 - f) * ox[2])
    return {"si_sub": si, "box": ox, "clad": ox, "si_film": si, "si_slab": si, "si_heater": si, "si_cmos": si,
            "beol_lo": beol, "beol_hi": ox, "beol_lo_ko": ox, "beol_hi_ko": ox, "pass": (10.0, 10.0, rc(2200, 2300)),
            "air": (cfg.air_k_w_per_m_k, cfg.air_k_w_per_m_k, AIR_RHO_C_J_PER_M3_K),
            "metal": (100.0, 100.0, rc(10930, 134)), "tbr": ox}


# n_eff of the rib TE0 (bent at R) from femwell with mrm.materials indices at (lambda, T).
def _neff_femwell(cfg: ThermalConfig, lam_m: float, t_k: float) -> float:
    c2 = dataclasses.replace(cfg, lam_m=lam_m, t_k=t_k, mode_weight="femwell")
    return float(_mode_weight_impl(c2).info["n_eff"])


# dlambda/dT of the ring from femwell n_eff by central differences (+/-10 K and +/-5 nm).
# dlambda/dT = (lambda / n_g) (dn_eff/dT + n_eff alpha_L), with n_g = n_eff - lambda dn_eff/dlambda and alpha_L the linear thermal expansion of Si (1/K).
# results in pm/K.
def _dlambda_dt_arrays(cfg: ThermalConfig) -> dict:
    lam, T = cfg.lam_m, cfg.t_k
    n0 = _neff_femwell(cfg, lam, T)
    dT = 10.0
    dn_dT = (_neff_femwell(cfg, lam, T + dT) - _neff_femwell(cfg, lam, T - dT)) / (2 * dT)
    dl = 5e-9
    dn_dl = (_neff_femwell(cfg, lam + dl, T) - _neff_femwell(cfg, lam - dl, T)) / (2 * dl)
    ng = n0 - lam * dn_dl
    a_l = float(materials.alpha_l_si_per_k(T))
    return {"n_eff": n0, "n_g": ng, "dneff_dt_per_k": dn_dT, "alpha_l_per_k": a_l,
            "dlambda_dt_pm_per_k": lam / ng * (dn_dT + n0 * a_l) * 1e12,
            "dlambda_dt_thermo_optic_only_pm_per_k": lam / ng * dn_dT * 1e12,
            "method": "femwell bent TE0 (R = %.2f um), central differences +/-10 K and +/-5 nm, mrm.materials" %
                      cfg.radius_um}


# Our own dlambda/dT of a ring cross-section (see `_dlambda_dt_arrays`), run in a subprocess so that the femwell memory goes back to the OS.
def mode_dlambda_dt(cfg: ThermalConfig) -> dict:
    import concurrent.futures as cf
    import multiprocessing as mp
    with cf.ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
        return ex.submit(_dlambda_dt_arrays, cfg).result()


# one axisymmetric FEM run of the imec ring - the heater source and the VAL-8 observers.
# material_set - "mrm" (mrm.materials) or "imec_table1" (`imec_material_table`).
# undercut - (radius, depth), um, of an air cavity under the ring, or None.
# Observers - the rib volume average (imec's waveguide node), the heater, and with `mw` the mode-weighted ring observer (then that one is the waveguide).
# returns the gains (C/mW), the 63 % times (us), the heater-to-waveguide coupling and, with two_pole, a two-pole Foster fit.
def imec_run(cfg: ThermalConfig, scale: float, material_set: str = "mrm", undercut=None, mw: ModeWeight | None = None,
             two_pole: bool = True) -> dict:
    rects = ring_geometry(cfg)
    if undercut is not None:
        r_uc, depth = undercut
        rects.append(Rect("undercut", 0.0, r_uc, -cfg.box_um - depth, -cfg.box_um, "air", 6))
    spec = mesh_spec_for(cfg, rects, scale, "ring")
    p, t, reg = mesh_axisym(rects, spec)
    mats = imec_material_table(cfg) if material_set == "imec_table1" else material_table(cfg)
    fem = AxisymFEM(p, t, reg, rects, mats, cfg.z_bot, cfg.bottom_bc, cfg.h_bottom_w_per_m2_k)
    b_heater = fem.restrict(fem.region_vector({"heater0": 1.0}))
    rows = [fem.region_vector({"rib": 1.0}), fem.region_vector({"heater0": 1.0})]   # imec - rib volume average
    if mw is not None:
        rows.append(fem.point_vector(np.vstack([mw.r, mw.z]), mw.w_obs * mw.r))
    C = np.vstack([fem.restrict(r) for r in rows])
    B = b_heater[:, None]
    dc = fem.dc(B, C)
    fem.release()
    fm = fem.krylov_modal(B, C, per_decade=3.0)
    t63 = fm.t_frac()
    out = {"eta_h_rib_c_per_mw": dc[0, 0] * 1e-3, "r_h_c_per_mw": dc[1, 0] * 1e-3,
           "tau_wg_rib_us": t63[0, 0] * 1e6, "tau_heater_us": t63[1, 0] * 1e6, "dofs": int(fem.n), "scale": scale,
           "materials": material_set}
    row_wg = 2 if mw is not None else 0
    out["eta_h_c_per_mw"] = dc[row_wg, 0] * 1e-3
    out["tau_wg_us"] = t63[row_wg, 0] * 1e6
    out["coupling"] = dc[row_wg, 0] / dc[1, 0]
    if two_pole:
        tt = np.logspace(-8, -2, 241)
        ff = F_FIT_HZ[F_FIT_HZ <= 1e7]
        y = fm.step(tt)[row_wg, 0]
        # two poles, started log-spaced over [1 us, 100 us], fitted to the waveguide response of this run
        taus2, res2, _ = mor.fit_common_foster(ff, fm.freq(ff)[row_wg], tt, y[None], np.array([dc[row_wg, 0]]), 2,
                                               1e-6, 1e-4, polish=True, vf_iter=20)
        order = np.argsort(taus2)
        out["two_pole_fit"] = {"tau_us": (taus2[order] * 1e6).tolist(),
                               "share": (res2[0][order] / dc[row_wg, 0]).tolist()}
    return out


# Stage "val8" - replicate the imec metal-heater ring (targets VAL-8a..e) with our materials on the printed stack.
# VAL-8a and VAL-8b - the 63 % times of the heater and the waveguide.
# VAL-8c and VAL-8d - the tuning efficiency without and with the full undercut (FEM gain x our dlambda/dT).
# VAL-8e - the two-pole fit (a cross-check only).
# Full runs add the sweeps of the unprinted geometry and a bounded geometry search.
# Writes thermal_val8_imec.json and its sidecar into `out` and returns the comparison.
def stage_val8(fams, films, opts, out):
    scales = (2.0, 1.414, 1.0) if not opts.quick else (3.0,)
    cfg0 = imec_config(mode_weight="uniform_core" if opts.quick else "femwell")
    mw = mode_weight(cfg0) if not opts.quick else None
    dlambda_dt = (mode_dlambda_dt(cfg0) if not opts.quick
                  else {"dlambda_dt_pm_per_k": 74.2, "method": "quick: imec 74.2"})
    log(f"VAL-8 imec rib (our materials): {dlambda_dt}")
    levels = {}
    for sc in scales:
        levels[sc] = imec_run(cfg0, sc, mw=mw)
        log(f"VAL-8 nominal scale {sc}: {levels[sc]}")
    nominal = levels[scales[-1]]
    ucut = imec_run(cfg0, scales[-1], undercut=IMEC_UCUT, mw=mw)
    pm_per_k = dlambda_dt["dlambda_dt_pm_per_k"]
    pred = {"VAL-8a_tau_heater_us": nominal["tau_heater_us"], "VAL-8b_tau_wg_us": nominal["tau_wg_us"],
            "VAL-8c_eff_no_ucut_pm_per_mw": nominal["eta_h_c_per_mw"] * pm_per_k,
            "VAL-8d_eff_full_ucut_pm_per_mw": ucut["eta_h_c_per_mw"] * pm_per_k,
            "VAL-8e_two_pole": nominal.get("two_pole_fit")}
    targets = IMEC_TARGETS
    comp = {}
    for k in ("VAL-8a_tau_heater_us", "VAL-8b_tau_wg_us", "VAL-8c_eff_no_ucut_pm_per_mw",
              "VAL-8d_eff_full_ucut_pm_per_mw"):
        tid = k[:6]
        rel = pred[k] / targets[k] - 1
        comp[tid] = {"predicted": pred[k], "target": targets[k], "rel_err": rel, "tolerance": targets["tolerance"][tid],
                     "pass": bool(abs(rel) <= targets["tolerance"][tid])}
    if pred["VAL-8e_two_pole"]:
        tp = pred["VAL-8e_two_pole"]
        comp["VAL-8e"] = {"predicted": tp, "target": targets["VAL-8e_two_pole"], "status": "cross_check",
                          "rel_err_tau": [tp["tau_us"][i] / targets["VAL-8e_two_pole"]["tau_us"][i] - 1
                                          for i in range(2)]}
    comp["mesh_change_last_level"] = {k: levels[scales[-1]][k] / levels[scales[-2]][k] - 1
                                      for k in ("tau_heater_us", "tau_wg_us", "eta_h_c_per_mw")} \
        if len(scales) > 1 else None
    variants = {"full_ucut": ucut}
    if not opts.quick:
        sweeps = {"imec_table1_materials": dict(), "heater_gap_0p3um": dict(metal_gap_um=0.3),
                  "heater_gap_0p8um": dict(metal_gap_um=0.8), "heater_width_1p5um": dict(metal_width_um=1.5),
                  "heater_width_3um": dict(metal_width_um=3.0), "substrate_100um": dict(sub_um=100.0),
                  "substrate_750um": dict(sub_um=750.0, die_side_mm=0.75), "no_beol_cu": dict(fill_lo=0.0),
                  "beol_cu_fill_0p3": dict(fill_lo=0.3), "beol_keepout_0p5um": dict(keepout_um=0.5),
                  "with_metal_tbr": dict(tbr_shell_um=0.02), "beol_4um": dict(beol_lo_um=4.0)}
        for name, over in sweeps.items():
            mats = "imec_table1" if name == "imec_table1_materials" else "mrm"
            variants[name] = imec_run(imec_config(**over), scales[-1], material_set=mats, mw=mw, two_pole=False)
            v = variants[name]
            log(f"VAL-8 {name}: tau_h {v['tau_heater_us']:.2f} tau_wg {v['tau_wg_us']:.2f} us, "
                f"eta {v['eta_h_c_per_mw']:.2f} C/mW")
        variants["imec_table1_full_ucut"] = imec_run(imec_config(), scales[-1], material_set="imec_table1",
                                                     undercut=IMEC_UCUT, mw=mw, two_pole=False)
        # search assumed geometry for stacks that reproduce both measured times and tuning efficiency.
        # this diagnostic does not feed the Lightmatter model.
        # score is the RMS log ratio to VAL-8a (heater time), VAL-8b (waveguide time) and VAL-8c (efficiency).
        # zero meets all three exactly.
        grid = []
        for wh in (0.6, 1.5, 3.0):
            for gap in (0.3, 0.8):
                for ko in (0.5, 5.0):
                    for blo in (1.5, 4.0):
                        over = dict(metal_width_um=wh, metal_gap_um=gap, keepout_um=ko, beol_lo_um=blo,
                                    metal_thick_um=0.15)
                        r = imec_run(imec_config(**over), 2.0, mw=mw, two_pole=False)
                        r["override"] = over
                        r["score"] = float(np.sqrt(np.mean(np.log([
                            r["tau_heater_us"] / targets["VAL-8a_tau_heater_us"],
                            r["tau_wg_us"] / targets["VAL-8b_tau_wg_us"],
                            r["eta_h_c_per_mw"] * pm_per_k / targets["VAL-8c_eff_no_ucut_pm_per_mw"]]) ** 2)))
                        grid.append(r)
        grid.sort(key=lambda r: r["score"])
        variants["geometry_search"] = {
            "n": len(grid), "tau_wg_us_range": [min(g["tau_wg_us"] for g in grid), max(g["tau_wg_us"] for g in grid)],
            "tau_heater_us_range": [min(g["tau_heater_us"] for g in grid), max(g["tau_heater_us"] for g in grid)],
            "eff_pm_per_mw_range": [min(g["eta_h_c_per_mw"] for g in grid) * pm_per_k,
                                    max(g["eta_h_c_per_mw"] for g in grid) * pm_per_k],
            "best": [{k: g[k] for k in ("override", "score", "tau_heater_us", "tau_wg_us", "eta_h_c_per_mw",
                                        "r_h_c_per_mw")} for g in grid[:5]]}
        log(f"VAL-8 geometry search: {variants['geometry_search']}")
    payload = {"schema": SCHEMA_VAL8, "target_ids": ["VAL-8a", "VAL-8b", "VAL-8c", "VAL-8d", "VAL-8e"],
               "source": "Coenen et al., JLT 40(13) 4357 (2022), Tables I-IV, Figs. 6, 10, 16; CO22-TCPMT Table I",
               "targets": targets, "predicted": pred, "comparison": comp, "nominal": nominal, "mesh_levels": levels,
               "dlambda_dt": dlambda_dt, "variants": variants,
               "assumptions": "replication with mrm.materials on the printed geometry and boundary conditions; the "
                              "dimensions imec does not print are assumed (imec_config) and swept; tau = 63 % time of "
                              "the step response; heater node = heater_resistor observer, waveguide = femwell TE0 "
                              "mode-weighted ring observer (the rib volume average is also given)",
               "config": imec_config().to_dict(), "tool_versions": tool_versions(),
               "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    path = pathlib.Path(out) / "thermal_val8_imec.json"
    path.write_text(json.dumps(_jsonable(payload), indent=1))
    write_val8_sidecar(path)
    log(f"VAL-8: {comp}")
    return comp


# write thermal_val8_imec.sidecar.json and return its path.
# copy the schema, file hash, inputs, solver versions, mesh and validation from the stored data file.
# read current material provenance separately.
# no solver is required.
def write_val8_sidecar(path) -> pathlib.Path:
    path = pathlib.Path(path)
    d = json.loads(path.read_text())
    comp = d.get("comparison", {})
    nom = d.get("nominal", {})
    side = {
        "schema": d.get("schema", SCHEMA_VAL8), "data_file": path.name, "sha256": sha256_file(path),
        "created_utc": d.get("created_utc"),
        "sidecar_written_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inputs": {"config": d.get("config"), "assumptions": d.get("assumptions"), "source": d.get("source"),
                   "targets": d.get("targets"), "materials_set": nom.get("materials"),
                   "materials": materials.materials_provenance(),
                   "materials_note": "the data file does not record the materials sha256: this block is read when "
                                     "the sidecar is written; it describes the run only while mrm/data/materials.json "
                                     "is unchanged since created_utc (check with git log)",
                   "dlambda_dt": d.get("dlambda_dt")},
        "tool_versions": d.get("tool_versions"),
        "mesh": {"element": "P2 triangle, axisymmetric",
                 "levels": {k: {"scale": v.get("scale"), "dofs": v.get("dofs")}
                            for k, v in (d.get("mesh_levels") or {}).items()},
                 "production_scale": nom.get("scale"),
                 "mesh_change_last_level": comp.get("mesh_change_last_level")},
        "validation": {tid: {k: c[k] for k in ("predicted", "target", "rel_err", "rel_err_tau", "tolerance", "pass",
                                               "status") if k in c}
                       for tid, c in comp.items() if tid.startswith("VAL-")},
        "note": "07 VAL-8 replication (validation, not calibration); the data file holds the variants and the bounded "
                "geometry search"}
    sp = path.with_name(path.stem + ".sidecar.json")
    sp.write_text(json.dumps(_jsonable(side), indent=1) + "\n")
    return sp


# propagate stage (no solver)
# rom_dc_scale per dlambda/dT hypothesis for every g25_consistency variant - (FSR/P_FSR) / (Z * dlambda/dT).
# g25 - the stored g25_consistency record.
# hyp - the hypotheses of `dlambda_dt_hypotheses`.
def g25_rom_dc_scales(g25: dict, hyp: dict) -> list:
    eff = float(g25["efficiency_nm_per_mw"])
    return [{h: eff * 1e3 / hv["pm_per_k"] / v["z_heater_ring_k_per_mw"] for h, hv in hyp.items()}
            for v in g25["variants"]]


# select stored analytic-check records with relative disagreement above rel.
# also give |H_analytic| relative to the self response.
# use self DC when present, otherwise the largest sampled self response, as in the Robin check.
# this separates large relative error on a tiny response from a large absolute discrepancy.
# fem_mesh_change is absent for one-level runs.
def analytic_disagreements(ca: dict, rel: float = 0.01) -> dict:
    out = []
    for case, r in ca["results"].items():
        recs = r.get("records", [])
        self_dc = next((abs(complex(*x["analytic_k_per_w"])) for x in recs if x["pair"] == "self" and x["f_hz"] == 0.0),
                       None) or max(abs(complex(*x["analytic_k_per_w"])) for x in recs if x["pair"] == "self")
        for x in recs:
            if abs(x["rel_err"]) > rel:
                out.append({"case": case, "pair": x["pair"], "f_hz": x["f_hz"], "rel_err": x["rel_err"],
                            "response_of_self_dc": abs(complex(*x["analytic_k_per_w"])) / self_dc,
                            "err_of_self_dc": x["rel_err_of_self_dc"], "fem_mesh_change": x.get("fem_mesh_change")})
    big = [x for x in out if x["response_of_self_dc"] >= 1e-5]
    emax = max((abs(x["err_of_self_dc"]) for x in out), default=0.0)
    return {"threshold_rel": rel, "n": len(out), "records": out, "max_err_of_self_dc": emax,
            "note": f"every point listed has an absolute error <= {emax:.3g} of the self DC; points whose response is "
                    f">= 1e-5 of the self DC: {sorted({(x['pair'], x['f_hz']) for x in big})} (cause, Hankel "
                    "quadrature or FEM, not separated; the FEM mesh change there is listed and is far smaller than "
                    "the disagreement)"}


# Bookkeeping derived from numbers that a sidecar already holds (no solver. used by --stage propagate).
# fill mesh.convergence.conservative_bound, inputs.assumption_ranges, and rom.taus_note.
# record analytic mismatches in stages.crosscheck_analytic.disagreements_above_1pct.
# recompute g25_consistency rom_dc_scale for each current dlambda/dT hypothesis.
# use the same hypothesis set as rom_dc_scale.
# Changes `d` in place and returns it.
def derive_sidecar_fields(d: dict, family: str, film_nm: float) -> dict:
    conv = (d.get("mesh") or {}).get("convergence")
    if conv and conv.get("richardson") and len(conv.get("levels", [])) >= 3:
        conv["conservative_bound"] = conservative_mesh_bound(conv)
    d.setdefault("inputs", {})["assumption_ranges"] = assumption_ranges(family, film_nm)
    if "rom" in d:
        d["rom"]["taus_note"] = TAUS_NOTE
    ca = (d.get("stages") or {}).get("crosscheck_analytic") or {}
    if ca.get("results"):
        ca["disagreements_above_1pct"] = analytic_disagreements(ca)
    g25 = ((d.get("stages") or {}).get("uncertainty") or {}).get("g25_consistency")
    if g25 and g25.get("variants"):
        hyp = dlambda_dt_hypotheses(film_nm)
        for v, sc in zip(g25["variants"], g25_rom_dc_scales(g25, hyp)):
            v["rom_dc_scale_by_hypothesis"] = sc
        g25["dlambda_dt_hypotheses"] = hyp
        g25["hypotheses_note"] = ("rom_dc_scale_by_hypothesis re-evaluated by --stage propagate from the stored "
                                  "z_heater_ring_k_per_mw with the hypotheses above (the same set as rom_dc_scale)")
    return d


# refresh sidecar diagnostics from stored numbers without running a solver.
# rewrite the VAL-8 sidecar, refresh rom_dc_scale with available optical-mode artefacts, and add derive_sidecar_fields bookkeeping.
# copy the default family's analytic and 3-D bank records into the other sidecars.
# the default reference is inring_noundercut with a 160 nm film.
def stage_propagate(fams, films, opts, out):
    v8 = pathlib.Path(out) / "thermal_val8_imec.json"
    if v8.exists():
        write_val8_sidecar(v8)
    # refresh the rom_dc_scale diagnostic with whatever modes artefacts exist now (H_solver from modes_rib<film>)
    for fam in FAMILIES:
        for film in FILMS:
            _, js = artefact_paths(fam, film, out)
            if js.exists():
                d = json.loads(js.read_text())
                z = d["summary"]["z_heater_ring_k_per_mw"] * 1e3
                update_sidecar(fam, film, "top", {"rom_dc_scale": rom_dc_scale(z, film)}, out)
                d = json.loads(js.read_text())
                derive_sidecar_fields(d, fam, film)
                d["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                js.write_text(json.dumps(_jsonable(d), indent=1))
    _, js0 = artefact_paths("inring_noundercut", 160, out)
    if not js0.exists():
        return {"propagated": 0}
    d0 = json.loads(js0.read_text())
    st0 = d0.get("stages", {})
    sup = None
    if "max_step_err_frac_all" in (st0.get("crosscheck_3d", {}).get("bank") or {}):
        sup = superposition_record(st0["crosscheck_3d"])
        update_sidecar("inring_noundercut", 160, "validation", sup, out)
    elif d0.get("validation", {}).get("superposition_rel_err") is not None:
        sup = {k: d0["validation"][k] for k in ("superposition_rel_err", "superposition_note", "superposition_target",
                                                "superposition_pass") if k in d0["validation"]}
    n = 0
    for fam in FAMILIES:
        for film in FILMS:
            if (fam, film) == ("inring_noundercut", 160):
                continue
            if "crosscheck_analytic" in st0:      # a machinery check (family independent) - a reference + key numbers
                ca = st0["crosscheck_analytic"]
                n += update_sidecar(fam, film, "crosscheck_analytic", {
                    "see": "thermal_rom_inring_noundercut_160.json", "method": ca.get("method"),
                    "max_err_of_self_dc": {c: r.get("max_err_of_self_dc") for c, r in ca.get("results", {}).items()},
                    "note": "FEM machinery vs the exact layered solution, run once on the default stack"}, out)
            if "crosscheck_3d" in st0:
                update_sidecar(fam, film, "crosscheck_3d", {"see": "thermal_rom_inring_noundercut_160.json",
                                                             "note": "3-D bank run on the default family only"}, out)
            if sup is not None:
                update_sidecar(fam, film, "validation", sup, out)
    return {"propagated": n, "superposition": sup}


# command line
# --stage choices.
# --stage all (the default) runs them in this order, explicit --stage flags in the order given
STAGES = ("extract", "uncertainty", "analytic", "3d", "val8", "propagate")


# Command line - run the chosen stages (default - all) for the chosen families and films.
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mrm.params.extraction.thermal_fem", description='Heat-conduction FEM of a ring modulator in its chip stack, reduced to the thermal ROM that the simulator reads.')
    ap.add_argument("--family", choices=FAMILIES, action="append")
    ap.add_argument("--film", type=int, choices=FILMS, action="append")
    ap.add_argument("--stage", choices=STAGES + ("all",), action="append")
    ap.add_argument("--quick", action="store_true", help="cheap run used by the tests (writes to a temp dir)")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="output directory (default mrm/data/extracted)")
    ap.add_argument("--h3d-levels", type=float, nargs="+", default=None,
                    help="3-D stage: single-ring mesh sizes at the ring, coarse to fine, um (default 0.5 0.35)")
    ap.add_argument("--h3d-bank", type=float, default=None, help="3-D stage: bank mesh size at the rings, um "
                                                                  "(default 0.4)")
    a = ap.parse_args(argv)
    fams = a.family or list(FAMILIES)
    films = a.film or list(FILMS)
    stages = a.stage or ["all"]
    if "all" in stages:
        stages = list(STAGES)
    opts = RunOptions.quick_options() if a.quick else RunOptions()
    if a.h3d_levels:
        opts = dataclasses.replace(opts, h3d_levels=tuple(sorted(a.h3d_levels, reverse=True)))
    if a.h3d_bank is not None:
        opts = dataclasses.replace(opts, h3d_bank=float(a.h3d_bank))
    out = a.out or (pathlib.Path(tempfile.gettempdir()) / "mrm_thermal_quick" if a.quick else OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    log(f"stages {stages}, families {fams}, films {films}, out {out}")
    results = {}
    for st in stages:
        fn = globals()[f"stage_{st.replace('3d', 'three_d')}"]        # stage "3d" -> stage_three_d
        results[st] = fn(fams, films, opts, out)
    log("done")
    print(json.dumps(_jsonable({k: v for k, v in results.items() if k != "extract"}), indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
