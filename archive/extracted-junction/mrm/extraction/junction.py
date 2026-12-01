# Junction extraction - solve the carriers of the PN junction against bias and turn them into the junction table.
# read this first - reverse bias widens the depletion region.
# it removes free carriers from the optical mode, which raises n_eff and lowers free-carrier absorption.
# `extract` runs the offline DEVSIM and femwell solves for one cross-section and topology.
# `build_reports` compares the result with CAL-5 resonance shifts, CAL-10 EO bandwidth, and the held-out VAL-3 EO bandwidth.
# `main` is the command-line entry point.
# what does the simulator read?
# `junction_<xsec>.json` uses schema `junction/1`.
# the simulator reads this table
# when fidelity.junction_model = lut.
# the g26 default uses the analytic depletion law in mrm.plant.electrical.analytic_junction_table.
# see docs/ARCHITECTURE.md, '5. Artefact formats'.
# geometry and doping are assumptions.
# the Jacobian records their effects.
# DEVSIM solves the carriers and the fringe field through the oxide.
# femwell supplies the TE0 index-weight density for the carrier overlap.
# the index weight gives dn_eff/dn for a region.
# it is not that region's power fraction.
# Saved values use SI units - m, F/m, ohm*m, and 1/m.
# femwell uses um.
# DEVSIM uses cm.
# run through the memory guard - a --heavy job has a 6 GB cap and holds the machine-wide lock.
# .venv/bin/python tools/memguard.py --heavy -- .venv/bin/python -m mrm.extraction.junction [--quick]
# use --mesh-report for mesh counts and memory estimates.
# use --postprocess to update sidecars from stored data.
# Neither helper runs a solver.
# the defaults reproduce the committed rib160 L-shape extraction settings.
# see docs/handoff/extract_junction.md, 'Memory cap', for finer meshes that fit within 6 GB.
from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import datetime
import hashlib
import io
import json
import math
import os
import pathlib
import platform
import sys
import tempfile
import time
import warnings

import numpy as np

from mrm import materials
from mrm.material_properties.carriers import physics_carrier_response_for_fit
from mrm.units import C0, EPS0, K_B, Q_E

SCHEMA = "junction/1"                         # schema name written into the artefact
LAMBDA0_M = 1.31e-6                           # design wavelength, m
T_REF_K = 298.15                              # 25 C, the reference of the modes artefacts (common.T_REF_C), K
V_MIN, V_MAX = -0.5, 4.0                      # reverse-bias grid of the table, V (forward bias is negative)
V_STEP_FULL, V_STEP_QUICK = 0.05, 0.25        # bias step of the full and the --quick grid, V
EPS_SI_R = 11.7                               # static relative permittivity of Si (replaces DEVSIM's 11.1)
EPS_SIO2_R = 3.9                              # static relative permittivity of SiO2
OUT_DIR = pathlib.Path(__file__).resolve().parents[1] / "data" / "extracted"   # committed artefacts

# calibration targets
# only the numbers that the reports compare against (the G25 measurements - docs/VALIDATION.md lists the targets).
CAL5_V = (0.8, 1.2, 1.6)                      # CAL-5 reverse biases, V
CAL5_SHIFT_PM = (56.4, 66.8, 84.4)            # CAL-5 cumulative red shift at those biases, pm (the G25 read-off as recorded in the textbook's MOD_SHIFT_PM - not verified)
CAL5_AVG_PM_PER_V = 52.8                      # CAL-5 average shift over 0 to 1.6 V reverse, pm/V
CAL10_GHZ, CAL10_SIGMA_GHZ = 30.9, 2.0        # CAL-10 - EO bandwidth at -1 V and its sigma, GHz (G25 population)
VAL3_GHZ, VAL3_TOL_GHZ = 35.4, 3.0            # VAL-3 - EO bandwidth at -2 V and its tolerance, GHz (held out - reported, never fitted)
Q_I_RANGE = (7000.0, 8400.0)                  # intrinsic Q, about 2 Q_L near critical coupling
Q_L_RANGE = (3500.0, 4200.0)                  # CAL-1 - loaded Q
P_RING_R_UM = 7.5                             # ring radius, um - "~15 um diameter" (LM26-S, HC) and the GF PDK radius
# FSR hypotheses (nominal, low, high), THz.
# Window B (the printed 1.8 THz design) is the default and window A the alternative.
# There are two stress cases - "G25 cluster" (from the G25 wafer maps and the 15 um diameter) and "PDK size" (R = 7.5 um at n_g 3.9-4.04).
FSR_HYPOTHESES_THZ = {"window_B": (1.80, 1.72, 1.88), "window_A": (1.40, 1.32, 1.48),
                      "stress_G25_cluster": (1.53, 1.52, 1.54), "stress_PDK_size": (1.60, 1.58, 1.63)}
H86_PM_PER_K = 85.9                           # dlambda/dT, pm/K - the printed ~15 GHz/K at 1310 nm


# assumed cross-section and doping
# assumed rib cross-section of the junction solve.
# Lengths in nm, r_ref_um in um.
# GF 45SPCLO prints a 160 nm photonics film and a partial etch, but not the etch depth (slab_nm).
# the 400 nm width is the Lightmatter render (docs/research/01_lightmatter_public.md, '2.1 Platform and geometry').
# `r_ref_um` is the bend radius of the mode solve.
# `box` and `clad` name the SiO2 index models of mrm.materials.
@dataclasses.dataclass(frozen=True)
class XSec:
    name: str
    width_nm: float
    film_nm: float
    slab_nm: float
    sidewall_deg: float = 90.0
    box: str = "thermal"
    clad: str = "beol"
    r_ref_um: float = P_RING_R_UM

    # the cross-section as a plain dict (the `xsec` record of the artefact).
    def as_dict(self):
        return dataclasses.asdict(self)


# the two film hypotheses (160 nm printed for 45SPCLO, 200 nm the alternative).
# same width - the slab scales with the film (slab/film about 0.38-0.40).
XSECS = {
    "rib160": XSec("rib160", 400.0, 160.0, 60.0),
    "rib200": XSec("rib200", 400.0, 200.0, 80.0),
}
# assumed geometry ranges per cross-section, nm.
# they are the same as in the modes artefacts (`ranges_nm` of mrm.extraction.common.XSECS), so the runtime propagates one range per input.
# the committed rib160 artefact (2026-10-09) recorded one shared range with film 155-205 nm, which spans both film hypotheses.
# Its sidecar says so (inputs.range_notes).
GEOMETRY_RANGES_BY_XSEC = {
    "rib160": {"width_nm": (360.0, 450.0), "film_nm": (150.0, 170.0), "slab_nm": (40.0, 100.0)},
    "rib200": {"width_nm": (360.0, 450.0), "film_nm": (190.0, 210.0), "slab_nm": (50.0, 120.0)},
}
GEOMETRY_RANGES_NM = GEOMETRY_RANGES_BY_XSEC["rib160"]     # fallback for a cross-section without its own ranges
# Geometry inputs that are assumed without a range (not swept).
# the text is saved in the artefact.
GEOMETRY_UNRANGED = {"sidewall_deg": "90 deg assumed (vertical sidewall); not swept, no range (as in the modes "
                                     "artefacts); listed in uncertainty.model.not_modelled"}
# Where each geometry value comes from.
# the text is saved in the artefact's sidecar - the committed artefacts keep the text of their extraction run.
GEOMETRY_PROVENANCE = {
    "width_nm": "assumed: Lightmatter render 400 x 200 nm (SMTAI); BU 45CLO rib 410 nm",
    "film_nm": "printed for 45SPCLO (160 nm, GF-IMAPS); 200 nm (the SMTAI render) is the alternative",
    "slab_nm": "assumed: partial-etch depth not public (GF-IMAPS stack data); slab/film ~0.38-0.40, cf. 90/220",
    "r_ref_um": "the modes artefact's r_ref (self-consistent radius for the printed 1.8 THz design FSR) when it "
                "exists, else the same self-consistency computed here",
}
FSR_DESIGN_HZ = 1.8e12          # printed design FSR, Hz - it sets r_ref when the modes artefact is absent


# assumed PN doping of the rib.
# no 45SPCLO or Lightmatter value is public.
# Coordinates - x = 0 at the rib centre (x > 0 is the outer side of the ring), y = 0 at the BOX top, both in nm.
# Densities in cm^-3.
# `topology="lateral"` - the p body (N_A) is at x < x_j and the n body (N_D) at x > x_j, with x_j = `junction_offset_nm`.
# `topology="lshape"` - the n body is the top layer y >= `y_junction_nm` (a shallow counter-doping implant, which 45CLO offers - source BU-45CLO), joined to the n side of the rib for x >= x_j.
# the p body is the rest (bottom left).
# so the junction runs horizontally across the rib from the p-side sidewall to x_j, and vertically from x_j down to the BOX.
# both topologies - the intermediate P+/N+ implants start `plus_gap_nm` outside the rib edge, the contact P++/N++ implants start `pp_gap_nm` outside it, and the ohmic contacts sit on the slab ends, `contact_gap_nm` outside the rib edge.
# each doping step is an error function of width `grading_nm` (the junction) or `plus_grading_nm` (the implant edges).
# by default (`outer_side = "n"`) the n body is on the outer side and the p side faces the ring centre, so the bend pushes the mode toward the n side.
# the Jacobian stores the effect of the mirrored choice (p outside).
# `contact_rho_ohm_cm2` (ohm cm^2) and `contact_width_nm` set the contact resistance.
@dataclasses.dataclass(frozen=True)
class Doping:
    topology: str = "lateral"
    y_junction_nm: float = 90.0
    na_cm3: float = 2.0e18
    nd_cm3: float = 2.0e18
    junction_offset_nm: float = 0.0
    grading_nm: float = 2.0
    plus_gap_nm: float = 250.0
    n_plus_cm3: float = 1.0e19
    pp_gap_nm: float = 600.0
    n_pp_cm3: float = 1.0e20
    contact_gap_nm: float = 1000.0
    plus_grading_nm: float = 20.0
    outer_side: str = "n"
    contact_rho_ohm_cm2: float = 1.0e-7
    contact_width_nm: float = 300.0

    # the doping as a plain dict (the `doping` record of the artefact).
    def as_dict(self):
        return dataclasses.asdict(self)


DOPING_NOMINAL = Doping()         # the generic defaults - nominal_doping() sets the topology-specific values
TOPOLOGIES = ("lshape", "lateral")
DEFAULT_TOPOLOGY = "lshape"       # writes junction_<xsec>.json - the other topology gets a suffix
FILL_NOMINAL = 0.85               # assumed junction coverage of the ring (contact / heater breaks) - range 0.7-0.95
SELECT_LEVELS = (5e17, 7e17, 1e18, 1.5e18, 2e18, 3e18, 5e18)   # body doping levels that select_doping tries, cm^-3
# assumed ranges of the doping inputs (densities cm^-3, lengths nm, contact resistivity ohm cm^2).
# doping_ranges() makes the junction offset relative to its nominal value.
DOPING_RANGES = {
    "na_cm3": (5e17, 5e18), "nd_cm3": (5e17, 5e18), "junction_offset_nm": (-60.0, 60.0), "grading_nm": (0.0, 30.0),
    "plus_gap_nm": (150.0, 500.0), "n_plus_cm3": (3e18, 5e19), "pp_gap_nm": (400.0, 900.0),
    "contact_gap_nm": (700.0, 1500.0), "contact_rho_ohm_cm2": (1e-8, 1e-6),
}
# Where the doping values come from.
# the text is saved in the artefact, so it keeps its original wording.
DOPING_PROVENANCE = (
    "assumed. No 45SPCLO or Lightmatter doping is public. docs/research quotes body doping of 5e17-3e18 cm^-3 (05 C7c "
    "5e17; 03 sections 5.1/6.2 1e17-1e18 and 3e18; 06 V15 1-3e18); the assumed range here is 5e17-5e18. Lateral: "
    "2e18 (mid-range; an earlier, unarchived sweep found no level up to 5e18 that reaches CAL-5 with fill <= 1; "
    "reports.doping_sweep of the lateral artefact). L-shape: the symmetric level at which CAL-5 needs fill = 0.85 "
    "(doping.selection); it can lie above 3e18, inside the assumed range. Implant offsets and contact levels are "
    "generic MRM values (assumed; the ranged ones are swept in the Jacobian, the 'unranged' ones are fixed).")
# Fixed doping inputs without an assumed range (not swept) - recorded in the artefact as doping.unranged.
DOPING_UNRANGED = ("n_pp_cm3", "plus_grading_nm", "contact_width_nm")


# return the assumed doping for a cross-section and topology.
# the lateral junction is at the rib centre.
# for the L-shape, the n layer starts 30 nm above the slab top.
# this keeps the p-side slab p-type.
# the vertical leg sits 100 nm inside the n-side rib edge, so a 100 nm n-type path connects the top layer to the slab.
# `extract` selects the L-shape body density with `select_doping`.
def nominal_doping(xs_name: str, topology: str = DEFAULT_TOPOLOGY) -> Doping:
    xs = XSECS[xs_name]
    if topology == "lateral":
        return dataclasses.replace(DOPING_NOMINAL, topology="lateral", junction_offset_nm=0.0)
    if topology == "lshape":
        return dataclasses.replace(DOPING_NOMINAL, topology="lshape", junction_offset_nm=xs.width_nm / 2 - 100.0,
                                   y_junction_nm=xs.slab_nm + 30.0)
    raise ValueError(f"unknown topology {topology!r}")


# return assumed input ranges as {input: (low, high)}.
# the junction offset spans +-60 nm about its nominal position.
# for the L-shape, `y_junction_nm` spans the slab top to 60 nm above it.
# `outer_side` selects which side faces away from the ring centre.
# the Jacobian records the difference between its two choices.
def doping_ranges(xs: XSec, d: Doping) -> dict:
    ranges = dict(DOPING_RANGES)
    ranges["junction_offset_nm"] = (d.junction_offset_nm - 60.0, d.junction_offset_nm + 60.0)
    if d.topology == "lshape":
        ranges["y_junction_nm"] = (xs.slab_nm, xs.slab_nm + 60.0)
    ranges["outer_side"] = ("n", "p")
    return ranges


# File stem of the artefact - junction_<xsec> for the default topology, junction_<xsec>_<topology> otherwise.
def artefact_name(xs_name: str, topology: str) -> str:
    return f"junction_{xs_name}" + ("" if topology == DEFAULT_TOPOLOGY else f"_{topology}")


# utilities
# the current UTC time as an ISO 8601 string (for the sidecar).
def _now_utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# sha256 hex digest of a file (read in 1 MiB chunks).
def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# x as a JSON-friendly float, rounded to `nd` significant digits.
# None and non-finite values give None.
def _sig(x, nd=6):
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return float(f"{x:.{nd}g}")


# `_sig` of every element of an array (flattened), as a list.
def _sigs(a, nd=7):
    return [_sig(v, nd) for v in np.ravel(np.asarray(a, dtype=float))]


# the reverse-bias grid of the table, V - V_MIN to V_MAX in steps of 0.05 V (0.25 V with `quick`).
def v_grid(quick=False):
    step = V_STEP_QUICK if quick else V_STEP_FULL
    n = int(round((V_MAX - V_MIN) / step)) + 1
    return np.round(np.linspace(V_MIN, V_MAX, n), 6)


# Silence DEVSIM's per-iteration stdout (it prints from C++ through Python's sys.stdout).
@contextlib.contextmanager
def _quiet(enabled=True):
    if not enabled:
        yield
        return
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield


# Richardson extrapolation of the last three (h, value) pairs, finest last.
# returns a dict with `extrapolated`, `observed_order` and `error_estimate` = |finest - extrapolated|.
# the observed order p must lie in [0.2, 8].
# if it does not, `order` (when given) sets p, and the entry is flagged `order_forced`.
# Without `order`, such a sequence gives the finest value, and the error estimate is the spread of the last three values.
def richardson(values, hs, order=None):
    v = np.asarray(values, float)
    h = np.asarray(hs, float)
    out = {"values": _sigs(v), "h": _sigs(h)}
    if v.size < 3:
        out.update(extrapolated=_sig(v[-1]), observed_order=None, error_estimate=_sig(abs(v[-1] - v[-2])) if v.size > 1
                   else None)
        return out
    v1, v2, v3 = v[-3:]
    h1, h2, h3 = h[-3:]
    d12, d23 = v1 - v2, v2 - v3
    p = None
    if d12 != 0 and d23 != 0 and np.sign(d12) == np.sign(d23) and abs(d23) < abs(d12):
        r = h1 / h2
        if abs(h2 / h3 - r) < 1e-6 * r:
            p = math.log(abs(d12 / d23)) / math.log(r)
            if not 0.2 <= p <= 8.0:          # the same accepted range as the bracketed solve below
                p = None
        else:
            from scipy.optimize import brentq

            def g(pp):
                return (h1 ** pp - h2 ** pp) / (h2 ** pp - h3 ** pp) - d12 / d23
            try:
                p = brentq(g, 0.2, 8.0)
            except Exception:
                p = None
    forced = False
    if p is None and order is not None:
        p, forced = order, True
    if p is None or p <= 0.2:
        spread = float(np.max(v[-3:]) - np.min(v[-3:]))
        out.update(extrapolated=_sig(v3), observed_order=None, error_estimate=_sig(spread),
                   note="no observed order in [0.2, 8] (non-monotone or non-asymptotic): finest value, error = "
                        "spread of the last three")
        return out
    ext = v3 + (v3 - v2) / ((h2 / h3) ** p - 1.0)
    out.update(extrapolated=_sig(ext), observed_order=_sig(p, 4), error_estimate=_sig(abs(v3 - ext)),
               rel_error_estimate=_sig(abs(v3 - ext) / max(abs(ext), 1e-300), 4))
    if forced:
        out["order_forced"] = True      # 'observed_order' is then the assumed order, not an observation
    return out


# doping profiles
# Smooth step from 0 to 1 as u goes from negative to positive (u, sigma in nm).
# it is an error-function step of width sigma, and a sharp step (0.5 at u = 0) if sigma <= 0.
def _smooth_step(u_nm, sigma_nm):
    from scipy.special import erf
    u = np.asarray(u_nm, float)
    if sigma_nm <= 0:
        return (u > 0).astype(float) + 0.5 * (u == 0)
    return 0.5 * (1.0 + erf(u / (math.sqrt(2.0) * sigma_nm)))


# Smooth 0..1 indicator of the n body (1 = n), at (x, y) in nm.
# Lateral - x > x_j.
# L-shape - x > x_j or y > y_j (the union of the vertical leg and the top layer).
def n_body_indicator(x_nm, y_nm, d: Doping):
    sx = _smooth_step(np.asarray(x_nm, float) - d.junction_offset_nm, d.grading_nm)
    if d.topology == "lateral":
        return sx
    if d.topology == "lshape":
        if y_nm is None:
            raise ValueError("the lshape profile needs y")
        sy = _smooth_step(np.asarray(y_nm, float) - d.y_junction_nm, d.grading_nm)
        return 1.0 - (1.0 - sx) * (1.0 - sy)
    raise ValueError(f"unknown topology {d.topology!r}")


# return (acceptors, donors) in cm^-3 at coordinates in nm.
# x = 0 is the rib centre.
# y = 0 is the BOX top.
# the L-shape profile requires `y_nm`.
# Lateral outputs follow x_nm.
# L-shape outputs use the broadcast shape of x_nm and y_nm.
def doping_profile(x_nm, xs: XSec, d: Doping, y_nm=None):
    x = np.asarray(x_nm, float)
    p_edge_nm = -(xs.width_nm / 2)          # p-side rib edge, nm
    n_edge_nm = +(xs.width_nm / 2)          # n-side rib edge, nm
    # add body doping, then the P+/N+ and P++/N++ implants outside each rib edge
    n_body_fraction = n_body_indicator(x, y_nm, d)
    acceptors_cm3 = (d.na_cm3 * (1.0 - n_body_fraction)
                     + (d.n_plus_cm3 - d.na_cm3) * _smooth_step((p_edge_nm - d.plus_gap_nm) - x, d.plus_grading_nm)
                     + (d.n_pp_cm3 - d.n_plus_cm3) * _smooth_step((p_edge_nm - d.pp_gap_nm) - x, d.plus_grading_nm))
    donors_cm3 = (d.nd_cm3 * n_body_fraction
                  + (d.n_plus_cm3 - d.nd_cm3) * _smooth_step(x - (n_edge_nm + d.plus_gap_nm), d.plus_grading_nm)
                  + (d.n_pp_cm3 - d.n_plus_cm3) * _smooth_step(x - (n_edge_nm + d.pp_gap_nm), d.plus_grading_nm))
    return np.maximum(acceptors_cm3, 0.0), np.maximum(donors_cm3, 0.0)


# Length of the metallurgical junction in the cross-section, nm (the 'height' of the depletion approximation).
# Lateral - the film thickness.
# L-shape - the horizontal leg (p-side sidewall to x_j) plus the vertical leg (y_j).
def junction_length_nm(xs: XSec, d: Doping):
    if d.topology == "lateral":
        return xs.film_nm
    return (d.junction_offset_nm + xs.width_nm / 2) + d.y_junction_nm


# DEVSIM mesh
# 1-D mesh lines on [lo, hi] (um) with a graded local size.
# the local size is h(x) = min_f (h_f + g_f max(0, |x - x_f| - a_f)), capped at hmax.
# each feature
# `feats` = [(x_f, h_f, a_f, g_f)] has its own fine size h_f within a_f of x_f and grows with slope g_f beyond.
# every `must` point is a line.
# Lines closer than 0.4 h to a `must` point are dropped.
def _graded_lines(lo, hi, feats, hmax, must):
    def h_at(x):
        return min([hmax] + [hf + gf * max(0.0, abs(x - xf) - af) for xf, hf, af, gf in feats])
    pts = [lo]
    x = lo
    while x < hi:
        h1 = h_at(x)
        h2 = h_at(min(x + h1, hi))
        x = x + 0.5 * (h1 + h2)
        pts.append(min(x, hi))
    pts = np.array(pts)
    must = np.unique(np.asarray(must, float))
    keep = [p for p in pts if np.min(np.abs(must - p)) >= 0.4 * h_at(p)]
    return np.unique(np.concatenate([keep, must]))


OX_EXTENT_UM = 0.6     # oxide (Poisson) region above the film and below the BOX top, um


# build the DEVSIM triangle mesh of silicon (`si`) and optional oxide (`ox`).
# `scale` multiplies each mesh size.
# Scale 1 gives 1 nm spacing at the junction.
# return (coordinates in cm, physical names, element list, info dict) for `create_gmsh_mesh`.
# Mesh construction below uses um until the final coordinate conversion.
# x spacing is 1 nm x scale near the junction and 3 nm x scale at rib edges and implant steps.
# it grows to at most 20 nm x scale away from those features.
# y spacing is 5 nm x scale in Si.
# the L-shape uses 1 nm x scale near the horizontal junction.
# in oxide, spacing grows by 1.4 per line to at most 100 nm x scale.
# the oxide stops 0.1 um before each contact.
# Contact nodes must stay off the Si/oxide interface.
# each rectangle becomes two right triangles.
# their diagonal direction alternates.
def build_devsim_mesh(xs: XSec, d: Doping, scale=1.0, oxide=True, ox_extent_um=OX_EXTENT_UM):
    w = xs.width_nm * 1e-3
    film, slab = xs.film_nm * 1e-3, xs.slab_nm * 1e-3
    xc = w / 2 + d.contact_gap_nm * 1e-3
    xj = d.junction_offset_nm * 1e-3
    s = float(scale)
    edges = [-w / 2, w / 2, -(w / 2 + d.plus_gap_nm * 1e-3), w / 2 + d.plus_gap_nm * 1e-3,
             -(w / 2 + d.pp_gap_nm * 1e-3), w / 2 + d.pp_gap_nm * 1e-3]
    feats = [(xj, 0.001 * s, 0.10, 0.3)] + [(e, 0.003 * s, 0.02, 0.3) for e in edges] + \
            [(-xc, 0.005 * s, 0.0, 0.3), (xc, 0.005 * s, 0.0, 0.3)]
    must = [-xc, xc, xj] + edges + ([-(xc - 0.1), xc - 0.1] if oxide else [])
    xs_l = _graded_lines(-xc, xc, feats, 0.02 * s, must)
    hy = 0.005 * s
    if d.topology == "lshape":
        yj = d.y_junction_nm * 1e-3
        ys = list(_graded_lines(0.0, film, [(yj, 0.001 * s, 0.04, 0.4)], hy, [0.0, slab, yj, film]))
    else:
        ny_si = max(4, int(round(film / hy)))
        ys = list(np.linspace(0.0, film, ny_si + 1))
    ys.append(slab)
    if oxide:
        y, h = 0.0, hy
        while y > -ox_extent_um:
            y -= h
            ys.append(max(y, -ox_extent_um))
            h = min(h * 1.4, 0.1 * s)
        y, h = film, hy
        while y < film + ox_extent_um:
            y += h
            ys.append(min(y, film + ox_extent_um))
            h = min(h * 1.4, 0.1 * s)
    ys = np.unique(np.round(np.array(ys), 9))
    xs_l = np.unique(np.round(xs_l, 9))
    # rectangles -> two triangles each - region 0 = si, 1 = ox, -1 = outside (no element)
    nx, ny = xs_l.size, ys.size
    X, Y = np.meshgrid(xs_l, ys, indexing="ij")
    nid = np.arange(nx * ny).reshape(nx, ny)
    xc_c = 0.5 * (xs_l[:-1] + xs_l[1:])[:, None] * np.ones((1, ny - 1))
    yc_c = np.ones((nx - 1, 1)) * 0.5 * (ys[:-1] + ys[1:])[None, :]
    in_si = ((np.abs(xc_c) <= w / 2) & (yc_c >= 0) & (yc_c <= film)) | ((yc_c >= 0) & (yc_c <= slab))
    in_ox = (~in_si) & (np.abs(xc_c) < xc - 0.1) & oxide
    I, J = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
    a, b, c, dd = nid[I, J], nid[I + 1, J], nid[I + 1, J + 1], nid[I, J + 1]
    alt = ((I + J) % 2 == 0)
    t1 = np.where(alt[..., None], np.stack([a, b, c], -1), np.stack([a, b, dd], -1))
    t2 = np.where(alt[..., None], np.stack([a, c, dd], -1), np.stack([b, c, dd], -1))
    reg = np.full(in_si.shape, -1)
    reg[in_ox] = 1
    reg[in_si] = 0
    sel = reg >= 0
    tris = np.concatenate([t1[sel], t2[sel]])
    regs = np.concatenate([reg[sel], reg[sel]])
    # edges - shared by si and ox = the interface - si edges on x = -xc / +xc = the anode / cathode contacts
    e_all = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    r_all = np.concatenate([regs, regs, regs])
    e_all.sort(axis=1)
    key = e_all[:, 0].astype(np.int64) * (nx * ny) + e_all[:, 1]
    order = np.argsort(key, kind="stable")
    key_s, r_s, e_s = key[order], r_all[order], e_all[order]
    uniq, first, counts = np.unique(key_s, return_index=True, return_counts=True)
    iface, anode, cathode = [], [], []
    xf = X.ravel()
    for k0, n_ in zip(first, counts):
        e = e_s[k0]
        rs = set(r_s[k0:k0 + n_].tolist())
        if rs == {0, 1}:
            iface.append(e)
        elif n_ == 1 and rs == {0}:
            if abs(xf[e[0]] + xc) < 1e-9 and abs(xf[e[1]] + xc) < 1e-9:
                anode.append(e)
            elif abs(xf[e[0]] - xc) < 1e-9 and abs(xf[e[1]] - xc) < 1e-9:
                cathode.append(e)
    names = ["si", "anode", "cathode"] + (["ox", "si_ox"] if oxide and len(iface) else [])
    ix = {n: i for i, n in enumerate(names)}
    el = []
    for t, r in zip(tris, regs):
        el += [2, ix["si" if r == 0 else "ox"], int(t[0]), int(t[1]), int(t[2])]
    for e in iface:
        el += [1, ix["si_ox"], int(e[0]), int(e[1])]
    for e in anode:
        el += [1, ix["anode"], int(e[0]), int(e[1])]
    for e in cathode:
        el += [1, ix["cathode"], int(e[0]), int(e[1])]
    coords = np.stack([X.ravel() * 1e-4, Y.ravel() * 1e-4, np.zeros(nx * ny)], 1).ravel().tolist()   # um -> cm
    info = {"nx": int(nx), "ny": int(ny), "triangles": int(len(tris)), "si_triangles": int(np.sum(regs == 0)),
            "h_junction_nm": 1.0 * s, "h_y_si_nm": 5.0 * s, "h_max_nm": 20.0 * s, "oxide": bool(oxide),
            "ox_extent_um": float(ox_extent_um) if oxide else 0.0, "contact_x_um": float(xc), "scale": s,
            "anode_edges": len(anode), "cathode_edges": len(cathode)}
    return coords, names, el, info


# DEVSIM solve
# run `_run_devsim` (same arguments and result), with picklable errors.
# DEVSIM's exception class cannot be pickled back from a child process (see `_isolated`).
# so a DEVSIM error is raised again as a RuntimeError that names the stage that failed.
def run_devsim(*args, **kw):
    try:
        return _run_devsim(*args, **kw)
    except Exception as exc:
        if type(exc).__module__.startswith("devsim"):
            raise RuntimeError(f"DEVSIM: {exc} [{_DEVSIM_STAGE[0]}]") from None
        raise


_DEVSIM_STAGE = ["start"]     # the stage that DEVSIM is in (for the error message of run_devsim)
DC_REL_TOL = 1e-8     # Newton relative update - 1e-10 hits a round-off floor (~1.1e-10) in deeply depleted nodes
DC_REL_TOL_FALLBACK = 1e-6    # accepted where 1e-8 stalls (coarse meshes at high doping)


# 2-D drift-diffusion sweep of the junction over the reverse biases `v_rev` (V).
# returns a dict - the Si node coordinates `x_um`, `y_um` (um) and areas `vol_um2` (um^2), the doping `na`, `nd` (cm^-3), and per bias (`v`, sorted) the electron and hole densities `n`, `p` (cm^-3).
# with `ac`, it also gives, per AC bias (`ac_v`), the capacitance `c_ac_f_per_m` (F/m) and the real part of the impedance `r_ac_ohm_m` (ohm*m), both per unit length of junction.
# AC - one small-signal solve at `f_hi_hz` per AC bias (all biases, or the subset `ac_v`) gives the series R (Re Z) and C = -1/(w Im Z).
# `two_freq` adds a solve at `f_lo_hz` (1 MHz) for the frequency check.
# DEVSIM 2.11 keeps about one complex matrix allocated per AC solve (measured).
# so long sweeps take C(V) from dQ/dV and run AC at a subset of biases, in a separate process.
# Bias - the anode (p contact) is at -V_rev and the cathode is grounded.
# both contacts carry a +10 V offset (physically irrelevant), so that DEVSIM's relative-error test never meets a node at zero potential.
# Physics - permittivity 11.7 eps0 (Si) and 3.9 eps0 (SiO2) - n_i(T) from mrm.materials (Misiakos) - Arora mobility (doping dependent, low field) - SRH tau 1e-5 s (DEVSIM default - irrelevant under reverse bias) - full ionization - no band-gap narrowing.
def _run_devsim(xs: XSec, d: Doping, v_rev, *, scale=1.0, t_k=T_REF_K, oxide=True, ox_extent_um=OX_EXTENT_UM,
                ac=True, ac_v=None, f_lo_hz=1e6, f_hi_hz=2e10, two_freq=False, quiet=True):
    import devsim
    from devsim.python_packages import simple_physics
    from devsim.python_packages.model_create import CreateEdgeModel, CreateSolution

    t0 = time.time()
    v_rev = np.asarray(v_rev, float)
    with _quiet(quiet):
        _devsim_reset()
        coords, names, el, minfo = build_devsim_mesh(xs, d, scale, oxide, ox_extent_um)
        has_ox = "ox" in names
        devsim.create_gmsh_mesh(mesh="m", coordinates=coords, physical_names=names, elements=el)
        devsim.add_gmsh_region(mesh="m", gmsh_name="si", region="si", material="Si")
        if has_ox:
            devsim.add_gmsh_region(mesh="m", gmsh_name="ox", region="ox", material="Ox")
            devsim.add_gmsh_interface(mesh="m", gmsh_name="si_ox", region0="si", region1="ox", name="si_ox")
        devsim.add_gmsh_contact(mesh="m", gmsh_name="anode", region="si", name="anode", material="metal")
        devsim.add_gmsh_contact(mesh="m", gmsh_name="cathode", region="si", name="cathode", material="metal")
        devsim.finalize_mesh(mesh="m")
        devsim.create_device(mesh="m", device="d")
        dev, reg = "d", "si"
        vt = K_B * t_k / Q_E          # thermal voltage, V
        # parameters in DEVSIM's units (cm, F/cm) - EPS0 is in F/m, so * 1e-2
        ni = float(materials.physics_intrinsic_carrier_density(t_k)) if t_k <= 340.0 else _ni_extrapolated(t_k)
        simple_physics.SetSiliconParameters(dev, reg, t_k)
        for name, val in (("Permittivity", EPS_SI_R * EPS0 * 1e-2), ("ElectronCharge", Q_E), ("n_i", ni),
                          ("T", t_k), ("kT", K_B * t_k), ("V_t", vt), ("n1", ni), ("p1", ni)):
            devsim.set_parameter(device=dev, region=reg, name=name, value=val)
        if has_ox:
            simple_physics.SetOxideParameters(dev, "ox", t_k)
            devsim.set_parameter(device=dev, region="ox", name="Permittivity", value=EPS_SIO2_R * EPS0 * 1e-2)
        x_um = np.array(devsim.get_node_model_values(device=dev, region=reg, name="x")) * 1e4
        y_um = np.array(devsim.get_node_model_values(device=dev, region=reg, name="y")) * 1e4
        na, nd = doping_profile(x_um * 1e3, xs, d, y_um * 1e3)
        for name, val in (("Acceptors", na), ("Donors", nd), ("NetDoping", nd - na)):
            devsim.node_solution(device=dev, region=reg, name=name)
            devsim.set_node_values(device=dev, region=reg, name=name, values=val.tolist())
        ntot = na + nd
        mun = np.asarray(materials.physics_arora_mobility(ntot, t_k, "n"), float)
        mup = np.asarray(materials.physics_arora_mobility(ntot, t_k, "p"), float)
        for name, val in (("MuN", mun), ("MuP", mup)):
            devsim.node_solution(device=dev, region=reg, name=name)
            devsim.set_node_values(device=dev, region=reg, name=name, values=val.tolist())
            devsim.edge_from_node_model(device=dev, region=reg, node_model=name)
            CreateEdgeModel(dev, reg, "Edge" + name, f"2*{name}@n0*{name}@n1/({name}@n0+{name}@n1)")
        # 1.
        # Poisson only, at 0 V, from the charge-neutral potential psi0 = V_t asinh(N_net / 2 n_i)
        CreateSolution(dev, reg, "Potential")
        simple_physics.CreateSiliconPotentialOnly(dev, reg)
        if has_ox:
            CreateSolution(dev, "ox", "Potential")
            simple_physics.CreateOxidePotentialOnly(dev, "ox", "log_damp")
            simple_physics.CreateSiliconOxideInterface(dev, "si_ox")
        devsim.circuit_element(name="V1", n1=simple_physics.GetContactBiasName("anode"), n2=0, value=0.0, acreal=1.0,
                               acimag=0.0)
        simple_physics.CreateSiliconPotentialOnlyContact(dev, reg, "anode", True)
        devsim.set_parameter(device=dev, name=simple_physics.GetContactBiasName("cathode"), value=0.0)
        simple_physics.CreateSiliconPotentialOnlyContact(dev, reg, "cathode")
        psi0 = vt * np.arcsinh((nd - na) / (2.0 * ni))
        devsim.set_node_values(device=dev, region=reg, name="Potential", values=psi0.tolist())
        if has_ox:
            nox = len(devsim.get_node_model_values(device=dev, region="ox", name="x"))
            devsim.set_node_values(device=dev, region="ox", name="Potential", values=[0.0] * nox)
        _DEVSIM_STAGE[0] = "poisson 0 V"
        devsim.solve(type="dc", absolute_error=1e-9, relative_error=1e-5, maximum_iterations=100)
        # 2.
        # full drift-diffusion - then shift every potential by the +10 V offset
        CreateSolution(dev, reg, "Electrons")
        CreateSolution(dev, reg, "Holes")
        devsim.set_node_values(device=dev, region=reg, name="Electrons", init_from="IntrinsicElectrons")
        devsim.set_node_values(device=dev, region=reg, name="Holes", init_from="IntrinsicHoles")
        simple_physics.CreateSiliconDriftDiffusion(dev, reg, mu_n="EdgeMuN", mu_p="EdgeMuP")
        simple_physics.CreateSiliconDriftDiffusionAtContact(dev, reg, "anode", True)
        simple_physics.CreateSiliconDriftDiffusionAtContact(dev, reg, "cathode")
        voff = 10.0
        for rg in ([reg, "ox"] if has_ox else [reg]):
            pv = np.array(devsim.get_node_model_values(device=dev, region=rg, name="Potential"))
            devsim.set_node_values(device=dev, region=rg, name="Potential", values=(pv + voff).tolist())
        devsim.set_parameter(device=dev, name=simple_physics.GetContactBiasName("cathode"), value=voff)
        devsim.circuit_alter(name="V1", value=voff)

        # one DC solve with the anode at v_anode (V, plus the offset).
        def dc(v_anode):
            _DEVSIM_STAGE[0] = f"dc {-v_anode:+.4f} V reverse"
            devsim.circuit_alter(name="V1", value=voff + v_anode)
            try:
                devsim.solve(type="dc", absolute_error=1e10, relative_error=DC_REL_TOL, maximum_iterations=40)
            except Exception:
                # coarse meshes at high doping stall above 1e-8 (round-off in depleted nodes) - accept 1e-6 there
                devsim.solve(type="dc", absolute_error=1e10, relative_error=DC_REL_TOL_FALLBACK, maximum_iterations=80)

        dc(0.0)
        vol_um2 = np.array(devsim.get_node_model_values(device=dev, region=reg, name="NodeVolume")) * 1e8
        res = {}
        ac_set = None if ac_v is None else {round(float(x), 6) for x in np.atleast_1d(ac_v)}

        # store the carriers at reverse bias vr (V) and, if vr is an AC bias, the small-signal R and C.
        def record(vr):
            n = np.array(devsim.get_node_model_values(device=dev, region=reg, name="Electrons"))
            p = np.array(devsim.get_node_model_values(device=dev, region=reg, name="Holes"))
            row = {"n": n, "p": p}
            if ac and (ac_set is None or round(float(vr), 6) in ac_set):
                _DEVSIM_STAGE[0] = f"ac {vr:+.4f} V"
                devsim.solve(type="ac", frequency=f_hi_hz)
                i_hi = complex(devsim.get_circuit_node_value(node="V1.I", solution="ssac_real"),
                               devsim.get_circuit_node_value(node="V1.I", solution="ssac_imag"))
                # device admittance per cm of length = -I (V1.I flows into the source) for a unit AC voltage
                z_hi = 1.0 / (-i_hi)
                row["r_ac_ohm_m"] = z_hi.real * 1e-2                                       # ohm*cm -> ohm*m
                row["c_ac_f_per_m"] = (-1.0 / (2 * math.pi * f_hi_hz * z_hi.imag)) * 1e2   # F/cm -> F/m
                if two_freq:
                    devsim.solve(type="ac", frequency=f_lo_hz)
                    i_lo = complex(devsim.get_circuit_node_value(node="V1.I", solution="ssac_real"),
                                   devsim.get_circuit_node_value(node="V1.I", solution="ssac_imag"))
                    row["c_lo_f_per_m"] = ((-i_lo).imag / (2 * math.pi * f_lo_hz)) * 1e2
            res[round(float(vr), 6)] = row

        # Adaptive continuation from cur to target (reverse volts) - the step grows by 1.5 after a success and halves after a failure (DEVSIM restores the last converged solution when a solve fails).
        def go(cur, target, hmax=0.25):
            h = min(hmax, abs(target - cur)) or hmax
            while abs(target - cur) > 1e-12:
                nxt = cur + math.copysign(min(h, abs(target - cur)), target - cur)
                try:
                    dc(-nxt)
                    cur = nxt
                    h = min(hmax, 1.5 * h)
                except Exception:
                    h *= 0.5
                    if h < 2e-4:
                        raise
            return cur

        # Step from 0 V through `targets` in order, and record each one.
        def walk(targets):
            cur = 0.0
            for vt_ in targets:
                cur = go(cur, vt_)
                record(vt_)

        # 3.
        # the sweep - forward biases first (0 -> -0.5 V), back to 0 V, then the reverse biases (0 -> 4 V)
        fwd = sorted([v for v in v_rev if v < 0], reverse=True)
        rev = sorted([v for v in v_rev if v >= 0])
        if fwd:
            walk(fwd)
            go(fwd[-1], 0.0)
        walk(rev)
    keys = sorted(res)
    out = {"x_um": x_um, "y_um": y_um, "vol_um2": vol_um2, "na": na, "nd": nd, "v": np.array(keys),
           "n": np.array([res[k]["n"] for k in keys]), "p": np.array([res[k]["p"] for k in keys]),
           "mesh": minfo, "nodes_si": int(x_um.size), "t_k": t_k, "seconds": round(time.time() - t0, 2),
           "devsim_version": getattr(devsim, "__version__", "?")}
    if ac:
        ka = [k for k in keys if "r_ac_ohm_m" in res[k]]
        out["ac_v"] = np.array(ka)
        for kk in ("c_ac_f_per_m", "r_ac_ohm_m") + (("c_lo_f_per_m",) if two_freq else ()):
            out[kk] = np.array([res[k][kk] for k in ka])
    with _quiet(quiet):
        _devsim_reset()
    return out


# Solver object of `scipy_solver_callback` - the matrix size, the transpose flag and the LU factors.
class _SpluObject:

    def __init__(self, n, transpose):
        self.n, self.transpose, self.lu, self.is_complex = n, bool(transpose), None, False


# DEVSIM custom direct solver backed by scipy SuperLU (MMD ordering on A^T + A).
# the bundled UMFPACK 5.1 shim needs about 55 kB per mesh node on these 2-D meshes (1.5 GB at 27k nodes).
# SuperLU needs a fraction of that.
# the protocol is that of devsim/umfpack/umfshim.py - CSC arrays (array.array), complex
# values interleaved, and transpose = A.' (no conjugate).
# it is used when DEVSIM_SOLVER = "superlu_scipy".
def scipy_solver_callback(**kw):
    import array

    import scipy.sparse as sps
    import scipy.sparse.linalg as spl
    action = kw["action"]
    if action == "init":
        solver_state = _SpluObject(kw["n"], kw["transpose"])
        return {"solver_object": solver_state, "matrix_format": "csc", "status": True, "message": ""}
    solver_state = kw["solver_object"]
    if action == "factor":
        ap = np.frombuffer(kw["Ap"], dtype=np.dtype(kw["Ap"].typecode))
        ai = np.frombuffer(kw["Ai"], dtype=np.dtype(kw["Ai"].typecode))
        ax = np.frombuffer(kw["Ax"], dtype=float)
        solver_state.is_complex = bool(kw["is_complex"])
        if solver_state.is_complex:
            ax = ax[0::2] + 1j * ax[1::2]
        n = ap.size - 1
        A = sps.csc_matrix((ax.copy(), ai.astype(np.int64), ap.astype(np.int64)), shape=(n, n))
        solver_state.lu = None
        try:
            solver_state.lu = spl.splu(A, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": False})
        except RuntimeError as exc:
            return {"status": False, "message": f"splu: {exc}"}
        return {"status": True, "message": ""}
    if action == "solve":
        b = np.frombuffer(kw["b"], dtype=float)
        if solver_state.is_complex:
            b = b[0::2] + 1j * b[1::2]
        x = solver_state.lu.solve(b, trans="T" if solver_state.transpose else "N")
        if solver_state.is_complex:
            xi = np.empty(2 * x.size)
            xi[0::2], xi[1::2] = x.real, x.imag
            x = xi
        return {"status": True, "message": "", "x": array.array("d", np.asarray(x, float).tobytes())}
    raise RuntimeError("unsupported action " + str(action))


DEVSIM_SOLVER = "umfpack"     # direct solver behind DEVSIM - "umfpack" (bundled shim) or "superlu_scipy"
UMFPACK_STRATEGY = 3          # UMFPACK 5.1 Control[5] - 0 auto, 1 unsymmetric, 3 symmetric (AMD on A + A^T)
_LIVE_SOLVERS = []            # the solver objects of the current solve() call (older ones are released)


# DEVSIM's bundled UMFPACK shim, with one memory fix.
# DEVSIM creates a new solver object at every solve() call and keeps a reference to each one forever.
# so the last numeric factorization of every call stays allocated (measured - about 50 MB per solve() on a 15k-node mesh - a 91-bias sweep with AC would need many GB).
# a new 'init' action starts a new solve() call, and the older objects are never used again, so their factorizations are released here.
# the UMFPACK ordering strategy is set from UMFPACK_STRATEGY at the first factorization.
def umfpack_leakfree_callback(**kw):
    from devsim.umfpack import umfshim
    if kw["action"] == "init":
        for o in _LIVE_SOLVERS:
            for attr in ("numeric", "symbolic", "matrix", "lu", "x"):
                if hasattr(o, attr):
                    setattr(o, attr, None)
        _LIVE_SOLVERS.clear()
        out = umfshim.local_solver_callback(**kw) if DEVSIM_SOLVER == "umfpack" else scipy_solver_callback(**kw)
        _LIVE_SOLVERS.append(out["solver_object"])
        return out
    if DEVSIM_SOLVER == "umfpack" and kw["action"] == "factor":
        so = kw["solver_object"]
        if so.umf_control is None and UMFPACK_STRATEGY is not None:
            from devsim.umfpack import umfpack_loader
            so.umf_control = umfpack_loader.umf_control(so.gdata, "complex" if kw["is_complex"] else "real")
            so.umf_control.Control[5] = float(UMFPACK_STRATEGY)
    return umfshim.local_solver_callback(**kw) if DEVSIM_SOLVER == "umfpack" else scipy_solver_callback(**kw)


# Reset DEVSIM and install the leak-free direct solver again (reset_devsim() forgets it).
def _devsim_reset():
    import devsim
    devsim.reset_devsim()
    for o in _LIVE_SOLVERS:
        for attr in ("numeric", "symbolic", "matrix", "lu", "x"):
            if hasattr(o, attr):
                setattr(o, attr, None)
    _LIVE_SOLVERS.clear()
    devsim.set_parameter(name="direct_solver", value="custom")
    devsim.set_parameter(name="solver_callback", value=umfpack_leakfree_callback)


# n_i (cm^-3) of mrm.materials above its validated range (t_k > 340 K), without the range warning.
def _ni_extrapolated(t_k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", materials.MaterialRangeWarning)
        return float(materials.physics_intrinsic_carrier_density(t_k))


# return electron and hole counts per junction length (1/m), one value per sweep bias.
# Multiply each Si node area by its carrier density.
# the matrix product sums over nodes.
def carriers_per_m(sweep):
    area_density_weight = sweep["vol_um2"] * 1e-12 * 1e6  # area um^2 -> m^2, density cm^-3 -> m^-3
    return sweep["n"] @ area_density_weight, sweep["p"] @ area_density_weight


# return depletion edges and width (nm) along a cut normal to the junction, for each bias.
# the lateral cut is horizontal at y = y_frac * film.
# the L-shape cut is vertical through the middle of its horizontal leg.
# use the nearest mesh line.
# each edge is where the majority-carrier density falls to half its local doping, with linear interpolation.
# a missing crossing gives nan.
# the stored `x_p_nm` and `x_n_nm` are positions along the cut, including for the vertical L-shape cut.
def depletion_width_nm(sweep, xs: XSec, d: Doping, y_frac=0.5):
    if d.topology == "lateral":
        along, across = sweep["x_um"], sweep["y_um"]
        target = y_frac * xs.film_nm * 1e-3
        junction_nm = d.junction_offset_nm
    else:
        along, across = sweep["y_um"], sweep["x_um"]
        target = 0.5 * (-xs.width_nm / 2 + d.junction_offset_nm) * 1e-3
        junction_nm = d.y_junction_nm
    lines = np.unique(np.round(across, 9))
    cut_position_um = lines[np.argmin(np.abs(lines - target))]
    cut_mask = np.abs(across - cut_position_um) < 1e-9
    cut_order = np.argsort(along[cut_mask])
    along_nm = along[cut_mask][cut_order] * 1e3
    na, nd = sweep["na"][cut_mask][cut_order], sweep["nd"][cut_mask][cut_order]
    out = []
    for n, p in zip(sweep["n"][:, cut_mask][:, cut_order], sweep["p"][:, cut_mask][:, cut_order]):
        fp = p - 0.5 * np.maximum(na, 1.0)
        fn = n - 0.5 * np.maximum(nd, 1.0)
        p_side = (along_nm < junction_nm) & (along_nm > junction_nm - 400)
        n_side = (along_nm > junction_nm) & (along_nm < junction_nm + 400)
        xp = _crossing(along_nm[p_side], fp[p_side], from_right=True)
        xn = _crossing(along_nm[n_side], fn[n_side], from_right=False)
        out.append((xp, xn))
    edges_nm = np.array(out)
    return {"cut_nm": float(cut_position_um * 1e3), "cut": "y" if d.topology == "lateral" else "x",
            "x_p_nm": edges_nm[:, 0], "x_n_nm": edges_nm[:, 1], "w_nm": edges_nm[:, 1] - edges_nm[:, 0]}


# Position where f changes sign, the one closest to the junction (nan if none).
# the junction is at the right end of the p-side cut (`from_right=True`) and at the left end of the n-side cut.
def _crossing(x, f, from_right):
    idx = range(len(x) - 1, 0, -1) if from_right else range(0, len(x) - 1)
    for i in idx:
        j = i - 1 if from_right else i + 1
        if np.sign(f[i]) != np.sign(f[j]):
            return x[i] + (x[j] - x[i]) * (0 - f[i]) / (f[j] - f[i])
    return np.nan


# femwell TE0 mode
SI_REGIONS = ("core", "slab")   # the femwell subdomains that are silicon
NEAR_SLAB_UM = 0.30          # the fine-mesh Si subdomain reaches this far beyond the rib edge, um


# femwell mesh of the cross-section (um).
# the Si is in two subdomains - `core` (the rib, and the slab within 0.3 um of the rib edge - mesh size res_um) and `slab` (the rest of the slab, out to the contacts - 2.5 res_um).
# the BOX is below and the cladding above.
# `dom_um` = (half width, BOX depth, cladding height) of the window, um.
def _mode_mesh(xs: XSec, d: Doping, res_um, dom_um=(2.5, 1.0, 1.2)):
    from collections import OrderedDict

    import shapely
    from femwell.mesh import mesh_from_OrderedDict
    from skfem.io.meshio import from_meshio
    w, film, slab = xs.width_nm * 1e-3, xs.film_nm * 1e-3, xs.slab_nm * 1e-3
    xc = w / 2 + d.contact_gap_nm * 1e-3
    xn = min(w / 2 + NEAR_SLAB_UM, xc - 0.05)
    xd, yb, yt = dom_um
    core = shapely.union(shapely.box(-w / 2, 0, w / 2, film), shapely.box(-xn, 0, xn, slab))
    slab_far = shapely.union(shapely.box(-xc, 0, -xn, slab), shapely.box(xn, 0, xc, slab))
    polys = OrderedDict(core=core, slab=slab_far, box=shapely.box(-xd, -yb, xd, 0.0),
                        clad=shapely.box(-xd, 0.0, xd, yt))
    resd = {"core": {"resolution": res_um, "distance": 0.4},
            "slab": {"resolution": max(2.5 * res_um, 0.01), "distance": 0.4}}
    with _quiet(True), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = from_meshio(mesh_from_OrderedDict(polys, resd, default_resolution_max=max(0.1, 6 * res_um)))
    return m


# a TE0 mode on a femwell mesh, with its index-weight density (1/um^2) on a DG-P1 basis.
# the weight density is w = c eps0 n (1 + x/R)^2 |E|^2 for the power-normalized mode, so that its integral over a region is dn_eff/dn of that region.
# (1 + x/R)^2 is the conformal bend factor (1 for a straight guide).
class ModeResult:

    def __init__(self, mode, mesh, xs, d, radius_um, lam_um, n_reg, res_um):
        self.mode, self.mesh, self.xs, self.d = mode, mesh, xs, d
        self.radius_um, self.lam_um = radius_um, lam_um
        self.n_reg, self.res_um = n_reg, res_um
        self.n_eff = complex(mode.n_eff)
        self._weight_dofs = None
        self._weight_basis = None

    # Bend factor (1 + x/R)^2 at the quadrature points xq (um) - 1 for a straight guide.
    def _bend(self, xq):
        return (1.0 + xq / self.radius_um) ** 2 if math.isfinite(self.radius_um) else 1.0

    # (DG-P1 basis, dofs) of the weight density, projected once from the quadrature points and cached.
    def weight_dg(self):
        from scipy.constants import epsilon_0, speed_of_light
        from skfem import ElementDG, ElementTriP1
        if self._weight_dofs is None:
            mo = self.mode
            (et, ez) = mo.basis.interpolate(mo.E)
            epsq = mo.basis_epsilon_r.interpolate(mo.epsilon_r)
            xq = mo.basis.global_coordinates().value[0]
            e2 = np.real(np.conj(et[0]) * et[0] + np.conj(et[1]) * et[1] + np.conj(ez) * ez)
            wq = speed_of_light * epsilon_0 * np.sqrt(np.real(epsq)) * self._bend(xq) * e2
            self._weight_basis = mo.basis.with_element(ElementDG(ElementTriP1()))
            self._weight_dofs = self._weight_basis.project(wq)
        return self._weight_basis, self._weight_dofs

    # dn_eff/dn_region - the weight integrated over the elements of the region(s), at the mode's quadrature.
    def region_weight(self, regions):
        from scipy.constants import epsilon_0, speed_of_light
        from skfem import Functional
        regions = (regions,) if isinstance(regions, str) else tuple(regions)
        mo = self.mode

        @Functional
        def f(w):
            return w["g"]
        tot = 0.0
        for region in regions:
            b = mo.basis.with_elements(region)
            (et, ez) = b.interpolate(mo.E)
            epsq = mo.basis_epsilon_r.with_elements(region).interpolate(mo.epsilon_r)
            xq = b.global_coordinates().value[0]
            e2 = np.real(np.conj(et[0]) * et[0] + np.conj(et[1]) * et[1] + np.conj(ez) * ez)
            tot += float(speed_of_light * epsilon_0 * f.assemble(b, g=np.sqrt(np.real(epsq)) * self._bend(xq) * e2))
        return tot

    # Fraction of the mode power (Poynting) in the region(s).
    def power_fraction(self, regions):
        regions = (regions,) if isinstance(regions, str) else tuple(regions)
        tot = sum(float(np.real(self.mode.calculate_power(elements=r))) for r in regions)
        return tot / float(np.real(self.mode.calculate_power()))

    # Weight density at points (Si side), evaluated in chunks (skfem's point search is memory hungry).
    def weight_at(self, x_um, y_um, chunk=4000):
        dg_basis, dg_dofs = self.weight_dg()
        x, y = _nudge_into_si(x_um, y_um, self.xs, self.d)
        out = np.empty(x.size)
        for i in range(0, x.size, chunk):
            P = dg_basis.probes(np.vstack([x[i:i + chunk], y[i:i + chunk]]))
            out[i:i + chunk] = np.asarray(P @ dg_dofs).ravel()
        return out

    # Sample the weight density on a regular grid that covers the Si, for a compact WeightField.
    # Points outside the Si take the value at the nearest Si point.
    # the grid (plain arrays) can be sent back from a child process, which the femwell objects cannot.
    # returns (x grid, y grid, W), um and 1/um^2.
    def weight_grid(self, step_um=0.002):
        xs, d = self.xs, self.d
        xc = xs.width_nm * 5e-4 + d.contact_gap_nm * 1e-3
        nxg = int(round(2 * xc / step_um)) + 1
        nyg = int(round(xs.film_nm * 1e-3 / step_um)) + 1
        xg = np.linspace(-xc, xc, nxg)
        yg = np.linspace(0.0, xs.film_nm * 1e-3, nyg)
        X, Y = np.meshgrid(xg, yg, indexing="ij")
        W = self.weight_at(X.ravel(), Y.ravel()).reshape(X.shape)
        return xg, yg, W


# Move points (um) onto the Si side of any Si/oxide boundary, `dlt` (0.05 nm) inside.
# Above the slab top, a point within the rib width stays in the rib.
# a point outside the Si goes to the nearest Si point (the rib sidewall or the slab top, whichever is nearer).
# the weight density jumps at the boundaries, and the carriers live only in the Si, so the overlap must read the Si-side value.
def _nudge_into_si(x_um, y_um, xs: XSec, d: Doping, dlt=5e-5):
    x = np.array(x_um, float, copy=True)
    y = np.array(y_um, float, copy=True)
    w2, film, slab = xs.width_nm * 5e-4, xs.film_nm * 1e-3, xs.slab_nm * 1e-3
    xc = w2 + d.contact_gap_nm * 1e-3
    x = np.clip(x, -(xc - dlt), xc - dlt)
    y = np.clip(y, dlt, film - dlt)
    above = y > slab - dlt
    outside_rib = np.abs(x) > w2 - dlt
    # above the slab and outside the rib - choose the nearer of the rib sidewall and the slab top
    m = above & outside_rib
    d_side = np.abs(x) - w2
    d_top = y - slab
    to_side = m & (d_side <= d_top)
    to_top = m & ~to_side
    x = np.where(to_side, np.sign(x) * (w2 - dlt), x)
    y = np.where(to_top, slab - dlt, y)
    return x, y


# index-weight density (1/um^2) on a regular grid, read with bilinear interpolation on the Si side only.
# this is what the DEVSIM overlap uses - `weight_at` at the DEVSIM nodes (um).
class WeightField:

    def __init__(self, xg, yg, W, xs: XSec, d: Doping, meta=None):
        from scipy.interpolate import RegularGridInterpolator
        self.xg, self.yg, self.W = np.asarray(xg), np.asarray(yg), np.asarray(W)
        self.xs, self.d = xs, d
        self.meta = meta or {}
        self._interpolator = RegularGridInterpolator((self.xg, self.yg), self.W, bounds_error=False, fill_value=None)

    # Weight density (1/um^2) at points (um), Si side.
    def weight_at(self, x_um, y_um):
        x, y = _nudge_into_si(x_um, y_um, self.xs, self.d)
        return self._interpolator(np.stack([x, y], -1))


# solve the TE0 mode with femwell (order-2 elements) and return a `ModeResult`.
# `radius_um` = inf (or 0) gives the straight guide.
# `dn_si` adds to the Si index (for the finite-difference check).
# `eps_si_override` is a complex P0 permittivity for the Si elements, in the order of `si_dofs(basis)` (the direct re-solve with carriers).
# the TE mode with the highest n_eff is returned.
def solve_te0(xs: XSec, d: Doping, *, res_um=0.02, radius_um=P_RING_R_UM, lam_m=LAMBDA0_M, t_k=T_REF_K,
              dn_si=0.0, eps_si_override=None, mesh=None, num_modes=2):
    from femwell.maxwell.waveguide import compute_modes
    from skfem import Basis, ElementTriP0
    lam_um = lam_m * 1e6
    m = mesh if mesh is not None else _mode_mesh(xs, d, res_um)
    nsi = float(materials.physics_silicon_index(lam_m, t_k)) + dn_si
    nbox = float(materials.physics_oxide_index(lam_m, t_k, kind=xs.box))
    ncl = float(materials.physics_oxide_index(lam_m, t_k, kind=xs.clad))
    b0 = Basis(m, ElementTriP0())
    dtype = complex if eps_si_override is not None else float
    eps = b0.zeros(dtype=dtype)
    sid = si_dofs(b0)
    eps[sid] = nsi ** 2
    if eps_si_override is not None:
        eps[sid] = eps_si_override
    eps[b0.get_dofs(elements="box").flatten()] = nbox ** 2
    eps[b0.get_dofs(elements="clad").flatten()] = ncl ** 2
    with _quiet(True), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        modes = compute_modes(b0, eps, wavelength=lam_um, num_modes=num_modes, order=2,
                              radius=radius_um if radius_um else np.inf, n_guess=nsi * 0.75)
    te = [mo for mo in modes if mo.te_fraction > 0.5]
    mo = max(te, key=lambda q: q.n_eff.real)
    return ModeResult(mo, m, xs, d, radius_um if radius_um else np.inf, lam_um,
                      {"si": nsi, "box": nbox, "clad": ncl}, res_um)


# indices of the Si elements (core, then slab) in a P0 basis.
def si_dofs(b0):
    return np.concatenate([b0.get_dofs(elements=r).flatten() for r in SI_REGIONS])


# Properties of the TE0 mode at r = `radius_um` (inf = straight), all solves on the same mesh.
# returns a dict of plain values and arrays (no solver objects unless `keep_mode`), so it can run in a child process -
# `n_eff` and `n_g` (dispersive materials - central difference over +-`dlam_m`) -
# `index_weight` - dn_eff/dn_i per region (si, box, clad), and the check of the identity
# sum_i n_g,i dn_eff/dn_i = n_g -
# `power_fraction_si` - `dneff_dt_per_k` = sum_i (dn_eff/dn_i)(dn_i/dT), with the materials dn/dT -
# `dneff_dnsi_fd` - a finite-difference re-solve with n_Si + 1e-4, to check the weight integral -
# `weight_grid` - the weight density on a grid (for `weight_field`).
def mode_properties(xs: XSec, d: Doping, *, res_um=0.02, radius_um=P_RING_R_UM, t_k=T_REF_K, dlam_m=5e-9,
                    with_dn_check=True, with_ng=True, grid_step_um=0.002, keep_mode=False):
    t0 = time.time()
    mesh = _mode_mesh(xs, d, res_um)
    sol = solve_te0(xs, d, res_um=res_um, radius_um=radius_um, t_k=t_k, mesh=mesh)
    lam = LAMBDA0_M
    n0 = sol.n_eff.real
    n_g = None
    if with_ng:
        n_p = solve_te0(xs, d, radius_um=radius_um, lam_m=lam + dlam_m, t_k=t_k, mesh=mesh).n_eff.real
        n_m = solve_te0(xs, d, radius_um=radius_um, lam_m=lam - dlam_m, t_k=t_k, mesh=mesh).n_eff.real
        n_g = n0 - lam * (n_p - n_m) / (2 * dlam_m)
    weights = {"si": sol.region_weight(SI_REGIONS), "box": sol.region_weight("box"), "clad": sol.region_weight("clad")}
    ng_i = {"si": float(materials.physics_silicon_group_index(lam, t_k)), "box": float(materials.physics_oxide_group_index(lam, t_k, kind=xs.box)),
            "clad": float(materials.physics_oxide_group_index(lam, t_k, kind=xs.clad))}
    sum_ng_w = sum(ng_i[r] * weights[r] for r in weights)
    dndt = {"si": float(materials.physics_silicon_thermo_optic_slope(lam, t_k)), "box": float(materials.physics_oxide_thermo_optic_slope(t_k, kind=xs.box)),
            "clad": float(materials.physics_oxide_thermo_optic_slope(t_k, kind=xs.clad))}
    dneff_dt = sum(weights[r] * dndt[r] for r in weights)
    out = {"n_eff": n0, "n_g": n_g, "index_weight": weights, "n_g_material": ng_i,
           "identity_sum_ng_i_w_i": sum_ng_w, "identity_rel_residual": (sum_ng_w - n_g) / n_g if n_g else None,
           "power_fraction_si": sol.power_fraction(SI_REGIONS), "dneff_dt_per_k": dneff_dt,
           "elements": int(mesh.nelements), "res_um": res_um, "radius_um": radius_um}
    if with_dn_check:
        dn = 1e-4
        n_dn = solve_te0(xs, d, radius_um=radius_um, t_k=t_k, dn_si=dn, mesh=mesh).n_eff.real
        out["dneff_dnsi_fd"] = (n_dn - n0) / dn
    xg, yg, W = sol.weight_grid(grid_step_um)
    out["weight_grid"] = {"xg": xg, "yg": yg, "W": W, "step_um": grid_step_um}
    out["seconds"] = round(time.time() - t0, 1)
    if keep_mode:
        out["mode"] = sol
    return out


# the `WeightField` of the weight grid in a `mode_properties` result.
def weight_field(mode_props, xs, d):
    g = mode_props["weight_grid"]
    return WeightField(g["xg"], g["yg"], g["W"], xs, d, meta={"res_um": mode_props["res_um"],
                                                              "radius_um": mode_props["radius_um"]})


# process isolation
ISOLATE = True        # run each solver job in its own process (False - in this process, for debugging)


# run `fn(*args, **kw)` in a fresh spawned process, so that its memory goes back to the OS afterwards.
# femwell and DEVSIM keep their peak memory otherwise, and the 16 GB machine is shared.
# `fn` must be a module-level function of this file (it is looked up again by name in the child), and its result must pickle.
def _isolated(fn, *args, **kw):
    if not ISOLATE:
        return fn(*args, **kw)
    import importlib
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    fn = getattr(importlib.import_module("mrm.extraction.junction"), fn.__name__)
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
        return ex.submit(fn, *args, **kw).result()


# optical overlap and its cross-checks
# return carrier-induced Si index change and absorption on the (bias, node) grid.
# return (dn relative to the row nearest 0 V, absolute alpha in 1/m, reference-row index).
# Include 0 V in the sweep to use the table's reference state.
# `model` selects the plasma-dispersion fit in mrm.materials - nsm2011 is Nedeljkovic 2011, and soref1987 is Soref & Bennett 1987.
def plasma_fields(sweep, model="nsm2011", t_k=T_REF_K):
    i0 = int(np.argmin(np.abs(sweep["v"])))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", materials.MaterialRangeWarning)
        dn_abs, a_abs = physics_carrier_response_for_fit(sweep["n"], sweep["p"], model=model, warn=False)
    dn_abs, a_abs = np.asarray(dn_abs), np.asarray(a_abs)
    # temperature factors of the plasma dispersion (assumed - mrm.materials), relative to the table's T_REF_K
    fdn = (float(materials.physics_carrier_temperature_factor(t_k, "dn"))
           / float(materials.physics_carrier_temperature_factor(T_REF_K, "dn")))
    fda = (float(materials.physics_carrier_temperature_factor(t_k, "dalpha"))
           / float(materials.physics_carrier_temperature_factor(T_REF_K, "dalpha")))
    return (dn_abs - dn_abs[i0]) * fdn, a_abs * fda, i0


# return first-order dn_eff relative to 0 V and absolute alpha_FCA (1/m), one value per bias.
# dn_eff = sum_i w_i A_i dn_i.
# Here w_i is `w_nodes` (1/um^2), A_i is node area (um^2), and dn_i is the carrier-induced index change.
# use the same integral for absorption.
# the index weight is dn_eff/dn per region, not a power fraction.
# these values assume junction coverage over the full circumference (fill 1).
def overlap(sweep, w_nodes, model="nsm2011"):
    ddn, alpha, _ = plasma_fields(sweep, model, sweep.get("t_k", T_REF_K))
    wa = w_nodes * sweep["vol_um2"]          # weight x area per node (dimensionless)
    return ddn @ wa, alpha @ wa


# Finest mode mesh (um) of the direct re-solve.
# Under the former 2.7 GB self-limit, the 10 nm mode mesh of the direct re-solve was killed at 2.71 GB (rib160 lateral, 2026-10-09), so the re-solve runs on a mesh no finer than this.
# Under the 6 GB heavy cap 0.010 fits (--direct-mode-res-floor 0.010).
# the committed artefact used 0.0141.
DIRECT_MODE_RES_FLOOR_UM = 0.0141


# Direct femwell re-solve with the carrier-perturbed complex permittivity of the Si elements.
# this checks the first-order overlap without its truncation.
# each Si element gets the average of the DEVSIM fields (dn, alpha) over 28 points (a 7-level barycentric grid) of the triangle, and the complex index n_Si + dn - j alpha / (2 k0).
# returns (dn_eff(V) - dn_eff(no carriers), alpha (1/m), number of mode elements, base n_eff).
# the mode mesh is never finer than `res_floor_um` (memory).
def direct_resolve_dneff(xs, d, sweep, v_list, mode_res_um, radius_um, model="nsm2011",
                         res_floor_um=DIRECT_MODE_RES_FLOOR_UM):
    import gc

    import matplotlib.tri as mtri
    mode_res_um = max(mode_res_um, res_floor_um)
    m = _mode_mesh(xs, d, mode_res_um)
    from skfem import Basis, ElementTriP0
    b0 = Basis(m, ElementTriP0())
    core = si_dofs(b0)
    # element sub-sampling points (barycentric grid of 7 levels, 28 points per triangle)
    k = 7
    bary = np.array([(i, j, k - 1 - i - j) for i in range(k) for j in range(k - i)], float) + 1.0 / 3
    bary /= bary.sum(1, keepdims=True)
    tri_nodes = m.t[:, core]
    P = m.p
    xs_pts = (bary @ P[0][tri_nodes])   # (nb, ncore)
    ys_pts = (bary @ P[1][tri_nodes])
    tri = mtri.Triangulation(sweep["x_um"], sweep["y_um"])
    ddn, alpha, _ = plasma_fields(sweep, model)
    # restrict the DEVSIM triangulation to Si (Delaunay of Si nodes can bridge the notch above the slab)
    w2, slab = xs.width_nm * 5e-4, xs.slab_nm * 1e-3
    xm = sweep["x_um"][tri.triangles].mean(1)
    ym = sweep["y_um"][tri.triangles].mean(1)
    tri.set_mask((np.abs(xm) > w2 + 1e-9) & (ym > slab + 1e-9))
    nsi = float(materials.physics_silicon_index(LAMBDA0_M, T_REF_K))
    k0 = 2 * np.pi / LAMBDA0_M
    base = solve_te0(xs, d, radius_um=radius_um, mesh=m).n_eff
    out_dn, out_a = [], []
    for v in v_list:
        iv = int(np.argmin(np.abs(sweep["v"] - v)))
        f_dn = mtri.LinearTriInterpolator(tri, ddn[iv])
        f_a = mtri.LinearTriInterpolator(tri, alpha[iv])
        xx = np.clip(xs_pts, sweep["x_um"].min() + 1e-7, sweep["x_um"].max() - 1e-7)
        e_dn = np.ma.filled(f_dn(xx, ys_pts), np.nan)
        e_a = np.ma.filled(f_a(xx, ys_pts), np.nan)
        e_dn = np.nanmean(e_dn, 0)
        e_a = np.nanmean(e_a, 0)
        kappa = e_a / (2 * k0)          # imaginary index from intensity absorption alpha = 2 k0 kappa
        eps_c = (nsi + e_dn - 1j * kappa) ** 2
        mr = solve_te0(xs, d, radius_um=radius_um, mesh=m, eps_si_override=eps_c)
        out_dn.append(mr.n_eff.real - base.real)
        out_a.append(2 * k0 * abs(mr.n_eff.imag))
        del mr
        gc.collect()
    return np.array(out_dn), np.array(out_a), int(m.nelements), float(base.real)


# independent straight-guide n_eff and dn_eff/dn_Si with the Tidy3D LOCAL mode solver (never the cloud).
# the grid is uniform and aligned to the interfaces, with no subpixel averaging.
# the slab reaches the contacts, oxide is beyond.
# each grid step `dls_nm` (nm) gives one row - dn_eff/dn_Si comes from a re-solve with n_Si + 1e-3.
# the rows are extrapolated with `richardson` (free order only).
def tidy3d_check(xs: XSec, d: Doping, dls_nm=(20.0, 10.0, 20.0 / 3.0)):
    t0 = time.time()
    with _quiet(True), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import tidy3d as td
        from tidy3d.plugins.mode import ModeSolver
        td.config.logging.level = "ERROR"
    lam_um = LAMBDA0_M * 1e6
    w, film, slab = xs.width_nm * 1e-3, xs.film_nm * 1e-3, xs.slab_nm * 1e-3
    xc = w / 2 + d.contact_gap_nm * 1e-3
    nsi = float(materials.physics_silicon_index(LAMBDA0_M, T_REF_K))
    nbox = float(materials.physics_oxide_index(LAMBDA0_M, T_REF_K, kind=xs.box))
    ncl = float(materials.physics_oxide_index(LAMBDA0_M, T_REF_K, kind=xs.clad))
    rows = []
    for dl_nm in dls_nm:
        dl = dl_nm * 1e-3
        res = []
        for dn in (0.0, 1e-3):
            # propagation along x - cross-section in (y, z) - y lateral, z vertical
            structs = [
                td.Structure(geometry=td.Box(center=(0, 0, -0.6), size=(td.inf, td.inf, 1.2)),
                             medium=td.Medium(permittivity=nbox ** 2)),
                td.Structure(geometry=td.Box(center=(0, 0, 0.5 + film / 2), size=(td.inf, td.inf, 1.0 + film)),
                             medium=td.Medium(permittivity=ncl ** 2)),
                td.Structure(geometry=td.Box(center=(0, 0, slab / 2), size=(td.inf, 2 * xc, slab)),
                             medium=td.Medium(permittivity=(nsi + dn) ** 2)),
                td.Structure(geometry=td.Box(center=(0, 0, film / 2), size=(td.inf, w, film)),
                             medium=td.Medium(permittivity=(nsi + dn) ** 2)),
            ]
            py, pz = 2.0, 1.6          # interfaces fall on the grid for dl = 20, 10, 6.667 nm
            nzb = int(round(0.6 / dl))
            zc = -nzb * dl + pz / 2 - 1e-12
            sim = td.Simulation(size=(1.0, py, pz), center=(0, 0, zc), grid_spec=td.GridSpec.uniform(dl=dl),
                                structures=structs, medium=td.Medium(permittivity=ncl ** 2), run_time=1e-12,
                                boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic()))
            ms = ModeSolver(simulation=sim, plane=td.Box(center=(0, 0, zc), size=(0, py, pz)),
                            mode_spec=td.ModeSpec(num_modes=1, target_neff=nsi * 0.75),
                            freqs=[C0 / LAMBDA0_M])
            with _quiet(True), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                data = ms.solve()
            res.append(float(data.n_eff.values[0, 0].real))
        rows.append({"dl_nm": dl_nm, "n_eff": res[0], "dneff_dnsi": (res[1] - res[0]) / 1e-3})
    # Free-order extrapolation only - the committed rib160 run forced order 1 on a sequence that no power law fits (20 / 10 / 6.7 nm - 2.4596 / 2.4462 / 2.4372 -> 2.4192, 0.018 below the finest grid) - see tidy3d_reassessment.
    return {"rows": rows, "seconds": round(time.time() - t0, 1), "tidy3d_version": td.__version__,
            "n_eff_conv": richardson([r["n_eff"] for r in rows], [r["dl_nm"] for r in rows]),
            "dneff_dnsi_conv": richardson([r["dneff_dnsi"] for r in rows], [r["dl_nm"] for r in rows]),
            "note": "uniform grid without subpixel averaging: staircase error, not a clean power law in dl"}


# analytic depletion model
# Abrupt-junction depletion approximation (Sze & Ng) at the reverse biases `v_rev` (V).
# W   = sqrt(2 eps (V_bi + V) / q * (N_A + N_D) / (N_A N_D))
# x_n = W N_A / (N_A + N_D),   x_p = W N_D / (N_A + N_D)
# C'  = eps L_j / W     (F/m)
# L_j is the junction length in the cross-section (the film for a lateral junction - both legs for the L-shape).
# `debye=True` uses V_bi - 2 kT/q in place of V_bi.
# There is no fringe field.
# returns V_bi (V), W, x_n, x_p (nm), C' (F/m) and L_j (nm).
def analytic_depletion(xs: XSec, d: Doping, v_rev, t_k=T_REF_K, debye=False):
    v = np.asarray(v_rev, float)
    na, nd = d.na_cm3, d.nd_cm3
    vbi = float(materials.physics_junction_builtin_voltage(na, nd, t_k))
    vt = K_B * t_k / Q_E
    veff = vbi + v - (2 * vt if debye else 0.0)
    eps = EPS_SI_R * EPS0
    w_m = np.sqrt(np.maximum(2 * eps * veff / Q_E * (na + nd) / (na * nd) * 1e-6, 0.0))
    xn = w_m * na / (na + nd)
    xp = w_m * nd / (na + nd)
    c = eps * junction_length_nm(xs, d) * 1e-9 / np.where(w_m > 0, w_m, np.nan)
    return {"v_bi_v": vbi, "w_nm": w_m * 1e9, "x_n_nm": xn * 1e9, "x_p_nm": xp * 1e9, "c_f_per_m": c,
            "junction_length_nm": junction_length_nm(xs, d)}


# (n-region mask, distance in nm of every point to the metallurgical junction), for the sharp (ungraded) profile.
# X, Y in nm.
# for the L-shape the distance is to the nearer leg (or to the corner, in the n region beyond it).
def _distance_to_junction(X, Y, d: Doping):
    xt, yj = d.junction_offset_nm, d.y_junction_nm
    if d.topology == "lateral":
        n_reg = X > xt
        return n_reg, np.abs(X - xt)
    n_reg = (X > xt) | (Y > yj)
    dist = np.where(~n_reg, np.minimum(xt - X, yj - Y),
                    np.where((X >= xt) & (Y >= yj), np.hypot(X - xt, Y - yj),
                             np.where(X >= xt, X - xt, Y - yj)))
    return n_reg, dist


# Abrupt box-depletion model through the 2-D mode weight `wf` (an analytic check of DEVSIM).
# every Si point closer to the metallurgical junction than the abrupt depletion depth of its side (x_n or x_p, from the 1-D formula) is empty of carriers.
# every other point is neutral at its doping.
# a cell that straddles a depletion edge counts with its covered fraction (linear in the distance), so the result is continuous in V.
# the grid step is `h_nm` (nm).
# returns dn_eff(V) relative to 0 V and the absolute alpha_FCA(V) (1/m), with the abrupt V_bi, C' and W.
def analytic_dneff(xs: XSec, d: Doping, wf, v_rev, model="nsm2011", h_nm=2.0):
    abrupt = analytic_depletion(xs, d, v_rev)
    w2 = xs.width_nm / 2
    xc = w2 + d.contact_gap_nm
    film, slab = xs.film_nm, xs.slab_nm
    xg = np.arange(-xc + h_nm / 2, xc, h_nm)
    yg = np.arange(h_nm / 2, film, h_nm)
    X, Y = np.meshgrid(xg, yg, indexing="ij")
    in_si = (np.abs(X) <= w2) | (Y <= slab)
    W = np.where(in_si, wf.weight_at(X * 1e-3, Y * 1e-3), 0.0)
    dA = h_nm * h_nm * 1e-6                  # cell area, um^2
    d_sharp = dataclasses.replace(d, grading_nm=0.0)
    na, nd = doping_profile(X, xs, d_sharp, Y)
    n_reg, dist = _distance_to_junction(X, Y, d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", materials.MaterialRangeWarning)
        dn_neu, a_neu = physics_carrier_response_for_fit(np.where(n_reg, nd, 0.0), np.where(n_reg, 0.0, na), model=model,
                                                    warn=False)
    dn_neu, a_neu = np.asarray(dn_neu), np.asarray(a_neu)
    vv = np.atleast_1d(np.asarray(v_rev, float))
    dn_out, a_out = np.empty(vv.size), np.empty(vv.size)
    for i in range(vv.size):
        # frac = depleted fraction of each cell - 1 inside the depletion depth of its side, 0 beyond
        edge = np.where(n_reg, abrupt["x_n_nm"][i], abrupt["x_p_nm"][i])
        frac = np.clip((edge - dist) / h_nm + 0.5, 0.0, 1.0)
        dn_out[i] = np.sum(W * (1.0 - frac) * dn_neu) * dA
        a_out[i] = np.sum(W * (1.0 - frac) * a_neu) * dA
    i0 = int(np.argmin(np.abs(vv)))
    return {"dneff": dn_out - dn_out[i0], "alpha_fca_per_m": a_out, "v_bi_v": abrupt["v_bi_v"],
            "c_f_per_m": abrupt["c_f_per_m"], "w_nm": abrupt["w_nm"]}


# series resistance
# Analytic series resistance r_s(V) per unit length (ohm*m) - the resistances in series on each side.
# on each side (p and n) - the undepleted rib (film), the slab body, the slab P+/N+ and the slab P++/N++ out to the contact, plus the transfer-length contact resistance (assumed rho_c and contact width).
# Full ionization and Arora mobility (mrm.materials) - the depletion edge comes from the abrupt model.
# for the L-shape, the rib terms are 1-D path estimates with no current spreading - the DEVSIM AC value is the reference.
# returns (total r_s(V), the parts of each side).
def series_resistance_analytic(xs: XSec, d: Doping, v_rev, t_k=T_REF_K):
    abrupt = analytic_depletion(xs, d, v_rev, t_k)
    w2 = xs.width_nm / 2 * 1e-9
    film, slab = xs.film_nm * 1e-9, xs.slab_nm * 1e-9
    gp, gpp, gc = d.plus_gap_nm * 1e-9, d.pp_gap_nm * 1e-9, d.contact_gap_nm * 1e-9
    xj = d.junction_offset_nm * 1e-9
    parts = {}
    total = np.zeros_like(np.asarray(v_rev, float))
    for side, nb, carrier in (("p", d.na_cm3, "p"), ("n", d.nd_cm3, "n")):
        rho_b = float(materials.physics_doped_silicon_resistivity(nb, t_k, carrier))
        rho_p = float(materials.physics_doped_silicon_resistivity(d.n_plus_cm3, t_k, carrier))
        rho_pp = float(materials.physics_doped_silicon_resistivity(d.n_pp_cm3, t_k, carrier))
        dep = (abrupt["x_p_nm"] if side == "p" else abrupt["x_n_nm"]) * 1e-9
        if d.topology == "lateral":
            l_rib = (w2 + (xj if side == "p" else -xj)) - dep
            r_rib = rho_b * np.maximum(l_rib, 0.0) / film
        else:
            # L-shape, 1-D paths (approximate) - p, from the middle of the horizontal leg to the p-side rib edge in the layer below the junction - n, along the top layer to the vertical leg, then across the n-side rib
            yj = d.y_junction_nm * 1e-9
            leg = xj + w2
            if side == "p":
                r_rib = rho_b * (0.5 * leg) / np.maximum(yj - dep, 1e-9)
            else:
                r_rib = rho_b * ((0.5 * leg) / np.maximum(film - yj - dep, 1e-9) + (w2 - xj) / film)
        r_slab = rho_b * gp / slab
        r_plus = rho_p * (gpp - gp) / slab
        r_pp = rho_pp * max(gc - gpp - d.contact_width_nm * 1e-9, 0.0) / slab
        # transfer-length contact - R_c = sqrt(rho_c R_sh) / tanh(W_c / L_t), L_t = sqrt(rho_c / R_sh)
        rsh = rho_pp / slab                       # sheet resistance of the P++/N++ slab, ohm/sq
        rc = d.contact_rho_ohm_cm2 * 1e-4         # ohm cm^2 -> ohm m^2
        lt = math.sqrt(rc / rsh)
        r_c = math.sqrt(rc * rsh) / math.tanh(d.contact_width_nm * 1e-9 / lt)
        parts[side] = {"rho_body_ohm_m": rho_b, "rho_plus_ohm_m": rho_p, "rho_pp_ohm_m": rho_pp,
                       "rib_ohm_m_at_0v": float(np.interp(0.0, v_rev, r_rib)), "slab_body_ohm_m": r_slab,
                       "slab_plus_ohm_m": r_plus, "slab_pp_ohm_m": r_pp, "contact_ohm_m": r_c}
        total = total + r_rib + r_slab + r_plus + r_pp + r_c
    return total, parts


# Transfer-length contact resistance of both contacts (ohm*m), the term that DEVSIM's ideal contacts omit.
# same formula as in `series_resistance_analytic`.
# Without `xs` the slab is taken as 60 nm.
def contact_resistance_ohm_m(d: Doping, t_k=T_REF_K, xs: XSec | None = None):
    slab = (xs.slab_nm if xs else 60.0) * 1e-9
    tot = 0.0
    for carrier in ("p", "n"):
        rsh = float(materials.physics_doped_silicon_resistivity(d.n_pp_cm3, t_k, carrier)) / slab
        rc = d.contact_rho_ohm_cm2 * 1e-4
        lt = math.sqrt(rc / rsh)
        tot += math.sqrt(rc * rsh) / math.tanh(d.contact_width_nm * 1e-9 / lt)
    return tot


# small-signal EO response
# exact small-signal coupled-mode (TCMT) response of the through port to a resonance modulation.
# the ring is driven at the resonance shift d omega_r, with the loss change d(kappa_i/2) = q_loss * d omega_r.
# x_detune = 2 Delta / kappa, with Delta = omega_r - omega_laser and kappa the loaded decay rate (omega0 / Q_L) -
# kappa_e_frac is the share of the bus coupling in kappa.
# the small-signal field response has a pole pair at s = +-j Delta - kappa/2 (Sacher & Poon 2008).
# returns the complex ratio H(f)/H(0), f in Hz.
# `kappa_d_frac` is accepted but not used - the drop coupling enters only through Q_L (kappa includes it).
def h_opt(f_hz, *, q_loaded, x_detune, kappa_e_frac=0.5, kappa_d_frac=0.0, q_loss=0.0, lam_m=LAMBDA0_M):
    w0 = 2 * math.pi * C0 / lam_m
    kap = w0 / q_loaded
    ke = kappa_e_frac * kap
    dlt = 0.5 * x_detune * kap
    s_in = 1.0
    a0 = math.sqrt(ke) * s_in / (kap / 2 - 1j * dlt)
    t0 = s_in - math.sqrt(ke) * a0

    def H(s):
        da = (1j - q_loss) * a0 / (s - 1j * dlt + kap / 2)
        dac = (-1j - q_loss) * np.conj(a0) / (s + 1j * dlt + kap / 2)
        return -math.sqrt(ke) * (np.conj(t0) * da + t0 * dac)
    s = 2j * math.pi * np.asarray(f_hz, float)
    return H(s) / H(0.0)


# Electrical 3-dB frequency (GHz) of a normalized response - the first f with |H|^2 = 1/2 (nan if none).
# the crossing is found on a fine grid up to `f_max_ghz` and then refined with brentq.
def f3db_ghz(h_func, f_max_ghz=400.0):
    from scipy.optimize import brentq
    fg = np.linspace(0.01, f_max_ghz, 8000) * 1e9
    mag = np.abs(h_func(fg)) ** 2 - 0.5
    idx = np.where(np.sign(mag[:-1]) != np.sign(mag[1:]))[0]
    if idx.size == 0:
        return float("nan")
    i = idx[0]
    return brentq(lambda f: abs(h_func(np.array([f]))[0]) ** 2 - 0.5, fg[i], fg[i + 1]) / 1e9


# EO 3-dB bandwidth (GHz) - a single RC pole (tau_rc_s, s) times the exact optical response `h_opt`.
def eo_bandwidth_ghz(tau_rc_s, *, q_loaded, x_detune, q_loss=0.0, kappa_e_frac=0.5):
    def h(f):
        return h_opt(f, q_loaded=q_loaded, x_detune=x_detune, q_loss=q_loss, kappa_e_frac=kappa_e_frac) / \
            (1 + 2j * math.pi * np.asarray(f) * tau_rc_s)
    return f3db_ghz(h)


# report helpers
# resonance shift (pm) of an index change - dlambda = (lambda / n_g) fill dn_eff.
def shift_pm(dneff, n_g, fill=1.0, lam_m=LAMBDA0_M):
    return lam_m / n_g * fill * np.asarray(dneff) * 1e12


# Fill fraction that reproduces CAL-5 (the measured shift against reverse bias), two ways.
# (a) `fill_endpoint` - the endpoint definition, the 52.8 pm/V average over 0 to 1.6 V reverse.
# (b) `fill_lsq` - the least-squares fit to the three read-off points, with its residual.
# `relief_pm` (pm at the CAL-5 biases) adds the self-heating relief to the measured shifts first.
def fill_for_cal5(v, dneff, n_g, lam_m=LAMBDA0_M, relief_pm=None):
    s1 = shift_pm(np.interp(CAL5_V, v, dneff), n_g, 1.0, lam_m)
    y = np.array(CAL5_SHIFT_PM, float)
    if relief_pm is not None:
        y = y + np.asarray(relief_pm, float)
    f_end = (CAL5_AVG_PM_PER_V * 1.6 + (relief_pm[-1] if relief_pm is not None else 0.0)) / s1[-1]
    f_lsq = float(s1 @ y / (s1 @ s1))
    res = f_lsq * s1 - y
    return {"fill_endpoint": float(f_end), "fill_lsq": f_lsq, "lsq_residual_pm": _sigs(res, 4),
            "lsq_rms_pm": float(np.sqrt(np.mean(res ** 2))), "shift_at_fill1_pm": _sigs(s1, 5)}


# the n_g that each dlambda/dT and FSR hypothesis implies, for the CAL-5 conversion (lambda/n_g) f dn_eff.
# H_solver - the bent-mode n_g of this cross-section (the FSR then sets the radius, not n_g).
# H86 (key `H86_via_R1` - R1 is the thermo-optic relation R1_thermo_optic of mrm/params/relations.py, dlambda/dT = (lambda/n_g)(dn_eff/dT + n_eff alpha_L)) - with dlambda/dT at the printed 86 pm/K and dn_eff/dT
# held at the solver value, n_g = lambda (dn_eff/dT + n_eff alpha_L) / 86 pm/K.
# this is the only way that 86 pm/K changes the pm-per-dn_eff conversion.
# the heater and self-heating gains are anchored on the measured heater efficiency, so they do not depend on dlambda/dT.
# each FSR window with the radius pinned at 7.5 um (radius and FSR both given) - n_g = c / (FSR 2 pi R).
def ng_hypotheses(n_g_solver, n_eff, dneff_dt, t_k=T_REF_K, lam_m=LAMBDA0_M):
    alpha_l = float(materials.physics_silicon_expansion_coefficient(t_k))
    out = {"H_solver": {"n_g": n_g_solver, "basis": "femwell bent mode at r_ref"},
           "H86_via_R1": {"n_g": lam_m * (dneff_dt + n_eff * alpha_l) / (H86_PM_PER_K * 1e-12),
                          "basis": "R1 with dn_eff/dT from the solver, dlambda/dT = 85.9 pm/K"}}
    L = 2 * math.pi * P_RING_R_UM * 1e-6
    for k, (f0, flo, fhi) in FSR_HYPOTHESES_THZ.items():
        out[f"FSR_{k}_R7.5um"] = {"n_g": C0 / (f0 * 1e12 * L), "n_g_range": [C0 / (fhi * 1e12 * L),
                                                                            C0 / (flo * 1e12 * L)],
                                  "basis": f"FSR {f0} THz ({flo}-{fhi}) at R = 7.5 um pinned"}
    return out


# first-order self-heating relief (pm) of a DC resonance read-out, at every bias of `alpha_fca_v` (1/m).
# at the transmission dip of a near-critically coupled ring, the loss of stored energy is about P_in.
# so the heat is eta(V) L(V) P_in, with eta(V)     = (f alpha_FCA(V) + eta_other alpha_i0) / alpha_i(V)
# alpha_i(V) = alpha_i0 + f (alpha_FCA(V) - alpha_FCA(0))
# L(V)       = 4 k_e k_i / (k_e + k_i)^2            (the dip depth - k_e fixed, critical at 0 V)
# Reverse bias lowers alpha_FCA, which cools the ring and blue-shifts it -
# relief(V) = -K_SH P_in [eta(V) L(V) - eta(0) L(0)]
# K_SH (pm/mW absorbed) is `k_sh_pm_per_mw` - P_in is `p_in_mw` (mW).
# a positive relief means that the measured red shift is smaller than the EO shift.
def selfheat_relief_pm(alpha_fca_v, fill, alpha_i0, p_in_mw, k_sh_pm_per_mw=405.0, eta_other=0.0):
    a = np.asarray(alpha_fca_v, float)
    da = fill * (a - a[0])
    ai = alpha_i0 + da
    eta = (fill * a + eta_other * alpha_i0) / ai
    ke = alpha_i0       # critical at 0 V (in loss units)
    L = 4 * ke * ai / (ke + ai) ** 2
    heat = eta * L
    return -k_sh_pm_per_mw * p_in_mw * (heat - heat[0])


# the pipeline
# the reference radius r_ref (um) of the bent mode, and where it comes from.
# it is read from modes_<xsec>.json when that file exists and passes its sha256.
# Otherwise it is the self-consistent radius r = c / (2 pi n_g,bent(r) FSR_design), iterated here (two passes give 1e-4 um).
def resolve_r_ref(xs: XSec, d: Doping, log=print, res_um=0.02):
    p = OUT_DIR / f"modes_{xs.name}.json"
    sc = OUT_DIR / f"modes_{xs.name}.sidecar.json"
    if p.exists() and sc.exists():
        try:
            side = json.loads(sc.read_text())
            if side.get("sha256") == _sha256(p):
                r = float(json.loads(p.read_text())["r_ref_um"])
                return r, {"source": f"modes_{xs.name}.json", "sha256": side["sha256"]}
        except Exception as exc:          # fall back to the local computation
            log(f"  modes artefact unreadable ({exc!r}); computing r_ref here")
    hist = []
    mode_props = _isolated(mode_properties, xs, d, res_um=res_um, radius_um=np.inf, with_dn_check=False)
    r = C0 / (2 * math.pi * mode_props["n_g"] * FSR_DESIGN_HZ) * 1e6
    hist.append({"r_um": r, "n_g": mode_props["n_g"], "from": "straight"})
    for _ in range(2):
        mode_props = _isolated(mode_properties, dataclasses.replace(xs, r_ref_um=r), d, res_um=res_um, radius_um=r,
                               with_dn_check=False)
        r_new = C0 / (2 * math.pi * mode_props["n_g"] * FSR_DESIGN_HZ) * 1e6
        hist.append({"r_um": r_new, "n_g": mode_props["n_g"], "from": f"bent at {r:.5f}"})
        if abs(r_new - r) < 1e-4:
            r = r_new
            break
        r = r_new
    return r, {"source": "self-consistent 1.8 THz FSR (junction.py; modes artefact absent)", "iterations": hist,
               "res_um": res_um}


# select symmetric body doping N_A = N_D (cm^-3) for the CAL-5 endpoint fill `fill_target`.
# Sweep levels from low to high until the required fill drops below the target.
# Interpolate in log space between the two levels and round to 2 significant digits.
# CAL-5 alone cannot separate doping from fill.
# this rule selects one assumed doping level.
# the Jacobian records sensitivity per decade of doping.
# return (Doping with the selected body density, selection record).
def select_doping(xs: XSec, base: Doping, wf, n_g, *, log=print, scale=2.0, fill_target=FILL_NOMINAL,
                  levels=SELECT_LEVELS):
    vj = np.array([0.0, 0.8, 1.2, 1.6])
    rows = []
    for N in levels:
        d = dataclasses.replace(base, na_cm3=N, nd_cm3=N)
        run = _devsim_and_overlap(xs, d, vj, wf, scale, ac=False)
        cal5 = fill_for_cal5(vj, run["dneff"], n_g)
        rows.append({"n_cm3": N, "fill_endpoint": cal5["fill_endpoint"], "lsq_rms_pm": cal5["lsq_rms_pm"],
                     "alpha_fca_0v_per_m": float(run["alpha"][0]),
                     "eff_avg_pm_per_v_fill1": float(shift_pm(run["dneff"][-1], n_g)) / 1.6})
        log(f"  select: N {N:.2e}: fill {cal5['fill_endpoint']:.3f}, alpha0 {run['alpha'][0]:.1f} /m")
        if cal5["fill_endpoint"] < fill_target and len(rows) >= 2:
            break
    f = np.array([r["fill_endpoint"] for r in rows])
    lg = np.log10([r["n_cm3"] for r in rows])
    if f.min() > fill_target:
        n_sel, status = rows[-1]["n_cm3"], "target not reached: highest level used"
    elif f.max() < fill_target:
        n_sel, status = rows[0]["n_cm3"], "all levels below target: lowest level used"
    else:
        k = int(np.where((f[:-1] >= fill_target) & (f[1:] < fill_target))[0][0])
        t = (math.log(f[k]) - math.log(fill_target)) / (math.log(f[k]) - math.log(f[k + 1]))
        n_sel = 10 ** (lg[k] + t * (lg[k + 1] - lg[k]))
        n_sel = float(f"{n_sel:.2g}")
        status = "interpolated"
    out = {"rule": f"symmetric N at which the CAL-5 endpoint fill = {fill_target} (log-linear interpolation)",
           "fill_target": fill_target, "status": status, "selected_n_cm3": n_sel,
           "rows": [{k: _sig(v, 5) for k, v in r.items()} for r in rows], "devsim_scale": scale,
           "n_g": _sig(n_g, 6)}
    return dataclasses.replace(base, na_cm3=n_sel, nd_cm3=n_sel), out


# one DEVSIM sweep in its own process, reduced to what the pipeline needs.
# returns a dict per bias `v` (V) - `dneff` and `alpha` (the overlap with the weight field `wf`, 1/m for alpha), the electron and hole totals (1/m), C from dQ/dV (`c_dq` from electrons, `c_dq_h` from holes, F/m), and with `ac` the AC quantities at `v_ac` (C in F/m, R in ohm*m).
# `keep` also returns the raw sweep as `dv`.
# `w_si_integral` is the weight integrated over the DEVSIM Si nodes (a check against femwell).
def _devsim_and_overlap(xs, d, v, wf, scale, ac=True, ac_v=None, oxide=True, ox_extent_um=OX_EXTENT_UM, t_k=T_REF_K,
                        keep=False, f_hi_hz=2e10, two_freq=False):
    v = np.asarray(v, float)
    sweep = _isolated(run_devsim, xs, d, v, scale=scale, ac=ac, ac_v=ac_v, oxide=oxide, ox_extent_um=ox_extent_um,
                      t_k=t_k, f_hi_hz=f_hi_hz, two_freq=two_freq)
    w_nodes = wf.weight_at(sweep["x_um"], sweep["y_um"])
    dneff, alpha = overlap(sweep, w_nodes)
    ne, nh = carriers_per_m(sweep)
    out = {"v": sweep["v"], "dneff": dneff, "alpha": alpha, "ne_per_m": ne, "nh_per_m": nh,
           "w_si_integral": float(w_nodes @ sweep["vol_um2"]), "nodes_si": sweep["nodes_si"], "mesh": sweep["mesh"],
           "seconds": sweep["seconds"]}
    if sweep["v"].size >= 3:
        # C = dQ/dV per unit length - the charge on each side changes by q dN as the bias changes by dV
        out["c_dq"] = -Q_E * np.gradient(ne, sweep["v"], edge_order=2)
        out["c_dq_h"] = -Q_E * np.gradient(nh, sweep["v"], edge_order=2)
    if ac:
        out["v_ac"] = sweep["ac_v"]
        out["c_ac"] = sweep["c_ac_f_per_m"]
        out["r_ac"] = sweep["r_ac_ohm_m"]
        if two_freq:
            out["c_lo"] = sweep["c_lo_f_per_m"]
    if keep:
        out["dv"] = sweep
    return out


# arr (sampled on the bias grid v) at bias `at`, by linear interpolation.
def _at(v, arr, at):
    return float(np.interp(at, v, arr))


# the headline scalars that the convergence studies and the Jacobian compare.
# dn_eff at 1.6, 1.0, 4.0 and -0.5 V - the average shift over 0 to 1.6 V at fill 1 (pm/V) - alpha_FCA at 0 and 2 V (1/m) - C at 1 and 2 V (F/m) - r_s at 1 V (ohm*m) and f_RC = 1 / (2 pi r_s C) at 1 V (GHz).
# c and r are on the grid v_ac - r includes the contact term.
def _summary_numbers(v, dneff, alpha, n_g, v_ac, c, r):
    avg_shift_pm_per_v = float(shift_pm(_at(v, dneff, 1.6), n_g)) / 1.6
    tau_rc_s = _at(v_ac, r, 1.0) * _at(v_ac, c, 1.0)
    return {"dneff_1v6": _at(v, dneff, 1.6), "dneff_1v": _at(v, dneff, 1.0), "dneff_4v": _at(v, dneff, 4.0),
            "dneff_fwd0v5": _at(v, dneff, -0.5), "eff_avg_0_1v6_pm_per_v_fill1": avg_shift_pm_per_v,
            "alpha_fca_0v_per_m": _at(v, alpha, 0.0), "alpha_fca_2v_per_m": _at(v, alpha, 2.0),
            "c_1v_f_per_m": _at(v_ac, c, 1.0), "c_2v_f_per_m": _at(v_ac, c, 2.0),
            "r_series_1v_ohm_m": _at(v_ac, r, 1.0), "f_rc_1v_ghz": 1.0 / (2 * math.pi * tau_rc_s) / 1e9}


# `_summary_numbers` of a `_devsim_and_overlap` result, with the contact resistance added to r.
def _run_summary(rr, n_g, r_contact):
    return _summary_numbers(rr["v"], rr["dneff"], rr["alpha"], n_g, rr["v_ac"], rr["c_ac"], rr["r_ac"] + r_contact)


AC_V = np.array([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])     # biases of the small-signal AC solves, V
QUICK = {"scale": 2.8284, "ladder": [4.0, 3.3636, 2.8284], "study": 4.0}   # --quick (tests)
# Production DEVSIM scales (1 = 1 nm at the junction).
# `scale` is the production mesh, `ladder` the three-level
# convergence series (coarse to fine, ending at the production mesh), and `study` the mesh of the side studies (Jacobian, oxide extent, temperature).
# Peak memory is about 50 kB per mesh node for the lateral junction and about 90 kB per node for the L-shape (measured - 2.86 GB at 31k nodes).
# so the L-shape (fine in x and in y) runs two levels coarser than the lateral junction.
PROD = {"lshape": {"scale": 2.0, "ladder": [2.8284, 2.3784, 2.0], "study": 2.8284},
        "lateral": {"scale": 1.0, "ladder": [2.0, 1.4142, 1.0], "study": 1.4142}}
V_SUBSET = np.array([-0.5, 0.0, 1.0, 1.6, 2.0, 4.0])     # biases of the convergence and Jacobian sweeps, V


# DEVSIM scales of a run - QUICK or PROD[topology], plus the mesh floor (um) of the direct re-solve.
# the non-None keys of `prod` (scale, ladder, study - the command-line overrides) replace the defaults.
# the ladder must have three scales, coarse to fine.
def devsim_settings(topology, *, quick=False, prod=None, direct_res_floor_um=None):
    cfg = dict(QUICK if quick else PROD[topology])
    for k, x in (prod or {}).items():
        if x is None:
            continue
        if k not in ("scale", "ladder", "study"):
            raise ValueError(f"unknown DEVSIM setting {k!r}")
        cfg[k] = [float(y) for y in x] if k == "ladder" else float(x)
    if len(cfg["ladder"]) != 3 or any(b >= a for a, b in zip(cfg["ladder"][:-1], cfg["ladder"][1:])):
        raise ValueError("the ladder needs three scales, coarse to fine")
    cfg["direct_mode_res_floor_um"] = (DIRECT_MODE_RES_FLOOR_UM if direct_res_floor_um is None
                                       else float(direct_res_floor_um))
    return cfg


# Central-difference Jacobian of the summary numbers (`_summary_numbers`) with respect to the assumptions.
# the inputs are the geometry (width, film, slab) and the doping (N_A, N_D per decade, junction offset, L-shape junction depth, implant and contact gaps, grading, the side of the n body).
# Geometry steps re-solve the mode (and n_g) at fixed r_ref - doping steps reuse the nominal mode.
# Two kinds are not central differences - the grading is a forward step from the nominal 2 nm, and outer_side is the difference 'p outside' minus 'n outside' (the mode is mirrored by a negative bend radius).
# `quick` keeps two inputs - `light` keeps the geometry and the main doping inputs.
def jacobian(xs, d, wf_ref, n_g, *, quick, scale, mode_res_um, log=print, light=False):
    v_jac = V_SUBSET
    steps = [("width_nm", 20.0, "geom"), ("film_nm", 10.0, "geom"), ("slab_nm", 10.0, "geom"),
             ("log10_na_cm3", 0.1, "dop"), ("log10_nd_cm3", 0.1, "dop"), ("junction_offset_nm", 20.0, "dop"),
             ("plus_gap_nm", 50.0, "dop"), ("contact_gap_nm", 200.0, "dop"), ("grading_nm", 10.0, "dop_fwd"),
             ("outer_side", None, "swap")]
    if d.topology == "lshape":
        steps.insert(6, ("y_junction_nm", 10.0, "dop"))
    if quick:
        steps = [steps[0], steps[3]]
    elif light:
        steps = [x for x in steps if x[0] in ("width_nm", "film_nm", "slab_nm", "log10_na_cm3", "log10_nd_cm3",
                                              "junction_offset_nm", "y_junction_nm")]
    rows, base = {}, None
    for name, h, kind in steps:
        vals = []
        signs = (+1, -1) if kind in ("geom", "dop") else (+1, 0)
        for sgn in signs:
            xs2, d2, wf, ng2 = xs, d, wf_ref, n_g
            if sgn == 0:
                if base is None:
                    run0 = _devsim_and_overlap(xs, d, v_jac, wf_ref, scale)
                    base = dict(_run_summary(run0, n_g, contact_resistance_ohm_m(d, T_REF_K, xs)), n_g=n_g)
                vals.append(base)
                continue
            if kind == "geom":
                xs2 = dataclasses.replace(xs, **{name: getattr(xs, name) + sgn * h})
            elif kind == "swap":
                xs2 = dataclasses.replace(xs, r_ref_um=-xs.r_ref_um)    # mirror - p side outside
            elif name.startswith("log10_"):
                key = name[6:]
                d2 = dataclasses.replace(d, **{key: getattr(d, key) * 10 ** (sgn * h)})
            else:
                d2 = dataclasses.replace(d, **{name: getattr(d, name) + sgn * h})
            if kind in ("geom", "swap"):
                mode_props = _isolated(mode_properties, xs2, d2, res_um=mode_res_um, radius_um=xs2.r_ref_um,
                                       with_dn_check=False)
                wf, ng2 = weight_field(mode_props, xs2, d2), mode_props["n_g"]
            run = _devsim_and_overlap(xs2, d2, v_jac, wf, scale)
            vals.append(dict(_run_summary(run, ng2, contact_resistance_ohm_m(d2, T_REF_K, xs2)), n_g=ng2))
        denom = 2 * h if kind in ("geom", "dop") else (h if h else 1.0)
        rows[name] = {k: (vals[0][k] - vals[1][k]) / denom for k in vals[0]}
        log(f"  jacobian {name}: d(pm/V)/d = {rows[name]['eff_avg_0_1v6_pm_per_v_fill1']:.4g}, "
            f"d(alpha0)/d = {rows[name]['alpha_fca_0v_per_m']:.4g}, d(C1)/d = {rows[name]['c_1v_f_per_m']:.3g}")
    names = list(rows)
    keys = list(next(iter(rows.values())))
    return {"d": names, "step": {n: h for n, h, _ in steps if n in rows},
            "of": {k: [_sig(rows[n][k], 5) for n in names] for k in keys},
            "base": {k: _sig(v_, 7) for k, v_ in (base or {}).items()},
            "note": ("central differences (grading: forward step from the nominal 2 nm; outer_side: the difference "
                     "'p outside' minus 'n outside' (the nominal), not a derivative); densities per decade (log10); "
                     "geometry steps re-solve the mode and n_g; DEVSIM scale %.4g, mode res %.4g um; "
                     "eff_avg is at fill 1 with the perturbed n_g" % (scale, mode_res_um))}


# run extraction for one cross-section and topology, then return (artefact, sidecar) dicts.
# Resolve r_ref and both optical modes first.
# select the L-shape doping from CAL-5 when needed.
# then solve the carrier sweep, AC impedance, checks, and sensitivities.
# build the reports and output dicts last.
# this function does not write them - `write_artefact` writes the JSON files.
# `light` (used for the non-default topology) keeps the production sweep, the three-level DEVSIM and mode convergence, the direct re-solve and the depletion check.
# it drops the oxide-extent study, Tidy3D (the same mode as the default artefact), the temperature run and the Jacobian rows other than geometry and main doping.
# `prod` overrides keys of the DEVSIM settings (`scale`, `ladder`, `study`), and `direct_res_floor_um` the finest mode mesh of the direct re-solve.
# the defaults are the settings of the committed artefact, chosen under the former 2.7 GB self-limit.
# `doping` replaces the nominal doping (and skips the L-shape doping selection).
def extract(xs_name="rib160", *, topology=DEFAULT_TOPOLOGY, quick=False, log=print, doping=None,
            do_crosschecks=True, light=False, prod=None, direct_res_floor_um=None):
    t_start = time.time()
    # 1.
    # doping, r_ref, solver settings, and the bent and straight TE0 modes with their index weight fields
    d = doping or nominal_doping(xs_name, topology)
    xs0 = XSECS[xs_name]
    r_ref, r_ref_info = resolve_r_ref(xs0, d, log=log, res_um=0.04 if quick else 0.02)
    xs = dataclasses.replace(xs0, r_ref_um=round(r_ref, 6))
    log(f"[{xs_name}] r_ref = {xs.r_ref_um:.5f} um ({r_ref_info['source']})")
    v = v_grid(quick)
    cfg = devsim_settings(d.topology, quick=quick, prod=prod, direct_res_floor_um=direct_res_floor_um)
    res_floor = cfg["direct_mode_res_floor_um"]
    scale = cfg["scale"]
    study = cfg["study"]
    mode_res = 0.03 if quick else 0.010
    log(f"[{xs_name}] mode solves (femwell order 2, core res {mode_res} um; bent R = {xs.r_ref_um} um and straight)")
    bent = _isolated(mode_properties, xs, d, res_um=mode_res, radius_um=xs.r_ref_um, with_dn_check=True)
    straight = _isolated(mode_properties, xs, d, res_um=mode_res, radius_um=np.inf, with_dn_check=not quick)
    wf, wf_straight = weight_field(bent, xs, d), weight_field(straight, xs, d)
    n_g = bent["n_g"]
    log(f"  bent: n_eff {bent['n_eff']:.6f}, n_g {n_g:.5f}, dneff/dnSi {bent['index_weight']['si']:.5f} "
        f"(fd {bent['dneff_dnsi_fd']:.5f}), power fraction {bent['power_fraction_si']:.4f}, {bent['elements']} el, "
        f"{bent['seconds']} s; straight n_eff {straight['n_eff']:.6f}, n_g {straight['n_g']:.5f}")
    # 2.
    # L-shape only - the nominal doping that gives the target fill at CAL-5
    selection = None
    if doping is None and d.topology == "lshape" and not quick:
        log(f"[{xs_name}] nominal doping selection (fill = {FILL_NOMINAL} at CAL-5)")
        d, selection = select_doping(xs, d, wf, n_g, log=log)
        log(f"  selected N_A = N_D = {d.na_cm3:.3g} cm^-3 ({selection['status']})")
    # 3.
    # the production DC sweep (dn_eff, alpha, C from dQ/dV) and the AC jobs (R, and C as a check)
    log(f"[{xs_name}] DEVSIM production sweep ({v.size} biases, DC, scale {scale})")
    dc = _devsim_and_overlap(xs, d, v, wf, scale, ac=False, keep=True)
    sweep = dc["dv"]
    log(f"  {sweep['nodes_si']} Si nodes, {sweep['seconds']} s")
    ac_biases = AC_V if not quick else np.array([-0.5, 0.0, 1.0, 2.0, 4.0])
    log(f"[{xs_name}] DEVSIM small-signal AC at {ac_biases.tolist()} V (20 GHz)")
    # several isolated AC jobs (DEVSIM keeps each AC matrix allocated) - 0 V is in each one, so dn_eff has one reference
    parts = [_devsim_and_overlap(xs, d, np.union1d(chunk, [0.0]), wf, scale, ac=True, ac_v=chunk)
             for chunk in np.array_split(ac_biases, 4 if not quick else 2)]
    ac_run = {k: np.concatenate([q[k] for q in parts]) for k in ("v", "dneff", "v_ac", "c_ac", "r_ac")}
    dneff_straight, alpha_straight = overlap(sweep, wf_straight.weight_at(sweep["x_um"], sweep["y_um"]))
    ne, nh = dc["ne_per_m"], dc["nh_per_m"]
    c_dq, c_dq_h = dc["c_dq"], dc["c_dq_h"]
    from scipy.interpolate import PchipInterpolator
    r_contact = contact_resistance_ohm_m(d, T_REF_K, xs)
    r_dev = PchipInterpolator(ac_run["v_ac"], ac_run["r_ac"])(v)
    r_total = r_dev + r_contact
    c_grid = c_dq                                   # low-frequency C(V) on the full grid (checked against AC)
    # 4.
    # the analytic models (checks of DEVSIM)
    r_an, r_parts = series_resistance_analytic(xs, d, v)
    dep = depletion_width_nm(sweep, xs, d)
    abrupt = analytic_depletion(xs, d, v)
    abrupt_debye = analytic_depletion(xs, d, v, debye=True)
    abrupt_model = analytic_dneff(xs, d, wf, v)
    i0 = int(np.argmin(np.abs(v)))
    # loss ratio q(V) = -lambda (d alpha/dV) / (4 pi d dneff/dV) - the loss change per resonance change that h_opt uses - positive under depletion (alpha falls while dn_eff rises)
    q_loss = -LAMBDA0_M * np.gradient(dc["alpha"], v) / (4 * math.pi * np.gradient(dc["dneff"], v))
    summary = _summary_numbers(v, dc["dneff"], dc["alpha"], n_g, v, c_grid, r_total)
    log(f"  dneff(1.6 V) {summary['dneff_1v6']:.5e}; {summary['eff_avg_0_1v6_pm_per_v_fill1']:.3f} pm/V at fill 1; "
        f"alpha_FCA(0) {summary['alpha_fca_0v_per_m']:.2f} /m; C(1 V) {summary['c_1v_f_per_m']:.4e} F/m; "
        f"r_s(1 V) {summary['r_series_1v_ohm_m']:.4e} ohm m; f_RC(1 V) {summary['f_rc_1v_ghz']:.1f} GHz")

    # 5.
    # convergence studies - the DEVSIM mesh ladder (forced order 2 where no order is observed), the oxide extent, the mode mesh, the bias grid and the AC frequency
    conv = {}
    v_conv = V_SUBSET
    scales = cfg["ladder"]
    log(f"[{xs_name}] DEVSIM mesh convergence (scales {scales})")
    sc_rows, sc_ok, sc_failed = [], [], []
    for sc in scales:
        try:
            run = _devsim_and_overlap(xs, d, v_conv, wf, sc)
        except Exception as exc:          # a coarse level may not converge at high doping - record it
            sc_failed.append({"scale": sc, "error": str(exc)[:200]})
            log(f"  scale {sc}: FAILED ({str(exc)[:80]})")
            continue
        sn = _run_summary(run, n_g, r_contact)
        sn["nodes_si"] = run["nodes_si"]
        sc_rows.append(sn)
        sc_ok.append(sc)
        log(f"  scale {sc}: {sn['nodes_si']} Si nodes, dneff(1.6) {sn['dneff_1v6']:.7e}, C(1) "
            f"{sn['c_1v_f_per_m']:.6e}, alpha(0) {sn['alpha_fca_0v_per_m']:.5f}, r(1) {sn['r_series_1v_ohm_m']:.6e}")
    scales = sc_ok
    ckeys = ("dneff_1v6", "dneff_1v", "dneff_4v", "dneff_fwd0v5", "alpha_fca_0v_per_m", "alpha_fca_2v_per_m",
             "c_1v_f_per_m", "c_2v_f_per_m", "r_series_1v_ohm_m")
    conv["devsim_mesh"] = {"scales": scales, "h_junction_nm": [1.0 * x for x in scales],
                           "nodes_si": [x["nodes_si"] for x in sc_rows], "production_scale": scale,
                           "failed_levels": sc_failed,
                           **{k: richardson([x[k] for x in sc_rows], scales, order=2) for k in ckeys}}
    if not quick and not light:
        log(f"[{xs_name}] oxide-extent convergence and fringe fraction")
        ox_rows = []
        for ext in (0.3, 0.6, 1.2):
            run = _devsim_and_overlap(xs, d, np.array([0.0, 1.0, 2.0]), wf, study, ox_extent_um=ext)
            ox_rows.append({"ox_extent_um": ext, "c_0v_f_per_m": _at(run["v_ac"], run["c_ac"], 0.0),
                            "c_1v_f_per_m": _at(run["v_ac"], run["c_ac"], 1.0),
                            "c_2v_f_per_m": _at(run["v_ac"], run["c_ac"], 2.0)})
        run = _devsim_and_overlap(xs, d, np.array([0.0, 1.0, 2.0]), wf, study, oxide=False)
        run_ox = _devsim_and_overlap(xs, d, np.array([0.0, 1.0, 2.0]), wf, study, ac=False)
        c_no = _at(run["v_ac"], run["c_ac"], 1.0)
        abrupt_no_ox = analytic_dneff(xs, d, wf, np.array([0.0, 1.0, 2.0]))
        conv["oxide_effect_on_dneff"] = {
            "v": [1.0, 2.0], "with_oxide": [_at(run_ox["v"], run_ox["dneff"], x) for x in (1.0, 2.0)],
            "no_oxide": [_at(run["v"], run["dneff"], x) for x in (1.0, 2.0)],
            "analytic": [float(abrupt_no_ox["dneff"][1]), float(abrupt_no_ox["dneff"][2])],
            "analytic_vs_no_oxide_rel": [_sig(float(abrupt_no_ox["dneff"][k]) / _at(run["v"], run["dneff"], x) - 1, 4)
                                         for k, x in ((1, 1.0), (2, 2.0))],
            "note": "the fringe field through the oxide depletes extra carriers near the Si surfaces; the abrupt "
                    "model has no fringe, so it should be compared with the no-oxide DEVSIM run"}
        conv["oxide_extent"] = {"rows": ox_rows, "no_oxide_c_1v_f_per_m": c_no,
                                "fringe_fraction_1v": 1.0 - c_no / ox_rows[1]["c_1v_f_per_m"],
                                "rel_change_production_to_double_1v": ox_rows[2]["c_1v_f_per_m"]
                                / ox_rows[1]["c_1v_f_per_m"] - 1.0,
                                "note": "Neumann outer boundary; production uses %.1f um" % OX_EXTENT_UM}
        log(f"  C(1 V) at 0.3/0.6/1.2 um: {[round(x['c_1v_f_per_m'] * 1e10, 5) for x in ox_rows]} e-10 F/m; "
            f"no oxide {c_no:.4e}")
    log(f"[{xs_name}] mode mesh convergence")
    res_list = [0.06, 0.042, 0.03] if quick else ([0.02, 0.0141, 0.010] if light else
                                                   [0.04, 0.0283, 0.02, 0.0141, 0.010])
    m_rows = []
    for res in res_list:
        props = _isolated(mode_properties, xs, d, res_um=res, radius_um=xs.r_ref_um, with_dn_check=False)
        dn_r, a_r = overlap(sweep, weight_field(props, xs, d).weight_at(sweep["x_um"], sweep["y_um"]))
        m_rows.append({"res_um": res, "elements": props["elements"], "n_eff": props["n_eff"], "n_g": props["n_g"],
                       "dneff_dnsi": props["index_weight"]["si"], "dneff_1v6": _at(v, dn_r, 1.6),
                       "alpha_fca_0v_per_m": _at(v, a_r, 0.0)})
        log(f"  res {res}: {props['elements']} el, n_eff {props['n_eff']:.7f} n_g {props['n_g']:.6f} dneff(1.6) "
            f"{m_rows[-1]['dneff_1v6']:.7e} alpha(0) {m_rows[-1]['alpha_fca_0v_per_m']:.5f}")
    conv["mode_mesh"] = {"res_um": res_list, "elements": [x["elements"] for x in m_rows], "production_res_um": mode_res,
                         **{k: richardson([x[k] for x in m_rows], res_list, order=4)
                            for k in ("n_eff", "n_g", "dneff_dnsi", "dneff_1v6", "alpha_fca_0v_per_m")}}
    if not quick:
        v_mid = np.array([0.025, 1.025, 1.575, 3.975])
        run = _devsim_and_overlap(xs, d, np.union1d(v_mid, [0.0]), wf, scale, ac=False)
        solved = np.interp(v_mid, run["v"], run["dneff"])
        lin = np.interp(v_mid, v, dc["dneff"])
        conv["bias_grid"] = {"v_mid": _sigs(v_mid), "dneff_solved": _sigs(solved), "dneff_linear_interp": _sigs(lin),
                             "max_rel_error": _sig(np.max(np.abs(lin - solved) / np.abs(solved)), 4),
                             "max_abs_error_rel_to_dneff_1v6": _sig(np.max(np.abs(lin - solved))
                                                                    / abs(_at(v, dc["dneff"], 1.6)), 4),
                             "note": "linear interpolation of the 0.05 V table at mid-points; the relative error "
                                     "is largest just above 0 V where dn_eff itself is small"}
        log(f"  bias-grid interpolation error {conv['bias_grid']['max_rel_error']}")
        # Re Z of a series R-C does not depend on frequency - compare 50 GHz (run) with 20 GHz (run2, plus 1 MHz)
        run = _devsim_and_overlap(xs, d, np.array([0.0, 1.0]), wf, study, f_hi_hz=5e10)
        run2 = _devsim_and_overlap(xs, d, np.array([0.0, 1.0]), wf, study, f_hi_hz=2e10, two_freq=True)
        conv["ac_frequency"] = {"r_1v_20ghz": _at(run2["v_ac"], run2["r_ac"], 1.0),
                                "r_1v_50ghz": _at(run["v_ac"], run["r_ac"], 1.0),
                                "rel": _sig(_at(run["v_ac"], run["r_ac"], 1.0) / _at(run2["v_ac"], run2["r_ac"], 1.0)
                                            - 1, 4),
                                "c_20ghz_over_c_1mhz_1v": _sig(_at(run2["v_ac"], run2["c_ac"], 1.0)
                                                               / _at(run2["v_ac"], run2["c_lo"], 1.0), 5),
                                "note": "series R-C: Re Z must not depend on frequency"}

    # 6.
    # cross-checks
    checks = {}
    if do_crosschecks:
        v_direct = np.array([-0.5, 1.0, 2.0, 4.0]) if not quick else np.array([1.0, 4.0])
        log(f"[{xs_name}] direct re-solve check at {v_direct.tolist()} V")
        keep_rows = [int(np.argmin(np.abs(v - x))) for x in [0.0] + v_direct.tolist()]
        # only the 0 V row and the check biases go to the child process
        sweep_reduced = {"x_um": sweep["x_um"], "y_um": sweep["y_um"], "v": sweep["v"][keep_rows],
                         "n": sweep["n"][keep_rows], "p": sweep["p"][keep_rows], "vol_um2": sweep["vol_um2"]}
        dn_dir, a_dir, nel, n_base = _isolated(direct_resolve_dneff, xs, d, sweep_reduced, v_direct, mode_res,
                                               xs.r_ref_um, res_floor_um=res_floor)
        dn_pert = np.interp(v_direct, v, dc["dneff"])
        a_pert = np.interp(v_direct, v, dc["alpha"])
        checks["perturbation_vs_direct_resolve"] = {
            "v": _sigs(v_direct), "dneff_perturbative": _sigs(dn_pert), "dneff_direct": _sigs(dn_dir),
            "rel_diff": _sigs((dn_pert - dn_dir) / dn_dir, 4), "alpha_perturbative": _sigs(a_pert),
            "alpha_direct": _sigs(a_dir), "alpha_rel_diff": _sigs((a_pert - a_dir) / a_dir, 4), "mode_elements": nel,
            "note": "direct: femwell re-solve with the element-averaged complex permittivity (7-level barycentric "
                    "sub-sampling of the DEVSIM fields); a different discretization of the carriers and no "
                    "first-order truncation"}
        log(f"  rel diff dneff {checks['perturbation_vs_direct_resolve']['rel_diff']}, alpha "
            f"{checks['perturbation_vs_direct_resolve']['alpha_rel_diff']}")
        if not quick and not light:
            log(f"[{xs_name}] tidy3d cross-check (straight guide)")
            try:
                tidy = _isolated(tidy3d_check, xs, d)
                tidy["femwell_straight"] = {"n_eff": straight["n_eff"], "dneff_dnsi": straight["index_weight"]["si"]}
                tidy["delta_n_eff"] = _sig(tidy["n_eff_conv"]["extrapolated"] - straight["n_eff"], 4)
                tidy["delta_dneff_dnsi"] = _sig(tidy["dneff_dnsi_conv"]["extrapolated"]
                                                - straight["index_weight"]["si"], 4)
                modes_cc = None
                if r_ref_info.get("source", "").startswith("modes_"):
                    with contextlib.suppress(Exception):
                        modes_cc = json.loads((OUT_DIR / r_ref_info["source"]).read_text()).get("crosscheck")
                tidy["reassessment"] = tidy3d_reassessment(tidy, tidy["femwell_straight"], modes_cc)
                checks["tidy3d_vs_femwell"] = tidy
                log(f"  tidy3d n_eff {tidy['n_eff_conv']['extrapolated']} (dneff/dnSi "
                    f"{tidy['dneff_dnsi_conv']['extrapolated']}) vs femwell {straight['n_eff']:.6f} "
                    f"({straight['index_weight']['si']:.5f})")
            except Exception as exc:     # tidy3d is a cross-check only
                checks["tidy3d_vs_femwell"] = {"error": repr(exc)}
                log(f"  tidy3d failed: {exc!r}")
    checks["weight_integral"] = {"over_devsim_si_nodes": dc["w_si_integral"],
                                 "femwell_si": bent["index_weight"]["si"],
                                 "fd_resolve_dn_1e-4": bent["dneff_dnsi_fd"],
                                 "rel_diff_weight_vs_fd": _sig((bent["index_weight"]["si"] - bent["dneff_dnsi_fd"])
                                                               / bent["dneff_dnsi_fd"], 4),
                                 "rel_diff_nodes_vs_femwell": _sig(dc["w_si_integral"] / bent["index_weight"]["si"]
                                                                   - 1, 4)}
    checks["index_weight_identity"] = {"sum_ng_i_w_i": bent["identity_sum_ng_i_w_i"], "n_g": n_g,
                                       "rel_residual": _sig(bent["identity_rel_residual"], 4)}
    # C from AC against C from dQ/dV - electrons against holes (charge balance) - AC runs against the DC run
    mid_bias = (v > 0.1) & (v < 3.9)
    c_dq_at_ac = np.interp(ac_run["v_ac"], v, c_dq)
    rel_c = (ac_run["c_ac"] - c_dq_at_ac) / ac_run["c_ac"]
    rev_ac = (ac_run["v_ac"] >= 0.0)
    checks["capacitance_ac_vs_dqdv"] = {
        "v": _sigs(ac_run["v_ac"]), "c_ac_f_per_m": _sigs(ac_run["c_ac"]), "c_dqdv_f_per_m": _sigs(c_dq_at_ac),
        "rel_diff": _sigs(rel_c, 4), "max_rel_diff_reverse": _sig(np.max(np.abs(rel_c[rev_ac])), 4),
        "electron_hole_balance_max_rel": _sig(np.max(np.abs(c_dq - c_dq_h)[mid_bias] / c_dq[mid_bias]), 4),
        "dneff_ac_run_vs_dc_run_max_rel": _sig(np.max(np.abs(ac_run["dneff"] - np.interp(ac_run["v"], v, dc["dneff"]))[
            np.abs(ac_run["v"]) > 0.1] / np.abs(ac_run["dneff"][np.abs(ac_run["v"]) > 0.1])), 4),
        "note": "C(V) of the artefact is the low-frequency dQ/dV of the 0.05 V DC sweep; AC (20 GHz) at the "
                "listed biases; R(V) is the AC Re Z interpolated (PCHIP) plus the contact term"}
    is_rev = v >= 0.0
    stride = max(1, int(is_rev.sum()) // 9)          # store about 9 of the reverse biases
    rel_ab = (dep["w_nm"] - abrupt["w_nm"]) / abrupt["w_nm"]
    rel_db = (dep["w_nm"] - abrupt_debye["w_nm"]) / abrupt_debye["w_nm"]
    checks["depletion_width_devsim_vs_abrupt"] = {
        "cut_nm": dep["cut_nm"], "cut_axis_fixed": dep["cut"], "v": _sigs(v[is_rev][::stride]),
        "w_devsim_nm": _sigs(dep["w_nm"][is_rev][::stride], 5),
        "w_abrupt_nm": _sigs(abrupt["w_nm"][is_rev][::stride], 5),
        "w_abrupt_debye_nm": _sigs(abrupt_debye["w_nm"][is_rev][::stride], 5),
        "rel_diff_vs_abrupt": _sigs(rel_ab[is_rev][::stride], 4),
        "mean_rel_diff_vs_abrupt": _sig(np.nanmean(rel_ab[is_rev]), 4),
        "range_rel_diff_vs_abrupt": [_sig(np.nanmin(rel_ab[is_rev]), 4), _sig(np.nanmax(rel_ab[is_rev]), 4)],
        "mean_rel_diff_vs_debye": _sig(np.nanmean(rel_db[is_rev]), 4),
        "note": "05 C7c reported 5-8 % (DEVSIM below the abrupt formula) with mixed permittivities; here both use "
                "11.7 eps0; the edges are the half-doping points of the simulated carriers on a mid-film cut"}
    checks["analytic_vs_devsim"] = {
        "dneff_rel_diff_at": {f"{vv:g}V": _sig((_at(v, abrupt_model["dneff"], vv) - _at(v, dc["dneff"], vv))
                                               / _at(v, dc["dneff"], vv), 4) for vv in (0.5, 1.0, 1.6, 2.0, 4.0)},
        "c_rel_diff_at": {f"{vv:g}V": _sig((_at(v, abrupt["c_f_per_m"], vv) - _at(v, c_grid, vv))
                                           / _at(v, c_grid, vv), 4) for vv in (0.0, 1.0, 2.0, 4.0)},
        "alpha_rel_diff_0v": _sig((abrupt_model["alpha_fca_per_m"][i0] - dc["alpha"][i0]) / dc["alpha"][i0], 4),
        "r_series_analytic_vs_devsim_1v": _sig((_at(v, r_an, 1.0) - _at(v, r_total, 1.0)) / _at(v, r_total, 1.0),
                                               4),
        "note": "analytic = abrupt box depletion through the 2-D femwell weight; its C has no fringe field; its r_s "
                "is the 1-D series sum of sheet resistances (no current spreading)"}
    if r_ref_info.get("source", "").startswith("modes_"):
        try:
            modes_art = json.loads((OUT_DIR / r_ref_info["source"]).read_text())
            checks["modes_artefact_consistency"] = {
                "modes_n_eff": modes_art.get("n_eff"), "junction_n_eff_bent": bent["n_eff"],
                "modes_n_g": modes_art.get("n_g"), "junction_n_g_bent": n_g,
                "modes_index_weight_si": (modes_art.get("index_weights") or {}).get("si"),
                "junction_index_weight_si": bent["index_weight"]["si"],
                "rel_diff_n_g": _sig(n_g / modes_art["n_g"] - 1, 4) if modes_art.get("n_g") else None,
                "rel_diff_index_weight_si": _sig(bent["index_weight"]["si"] / modes_art["index_weights"]["si"] - 1, 4)
                if modes_art.get("index_weights") else None,
                "note": "modes uses the exact anisotropic bend transform and its own mesh; this file the isotropic "
                        "conformal map (femwell). Same geometry, materials, r_ref."}
        except Exception as exc:
            checks["modes_artefact_consistency"] = {"error": repr(exc)}
    checks["bend_effect"] = {"dneff_1v6_straight": _at(v, dneff_straight, 1.6),
                             "dneff_1v6_bent": _at(v, dc["dneff"], 1.6),
                             "rel": _sig(_at(v, dc["dneff"], 1.6) / _at(v, dneff_straight, 1.6) - 1, 4),
                             "alpha_0v_rel": _sig(dc["alpha"][i0] / alpha_straight[i0] - 1, 4)}

    # 7.
    # sensitivities - the Jacobian, the alternative plasma-dispersion model and the temperature run
    log(f"[{xs_name}] Jacobian")
    jac = jacobian(xs, d, wf, n_g, quick=quick, scale=study,
                   mode_res_um=0.06 if quick else 0.016, log=log, light=light)
    # the alternative plasma-dispersion model (Soref & Bennett 1987) on the same carriers
    dneff_soref, alpha_soref = overlap(sweep, wf.weight_at(sweep["x_um"], sweep["y_um"]), model="soref1987")
    plasma_alt = {"soref1987": {"dneff_1v6": _at(v, dneff_soref, 1.6),
                                "ratio_1v6": _sig(_at(v, dneff_soref, 1.6) / summary["dneff_1v6"], 4),
                                "alpha_0v_per_m": _at(v, alpha_soref, 0.0),
                                "ratio_alpha_0v": _sig(alpha_soref[i0] / dc["alpha"][i0], 4)}}
    temp = None
    if not quick and not light:
        log(f"[{xs_name}] temperature sensitivity (DEVSIM at 340 K vs T_REF_K = 298.15 K)")
        # DEVSIM at 340 K against T_REF_K on the study mesh - the optical mode stays at T_REF_K
        t_hot = 340.0                       # K
        dT = t_hot - T_REF_K
        run_hot = _devsim_and_overlap(xs, d, v_conv, wf, study, t_k=t_hot, keep=True)
        run_cold = _devsim_and_overlap(xs, d, v_conv, wf, study, t_k=T_REF_K, keep=True)
        # absolute change of the 0 V state (same mesh) - what the runtime's "V + dV_bi/dT dT" lookup must reproduce
        w_vol = wf.weight_at(run_cold["dv"]["x_um"], run_cold["dv"]["y_um"]) * run_cold["dv"]["vol_um2"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", materials.MaterialRangeWarning)
            i0_cold = int(np.argmin(np.abs(v_conv)))
            dn_cold, _ = materials.physics_carrier_index_and_loss(run_cold["dv"]["n"][i0_cold], run_cold["dv"]["p"][i0_cold],
                                                     warn=False)
            dn_hot, _ = materials.physics_carrier_index_and_loss(run_hot["dv"]["n"][i0_cold], run_hot["dv"]["p"][i0_cold],
                                                    warn=False)
        t_factor = (float(materials.physics_carrier_temperature_factor(t_hot, "dn"))
                    / float(materials.physics_carrier_temperature_factor(T_REF_K, "dn")))
        abs0_carriers = float((np.asarray(dn_hot) - np.asarray(dn_cold)) @ w_vol)
        abs0_total = float((np.asarray(dn_hot) * t_factor - np.asarray(dn_cold)) @ w_vol)
        dvbi = float(materials.physics_builtin_voltage_slope(d.na_cm3, d.nd_cm3, T_REF_K)) * dT
        shift_model = np.interp(v_conv + dvbi, v, dc["dneff"]) - 0.0      # runtime - table(V + dV_bi/dT dT)
        actual = run_hot["dneff"] + abs0_carriers                           # hot, relative to the cold 0 V state
        temp = {"t_k": [T_REF_K, t_hot], "v": _sigs(v_conv),
                "d_dneff_dt_per_k": _sigs((run_hot["dneff"] - run_cold["dneff"]) / dT),
                "dln_dneff_dt_per_k_1v6": _sig((_at(v_conv, run_hot["dneff"], 1.6)
                                                / _at(v_conv, run_cold["dneff"], 1.6) - 1) / dT),
                "dln_alpha_dt_per_k_0v": _sig((_at(v_conv, run_hot["alpha"], 0.0)
                                               / _at(v_conv, run_cold["alpha"], 0.0) - 1) / dT),
                "dln_c_dt_per_k_1v": _sig((_at(run_hot["v_ac"], run_hot["c_ac"], 1.0)
                                           / _at(run_cold["v_ac"], run_cold["c_ac"], 1.0) - 1) / dT),
                "dln_r_dt_per_k_1v": _sig((_at(run_hot["v_ac"], run_hot["r_ac"], 1.0)
                                           / _at(run_cold["v_ac"], run_cold["r_ac"], 1.0) - 1) / dT),
                "dneff_0v_hot_minus_cold_carriers": _sig(abs0_carriers),
                "dneff_0v_hot_minus_cold_with_plasma_t_factor": _sig(abs0_total),
                "dvbi_dt_v_per_k": _sig(dvbi / dT),
                "voltage_shift_model": {"v": _sigs(v_conv), "table_at_v_plus_dvbi": _sigs(shift_model),
                                        "devsim_hot": _sigs(actual),
                                        "max_abs_err": _sig(np.max(np.abs(shift_model - actual))),
                                        "note": "runtime temperature axis (plant_electrical handoff): look up the "
                                                f"T_REF_K ({T_REF_K} K) table at V + dV_bi/dT (T - T_ref); compared "
                                                "here with the DEVSIM solution at 340 K referenced to the cold 0 V "
                                                "state (carriers only)"},
                "note": "n_i(T), V_t(T), Arora mu(T) in DEVSIM; plasma per-carrier factors from "
                        "mrm.materials.physics_carrier_temperature_factor (assumed); optical mode held at "
                        f"T_REF_K ({T_REF_K} K)"}

    # 8.
    # the reports, then the artefact and the sidecar
    reports = build_reports(xs, d, v, dc["dneff"], dc["alpha"], c_grid, r_total, q_loss, bent, jac)
    art = {
        "schema": SCHEMA,
        "xsec": dict(xs.as_dict(), provenance=GEOMETRY_PROVENANCE,
                     ranges=GEOMETRY_RANGES_BY_XSEC.get(xs.name, GEOMETRY_RANGES_NM), unranged=GEOMETRY_UNRANGED),
        "lambda0_nm": LAMBDA0_M * 1e9, "t_ref_k": T_REF_K, "fill_fraction": 1.0, "full_circumference": True,
        "method": "devsim", "plasma_model": "nsm2011",
        "doping": dict(d.as_dict(), ranges=doping_ranges(xs, d), unranged=list(DOPING_UNRANGED),
                       provenance=DOPING_PROVENANCE,
                       v_bi_v=float(materials.physics_junction_builtin_voltage(d.na_cm3, d.nd_cm3, T_REF_K)), selection=selection,
                       junction_length_nm=junction_length_nm(xs, d)),
        "v_reverse_v": _sigs(v),
        "dneff": _sigs(dc["dneff"], 8),
        "alpha_fca_per_m": _sigs(dc["alpha"], 8),
        "capacitance_f_per_m": _sigs(c_grid, 8),
        "r_series_ohm_m": _sigs(r_total, 8),
        "units": {"v_reverse_v": "V (reverse positive)", "dneff": "1 (relative to 0 V, bent mode at r_ref)",
                  "alpha_fca_per_m": "1/m intensity, absolute", "capacitance_f_per_m": "F/m of junction length",
                  "r_series_ohm_m": "ohm*m (R_s = r/(fill*L))"},
        "aux": {
            "dneff_straight": _sigs(dneff_straight, 7), "alpha_fca_straight_per_m": _sigs(alpha_straight, 7),
            "ac_v": _sigs(ac_run["v_ac"]), "capacitance_ac_20ghz_f_per_m": _sigs(ac_run["c_ac"], 7),
            "r_series_devsim_ac_ohm_m": _sigs(ac_run["r_ac"], 7), "r_series_devsim_ohm_m": _sigs(r_dev, 7),
            "r_series_contact_ohm_m": _sig(r_contact), "r_series_analytic_ohm_m": _sigs(r_an, 7),
            "r_series_analytic_parts": {k: {kk: _sig(vv) for kk, vv in p.items()} for k, p in r_parts.items()},
            "electrons_per_m": _sigs(ne, 10), "holes_per_m": _sigs(nh, 10),
            "depletion_width_nm": _sigs(dep["w_nm"], 6), "loss_ratio_q": _sigs(q_loss, 5),
            "analytic_dneff": _sigs(abrupt_model["dneff"], 7),
            "analytic_alpha_fca_per_m": _sigs(abrupt_model["alpha_fca_per_m"], 7),
            "analytic_capacitance_f_per_m": _sigs(abrupt["c_f_per_m"], 7),
            "dneff_soref1987": _sigs(dneff_soref, 7), "alpha_fca_soref1987_per_m": _sigs(alpha_soref, 7),
        },
        "overlap": {"r_ref_um": xs.r_ref_um, "r_ref_source": r_ref_info, "n_eff_bent": bent["n_eff"],
                    "n_eff_straight": straight["n_eff"],
                    "n_g_bent": n_g, "n_g_straight": straight["n_g"],
                    "dneff_dnsi_bent": bent["index_weight"]["si"],
                    "dneff_dnsi_straight": straight["index_weight"]["si"],
                    "index_weights_bent": bent["index_weight"], "power_fraction_si_bent": bent["power_fraction_si"],
                    "dneff_dt_per_k_bent": bent["dneff_dt_per_k"],
                    "weight": "index weight c eps0 n (1+x/R)^2 |E|^2 / P (03 verification log: not the power "
                              "fraction); x > 0 is the outer side (n side)",
                    "mode_solver": "femwell order 2, conformal bend, core res %.4g um" % mode_res},
        "depletion_check": checks["depletion_width_devsim_vs_abrupt"],
        "reports": reports,
        "jacobian": jac,
        "plasma_model_alternative": plasma_alt,
        "temperature_sensitivity": temp,
        "summary": {k: _sig(vv, 6) for k, vv in summary.items()},
    }
    side = {
        "schema": SCHEMA, "artefact": artefact_name(xs_name, d.topology) + ".json", "created_utc": _now_utc(),
        "command": "python -m mrm.extraction.junction --xsec %s --topology %s%s%s" % (
            xs_name, d.topology, " --quick" if quick else "",
            "" if quick else " --scale %g --ladder %s --study-scale %g --direct-mode-res-floor %g" % (
                scale, " ".join("%g" % x for x in cfg["ladder"]), study, res_floor)),
        "study_level": "quick" if quick else ("light" if light else "full"),
        "inputs": {
            "geometry": {**xs.as_dict(), "provenance": "assumed"},
            "doping": {**d.as_dict(), "provenance": "assumed"},
            "materials": {**materials.packing_material_sources(), "provenance": "literature"},
            "plasma_model": "nsm2011 (Nedeljkovic, Soref, Mashanovich 2011, 1.3 um row)",
            "permittivity": {"si": EPS_SI_R, "sio2": EPS_SIO2_R},
            "lambda0_nm": LAMBDA0_M * 1e9, "t_k": T_REF_K,
        },
        "tool_versions": _tool_versions(),
        "mesh": {"devsim": sweep["mesh"], "devsim_nodes_si": sweep["nodes_si"],
                 "femwell": {"core_res_um": mode_res, "elements": bent["elements"], "order": 2,
                             "domain_um": [5.0, 2.2], "weight_grid_step_um": bent["weight_grid"]["step_um"]},
                 "bias_grid_v": [V_MIN, V_MAX, V_STEP_QUICK if quick else V_STEP_FULL],
                 "settings": {"devsim_scale": scale, "devsim_ladder": list(cfg["ladder"]), "study_scale": study,
                              "direct_mode_res_floor_um": res_floor, "ac_jobs": 4 if not quick else 2,
                              "jacobian_mode_res_um": 0.06 if quick else 0.016}},
        "convergence": conv,
        "validation": checks,
        "uncertainty": uncertainty_budget(conv, checks, jac, plasma_alt, summary),
        "seconds": round(time.time() - t_start, 1),
        "quick": bool(quick),
    }
    return art, side


# build CAL-5 fill, EO bandwidth, and loss-budget reports from extracted arrays.
# `v` is reverse bias in V.
# `dneff` is dimensionless and `alpha` is absolute intensity loss in 1/m.
# `c` (F/m) and `r_s` (ohm*m) are per junction length.
# each array uses the same bias grid.
# cal5 gives the fill that reproduces CAL-5 for each ng_hypotheses group index.
# it also reports nominal-fill tuning efficiency (pm/V).
# report additional self-heating relief for measurement powers of 0 and 4 dBm.
# do not remove that relief - the G25 measurement power is unpublished.
# `eo_bandwidth` - the 3-dB EO bandwidth at -1 and -2 V (single RC pole times the exact optical response), against CAL-10 and the held-out VAL-3, over the ring length, source resistance, Q_L and detuning cases.
# `loss_budget` - the absolute alpha_FCA against the intrinsic loss that Q_i implies, and the bounds on the heat
# fraction eta = (f alpha_FCA + alpha_other_abs) / alpha_i that follow.
def build_reports(xs, d, v, dneff, alpha, c, r_s, q_loss, mode_props, jac):
    n_g = mode_props["n_g"]
    # 1.
    # CAL-5 - the fill fraction for each group-index hypothesis
    hypotheses = ng_hypotheses(n_g, mode_props["n_eff"], mode_props["dneff_dt_per_k"])
    cal5 = {"target": {"v": list(CAL5_V), "shift_pm": list(CAL5_SHIFT_PM), "avg_pm_per_v": CAL5_AVG_PM_PER_V},
            "lambda_nm": LAMBDA0_M * 1e9, "hypotheses": {}}
    for k, h in hypotheses.items():
        cal5_fit = fill_for_cal5(v, dneff, h["n_g"])
        row = {"n_g": _sig(h["n_g"], 5), "basis": h["basis"], "fill_endpoint": _sig(cal5_fit["fill_endpoint"], 4),
               "fill_lsq": _sig(cal5_fit["fill_lsq"], 4), "lsq_rms_pm": _sig(cal5_fit["lsq_rms_pm"], 3),
               "feasible_fill_le_1": bool(cal5_fit["fill_endpoint"] <= 1.0)}
        if "n_g_range" in h:
            row["fill_endpoint_range"] = [_sig(fill_for_cal5(v, dneff, g)["fill_endpoint"], 4) for g in h["n_g_range"]]
        cal5["hypotheses"][k] = row
    f_nom = cal5["hypotheses"]["H_solver"]["fill_endpoint"]
    cal5["nominal_fill"] = f_nom
    cal5["nominal_fill_note"] = ("H_solver row; fill scales as n_g. Without the self-heating relief correction (the "
                                 "G25 measurement power is not published); see selfheat_relief.")
    # evaluate the local shift slope at selected biases, including 0 V
    eff = np.gradient(dneff, v) * LAMBDA0_M / n_g * 1e12 * min(f_nom, 1.0)
    cal5["efficiency_pm_per_v_at_nominal_fill"] = {f"{vv:g}V": _sig(np.interp(vv, v, eff), 4)
                                                  for vv in (0.0, 0.8, 1.0, 1.6, 2.0, 3.75)}
    # bracket first-order self-heating relief with two assumed heat fractions at 0 V - FCA only and eta0 = 0.85.
    # see docs/research/07_design_critique.md, 'Heat-producing fraction'.
    # Fill and relief depend on each other, so use 30 fixed-point passes.
    a_i0 = 2 * math.pi * n_g / (LAMBDA0_M * np.mean(Q_I_RANGE))
    sel = v >= 0
    relief = {}
    for eta_case in ("fca_only", "eta0_0.85"):
        for p_dbm in (0.0, 4.0):
            p_mw = 10 ** (p_dbm / 10)
            fill = min(f_nom, 1.0)
            for _ in range(30):
                fca0 = fill * float(alpha[sel][0]) / a_i0
                eta_other = 0.0 if eta_case == "fca_only" else max(0.85 - fca0, 0.0)
                rel = selfheat_relief_pm(alpha[sel], fill, a_i0, p_mw, eta_other=eta_other)
                rel_cal = np.interp(CAL5_V, v[sel], rel)
                cal5_fit = fill_for_cal5(v, dneff, n_g, relief_pm=rel_cal)
                fill = cal5_fit["fill_endpoint"]
            relief[f"{eta_case}_{p_dbm:+.0f}dBm"] = {"relief_pm_at_cal5_v": _sigs(rel_cal, 3),
                                                     "fill_endpoint": _sig(fill, 4),
                                                     "fill_lsq": _sig(cal5_fit["fill_lsq"], 4)}
    cal5["selfheat_relief"] = {"assumptions": "K_SH 405 pm/mW absorbed (03 table, range 160-1400), critical "
                                              "coupling at 0 V, Q_i 7700 at 0 V, read-out at the transmission dip; "
                                              "eta0 either the FCA share only or 0.85 (the loss-budget nominal)",
                               **relief}
    # 2.
    # EO bandwidth
    # two ring lengths - the one the design FSR implies, and 2 pi x 7.5 um
    L_fsr = C0 / (n_g * FSR_DESIGN_HZ)          # = 2 pi r_ref when r_ref is the self-consistent design radius
    L_r = 2 * math.pi * P_RING_R_UM * 1e-6
    eo_bw = {"method": "single-pole RC (R_s + R_src) C_j x exact TCMT optical response (03 section 5.6, "
                       "Sacher & Poon 2008 pole pair), critical coupling, q from this LUT",
             "targets": {"CAL-10": [CAL10_GHZ, CAL10_SIGMA_GHZ], "VAL-3 (held out)": [VAL3_GHZ, VAL3_TOL_GHZ]},
             "cases": []}
    for vb in (1.0, 2.0):
        c_per_m = float(np.interp(vb, v, c))
        r_per_m = float(np.interp(vb, v, r_s))
        q_v = float(np.interp(vb, v, q_loss))
        for (lname, L) in (("L_from_FSR_1.8THz", L_fsr), ("L_2piR_7.5um", L_r)):
            fill = min(f_nom, 1.0)
            cj = fill * L * c_per_m
            rs = r_per_m / (fill * L)
            for r_src in (0.0, 50.0):
                tau = (rs + r_src) * cj
                for ql in Q_L_RANGE:
                    for x in (1 / math.sqrt(3), 0.813):
                        for side_sign in (+1, -1):
                            f = eo_bandwidth_ghz(tau, q_loaded=ql, x_detune=side_sign * x, q_loss=q_v)
                            eo_bw["cases"].append({"v_rev": vb, "length": lname, "L_um": _sig(L * 1e6, 4),
                                                   "fill": _sig(fill, 4), "C_j_fF": _sig(cj * 1e15, 4),
                                                   "R_s_ohm": _sig(rs, 4), "R_src_ohm": r_src, "f_rc_ghz":
                                                   _sig(1 / (2 * math.pi * tau) / 1e9, 4), "Q_L": ql,
                                                   "x_detune": _sig(side_sign * x, 4), "q_loss": _sig(q_v, 3),
                                                   "f3db_ghz": _sig(f, 4)})
    nominal = [c_ for c_ in eo_bw["cases"] if c_["length"] == "L_from_FSR_1.8THz" and c_["R_src_ohm"] == 50.0
               and abs(abs(c_["x_detune"]) - 0.5774) < 1e-3 and c_["x_detune"] > 0]
    eo_bw["nominal"] = {f"{c_['v_rev']:g}V_QL{c_['Q_L']:.0f}": c_["f3db_ghz"] for c_ in nominal}
    rows1 = [c_["f3db_ghz"] for c_ in eo_bw["cases"] if c_["v_rev"] == 1.0 and c_["f3db_ghz"] is not None]
    rows2 = [c_["f3db_ghz"] for c_ in eo_bw["cases"] if c_["v_rev"] == 2.0 and c_["f3db_ghz"] is not None]
    eo_bw["range_1v_ghz"] = [_sig(min(rows1), 4), _sig(max(rows1), 4)]
    eo_bw["range_2v_ghz"] = [_sig(min(rows2), 4), _sig(max(rows2), 4)]
    tau1 = float(np.interp(1.0, v, r_s)) * float(np.interp(1.0, v, c))
    tau2 = float(np.interp(2.0, v, r_s)) * float(np.interp(2.0, v, c))
    eo_bw["junction_rc_only"] = {"f_rc_1v_ghz": _sig(1 / (2 * math.pi * tau1) / 1e9, 4),
                                 "f_rc_2v_ghz": _sig(1 / (2 * math.pi * tau2) / 1e9, 4),
                                 "ratio_2v_over_1v": _sig(tau1 / tau2, 4),
                                 "note": "r_s' c' is independent of fill and length (ideal driver, no pads)"}
    eo_bw["measured_ratio_2v_over_1v"] = {"same_device": _sig(35.4 / 31.8, 4), "caption": _sig(34.1 / 31.8, 4),
                                          "source": "LM-P Fig. 1(f) legend 31.8 / 35.4 GHz "
                                                    "(03 verification log #16)"}
    # (not computed here - the source resistance and pad capacitance that would give CAL-10)
    # 3.
    # loss budget
    # alpha_i = 2 pi n_g / (lambda Q_i), 1/m - dB/cm = (10 / ln 10) alpha / 100
    budget = {"q_i_range": list(Q_I_RANGE), "n_g": _sig(n_g, 5),
              "alpha_i_per_m": [_sig(2 * math.pi * n_g / (LAMBDA0_M * qi), 5) for qi in Q_I_RANGE],
              "alpha_i_db_per_cm": [_sig(10 / math.log(10) * 2 * math.pi * n_g / (LAMBDA0_M * qi) / 100, 4)
                                    for qi in Q_I_RANGE],
              "rows": []}
    fill = min(f_nom, 1.0)
    for vb in (-0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 3.75, 4.0):
        a = float(np.interp(vb, v, alpha))
        row = {"v_rev": vb, "alpha_fca_full_per_m": _sig(a, 5),
               "alpha_fca_full_db_per_cm": _sig(a * 10 / math.log(10) / 100, 4),
               "alpha_fca_ring_per_m": _sig(fill * a, 5),
               "q_fca_only": _sig(2 * math.pi * n_g / (LAMBDA0_M * fill * a), 5)}
        for qi in Q_I_RANGE:
            ai = 2 * math.pi * n_g / (LAMBDA0_M * qi)
            row[f"eta_fca_Qi{qi:.0f}"] = _sig(fill * a / ai, 4)
        budget["rows"].append(row)
    a_scat = 0.73 * math.log(10) / 10 * 100   # 0.73 dB/cm GF rib loss (printed), as /m
    budget["eta_bounds_at_0v"] = {}
    for qi in Q_I_RANGE:
        ai = 2 * math.pi * n_g / (LAMBDA0_M * qi)
        a0 = fill * float(np.interp(0.0, v, alpha))
        budget["eta_bounds_at_0v"][f"Qi{qi:.0f}"] = {
            "eta_min_fca_only": _sig(a0 / ai, 4),
            "eta_max_all_other_heats": _sig(1 - a_scat / ai, 4),
            "unexplained_loss_db_per_cm": _sig((ai - a0 - a_scat) * 10 / math.log(10) / 100, 4)}
    budget["note"] = ("eta = (f alpha_FCA + alpha_other_abs)/alpha_i. alpha_scatter taken as the printed GF rib loss "
                      "0.73 dB/cm (it includes everything passive); alpha_rad from the modes artefact (not included). "
                      "eta_min assumes the unexplained remainder does not heat; eta_max that it all heats.")
    budget["deta_dv_per_v_at_1v"] = {f"Qi{qi:.0f}": _sig(fill * float(np.interp(1.0, v, np.gradient(alpha, v)))
                                                        / (2 * math.pi * n_g / (LAMBDA0_M * qi)), 4)
                                     for qi in Q_I_RANGE}
    return {"cal5": cal5, "eo_bandwidth": eo_bw, "loss_budget": budget}


# 1-sigma relative uncertainty of the headline numbers, by source - numerics (mesh), model, and assumptions.
# the numerical part is the Richardson error estimate of each mesh ladder - the model part is the difference of the alternative plasma model, plus a list of what is not modelled - the assumptions are in the Jacobian.
def uncertainty_budget(conv, checks, jac, plasma_alt, summary):
    def rel(entry):
        try:
            return abs(float(entry.get("rel_error_estimate") or (entry["error_estimate"] / entry["extrapolated"])))
        except Exception:
            return None
    out = {"numerical": {}, "model": {}, "assumption_jacobian": "see artefact.jacobian (per unit of each input)"}
    devsim_conv = conv.get("devsim_mesh", {})
    mode_conv = conv.get("mode_mesh", {})
    for k in ("dneff_1v6", "alpha_fca_0v_per_m", "c_1v_f_per_m", "r_series_1v_ohm_m"):
        a = rel(devsim_conv.get(k, {})) if k in devsim_conv else None
        b = rel(mode_conv.get(k, {})) if k in mode_conv else None
        out["numerical"][k] = {"devsim_mesh_rel": _sig(a, 3), "mode_mesh_rel": _sig(b, 3)}
    out["model"]["plasma_dispersion_soref_vs_nsm_dneff"] = _sig(plasma_alt["soref1987"]["ratio_1v6"] - 1, 3)
    out["model"]["plasma_dispersion_soref_vs_nsm_alpha"] = _sig(plasma_alt["soref1987"]["ratio_alpha_0v"] - 1, 3)
    out["model"]["not_modelled"] = ["incomplete ionization (B ~1e18: 5-15 % fewer holes at 300 K)",
                                    "band-gap narrowing (V_bi lower by a few tens of mV)",
                                    "vertical implant profiles (box profiles assumed)",
                                    "sidewall angle and roughness", "pads, vias and C_pad"]
    return out


# Versions of Python and of the solver packages (None if a package does not import).
def _tool_versions():
    vers = {"python": platform.python_version(), "numpy": np.__version__}
    for mod in ("scipy", "devsim", "femwell", "skfem", "gmsh", "shapely", "tidy3d"):
        try:
            with _quiet(True), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mm = __import__(mod)
            vers[mod] = getattr(mm, "__version__", "?")
        except Exception:
            vers[mod] = None
    return vers


# write the artefact JSON and its sidecar (with the sha256 of the data file).
# returns both paths.
def write_artefact(art, side, out_dir):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = side["artefact"]
    p = out_dir / name
    p.write_text(json.dumps(art, indent=1, sort_keys=False, default=_json_default) + "\n")
    side = dict(side, sha256=_sha256(p))
    side["data_file"] = p.name
    sp = out_dir / (p.stem + ".sidecar.json")
    sp.write_text(json.dumps(side, indent=1, default=_json_default) + "\n")
    return p, sp


# JSON encoder fallback - numpy arrays and scalars as plain values, anything else as its str().
def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return str(o)


# doping consistency sweep
# How the body doping fits CAL-5 (fill <= 1), the loss budget (f alpha_FCA <= alpha_i) and the junction RC.
# it sweeps symmetric N_A = N_D levels (cm^-3) plus two asymmetric pairs, with everything else nominal, on the study mesh.
# a level is `consistent` when CAL-5 needs fill <= 1 and f alpha_FCA(0 V) <= alpha_i at Q_i = 7000.
def doping_sweep(xs_name="rib160", topology=DEFAULT_TOPOLOGY, levels=(5e17, 1e18, 2e18, 3e18, 5e18), log=print,
                 scale=None, mode_res=0.016, asym=((1e18, 3e18), (3e18, 1e18)), r_ref_um=None):
    base = nominal_doping(xs_name, topology)
    scale = PROD[topology]["study"] if scale is None else scale
    xs = XSECS[xs_name]
    if r_ref_um is None:
        r_ref_um, _ = resolve_r_ref(xs, base, log=log)
    xs = dataclasses.replace(xs, r_ref_um=r_ref_um)
    mode_props = _isolated(mode_properties, xs, base, res_um=mode_res, radius_um=xs.r_ref_um, with_dn_check=False)
    wf = weight_field(mode_props, xs, base)
    v_list = np.array([0.0, 0.8, 1.0, 1.2, 1.6, 2.0, 3.75])
    alpha_i = [2 * math.pi * mode_props["n_g"] / (LAMBDA0_M * qi) for qi in Q_I_RANGE]
    rows = []
    pairs = [(N, N) for N in levels] + list(asym)
    for na, nd in pairs:
        d = dataclasses.replace(base, na_cm3=na, nd_cm3=nd)
        run = _devsim_and_overlap(xs, d, v_list, wf, scale)
        r_contact = contact_resistance_ohm_m(d, T_REF_K, xs)
        cal5 = fill_for_cal5(v_list, run["dneff"], mode_props["n_g"])
        f = cal5["fill_endpoint"]
        alpha0 = float(run["alpha"][0])
        r1 = float(np.interp(1.0, run["v_ac"], run["r_ac"])) + r_contact
        c1 = float(np.interp(1.0, run["v_ac"], run["c_ac"]))
        fill_eff = min(f, 1.0)
        row = {"na_cm3": na, "nd_cm3": nd, "fill_endpoint": _sig(f, 4), "lsq_rms_pm": _sig(cal5["lsq_rms_pm"], 3),
               "eff_avg_pm_per_v_fill1": _sig(float(shift_pm(np.interp(1.6, v_list, run["dneff"]),
                                                             mode_props["n_g"])) / 1.6, 4),
               "alpha_fca_0v_db_per_cm_full": _sig(alpha0 * 10 / math.log(10) / 100, 4),
               "alpha_fca_0v_db_per_cm_at_fill": _sig(fill_eff * alpha0 * 10 / math.log(10) / 100, 4),
               "eta_fca_at_fill_Qi7000_8400": [_sig(fill_eff * alpha0 / a, 4) for a in alpha_i],
               "c_1v_f_per_m": _sig(c1, 4), "r_series_1v_ohm_m": _sig(r1, 4),
               "f_rc_1v_ghz": _sig(1 / (2 * math.pi * r1 * c1) / 1e9, 4),
               "c_j_1v_ff_at_fill_L44um": _sig(fill_eff * 44e-6 * c1 * 1e15, 4)}
        row["consistent"] = bool(f <= 1.0 and fill_eff * alpha0 <= alpha_i[0])
        rows.append(row)
        log(f"  NA {na:.1e} ND {nd:.1e}: fill {f:.3f}, {row['eff_avg_pm_per_v_fill1']} pm/V at fill 1, alpha0 "
            f"{row['alpha_fca_0v_db_per_cm_full']} dB/cm, eta(fill) {row['eta_fca_at_fill_Qi7000_8400']}, "
            f"f_RC {row['f_rc_1v_ghz']} GHz")
    return {"xsec": xs_name, "topology": topology, "r_ref_um": xs.r_ref_um, "n_g": _sig(mode_props["n_g"], 5),
            "rows": rows,
            "alpha_i_per_m": [_sig(a, 5) for a in alpha_i],
            "note": "consistent = fill <= 1 (CAL-5 reachable with this junction) and f alpha_FCA(0 V) <= alpha_i "
                    "at Q_i = 7000; DEVSIM scale %.4g, mode res %.4g um" % (scale, mode_res)}


# post-processing (no solver)
# read this first - these functions re-read stored artefacts and add records to their sidecars without any solver run (python -m mrm.extraction.junction --postprocess).
# the data files and their sha256 stay unchanged.
EXPECTED_ARTEFACTS = tuple((x, t) for x in XSECS for t in TOPOLOGIES)     # every (cross-section, topology) pair

# What happened to the production runs (2026-10-09 - logs of the interrupted session, summarized in docs/handoff/extract_junction.md).
# they ran under a self-chosen --limit-gb 2.7 (the former 3 GB rule).
RUN_HISTORY = (
    {"time": "2026-10-09 11:04 EDT", "job": "rib160 lshape", "stage": "DEVSIM production DC sweep at scale 1.4142",
     "nodes": 29868, "nodes_si": 14862, "outcome": "killed by memguard: RSS 2.86 GB > 2.7 GB"},
    {"time": "2026-10-09 11:08 EDT", "job": "rib160 lateral",
     "stage": "direct re-solve on the 10 nm femwell mesh with the carrier fields",
     "outcome": "killed by memguard: RSS 2.71 GB > 2.7 GB",
     "completed_before_the_kill": "production DC sweep (scale 1.0, 10606 Si nodes), AC, DEVSIM ladder 2.0/1.4142/1.0, "
                                  "mode-mesh ladder 20/14.1/10 nm"},
    {"time": "2026-10-09 11:17 EDT", "job": "rib200 lshape",
     "stage": "DEVSIM ladder level 4.0 at N_A = N_D = 4.2e18 (the ladder was then 4.0/2.8284/2.0)",
     "outcome": "DEVSIM convergence failure at 0.4639 V reverse (not memory; peak 2.39 GB)"},
    {"time": "2026-10-09 11:24 EDT", "job": "rib200 lateral",
     "stage": "DEVSIM small-signal AC, two jobs of five biases, scale 1.0 (13346 Si nodes)",
     "outcome": "killed by memguard: RSS 2.73 GB > 2.7 GB"},
    {"time": "2026-10-09 11:29 EDT", "job": "rib160 lshape (re-run)",
     "stage": "complete: scale 2.0, ladder 2.8284/2.3784/2.0, study 2.8284, direct re-solve 14.1 nm, four AC jobs",
     "outcome": "junction_rib160.json written; peak RSS 2.00 GB; 2865 s"},
    {"time": "2026-10-09 11:30-12:28 EDT", "job": "rib160 lateral, rib200 lshape, rib200 lateral (re-runs)",
     "stage": "queued (two re-run scripts, 11:30 and 12:28)",
     "outcome": "never started before the session restart (empty logs)"},
)
# the command that produced the committed rib160 L-shape artefact (run script of 2026-10-09 11:29 EDT) - the code defaults of that run are the settings that mesh.settings records.
LEGACY_RIB160_COMMAND_AS_RUN = (".venv/bin/python tools/memguard.py --limit-gb 2.7 -- .venv/bin/python -u -m "
                                "mrm.extraction.junction --xsec rib160 --topology lshape --doping-sweep")


# Apparent convergence order of the last three levels - log(d12/d23) / log(mean refinement ratio).
# no bracket is applied.
# None when the two increments differ in sign or one is zero.
# a diagnostic of how far the levels are from the asymptotic range.
def _apparent_order(vals, hs):
    v1, v2, v3 = (float(x) for x in vals[-3:])
    h1, _, h3 = (float(x) for x in hs[-3:])
    d12, d23 = v1 - v2, v2 - v3
    if d12 == 0 or d23 == 0 or (d12 > 0) != (d23 > 0):
        return None
    return math.log(d12 / d23) / math.log(math.sqrt(h1 / h3))


# assess stored convergence entries without forcing an order or running a solver.
# each entry contains `values` and mesh sizes `h`, finest last.
# return observed and apparent orders, convergence patterns, and relative spreads.
# add `order_forced` to each affected input entry in place.
# for entries without that flag, infer a forced order when the stored order exists but no free order fits.
def free_order_rows(block):
    rows = {}
    for k, entry in block.items():
        if not (isinstance(entry, dict) and "values" in entry and "h" in entry) or len(entry["values"]) < 3:
            continue
        vals = np.asarray(entry["values"], float)
        free_fit = richardson(vals, entry["h"])
        apparent = _apparent_order(vals, entry["h"])
        d12, d23 = vals[-3] - vals[-2], vals[-2] - vals[-1]
        if d12 == 0 or d23 == 0 or (d12 > 0) != (d23 > 0):
            pattern = "non-monotone"
        elif abs(d23) >= abs(d12):
            pattern = "increments grow under refinement (no convergence visible at these levels)"
        elif free_fit["observed_order"] is None:
            # richardson() accepts only orders in [0.2, 8] - say on which side of that range the sequence falls
            if apparent > 8.0:
                pattern = "apparent order above 8 (the first increment dominates; not in the asymptotic range)"
            elif apparent < 0.2:
                pattern = "apparent order below 0.2 (the increments shrink too slowly; not in the asymptotic range)"
            else:
                pattern = "no order in [0.2, 8] fits the three levels (not in the asymptotic range)"
        else:
            pattern = "monotone, order observed"
        forced = bool(entry.get("order_forced", entry.get("observed_order") is not None
                                and free_fit["observed_order"] is None))
        if forced:
            entry["order_forced"] = True
        finest_magnitude = abs(vals[-1])
        rows[k] = {"observed_order": free_fit["observed_order"], "apparent_order": apparent,
                   "pattern": pattern, "order_forced_in_stored_entry": forced,
                   "last3_spread_rel": float(np.ptp(vals[-3:]) / finest_magnitude),
                   "all_levels_spread_rel": float(np.ptp(vals) / finest_magnitude),
                   "finest_step_rel": float(abs(vals[-1] - vals[-2]) / finest_magnitude)}
        if free_fit["observed_order"] is not None:
            rows[k]["free_rel_error_estimate"] = free_fit.get("rel_error_estimate")
    return rows


# return forced-order names, other entry names, and the range of the selected relative spread.
def _free_order_summary(rows, spread_key):
    forced = sorted(k for k, r in rows.items() if r["order_forced_in_stored_entry"])
    spreads = [r[spread_key] for r in rows.values()]
    return {"entries": len(rows), "order_forced": forced, "observed": sorted(set(rows) - set(forced)),
            f"{spread_key}_range": [min(spreads), max(spreads)] if spreads else None}


# Jacobian inputs whose central difference re-meshes DEVSIM (the node counts of the +-step meshes differ - see mesh_counts), and those that also re-solve the mode.
# N_A, N_D, grading and outer_side reuse the nominal DEVSIM mesh.
JACOBIAN_REMESHED = ("width_nm", "film_nm", "slab_nm", "junction_offset_nm", "y_junction_nm", "plus_gap_nm",
                     "contact_gap_nm")
JACOBIAN_MODE_RESOLVED = ("width_nm", "film_nm", "slab_nm")
# for each Jacobian output, the ladder entry whose spread bounds its mesh noise (DEVSIM ladder, mode-mesh ladder).
_JAC_LADDER_KEY = {"dneff_1v6": "dneff_1v6", "dneff_1v": "dneff_1v", "dneff_4v": "dneff_4v",
                   "dneff_fwd0v5": "dneff_fwd0v5", "eff_avg_0_1v6_pm_per_v_fill1": "dneff_1v6",
                   "alpha_fca_0v_per_m": "alpha_fca_0v_per_m", "alpha_fca_2v_per_m": "alpha_fca_2v_per_m",
                   "c_1v_f_per_m": "c_1v_f_per_m", "c_2v_f_per_m": "c_2v_f_per_m",
                   "r_series_1v_ohm_m": "r_series_1v_ohm_m"}
_JAC_MODE_KEY = {"dneff_1v6": "dneff_1v6", "eff_avg_0_1v6_pm_per_v_fill1": "dneff_1v6",
                 "alpha_fca_0v_per_m": "alpha_fca_0v_per_m"}


# Upper estimate of the mesh noise in each Jacobian entry (no solver).
# a re-meshed central difference carries the discretization difference of two meshes.
# Its size is bounded here by the coarse-to-fine spread of the DEVSIM ladder, plus the last-three spread of the mode-mesh ladder for the steps
# that re-solve the mode.
# so the noise of dF/dx is at most spread_rel |F| / h (h = the half step).
# Entries on the nominal mesh (N_A, N_D, grading, outer_side) have no such term.
# returns {output: {input: noise / |J|}} and the entries above 0.2.
def jacobian_remesh_noise(art, side):
    jac = art.get("jacobian") or {}
    conv = side.get("convergence") or {}
    devsim_conv, mode_conv = conv.get("devsim_mesh") or {}, conv.get("mode_mesh") or {}

    def spread(block, key, last3):
        e = block.get(key)
        if not isinstance(e, dict) or "values" not in e:
            return None
        x = np.asarray(e["values"], float)
        x = x[-3:] if last3 else x
        return float(np.ptp(x) / abs(x[-1]))
    # widths of the assumed input ranges (current-code ranges - densities in decades)
    d_, xs_d = art["doping"], art["xsec"]
    dop = Doping(**{k: d_[k] for k in Doping.__dataclass_fields__ if k in d_})
    xs = dataclasses.replace(XSECS[xs_d["name"]], **{k: xs_d[k] for k in ("width_nm", "film_nm", "slab_nm")})
    rng = {**GEOMETRY_RANGES_BY_XSEC.get(xs.name, GEOMETRY_RANGES_NM), **doping_ranges(xs, dop)}
    widths = {}
    for name in jac.get("d", []):
        key = name[6:] if name.startswith("log10_") else name
        lohi = rng.get(key)
        if lohi and all(isinstance(x, (int, float)) for x in lohi):
            widths[name] = math.log10(lohi[1] / lohi[0]) if name.startswith("log10_") else lohi[1] - lohi[0]
    out, flagged = {}, []
    for k, vals in (jac.get("of") or {}).items():
        base = (jac.get("base") or {}).get(k)
        if k == "f_rc_1v_ghz":
            parts = [spread(devsim_conv, "c_1v_f_per_m", False), spread(devsim_conv, "r_series_1v_ohm_m", False)]
            s_dev = sum(x for x in parts if x is not None) if any(x is not None for x in parts) else None
        else:
            s_dev = spread(devsim_conv, _JAC_LADDER_KEY.get(k, ""), False)
        if base is None or s_dev is None:
            continue
        s_mode = spread(mode_conv, _JAC_MODE_KEY.get(k, ""), True) or 0.0
        row = {}
        for name, jv in zip(jac["d"], vals):
            h = (jac.get("step") or {}).get(name)
            if name not in JACOBIAN_REMESHED or not h or jv is None:
                row[name] = 0.0
                continue
            s = s_dev + (s_mode if name in JACOBIAN_MODE_RESOLVED else 0.0)
            ratio = s * abs(base) / h / max(abs(jv), 1e-300)
            row[name] = float(ratio)
            width = widths.get(name)
            effect = abs(jv) * width / abs(base) if width else None
            if ratio > 0.2 and (effect is None or effect > 1e-3):
                flagged.append({"of": k, "d": name, "noise_over_value": round(float(ratio), 3),
                                "effect_over_range_rel": None if effect is None else round(float(effect), 5)})
        out[k] = row
    return {"noise_over_value": out, "above_0p2": flagged,
            "note": "upper estimate (the ladder spread also holds the systematic part that cancels in a difference on "
                    "similar meshes); doping-level, grading and outer_side steps reuse the nominal DEVSIM mesh "
                    "(0 here). above_0p2 lists the entries whose noise may exceed 20 % of their value and whose "
                    "effect over the assumed range exceeds 1e-3 of the output (entries with a smaller effect, such "
                    "as the implant and contact gaps on dn_eff and C, are zero within noise and negligible)"}


# notes on the assumed values and the ranges recorded in a junction artefact (no solver).
# each note names an inconsistency (a value outside its recorded range, a missing range, a fixed input).
# the ranges that the current code writes (doping_ranges, GEOMETRY_RANGES_BY_XSEC) are given as the suggested reading.
def range_notes(art, out_dir=OUT_DIR):
    notes = []
    d, xs_d = art["doping"], art["xsec"]
    rec = d.get("ranges") or {}
    dop = Doping(**{k: d[k] for k in Doping.__dataclass_fields__ if k in d})
    xs = dataclasses.replace(XSECS[xs_d["name"]], **{k: xs_d[k] for k in ("width_nm", "film_nm", "slab_nm")})
    sugg = {k: list(v) for k, v in doping_ranges(xs, dop).items()}
    for k, lohi in rec.items():
        if k in d and isinstance(d[k], (int, float)) and not lohi[0] <= d[k] <= lohi[1]:
            notes.append(f"doping.{k} = {d[k]:g} lies outside its recorded range [{lohi[0]:g}, {lohi[1]:g}] (the "
                         f"lateral range about the rib centre); read it as the nominal +-60 nm, {sugg[k]}, as the "
                         f"handoff's Jacobian table does" if k == "junction_offset_nm" else
                         f"doping.{k} = {d[k]:g} lies outside its recorded range [{lohi[0]:g}, {lohi[1]:g}]")
    for k in ("y_junction_nm", "outer_side"):
        if k in sugg and k not in rec:
            notes.append(f"doping.{k} = {d[k]} has no recorded range; the current code writes {sugg[k]}"
                         + (" (reviewer assumption: from the slab top to 60 nm above it)" if k == "y_junction_nm"
                            else " (two-valued; jacobian stores the difference)"))
    fixed = [k for k in DOPING_UNRANGED if k in d and k not in rec]
    if fixed:
        notes.append("fixed without a range and not swept: " + ", ".join(f"{k} = {d[k]:g}" for k in fixed))
    if max(d["na_cm3"], d["nd_cm3"]) > 3e18:
        notes.append(f"the body doping (N_A {d['na_cm3']:g}, N_D {d['nd_cm3']:g} cm^-3, selected by CAL-5) lies above "
                     "the 5e17-3e18 cm^-3 research range that doping.provenance quotes as containing it; it is inside "
                     "the recorded assumed range 5e17-5e18")
    g = GEOMETRY_RANGES_BY_XSEC.get(xs_d["name"])
    rg = xs_d.get("ranges") or {}
    if g and rg.get("film_nm") and list(rg["film_nm"]) != list(g["film_nm"]):
        notes.append(f"xsec.ranges.film_nm {list(rg['film_nm'])} spans both film hypotheses; the modes artefact of "
                     f"{xs_d['name']} uses {list(g['film_nm'])} (the current code writes that)")
    if "sidewall_deg" not in rg:
        notes.append(f"xsec.sidewall_deg = {xs_d.get('sidewall_deg')} is assumed without a range or Jacobian (as in "
                     "the modes artefacts); listed as not modelled")
    return {"notes": notes, "suggested_ranges": {"doping": sugg, "xsec": {k: list(v) for k, v in (g or {}).items()}}}


# Peak-memory model for DEVSIM jobs (tree RSS under tools/memguard.py, UMFPACK, 2-D meshes of this module) - baseline + slope * Si nodes, calibrated on the L-shape kill at 2.86 GB with 14862 Si nodes (a LOWER bound - the job was killed at that sample).
# it reproduces the other records - L-shape scale 2.0 (7880 Si nodes) 1.66 GB against a whole-run peak of 2.00 GB - lateral rib160 scale 1.0 (10606) 2.12 GB, not killed in DEVSIM stages under 2.7 GB - lateral rib200 scale 1.0 (13346) 2.60 GB, killed at 2.73 GB in the AC stage.
# the superlinear variant (exponent 1.2 about the calibration point) brackets direct-solver fill-in growth on finer meshes.
MEM_BASE_GB = 0.30                                   # baseline of the memory model, GB
MEM_PER_SI_NODE_GB = (2.86 - MEM_BASE_GB) / 14862     # slope, GB per Si node
_MEM_CAL_NSI = 14862                                  # Si nodes of the calibration point


# return (linear, superlinear) peak memory estimates in GB for `n_si` silicon nodes.
# Tree RSS includes the job and its child processes.
# the calibration uses a killed run, so it is a lower bound.
def estimate_peak_gb(n_si):
    linear_gb = MEM_BASE_GB + MEM_PER_SI_NODE_GB * n_si
    superlinear_gb = MEM_BASE_GB + MEM_PER_SI_NODE_GB * _MEM_CAL_NSI * (n_si / _MEM_CAL_NSI) ** 1.2
    return linear_gb, superlinear_gb


# return triangle count, used-node count, and Si-node count at `scale`, without a solve.
# DEVSIM encodes each triangle as five integers - type, region index, and three node indices.
def mesh_counts(xs: XSec, d: Doping, scale):
    coords, names, el, info = build_devsim_mesh(xs, d, scale)
    n_triangles = info["triangles"]
    triangle_elements = np.asarray(el[:5 * n_triangles], dtype=np.int64).reshape(n_triangles, 5)
    silicon_mask = triangle_elements[:, 1] == names.index("si")
    return {"scale": float(scale), "h_junction_nm": 1.0 * scale, "triangles": int(n_triangles),
            "nodes": int(np.unique(triangle_elements[:, 2:]).size),
            "nodes_si": int(np.unique(triangle_elements[silicon_mask, 2:]).size)}


# DEVSIM mesh sizes and estimated peak memory per scale (no solve), logged and returned as rows.
# the default scales are the ladders and production scales in use (PROD) plus the finer levels that were intended before the memory cap.
def mesh_report(xs_names=tuple(XSECS), topologies=TOPOLOGIES, scales=None, log=print):
    rows = []
    for xs_name in xs_names:
        for topo in topologies:
            d = nominal_doping(xs_name, topo)
            sc = scales or sorted({4.0, 2.8284, 2.3784, 2.0, 1.4142, 1.0}, reverse=True)
            for s_ in sc:
                c = mesh_counts(XSECS[xs_name], d, s_)
                lin, sup = estimate_peak_gb(c["nodes_si"])
                row = dict(xsec=xs_name, topology=topo, **c, est_peak_gb_linear=round(lin, 2),
                           est_peak_gb_superlinear=round(sup, 2))
                rows.append(row)
                log(f"{xs_name:7s} {topo:8s} scale {s_:<7g} h_j {c['h_junction_nm']:.3g} nm: {c['nodes']:6d} nodes, "
                    f"{c['nodes_si']:6d} Si nodes, est. peak {min(lin, sup):.2f}-{max(lin, sup):.2f} GB")
    return rows


# (data, sidecar) of modes_<xs_name>.json if it exists and passes its sha256, else (None, reason).
def _modes_artefact(out_dir, xs_name):
    data_path, side_path = out_dir / f"modes_{xs_name}.json", out_dir / f"modes_{xs_name}.sidecar.json"
    if not (data_path.exists() and side_path.exists()):
        return None, f"no modes artefact for {xs_name}"
    side = json.loads(side_path.read_text())
    if side.get("sha256") != _sha256(data_path):
        return None, f"modes_{xs_name}.json fails its sha256"
    return (json.loads(data_path.read_text()), side), None


# Compare a junction artefact with the modes artefact of its cross-section (straight and bent - no solver).
# the modes artefact uses the exact (anisotropic) bend transform, this file femwell's isotropic map.
# so the straight rows compare two independent femwell set-ups, and the bent rows also show the bend-formulation difference.
def modes_consistency(art, modes_art, modes_side):
    ov = art["overlap"]
    straight = modes_art.get("straight") or {}
    straight_w_si = ((straight.get("index_weights") or {}).get("fd") or {}).get("si")
    comp = {"modes_sha256": modes_side["sha256"], "modes_r_ref_um": modes_art.get("r_ref_um"),
            "junction_r_ref_um": ov["r_ref_um"],
            "delta_r_ref_um": ov["r_ref_um"] - modes_art["r_ref_um"],
            "straight": {"modes_n_eff": straight.get("n_eff"), "junction_n_eff": ov["n_eff_straight"],
                         "modes_n_g": straight.get("n_g"), "junction_n_g": ov["n_g_straight"],
                         "modes_index_weight_si": straight_w_si,
                         "junction_index_weight_si": ov["dneff_dnsi_straight"]},
            "modes_n_eff": modes_art.get("n_eff"), "junction_n_eff_bent": ov["n_eff_bent"],
            "modes_n_g": modes_art.get("n_g"), "junction_n_g_bent": ov["n_g_bent"],
            "modes_index_weight_si": (modes_art.get("index_weights") or {}).get("si"),
            "junction_index_weight_si": ov["dneff_dnsi_bent"],
            "note": "modes: exact anisotropic bend transform (mrm.extraction.common, formulation 'exact') on its own "
                    "mesh; junction: femwell's isotropic conformal map. Same geometry, materials and r_ref. The "
                    "straight rows compare two independent femwell meshes and domains; the bent rows differ by the "
                    "bend formulation (see uncertainty.model.bend_formulation)."}
    if straight.get("n_eff"):
        comp["straight"]["delta_n_eff"] = ov["n_eff_straight"] - straight["n_eff"]
        comp["straight"]["rel_diff_n_g"] = ov["n_g_straight"] / straight["n_g"] - 1
    if straight_w_si:
        comp["straight"]["rel_diff_index_weight_si"] = ov["dneff_dnsi_straight"] / straight_w_si - 1
    comp["delta_n_eff_bent"] = ov["n_eff_bent"] - modes_art["n_eff"]
    comp["rel_diff_n_g"] = ov["n_g_bent"] / modes_art["n_g"] - 1
    comp["rel_diff_index_weight_si"] = ov["dneff_dnsi_bent"] / modes_art["index_weights"]["si"] - 1
    cc = modes_art.get("crosscheck") or {}
    if "femwell_exact_bend_shift" in cc:
        comp["bend_shift_n_eff"] = {"junction_isotropic": ov["n_eff_bent"] - ov["n_eff_straight"],
                                    "modes_isotropic": cc.get("femwell_isotropic_bend_shift"),
                                    "modes_exact": cc["femwell_exact_bend_shift"],
                                    "tidy3d_finest": (cc.get("tidy3d_bend_shift") or [None])[-1]}
    return comp


# Re-read a stored Tidy3D convergence series without a forced order (no solver).
# `fem` holds the femwell straight n_eff and Si index weight - `modes_cc` is the crosscheck block of the modes artefact (an independent Tidy3D run).
# the order test asks whether any positive power law can fit the three grids - d12/d23 must exceed the value that the refinement ratios give for an order near 0.
# the verdict and status say whether the stored extrapolation can be used.
def tidy3d_reassessment(t3, fem, modes_cc=None):
    rows = t3["rows"]
    h = [float(r["dl_nm"]) for r in rows]
    ne = [float(r["n_eff"]) for r in rows]
    w = [float(r["dneff_dnsi"]) for r in rows]

    def order_test(vals):
        d12, d23 = vals[-3] - vals[-2], vals[-2] - vals[-1]
        g0 = math.log(h[-3] / h[-2]) / math.log(h[-2] / h[-1])
        return {"d12_over_d23": d12 / d23, "minimum_for_any_positive_order": g0,
                "power_law_possible": bool(d12 / d23 > g0)}
    out = {"finest_dl_nm": h[-1], "delta_n_eff_finest": ne[-1] - fem["n_eff"],
           "delta_dneff_dnsi_finest": w[-1] - fem["dneff_dnsi"],
           "free_order_n_eff": richardson(ne, h), "free_order_dneff_dnsi": richardson(w, h),
           "order_test_n_eff": order_test(ne), "order_test_dneff_dnsi": order_test(w)}
    valid = out["free_order_n_eff"]["observed_order"] is not None
    out["stored_extrapolation_valid"] = bool(valid)
    if modes_cc and "straight_extrapolated" in modes_cc:
        se = modes_cc["straight_extrapolated"]
        out["modes_artefact_tidy3d_straight"] = {
            "dl_nm": se.get("h"), "n_eff": se.get("f"), "extrapolated": se["f0"], "observed_order": se.get("p"),
            "error_estimate": se.get("err"), "delta_vs_junction_femwell_straight": se["f0"] - fem["n_eff"],
            "within_error": bool(abs(se["f0"] - fem["n_eff"]) <= max(float(se.get("err") or 0.0), 2e-3)),
            "source": "modes_<xsec>.json crosscheck (interface-aligned grids, +R/-R mean for the bend)"}
    if valid:
        out["verdict"] = "the free-order extrapolation is usable; delta = extrapolated - femwell"
        out["status"] = "consistent" if abs(out["free_order_n_eff"]["extrapolated"] - fem["n_eff"]) < 2e-3 else \
            "inconsistent"
    else:
        ot = out["order_test_n_eff"]
        forced = (t3.get("n_eff_conv") or {}).get("observed_order") is not None
        out["verdict"] = (
            "no power law fits this Tidy3D series (d12/d23 = %.3f below %.3f, the minimum for any positive order with "
            "these refinement ratios): %s. The finest grid (%.3g nm) is %.2e from femwell in n_eff and %.2e in "
            "dn_eff/dn_Si. This stage alone neither confirms nor refutes femwell at the 2e-3 level." % (
                ot["d12_over_d23"], ot["minimum_for_any_positive_order"],
                "the forced first-order extrapolation stored as delta_n_eff is not valid" if forced else
                "delta_n_eff is the finest grid, not an extrapolation", h[-1], out["delta_n_eff_finest"],
                out["delta_dneff_dnsi_finest"]))
        ms = out.get("modes_artefact_tidy3d_straight")
        if ms:
            out["verdict"] += (" The modes artefact's independent Tidy3D run of the same cross-section extrapolates "
                               "to %.6f +- %.2g, %.2e from this femwell n_eff." % (
                                   ms["extrapolated"], ms["error_estimate"], ms["delta_vs_junction_femwell_straight"]))
            out["status"] = "consistent via the modes artefact's Tidy3D run" if ms["within_error"] else "inconsistent"
        else:
            out["status"] = "inconclusive"
    return out


# Estimated bias of the bent-mode overlap that femwell's isotropic bend map causes (no solver).
# the artefact stores the overlap with the bent mode (isotropic map) and with the straight mode (aux).
# the exact transform (modes artefact - it agrees with Tidy3D's bend shift to 1 %) has a smaller bend effect.
# write the exact effect as k times the isotropic one.
# then k is bracketed by the stored exact/isotropic ratios of the same rib at the same r_ref - the n_eff bend shift (lower end) and the bend change of the Si index weight (upper end).
# k = 0 (straight) and k = 1 (isotropic) are hard bounds.
# returns the relative biases of the stored values (stored / exact - 1), and what they mean for the CAL-5 fill.
def bend_formulation_bias(art, comp):
    v = np.asarray(art["v_reverse_v"], float)
    dn, dn_s = np.asarray(art["dneff"], float), np.asarray(art["aux"]["dneff_straight"], float)
    al, al_s = np.asarray(art["alpha_fca_per_m"], float), np.asarray(art["aux"]["alpha_fca_straight_per_m"], float)
    st = comp["straight"]
    bs = comp.get("bend_shift_n_eff") or {}
    k_lo = bs["modes_exact"] / bs["modes_isotropic"]
    k_hi = ((comp["modes_index_weight_si"] - st["modes_index_weight_si"])
            / (comp["junction_index_weight_si"] - st["junction_index_weight_si"]))
    k_ng = (comp["modes_n_g"] - st["modes_n_g"]) / (comp["junction_n_g_bent"] - st["junction_n_g"])

    # stored / exact - 1, for a stored bend effect b (relative to straight) and an exact effect k b.
    def bias(b, k):
        return (1.0 + b) / (1.0 + k * b) - 1.0
    b_dn16 = float(np.interp(1.6, v, dn) / np.interp(1.6, v, dn_s) - 1.0)
    b_a0 = float(np.interp(0.0, v, al) / np.interp(0.0, v, al_s) - 1.0)
    sel = np.abs(v) > 0.07
    b_dn_v = dn[sel] / dn_s[sel] - 1.0
    cal = art["reports"]["cal5"]["hypotheses"]["H_solver"]
    ng_ratio = comp["modes_n_g"] / comp["junction_n_g_bent"]
    out = {"k_range": [k_lo, k_hi], "k_from_n_g_bend_change": k_ng,
           "k_basis": "exact/isotropic ratio of the bend effect on the same rib at the same r_ref: n_eff shift "
                      "(lower), Si index weight (upper); n_g gives a value inside the range",
           "stored_bend_effect": {"dneff_1v6": b_dn16, "alpha_fca_0v": b_a0,
                                  "dneff_range_over_bias": [float(b_dn_v.min()), float(b_dn_v.max())]},
           "bias_of_stored": {
               "dneff_1v6_rel": sorted([bias(b_dn16, k_lo), bias(b_dn16, k_hi)]),
               "alpha_fca_0v_rel": sorted([bias(b_a0, k_lo), bias(b_a0, k_hi)]),
               "dneff_1v6_rel_hard_bound": sorted([b_dn16, 0.0]),
               "alpha_fca_0v_rel_hard_bound": sorted([b_a0, 0.0]),
               "dneff_shape_0_to_4v_rel": [float((1 - k) * (b_dn_v.max() - b_dn_v.min())) for k in (k_hi, k_lo)]},
           "consequence_for_cal5": {}}
    f0 = float(cal["fill_endpoint"])
    a0 = float(np.interp(0.0, v, al))
    # fill ~ n_g / dn_eff(1.6 V) (CAL-5 endpoint) - the exact-transform estimates for k at both ends of its range
    fill_k = {k: f0 * (1.0 + bias(b_dn16, k)) * ng_ratio for k in (k_lo, k_hi)}
    fills = sorted(fill_k.values())
    ring_alpha = sorted(fill_k[k] * a0 / (1.0 + bias(b_a0, k)) for k in (k_lo, k_hi))
    out["consequence_for_cal5"] = {
        "fill_endpoint_stored": f0, "fill_endpoint_exact_estimate": fills,
        "n_g_ratio_modes_over_junction": ng_ratio,
        "ring_alpha_fca_0v_per_m_stored": f0 * a0, "ring_alpha_fca_0v_per_m_exact_estimate": ring_alpha,
        "note": "the runtime calibrates fill to CAL-5, so fill x dneff is fixed; what remains is the calibrated fill "
                "(C_j, R_s and the ring-average alpha_FCA scale with it) and alpha_FCA per unit of shift (eta)"}
    out["fix"] = ("solve the bent TE0 with mrm.extraction.common.FemProblem(...).solve(formulation='exact') and take "
                  "the index-weight density of the transformed tensors (as mrm.extraction.modes.index_weight_block "
                  "does) in place of femwell compute_modes(radius=...); then re-run the extraction")
    return out


# the memguard command line that extracts one junction artefact (with the doping sweep).
def _extraction_command(xs_name, topo, extra=""):
    return (".venv/bin/python tools/memguard.py --heavy -- .venv/bin/python -m mrm.extraction.junction "
            f"--xsec {xs_name} --topology {topo} --doping-sweep{extra}")


# the expected artefacts that do not exist yet - why, the command that would make each one (with the committed and with the intended 6 GB settings), and the runtime fallback in the meantime.
def not_done_record(out_dir):
    out_dir = pathlib.Path(out_dir)
    missing = []
    for xs_name, topo in EXPECTED_ARTEFACTS:
        name = artefact_name(xs_name, topo) + ".json"
        if (out_dir / name).exists():
            continue
        why = {("rib160", "lateral"): "killed at the direct re-solve (2.71 GB > 2.7 GB self-limit); the re-run "
                                      "never started before the session restart",
               ("rib200", "lshape"): "DEVSIM convergence failure on the coarse ladder level 4.0 (not memory); the "
                                     "ladder and the DC tolerance fallback were fixed afterwards, the re-run never "
                                     "started",
               ("rib200", "lateral"): "killed in the AC stage (2.73 GB > 2.7 GB self-limit); the re-run never "
                                      "started"}.get((xs_name, topo), "not run")
        intended = " --direct-mode-res-floor 0.010" if topo == "lateral" else \
            " --scale 1.4142 --ladder 2.8284 2.0 1.4142 --study-scale 2.0 --direct-mode-res-floor 0.010"
        missing.append({"artefact": name, "why": why,
                        "command_as_committed_settings": _extraction_command(xs_name, topo),
                        "command_intended_settings_6gb": _extraction_command(xs_name, topo, intended),
                        "runtime_fallback": ("fidelity.junction_model = analytic (the g26 default): the analytic "
                                             "depletion law with the preset fill, eff_at_0v, V_bi, exponent, C0, R_s "
                                             "and q") if topo == DEFAULT_TOPOLOGY else
                        "none needed (alternative topology; the default L-shape artefact or the analytic law)"})
    return missing


# update junction sidecars in `out_dir` from stored data, without solver runs.
# add mode comparisons, convergence assessments, Jacobian mesh-noise estimates, assumption notes, memory records, and open issues.
# Verify the data-file sha256 before and after each update.
# return the data-file names whose sidecars were updated.
# this function writes the sidecars in place.
def postprocess(out_dir=OUT_DIR, log=print):
    out_dir = pathlib.Path(out_dir)
    done = []
    for p in sorted(out_dir.glob("junction_*.json")):
        if p.name.endswith(".sidecar.json"):
            continue
        sc = p.with_name(p.stem + ".sidecar.json")
        art, side = json.loads(p.read_text()), json.loads(sc.read_text())
        digest = _sha256(p)                         # the data file must not change (checked again at the end)
        if side.get("sha256") != digest:
            raise RuntimeError(f"{p.name}: sha256 does not match its sidecar; refusing to post-process")
        steps = []
        modes, why = _modes_artefact(out_dir, art["xsec"]["name"])
        val = side.setdefault("validation", {})
        unc = side.setdefault("uncertainty", {}).setdefault("model", {})
        comp = None
        if modes:
            modes_art, modes_side = modes
            comp = modes_consistency(art, modes_art, modes_side)
            val["modes_artefact_consistency"] = comp
            steps.append("validation.modes_artefact_consistency (straight and bent, bend shifts)")
            if isinstance(val.get("tidy3d_vs_femwell"), dict) and "rows" in val["tidy3d_vs_femwell"]:
                tidy = val["tidy3d_vs_femwell"]
                tidy["reassessment"] = tidy3d_reassessment(tidy, tidy["femwell_straight"], modes_art.get("crosscheck"))
                if not tidy["reassessment"]["stored_extrapolation_valid"] and \
                        (tidy.get("n_eff_conv") or {}).get("observed_order") is not None:
                    tidy["delta_n_eff_valid"] = False
                    tidy["delta_note"] = ("delta_n_eff and delta_dneff_dnsi come from a first-order extrapolation that "
                                          "no power law supports (reassessment); do not use them")
                steps.append("validation.tidy3d_vs_femwell.reassessment")
            if comp.get("bend_shift_n_eff") and "aux" in art and "dneff_straight" in art["aux"]:
                unc["bend_formulation"] = bend_formulation_bias(art, comp)
                steps.append("uncertainty.model.bend_formulation")
        else:
            log(f"{p.name}: {why}")
        conv = side.get("convergence") or {}
        devsim_conv = conv.get("devsim_mesh") or {}
        mode_conv = conv.get("mode_mesh") or {}
        if devsim_conv.get("scales"):
            devsim_conv.pop("free_order_view", None)
            free = free_order_rows(devsim_conv)
            for row in free.values():               # preserve the stored alias for all-level spread
                row["ladder_spread_rel"] = row["all_levels_spread_rel"]
            devsim_conv["free_order_view"] = {
                "rows": free,
                "summary": _free_order_summary(free, "all_levels_spread_rel"),
                "note": "where no order in [0.2, 8] is observed (see pattern) the stored entry forced order 2 "
                        "(order_forced) and its error estimate rests on that assumption. The supported error scale is "
                        "the coarse-to-fine spread (all_levels_spread_rel): for monotone convergence of order p the "
                        "finest-level error is spread / ((h_coarse/h_fine)^p - 1), 1.0x the spread at p = 2 and 2.4x "
                        "at p = 1 on a sqrt(2) ladder. A narrow ladder (ratio 2^0.25 per step) makes the increments "
                        "comparable with mesh-to-mesh noise, so apparent orders far above 2 or growing increments "
                        "mean 'not asymptotic', not 'converged'"}
            steps.append("convergence.devsim_mesh.free_order_view (order_forced flags)")
        if mode_conv.get("res_um"):
            mode_conv.pop("free_order_view", None)
            fm_rows = free_order_rows(mode_conv)
            mode_conv["free_order_view"] = {
                "rows": fm_rows, "summary": _free_order_summary(fm_rows, "last3_spread_rel"),
                "note": "entries with order_forced_in_stored_entry: the stored order 4 was assumed on a sequence that "
                        "shows no order (pattern), so the stored error estimate is not supported; use "
                        "last3_spread_rel (spread of the three finest levels) as the error scale"}
            steps.append("convergence.mode_mesh.free_order_view (order_forced flags)")
        num = (side.get("uncertainty") or {}).get("numerical") or {}
        if num and (devsim_conv.get("free_order_view") or mode_conv.get("free_order_view")):
            fd = (devsim_conv.get("free_order_view") or {}).get("rows", {})
            fm = (mode_conv.get("free_order_view") or {}).get("rows", {})
            for k, row in num.items():
                if not isinstance(row, dict):
                    continue
                if k in fd:
                    row["devsim_mesh_order_forced"] = fd[k]["order_forced_in_stored_entry"]
                    row["devsim_mesh_rel_spread"] = fd[k]["all_levels_spread_rel"]
                if k in fm:
                    row["mode_mesh_order_forced"] = fm[k]["order_forced_in_stored_entry"]
                    row["mode_mesh_rel_spread_last3"] = fm[k]["last3_spread_rel"]
            num["note"] = ("devsim_mesh_rel and mode_mesh_rel are Richardson estimates; where *_order_forced is true "
                           "the order was assumed, not observed, and the *_rel_spread values (spread of the levels) "
                           "are the supported error scale")
            steps.append("uncertainty.numerical (spreads)")
        if art.get("jacobian"):
            side.setdefault("uncertainty", {})["jacobian_remesh_noise"] = jacobian_remesh_noise(art, side)
            steps.append("uncertainty.jacobian_remesh_noise")
        side.setdefault("inputs", {})["range_notes"] = range_notes(art, out_dir)
        steps.append("inputs.range_notes")
        mesh = side.setdefault("mesh", {})
        settings = mesh.get("settings") or {}
        if not settings and art["doping"]["topology"] == "lshape" and art["xsec"]["name"] == "rib160":
            # the committed rib160 L-shape run predates mesh.settings - its settings (PROD and the run log)
            settings = {"devsim_scale": 2.0, "devsim_ladder": [2.8284, 2.3784, 2.0], "study_scale": 2.8284,
                        "direct_mode_res_floor_um": 0.0141, "ac_jobs": 4, "jacobian_mode_res_um": 0.016}
            mesh["settings"] = settings
        if (art["doping"]["topology"] == "lshape" and art["xsec"]["name"] == "rib160"
                and settings.get("devsim_scale") == 2.0 and settings.get("direct_mode_res_floor_um") == 0.0141):
            # the run predates the recorded --doping-sweep and settings in "command"
            side["command"] = ("python -m mrm.extraction.junction --xsec rib160 --topology lshape --scale 2 --ladder "
                               "2.8284 2.3784 2 --study-scale 2.8284 --direct-mode-res-floor 0.0141 --doping-sweep")
            side["command_as_run"] = LEGACY_RIB160_COMMAND_AS_RUN
            fin = mesh_counts(XSECS["rib160"], nominal_doping("rib160", "lshape"), 1.4142)
            fin1 = mesh_counts(XSECS["rib160"], nominal_doping("rib160", "lshape"), 1.0)
            mesh["memory"] = {
                "self_limit_gb_at_run_time": 2.7, "rule_at_run_time": "3 GB per job (tools/memguard.py, --heavy was "
                "not used); since 2026-10-09 a --heavy job defaults to 6 GB",
                "run_history": list(RUN_HISTORY),
                "reductions": [
                    {"what": "L-shape DEVSIM production mesh, ladder and study level",
                     "intended": {"devsim_scale": 1.4142, "devsim_ladder": [2.8284, 2.0, 1.4142], "study_scale": 2.0},
                     "used": {k: settings[k] for k in ("devsim_scale", "devsim_ladder", "study_scale")},
                     "trigger": RUN_HISTORY[0]["outcome"],
                     "accuracy_consequence": "convergence.devsim_mesh: the forced-order-2 Richardson errors (2e-5 to "
                                             "5e-4) are not supported (free_order_view); the coarse-to-fine spread "
                                             "is 1.4e-4 to 1.3e-3, and the lateral junction moved by up to 1.3e-3 "
                                             "between 2.0 and 1.0 nm (logged run), so the 2.0 nm values carry about "
                                             "1e-3 of mesh error. The coarser ladder is the larger loss: it shows no "
                                             "convergence order",
                     "intended_mesh": fin, "intended_est_peak_gb": [round(x, 2) for x in estimate_peak_gb(
                         fin["nodes_si"])],
                     "scale_1_mesh": fin1, "scale_1_est_peak_gb": [round(x, 2) for x in estimate_peak_gb(
                         fin1["nodes_si"])],
                     "intended_est_peak_note": "the calibration point itself: the DC sweep at 1.4142 was killed "
                                               "at 2.86 GB, so its peak is >= 2.86 GB; the AC jobs (2-3 small-signal "
                                               "solves, about 75 MB each at this size) add about 0.2 GB: about 3.1 GB",
                     "fits_6gb": "intended (1.4142) yes; scale 1.0 marginal (estimate 5.1-5.7 GB from a lower-bound "
                                 "calibration), not recommended with UMFPACK"},
                    {"what": "direct re-solve mode mesh floored at 14.1 nm (production mode mesh 10 nm)",
                     "trigger": RUN_HISTORY[1]["outcome"],
                     "accuracy_consequence": "the 14.1 -> 10 nm change of the perturbative dn_eff(1.6 V) is 1.1e-4 "
                                             "relative and of alpha(0) 1.7e-4 (convergence.mode_mesh), so the stored "
                                             "direct-vs-perturbative differences carry about 1e-4 of mesh mismatch "
                                             "(tolerance 2e-2)",
                     "fits_6gb": "yes (killed at 2.71 GB under a 2.7 GB limit)"},
                    {"what": "AC small-signal solves split into four jobs instead of two",
                     "trigger": RUN_HISTORY[3]["outcome"], "accuracy_consequence": "none (identical solutions; dn_eff "
                     "of the AC runs equals the DC run to 5.5e-16)", "fits_6gb": "yes"}]}
            steps.append("mesh.settings, mesh.memory (run history, reductions, mesh counts without solving)")
        side["not_done"] = not_done_record(out_dir)
        side["open_issues"] = [
            "bent-mode overlap uses femwell's isotropic bend map: dn_eff low by 0.6-1.5 %, alpha_FCA high by "
            "0.9-2.2 % (uncertainty.model.bend_formulation; fix described there)",
            "the junction's own Tidy3D stage is inconclusive (no power law); the independent check is the modes "
            "artefact's Tidy3D run (validation.tidy3d_vs_femwell.reassessment)",
            "doping.provenance says the lateral junction cannot reach CAL-5 with fill <= 1 up to 5e18; the lateral "
            "sweep that shows it (fill 1.46-3.46) is from an unarchived run of an earlier code version, recorded in "
            "docs/handoff/extract_junction.md; junction_<xsec>_lateral.json does not exist yet",
            "CAL-5 fill without the self-heating relief (the G25 measurement power is not published); "
            "reports.cal5.selfheat_relief brackets it (fill 0.90-1.19)",
            "not modelled: incomplete ionization, band-gap narrowing, implant profiles (box/erf assumed), sidewall "
            "angle, pads and vias (uncertainty.model.not_modelled)"]
        forced = sorted(set((devsim_conv.get("free_order_view") or {}).get("summary", {}).get("order_forced", []))
                        | {"mode_mesh." + k for k in (mode_conv.get("free_order_view") or {}).get("summary", {}).get(
                            "order_forced", [])})
        if forced:
            side["open_issues"].append(
                "convergence orders forced, not observed, for: " + ", ".join(forced) + "; their stored error "
                "estimates rest on the assumed order; use the spreads in the free_order_view blocks (and "
                "uncertainty.numerical *_rel_spread)")
        rn = side["inputs"]["range_notes"]["notes"]
        if rn:
            side["open_issues"].append("assumption labels: " + "; ".join(rn) + " (inputs.range_notes)")
        jn = (side.get("uncertainty") or {}).get("jacobian_remesh_noise", {}).get("above_0p2") or []
        if jn:
            side["open_issues"].append(
                "Jacobian entries whose re-meshing noise may exceed 20 % of the value: " + ", ".join(
                    f"d {x['of']}/d {x['d']} ({x['noise_over_value']:.2g})" for x in jn)
                + " (uncertainty.jacobian_remesh_noise; upper estimate)")
        steps.append("not_done, open_issues")
        hist = side.setdefault("history", [])
        hist[:] = [h for h in hist if not str(h.get("note", "")).startswith("postprocess (no solver)")]
        hist.append({"sidecar_update_utc": _now_utc(),
                     "note": "postprocess (no solver): " + "; ".join(steps) + ". Data file unchanged.",
                     "command": "python -m mrm.extraction.junction --postprocess"})
        side["sha256"] = digest
        sc.write_text(json.dumps(side, indent=1, default=_json_default) + "\n")
        if _sha256(p) != digest:
            raise RuntimeError(f"{p.name} changed during post-processing")
        log(f"{p.name}: " + "; ".join(steps))
        done.append(p.name)
    return done


# store the modes-artefact comparison in each junction sidecar, without solver runs.
# this is the entry point for --recheck-modes.
# `postprocess` also performs this comparison.
def recheck_modes(out_dir=OUT_DIR, log=print):
    out_dir = pathlib.Path(out_dir)
    for p in sorted(out_dir.glob("junction_*.json")):
        if p.name.endswith(".sidecar.json"):
            continue
        sc = p.with_name(p.stem + ".sidecar.json")
        art, side = json.loads(p.read_text()), json.loads(sc.read_text())
        modes, why = _modes_artefact(out_dir, art["xsec"]["name"])
        if not modes:
            log(f"{p.name}: {why}")
            continue
        comp = modes_consistency(art, *modes)
        side.setdefault("validation", {})["modes_artefact_consistency"] = comp
        side["sha256"] = _sha256(p)
        sc.write_text(json.dumps(side, indent=1, default=_json_default) + "\n")
        log(f"{p.name}: n_g {comp.get('rel_diff_n_g')}, index weight {comp.get('rel_diff_index_weight_si')}, "
            f"r_ref {comp.get('delta_r_ref_um')}")


# CLI
# Command line (see the module comments).
# returns the exit status - 1 if any artefact failed.
def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m mrm.extraction.junction", description='Junction extraction: solve the carriers of the PN junction against bias and turn them into the junction table.')
    parser.add_argument("--quick", action="store_true", help="coarse meshes and bias grid (tests)")
    parser.add_argument("--xsec", nargs="+", default=list(XSECS), choices=list(XSECS))
    parser.add_argument("--out", default=None,
                        help="output directory (default mrm/data/extracted; --quick: a temp dir)")
    parser.add_argument("--topology", nargs="+", default=list(TOPOLOGIES), choices=list(TOPOLOGIES),
                        help="junction topologies (the default topology gets junction_<xsec>.json, others a suffix)")
    parser.add_argument("--no-crosschecks", action="store_true")
    parser.add_argument("--doping-sweep", action="store_true", help="also run the doping consistency sweep")
    parser.add_argument("--doping-sweep-only", action="store_true", help="only print the doping consistency sweep")
    parser.add_argument("--scale", type=float, default=None, help="DEVSIM production scale (1 = 1 nm at the junction)")
    parser.add_argument("--ladder", type=float, nargs=3, default=None, help="DEVSIM convergence scales, coarse to fine")
    parser.add_argument("--study-scale", type=float, default=None,
                        help="DEVSIM scale of the side studies (Jacobian, oxide extent, temperature, doping sweep)")
    parser.add_argument("--direct-mode-res-floor", type=float, default=None,
                        help="finest mode mesh (um) of the direct re-solve (a memory floor); default %g"
                             % DIRECT_MODE_RES_FLOOR_UM)
    parser.add_argument("--recheck-modes", action="store_true",
                        help="no solver: compare the junction artefacts with the modes artefacts and update the "
                             "sidecars")
    parser.add_argument("--postprocess", action="store_true",
                        help="no solver: sidecar post-processing from stored data (see postprocess())")
    parser.add_argument("--mesh-report", action="store_true",
                        help="no solver: DEVSIM mesh sizes and estimated peak memory (uses --scales)")
    parser.add_argument("--scales", type=float, nargs="+", default=None, help="scales for --mesh-report")
    args = parser.parse_args(argv)
    out = pathlib.Path(args.out) if args.out else (pathlib.Path(tempfile.gettempdir()) / "mrm_junction_quick"
                                                    if args.quick else OUT_DIR)
    log = lambda s: print(s, flush=True)  # noqa: E731
    if args.mesh_report:
        mesh_report(args.xsec, args.topology, args.scales, log=log)
        return 0
    if args.postprocess:
        postprocess(out, log=log)
        return 0
    if args.recheck_modes:
        recheck_modes(out, log=log)
        return 0
    prod = {"scale": args.scale, "ladder": args.ladder, "study": args.study_scale}
    if args.doping_sweep_only:
        for name in args.xsec:
            for topo in args.topology:
                log(json.dumps(doping_sweep(name, topo, log=log, scale=args.study_scale), indent=1,
                               default=_json_default))
        return 0
    status = 0
    for name in args.xsec:
        for topo in args.topology:
            light = topo != DEFAULT_TOPOLOGY
            try:
                art, side = extract(name, topology=topo, quick=args.quick, log=log,
                                    do_crosschecks=not args.no_crosschecks, light=light, prod=prod,
                                    direct_res_floor_um=args.direct_mode_res_floor)
                if args.doping_sweep and not args.quick:
                    log(f"[{name}/{topo}] doping sweep")
                    art["reports"]["doping_sweep"] = doping_sweep(name, topo, log=log, scale=args.study_scale,
                                                                  r_ref_um=art["overlap"]["r_ref_um"])
                    side["command"] += " --doping-sweep"     # the recorded command reproduces the whole artefact
                p, s = write_artefact(art, side, out)
                log(f"wrote {p} and {s.name} ({side['seconds']} s)")
            except Exception:            # keep going with the other artefacts - report at the end
                import traceback
                log(f"[{name}/{topo}] FAILED\n" + traceback.format_exc())
                status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
