# Place heat sources and temperature observers in the ring and neighboring sites.
from __future__ import annotations

import warnings
from dataclasses import dataclass
import numpy as np
from mrm import materials

from mrm.params.extraction.heat_study.device import (
    CROSS_R_UM, OBSERVERS, RING_SOURCES, SITE_SOURCES, SOURCES, ThermalConfig, physics_material_table,
)
from mrm.params.extraction.heat_study.diffusion import AxisymFEM
from mrm.params.extraction.heat_study.mesh import (
    Rect, assembly_axisym_mesh, assembly_mesh_spec, assembly_ring_geometry, assembly_site_geometry,
)


# mode weight (where the light is)
# Si film pieces of the cross-section, relative to the rib centre - [(x0, x1, y0, y1, name)], um.
# x = r - R, y = z.
# the pieces are the core, the two slabs and the doped-Si heater strips (if any).
def assembly_film_structures(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - rib, slab and heater geometry - type ThermalConfig
) -> (
    list  # return = pieces (um) - (x0, x1, y0, y1, name) of each Si film piece relative to the rib centre - type list of tuples
):
    w, tf, ts = cfg.helper_rib_width_um, cfg.helper_film_thickness_um, cfg.helper_slab_thickness_um
    s_in, s_out = cfg.helper_slab_extents()
    # the core spans the rib, and the slabs extend s_in and s_out beyond the rib edges.
    out = [(-w / 2, w / 2, 0.0, tf, "core"),
           (-w / 2 - s_in, -w / 2, 0.0, ts, "slab_in"),
           (w / 2, w / 2 + s_out, 0.0, ts, "slab_out")]
    # add any doped-Si heater strips.
    for i, (r0, r1, z0, z1, m) in enumerate(cfg.assembly_heater_rects()):
        if m == "si_heater":
            # a doped-Si heater strip is a film piece, shifted to x = r - R.
            out.append((r0 - cfg.radius_um, r1 - cfg.radius_um, z0, z1, f"heater{i}"))
    return out


# TE0 mode weights at cross-section points (r, z) in um.
# w_obs = n * dn/dT * |E|^2 dA weights the temperature that shifts the resonance.
# w_src = |E|^2 dA in Si weights free-carrier absorption heat.
# both are unnormalized.
# model builders multiply them by r for the axisymmetric volume element.
# assembly_point_vector then normalizes them, so the common 2 pi factor cancels.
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
    def helper_coarse_weights(
        self: ModeWeight,  # self = mode weight (mixed units) - point coordinates in um and unnormalized weights - type ModeWeight
        h_um: float,  # h_um = h (um) - side of the square re-binning cells - type float scalar
    ) -> (
        "ModeWeight"  # return = coarse weight (mixed units) - re-binned points with bin_um recorded in info - type ModeWeight
    ):
        # re-bin the points and record the bin size with the method information.
        return _helper_bin_points(self.r, self.z, self.w_obs, self.w_src, h_um, dict(self.info, bin_um=h_um))


# combine point weights in square cells of side bin_um, in um.
# place each cell at the centroid weighted by w_obs + w_src.
# sum source and observer weights separately.
# discard cells below 1e-7 of the largest combined weight.
# axes - N = input points.
def _helper_bin_points(
    r: np.ndarray,  # r = r (um) - radial point coordinates - type float ndarray, shape (N,)
    z: np.ndarray,  # z = z (um) - vertical point coordinates - type float ndarray, shape (N,)
    w_obs: np.ndarray,  # w_obs = w_obs (1) - unnormalized observer weights - type float ndarray, shape (N,)
    w_src: np.ndarray,  # w_src = w_src (1) - unnormalized source weights - type float ndarray, shape (N,)
    bin_um: float,  # bin_um = h (um) - side of the square cells - type float scalar
    info: dict,  # info = info (mixed units) - method record to attach to the result - type dict
) -> (
    ModeWeight  # return = binned weight (mixed units) - cell centroids in um with summed weights - type ModeWeight
):
    # integer cell index of each point along r and z.
    radial_cells = np.floor((r - r.min()) / bin_um).astype(int)
    height_cells = np.floor((z - z.min()) / bin_um).astype(int)
    # one integer key per (r, z) cell.
    cell_keys = radial_cells * (height_cells.max() + 1) + height_cells
    unique_cells, point_cell_indices = np.unique(cell_keys, return_inverse=True)
    # combined weight w_obs + w_src of each cell, and the cells above 1e-7 of the largest.
    total_weights = np.bincount(point_cell_indices, weights=w_obs + w_src)
    keep_cells = total_weights > 1e-7 * total_weights.max()
    # floor the divisor so a cell with zero total weight does not divide by zero.
    safe_total_weights = np.maximum(total_weights, 1e-300)
    # cell centroids weighted by w_obs + w_src.
    centroid_r_um = np.bincount(point_cell_indices, weights=r * (w_obs + w_src)) / safe_total_weights
    centroid_z_um = np.bincount(point_cell_indices, weights=z * (w_obs + w_src)) / safe_total_weights
    # sum observer and source weights separately.
    observer_weights = np.bincount(point_cell_indices, weights=w_obs)
    source_weights = np.bincount(point_cell_indices, weights=w_src)
    return ModeWeight(centroid_r_um[keep_cells], centroid_z_um[keep_cells], observer_weights[keep_cells], source_weights[keep_cells], info)


# return TE0 source and observer point weights for the ring cross-section.
# res_um sets the core mesh size and bin_um sets the weight-cell size, both in um.
# the femwell solve runs in a short-lived subprocess.
# this releases its memory peak before the thermal FEM starts.
# uniform_core uses the analytic rib-weight fallback without a subprocess.
def physics_mode_weight(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - rib geometry, wavelength, temperature and mode-weight method - type ThermalConfig
    res_um: float = 0.02,  # res_um = h_core (um) - core mesh size of the optical solve - type float scalar
    bin_um: float = 0.02,  # bin_um = h_bin (um) - side of the weight cells - type float scalar
) -> (
    ModeWeight  # return = mode weight (mixed units) - point coordinates in um with source and observer weights - type ModeWeight
):
    # uniform_core needs no femwell solve and no subprocess.
    if cfg.mode_weight == "uniform_core":
        return _physics_mode_weight_points(cfg, res_um, bin_um)
    import concurrent.futures as cf
    import multiprocessing as mp
    # solve femwell in a short-lived spawned process, releasing its memory peak before the thermal FEM starts.
    with cf.ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
        # r is the radial and z is the vertical cell coordinate in um, with wo and ws the observer and source weights.
        r, z, wo, ws, info = ex.submit(_physics_mode_weight_arrays, cfg, res_um, bin_um).result()
    return ModeWeight(r, z, wo, ws, info)


# the ModeWeight as plain arrays (what the subprocess returns).
# axes - N = weight cells.
def _physics_mode_weight_arrays(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - rib geometry, wavelength, temperature and mode-weight method - type ThermalConfig
    res_um: float,  # res_um = h_core (um) - core mesh size of the optical solve - type float scalar
    bin_um: float,  # bin_um = h_bin (um) - side of the weight cells - type float scalar
) -> tuple[
    np.ndarray,  # return[0] = r (um) - radial cell coordinates - type float ndarray, shape (N,)
    np.ndarray,  # return[1] = z (um) - vertical cell coordinates - type float ndarray, shape (N,)
    np.ndarray,  # return[2] = w_obs (1) - unnormalized observer weights - type float ndarray, shape (N,)
    np.ndarray,  # return[3] = w_src (1) - unnormalized source weights - type float ndarray, shape (N,)
    dict,  # return[4] = info (mixed units) - method record of the solve - type dict
]:
    mw = _physics_mode_weight_points(cfg, res_um, bin_um)
    return (
        mw.r,
        mw.z,
        mw.w_obs,
        mw.w_src,
        mw.info,
    )


# solve the TE0 cross-section with femwell and convert it to point weights.
# cfg.mode_bent applies femwell's conformal map at the ring radius.
# uniform_core instead uses uniform rib weights for quick runs and sensitivity checks.
# select the TE mode with the most core power.
def _physics_mode_weight_points(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - rib geometry, wavelength, temperature and mode-weight method - type ThermalConfig
    res_um: float = 0.02,  # res_um = h_core (um) - core mesh size of the optical solve - type float scalar
    bin_um: float = 0.02,  # bin_um = h_bin (um) - side of the weight cells - type float scalar
) -> (
    ModeWeight  # return = mode weight (mixed units) - point coordinates in um with source and observer weights - type ModeWeight
):
    # R is the ring radius and tf the film thickness, both in um.
    R, tf = cfg.radius_um, cfg.helper_film_thickness_um
    # uniform_core spreads equal weights over a grid on the rib.
    if cfg.mode_weight == "uniform_core":
        # w is the rib width in um.
        w = cfg.helper_rib_width_um
        nx, nz = 21, 9
        # cell midpoints across the rib width, centred on the rib.
        xs = (np.arange(nx) + 0.5) / nx * w - w / 2
        # cell midpoints through the film thickness.
        zs = (np.arange(nz) + 0.5) / nz * tf
        # X is the offset from the rib centre and Z is the height, both in um.
        X, Z = np.meshgrid(xs, zs, indexing="ij")
        # equal weights summing to one.
        one = np.full(X.size, 1.0 / X.size)
        # shift the grid to the ring radius and use the same weights for source and observer.
        return ModeWeight(R + X.ravel(), Z.ravel(), one, one.copy(), {"method": "uniform_core"})
    # the femwell solve needs shapely, femwell and skfem.
    from collections import OrderedDict

    import shapely
    from femwell.maxwell.waveguide import compute_modes
    from femwell.mesh import mesh_from_OrderedDict
    from skfem import Basis, ElementTriP0
    from skfem.io.meshio import from_meshio

    # convert the wavelength from m to um.
    lam_um = cfg.lam_m * 1e6
    # T is the material temperature in K.
    T = cfg.t_k
    n_si = float(materials.physics_silicon_index(cfg.lam_m, T))
    n_ox = float(materials.physics_oxide_index(cfg.lam_m, T, "thermal"))
    dn_si = float(materials.physics_silicon_thermo_optic_slope(cfg.lam_m, T))
    dn_ox = float(materials.physics_oxide_thermo_optic_slope(T, "thermal"))
    # the optical cross-section is the rib and its slabs.
    # doped heater strips (>= 1.5 um away, outside the evanescent field) are left out because a full-thickness strip guides its own, higher-index mode
    pieces = [piece for piece in assembly_film_structures(cfg) if not piece[4].startswith("heater")]
    # the cladding box extends 1 um inside and 1.5 um outside the film pieces.
    x_lo = min(p[0] for p in pieces) - 1.0
    # x_hi lies 1.5 um beyond the outermost piece.
    x_hi = max(p[1] for p in pieces) + 1.5
    polys = OrderedDict()
    # each film piece becomes a polygon named for its region.
    for (x0, x1, y0, y1, name) in pieces:
        polys[name] = shapely.box(x0, y0, x1, y1)
    # the cladding spans 1 um below and above the film.
    polys["clad"] = shapely.box(x_lo, -1.0, x_hi, tf + 1.0)
    # mesh the core at res_um and the other pieces at twice res_um.
    resd = {k: {"resolution": res_um if k == "core" else 2 * res_um, "distance": 0.5} for k in polys if k != "clad"}
    # silence every warning raised while meshing the cross-section and solving its modes.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # m is the optical cross-section mesh.
        m = from_meshio(mesh_from_OrderedDict(polys, resd, default_resolution_max=0.2))
        b0 = Basis(m, ElementTriP0())
        # permittivity eps = n^2, oxide everywhere first.
        eps = b0.zeros() + n_ox ** 2
        si_names = [p[4] for p in pieces]
        for nm in si_names:
            # eps = n_si^2 in each Si film piece.
            eps[b0.get_dofs(elements=nm)] = n_si ** 2
        # a bent mode uses the ring radius, a straight mode an infinite radius.
        radius = R if cfg.mode_bent else np.inf
        modes = compute_modes(b0, eps, wavelength=lam_um, num_modes=6, order=2, radius=radius)
        te_modes = [mode for mode in modes if mode.te_fraction > 0.5]
        core_power = [float(np.real(mode.calculate_power(elements="core"))) for mode in te_modes]
    # select the TE mode with the most core power.
    mode = te_modes[int(np.argmax(core_power))]
    # less than 30 % of the power in the core means no TE mode is confined in the rib.
    if max(core_power) < 0.3:
        raise RuntimeError(f"no TE mode confined in the rib (core power fractions {core_power})")
    (Et, Ez) = mode.basis.interpolate(mode.E)
    # E2 = |E|^2 summed over the transverse and z field components.
    E2 = np.abs(Et.value[0]) ** 2 + np.abs(Et.value[1]) ** 2 + np.abs(Ez.value) ** 2
    X = mode.basis.global_coordinates().value
    dx = mode.basis.dx
    eps_q = mode.basis_epsilon_r.interpolate(mode.epsilon_r).value.real
    # Si where the permittivity is above the midpoint of the Si and oxide values.
    is_si = eps_q > (n_si ** 2 + n_ox ** 2) / 2
    # local index n = sqrt(eps).
    n_q = np.sqrt(eps_q)
    dndt = np.where(is_si, dn_si, dn_ox)
    # w_obs = n dn/dT |E|^2 dA weights the temperature that shifts the resonance.
    w_obs = (n_q * dndt * E2 * dx).ravel()
    # w_src = |E|^2 dA in Si weights free-carrier absorption heat.
    w_src = (E2 * dx * is_si).ravel()
    p_core = float(np.real(mode.calculate_power(elements="core")))
    # record the solve, the radius only for a bent mode, and the Si share of the observer weight.
    info = {"method": "femwell", "bent": bool(cfg.mode_bent), "radius_um": R if cfg.mode_bent else None,
            "n_eff": float(mode.n_eff.real), "te_fraction": float(mode.te_fraction), "power_fraction_core": p_core,
            "mesh_res_um": res_um, "bin_um": bin_um, "lambda_um": lam_um, "n_si": n_si, "n_sio2": n_ox,
            "si_obs_weight_fraction": float(w_obs[is_si.ravel()].sum() / w_obs.sum())}
    # r = R + x is the radial coordinate and z is the height of each quadrature point, in um.
    r = R + X[0].ravel()
    z = X[1].ravel()
    return _helper_bin_points(r, z, w_obs, w_src, bin_um, info)


# observers at a distance
# Points of a victim annulus whose centre is at distance d (um) from the source axis.
# the victim is given by its cross-section points (r_p, z_p), um, measured from the victim centre, with weights w_p.
# each point is swept around the victim centre at nphi angles phi.
# returns the axisymmetric coordinates (rho, z) about the source axis, rho = sqrt(d^2 + r_p^2 + 2 d r_p cos phi), and the volume weights w_p r_p.
# axes - P = cross-section points, Q = swept points, P times nphi.
def _helper_annulus_points(
    r_p: np.ndarray,  # r_p = r_p (um) - radial point coordinates from the victim centre - type float ndarray, shape (P,)
    z_p: np.ndarray,  # z_p = z_p (um) - vertical point coordinates - type float ndarray, shape (P,)
    w_p: np.ndarray,  # w_p = w_p (1) - unnormalized point weights - type float ndarray, shape (P,)
    d: float,  # d = d (um) - victim-centre distance from the source axis - type float scalar
    nphi: int = 24,  # nphi = n_phi (1) - sweep angles per point - type int scalar
) -> tuple[
    np.ndarray,  # return[0] = pts (um) - (rho, z) about the source axis - type float ndarray, shape (2, Q)
    np.ndarray,  # return[1] = wts (1) - volume weights w_p r_p - type float ndarray, shape (Q,)
]:
    # nphi angles phi at the midpoints of equal sectors.
    phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    # rho = sqrt(d^2 + r_p^2 + 2 d r_p cos phi), the distance from the source axis.
    rho = np.sqrt(d ** 2 + r_p[:, None] ** 2 + 2 * d * r_p[:, None] * np.cos(phi[None, :]))
    zz = np.broadcast_to(z_p[:, None], rho.shape)
    # the volume weight w_p r_p is the same at every angle.
    ww = np.broadcast_to((w_p * r_p)[:, None], rho.shape)
    return (
        np.vstack([rho.ravel(), zz.ravel()]),
        ww.ravel(),
    )


# Midpoints (r, z) of an nr x nz grid on each heater rect, um, with their area weights, um^2.
# axes - Q = grid points over all heater rectangles.
def _helper_heater_section_points(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - heater-family geometry - type ThermalConfig
    nr: int = 5,  # nr = n_r (1) - grid points across each rectangle - type int scalar
    nz: int = 3,  # nz = n_z (1) - grid points through each rectangle - type int scalar
) -> tuple[
    np.ndarray,  # return[0] = r (um) - radial midpoint coordinates - type float ndarray, shape (Q,)
    np.ndarray,  # return[1] = z (um) - vertical midpoint coordinates - type float ndarray, shape (Q,)
    np.ndarray,  # return[2] = w (um^2) - cell areas - type float ndarray, shape (Q,)
]:
    rs, zs, ws = [], [], []
    for (r0, r1, z0, z1, _m) in cfg.assembly_heater_rects():
        # nr x nz cell midpoints of this heater rectangle.
        rr = r0 + (np.arange(nr) + 0.5) / nr * (r1 - r0)
        zz = z0 + (np.arange(nz) + 0.5) / nz * (z1 - z0)
        R_, Z_ = np.meshgrid(rr, zz, indexing="ij")
        rs.append(R_.ravel())
        zs.append(Z_.ravel())
        # each point carries an equal share of the rectangle area.
        ws.append(np.full(R_.size, (r1 - r0) * (z1 - z0) / R_.size))
    return (
        np.concatenate(rs),
        np.concatenate(zs),
        np.concatenate(ws),
    )


# Disk of radius a (um) at height z (um), centred at distance d (um) from the source axis.
# returns the axisymmetric coordinates (rho, z) of a polar grid on the disk, and weights proportional to the area element r dr dtheta (r only - dr and dtheta are uniform, and assembly_point_vector normalizes the weights).
# axes - Q = polar grid points, nr times nth.
def _helper_disk_points(
    d: float,  # d = d (um) - disk-centre distance from the source axis - type float scalar
    a: float,  # a = a (um) - disk radius - type float scalar
    z: float,  # z = z (um) - disk height from the BOX top - type float scalar
    nr: int = 4,  # nr = n_r (1) - radial grid points - type int scalar
    nth: int = 16,  # nth = n_theta (1) - angular grid points - type int scalar
) -> tuple[
    np.ndarray,  # return[0] = pts (um) - (rho, z) about the source axis - type float ndarray, shape (2, Q)
    np.ndarray,  # return[1] = wts (um) - area weights r of the polar grid - type float ndarray, shape (Q,)
]:
    # radial and angular midpoints of the polar grid on the disk.
    rr = (np.arange(nr) + 0.5) / nr * a
    th = (np.arange(nth) + 0.5) * 2 * np.pi / nth
    R_, T_ = np.meshgrid(rr, th, indexing="ij")
    # Cartesian position relative to the source axis, with the disk centre at x = d.
    x = d + R_ * np.cos(T_)
    y = R_ * np.sin(T_)
    # rho is the distance from the source axis.
    rho = np.sqrt(x ** 2 + y ** 2)
    return (
        np.vstack([rho.ravel(), np.full(rho.size, z)]),
        R_.ravel(),
    )


# return (pts, wts) for observer obs at centre distance d in um from the source axis.
# ring observers average a victim annulus.
# monitor_pd and temp_sensor average disks at film level.
# pts has shape (2, N) in um.
# wts has shape (N,) and assembly_point_vector normalizes it.
# cross terms assume a radially symmetric source field and use centre distances greater than twice the ring radius.
# axes - N = observer points.
def helper_observer_points(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - heater, PD and sensor geometry - type ThermalConfig
    obs: str,  # obs = observer (1) - observer name from OBSERVERS - type str
    d: float,  # d = d (um) - observer-centre distance from the source axis - type float scalar
    mw_coarse: ModeWeight,  # mw_coarse = coarse mode weight (mixed units) - re-binned victim-ring weights - type ModeWeight
) -> tuple[
    np.ndarray,  # return[0] = pts (um) - (rho, z) about the source axis - type float ndarray, shape (2, N)
    np.ndarray,  # return[1] = wts (1) - unnormalized observer weights - type float ndarray, shape (N,)
]:
    # the ring observer averages the victim annulus with the mode observer weight.
    if obs == "ring_mode_weighted":
        return _helper_annulus_points(mw_coarse.r, mw_coarse.z, mw_coarse.w_obs, d)
    # the heater observer averages the victim heater cross-section swept as an annulus.
    if obs == "heater_resistor":
        r, z, w = _helper_heater_section_points(cfg)
        # sweep the heater cross-section around the victim centre.
        return _helper_annulus_points(r, z, w, d)
    # the monitor PD averages a disk at mid film height.
    if obs == "monitor_pd":
        return _helper_disk_points(d, cfg.pd_radius_um, cfg.helper_film_thickness_um / 2)
    # the temperature sensor averages a disk at mid film height.
    if obs == "temp_sensor":
        return _helper_disk_points(d, cfg.sensor_radius_um, cfg.helper_film_thickness_um / 2)
    raise KeyError(obs)


# Distance between sites a and b, um, from their offsets to the ring centre (b None - the ring centre itself).
def _helper_site_distance(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - site offsets from the ring centre - type ThermalConfig
    a: str,  # a = site a (1) - site name in site_offsets_um - type str
    b: str | None,  # b = site b (1) - site name in site_offsets_um, or None for the ring centre - type str | None
) -> (
    float  # return = d (um) - distance between the two sites - type float scalar
):
    oa = np.array(cfg.site_offsets_um[a], float)
    # None places the second site at the ring centre, the origin of the offsets.
    ob = np.zeros(2) if b is None else np.array(cfg.site_offsets_um[b], float)
    # Euclidean distance between the two offsets.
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
    def helper_row_index(
        self: ModelSet,  # self = model (mixed units) - FEM with its source columns and observer rows - type ModelSet
        key: tuple,  # key = row key (mixed units) - ("self", ...) or ("cross", observer, d_um) - type tuple
    ) -> (
        int  # return = row (1) - index of the key's row in C - type int scalar
    ):
        return self.keys.index(key)


# Model A - one ring at the origin with the sources heater, waveguide_absorption and junction.
# mw - the mode weight (source and own-ring observer).
# mw_coarse - its coarse copy (victim-ring observers).
# cross_r - centre distances of the cross rows, um.
# t_k - material temperature, K (default cfg.t_k).
# bc - bottom boundary condition (default cfg.bottom_bc).
def assembly_ring_model(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - ring, stack and site geometry with material settings - type ThermalConfig
    scale: float,  # scale = scale (1) - mesh-convergence level - type float scalar
    mw: ModeWeight,  # mw = mode weight (mixed units) - source and own-ring observer weights - type ModeWeight
    mw_coarse: ModeWeight,  # mw_coarse = coarse mode weight (mixed units) - victim-ring observer weights - type ModeWeight
    cross_r: tuple = CROSS_R_UM,  # cross_r = d (um) - centre distances of the cross rows - type tuple of floats
    t_k: float | None = None,  # t_k = T (K) - material temperature, or None for cfg.t_k - type float | None
    bc: str | None = None,  # bc = bottom condition (1) - "robin" or "dirichlet", or None for cfg.bottom_bc - type str | None
) -> (
    ModelSet  # return = model (mixed units) - ring FEM with heater, absorption and junction columns and observer rows - type ModelSet
):
    rects = assembly_ring_geometry(cfg)
    # junction heat - the slab within contact_offset of the rib edges (same material, split regions)
    R, w, ts, contact_um = cfg.radius_um, cfg.helper_rib_width_um, cfg.helper_slab_thickness_um, cfg.contact_offset_um
    rects += [Rect("jslab_in", R - w / 2 - contact_um, R - w / 2, 0.0, ts, "si_slab", 2),
              Rect("jslab_out", R + w / 2, R + w / 2 + contact_um, 0.0, ts, "si_slab", 2)]
    spec = assembly_mesh_spec(cfg, rects, scale, "ring")
    p, t, reg = assembly_axisym_mesh(rects, spec)
    fem = AxisymFEM(p, t, reg, rects, physics_material_table(cfg, t_k), cfg.helper_substrate_bottom_um, bc or cfg.bottom_bc,
                    cfg.h_bottom_w_per_m2_k)
    # the heater column spreads 1 W over every heater region.
    heater_regions = {r.name: 1.0 for r in rects if r.name.startswith("heater")}
    b_heater = fem.assembly_region_vector(heater_regions)
    # absorption heat follows w_src times r, the axisymmetric volume element.
    b_absorption = fem.assembly_point_vector(np.vstack([mw.r, mw.z]), mw.w_src * mw.r)
    # junction heat density ~ 1/t^2 (t - local Si thickness) - the lateral current I through a section of thickness t has J ~ I/t, so the Joule density J^2 rho ~ 1/t^2
    b_junction = fem.assembly_region_vector({"jslab_in": 1.0 / cfg.helper_slab_thickness_um ** 2,
                                    "jslab_out": 1.0 / cfg.helper_slab_thickness_um ** 2,
                                    "rib": 1.0 / cfg.helper_film_thickness_um ** 2})
    B = np.column_stack([fem.helper_restrict_free_dofs(b) for b in (b_heater, b_absorption, b_junction)])
    # own-ring rows - the ring observer weighted by w_obs times r, then the heater average.
    keys, rows = [], []
    rows.append(fem.assembly_point_vector(np.vstack([mw.r, mw.z]), mw.w_obs * mw.r))
    keys.append(("self", "ring_mode_weighted"))
    rows.append(fem.assembly_region_vector(heater_regions))
    keys.append(("self", "heater_resistor"))
    # own-ring PD and sensor rows sit at their site offsets from the ring centre.
    for o in ("monitor_pd", "temp_sensor"):
        rows.append(fem.assembly_point_vector(*helper_observer_points(cfg, o, _helper_site_distance(cfg, o, None), mw_coarse)))
        keys.append(("self", o))
    for d in cross_r:
        # cross rows observe every observer type at each centre distance.
        for o in OBSERVERS:
            rows.append(fem.assembly_point_vector(*helper_observer_points(cfg, o, d, mw_coarse)))
            keys.append(("cross", o, float(d)))
    C = np.vstack([fem.helper_restrict_free_dofs(r) for r in rows])
    # record the mesh size for the sidecar.
    info = {"nodes": int(fem.mesh.nvertices), "elements": int(fem.mesh.nelements), "dofs": int(fem.n),
            "scale": scale, "h_core_um": spec.h_core * scale, "element": "P2 triangle, axisymmetric"}
    return ModelSet("ring", fem, list(RING_SOURCES), B, keys, C, info)


# Model B - the driver and aggressor disks at the origin, in the plain stack.
# the aggressor column heats the whole disk of aggressor_radius_um (the inner "drv" disk and the outer "agg" annulus).
# Its own-site rows sit at the site distances of site_offsets_um.
def assembly_site_model(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - stack and site geometry with material settings - type ThermalConfig
    scale: float,  # scale = scale (1) - mesh-convergence level - type float scalar
    mw_coarse: ModeWeight,  # mw_coarse = coarse mode weight (mixed units) - victim-ring observer weights - type ModeWeight
    cross_r: tuple = CROSS_R_UM,  # cross_r = d (um) - centre distances of the cross rows - type tuple of floats
    t_k: float | None = None,  # t_k = T (K) - material temperature, or None for cfg.t_k - type float | None
    bc: str | None = None,  # bc = bottom condition (1) - "robin" or "dirichlet", or None for cfg.bottom_bc - type str | None
) -> (
    ModelSet  # return = model (mixed units) - site FEM with driver and aggressor columns and observer rows - type ModelSet
):
    rects = assembly_site_geometry(cfg)
    spec = assembly_mesh_spec(cfg, rects, scale, "site")
    p, t, reg = assembly_axisym_mesh(rects, spec)
    fem = AxisymFEM(p, t, reg, rects, physics_material_table(cfg, t_k), cfg.helper_substrate_bottom_um, bc or cfg.bottom_bc,
                    cfg.h_bottom_w_per_m2_k)
    # the driver heats the inner disk and the aggressor the whole disk.
    b_drv = fem.assembly_region_vector({"drv": 1.0})
    b_agg = fem.assembly_region_vector({"drv": 1.0, "agg": 1.0})
    B = np.column_stack([fem.helper_restrict_free_dofs(b_drv), fem.helper_restrict_free_dofs(b_agg)])
    keys, rows = [], []
    # own-site rows of each site source.
    for src in SITE_SOURCES:
        for o in OBSERVERS:
            # ring observers sit at the ring centre, the PD and sensor at their own site offsets.
            other = None if o in ("ring_mode_weighted", "heater_resistor") else o
            d = _helper_site_distance(cfg, src, other)
            rows.append(fem.assembly_point_vector(*helper_observer_points(cfg, o, d, mw_coarse)))
            keys.append(("self", src, o))
    for d in cross_r:
        # cross rows observe every observer type at each centre distance.
        for o in OBSERVERS:
            rows.append(fem.assembly_point_vector(*helper_observer_points(cfg, o, d, mw_coarse)))
            keys.append(("cross", o, float(d)))
    C = np.vstack([fem.helper_restrict_free_dofs(r) for r in rows])
    info = {"nodes": int(fem.mesh.nvertices), "elements": int(fem.mesh.nelements), "dofs": int(fem.n),
            "scale": scale, "element": "P2 triangle, axisymmetric"}
    return ModelSet("site", fem, list(SITE_SOURCES), B, keys, C, info)


# return (source index, observer index, distance, row, column) for each valid model pair.
# source and observer indices use SOURCES and OBSERVERS.
# distance is in um, or None for a self pair.
# row indexes C and column indexes B.
# site self rows apply only to their named source.
def helper_pair_list(
    ms: ModelSet,  # ms = model (mixed units) - FEM with its source columns and observer row keys - type ModelSet
) -> (
    list  # return = pairs (mixed units) - (source index, observer index, distance um or None, row, column) - type list of tuples
):
    pairs = []
    # pair each source column with every row key.
    for column, src in enumerate(ms.sources):
        source_index = SOURCES.index(src)
        for row, key in enumerate(ms.keys):
            # a self row has no distance.
            if key[0] == "self":
                # a site self row belongs only to its named source.
                if ms.name == "site" and key[1] != src:
                    continue
                observer_index = OBSERVERS.index(key[-1])
                pairs.append((source_index, observer_index, None, row, column))
            else:
                # a cross row carries its observer and distance in the key.
                pairs.append((source_index, OBSERVERS.index(key[1]), key[2], row, column))
    return pairs
