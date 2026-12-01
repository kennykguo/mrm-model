# Check the finite-element result against the solution for a layered material.
from __future__ import annotations

from collections.abc import Callable
from functools import partial
import pathlib
import numpy as np

from mrm.params.extraction.heat_study.artifacts import io_update_sidecar
from mrm.params.extraction.heat_study.device import ThermalConfig, assembly_default_config, io_log_progress, physics_material_table
from mrm.params.extraction.heat_study.diffusion import AxisymFEM
from mrm.params.extraction.heat_study.mesh import Rect, _assembly_stack_rects, helper_classify_points
from mrm.params.extraction.heat_study.observations import _helper_annulus_points
from mrm.params.extraction.heat_study.results import io_write_comparison
from mrm.params.extraction.heat_study.settings import RunOptions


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
    def __init__(
        self: LayeredAnalytic,  # self = stack (SI units) - layered analytic model being built - type LayeredAnalytic
        layers: list,  # layers = layers (SI units) - (thickness m, k_r W/(m K), k_z W/(m K), rho_c J/(m^3 K)) from the bottom up - type list of 4-tuples
        bottom: str = "dirichlet",  # bottom = bottom condition (1) - "dirichlet" zero rise, any other value Robin - type str
        h: float | None = None,  # h = h (W/(m^2 K)) - Robin contact conductance, or None for a Dirichlet bottom - type float | None
    ) -> (
        None  # return = None - store the layers, bottom condition and interface heights - type None
    ):
        # store every layer value as a float.
        self.layers = [tuple(map(float, L)) for L in layers]
        self.bottom = bottom
        self.h = h
        # interface heights in m are the cumulative layer thicknesses from 0 at the bottom.
        self.z_if = np.concatenate([[0.0], np.cumsum([L[0] for L in self.layers])])

    # Sub-layers between all interfaces and the requested planes - (z0, z1, k_r, k_z, rho_c).
    # axes - Z = interface and plane heights.
    def _helper_split(
        self: LayeredAnalytic,  # self = stack (SI units) - layered model with its interface heights - type LayeredAnalytic
        planes: list,  # planes = z (m) - heights from the stack bottom to add as sub-layer boundaries - type list of float
    ) -> tuple[
        np.ndarray,  # return[0] = zs (m) - sorted unique interface and plane heights - type float ndarray, shape (Z,)
        list,  # return[1] = sub-layers (SI units) - (z0 m, z1 m, k_r, k_z, rho_c) between consecutive heights - type list of 5-tuples
    ]:
        # every interface and requested plane becomes a boundary.
        zs = np.unique(np.concatenate([self.z_if, np.asarray(planes, float)]))
        out = []
        # give each sub-layer the properties of the layer that contains it.
        for z0, z1 in zip(zs[:-1], zs[1:]):
            # the layer containing the sub-layer midpoint, capped at the top layer.
            i = min(np.searchsorted(self.z_if, 0.5 * (z0 + z1)) - 1, len(self.layers) - 1)
            _, kr, kz, rc = self.layers[i]
            out.append((z0, z1, kr, kz, rc))
        return (
            zs,
            out,
        )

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
    # axes - X = radial wavenumbers.
    def physics_green_response(
        self: LayeredAnalytic,  # self = stack (SI units) - layered model with its layers and bottom condition - type LayeredAnalytic
        xi: np.ndarray,  # xi = xi (1/m) - radial wavenumbers - type float ndarray, shape (X,)
        s: complex,  # s = s (1/s) - Laplace frequency - type complex scalar
        z_s: float,  # z_s = z_s (m) - source height from the stack bottom - type float scalar
        z_o: float,  # z_o = z_o (m) - observer height from the stack bottom - type float scalar
    ) -> (
        np.ndarray  # return = theta (K m^2/W) - Hankel-domain temperature at z_o per unit source at z_s - type complex ndarray, shape (X,)
    ):
        zs, sub = self._helper_split([z_s, z_o])
        # n is the number of sub-layers.
        n = len(sub)
        # gamma = sqrt((k_r xi^2 + s rho_c) / k_z) in each sub-layer, in 1/m.
        gamma = [np.sqrt((kr * xi ** 2 + s * rc) / kz + 0j) for (_, _, kr, kz, rc) in sub]
        # characteristic admittance Y_c = k_z gamma.
        y_c = [kz * gg for (_, _, _, kz, _), gg in zip(sub, gamma)]
        # tanh(gamma d) with d = z1 - z0 the sub-layer thickness.
        tanh_gd = [np.tanh(gg * (z1 - z0)) for (z0, z1, *_), gg in zip(sub, gamma)]
        # admittance looking down at each plane zs[i].
        # at the bottom - infinite (T = 0) or h (Robin)
        y_down = [None] * (n + 1)
        if self.bottom == "dirichlet":
            # a zero-rise bottom is an infinite admittance, represented by 1e30.
            y_down[0] = np.full(xi.shape, 1e30 + 0j)
        else:
            # a Robin bottom loads the stack with the contact conductance h.
            y_down[0] = np.full(xi.shape, self.h + 0j)
        # carry the downward admittance up through each sub-layer.
        for i in range(n):
            y_load = y_down[i]
            # Y_in = Y_c (Y_L + Y_c tanh(gamma d)) / (Y_c + Y_L tanh(gamma d)).
            y_down[i + 1] = y_c[i] * (y_load + y_c[i] * tanh_gd[i]) / (y_c[i] + y_load * tanh_gd[i])
        # admittance looking up at each plane zs[i].
        # the top is adiabatic (zero admittance)
        y_up = [None] * (n + 1)
        y_up[n] = np.zeros(xi.shape, complex)
        # carry the upward admittance down through each sub-layer.
        for i in range(n - 1, -1, -1):
            # the load Y_L is the upward admittance at the plane above this sub-layer.
            y_load = y_up[i + 1]
            # Y_in = Y_c (Y_L + Y_c tanh(gamma d)) / (Y_c + Y_L tanh(gamma d)).
            y_up[i] = y_c[i] * (y_load + y_c[i] * tanh_gd[i]) / (y_c[i] + y_load * tanh_gd[i])
        # i_s is the plane index nearest the source height.
        i_s = int(np.argmin(np.abs(zs - z_s)))
        # i_o is the plane index nearest the observer height.
        i_o = int(np.argmin(np.abs(zs - z_o)))
        # the source sees both admittances in parallel - theta(z_s) = 1/(Y_down + Y_up).
        theta = 1.0 / (y_down[i_s] + y_up[i_s])
        # cosh(gamma d) with Re(gamma d) clipped at 600 against overflow (the temperature there is ~0 anyway)
        if i_o > i_s:
            # an observer above the source - propagate up through the sub-layers between them.
            for i in range(i_s, i_o):
                # cosh(gamma d) of this sub-layer with the real part clipped at 600.
                cosh_gd = np.cosh(np.minimum(gamma[i].real * (zs[i + 1] - zs[i]), 600)
                                  + 1j * gamma[i].imag * (zs[i + 1] - zs[i]))
                # multiply by sech(gamma d) / (1 + (Y_L/Y_c) tanh(gamma d)) with the upward load Y_L.
                theta = theta / (cosh_gd * (1 + y_up[i + 1] / y_c[i] * tanh_gd[i]))
        elif i_o < i_s:
            # an observer below the source - propagate down through the sub-layers between them.
            for i in range(i_s - 1, i_o - 1, -1):
                # cosh(gamma d) of this sub-layer with the real part clipped at 600.
                cosh_gd = np.cosh(np.minimum(gamma[i].real * (zs[i + 1] - zs[i]), 600)
                                  + 1j * gamma[i].imag * (zs[i + 1] - zs[i]))
                # multiply by sech(gamma d) / (1 + (Y_L/Y_c) tanh(gamma d)) with the downward load Y_L.
                theta = theta / (cosh_gd * (1 + y_down[i] / y_c[i] * tanh_gd[i]))
        return theta

    # return the normalized Hankel transform of a uniform annulus a1 < r < a2.
    # radii a1 and a2 are in m.
    # xi is in 1/m.
    # a1 <= 0 selects a disk.
    # the transform tends to one at zero.
    # for an annulus, O(xi) = 2 (a2 J1(xi a2) - a1 J1(xi a1)) / (xi (a2^2 - a1^2)).
    @staticmethod
    def physics_annulus_transform(
        xi: np.ndarray | float,  # xi = xi (1/m) - nonnegative radial wavenumbers - type float scalar or array of any shape
        a1: float,  # a1 = a_inner (m) - inner radius of the uniformly weighted area - type float scalar
        a2: float,  # a2 = a_outer (m) - outer radius of the uniformly weighted area - type float scalar
    ) -> np.ndarray | float:  # return = O (1) - area average of the radial Bessel function - type float scalar or array with the input shape
        from scipy.special import j1
        # x is the evaluation wavenumber (1/m), floored near zero to recover the unit limit without dividing by zero.
        x = np.maximum(xi, 1e-30)
        # a disk has no inner boundary to subtract from the radial integral.
        if a1 <= 0:
            # integrating r J0(x r) over a disk gives a2 J1(x a2)/x before area normalization.
            return 2 * a2 * j1(x * a2) / (x * a2 ** 2)
        # subtract the inner disk integral from the outer one and divide by the annular area.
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
    def physics_transfer_response(
        self: LayeredAnalytic,  # self = stack (SI units) - layered model with its layers and bottom condition - type LayeredAnalytic
        s: complex,  # s = s (1/s) - Laplace frequency, 0 for DC - type complex scalar
        src: tuple,  # src = source annulus (m) - (inner radius, outer radius, bottom height, top height) - type 4-tuple of float
        obs: tuple,  # obs = observer annulus (m) - (inner radius, outer radius, bottom height, top height) - type 4-tuple of float
        d: float = 0.0,  # d = d (m) - centre distance of the observer annulus from the source axis - type float scalar
        n_gauss: int = 4,  # n_gauss = n_gauss (1) - Gauss-Legendre points per height average - type int scalar
        xi_max: float | None = None,  # xi_max = xi_max (1/m) - wavenumber cutoff, or None for 60 over the thinner height span - type float | None
    ) -> (
        complex  # return = H(s) (K/W) - source-to-observer volume-average transfer function - type complex scalar
    ):
        from scipy.special import j0
        # a_max is the largest of the two outer radii and the distance, in m.
        a_max = max(src[1], obs[1], d)
        # t_min is the thinner of the source and observer height spans, in m.
        t_min = min(src[3] - src[2], obs[3] - obs[2])
        # without a given cutoff, use 60 / t_min, the film-thickness cutoff.
        xi_max = xi_max or 60.0 / max(t_min, 1e-9)
        # gap is the edge-to-edge distance of the two annuli, in m.
        gap = d - (src[1] + obs[1])
        if gap > 0:     # separated annuli - spatial detail finer than gap/200 does not reach the observer
            # cap the cutoff at 200 / gap.
            xi_max = min(xi_max, 200.0 / gap)
        # the linear step dxi in 1/m is pi / 20 over the summed outer radii and distance.
        dxi = np.pi / (20.0 * (src[1] + obs[1] + d))
        # linear points up to the smaller of xi_max and 400 over the narrower annulus width.
        n_lin = int(min(xi_max, 400.0 / (min(src[1] - src[0], obs[1] - obs[0]) + 1e-12)) / dxi) + 1
        # cap the linear grid at 400000 points.
        n_lin = min(n_lin, 400000)
        # log lead-in (the stack-depth scale 1/L sets the low-xi shape), then a linear grid that resolves the Bessel oscillations, then a log tail up to the film-thickness cutoff
        x0 = 1e-3 / self.z_if[-1]
        # xi is the wavenumber grid in 1/m - 600 log points, n_lin linear points and 2000 log points.
        xi = np.concatenate([np.geomspace(x0, dxi, 600, endpoint=False), np.linspace(dxi, n_lin * dxi, n_lin),
                             np.geomspace(n_lin * dxi * 1.001, max(xi_max, n_lin * dxi * 1.01), 2000)])
        # w is the radial weight O_src O_obs J0(xi d) xi / (2 pi).
        w = self.physics_annulus_transform(xi, *src[:2]) * self.physics_annulus_transform(xi, *obs[:2]) * j0(xi * d) * xi / (2 * np.pi)
        # Gauss-Legendre nodes gx and weights gw on [-1, 1].
        gx, gw = np.polynomial.legendre.leggauss(n_gauss)
        # map the nodes onto the source height span.
        zs_pts = src[2] + (gx + 1) / 2 * (src[3] - src[2])
        # map the nodes onto the observer height span.
        zo_pts = obs[2] + (gx + 1) / 2 * (obs[3] - obs[2])
        # G is the Green response averaged over source and observer heights.
        G = np.zeros(xi.shape, complex)
        # average over source heights with weights gw / 2, which sum to one.
        for zs_, ws_ in zip(zs_pts, gw / 2):
            # average over observer heights with the same rule.
            for zo_, wo_ in zip(zo_pts, gw / 2):
                # add the weighted Green response of this height pair.
                G += ws_ * wo_ * self.physics_green_response(xi, s, zs_, zo_)
        # H(s) = integral of w G over xi by the trapezoid rule.
        return complex(np.trapezoid(w * G, xi))


# a laterally uniform stack (a continuous film layer) for the FEM-vs-analytic check.
# robin False - a Dirichlet bottom under a 200 um substrate and a die radius of 600 um.
def assembly_layered_check_config(
    robin: bool,  # robin = Robin flag (1) - True keeps the default Robin bottom, False selects the Dirichlet stack - type bool
) -> (
    ThermalConfig  # return = cfg (mixed units) - inring_noundercut 160 nm configuration of the layered check - type ThermalConfig
):
    cfg = assembly_default_config("inring_noundercut", 160.0)
    # robin False selects the Dirichlet stack.
    if not robin:
        # a 200 um substrate and a die of equal area to a 600 um radius disk, side = 600 sqrt(pi) um in mm.
        cfg.bottom_bc, cfg.sub_um, cfg.die_side_mm = "dirichlet", 200.0, 600.0 * np.sqrt(np.pi) / 1e3
    return cfg


# Rects of the layered check - the plain stack, a continuous Si film, the source annulus "src" (the rib) and an observer annulus "htr" 2-3 um inside it.
def _assembly_layered_rects(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - stack thicknesses, die size, ring radius and rib width - type ThermalConfig
) -> (
    list[Rect]  # return = rects (um) - stack rectangles, the film, src and htr - type list of Rect
):
    # Rd is the die radius, R the ring radius, w the rib width and tf the film thickness, all in um.
    Rd = cfg.helper_die_radius_um
    R, w, tf = cfg.radius_um, cfg.helper_rib_width_um, cfg.helper_film_thickness_um
    rects = _assembly_stack_rects(cfg, keepout_r=None)
    # the film spans the die, src is the rib and htr lies 2-3 um inside the rib inner edge.
    rects += [Rect("film", 0.0, Rd, 0.0, tf, "si_film", 1),
              Rect("src", R - w / 2, R + w / 2, 0.0, tf, "si_film", 2),
              Rect("htr", R - w / 2 - 3.0, R - w / 2 - 2.0, 0.0, tf, "si_film", 2)]
    return rects


# 1-D nodes through every break point, spacing h_fn(x) inside each interval (stretched to fit exactly).
# axes - X = output nodes.
def _assembly_graded_nodes(
    breaks: list,  # breaks = x_break (um) - positions every node set must contain - type list of float
    h_fn: Callable[[float], float],  # h_fn = h(x) (um) - positive node spacing at position x - type Callable[[float], float]
) -> (
    np.ndarray  # return = x (um) - sorted unique nodes rounded to 1e-9 um - type float ndarray, shape (X,)
):
    breaks = np.unique(np.asarray(breaks, float))
    out = [breaks[0]]
    # fill each interval between consecutive break points.
    for a, b in zip(breaks[:-1], breaks[1:]):
        xs = [a]
        # step by h_fn until the nodes pass b.
        while xs[-1] < b:
            # the next node is one local spacing beyond the last.
            xs.append(xs[-1] + h_fn(xs[-1]))
        # n is the number of steps, at least one.
        n = max(len(xs) - 1, 1)
        # drop the last step when it overshoots b by more than half a step.
        if len(xs) > 2 and (xs[-1] - b) > 0.5 * (xs[-1] - xs[-2]):
            # one step fewer, still at least one.
            n = max(n - 1, 1)
        # keep the first n + 1 nodes when more were made.
        xs = np.asarray(xs[:n + 1]) if len(xs) > n else np.asarray(xs)
        # u is each node's fraction of the stepped span, or uniform when the span has zero length.
        u = (xs - a) / (xs[-1] - a) if xs[-1] > a else np.linspace(0, 1, n + 1)
        # stretch the fractions onto [a, b] so the last node lands exactly on b.
        out.extend(list(a + (b - a) * u[1:]))
    # round to 1e-9 um so that coincident nodes merge.
    return np.unique(np.round(np.array(out), 9))


# radial spacing in um at radius x - h0r in the window, growing 0.15 um per um outside it, capped at 2 % of the die radius + 1 um.
def _helper_radial_spacing(
    r_lo: float,  # r_lo = r_lo (um) - inner radius of the finest-spacing window - type float scalar
    r_hi: float,  # r_hi = r_hi (um) - outer radius of the finest-spacing window - type float scalar
    h0r: float,  # h0r = h0_r (um) - radial spacing inside the window - type float scalar
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - configuration that supplies the die radius - type ThermalConfig
    x: float,  # x = r (um) - radius of the current node - type float scalar
) -> (
    float  # return = h_r (um) - radial node spacing at x - type float scalar
):
    # dist is the distance outside the window, 0 inside it.
    dist = max(r_lo - x, x - r_hi, 0.0)
    # grow linearly with the distance up to the cap.
    return min(h0r + 0.15 * dist, 0.02 * cfg.helper_die_radius_um + 1.0)


# vertical spacing in um at height x - h0z in the film, growing 0.25 um per um outside it, capped at 25 um.
def _helper_vertical_spacing(
    h0z: float,  # h0z = h0_z (um) - vertical spacing inside the film - type float scalar
    tf: float,  # tf = t_film (um) - film thickness, the top of the finest-spacing window - type float scalar
    x: float,  # x = z (um) - height of the current node from the BOX top - type float scalar
) -> (
    float  # return = h_z (um) - vertical node spacing at x - type float scalar
):
    # dist is the distance outside the film, 0 inside it.
    dist = max(-x, x - tf, 0.0)
    # grow linearly with the distance up to the cap.
    return min(h0z + 0.25 * dist, 25.0)


# Structured, interface-aligned P2-ready triangle mesh for the layered check (independent of gmsh).
# axes - N = mesh nodes, E = triangles.
def assembly_layered_tensor_mesh(
    cfg: ThermalConfig,  # cfg = cfg (mixed units) - ring radius, rib width, film thickness and die radius - type ThermalConfig
    rects: list[Rect],  # rects = rects (um) - layered-check rectangles whose edges become mesh lines - type list of Rect
    scale: float,  # scale = mesh scale (1) - multiplier of the finest radial and vertical spacing - type float scalar
) -> tuple[
    np.ndarray,  # return[0] = p (um) - node coordinates (r, z) - type float ndarray, shape (2, N)
    np.ndarray,  # return[1] = t (1) - node indices of each triangle - type int ndarray, shape (3, E)
    np.ndarray,  # return[2] = region (1) - index into rects of each triangle - type int ndarray, shape (E,)
]:
    from skfem import MeshTri
    # R is the ring radius, w the rib width and tf the film thickness, all in um.
    R, w, tf = cfg.radius_um, cfg.helper_rib_width_um, cfg.helper_film_thickness_um
    # the finest radial spacing covers 3.2 um inside the rib to 0.2 um outside it, holding src and htr.
    r_lo, r_hi = R - w / 2 - 3.2, R + w / 2 + 0.2
    h0r = 0.04 * scale
    # radial break points - the axis, the die edge and every rectangle edge.
    rb = [0.0, cfg.helper_die_radius_um] + [rect.r0 for rect in rects] + [rect.r1 for rect in rects]
    rn = _assembly_graded_nodes([x for x in rb if 0 <= x <= cfg.helper_die_radius_um],
                                partial(_helper_radial_spacing, r_lo, r_hi, h0r, cfg))
    h0z = 0.02 * scale
    # vertical break points - every rectangle edge.
    zb = [rect.z0 for rect in rects] + [rect.z1 for rect in rects]
    zn = _assembly_graded_nodes(zb, partial(_helper_vertical_spacing, h0z, tf))
    # m is the tensor-product triangle mesh of the radial and vertical nodes.
    m = MeshTri.init_tensor(rn, zn)
    # classify each triangle by the rectangle containing its centroid.
    cen = m.p[:, m.t].mean(axis=1)
    return (
        m.p,
        m.t,
        helper_classify_points(rects, cen[0], cen[1]),
    )


# check the axisymmetric FEM against the exact layered solution at DC and in frequency.
# use a structured mesh aligned with the interfaces to make this check independent of gmsh.
# compare the Dirichlet stack at every listed frequency.
# compare the Robin stack only at f >= 100 Hz, where the finite die edge has little effect relative to the laterally infinite analytic stack.
def io_stage_analytic(
    fams: list,  # fams = families (1) - heater-family names whose sidecars receive the check - type list of str
    films: list,  # films = t_film (nm) - film thicknesses whose sidecars receive the check - type list of int
    opts: RunOptions,  # opts = settings (mixed units) - study settings, of which only quick is read - type RunOptions
    out: pathlib.Path,  # out = directory (1) - artefact directory - type pathlib.Path
) -> (
    dict  # return = summary (mixed units) - maximum relative errors and FEM DOFs of each case, without the records - type dict
):
    results = {}
    # a quick run checks three frequencies in Hz.
    f_list = [0.0, 10.0, 1e3, 1e4, 1e5, 1e6, 1e7] if not opts.quick else [0.0, 1e4, 1e6]
    # a quick run checks one victim distance in um.
    dists = [0.0, 20.0, 50.0, 100.0, 300.0] if not opts.quick else [0.0, 50.0]
    # a quick run uses one mesh scale.
    scales = (2.0, 1.0, 0.5) if not opts.quick else (2.0,)
    # check the Dirichlet stack and the Robin stack.
    for case in ("dirichlet_sub200", "robin_sub775"):
        robin = case.startswith("robin")
        cfg = assembly_layered_check_config(robin)
        mats = physics_material_table(cfg)
        layers = []
        # analytic layers from the bottom up - substrate, BOX, film, cladding above the film, two BEOL levels and passivation.
        for (th, m) in [(cfg.sub_um, "si_sub"), (cfg.box_um, "box"), (cfg.helper_film_thickness_um, "si_film"),
                        (cfg.clad_um - cfg.helper_film_thickness_um, "clad"), (cfg.beol_lo_um, "beol_lo"),
                        (cfg.beol_hi_um, "beol_hi"), (cfg.pass_um, "pass")]:
            # thickness from um to m, then (k_r, k_z, rho_c) of the material.
            layers.append((th * 1e-6, *mats[m]))
        # the analytic stack takes the bottom condition of this case.
        analytic = LayeredAnalytic(layers, "dirichlet" if not robin else "robin", cfg.h_bottom_w_per_m2_k)
        # z0 is the film bottom above the stack bottom, in m.
        z0 = (cfg.sub_um + cfg.box_um) * 1e-6
        # R is the ring radius, w the rib width and tf the film thickness, converted to m.
        R, w, tf = cfg.radius_um * 1e-6, cfg.helper_rib_width_um * 1e-6, cfg.helper_film_thickness_um * 1e-6
        # src is the rib annulus and htr the annulus 2-3 um inside it, both through the film.
        src = (R - w / 2, R + w / 2, z0, z0 + tf)
        htr = (R - w / 2 - 3e-6, R - w / 2 - 2e-6, z0, z0 + tf)
        rects = _assembly_layered_rects(cfg)
        fem_vals, dofs = {}, {}
        # solve the FEM on each mesh scale.
        for sc in scales:
            # p is the node coordinates, t is the triangles and reg the region of each triangle.
            p, t, reg = assembly_layered_tensor_mesh(cfg, rects, sc)
            fem = AxisymFEM(p, t, reg, rects, mats, cfg.helper_substrate_bottom_um, cfg.bottom_bc, cfg.h_bottom_w_per_m2_k)
            # B is the 1 W src source as one free-DOF column.
            B = fem.helper_restrict_free_dofs(fem.assembly_region_vector({"src": 1.0}))[:, None]
            rows = [fem.assembly_region_vector({"src": 1.0}), fem.assembly_region_vector({"htr": 1.0})]
            # victim cross-section points - an 8 x 4 grid of cell midpoints over the rib, in um.
            r_c = cfg.radius_um - cfg.helper_rib_width_um / 2 + (np.arange(8) + 0.5) / 8 * cfg.helper_rib_width_um
            z_c = (np.arange(4) + 0.5) / 4 * cfg.helper_film_thickness_um
            rr, zz = np.meshgrid(r_c, z_c, indexing="ij")
            # add a victim annulus observer at each nonzero distance.
            for d in dists[1:]:
                pts, wts = _helper_annulus_points(rr.ravel(), zz.ravel(), np.ones(rr.size), d, nphi=64)
                rows.append(fem.assembly_point_vector(pts, wts))      # area weights r dr dphi (in _helper_annulus_points)
            # C is the observer rows on the free DOFs.
            C = np.vstack([fem.helper_restrict_free_dofs(r) for r in rows])
            # keep the (observer, frequency) responses of the single source.
            fem_vals[sc] = fem.solver_frequency_response(B, C, f_list)[:, 0, :]
            dofs[sc] = int(fem.n)
            io_log_progress(f"analytic check {case}: FEM scale {sc} done ({fem.n} dofs)")
        recs = []
        # compare the finest FEM level with the analytic solution.
        Hf = fem_vals[scales[-1]]
        # compare at each frequency.
        for k, f in enumerate(f_list):
            # skip Robin points below 100 Hz - only at f >= 100 Hz does the finite die edge have little effect relative to the infinite analytic stack.
            if robin and f < 100.0:
                continue
            # Laplace frequency s = 2 pi j f.
            s = 2j * np.pi * f
            # the observers in FEM row order - self, the heater annulus and the victims at d in m.
            for i, (nm, obs, d) in enumerate([("self", src, 0.0), ("heater_annulus", htr, 0.0)]
                                            + [(f"victim@{int(dd)}um", src, dd * 1e-6) for dd in dists[1:]]):
                Ha = analytic.physics_transfer_response(s, src, obs, d=d)
                # errors relative to the analytic value and to the FEM self DC gain.
                rec = {"case": case, "f_hz": f, "pair": nm, "analytic_k_per_w": [Ha.real, Ha.imag],
                       "fem_k_per_w": [Hf[i, k].real, Hf[i, k].imag],
                       "rel_err": float(abs(Hf[i, k] - Ha) / abs(Ha)),
                       "rel_err_of_self_dc": float(abs(Hf[i, k] - Ha) / abs(fem_vals[scales[-1]][0, 0]))}
                # with several levels, record the relative change from the previous mesh level.
                if len(scales) > 1:
                    # |H_previous - H_finest| / |H_finest|.
                    rec["fem_mesh_change"] = float(abs(fem_vals[scales[-2]][i, k] - Hf[i, k]) / abs(Hf[i, k]))
                recs.append(rec)
        # summarize the maximum errors over all records, and over the self and heater pairs.
        results[case] = {"max_rel_err": max(r["rel_err"] for r in recs),
                         "max_err_of_self_dc": max(r["rel_err_of_self_dc"] for r in recs),
                         "max_rel_err_self_and_heater": max(r["rel_err"] for r in recs if r["pair"] in
                                                            ("self", "heater_annulus")),
                         "fem_dofs": dofs, "records": recs}
        io_log_progress(f"analytic check {case}: max rel err {results[case]['max_rel_err']:.2e}, "
            f"max err / self DC {results[case]['max_err_of_self_dc']:.2e}")
    payload = {"method": "FEM (structured interface-aligned P2 mesh) vs exact layered Hankel-Laplace solution "
                         "(LayeredAnalytic); laterally uniform stack with a continuous 160 nm Si film; annular volume "
                         "source in the film; observers: the same annulus, an annulus 2-3 um inside, victim annuli "
                         "at distance d", "results": results}
    # record the check in the sidecar of every requested family.
    for fam in fams:
        # and every requested film.
        for film in films:
            io_update_sidecar(fam, film, "crosscheck_analytic", payload, out)
    io_write_comparison(out, "crosscheck_analytic", payload)
    # return the summary without the per-record list.
    return {k: {kk: vv for kk, vv in v.items() if kk != "records"} for k, v in results.items()}
