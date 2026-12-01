# Check the finite-element result against the solution for a layered material.
from __future__ import annotations

import numpy as np

from mrm.params.extraction.heat_study.artifacts import io_update_sidecar
from mrm.params.extraction.heat_study.device import ThermalConfig, assembly_default_config, io_log_progress, physics_material_table
from mrm.params.extraction.heat_study.diffusion import AxisymFEM
from mrm.params.extraction.heat_study.mesh import Rect, _assembly_stack_rects, helper_classify_points
from mrm.params.extraction.heat_study.observations import _helper_annulus_points
from mrm.params.extraction.heat_study.results import io_write_comparison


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
        self: LayeredAnalytic,
        layers,
        bottom: str = "dirichlet",
        h=None,
    ) -> None:
        self.layers = [tuple(map(float, L)) for L in layers]
        self.bottom = bottom
        self.h = h
        self.z_if = np.concatenate([[0.0], np.cumsum([L[0] for L in self.layers])])

    # Sub-layers between all interfaces and the requested planes - (z0, z1, k_r, k_z, rho_c).
    def _helper_split(
        self: LayeredAnalytic,
        planes,
    ):
        zs = np.unique(np.concatenate([self.z_if, np.asarray(planes, float)]))
        out = []
        for z0, z1 in zip(zs[:-1], zs[1:]):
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
    def physics_green_response(
        self: LayeredAnalytic,
        xi,
        s,
        z_s,
        z_o,
    ):
        zs, sub = self._helper_split([z_s, z_o])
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
        self: LayeredAnalytic,
        s,
        src,
        obs,
        d: float = 0.0,
        n_gauss=4,
        xi_max=None,
    ):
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
        w = self.physics_annulus_transform(xi, *src[:2]) * self.physics_annulus_transform(xi, *obs[:2]) * j0(xi * d) * xi / (2 * np.pi)
        gx, gw = np.polynomial.legendre.leggauss(n_gauss)
        zs_pts = src[2] + (gx + 1) / 2 * (src[3] - src[2])
        zo_pts = obs[2] + (gx + 1) / 2 * (obs[3] - obs[2])
        G = np.zeros(xi.shape, complex)
        for zs_, ws_ in zip(zs_pts, gw / 2):
            for zo_, wo_ in zip(zo_pts, gw / 2):
                G += ws_ * wo_ * self.physics_green_response(xi, s, zs_, zo_)
        return complex(np.trapezoid(w * G, xi))


# a laterally uniform stack (a continuous film layer) for the FEM-vs-analytic check.
# robin False - a Dirichlet bottom under a 200 um substrate and a die radius of 600 um.
def assembly_layered_check_config(
    robin: bool,
):
    cfg = assembly_default_config("inring_noundercut", 160.0)
    if not robin:
        cfg.bottom_bc, cfg.sub_um, cfg.die_side_mm = "dirichlet", 200.0, 600.0 * np.sqrt(np.pi) / 1e3
    return cfg


# Rects of the layered check - the plain stack, a continuous Si film, the source annulus "src" (the rib) and an observer annulus "htr" 2-3 um inside it.
def _assembly_layered_rects(
    cfg: ThermalConfig,
):
    Rd = cfg.helper_die_radius_um
    R, w, tf = cfg.radius_um, cfg.helper_rib_width_um, cfg.helper_film_thickness_um
    rects = _assembly_stack_rects(cfg, keepout_r=None)
    rects += [Rect("film", 0.0, Rd, 0.0, tf, "si_film", 1),
              Rect("src", R - w / 2, R + w / 2, 0.0, tf, "si_film", 2),
              Rect("htr", R - w / 2 - 3.0, R - w / 2 - 2.0, 0.0, tf, "si_film", 2)]
    return rects


# 1-D nodes through every break point, spacing h_fn(x) inside each interval (stretched to fit exactly).
def _assembly_graded_nodes(
    breaks,
    h_fn,
):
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
def assembly_layered_tensor_mesh(
    cfg: ThermalConfig,
    rects,
    scale: float,
):
    from skfem import MeshTri
    R, w, tf = cfg.radius_um, cfg.helper_rib_width_um, cfg.helper_film_thickness_um
    r_lo, r_hi = R - w / 2 - 3.2, R + w / 2 + 0.2
    h0r = 0.04 * scale

    def helper_radial_spacing(x):
        dist = max(r_lo - x, x - r_hi, 0.0)
        return min(h0r + 0.15 * dist, 0.02 * cfg.helper_die_radius_um + 1.0)
    rb = [0.0, cfg.helper_die_radius_um] + [rect.r0 for rect in rects] + [rect.r1 for rect in rects]
    rn = _assembly_graded_nodes([x for x in rb if 0 <= x <= cfg.helper_die_radius_um], helper_radial_spacing)
    h0z = 0.02 * scale

    def helper_vertical_spacing(x):
        dist = max(-x, x - tf, 0.0)
        return min(h0z + 0.25 * dist, 25.0)
    zb = [rect.z0 for rect in rects] + [rect.z1 for rect in rects]
    zn = _assembly_graded_nodes(zb, helper_vertical_spacing)
    m = MeshTri.init_tensor(rn, zn)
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
    fams,
    films,
    opts,
    out,
) -> dict:
    results = {}
    f_list = [0.0, 10.0, 1e3, 1e4, 1e5, 1e6, 1e7] if not opts.quick else [0.0, 1e4, 1e6]
    dists = [0.0, 20.0, 50.0, 100.0, 300.0] if not opts.quick else [0.0, 50.0]
    scales = (2.0, 1.0, 0.5) if not opts.quick else (2.0,)
    for case in ("dirichlet_sub200", "robin_sub775"):
        robin = case.startswith("robin")
        cfg = assembly_layered_check_config(robin)
        mats = physics_material_table(cfg)
        layers = []
        for (th, m) in [(cfg.sub_um, "si_sub"), (cfg.box_um, "box"), (cfg.helper_film_thickness_um, "si_film"),
                        (cfg.clad_um - cfg.helper_film_thickness_um, "clad"), (cfg.beol_lo_um, "beol_lo"),
                        (cfg.beol_hi_um, "beol_hi"), (cfg.pass_um, "pass")]:
            layers.append((th * 1e-6, *mats[m]))
        analytic = LayeredAnalytic(layers, "dirichlet" if not robin else "robin", cfg.h_bottom_w_per_m2_k)
        z0 = (cfg.sub_um + cfg.box_um) * 1e-6
        R, w, tf = cfg.radius_um * 1e-6, cfg.helper_rib_width_um * 1e-6, cfg.helper_film_thickness_um * 1e-6
        src = (R - w / 2, R + w / 2, z0, z0 + tf)
        htr = (R - w / 2 - 3e-6, R - w / 2 - 2e-6, z0, z0 + tf)
        rects = _assembly_layered_rects(cfg)
        fem_vals, dofs = {}, {}
        for sc in scales:
            p, t, reg = assembly_layered_tensor_mesh(cfg, rects, sc)
            fem = AxisymFEM(p, t, reg, rects, mats, cfg.helper_substrate_bottom_um, cfg.bottom_bc, cfg.h_bottom_w_per_m2_k)
            B = fem.helper_restrict_free_dofs(fem.assembly_region_vector({"src": 1.0}))[:, None]
            rows = [fem.assembly_region_vector({"src": 1.0}), fem.assembly_region_vector({"htr": 1.0})]
            r_c = cfg.radius_um - cfg.helper_rib_width_um / 2 + (np.arange(8) + 0.5) / 8 * cfg.helper_rib_width_um
            z_c = (np.arange(4) + 0.5) / 4 * cfg.helper_film_thickness_um
            rr, zz = np.meshgrid(r_c, z_c, indexing="ij")
            for d in dists[1:]:
                pts, wts = _helper_annulus_points(rr.ravel(), zz.ravel(), np.ones(rr.size), d, nphi=64)
                rows.append(fem.assembly_point_vector(pts, wts))      # area weights r dr dphi (in _helper_annulus_points)
            C = np.vstack([fem.helper_restrict_free_dofs(r) for r in rows])
            fem_vals[sc] = fem.solver_frequency_response(B, C, f_list)[:, 0, :]
            dofs[sc] = int(fem.n)
            io_log_progress(f"analytic check {case}: FEM scale {sc} done ({fem.n} dofs)")
        recs = []
        Hf = fem_vals[scales[-1]]
        for k, f in enumerate(f_list):
            if robin and f < 100.0:
                continue
            s = 2j * np.pi * f
            for i, (nm, obs, d) in enumerate([("self", src, 0.0), ("heater_annulus", htr, 0.0)]
                                            + [(f"victim@{int(dd)}um", src, dd * 1e-6) for dd in dists[1:]]):
                Ha = analytic.physics_transfer_response(s, src, obs, d=d)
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
        io_log_progress(f"analytic check {case}: max rel err {results[case]['max_rel_err']:.2e}, "
            f"max err / self DC {results[case]['max_err_of_self_dc']:.2e}")
    payload = {"method": "FEM (structured interface-aligned P2 mesh) vs exact layered Hankel-Laplace solution "
                         "(LayeredAnalytic); laterally uniform stack with a continuous 160 nm Si film; annular volume "
                         "source in the film; observers: the same annulus, an annulus 2-3 um inside, victim annuli "
                         "at distance d", "results": results}
    for fam in fams:
        for film in films:
            io_update_sidecar(fam, film, "crosscheck_analytic", payload, out)
    io_write_comparison(out, "crosscheck_analytic", payload)
    return {k: {kk: vv for kk, vv in v.items() if kk != "records"} for k, v in results.items()}
