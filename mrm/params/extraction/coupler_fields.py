# Calculate coupling between a ring and its bus from the optical fields on an assumed cross-section.
# The extraction command in coupling.py uses these calculations to build wavelength and gap tables.
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from mrm.params.extraction import common, modes
from mrm.units import T0_K


# numerical settings of one coupler extraction (saved in the sidecar).
@dataclass
class CmtSettings:
    quick: bool = False
    mesh_scale: float = 1.5         # FEM mesh scale of the isolated-mode solves (h_core = 10 nm x scale)
    dx_um: float = 0.005            # overlap grid step of the bus x and of y, um
    du_um: float = 0.0025           # ring grid step in u = r - R, um
    dz_um: float = 0.04             # step along the propagation direction z, um
    gaps_nm: tuple = (60, 80, 100, 120, 140, 160, 180, 200, 250, 300, 350, 400, 450, 500, 600, 700)   # gap table, nm
    lam_table_nm: tuple = (1270.0, 1290.0, 1300.0, 1310.0, 1320.0, 1330.0, 1350.0)   # wavelength table, nm
    dlam_nm: float = 10.0           # wavelength step of the dispersion d ln K^2 / d lambda, nm
    method_b: bool = True           # run method B (supermodes)
    meep2d: bool = True             # run method C (the 2-D Meep validation)
    meep_res: tuple = (30, 45, 60)  # Meep 2-D resolutions, px/um
    meep2d_json: str | None = None  # stored Meep 2-D rows (from --meep2d-only) to use instead of new runs
    jac: bool = True                # compute the geometry Jacobian

    # Return a short coupling study for checking the extraction code with four gaps and three wavelengths.
    @classmethod
    def assembly_quick_settings(
        cls: type[CmtSettings],  # cls = settings type (1) - study settings class to construct - type type[CmtSettings]
    ) -> (
        CmtSettings  # return = settings (mixed units) - coarse study settings for fast verification - type CmtSettings
    ):
        # Coarse sampling keeps the verification run short. Use the full study for production estimates.
        return cls(quick=True, mesh_scale=3.0, dx_um=0.01, du_um=0.005, dz_um=0.04, gaps_nm=(100, 200, 300, 400),
                   lam_table_nm=(1300.0, 1310.0, 1320.0), method_b=False, meep2d=False, jac=False)


# field sampling


# power-normalized isolated-guide fields on a structured grid.
# E and eta0 H each contain three arrays of shape (n_y, n_u).
# bus components are (x, y, z).
# ring components are (r, y, phi), with u = r - R.
# `power_grid` checks normalization after sampling.
# coordinates use um.
@dataclass
class Sampled:
    kind: str                  # "bus" (x, y, z) or "ring" (r - R, y, phi)
    u: np.ndarray              # x (bus) or u = r - R (ring) node coordinates
    y: np.ndarray
    E: tuple                   # (E_1, E_2, E_3) arrays (n_y, n_u) - bus (Ex, Ey, Ez) - ring (Er, Ey, Ephi)
    H: tuple
    beta: complex              # bus - beta - ring - nu / R
    R: float | None
    eps: np.ndarray            # the structure's own eps on the grid (n_y, n_u)
    n_eff: complex
    power_grid: float          # 1/2 Re int (E x H*) . s on the grid after normalization (should be ~1)
    dy: float = 0.0            # y cell height (1 for the per-unit-height 2-D model)


# (E_x, E_y, E_s) of a FEM mode at the points (px, py) (um) — the transverse (Nedelec) and longitudinal (Lagrange) parts of the solution vector, evaluated on their own bases.
def _helper_interpolate_mode_fields(
    m: common.ModeSol,
    px: np.ndarray,
    py: np.ndarray,
):
    basis = m.basis
    (basis_t, idx_t), (basis_z, idx_z) = list(zip(basis.split_bases(), basis.split_indices()))
    points = np.vstack([px.ravel(), py.ravel()])
    n_points = points.shape[1]
    transverse = basis_t.probes(points) @ m.x[idx_t]
    longitudinal = basis_z.probes(points) @ m.x[idx_z]
    return (
        transverse[:n_points],
        transverse[n_points:],
        longitudinal,
    )


# sample a FEM mode on a structured grid (u nodes x y nodes, um), power-normalized.
# `kind` is "bus" (u = x) or "ring" (u = r - R).
# H comes from Maxwell's curl equation, by finite differences of the sampled E (E_s is continuous, and only derivatives of tangential components are used).
# the fields are scaled
# so that 1/2 Re int (E x H*) .
# s dA = 1 with the exact FEM power integral.
# `power_grid` is the same integral on
# the grid (a check, about 1).
# `eps_fn(U, Y)` gives the structure's own permittivity on the grid.
def packing_sampled_mode_fields(
    m: common.ModeSol,
    kind: str,
    u: np.ndarray,
    y: np.ndarray,
    eps_fn,
) -> Sampled:
    k0 = m.physics_vacuum_wavenumber
    beta = m.physics_propagation_constant
    R = m.radius_um if kind == "ring" else None
    U, Y = np.meshgrid(u, y)
    Ex, Ey, Es = (a.reshape(U.shape) for a in _helper_interpolate_mode_fields(m, U, Y))
    du = u[1] - u[0]
    dy = y[1] - y[0]
    dEs_du = np.gradient(Es, du, axis=1)
    dEs_dy = np.gradient(Es, dy, axis=0)
    dEy_du = np.gradient(Ey, du, axis=1)
    dEx_dy = np.gradient(Ex, dy, axis=0)
    rho = (1.0 + U / R) if R else np.ones_like(U)
    # transformed-frame eta0 H (mu' = diag(rho, rho, 1/rho) for the exact bend - 1 for straight)
    Hx = 1j / (k0 * rho) * (dEs_dy + 1j * beta * Ey)
    Hy = 1j / (k0 * rho) * (-1j * beta * Ex - dEs_du)
    Hs = 1j * rho / k0 * (dEy_du - dEx_dy)
    E3, H3 = Es / rho, Hs / rho                       # physical E_phi, H_phi (= E_z, H_z for the bus)
    eps = eps_fn(U, Y)
    # normalize - 1/2 Re int (E x H*).s dA = 1 using the FEM integral (exact quadrature)
    power = 0.5 * m.physics_power(None)
    norm = 1.0 / math.sqrt(power)
    E = (Ex * norm, Ey * norm, E3 * norm)
    H = (Hx * norm, Hy * norm, H3 * norm)
    power_grid = 0.5 * float(np.real(np.sum(E[0] * np.conj(H[1]) - E[1] * np.conj(H[0]))) * du * dy)
    return Sampled(kind, u, y, E, H, beta, R, eps, m.n_eff, power_grid, dy)


# geometry maps


# geometry of one coupler (lengths in um) and the material indices.
# the methods give the permittivity of each guide alone on any grid that you pass (physics_background_permittivity, physics_bus_permittivity, physics_ring_permittivity_local).
@dataclass
class CouplerGeom:
    xs: common.XSec
    R: float                   # ring centreline radius (um)
    w_r: float                 # ring width (um)
    w_b: float                 # bus width (um)
    n: dict                    # indices by material
    core_y: tuple              # (y0, y1) of the rib above the slab (strip - (0, t))
    two_d: bool = False        # 2-D model - cores span all y

    # background permittivity of both structures (BOX, slab, cladding) as a function of y.
    def physics_background_permittivity(
        self: CouplerGeom,
        Y,
    ):
        if self.two_d:
            return np.full_like(Y, self.n["clad"] ** 2, dtype=float)
        permittivity = np.where(Y < 0.0, self.n["box"] ** 2, self.n["clad"] ** 2)
        slab_um = self.xs.slab_nm * 1e-3
        if slab_um > 0:
            permittivity = np.where((Y >= 0.0) & (Y < slab_um), self.n["si"] ** 2, permittivity)
        return permittivity

    # true at the heights y of the rib core (all y in the 2-D model).
    def helper_core_height_mask(
        self: CouplerGeom,
        Y,
    ):
        if self.two_d:
            return np.ones_like(Y, dtype=bool)
        return (Y >= self.core_y[0]) & (Y <= self.core_y[1])

    # permittivity of the bus structure alone (bus core centred at x = 0).
    def physics_bus_permittivity(
        self: CouplerGeom,
        X,
        Y,
    ):
        background = self.physics_background_permittivity(Y)
        return np.where((np.abs(X) < self.w_b / 2) & self.helper_core_height_mask(Y), self.n["si"] ** 2, background)

    # permittivity of the ring structure alone, in the ring's local coordinate u = r - R.
    def physics_ring_permittivity_local(
        self: CouplerGeom,
        U,
        Y,
    ):
        background = self.physics_background_permittivity(Y)
        return np.where((np.abs(U) < self.w_r / 2) & self.helper_core_height_mask(Y), self.n["si"] ** 2, background)


# the CouplerGeom of a cross-section at ring radius R (um), with the indices at (lam_um, t_k) unless `n`.
def assembly_coupler_geometry(
    xs: common.XSec,
    R: float,
    lam_um: float,
    t_k: float,
    n: dict | None = None,
) -> CouplerGeom:
    n = n or common.physics_material_indices(xs, lam_um, t_k)
    film_um, slab_um = xs.film_nm * 1e-3, xs.slab_nm * 1e-3
    return CouplerGeom(xs, R, xs.width_nm * 1e-3, xs.width_nm * 1e-3, n, (slab_um, film_um))


# method A - overlap CMT with exact fields


# method A for one gap (um) — integrate P c' = -j K c along z, and return the 2x2 transfer matrix.
# the bus runs along z at x = 0.
# the ring centre is at x = -D.
# at each plane z, the ring's sampled fields are interpolated to the bus grid in the ring's local coordinates (u = r - R, angle theta), rotated into (x, y, z) and given their phase exp(-j nu theta).
# P and K are integrated over the plane, and c' = -j P^-1 K c is stepped with the matrix exponential.
# returns K^2 = |kappa_bus->ring|^2, t^2, the complex coefficients, the power balance
# (power_out_over_in, about 1), the grid value of the ring's own power at z = 0 (ring_self_power_z0_grid, about 1 — a check of P_rr = 1) and the first-order kappa.
# `return_profile` adds P and K against z.
def physics_coupling_from_field_overlap(
    bus: Sampled,
    ring: Sampled,
    g: CouplerGeom,
    gap_um: float,
    *,
    dz: float = 0.04,
    z_max: float | None = None,
    x_pad: float = 1.1,
    return_profile: bool = False,
) -> dict:
    k0 = float(np.real(bus.beta / bus.n_eff))            # 2 pi / lambda
    R, wr, wb = g.R, g.w_r, g.w_b
    D = R + wr / 2 + gap_um + wb / 2                     # ring centre at x = -D
    x_bus = bus.u
    # x window (um, bus centre at x = 0) - from 0.7 um past the ring centreline at z = 0 (toward the ring centre - for a 400 nm ring that is 0.5 um past its inner edge) to x_pad on the outer side of the bus
    in_window = (x_bus >= -(wr / 2 + gap_um + wb / 2) - 0.7) & (x_bus <= x_pad)
    x = x_bus[in_window]
    dx = x[1] - x[0]
    y = bus.y
    dy = bus.dy
    Eb = [a[:, in_window] for a in bus.E]
    Hb = [a[:, in_window] for a in bus.H]
    X1, Y1 = np.meshgrid(x, y)
    core_y_mask = g.helper_core_height_mask(Y1)
    eps_bg = g.physics_background_permittivity(Y1)
    d_eps = g.n["si"] ** 2 - eps_bg                          # Delta eps of a rib core at each y
    bus_core = (np.abs(X1) < wb / 2) & core_y_mask
    nu = ring.beta * R
    if z_max is None:
        z_max = min(0.8 * R, math.sqrt(2.0 * (R + wr / 2) * 1.4))   # gap grows by 1.4 um at the ends
    zs = np.arange(-z_max, z_max + dz / 2, dz)
    # ring sample - interpolate D_r = eps E_r (continuous across the sidewalls), E_y, E_phi, H in u at each x
    u_ring = ring.u
    eps_ring = ring.eps
    Dr = ring.E[0] * eps_ring
    ring_fields = [Dr, ring.E[1], ring.E[2], ring.H[0], ring.H[1], ring.H[2]]
    Ps, Ks = [], []
    ring_power_grid = []                    # P_rr integrated on the grid at each z (a check of P_rr = 1)
    profile = []
    for z in zs:
        x_from_centre = x + D
        r = np.sqrt(x_from_centre ** 2 + z ** 2)
        theta = np.arctan2(z, x_from_centre)
        u_at_x = r - R
        in_ring_grid = (u_at_x > u_ring[0]) & (u_at_x < u_ring[-1])
        j = np.clip(np.searchsorted(u_ring, u_at_x) - 1, 0, len(u_ring) - 2)
        w_hi = np.where(in_ring_grid, (u_at_x - u_ring[j]) / (u_ring[1] - u_ring[0]), 0.0)
        mask = in_ring_grid.astype(float)

        # Linear interpolation of a ring field (n_y, n_u) in u to the bus x cells (0 outside the ring grid).
        def helper_interpolate_ring_field(
            F,
        ):
            return (F[:, j] * (1 - w_hi) + F[:, j + 1] * w_hi) * mask
        Dr_, Ey_, Ep_, Hr_, Hy_, Hp_ = (helper_interpolate_ring_field(F) for F in ring_fields)
        # ring core coverage of each x cell at this z (exact 1-D overlap) and the field inside the core
        rin, rout = R - wr / 2, R + wr / 2
        if abs(z) < rin:
            xin, xout = math.sqrt(rin ** 2 - z ** 2) - D, math.sqrt(rout ** 2 - z ** 2) - D
        else:
            xin, xout = -1e9, math.sqrt(max(rout ** 2 - z ** 2, 0.0)) - D
        core_cover = np.clip((np.minimum(x + dx / 2, xout) - np.maximum(x - dx / 2, xin)) / dx, 0.0, 1.0)
        eps_loc = np.where((np.abs(u_at_x)[None, :] < wr / 2) & core_y_mask, g.n["si"] ** 2, eps_bg)
        Er_ = Dr_ / eps_loc
        Er_in = Dr_ / g.n["si"] ** 2                 # E_r as seen inside the core (for the K integrals over it)
        # rotate (r, y, phi) -> (x, y, z) and add the ring's azimuthal phase - the bus gets exp(-j beta z)
        c, s = np.cos(theta)[None, :], np.sin(theta)[None, :]
        phase = np.exp(-1j * nu * theta)[None, :]
        Erx = (Er_ * c - Ep_ * s) * phase
        Ery = Ey_ * phase
        Erz = (Er_ * s + Ep_ * c) * phase
        Erx_in = (Er_in * c - Ep_ * s) * phase
        Erz_in = (Er_in * s + Ep_ * c) * phase
        Hrx = (Hr_ * c - Hp_ * s) * phase
        Hry = Hy_ * phase
        phase_bus = np.exp(-1j * bus.beta * z)
        Ebx, Eby, Ebz = (a * phase_bus for a in Eb)
        Hbx, Hby = Hb[0] * phase_bus, Hb[1] * phase_bus
        dA = dx * dy

        def physics_cross_power_overlap(
            Ej,
            Hj,
            Ei,
            Hi,
        ):
            # 1/4 int (Ej* x Hi + Ei x Hj*) .
            # z
            return 0.25 * np.sum(np.conj(Ej[0]) * Hi[1] - np.conj(Ej[1]) * Hi[0]
                                 + Ei[0] * np.conj(Hj[1]) - Ei[1] * np.conj(Hj[0])) * dA
        Prr = physics_cross_power_overlap((Erx, Ery), (Hrx, Hry), (Erx, Ery), (Hrx, Hry))
        Pbr = physics_cross_power_overlap((Ebx, Eby), (Hbx, Hby), (Erx, Ery), (Hrx, Hry))     # j = b, i = r
        Prb = physics_cross_power_overlap((Erx, Ery), (Hrx, Hry), (Ebx, Eby), (Hbx, Hby))
        # K_ji = (k0/4) int (eps - eps_i) E_j* .
        # E_i dA - eps - eps_i is the core of the OTHER guide (eta0-scaled H)
        ring_core = core_cover[None, :] * core_y_mask
        wring = d_eps * ring_core
        wbus = d_eps * bus_core
        dotb_rin = np.conj(Ebx) * Erx_in + np.conj(Eby) * Ery + np.conj(Ebz) * Erz_in
        Kbb = 0.25 * k0 * np.sum(wring * (np.abs(Ebx) ** 2 + np.abs(Eby) ** 2 + np.abs(Ebz) ** 2)) * dA
        Krr = 0.25 * k0 * np.sum(wbus * (np.abs(Erx) ** 2 + np.abs(Ery) ** 2 + np.abs(Erz) ** 2)) * dA
        Kbr = 0.25 * k0 * np.sum(wbus * (np.conj(Ebx) * Erx + np.conj(Eby) * Ery + np.conj(Ebz) * Erz)) * dA
        Krb = 0.25 * k0 * np.sum(wring * np.conj(dotb_rin)) * dA
        # P_bb = P_rr = 1 exactly - both isolated modes are power normalized and the near-side half plane z = const
        # carries all of the ring's power (its flow lines are circles about the ring centre).
        # only the cross powers and the K's are integrated - the window holds every region where both fields are non-negligible.
        # ring_power_grid keeps the grid value of P_rr to check that assumption.
        ring_power_grid.append(Prr)
        Ps.append(np.array([[1.0, Pbr], [Prb, 1.0]]))
        Ks.append(np.array([[Kbb, Kbr], [Krb, Krr]]))
        if return_profile:
            profile.append({"z": float(z), "Pbr": complex(Pbr), "Kbr": complex(Kbr), "Krb": complex(Krb),
                            "Kbb": complex(Kbb), "Krr": complex(Krr), "Prr": complex(Prr)})
    Ps, Ks = np.array(Ps), np.array(Ks)
    # c' = -j P^-1 K c, midpoint exponential steps
    gens = np.array([-1j * np.linalg.solve(P, K) for P, K in zip(Ps, Ks)])
    T = np.eye(2, dtype=complex)
    for k in range(len(zs) - 1):
        T = expm(0.5 * (gens[k] + gens[k + 1]) * dz) @ T
    # amplitudes are coefficients of the full fields - at +-z_max the guides are uncoupled
    t_b, k_br = T[0, 0], T[1, 0]          # bus input - bus out, ring out
    k_rb, t_r = T[0, 1], T[1, 1]          # ring input
    P_end = Ps[-1]
    c_out = T @ np.array([1, 0])
    p_out = float(np.real(np.conj(c_out) @ P_end @ c_out))
    out = {"gap_nm": gap_um * 1e3, "kappa2": float(abs(k_br) ** 2), "t2": float(abs(t_b) ** 2),
           "t_bus": complex(t_b), "kappa_bus_to_ring": complex(k_br),
           "kappa_ring_to_bus": complex(k_rb), "t_ring": complex(t_r), "power_out_over_in": p_out,
           # the grid P_rr at the plane nearest z = 0 (about 1 when the x window holds the ring mode)
           "ring_self_power_z0_grid": float(np.real(ring_power_grid[int(np.argmin(np.abs(zs)))])),
           "residual_overlap_end": float(abs(P_end[0, 1])), "z_max_um": z_max, "dz_um": dz,
           "first_order_kappa": complex(-1j * np.trapezoid(np.array([K[1, 0] for K in Ks]), zs))}
    if return_profile:
        out["profile"] = profile
    return out


# method B - curved-gap supermode CMT


# kappa(g) = pi (n_even - n_odd) / lambda (1/um) from the FEM supermodes of two parallel straight guides.
# the two guides share the slab.
# one row per gap in `gaps_um` (um) — the even and odd n_eff and kappa.
def physics_coupling_from_supermodes(
    ex: modes.Extractor,
    xs: common.XSec,
    lam_um: float,
    t_k: float,
    gaps_um,
    scale: float,
) -> list:
    rows = []
    n = common.physics_material_indices(xs, lam_um, t_k)
    w = xs.width_nm * 1e-3
    for g in gaps_um:
        xc = (w + g) / 2
        dom = common.Domain(-xc - w / 2 - 1.6, xc + w / 2 + 1.6, -1.5 if xs.below_box == "sio2" else -1.0, 1.5)
        mesh = common.assembly_mesh(xs, dom, common.MeshSpec(scale=scale), guides=[(-xc, xs.width_nm), (xc, xs.width_nm)])
        problem = common.FemProblem(mesh)
        solutions = problem.solver_modes(n, lam_um, num_modes=6, n_guess=getattr(ex, "_neff_guess", None) or 2.5)
        te_modes = [m for m in solutions if m.physics_te_fraction() > 0.5
              and (m.physics_power_fraction("core0") + m.physics_power_fraction("core1")) > 0.3]
        te_modes.sort(key=lambda m: -np.real(m.n_eff))
        n_even, n_odd = float(np.real(te_modes[0].n_eff)), float(np.real(te_modes[1].n_eff))
        rows.append({"gap_nm": g * 1e3, "n_even": n_even, "n_odd": n_odd,
                    "kappa_per_um": math.pi * (n_even - n_odd) / lam_um})
    return rows


# method B for one gap (um) — the supermode kappa(g(z)) along the curved gap, with the phase mismatch.
# ln kappa(g) is fitted to second order in g over `kap_rows`.
# the gap along z is g(z) = g0 + R_o - sqrt(R_o^2 - z^2), and the phase mismatch is Delta(z) = nu asin(z / r_phase) - beta_bus z, with the bent mode referenced to `phase_ref` (the ring centreline by default).
# the coupled equations are stepped with the matrix exponential.
# returns K^2, the complex t's, and K^2 = sin^2(int kappa dz) without the mismatch.
def physics_integrated_supermode_coupling(
    kap_rows: list,
    R: float,
    w: float,
    gap_um: float,
    n_bus: float,
    n_ring_bent: float,
    lam_um: float,
    *,
    phase_ref: str = "centreline",
    dz: float = 0.01,
    z_max: float | None = None,
) -> dict:
    g_tab = np.array([r["gap_nm"] for r in kap_rows]) * 1e-3
    ln_kappa = np.log(np.array([r["kappa_per_um"] for r in kap_rows]))
    poly = np.polyfit(g_tab, ln_kappa, 2)
    k0 = 2 * math.pi / lam_um
    r_outer = R + w / 2
    nu = n_ring_bent * k0 * R
    beta_bus = n_bus * k0
    if z_max is None:
        z_max = min(5.0, 0.8 * R)
    zs = np.arange(-z_max, z_max + dz / 2, dz)
    gap_z = gap_um + r_outer - np.sqrt(r_outer ** 2 - zs ** 2)
    kappa_z = np.exp(np.polyval(poly, gap_z))
    r_phase = {"centreline": R, "outer_edge": r_outer, "gap_centre": r_outer + gap_um / 2}[phase_ref]
    phi_r = nu * np.arcsin(np.clip(zs / r_phase, -1, 1)) * (R / R)
    delta = phi_r - beta_bus * zs
    T = np.eye(2, dtype=complex)
    for k in range(len(zs) - 1):
        km = 0.5 * (kappa_z[k] + kappa_z[k + 1])
        dm = 0.5 * (delta[k] + delta[k + 1])
        M = np.array([[0, -1j * km * np.exp(-1j * dm)], [-1j * km * np.exp(1j * dm), 0]])
        T = expm(M * dz) @ T
    return {"gap_nm": gap_um * 1e3, "kappa2": float(abs(T[1, 0]) ** 2), "t_bus": complex(T[0, 0]),
            "t_ring": complex(T[1, 1]), "phase_ref": phase_ref,
            "kappa2_no_mismatch": float(math.sin(np.trapezoid(kappa_z, zs)) ** 2)}


# per-lambda modes


# cache sampled bus and ring fields for method A at a fixed radius in um.
# `cache_sampled_fields` returns fields and geometry.
# `physics_overlap_coupling` uses them for one gap.
# the cache holds up to seven entries, then resets on the next new entry.
class CouplerModel:

    def __init__(
        self: CouplerModel,
        xs: common.XSec,
        R: float,
        st: CmtSettings,
        t_k: float | None = None,
    ) -> None:
        self.xs, self.R, self.settings = xs, R, st
        self.t_k = (common.T_REF_C + T0_K) if t_k is None else t_k
        self.ex = modes.Extractor(xs, modes.Settings(mesh_scale=st.mesh_scale))
        self._cache = {}

    # (bus, ring, geometry) at lam_um (um) for the cross-section (or a changed `xs`).
    # up to 7 are cached.
    def cache_sampled_fields(
        self: CouplerModel,
        lam_um: float,
        xs: common.XSec | None = None,
    ):
        xs = xs or self.xs
        key = (lam_um, xs.width_nm, xs.film_nm, xs.slab_nm)
        if key in self._cache:
            return self._cache[key]
        g = assembly_coupler_geometry(xs, self.R, lam_um, self.t_k)
        bus_mode = self.ex.solver_mode(lam=lam_um, xs=xs)
        ring_mode = self.ex.solver_mode(lam=lam_um, xs=xs, R=self.R)
        st = self.settings
        y = np.arange(-0.6 + st.dx_um / 2, 0.8, st.dx_um)      # cell centres - interfaces on cell boundaries
        w = xs.width_nm * 1e-3
        x_bus = np.arange(-1.95 + st.dx_um / 2, 1.2, st.dx_um)       # inside the FEM window [-2, 2]
        bus = packing_sampled_mode_fields(bus_mode, "bus", x_bus, y, g.physics_bus_permittivity)
        u_ring = np.arange(-w / 2 - 0.4 + st.du_um / 2, 1.7, st.du_um)
        ring = packing_sampled_mode_fields(ring_mode, "ring", u_ring, y, g.physics_ring_permittivity_local)
        self._cache = {key: (bus, ring, g)} if len(self._cache) > 6 else {**self._cache, key: (bus, ring, g)}
        return (
            bus,
            ring,
            g,
        )

    # `physics_coupling_from_field_overlap` at lam_um (um) and gap_nm (nm).
    def physics_overlap_coupling(
        self: CouplerModel,
        lam_um: float,
        gap_nm: float,
        xs: common.XSec | None = None,
        **kw,
    ) -> dict:
        bus, ring, g = self.cache_sampled_fields(lam_um, xs)
        return physics_coupling_from_field_overlap(bus, ring, g, gap_nm * 1e-3, dz=self.settings.dz_um, **kw)
