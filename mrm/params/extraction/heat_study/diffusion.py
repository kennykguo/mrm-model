# Assemble and solve heat diffusion in the axisymmetric mesh.
from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any
import numpy as np
import scipy.sparse.linalg as spla
from mrm.params.extraction import mor

from mrm.params.extraction.heat_study.device import PERMC
from mrm.params.extraction.heat_study.mesh import Rect


# repeat one value per element over the quadrature points of that element.
# axes - E = elements, Q = quadrature points per element.
def helper_repeat_per_quadrature_point(
    values: np.ndarray,  # values = a (input units) - one value per element - type float ndarray, shape (E,)
    nq: int,  # nq = Q (1) - quadrature points per element - type int scalar
) -> (
    np.ndarray  # return = a_q (input units) - the element value at each of its quadrature points - type float ndarray, shape (E, Q)
):
    # copy each element value into Q columns.
    return np.repeat(values[:, None], nq, axis=1)


# conduction weak form with the axisymmetric volume element 2 pi r dA.
def _physics_axisymmetric_conduction_form(
    u: Any,  # u = u (K) - trial temperature field at the quadrature points - type skfem DiscreteField
    v: Any,  # v = v (1) - test function at the quadrature points - type skfem DiscreteField
    w: Any,  # w = w (mixed units) - quadrature coordinates x in um and the kr and kz conductivities - type skfem FormExtraParams
) -> (
    Any  # return = integrand (mixed units) - conduction integrand at each quadrature point, before the 1e-6 unit factor - type skfem integrand
):
    # 2 pi r (k_r du/dr dv/dr + k_z du/dz dv/dz) per unit area.
    return 2 * np.pi * w.x[0] * (w.kr * u.grad[0] * v.grad[0] + w.kz * u.grad[1] * v.grad[1])


# heat-capacity weak form with the axisymmetric volume element 2 pi r dA.
def _physics_axisymmetric_capacity_form(
    u: Any,  # u = u (K) - trial temperature field at the quadrature points - type skfem DiscreteField
    v: Any,  # v = v (1) - test function at the quadrature points - type skfem DiscreteField
    w: Any,  # w = w (mixed units) - quadrature coordinates x in um and the rc heat capacity - type skfem FormExtraParams
) -> (
    Any  # return = integrand (mixed units) - heat-capacity integrand at each quadrature point, before the 1e-18 unit factor - type skfem integrand
):
    # 2 pi r rho_c u v per unit area.
    return 2 * np.pi * w.x[0] * w.rc * u * v


# Robin boundary weak form on the bottom facets with the axisymmetric area element 2 pi r ds.
def _physics_axisymmetric_robin_form(
    h_bottom: float,  # h_bottom = h (W/(m^2 K)) - bottom contact conductance - type float scalar
    u: Any,  # u = u (K) - trial temperature field on the bottom facets - type skfem DiscreteField
    v: Any,  # v = v (1) - test function on the bottom facets - type skfem DiscreteField
    w: Any,  # w = w (um) - facet quadrature coordinates x - type skfem FormExtraParams
) -> (
    Any  # return = integrand (mixed units) - contact-conductance integrand at each facet quadrature point, h converted for areas in um^2 - type skfem integrand
):
    return 2 * np.pi * w.x[0] * h_bottom * 1e-12 * u * v      # h in W/(m^2 K), area in um^2


# region load weak form with the axisymmetric volume element 2 pi r dA.
def _physics_axisymmetric_region_load_form(
    v: Any,  # v = v (1) - test function at the quadrature points - type skfem DiscreteField
    w: Any,  # w = w (mixed units) - quadrature coordinates x in um and the density d - type skfem FormExtraParams
) -> (
    Any  # return = integrand (mixed units) - region load integrand at each quadrature point - type skfem integrand
):
    # 2 pi r d v per unit area.
    return 2 * np.pi * w.x[0] * w.d * v


# mark the facet midpoints that lie on the substrate bottom z = z_bot.
# axes - F = facets.
def _helper_axisymmetric_bottom_facet(
    z_bot: float,  # z_bot = z_bot (um) - height of the substrate bottom - type float scalar
    x: np.ndarray,  # x = x (um) - facet midpoint coordinates (r, z) - type float ndarray, shape (2, F)
) -> (
    np.ndarray  # return = on_bottom (1) - True where the facet midpoint lies at z_bot - type bool ndarray, shape (F,)
):
    # use an absolute tolerance so translating the mesh cannot change which faces touch the sink.
    return np.isclose(x[1], z_bot, rtol=0.0, atol=1e-9)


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

    # build the basis, assemble K and M and remove fixed-temperature DOFs.
    # axes - N = mesh nodes, E = triangles.
    def __init__(
        self: AxisymFEM,  # self = fem (mixed units) - axisymmetric heat model being built - type AxisymFEM
        p: np.ndarray,  # p = p (um) - node coordinates (r, z) - type float ndarray, shape (2, N)
        t: np.ndarray,  # t = t (1) - counter-clockwise node indices of each triangle - type int ndarray, shape (3, E)
        region: np.ndarray,  # region = region (1) - index into rects of each triangle - type int ndarray, shape (E,)
        rects: list[Rect],  # rects = rects (um) - material rectangles named by region - type list of Rect
        mats: dict,  # mats = table (mixed units) - (k_r W/(m K), k_z W/(m K), rho_c J/(m^3 K)) keyed by material - type dict of 3-tuples
        z_bot: float,  # z_bot = z_bot (um) - height of the substrate bottom - type float scalar
        bc: str = "robin",  # bc = bottom condition (1) - "robin" contact conductance or "dirichlet" zero rise - type str
        h_bottom: float = 2e4,  # h_bottom = h (W/(m^2 K)) - bottom contact conductance for the Robin condition - type float scalar
        order: int = 2,  # order = order (1) - 2 for P2 triangles, any other value for P1 - type int scalar
    ) -> (
        None  # return = None - set the mesh, basis, free DOFs and the free-DOF K and M - type None
    ):
        from skfem import Basis, ElementTriP1, ElementTriP2, FacetBasis, MeshTri, BilinearForm

        # keep the mesh, the region of each triangle and the material table.
        self.mesh = MeshTri(np.ascontiguousarray(p), np.ascontiguousarray(t))
        self.region = np.asarray(region)
        self.rects = rects
        self.region_names = [r.name for r in rects]
        self.mats = mats
        # P2 triangles by default, P1 when order is not 2.
        elem = ElementTriP2() if order == 2 else ElementTriP1()
        self.basis = Basis(self.mesh, elem)
        nq = self.basis.quadrature[0].shape[1]
        # per-element k_r, k_z (W/(m K)) and rho c (J/(m^3 K)), repeated over the quadrature points
        kr = np.array([mats[rects[i].material][0] for i in self.region])
        kz = np.array([mats[rects[i].material][1] for i in self.region])
        rc = np.array([mats[rects[i].material][2] for i in self.region])

        # the forms are in um (2 pi r dA in um^3, gradients in 1/um) - 1e-6 and 1e-18 turn them into W/K and J/K
        K = BilinearForm(_physics_axisymmetric_conduction_form).assemble(
            self.basis, kr=helper_repeat_per_quadrature_point(kr, nq) * 1e-6,
            kz=helper_repeat_per_quadrature_point(kz, nq) * 1e-6)
        M = BilinearForm(_physics_axisymmetric_capacity_form).assemble(
            self.basis, rc=helper_repeat_per_quadrature_point(rc, nq) * 1e-18)
        # only the external bottom face exchanges heat with the sink.
        bottom = self.mesh.facets_satisfying(partial(_helper_axisymmetric_bottom_facet, z_bot), boundaries_only=True)
        self.bc = bc
        # a Robin bottom adds the contact conductance on the bottom facets and keeps every DOF free.
        if bc == "robin":
            fb = FacetBasis(self.mesh, elem, facets=bottom)
            # add the bottom contact conductance to K.
            K = K + BilinearForm(_physics_axisymmetric_robin_form).partial(h_bottom).assemble(fb)
            self.free = np.arange(self.basis.N)
        elif bc == "dirichlet":
            # a Dirichlet bottom fixes the rise to zero, so its DOFs leave the free set.
            D = self.basis.get_dofs(facets=bottom).all()
            self.free = np.setdiff1d(np.arange(self.basis.N), D)
        else:
            # no other bottom condition is defined.
            raise ValueError("bc must be robin or dirichlet")
        # keep the free rows and columns of K and M.
        self.K = K.tocsr()[self.free][:, self.free].tocsc()
        self.M = M.tocsr()[self.free][:, self.free].tocsc()
        self.n = self.free.size
        self._lu0 = None

    # functionals
    # Density per element from {region name: density} (0 outside the named regions).
    # axes - E = triangles.
    def _helper_elem_weights(
        self: AxisymFEM,  # self = fem (mixed units) - axisymmetric heat model with region names - type AxisymFEM
        regions: dict,  # regions = densities (1) - relative density keyed by region name - type dict of str to float
    ) -> (
        np.ndarray  # return = density (1) - relative density of each triangle, 0 outside the named regions - type float ndarray, shape (E,)
    ):
        dens = np.zeros(self.mesh.nelements)
        # set the density of every triangle in each named region.
        for name, d in regions.items():
            ids = [i for i, n in enumerate(self.region_names) if n == name]
            # every named region must exist in the geometry.
            if not ids:
                raise KeyError(f"no region {name!r}")
            dens[np.isin(self.region, ids)] = d
        return dens

    # return a full-DOF vector for the specified region densities, normalized to sum one.
    # used as a source column, the vector distributes 1 W.
    # used as an observer row, it gives the same volume-weighted temperature average.
    # restrict removes fixed-temperature DOFs before a solve.
    # axes - N_dof = all basis DOFs.
    def assembly_region_vector(
        self: AxisymFEM,  # self = fem (mixed units) - axisymmetric heat model - type AxisymFEM
        regions: dict,  # regions = densities (1) - relative density keyed by region name - type dict of str to float
    ) -> (
        np.ndarray  # return = b (1) - normalized region load vector summing to one - type float ndarray, shape (N_dof,)
    ):
        from skfem import LinearForm

        nq = self.basis.quadrature[0].shape[1]
        dens = np.repeat(self._helper_elem_weights(regions)[:, None], nq, axis=1)
        b = LinearForm(_physics_axisymmetric_region_load_form).assemble(self.basis, d=dens)
        # normalize to sum one, so a source column distributes 1 W.
        return b / b.sum()

    # Observer row of point weights - v_i = sum_p w_p phi_i(x_p), with the weights normalized to sum 1.
    # pts (2, N) - the points (r, z), um.
    # wts (N,) - positive weights.
    # returns the full-DOF vector.
    # axes - N = points, N_dof = all basis DOFs.
    def assembly_point_vector(
        self: AxisymFEM,  # self = fem (mixed units) - axisymmetric heat model - type AxisymFEM
        pts: np.ndarray,  # pts = x_p (um) - point coordinates (r, z) - type float ndarray, shape (2, N)
        wts: np.ndarray,  # wts = w_p (1) - positive point weights before normalization - type float ndarray, shape (N,)
    ) -> (
        np.ndarray  # return = v (1) - observer row v_i = sum_p w_p phi_i(x_p) - type float ndarray, shape (N_dof,)
    ):
        pts = np.asarray(pts, float)
        w = np.asarray(wts, float)
        # normalize the weights to sum 1.
        w = w / w.sum()
        v = np.zeros(self.basis.N)
        for i in range(0, pts.shape[1], 256):      # skfem's locator is O(points x candidates) - bound its memory
            P = self.basis.probes(pts[:, i:i + 256]).tocsr()
            # add sum_p w_p phi_i(x_p) for this batch of points.
            v += np.asarray(P.T @ w[i:i + 256]).ravel()
        return v

    # Full-DOF vectors (N,) or (N, m) -> free DOFs.
    # axes - N_dof = all basis DOFs, N_free = free DOFs, M_col = columns of a matrix input.
    def helper_restrict_free_dofs(
        self: AxisymFEM,  # self = fem (mixed units) - axisymmetric heat model with its free DOF indices - type AxisymFEM
        V: np.ndarray,  # V = V (input units) - full-DOF vector or matrix - type ndarray, shape (N_dof,) or (N_dof, M_col)
    ) -> (
        np.ndarray  # return = V_free (input units) - free-DOF rows of V - type ndarray, shape (N_free,) or (N_free, M_col)
    ):
        V = np.asarray(V)
        # a vector keeps its free entries and a matrix keeps its free rows.
        return V[self.free] if V.ndim == 1 else V[self.free, :]

    # solvers
    # exact DC gains C K^-1 B, (O, S) in K/W.
    # B (n, S) and C (O, n) are on the free DOFs.
    # the factorization of K is cached until `cache_release_dc_factorization`.
    # axes - N_free = free DOFs, S = source columns, O = observer rows.
    def solver_dc_gains(
        self: AxisymFEM,  # self = fem (mixed units) - axisymmetric heat model with K and its cached factorization - type AxisymFEM
        B: np.ndarray,  # B = B (1) - source columns, each distributing 1 W - type float ndarray, shape (N_free, S)
        C: np.ndarray,  # C = C (1) - observer rows, each a weighted temperature average - type float ndarray, shape (O, N_free)
    ) -> (
        np.ndarray  # return = H(0) (K/W) - exact DC gains C K^-1 B - type float ndarray, shape (O, S)
    ):
        # factor K once and reuse it until the cache is released.
        if self._lu0 is None:
            self._lu0 = spla.splu(self.K, permc_spec=PERMC)
        # X = K^-1 B is the steady rise per source column, observed through C.
        X = self._lu0.solve(np.asarray(B, float))
        return np.asarray(C @ X)

    # drop the cached DC factorization (memory).
    def cache_release_dc_factorization(
        self: AxisymFEM,  # self = fem (mixed units) - axisymmetric heat model holding the cached factorization - type AxisymFEM
    ) -> (
        None  # return = None - clear the cached factorization of K - type None
    ):
        self._lu0 = None

    # return C (K + j omega M)^-1 B in K/W at frequencies f_hz.
    # B has shape (n_free, S), C has shape (O, n_free), and the complex result has shape (O, S, F).
    # omega = 2 pi f in rad/s.
    # each nonzero frequency requires a separate sparse LU factorization.
    # axes - N_free = free DOFs, S = source columns, O = observer rows, F = frequencies.
    def solver_frequency_response(
        self: AxisymFEM,  # self = fem (mixed units) - axisymmetric heat model with K and M - type AxisymFEM
        B: np.ndarray,  # B = B (1) - source columns, each distributing 1 W - type float ndarray, shape (N_free, S)
        C: np.ndarray,  # C = C (1) - observer rows, each a weighted temperature average - type float ndarray, shape (O, N_free)
        f_hz: np.ndarray,  # f_hz = f (Hz) - frequencies to solve - type float ndarray, shape (F,)
        log_fn: Callable[[str], None] | None = None,  # log_fn = logger (1) - progress callback, not called by this method - type Callable[[str], None] | None
    ) -> (
        np.ndarray  # return = H (K/W) - exact frequency responses - type complex ndarray, shape (O, S, F)
    ):
        B = np.asarray(B, complex)
        out = np.zeros((C.shape[0], B.shape[1], len(f_hz)), complex)
        # solve each frequency separately.
        for i, f in enumerate(f_hz):
            # at DC the system is K alone, which has a cached real factorization.
            if f == 0:
                out[:, :, i] = self.solver_dc_gains(B.real, C)
                # the DC column is complete.
                continue
            # factor K + j 2 pi f M and observe the solution through C.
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
    # axes - N_free = free DOFs, S = source columns, O = observer rows, T = output times.
    def solver_step_response(
        self: AxisymFEM,  # self = fem (mixed units) - axisymmetric heat model with K and M - type AxisymFEM
        B: np.ndarray,  # B = B (1) - source columns, each distributing 1 W - type float ndarray, shape (N_free, S)
        C: np.ndarray,  # C = C (1) - observer rows, each a weighted temperature average - type float ndarray, shape (O, N_free)
        dt0: float = 0.25e-9,  # dt0 = dt0 (s) - first time step - type float scalar
        n_per_level: int = 40,  # n_per_level = steps (1) - time steps before the step size doubles - type int scalar
        t_end: float = 2e-2,  # t_end = t_end (s) - time after which no new level starts - type float scalar
        log_fn: Callable[[str], None] | None = None,  # log_fn = logger (1) - optional callback for a progress line after each level - type Callable[[str], None] | None
    ) -> tuple[
        np.ndarray,  # return[0] = t (s) - output times starting at zero - type float ndarray, shape (T,)
        np.ndarray,  # return[1] = y (K/W) - unit-step responses starting at zero - type float ndarray, shape (O, S, T)
    ]:
        # g = 2 - sqrt(2) and a = g/2 give both stages the matrix M + a dt K.
        g = 2.0 - np.sqrt(2.0)
        a = g / 2.0
        # BDF2 stage coefficients c1 = 1/(g (2 - g)) and c2 = (1 - g)^2/(g (2 - g)).
        c1 = 1.0 / (g * (2.0 - g))
        c2 = (1.0 - g) ** 2 / (g * (2.0 - g))
        B = np.asarray(B, float)
        # the free-DOF rise of each source column starts at zero.
        T = np.zeros_like(B)
        ts, ys = [0.0], [np.zeros((C.shape[0], B.shape[1]))]
        t, dt = 0.0, dt0
        K, M = self.K, self.M
        lu = None
        # start a new step-size level until t_end is reached.
        while t < t_end * (1 - 1e-12):
            del lu
            # both stages solve with M + a dt K at this level's step size.
            lu = spla.splu((M + (a * dt) * K).tocsc(), permc_spec=PERMC)
            for _ in range(n_per_level):
                # take n_per_level steps at this step size, reusing M T in both stages.
                MT = M @ T
                # trapezoidal stage from t to t + g dt.
                Tg = lu.solve(MT - (a * dt) * (K @ T) + (g * dt) * B)        # trapezoidal stage
                # BDF2 stage from t + g dt to t + dt.
                T = lu.solve(c1 * (M @ Tg) - c2 * MT + (a * dt) * B)         # BDF2 stage
                t += dt
                ts.append(t)
                ys.append(np.asarray(C @ T))
            # report the end of each level when a logger is given.
            if log_fn:
                log_fn(f"  step: t = {t:.3e} s (dt {dt:.2e})")
            # the time step doubles after each level.
            dt *= 2.0
        return (
            np.array(ts),
            np.moveaxis(np.array(ys), 0, -1),
        )

    # reduce M dT/dt + K T to a rational-Krylov Galerkin ROM in Foster form.
    # residues have shape (O, S, r) in K/W.
    # real shifts span f_lo to f_hi in Hz, with per_decade shifts per decade plus a zero shift.
    # mor.py builds the basis and projects the matrices.
    # axes - N_free = free DOFs, S = source columns, O = observer rows.
    def assembly_krylov_rom(
        self: AxisymFEM,  # self = fem (mixed units) - axisymmetric heat model with K and M - type AxisymFEM
        B: np.ndarray,  # B = B (1) - source columns, each distributing 1 W - type float ndarray, shape (N_free, S)
        C: np.ndarray,  # C = C (1) - observer rows, each a weighted temperature average - type float ndarray, shape (O, N_free)
        f_lo: float = 1e-3,  # f_lo = f_lo (Hz) - lowest nonzero Krylov shift frequency - type float scalar
        f_hi: float = 3e9,  # f_hi = f_hi (Hz) - highest Krylov shift frequency - type float scalar
        per_decade: float = 3.0,  # per_decade = shifts (1/decade) - Krylov shifts per frequency decade - type float scalar
        n_moments: int = 2,  # n_moments = moments (1) - moments matched at each shift - type int scalar
        log_fn: Callable[[str], None] | None = None,  # log_fn = logger (1) - progress callback, not called by this method - type Callable[[str], None] | None
    ) -> (
        mor.Foster  # return = rom (K/W) - Foster ROM with residues of shape (O, S, r) and shift metadata - type mor.Foster
    ):
        shifts = mor.helper_log_shifts(f_lo, f_hi, per_decade)
        V = mor.assembly_rational_krylov_basis(self.K, self.M, np.asarray(B, float), shifts, n_moments=n_moments)
        fm = mor.assembly_galerkin_modal(self.K, self.M, B, C, V)
        fm.meta.update({"shift_f_lo_hz": f_lo, "shift_f_hi_hz": f_hi, "shifts_per_decade": per_decade,
                        "n_moments": n_moments, "n_shifts": int(shifts.size)})
        return fm
