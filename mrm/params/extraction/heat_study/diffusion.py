# Assemble and solve heat diffusion in the axisymmetric mesh.
from __future__ import annotations

import numpy as np
import scipy.sparse.linalg as spla
from mrm.params.extraction import mor

from mrm.params.extraction.heat_study.device import PERMC
from mrm.params.extraction.heat_study.mesh import Rect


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

    def __init__(
        self: AxisymFEM,
        p,
        t,
        region,
        rects: list[Rect],
        mats: dict,
        z_bot: float,
        bc: str = "robin",
        h_bottom: float = 2e4,
        order: int = 2,
    ) -> None:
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
        def physics_conduction_form(u, v, w):
            return 2 * np.pi * w.x[0] * (w.kr * u.grad[0] * v.grad[0] + w.kz * u.grad[1] * v.grad[1])

        @BilinearForm
        def physics_capacity_form(u, v, w):
            return 2 * np.pi * w.x[0] * w.rc * u * v

        # the forms are in um (2 pi r dA in um^3, gradients in 1/um) - 1e-6 and 1e-18 turn them into W/K and J/K
        K = physics_conduction_form.assemble(self.basis, kr=per_qp(kr) * 1e-6, kz=per_qp(kz) * 1e-6)
        M = physics_capacity_form.assemble(self.basis, rc=per_qp(rc) * 1e-18)
        bottom = self.mesh.facets_satisfying(lambda x: np.isclose(x[1], z_bot, atol=1e-9))
        self.bc = bc
        if bc == "robin":
            fb = FacetBasis(self.mesh, elem, facets=bottom)

            @BilinearForm
            def physics_robin_form(
                u,
                v,
                w,
            ):
                return 2 * np.pi * w.x[0] * h_bottom * 1e-12 * u * v      # h in W/(m^2 K), area in um^2

            K = K + physics_robin_form.assemble(fb)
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
    def _helper_elem_weights(
        self: AxisymFEM,
        regions: dict,
    ) -> np.ndarray:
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
    def assembly_region_vector(
        self: AxisymFEM,
        regions: dict,
    ) -> np.ndarray:
        from skfem import LinearForm

        nq = self.basis.quadrature[0].shape[1]
        dens = np.repeat(self._helper_elem_weights(regions)[:, None], nq, axis=1)

        @LinearForm
        def physics_region_load_form(v, w):
            return 2 * np.pi * w.x[0] * w.d * v

        b = physics_region_load_form.assemble(self.basis, d=dens)
        return b / b.sum()

    # Observer row of point weights - v_i = sum_p w_p phi_i(x_p), with the weights normalized to sum 1.
    # pts (2, N) - the points (r, z), um.
    # wts (N,) - positive weights.
    # returns the full-DOF vector.
    def assembly_point_vector(
        self: AxisymFEM,
        pts,
        wts,
    ) -> np.ndarray:
        pts = np.asarray(pts, float)
        w = np.asarray(wts, float)
        w = w / w.sum()
        v = np.zeros(self.basis.N)
        for i in range(0, pts.shape[1], 256):      # skfem's locator is O(points x candidates) - bound its memory
            P = self.basis.probes(pts[:, i:i + 256]).tocsr()
            v += np.asarray(P.T @ w[i:i + 256]).ravel()
        return v

    # Full-DOF vectors (N,) or (N, m) -> free DOFs.
    def helper_restrict_free_dofs(
        self: AxisymFEM,
        V,
    ) -> np.ndarray:
        V = np.asarray(V)
        return V[self.free] if V.ndim == 1 else V[self.free, :]

    # solvers
    # exact DC gains C K^-1 B, (O, S) in K/W.
    # B (n, S) and C (O, n) are on the free DOFs.
    # the factorization of K is cached until `cache_release_dc_factorization`.
    def solver_dc_gains(
        self: AxisymFEM,
        B,
        C,
    ) -> np.ndarray:
        if self._lu0 is None:
            self._lu0 = spla.splu(self.K, permc_spec=PERMC)
        X = self._lu0.solve(np.asarray(B, float))
        return np.asarray(C @ X)

    # drop the cached DC factorization (memory).
    def cache_release_dc_factorization(
        self: AxisymFEM,
    ) -> None:
        self._lu0 = None

    # return C (K + j omega M)^-1 B in K/W at frequencies f_hz.
    # B has shape (n_free, S), C has shape (O, n_free), and the complex result has shape (O, S, F).
    # omega = 2 pi f in rad/s.
    # each nonzero frequency requires a separate sparse LU factorization.
    def solver_frequency_response(
        self: AxisymFEM,
        B,
        C,
        f_hz,
        log_fn=None,
    ) -> np.ndarray:
        B = np.asarray(B, complex)
        out = np.zeros((C.shape[0], B.shape[1], len(f_hz)), complex)
        for i, f in enumerate(f_hz):
            if f == 0:
                out[:, :, i] = self.solver_dc_gains(B.real, C)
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
    def solver_step_response(
        self: AxisymFEM,
        B,
        C,
        dt0: float = 0.25e-9,
        n_per_level: int = 40,
        t_end: float = 2e-2,
        log_fn=None,
    ):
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
        return (
            np.array(ts),
            np.moveaxis(np.array(ys), 0, -1),
        )

    # reduce M dT/dt + K T to a rational-Krylov Galerkin ROM in Foster form.
    # residues have shape (O, S, r) in K/W.
    # real shifts span f_lo to f_hi in Hz, with per_decade shifts per decade plus a zero shift.
    # mor.py builds the basis and projects the matrices.
    def assembly_krylov_rom(
        self: AxisymFEM,
        B,
        C,
        f_lo: float = 1e-3,
        f_hi: float = 3e9,
        per_decade: float = 3.0,
        n_moments: int = 2,
        log_fn=None,
    ) -> mor.Foster:
        shifts = mor.helper_log_shifts(f_lo, f_hi, per_decade)
        V = mor.assembly_rational_krylov_basis(self.K, self.M, np.asarray(B, float), shifts, n_moments=n_moments)
        fm = mor.assembly_galerkin_modal(self.K, self.M, B, C, V)
        fm.meta.update({"shift_f_lo_hz": f_lo, "shift_f_hi_hz": f_hi, "shifts_per_decade": per_decade,
                        "n_moments": n_moments, "n_shifts": int(shifts.size)})
        return fm
