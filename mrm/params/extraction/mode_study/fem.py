# Solve the curved-guide Maxwell eigenproblem and identify a guided mode.
from __future__ import annotations

import math
import warnings
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from mrm.params.extraction.mode_study.fields import ModeSol
from mrm.params.extraction.mode_study.mesh import Domain, helper_region_material


# pML stretch s(x) = 1 - j a u^2 (u = depth into the PML / its thickness) and the stretched coordinate
# x~ = int s dx.
# Inside the PML the bend factor must use x~ — rho = 1 + x~/R (the analytic continuation of the radius).
# with a real rho the PML is not passive, and spurious gain modes appear.
def _physics_pml_stretch(
    x: np.ndarray,
    dom: Domain | None,
) -> tuple[
    np.ndarray,
    np.ndarray,
]:
    s = np.ones_like(x, dtype=complex)
    xt = np.asarray(x, dtype=complex).copy()
    if dom is None:
        return (
            s,
            xt,
        )
    if dom.pml_right_um > 0:
        d = dom.pml_right_um
        x0 = dom.x_max - d
        u = np.clip((x - x0) / d, 0.0, None)
        s = s - 1j * dom.pml_strength * u ** 2
        xt = xt - 1j * dom.pml_strength * d * u ** 3 / 3.0
    if dom.pml_left_um > 0:
        d = dom.pml_left_um
        x0 = dom.x_min + d
        u = np.clip((x0 - x) / d, 0.0, None)
        s = s - 1j * dom.pml_strength * u ** 2
        xt = xt + 1j * dom.pml_strength * d * u ** 3 / 3.0
    return (
        s,
        xt,
    )


# diagonal material tensors of the transformed problem at quadrature points.
# exact —     eps' = eps diag(rho/s, rho s, s/rho), mu' = diag(rho/s, rho s, s/rho)
# isotropic — eps' = eps rho^2 diag(1/s, s, s),    mu' = diag(1/s, s, s)   (femwell's conformal approximation)
# with rho = 1 + x~/R (x~ the PML-stretched coordinate) and the PML stretch s(x).
# returns (eps_x, eps_y, eps_s, 1/mu_x, 1/mu_y, 1/mu_s).
def assembly_material_tensor_function(
    radius_um: float | None,
    formulation: str,
    dom: Domain | None,
) -> Callable:
    straight = radius_um is None or not np.isfinite(radius_um) or radius_um == 0
    if formulation not in ("exact", "isotropic"):
        raise ValueError("formulation must be 'exact' or 'isotropic'")

    def physics_material_tensors(xq, epsq):
        s, xt = _physics_pml_stretch(xq, dom)
        rho = np.ones_like(xt) if straight else 1.0 + xt / radius_um
        if formulation == "exact" or straight:
            ex, ey, es = epsq * rho / s, epsq * rho * s, epsq * s / rho
            mx, my, msz = rho / s, rho * s, s / rho
        else:
            ex, ey, es = epsq * rho ** 2 / s, epsq * rho ** 2 * s, epsq * rho ** 2 * s
            mx, my, msz = 1.0 / s, s, s
        return (
            ex,
            ey,
            es,
            1.0 / mx,
            1.0 / my,
            1.0 / msz,
        )
    return physics_material_tensors


# replace skfem's point locator by matplotlib's trapezoid-map triangle finder.
# skfem's locator allocates n_points x n_candidate_elements arrays, which runs out of memory for large probe sets.
def helper_install_fast_finder(
    mesh,
) -> None:
    import matplotlib.tri as mtri
    tri = mtri.Triangulation(mesh.p[0], mesh.p[1], mesh.t.T)
    tf = tri.get_trifinder()

    def helper_element_finder(mapping=None):
        def helper_find_elements(x, y, _search_all=False):
            c = np.asarray(tf(np.asarray(x, float), np.asarray(y, float)))
            if np.any(c < 0):
                raise ValueError("probe point outside the mesh")
            return c.astype(np.int64)
        return helper_find_elements
    object.__setattr__(mesh, "element_finder", helper_element_finder)


# reuse a mesh and field bases across wavelength and temperature solves.
# order 2 uses second-order Nedelec elements for transverse E and Lagrange elements for longitudinal E.
# order 1 uses first-order elements instead.
class FemProblem:

    def __init__(
        self: FemProblem,
        mesh,
        order: int = 2,
    ) -> None:
        from skfem import (
            Basis,
            ElementTriN1,
            ElementTriN2,
            ElementTriP0,
            ElementTriP1,
            ElementTriP2,
        )
        helper_install_fast_finder(mesh)
        self.mesh = mesh
        el = ElementTriN2() * ElementTriP2() if order == 2 else ElementTriN1() * ElementTriP1()
        b0 = Basis(mesh, ElementTriP0())
        self.basis = b0.with_element(el)
        self.basis0 = self.basis.with_element(ElementTriP0())
        self.regions = tuple(k for k in mesh.subdomains.keys() if not k.startswith("gmsh"))
        self._dofs0 = {r: self.basis0.get_dofs(elements=r) for r in self.regions}
        self.ndofs = int(self.basis.N)
        self.ntri = int(mesh.nelements)

    # complex permittivity eps = n^2 per element (P0) from the index of each material.
    def physics_permittivity_vector(
        self: FemProblem,
        n_by_material: Mapping[str, complex],
    ) -> np.ndarray:
        eps = self.basis0.zeros(dtype=complex)
        for r in self.regions:
            eps[self._dofs0[r]] = complex(n_by_material[helper_region_material(r)]) ** 2
        return eps

    # the `num_modes` modes nearest the shift, sorted by Re(n_eff), highest first.
    # n_by_material — the index of each material (see `physics_material_indices`).
    # lam_um — the wavelength, um.
    # radius_um — the bend radius, um (None = straight).
    # dom — the window, with its PML if any.
    # n_guess — the index to search near.
    # the default shift is n^2 = 1.1 x (the largest index)^2.
    # metallic — set the boundary DOFs to zero (a perfect-conductor wall).
    # the weak form is femwell's generalized eigenproblem A x = beta^2 B x, written with the diagonal tensors of `assembly_material_tensor_function`.
    # ARPACK shift-invert finds the eigenvalues beta^2 nearest the shift k0^2 n^2.
    def solver_modes(
        self: FemProblem,
        n_by_material: Mapping[str, complex],
        lam_um: float,
        *,
        radius_um: float | None = None,
        formulation: str = "exact",
        dom: Domain | None = None,
        num_modes: int = 4,
        n_guess: float | None = None,
        metallic: bool = False,
    ) -> list[ModeSol]:
        from skfem import BilinearForm, condense, solve
        from skfem.helpers import curl, grad
        from skfem.utils import solver_eigen_scipy
        k0 = 2 * math.pi / lam_um
        eps = self.physics_permittivity_vector(n_by_material)
        coeff = assembly_material_tensor_function(radius_um, formulation, dom if (dom and (dom.pml_left_um or dom.pml_right_um)) else None)

        @BilinearForm(dtype=complex)
        def physics_stiffness_form(e_t, e_z, v_t, v_z, w):
            ex, ey, es, imux, imuy, imus = coeff(w.x[0], w.epsilon)
            ge, gv = grad(e_z), grad(v_z)
            return (imus * curl(e_t) * curl(v_t) / k0 ** 2
                    - (ex * e_t[0] * v_t[0] + ey * e_t[1] * v_t[1])
                    + (imuy * ge[0] * v_t[0] + imux * ge[1] * v_t[1])
                    + (ex * e_t[0] * gv[0] + ey * e_t[1] * gv[1])
                    - es * e_z * v_z * k0 ** 2)

        @BilinearForm(dtype=complex)
        def physics_mass_form(e_t, e_z, v_t, v_z, w):
            ex, ey, es, imux, imuy, imus = coeff(w.x[0], w.epsilon)
            return -(imuy * e_t[0] * v_t[0] + imux * e_t[1] * v_t[1]) / k0 ** 2

        epsq = self.basis0.interpolate(eps)
        A = physics_stiffness_form.assemble(self.basis, epsilon=epsq)
        B = physics_mass_form.assemble(self.basis, epsilon=epsq)
        nmax = max(abs(complex(v)) for v in n_by_material.values())
        sigma = k0 ** 2 * (n_guess ** 2 if n_guess else nmax ** 2 * 1.1)
        from scipy.sparse.linalg import ArpackError, ArpackNoConvergence

        def solver_eigenpairs(stiffness, mass, ncv=None, sig=sigma):
            kw = {"k": num_modes, "sigma": sig}
            if ncv:
                kw["ncv"] = ncv
            if metallic:
                return solve(*condense(-stiffness, -mass, D=self.basis.get_dofs(), x=self.basis.zeros(dtype=complex)),
                             solver=solver_eigen_scipy(**kw))
            return solve(-stiffness, -mass, solver=solver_eigen_scipy(**kw))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                eigenvalues, eigenvectors = solver_eigenpairs(A, B)
            except (ArpackError, ArpackNoConvergence):      # crowded PML spectra - larger Krylov space, nudged shift
                eigenvalues, eigenvectors = solver_eigenpairs(A, B, ncv=max(4 * num_modes + 20, 40), sig=sigma * (1 + 1e-4))
        del A, B
        ez_dofs = self.basis.split_indices()[1]       # DOFs of the longitudinal component
        modes = []
        for i in range(len(eigenvalues)):
            beta = np.sqrt(complex(eigenvalues[i]))
            if np.real(beta) < 0:
                beta = -beta
            x = eigenvectors[:, i].copy()
            # e_z(femwell) = -j beta E_s / k0^2  ->  E_s = j k0^2 e_z / beta
            x[ez_dofs] = x[ez_dofs] * 1j * k0 ** 2 / beta
            modes.append(ModeSol(n_eff=complex(beta / k0), lam_um=lam_um, radius_um=radius_um,
                               formulation=formulation, basis=self.basis, basis0=self.basis0, eps=eps, x=x,
                               coeff=coeff, regions=self.regions, dom=dom))
        modes.sort(key=lambda m: -np.real(m.n_eff))
        return modes


# select a physical TE0, TM0, or TE1 mode from the eigenvalue candidates.
# filter by polarization, core power, allowed gain, and optional upper index.
# with `near`, prefer candidates with little field in the absorbing PML, then the closest index.
# otherwise sort by index and take the family member.
# `max_neff` makes this last choice the highest remaining index instead.
def helper_pick_mode(
    modes: Sequence[ModeSol],
    family: str = "TE0",
    core_regions: Iterable[str] = ("core",),
    min_core_power: float = 0.2,
    near: float | None = None,
    near_tol: float = 0.005,
    max_gain_im: float = 1e-8,
    max_neff: float | None = None,
) -> ModeSol:
    candidates = []
    for m in modes:
        te = m.physics_te_fraction()
        core_power = sum(m.physics_power_fraction(r) for r in core_regions if r in m.regions)
        candidates.append((m, te, core_power))
    pol = "TE" if family.startswith("TE") else "TM"
    selected = [(m, te, core_power) for (m, te, core_power) in candidates
           if ((te > 0.5) == (pol == "TE")) and core_power >= min_core_power
           and np.imag(m.n_eff) <= max_gain_im and (max_neff is None or np.real(m.n_eff) < max_neff)]
    if near is not None:
        close = [t for t in selected if abs(np.real(t[0].n_eff) - near) < near_tol]
        if close:
            # with a PML the spectrum near the target is crowded by PML modes - take the candidate with the least field inside the PML (then the closest index)
            pml_fractions = [t[0].physics_pml_fraction() for t in close]
            best = min(pml_fractions)
            close = [t for t, p in zip(close, pml_fractions) if p <= max(2 * best, best + 1e-3)]
            return min(close, key=lambda t: abs(np.real(t[0].n_eff) - near))[0]
    selected.sort(key=lambda t: -np.real(t[0].n_eff))
    member_index = int(family[2:]) if (len(family) > 2 and max_neff is None) else 0
    if len(selected) <= member_index:
        raise RuntimeError(f"mode {family} not found among "
                           f"{[(round(float(np.real(m.n_eff)), 5), round(float(np.imag(m.n_eff)), 9), round(te, 3),
                               round(core_power, 3)) for m, te, core_power in candidates]}")
    return selected[member_index][0]
