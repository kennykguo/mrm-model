# Solve the curved-guide Maxwell eigenproblem and identify a guided mode.
from __future__ import annotations

import functools
import math
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from mrm.params.extraction.mode_study.fields import ModeSol
from mrm.params.extraction.mode_study.mesh import Domain, helper_region_material


# pML stretch s(x) = 1 - j a u^2 (u = depth into the PML / its thickness) and the stretched coordinate
# x~ = int s dx.
# Inside the PML the bend factor must use x~ — rho = 1 + x~/R (the analytic continuation of the radius).
# with a real rho the PML is not passive, and spurious gain modes appear.
# axes - Q = quadrature points.
def _physics_pml_stretch(
    x: np.ndarray,  # x = x (um) - lateral coordinates - type float ndarray, shape (Q,)
    dom: Domain | None,  # dom = window (um) - window with its PML thicknesses and strength, or None for no PML - type Domain | None
) -> tuple[
    np.ndarray,  # return[0] = s (1) - complex PML stretch - type complex ndarray, shape (Q,)
    np.ndarray,  # return[1] = x~ (um) - complex stretched coordinate - type complex ndarray, shape (Q,)
]:
    # outside a PML s = 1 and x~ = x.
    s = np.ones_like(x, dtype=complex)
    xt = np.asarray(x, dtype=complex).copy()
    # without a window there is no PML.
    if dom is None:
        return (
            s,
            xt,
        )
    # the right PML occupies the last pml_right_um of the window.
    if dom.pml_right_um > 0:
        # d is the PML thickness in um.
        d = dom.pml_right_um
        # x0 is the inner PML edge, d inside the right window edge.
        x0 = dom.x_max - d
        # u is the depth into the PML over its thickness, 0 outside.
        u = np.clip((x - x0) / d, 0.0, None)
        # s = 1 - j a u^2.
        s = s - 1j * dom.pml_strength * u ** 2
        # x~ = int s dx adds -j a d u^3 / 3.
        xt = xt - 1j * dom.pml_strength * d * u ** 3 / 3.0
    # the left PML occupies the first pml_left_um of the window.
    if dom.pml_left_um > 0:
        # d is the PML thickness in um.
        d = dom.pml_left_um
        # x0 is the inner PML edge, d inside the left window edge.
        x0 = dom.x_min + d
        # u is the depth into the PML over its thickness, 0 outside.
        u = np.clip((x0 - x) / d, 0.0, None)
        # s = 1 - j a u^2.
        s = s - 1j * dom.pml_strength * u ** 2
        # integrating towards -x, x~ = int s dx adds +j a d u^3 / 3.
        xt = xt + 1j * dom.pml_strength * d * u ** 3 / 3.0
    return (
        s,
        xt,
    )


# the diagonal tensors at lateral coordinates xq for the P0 permittivity epsq.
# axes - Q = quadrature points.
def physics_material_tensors(
    xq: np.ndarray,  # xq = x (um) - lateral quadrature coordinates - type float ndarray, shape (Q,)
    epsq: np.ndarray,  # epsq = eps (1) - complex permittivity at the quadrature points - type complex ndarray, shape (Q,)
    *,
    radius_um: float | None,  # radius_um = R (um) - bend radius, or None, infinite or 0 for a straight guide - type float | None
    formulation: str,  # formulation = formulation (1) - "exact" or "isotropic" bend transform - type str
    dom: Domain | None,  # dom = window (um) - window with PML, or None for no PML - type Domain | None
    straight: bool,  # straight = straight flag (1) - True when the radius is None, infinite or 0 - type bool
) -> tuple[
    np.ndarray,  # return[0] = eps_x (1) - transformed permittivity x component - type complex ndarray, shape (Q,)
    np.ndarray,  # return[1] = eps_y (1) - transformed permittivity y component - type complex ndarray, shape (Q,)
    np.ndarray,  # return[2] = eps_s (1) - transformed permittivity s component - type complex ndarray, shape (Q,)
    np.ndarray,  # return[3] = 1/mu_x (1) - inverse transformed permeability x component - type complex ndarray, shape (Q,)
    np.ndarray,  # return[4] = 1/mu_y (1) - inverse transformed permeability y component - type complex ndarray, shape (Q,)
    np.ndarray,  # return[5] = 1/mu_s (1) - inverse transformed permeability s component - type complex ndarray, shape (Q,)
]:
    # s is the PML stretch and xt the stretched coordinate x~.
    s, xt = _physics_pml_stretch(xq, dom)
    # rho = 1 + x~/R for a bend, and 1 for a straight guide.
    rho = np.ones_like(xt) if straight else 1.0 + xt / radius_um
    # the exact transform, which a straight guide also uses.
    if formulation == "exact" or straight:
        # eps' = eps diag(rho/s, rho s, s/rho).
        ex, ey, es = epsq * rho / s, epsq * rho * s, epsq * s / rho
        # mu' = diag(rho/s, rho s, s/rho).
        mx, my, msz = rho / s, rho * s, s / rho
    else:
        # isotropic - eps' = eps rho^2 diag(1/s, s, s).
        ex, ey, es = epsq * rho ** 2 / s, epsq * rho ** 2 * s, epsq * rho ** 2 * s
        # mu' = diag(1/s, s, s).
        mx, my, msz = 1.0 / s, s, s
    # eps' components, then the inverse mu' components.
    return (
        ex,
        ey,
        es,
        1.0 / mx,
        1.0 / my,
        1.0 / msz,
    )


# diagonal material tensors of the transformed problem at quadrature points.
# exact —     eps' = eps diag(rho/s, rho s, s/rho), mu' = diag(rho/s, rho s, s/rho)
# isotropic — eps' = eps rho^2 diag(1/s, s, s),    mu' = diag(1/s, s, s)   (femwell's conformal approximation)
# with rho = 1 + x~/R (x~ the PML-stretched coordinate) and the PML stretch s(x).
# returns (eps_x, eps_y, eps_s, 1/mu_x, 1/mu_y, 1/mu_s).
def assembly_material_tensor_function(
    radius_um: float | None,  # radius_um = R (um) - bend radius, or None, infinite or 0 for a straight guide - type float | None
    formulation: str,  # formulation = formulation (1) - "exact" or "isotropic" bend transform - type str
    dom: Domain | None,  # dom = window (um) - window with PML, or None for no PML - type Domain | None
) -> (
    Callable  # return = coeff (1) - function (xq, eps_q) -> (eps_x, eps_y, eps_s, 1/mu_x, 1/mu_y, 1/mu_s) - type Callable
):
    # no finite nonzero radius means a straight guide.
    straight = radius_um is None or not np.isfinite(radius_um) or radius_um == 0
    # only the two named formulations exist.
    if formulation not in ("exact", "isotropic"):
        raise ValueError("formulation must be 'exact' or 'isotropic'")
    # hand back the tensor function bound to this radius, formulation and window.
    return functools.partial(physics_material_tensors, radius_um=radius_um, formulation=formulation, dom=dom,
                             straight=straight)


# index of the triangle containing each probe point.
# axes - P = probe points.
def helper_find_elements(
    x: Any,  # x = x (um) - probe x coordinates - type float array-like, shape (P,)
    y: Any,  # y = y (um) - probe y coordinates - type float array-like, shape (P,)
    _search_all: bool = False,  # _search_all = flag (1) - skfem search flag, unused - type bool
    *,
    trifinder: Any,  # trifinder = finder (1) - matplotlib trapezoid-map finder of the mesh triangles - type matplotlib TrapezoidMapTriFinder
) -> (
    np.ndarray  # return = elements (1) - containing triangle of each point - type int64 ndarray, shape (P,)
):
    c = np.asarray(trifinder(np.asarray(x, float), np.asarray(y, float)))
    # the finder returns -1 for a point outside every triangle.
    if np.any(c < 0):
        raise ValueError("probe point outside the mesh")
    # every point lies in a triangle, so the indices are valid.
    return c.astype(np.int64)


# skfem element_finder interface - return the point locator, ignoring the mapping.
def helper_element_finder(
    mapping: Any = None,  # mapping = mapping (1) - skfem mesh mapping, unused - type skfem mapping | None
    *,
    trifinder: Any,  # trifinder = finder (1) - matplotlib trapezoid-map finder of the mesh triangles - type matplotlib TrapezoidMapTriFinder
) -> (
    Callable  # return = finder (1) - function (x, y) -> element indices - type Callable
):
    # hand back the locator bound to this mesh's finder.
    return functools.partial(helper_find_elements, trifinder=trifinder)


# replace skfem's point locator by matplotlib's trapezoid-map triangle finder.
# skfem's locator allocates n_points x n_candidate_elements arrays, which runs out of memory for large probe sets.
def helper_install_fast_finder(
    mesh: Any,  # mesh = mesh (um) - skfem triangle mesh whose element finder is replaced - type skfem MeshTri
) -> (
    None  # return = None - set mesh.element_finder to the trapezoid-map finder - type None
):
    import matplotlib.tri as mtri
    # tf is the trapezoid-map finder of the mesh triangles.
    tri = mtri.Triangulation(mesh.p[0], mesh.p[1], mesh.t.T)
    tf = tri.get_trifinder()
    object.__setattr__(mesh, "element_finder", functools.partial(helper_element_finder, trifinder=tf))


# Assemble the stiffness side of Maxwell's generalized eigenproblem for the transverse and longitudinal electric field.
def _physics_stiffness_integrand(
    e_t: Any,  # e_t = e_t (field units) - transverse trial field - type skfem DiscreteField
    e_z: Any,  # e_z = e_z (field units) - longitudinal trial field - type skfem DiscreteField
    v_t: Any,  # v_t = v_t (1) - transverse test function - type skfem DiscreteField
    v_z: Any,  # v_z = v_z (1) - longitudinal test function - type skfem DiscreteField
    w: Any,  # w = w (mixed units) - quadrature coordinates x in um and the permittivity epsilon - type skfem FormExtraParams
    *,
    coeff: Callable,  # coeff = tensor law (1) - diagonal permittivity and inverse permeability at each quadrature point - type Callable
    k0: float,  # k0 = k_0 (rad/um) - free-space angular wavenumber for this wavelength - type float scalar
) -> (
    Any  # return = integrand (mixed units) - bilinear-form integrand at the quadrature points - type skfem DiscreteField
):
    from skfem.helpers import curl, grad
    # The coordinate transform supplies the material tensors used by the electric-field weak form.
    ex, ey, es, imux, imuy, imus = coeff(w.x[0], w.epsilon)
    ge, gv = grad(e_z), grad(v_z)
    # curl-curl, transverse eps, gradient-coupling and longitudinal eps terms of the stiffness form.
    return (imus * curl(e_t) * curl(v_t) / k0 ** 2
            - (ex * e_t[0] * v_t[0] + ey * e_t[1] * v_t[1])
            + (imuy * ge[0] * v_t[0] + imux * ge[1] * v_t[1])
            + (ex * e_t[0] * gv[0] + ey * e_t[1] * gv[1])
            - es * e_z * v_z * k0 ** 2)

# Weight the transverse electric field on the side of the eigenproblem multiplied by the squared propagation constant.
def _physics_mass_integrand(
    e_t: Any,  # e_t = e_t (field units) - transverse trial field - type skfem DiscreteField
    e_z: Any,  # e_z = e_z (field units) - longitudinal trial field - type skfem DiscreteField
    v_t: Any,  # v_t = v_t (1) - transverse test function - type skfem DiscreteField
    v_z: Any,  # v_z = v_z (1) - longitudinal test function - type skfem DiscreteField
    w: Any,  # w = w (mixed units) - quadrature coordinates x in um and the permittivity epsilon - type skfem FormExtraParams
    *,
    coeff: Callable,  # coeff = tensor law (1) - diagonal permittivity and inverse permeability at each quadrature point - type Callable
    k0: float,  # k0 = k_0 (rad/um) - free-space angular wavenumber for this wavelength - type float scalar
) -> (
    Any  # return = integrand (mixed units) - bilinear-form integrand at the quadrature points - type skfem DiscreteField
):
    # the transformed tensors at the quadrature points.
    ex, ey, es, imux, imuy, imus = coeff(w.x[0], w.epsilon)
    # -(e_x v_x / mu_y + e_y v_y / mu_x) / k0^2.
    return -(imuy * e_t[0] * v_t[0] + imux * e_t[1] * v_t[1]) / k0 ** 2


# reuse a mesh and field bases across wavelength and temperature solves.
# order 2 uses second-order Nedelec elements for transverse E and Lagrange elements for longitudinal E.
# order 1 uses first-order elements instead.
class FemProblem:

    # build the field and P0 bases on the mesh and record its regions and sizes.
    def __init__(
        self: FemProblem,  # self = problem (mixed units) - FEM eigenproblem being built - type FemProblem
        mesh: Any,  # mesh = mesh (um) - skfem triangle mesh with named subdomains - type skfem MeshTri
        order: int = 2,  # order = order (1) - 2 for second-order elements, any other value first order - type int scalar
    ) -> (
        None  # return = None - set the mesh, bases, regions, P0 DOFs and sizes - type None
    ):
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
        # Nedelec x Lagrange of order 2, or of order 1 for any other order.
        el = ElementTriN2() * ElementTriP2() if order == 2 else ElementTriN1() * ElementTriP1()
        # the field basis and the P0 basis of the permittivity.
        b0 = Basis(mesh, ElementTriP0())
        self.basis = b0.with_element(el)
        self.basis0 = self.basis.with_element(ElementTriP0())
        # named subdomains, without the gmsh-generated ones, and their P0 DOFs.
        self.regions = tuple(k for k in mesh.subdomains.keys() if not k.startswith("gmsh"))
        self._dofs0 = {r: self.basis0.get_dofs(elements=r) for r in self.regions}
        self.ndofs = int(self.basis.N)
        self.ntri = int(mesh.nelements)

    # complex permittivity eps = n^2 per element (P0) from the index of each material.
    # axes - E = triangles.
    def physics_permittivity_vector(
        self: FemProblem,  # self = problem (mixed units) - FEM eigenproblem with its regions - type FemProblem
        n_by_material: Mapping[str, complex],  # n_by_material = n (1) - complex index keyed by material - type Mapping[str, complex]
    ) -> (
        np.ndarray  # return = eps (1) - complex P0 permittivity of each triangle - type complex ndarray, shape (E,)
    ):
        eps = self.basis0.zeros(dtype=complex)
        # fill each region with its material permittivity.
        for r in self.regions:
            # eps = n^2 of the region's material.
            eps[self._dofs0[r]] = complex(n_by_material[helper_region_material(r)]) ** 2
        return eps

    # axes - N_dof = basis DOFs.
    # ARPACK shift-invert eigenpairs of (-A, -B) nearest the shift sig.
    def solver_eigenpairs(
        self: FemProblem,  # self = problem (mixed units) - FEM eigenproblem with its field basis - type FemProblem
        stiffness: Any,  # stiffness = A (1) - assembled stiffness matrix - type scipy sparse matrix
        mass: Any,  # mass = B (1) - assembled mass matrix - type scipy sparse matrix
        ncv: int | None = None,  # ncv = ncv (1) - ARPACK Krylov space size, or None for its default - type int | None
        *,
        sig: float,  # sig = sigma (rad^2/um^2) - shift of the eigenvalue search - type float scalar
        num_modes: int,  # num_modes = modes (1) - eigenpairs to compute - type int scalar
        metallic: bool,  # metallic = wall flag (1) - True sets the boundary DOFs to zero - type bool
    ) -> tuple[
        np.ndarray,  # return[0] = beta^2 (rad^2/um^2) - eigenvalues - type complex ndarray, shape (num_modes,)
        np.ndarray,  # return[1] = x (field units) - eigenvectors as columns - type complex ndarray, shape (N_dof, num_modes)
    ]:
        from skfem import condense, solve
        from skfem.utils import solver_eigen_scipy
        kw = {"k": num_modes, "sigma": sig}
        # pass a Krylov space size only when one is given.
        if ncv:
            kw["ncv"] = ncv
        # a metallic wall condenses out the boundary DOFs at zero field.
        if metallic:
            return solve(*condense(-stiffness, -mass, D=self.basis.get_dofs(), x=self.basis.zeros(dtype=complex)),
                         solver=solver_eigen_scipy(**kw))
        # otherwise every DOF is free.
        return solve(-stiffness, -mass, solver=solver_eigen_scipy(**kw))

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
        self: FemProblem,  # self = problem (mixed units) - FEM eigenproblem with its mesh and bases - type FemProblem
        n_by_material: Mapping[str, complex],  # n_by_material = n (1) - index keyed by material - type Mapping[str, complex]
        lam_um: float,  # lam_um = lambda (um) - free-space wavelength - type float scalar
        *,
        radius_um: float | None = None,  # radius_um = R (um) - bend radius, or None for a straight guide - type float | None
        formulation: str = "exact",  # formulation = formulation (1) - "exact" or "isotropic" bend transform - type str
        dom: Domain | None = None,  # dom = window (um) - window with its PML, or None - type Domain | None
        num_modes: int = 4,  # num_modes = modes (1) - eigenpairs to compute - type int scalar
        n_guess: float | None = None,  # n_guess = n_guess (1) - index to search near, or None for the default shift - type float | None
        metallic: bool = False,  # metallic = wall flag (1) - True sets the boundary DOFs to zero - type bool
    ) -> (
        list[ModeSol]  # return = modes (mixed units) - solved modes sorted by Re(n_eff), highest first - type list of ModeSol
    ):
        from skfem import BilinearForm
        # k0 = 2 pi / lambda in rad/um.
        k0 = 2 * math.pi / lam_um
        eps = self.physics_permittivity_vector(n_by_material)
        # the stretch enters only when the window has a PML.
        coeff = assembly_material_tensor_function(radius_um, formulation, dom if (dom and (dom.pml_left_um or dom.pml_right_um)) else None)

        # assemble A and B with the permittivity at the quadrature points.
        epsq = self.basis0.interpolate(eps)
        stiffness = BilinearForm(_physics_stiffness_integrand, dtype=complex).partial(coeff=coeff, k0=k0)
        mass = BilinearForm(_physics_mass_integrand, dtype=complex).partial(coeff=coeff, k0=k0)
        A = stiffness.assemble(self.basis, epsilon=epsq)
        B = mass.assemble(self.basis, epsilon=epsq)
        # nmax is the largest material index magnitude.
        nmax = max(abs(complex(v)) for v in n_by_material.values())
        # shift sigma = k0^2 n_guess^2, or k0^2 1.1 nmax^2 without a guess.
        sigma = k0 ** 2 * (n_guess ** 2 if n_guess else nmax ** 2 * 1.1)
        from scipy.sparse.linalg import ArpackError, ArpackNoConvergence
        # retry once when ARPACK fails.
        try:
            eigenvalues, eigenvectors = self.solver_eigenpairs(A, B, sig=sigma, num_modes=num_modes, metallic=metallic)
        except (ArpackError, ArpackNoConvergence):      # crowded PML spectra - larger Krylov space, nudged shift
            # ncv = max(4 num_modes + 20, 40) and the shift raised by a factor 1 + 1e-4.
            eigenvalues, eigenvectors = self.solver_eigenpairs(A, B, ncv=max(4 * num_modes + 20, 40), sig=sigma * (1 + 1e-4),
                                                               num_modes=num_modes, metallic=metallic)
        # release the assembled matrices.
        del A, B
        ez_dofs = self.basis.split_indices()[1]       # DOFs of the longitudinal component
        modes = []
        # build one mode per eigenpair.
        for i in range(len(eigenvalues)):
            # beta = sqrt(beta^2) in rad/um.
            beta = np.sqrt(complex(eigenvalues[i]))
            # take the root with Re(beta) >= 0.
            if np.real(beta) < 0:
                # flip the sign of the root.
                beta = -beta
            x = eigenvectors[:, i].copy()
            # e_z(femwell) = -j beta E_s / k0^2  ->  E_s = j k0^2 e_z / beta
            x[ez_dofs] = x[ez_dofs] * 1j * k0 ** 2 / beta
            # n_eff = beta / k0.
            modes.append(ModeSol(n_eff=complex(beta / k0), lam_um=lam_um, radius_um=radius_um,
                               formulation=formulation, basis=self.basis, basis0=self.basis0, eps=eps, x=x,
                               coeff=coeff, regions=self.regions, dom=dom))
        # highest Re(n_eff) first.
        modes.sort(key=helper_descending_neff)
        return modes


# sort key that puts the highest Re(n_eff) first.
def helper_descending_neff(
    mode: ModeSol,  # mode = mode (mixed units) - solved eigenmode - type ModeSol
) -> (
    float  # return = key (1) - negated real effective index -Re(n_eff) - type float scalar
):
    # the negated real part sorts the highest index first.
    return -np.real(mode.n_eff)


# sort key that puts the candidate with the highest Re(n_eff) first.
def helper_descending_candidate_neff(
    candidate: tuple,  # candidate = candidate (mixed units) - (mode, TE fraction, core power fraction) - type tuple
) -> (
    float  # return = key (1) - negated real effective index -Re(n_eff) of the candidate mode - type float scalar
):
    # the negated real part sorts the highest index first.
    return -np.real(candidate[0].n_eff)


# distance of a candidate's Re(n_eff) from the requested index.
def helper_candidate_index_distance(
    candidate: tuple,  # candidate = candidate (mixed units) - (mode, TE fraction, core power fraction) - type tuple
    *,
    near: float,  # near = n_near (1) - index to pick near - type float scalar
) -> (
    float  # return = distance (1) - |Re(n_eff) - near| - type float scalar
):
    # |Re(n_eff) - near|.
    return abs(np.real(candidate[0].n_eff) - near)


# select a physical TE0, TM0, or TE1 mode from the eigenvalue candidates.
# filter by polarization, core power, allowed gain, and optional upper index.
# with `near`, prefer candidates with little field in the absorbing PML, then the closest index.
# otherwise sort by index and take the family member.
# `max_neff` makes this last choice the highest remaining index instead.
def helper_pick_mode(
    modes: Sequence[ModeSol],  # modes = modes (mixed units) - eigenmode candidates - type Sequence[ModeSol]
    family: str = "TE0",  # family = family (1) - TE0, TM0 or TE1 - type str
    core_regions: Iterable[str] = ("core",),  # core_regions = core regions (1) - subdomains counted as core - type Iterable[str]
    min_core_power: float = 0.2,  # min_core_power = core power (1) - smallest accepted core power fraction - type float scalar
    near: float | None = None,  # near = n_near (1) - index to pick near, or None - type float | None
    near_tol: float = 0.005,  # near_tol = tolerance (1) - index tolerance of the near pick - type float scalar
    max_gain_im: float = 1e-8,  # max_gain_im = Im limit (1) - largest accepted Im(n_eff) - type float scalar
    max_neff: float | None = None,  # max_neff = n_max (1) - upper bound on Re(n_eff), or None - type float | None
) -> (
    ModeSol  # return = mode (mixed units) - selected family member - type ModeSol
):
    candidates = []
    # record each mode's TE fraction and core power fraction.
    for m in modes:
        # te is the TE fraction and core_power the power fraction in the core regions present.
        te = m.physics_te_fraction()
        core_power = sum(m.physics_power_fraction(r) for r in core_regions if r in m.regions)
        candidates.append((m, te, core_power))
    # TE families need a TE-like mode, every other family a TM-like mode.
    pol = "TE" if family.startswith("TE") else "TM"
    # keep the right polarization with enough core power, no gain beyond max_gain_im, and below max_neff.
    selected = [(m, te, core_power) for (m, te, core_power) in candidates
           if ((te > 0.5) == (pol == "TE")) and core_power >= min_core_power
           and np.imag(m.n_eff) <= max_gain_im and (max_neff is None or np.real(m.n_eff) < max_neff)]
    # with near, look for candidates within near_tol of it.
    if near is not None:
        # close holds the candidates with |Re(n_eff) - near| < near_tol.
        close = [t for t in selected if abs(np.real(t[0].n_eff) - near) < near_tol]
        # without a close candidate, fall back to the family member below.
        if close:
            # with a PML the spectrum near the target is crowded by PML modes - take the candidate with the least field inside the PML (then the closest index)
            pml_fractions = [t[0].physics_pml_fraction() for t in close]
            # keep candidates within max(2 best, best + 1e-3) of the lowest PML fraction.
            best = min(pml_fractions)
            close = [t for t, p in zip(close, pml_fractions) if p <= max(2 * best, best + 1e-3)]
            # the closest index among them.
            return min(close, key=functools.partial(helper_candidate_index_distance, near=near))[0]
    # highest Re(n_eff) first.
    selected.sort(key=helper_descending_candidate_neff)
    # the family order digit picks the member, or the highest remaining index when max_neff is set.
    member_index = int(family[2:]) if (len(family) > 2 and max_neff is None) else 0
    # too few candidates means the family member is missing.
    if len(selected) <= member_index:
        raise RuntimeError(f"mode {family} not found among "
                           f"{[(round(float(np.real(m.n_eff)), 5), round(float(np.imag(m.n_eff)), 9), round(te, 3),
                               round(core_power, 3)) for m, te, core_power in candidates]}")
    return selected[member_index][0]
