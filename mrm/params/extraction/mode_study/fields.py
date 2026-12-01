# Integrate a solved electromagnetic field to measure its confinement and material sensitivity.
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


# one eigenmode from `FemProblem.solver_modes`.
# the integrals are computed on demand and cached.
@dataclass
class ModeSol:
    n_eff: complex
    lam_um: float
    radius_um: float | None  # bend radius, um (None = straight)
    formulation: str         # "exact" or "isotropic" (see the module comments)
    basis: Any               # skfem basis of the field
    basis0: Any              # piecewise-constant (P0) basis of the permittivity
    eps: np.ndarray          # complex P0 permittivity (physical, untransformed)
    x: np.ndarray            # solution vector (e_t, E_s) with E_s already un-scaled (physical E_s')
    coeff: Callable          # (xq, eps_q) -> (ex, ey, es, imux, imuy, imus), see assembly_material_tensor_function
    regions: tuple           # names of the mesh subdomains
    dom: Any = None          # the Domain (for the PML extent)
    _cache: dict = field(default_factory=dict)

    # vacuum wavenumber, rad/um.
    @property
    def physics_vacuum_wavenumber(
        self: ModeSol,  # self = mode (mixed units) - solved eigenmode with its wavelength lam_um in um - type ModeSol
    ) -> (
        float  # return = k0 (rad/um) - vacuum wavenumber - type float scalar
    ):
        # k0 = 2 pi / lambda.
        return 2 * math.pi / self.lam_um

    # propagation constant, rad/um.
    @property
    def physics_propagation_constant(
        self: ModeSol,  # self = mode (mixed units) - solved eigenmode with its complex n_eff - type ModeSol
    ) -> (
        complex  # return = beta (rad/um) - complex propagation constant - type complex scalar
    ):
        # beta = n_eff k0.
        return self.n_eff * self.physics_vacuum_wavenumber

    # power loss from Im(n_eff), dB/cm (>= 0 for a decaying mode).
    @property
    def physics_loss_db_per_cm(
        self: ModeSol,  # self = mode (mixed units) - solved eigenmode with its complex n_eff - type ModeSol
    ) -> (
        float  # return = alpha (dB/cm) - power loss, >= 0 for a decaying mode - type float scalar
    ):
        # alpha = -(20 / ln 10) k0 Im(n_eff), with k0 in rad/um converted to rad/cm by 1e4.
        return float(-20.0 / math.log(10.0) * self.physics_vacuum_wavenumber * np.imag(self.n_eff) * 1e4)

    # fields at the quadrature points
    # field and permittivity bases restricted to one region, cached.
    def _cache_region_basis(
        self: ModeSol,  # self = mode (mixed units) - solved eigenmode with its bases and cache - type ModeSol
        region: str | None,  # region = region (1) - mesh subdomain name, or None for the whole window - type str | None
    ) -> tuple[
        Any,  # return[0] = field basis (1) - skfem field basis on the region - type Any
        Any,  # return[1] = material basis (1) - skfem P0 basis on the region - type Any
    ]:
        key = ("rb", region)
        # build the restricted bases on first use only.
        if key not in self._cache:
            # a named region restricts the field basis, None keeps the whole window.
            field_basis = self.basis.with_elements(region) if region is not None else self.basis
            # the same restriction for the permittivity basis.
            material_basis = self.basis0.with_elements(region) if region is not None else self.basis0
            self._cache[key] = (field_basis, material_basis)
        return self._cache[key]

    # physical-coordinate fields at the quadrature points of `region` (None = everywhere), plus the weights.
    # returns a dict — E (Ex, Ey, Es), H (eta0 H, three components), eps, dx (quadrature weight x |J|), x, y (um)
    # and rho = 1 + x/R (1 for a straight guide).
    def physics_quadrature_fields(
        self: ModeSol,  # self = mode (mixed units) - solved eigenmode with bases, solution and coefficients - type ModeSol
        region: str | None = None,  # region = region (1) - mesh subdomain name, or None for the whole window - type str | None
    ) -> (
        dict  # return = fields (mixed units) - E, eta0 H, eps, dx in um^2, x and y in um, and rho at the quadrature points - type dict
    ):
        key = ("qf", region)
        # a cached evaluation is returned as is.
        if key in self._cache:
            return self._cache[key]
        # b is the field basis and b0 the permittivity basis of the region.
        b, b0 = self._cache_region_basis(region)
        # transverse and longitudinal fields and the permittivity at the quadrature points.
        et, ez = b.interpolate(self.x)
        epsq = np.asarray(b0.interpolate(self.eps))
        xq = np.asarray(b.global_coordinates()[0])
        yq = np.asarray(b.global_coordinates()[1])
        # inverse permeability components imux, imuy, imus of the formulation.
        ex, ey, es, imux, imuy, imus = self.coeff(xq, epsq)
        Ex, Ey, Es = np.asarray(et[0]), np.asarray(et[1]), np.asarray(ez)
        k0, beta = self.physics_vacuum_wavenumber, self.physics_propagation_constant
        # eta0 H = (j / (k0 mu)) curl E, with d/ds -> -j beta (fields exp(-j beta s))
        Hx = 1j / k0 * imux * (np.asarray(ez.grad[1]) + 1j * beta * Ey)
        # eta0 H_y = (j / k0) (1/mu_y) (-j beta E_x - dE_s/dx).
        Hy = 1j / k0 * imuy * (-1j * beta * Ex - np.asarray(ez.grad[0]))
        # eta0 H_s = (j / k0) (1/mu_s) curl E_t.
        Hs = 1j / k0 * imus * np.asarray(et.curl)
        dx = b.dx
        # R is the bend radius in um, or None for a straight guide.
        R = self.radius_um
        # rho = 1 + x/R for a finite bend, and 1 for a straight guide.
        rho = np.ones_like(xq) if (R is None or not np.isfinite(R)) else 1.0 + xq / R
        # cache the evaluation for later integrals.
        out = dict(E=(Ex, Ey, Es), H=(Hx, Hy, Hs), eps=epsq, dx=dx, x=xq, y=yq, rho=rho)
        self._cache[key] = out
        return out

    # re of the integral of (E x eta0 H*) .
    # s over the region (twice the power, in units of 1/eta0).
    def physics_power(
        self: ModeSol,  # self = mode (mixed units) - solved eigenmode - type ModeSol
        region: str | None = None,  # region = region (1) - mesh subdomain name, or None for the whole window - type str | None
    ) -> (
        float  # return = 2 P (field units^2 um^2) - Re integral of (E x eta0 H*) . s, twice the power in units of 1/eta0 - type float scalar
    ):
        # q is the field evaluation at the quadrature points of the region.
        q = self.physics_quadrature_fields(region)
        Ex, Ey, _ = q["E"]
        Hx, Hy, _ = q["H"]
        # S_s = Re(E_x H_y* - E_y H_x*), the longitudinal Poynting component.
        Ss = np.real(Ex * np.conj(Hy) - Ey * np.conj(Hx))
        # integrate S_s with the quadrature weights.
        return float(np.sum(Ss * q["dx"]))

    # integral over the region of rho |E_t|^2 + |E_s'|^2 / rho — the physical |E|^2 with the volume element r/R.
    def physics_weighted_field_energy(
        self: ModeSol,  # self = mode (mixed units) - solved eigenmode - type ModeSol
        region: str | None = None,  # region = region (1) - mesh subdomain name, or None for the whole window - type str | None
    ) -> (
        float  # return = W (field units^2 um^2) - integral of rho |E_t|^2 + |E_s'|^2 / rho - type float scalar
    ):
        # q is the field evaluation and rho = r/R its volume factor.
        q = self.physics_quadrature_fields(region)
        Ex, Ey, Es = q["E"]
        rho = q["rho"]
        # integrate rho |E_t|^2 + |E_s'|^2 / rho with the quadrature weights.
        return float(np.sum((rho * (np.abs(Ex) ** 2 + np.abs(Ey) ** 2) + np.abs(Es) ** 2 / rho) * q["dx"]))

    # dn_eff/dn_region by first-order perturbation (Hellmann-Feynman, normalized by the Poynting power).
    # dn_eff/dn_i = n_i * int_i (rho |E_t|^2 + |E_s'|^2 / rho) / Re int (E x eta0 H*) .
    # s
    # this is the confinement factor of Robinson 2008.
    def physics_index_weight(
        self: ModeSol,  # self = mode (mixed units) - solved eigenmode - type ModeSol
        region: str,  # region = region (1) - mesh subdomain name - type str
    ) -> (
        float  # return = dn_eff/dn_i (1) - effective-index weight of the region - type float scalar
    ):
        # q is the field evaluation of the region.
        q = self.physics_quadrature_fields(region)
        # n_i = sqrt(Re mean eps) over the region.
        n_i = float(np.sqrt(np.real(np.mean(q["eps"]))))
        # dn_eff/dn_i = n_i * region field integral / whole-window Poynting integral.
        return n_i * self.physics_weighted_field_energy(region) / self.physics_power(None)

    # integral of Re(eps) (rho |E_t|^2 + |E_s|^2 / rho) over one region or the whole window.
    def physics_electric_energy(
        self: ModeSol,  # self = mode (mixed units) - solved eigenmode - type ModeSol
        reg: str | None,  # reg = region (1) - mesh subdomain name, or None for the whole window - type str | None
    ) -> (
        float  # return = U_e (field units^2 um^2) - electric-energy integral - type float scalar
    ):
        # q is the field evaluation and rho = r/R its volume factor.
        q = self.physics_quadrature_fields(reg)
        Ex, Ey, Es = q["E"]
        rho = q["rho"]
        # integrate Re(eps) (rho |E_t|^2 + |E_s|^2 / rho) with the quadrature weights.
        return float(np.sum(np.real(q["eps"]) * (rho * (np.abs(Ex) ** 2 + np.abs(Ey) ** 2)
                                                + np.abs(Es) ** 2 / rho) * q["dx"]))

    # electric-energy fraction int_i eps |E|^2 dV / int eps |E|^2 dV (physical volume element).
    def physics_energy_fraction(
        self: ModeSol,  # self = mode (mixed units) - solved eigenmode - type ModeSol
        region: str,  # region = region (1) - mesh subdomain name - type str
    ) -> (
        float  # return = energy fraction (1) - electric-energy fraction of the region - type float scalar
    ):
        # region energy / whole-window energy.
        return self.physics_electric_energy(region) / self.physics_electric_energy(None)

    # integral of |E|^2 over one region or the whole window.
    def physics_field_integral(
        self: ModeSol,  # self = mode (mixed units) - solved eigenmode - type ModeSol
        reg: str | None,  # reg = region (1) - mesh subdomain name, or None for the whole window - type str | None
    ) -> (
        float  # return = I (field units^2 um^2) - |E|^2 integral - type float scalar
    ):
        # q is the field evaluation of the region.
        q = self.physics_quadrature_fields(reg)
        # integrate |Ex|^2 + |Ey|^2 + |Es|^2 with the quadrature weights.
        return float(np.sum(sum(np.abs(c) ** 2 for c in q["E"]) * q["dx"]))

    # fraction of |E|^2 (positive definite) in a region.
    # Used to tell guided modes from PML and box modes.
    def physics_field_fraction(
        self: ModeSol,  # self = mode (mixed units) - solved eigenmode - type ModeSol
        region: str | None = None,  # region = region (1) - mesh subdomain name, or None for the whole window - type str | None
    ) -> (
        float  # return = field fraction (1) - share of the |E|^2 integral in the region - type float scalar
    ):
        # region integral / whole-window integral.
        return self.physics_field_integral(region) / self.physics_field_integral(None)

    # fraction of |E|^2 inside the PML layers (physical modes — << 1, spurious PML modes — large).
    def physics_pml_fraction(
        self: ModeSol,  # self = mode (mixed units) - solved eigenmode with its window - type ModeSol
    ) -> (
        float  # return = PML fraction (1) - share of the |E|^2 integral inside the PML layers - type float scalar
    ):
        domain = self.dom
        # without a window or PML layers no field lies in a PML.
        if domain is None or not (domain.pml_left_um or domain.pml_right_um):
            return 0.0
        fields = self.physics_quadrature_fields(None)
        # x is the lateral quadrature coordinate in um.
        x = fields["x"]
        inside = np.zeros_like(x, dtype=bool)
        # mark points within pml_right_um of the right edge.
        if domain.pml_right_um:
            # x > x_max - pml_right_um.
            inside |= x > domain.x_max - domain.pml_right_um
        # mark points within pml_left_um of the left edge.
        if domain.pml_left_um:
            # x < x_min + pml_left_um.
            inside |= x < domain.x_min + domain.pml_left_um
        # |E|^2 times the quadrature weight at each point.
        energy_weights = sum(np.abs(c) ** 2 for c in fields["E"]) * fields["dx"]
        # PML share of the total.
        return float(np.sum(energy_weights * inside) / np.sum(energy_weights))

    # |Ex|^2 / (|Ex|^2 + |Ey|^2) over the window — > 0.5 for a TE-like mode, < 0.5 for a TM-like mode.
    def physics_te_fraction(
        self: ModeSol,  # self = mode (mixed units) - solved eigenmode - type ModeSol
    ) -> (
        float  # return = TE fraction (1) - |Ex|^2 / (|Ex|^2 + |Ey|^2) over the window - type float scalar
    ):
        # q is the field evaluation over the whole window.
        q = self.physics_quadrature_fields(None)
        Ex, Ey, _ = q["E"]
        # integral of |Ex|^2.
        ex_energy = np.sum(np.abs(Ex) ** 2 * q["dx"])
        # integral of |Ey|^2.
        ey_energy = np.sum(np.abs(Ey) ** 2 * q["dx"])
        # the Ex share of the transverse field.
        return float(ex_energy / (ex_energy + ey_energy))

    # fraction of the Poynting power that flows in a region.
    def physics_power_fraction(
        self: ModeSol,  # self = mode (mixed units) - solved eigenmode - type ModeSol
        region: str,  # region = region (1) - mesh subdomain name - type str
    ) -> (
        float  # return = power fraction (1) - share of the Poynting power in the region - type float scalar
    ):
        # region power / whole-window power.
        return self.physics_power(region) / self.physics_power(None)

    # poynting effective area (int S)^2 / int S^2 over the whole window, um^2 (Afshar & Monro 2009 style).
    def physics_mode_area_um2(
        self: ModeSol,  # self = mode (mixed units) - solved eigenmode - type ModeSol
    ) -> (
        float  # return = A_eff (um^2) - Poynting effective area - type float scalar
    ):
        # q is the field evaluation over the whole window.
        q = self.physics_quadrature_fields(None)
        Ex, Ey, _ = q["E"]
        Hx, Hy, _ = q["H"]
        # S_s = Re(E_x H_y* - E_y H_x*), the longitudinal Poynting component.
        Ss = np.real(Ex * np.conj(Hy) - Ey * np.conj(Hx))
        # A_eff = (int S)^2 / int S^2.
        return float(np.sum(Ss * q["dx"]) ** 2 / np.sum(Ss ** 2 * q["dx"]))

    # lateral centre of the Poynting power, um (a bent mode moves outward, to x > 0).
    def physics_centroid_x_um(
        self: ModeSol,  # self = mode (mixed units) - solved eigenmode - type ModeSol
    ) -> (
        float  # return = x_c (um) - Poynting-weighted lateral centre - type float scalar
    ):
        # q is the field evaluation over the whole window.
        q = self.physics_quadrature_fields(None)
        Ex, Ey, _ = q["E"]
        Hx, Hy, _ = q["H"]
        # S_s = Re(E_x H_y* - E_y H_x*), the longitudinal Poynting component.
        Ss = np.real(Ex * np.conj(Hy) - Ey * np.conj(Hx))
        # x_c = int S x / int S.
        return float(np.sum(Ss * q["x"] * q["dx"]) / np.sum(Ss * q["dx"]))

    # signed overlap of the dominant transverse field with its mirror image in x (straight guides only).
    def physics_lateral_parity(
        self: ModeSol,  # self = mode (mixed units) - solved eigenmode - type ModeSol
    ) -> (
        float  # return = parity (1) - +1 for an even dominant field, -1 for an odd one, 0 for a zero field - type float scalar
    ):
        # q is the field evaluation over the whole window.
        q = self.physics_quadrature_fields(None)
        Ex, Ey, _ = q["E"]
        # F is the dominant transverse field - Ex for a TE-like mode, Ey otherwise.
        F = Ex if self.physics_te_fraction() > 0.5 else Ey
        # a, b - integrals of F over x > 0 and x < 0.
        # Re(a b*) / (|a| |b|) is +1 for an even field, -1 for an odd one.
        pos = q["x"] > 0
        # a is the integral of F over x > 0.
        a = np.sum((F * pos) * q["dx"])
        # b is the integral of F over x <= 0.
        b = np.sum((F * ~pos) * q["dx"])
        # a zero field has no parity.
        if abs(a) + abs(b) == 0:
            return 0.0
        # Re(a b*) / (|a| |b|), with 1e-300 guarding the division.
        return float(np.real(a * np.conj(b)) / (abs(a) * abs(b) + 1e-300))
