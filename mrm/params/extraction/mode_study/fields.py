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
        self: ModeSol,
    ) -> float:
        return 2 * math.pi / self.lam_um

    # propagation constant, rad/um.
    @property
    def physics_propagation_constant(
        self: ModeSol,
    ) -> complex:
        return self.n_eff * self.physics_vacuum_wavenumber

    # power loss from Im(n_eff), dB/cm (>= 0 for a decaying mode).
    @property
    def physics_loss_db_per_cm(
        self: ModeSol,
    ) -> float:
        return float(-20.0 / math.log(10.0) * self.physics_vacuum_wavenumber * np.imag(self.n_eff) * 1e4)

    # fields at the quadrature points
    def _cache_region_basis(
        self: ModeSol,
        region,
    ):
        key = ("rb", region)
        if key not in self._cache:
            field_basis = self.basis.with_elements(region) if region is not None else self.basis
            material_basis = self.basis0.with_elements(region) if region is not None else self.basis0
            self._cache[key] = (field_basis, material_basis)
        return self._cache[key]

    # physical-coordinate fields at the quadrature points of `region` (None = everywhere), plus the weights.
    # returns a dict — E (Ex, Ey, Es), H (eta0 H, three components), eps, dx (quadrature weight x |J|), x, y (um)
    # and rho = 1 + x/R (1 for a straight guide).
    def physics_quadrature_fields(
        self: ModeSol,
        region=None,
    ):
        key = ("qf", region)
        if key in self._cache:
            return self._cache[key]
        b, b0 = self._cache_region_basis(region)
        et, ez = b.interpolate(self.x)
        epsq = np.asarray(b0.interpolate(self.eps))
        xq = np.asarray(b.global_coordinates()[0])
        yq = np.asarray(b.global_coordinates()[1])
        ex, ey, es, imux, imuy, imus = self.coeff(xq, epsq)
        Ex, Ey, Es = np.asarray(et[0]), np.asarray(et[1]), np.asarray(ez)
        k0, beta = self.physics_vacuum_wavenumber, self.physics_propagation_constant
        # eta0 H = (j / (k0 mu)) curl E, with d/ds -> -j beta (fields exp(-j beta s))
        Hx = 1j / k0 * imux * (np.asarray(ez.grad[1]) + 1j * beta * Ey)
        Hy = 1j / k0 * imuy * (-1j * beta * Ex - np.asarray(ez.grad[0]))
        Hs = 1j / k0 * imus * np.asarray(et.curl)
        dx = b.dx
        R = self.radius_um
        rho = np.ones_like(xq) if (R is None or not np.isfinite(R)) else 1.0 + xq / R
        out = dict(E=(Ex, Ey, Es), H=(Hx, Hy, Hs), eps=epsq, dx=dx, x=xq, y=yq, rho=rho)
        self._cache[key] = out
        return out

    # re of the integral of (E x eta0 H*) .
    # s over the region (twice the power, in units of 1/eta0).
    def physics_power(
        self: ModeSol,
        region=None,
    ) -> float:
        q = self.physics_quadrature_fields(region)
        Ex, Ey, _ = q["E"]
        Hx, Hy, _ = q["H"]
        Ss = np.real(Ex * np.conj(Hy) - Ey * np.conj(Hx))
        return float(np.sum(Ss * q["dx"]))

    # integral over the region of rho |E_t|^2 + |E_s'|^2 / rho — the physical |E|^2 with the volume element r/R.
    def physics_weighted_field_energy(
        self: ModeSol,
        region=None,
    ) -> float:
        q = self.physics_quadrature_fields(region)
        Ex, Ey, Es = q["E"]
        rho = q["rho"]
        return float(np.sum((rho * (np.abs(Ex) ** 2 + np.abs(Ey) ** 2) + np.abs(Es) ** 2 / rho) * q["dx"]))

    # dn_eff/dn_region by first-order perturbation (Hellmann-Feynman, normalized by the Poynting power).
    # dn_eff/dn_i = n_i * int_i (rho |E_t|^2 + |E_s'|^2 / rho) / Re int (E x eta0 H*) .
    # s
    # this is the confinement factor of Robinson 2008.
    def physics_index_weight(
        self: ModeSol,
        region,
    ) -> float:
        q = self.physics_quadrature_fields(region)
        n_i = float(np.sqrt(np.real(np.mean(q["eps"]))))
        return n_i * self.physics_weighted_field_energy(region) / self.physics_power(None)

    # electric-energy fraction int_i eps |E|^2 dV / int eps |E|^2 dV (physical volume element).
    def physics_energy_fraction(
        self: ModeSol,
        region,
    ) -> float:
        def physics_electric_energy(reg):
            q = self.physics_quadrature_fields(reg)
            Ex, Ey, Es = q["E"]
            rho = q["rho"]
            return float(np.sum(np.real(q["eps"]) * (rho * (np.abs(Ex) ** 2 + np.abs(Ey) ** 2)
                                                    + np.abs(Es) ** 2 / rho) * q["dx"]))
        return physics_electric_energy(region) / physics_electric_energy(None)

    # fraction of |E|^2 (positive definite) in a region.
    # Used to tell guided modes from PML and box modes.
    def physics_field_fraction(
        self: ModeSol,
        region=None,
    ) -> float:
        def physics_field_integral(reg):
            q = self.physics_quadrature_fields(reg)
            return float(np.sum(sum(np.abs(c) ** 2 for c in q["E"]) * q["dx"]))
        return physics_field_integral(region) / physics_field_integral(None)

    # fraction of |E|^2 inside the PML layers (physical modes — << 1, spurious PML modes — large).
    def physics_pml_fraction(
        self: ModeSol,
    ) -> float:
        domain = self.dom
        if domain is None or not (domain.pml_left_um or domain.pml_right_um):
            return 0.0
        fields = self.physics_quadrature_fields(None)
        x = fields["x"]
        inside = np.zeros_like(x, dtype=bool)
        if domain.pml_right_um:
            inside |= x > domain.x_max - domain.pml_right_um
        if domain.pml_left_um:
            inside |= x < domain.x_min + domain.pml_left_um
        energy_weights = sum(np.abs(c) ** 2 for c in fields["E"]) * fields["dx"]
        return float(np.sum(energy_weights * inside) / np.sum(energy_weights))

    # |Ex|^2 / (|Ex|^2 + |Ey|^2) over the window — > 0.5 for a TE-like mode, < 0.5 for a TM-like mode.
    def physics_te_fraction(
        self: ModeSol,
    ) -> float:
        q = self.physics_quadrature_fields(None)
        Ex, Ey, _ = q["E"]
        ex_energy = np.sum(np.abs(Ex) ** 2 * q["dx"])
        ey_energy = np.sum(np.abs(Ey) ** 2 * q["dx"])
        return float(ex_energy / (ex_energy + ey_energy))

    # fraction of the Poynting power that flows in a region.
    def physics_power_fraction(
        self: ModeSol,
        region,
    ) -> float:
        return self.physics_power(region) / self.physics_power(None)

    # poynting effective area (int S)^2 / int S^2 over the whole window, um^2 (Afshar & Monro 2009 style).
    def physics_mode_area_um2(
        self: ModeSol,
    ) -> float:
        q = self.physics_quadrature_fields(None)
        Ex, Ey, _ = q["E"]
        Hx, Hy, _ = q["H"]
        Ss = np.real(Ex * np.conj(Hy) - Ey * np.conj(Hx))
        return float(np.sum(Ss * q["dx"]) ** 2 / np.sum(Ss ** 2 * q["dx"]))

    # lateral centre of the Poynting power, um (a bent mode moves outward, to x > 0).
    def physics_centroid_x_um(
        self: ModeSol,
    ) -> float:
        q = self.physics_quadrature_fields(None)
        Ex, Ey, _ = q["E"]
        Hx, Hy, _ = q["H"]
        Ss = np.real(Ex * np.conj(Hy) - Ey * np.conj(Hx))
        return float(np.sum(Ss * q["x"] * q["dx"]) / np.sum(Ss * q["dx"]))

    # signed overlap of the dominant transverse field with its mirror image in x (straight guides only).
    def physics_lateral_parity(
        self: ModeSol,
    ) -> float:
        q = self.physics_quadrature_fields(None)
        Ex, Ey, _ = q["E"]
        F = Ex if self.physics_te_fraction() > 0.5 else Ey
        # a, b - integrals of F over x > 0 and x < 0.
        # Re(a b*) / (|a| |b|) is +1 for an even field, -1 for an odd one.
        pos = q["x"] > 0
        a = np.sum((F * pos) * q["dx"])
        b = np.sum((F * ~pos) * q["dx"])
        if abs(a) + abs(b) == 0:
            return 0.0
        return float(np.real(a * np.conj(b)) / (abs(a) * abs(b) + 1e-300))
