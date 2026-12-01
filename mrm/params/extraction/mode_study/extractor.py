# Solve the modes of one cross-section as its temperature, wavelength or curvature changes.
from __future__ import annotations

import math
import time

import numpy as np

from mrm.params.extraction import common
from mrm.params.extraction.mode_study.settings import Settings
from mrm.units import T0_K


# exact effective index of a three-layer slab (film n_f of thickness t_um between n_sub and n_cov).
# TE — E parallel to the film.
# TM — H parallel.
# `order` is the mode order.
# None if the mode is cut off.
# it solves
# kappa t = order pi + atan(gamma_sub / kappa) + atan(gamma_cov / kappa)
# kappa   = k0 sqrt(n_f^2 - N^2)
# gamma   = k0 sqrt(N^2 - n_side^2)     (n_side — n_sub or n_cov)
# for N.
# for TM, each gamma is multiplied by n_f^2 / n_side^2.
# each atan is half the phase shift of total internal reflection at that face.
def solver_slab_neff(
    n_sub: float,
    n_f: float,
    n_cov: float,
    t_um: float,
    lam_um: float,
    pol: str = "TE",
    order: int = 0,
) -> float | None:
    from scipy.optimize import brentq
    k0 = 2 * math.pi / lam_um
    lo = max(n_sub, n_cov) + 1e-9
    hi = n_f - 1e-9
    if t_um <= 0:
        return None

    def physics_slab_dispersion_residual(N):
        kap = k0 * math.sqrt(n_f ** 2 - N ** 2)
        g1 = k0 * math.sqrt(N ** 2 - n_sub ** 2)
        g2 = k0 * math.sqrt(N ** 2 - n_cov ** 2)
        if pol == "TE":
            a1, a2 = math.atan(g1 / kap), math.atan(g2 / kap)
        else:
            a1, a2 = math.atan(n_f ** 2 * g1 / (n_sub ** 2 * kap)), math.atan(n_f ** 2 * g2 / (n_cov ** 2 * kap))
        return kap * t_um - order * math.pi - a1 - a2
    if physics_slab_dispersion_residual(lo) * physics_slab_dispersion_residual(hi) > 0:
        return None
    return brentq(physics_slab_dispersion_residual, lo, hi, xtol=1e-14)


# the mode solves (FEM)


# solve modes of one cross-section and retain at most two meshes.
# `solver_mode` selects one optical mode.
# `physics_effective_index`, `physics_group_index`, `physics_thermo_optic_slope`, and `physics_index_weights_fd` derive its properties.
# overrides use wavelength and radius in um, temperature in K, and dimensionless index changes.
# the mesh cache is keyed by geometry, domain, and scale.
# it removes the oldest entry when full.
class Extractor:

    def __init__(
        self: Extractor,
        xs: common.XSec,
        st: Settings,
    ) -> None:
        self.xs = xs
        self.settings = st
        self.t_ref_k = common.T_REF_C + T0_K
        self.lam0_um = xs.lam0_um
        self._problems: dict = {}
        self.nsolves = 0
        self.solve_seconds = 0.0

    # windows
    # the FEM window (um) for a straight or bent guide.
    # Without a PML the window is +-2 um or more (0.5 um wider on the outer side of a bend).
    # with a PML, the outer side reaches 1.2 um beyond the radiation caustic, plus `extra_um` and the PML thickness `pml_um`.
    def assembly_window(
        self: Extractor,
        xs: common.XSec | None = None,
        *,
        bent: bool,
        pml: bool = False,
        R: float | None = None,
        pml_um: float = 1.0,
        pml_strength: float = 2.0,
        extra_um: float = 0.0,
    ) -> common.Domain:
        xs = xs or self.xs
        width_um = xs.width_nm * 1e-3
        ymin = -1.5 if xs.below_box == "sio2" else -1.0
        half_x_um = max(2.0, width_um / 2 + 1.6)
        if not pml:
            return common.Domain(-half_x_um, half_x_um + (0.5 if bent else 0.0), ymin, 1.5)
        # place the absorbing PML beyond the outer radiation caustic
        caustic_x_um = self.physics_caustic_um(xs, R)
        right = max(half_x_um, caustic_x_um + 1.2) + extra_um + pml_um
        return common.Domain(-half_x_um - pml_um * 0.5, right, ymin, 1.5, pml_left_um=pml_um * 0.5, pml_right_um=pml_um,
                             pml_strength=pml_strength)

    # outer-side distance (um, from the guide centre) at which the bent mode becomes phase matched to the lateral radiation channel (the TE slab mode for a rib, the cladding for a strip).
    def physics_caustic_um(
        self: Extractor,
        xs: common.XSec,
        R: float | None,
    ) -> float:
        indices = common.physics_material_indices(xs, self.lam0_um, self.t_ref_k)
        n_slab = solver_slab_neff(indices["box"], indices["si"], indices["clad"], xs.slab_nm * 1e-3, self.lam0_um,
            "TE") if xs.validation_is_rib else None
        n_channel = n_slab if n_slab else max(indices["clad"], indices["box"])
        n_guess = getattr(self, "_neff_guess", 2.4)
        return R * (n_guess / n_channel - 1.0) if R else 2.0

    # the cached FemProblem (mesh and assembled operators) of a geometry, window and mesh scale.
    def cache_problem(
        self: Extractor,
        xs: common.XSec,
        dom: common.Domain,
        scale: float,
    ):
        key = (xs.name, xs.width_nm, xs.film_nm, xs.slab_nm, xs.sidewall_deg, xs.box_um, xs.below_box,
               tuple(sorted(dom.packing_artefact_record().items())), scale)
        if key not in self._problems:
            started = time.time()
            mesh_spec = common.MeshSpec(scale=scale)
            mesh = common.assembly_mesh(xs, dom, mesh_spec)
            if len(self._problems) >= 2:                       # bound memory — retain at most two meshes
                self._problems.pop(next(iter(self._problems)))
                import gc
                gc.collect()
            self._problems[key] = common.FemProblem(mesh)
            common.io_log_progress(f"  mesh {xs.name} w={xs.width_nm} t={xs.film_nm} s={xs.slab_nm} scale={scale} "
                       f"x=[{dom.x_min:.2f},{dom.x_max:.2f}] pml={dom.pml_right_um} -> {self._problems[key].ntri} tri, "
                       f"{self._problems[key].ndofs} dofs ({time.time() - started:.1f} s)")
        return self._problems[key]

    # one solve
    # one FEM mode solve.
    # returns the picked mode of `family` (TE0, TM0 or TE1).
    # lam (um), t_k (K) and R (um, None = straight) default to lambda0, T_ref and straight.
    # `form` is the bend
    # formulation ("exact" or "isotropic"), `dn` adds to the material indices, `si_level` picks the Si index level.
    # with a PML, TE0 is picked near the n_eff of the same solve without PML.
    # TE1 is searched below TE0.
    # the first TE0 solve sets the shift-invert guess for the later ones.
    def solver_mode(
        self: Extractor,
        *,
        lam: float | None = None,
        t_k: float | None = None,
        R: float | None = None,
        form: str = "exact",
        xs: common.XSec | None = None,
        scale: float | None = None,
        dn: dict | None = None,
        family: str = "TE0",
        pml: bool = False,
        pml_um: float = 1.0,
        pml_strength: float = 2.0,
        extra_um: float = 0.0,
        si_level: str = "frey",
        num_modes: int | None = None,
        n_guess: float | None = None,
        near: float | None = None,
        near_tol: float = 0.005,
    ) -> common.ModeSol:
        xs = xs or self.xs
        lam = self.lam0_um if lam is None else lam
        t_k = self.t_ref_k if t_k is None else t_k
        scale = self.settings.mesh_scale if scale is None else scale
        dom = self.assembly_window(xs, bent=R is not None, pml=pml, R=R, pml_um=pml_um, pml_strength=pml_strength,
                          extra_um=extra_um)
        problem = self.cache_problem(xs, dom, scale)
        indices = common.physics_material_indices(xs, lam, t_k, si_level=si_level, dn=dn)
        guess = getattr(self, "_neff_guess", None)
        if family != "TE0":
            guess = n_guess
        elif n_guess is not None:
            guess = n_guess
        n_modes = num_modes or (6 if (pml or family != "TE0") else 3)
        started = time.time()
        solutions = problem.solver_modes(indices, lam, radius_um=R, formulation=form, dom=dom, num_modes=n_modes,
                          n_guess=(guess * 1.002 if guess else None))
        self.nsolves += 1
        self.solve_seconds += time.time() - started
        if self.nsolves % 4 == 0:                           # release solver buffers to limit resident memory
            import gc
            gc.collect()
        if near is None and family == "TE0" and pml:
            near = self.physics_effective_index(lam=lam, t_k=t_k, R=R, form=form, xs=xs, scale=scale, dn=dn, si_level=si_level)
        max_neff = None
        if family == "TE1":       # below TE0 (which may be absent from a shifted eigen window)
            max_neff = self.physics_effective_index(lam=lam, t_k=t_k, R=R, form=form, xs=xs, scale=scale, dn=dn, si_level=si_level) - 0.01
        selected = common.helper_pick_mode(solutions, family, core_regions=("core",),
            min_core_power=0.3 if family == "TE0" else 0.05,
                               near=near, near_tol=near_tol, max_neff=max_neff)
        if family == "TE0" and guess is None:
            self._neff_guess = float(np.real(selected.n_eff))
        return selected

    # re(n_eff) of `solver_mode` with the same keywords.
    def physics_effective_index(
        self: Extractor,
        **kw,
    ) -> float:
        return float(np.real(self.solver_mode(**kw).n_eff))

    # (n_eff, n_g, error estimate of n_g), with material dispersion.
    # n_g = n_eff - lambda dn_eff/dlambda, by a central difference of step h (um).
    # with rich=True a second step
    # h/2 and one Richardson step are added.
    # the error estimate is then the Richardson correction (else nan).
    def physics_group_index(
        self: Extractor,
        *,
        lam: float | None = None,
        h: float | None = None,
        rich: bool = False,
        **kw,
    ) -> tuple[
        float,
        float,
        float,
    ]:
        lam = self.lam0_um if lam is None else lam
        h = self.settings.dlam_um if h is None else h
        f = lambda l: self.physics_effective_index(lam=l, **kw)
        neff = f(lam)
        d_effective_index_d_wavelength, index_wavelength_derivative_error = common.physics_central_difference(
            f, lam, h, richardson_steps=rich
        )
        return (
            neff,
            neff - lam * d_effective_index_d_wavelength,
            (lam * index_wavelength_derivative_error if rich else float("nan")),
        )

    # dn_eff/dT (1/K) by a central difference of step settings.dt_k about t_k (K).
    def physics_thermo_optic_slope(
        self: Extractor,
        *,
        t_k: float | None = None,
        **kw,
    ) -> float:
        t_k = self.t_ref_k if t_k is None else t_k
        h = self.settings.dt_k
        return (self.physics_effective_index(t_k=t_k + h, **kw) - self.physics_effective_index(t_k=t_k - h, **kw)) / (2 * h)

    # index weights dn_eff/dn_i of each material, by central differences of step settings.dn_idx in its index.
    # the materials are si, box, clad, and air where the substrate below the BOX is removed.
    def physics_index_weights_fd(
        self: Extractor,
        **kw,
    ) -> dict:
        index_step = self.settings.dn_idx
        materials = ["si", "box", "clad"] + (["air"] if self.xs.below_box == "air" else [])
        weights = {}
        for mname in materials:
            weights[mname] = (self.physics_effective_index(dn={mname: +index_step}, **kw) - self.physics_effective_index(dn={mname: -index_step},
                **kw)) / (2 * index_step)
        return weights
