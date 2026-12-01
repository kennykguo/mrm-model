# Solve the modes of one cross-section as its temperature, wavelength or curvature changes.
from __future__ import annotations

import functools
import math
import time
from typing import Any

import numpy as np

from mrm.params.extraction import common
from mrm.params.extraction.mode_study.settings import Settings
from mrm.units import T0_K


# kappa t - order pi - atan(gamma_sub / kappa) - atan(gamma_cov / kappa), zero at the mode index N of a three-layer slab.
def physics_slab_dispersion_residual(
    N: float,  # N = N (1) - trial effective index - type float scalar
    k0: float,  # k0 = k0 (rad/um) - vacuum wavenumber 2 pi / lambda - type float scalar
    n_sub: float,  # n_sub = n_sub (1) - substrate-side index - type float scalar
    n_f: float,  # n_f = n_f (1) - film index - type float scalar
    n_cov: float,  # n_cov = n_cov (1) - cover-side index - type float scalar
    t_um: float,  # t_um = t (um) - film thickness - type float scalar
    pol: str,  # pol = polarization (1) - "TE", any other value TM - type str
    order: int,  # order = m (1) - mode order - type int scalar
) -> (
    float  # return = residual (rad) - transverse resonance phase mismatch - type float scalar
):
    # kappa = k0 sqrt(n_f^2 - N^2).
    kap = k0 * math.sqrt(n_f ** 2 - N ** 2)
    # gamma_sub = k0 sqrt(N^2 - n_sub^2).
    g1 = k0 * math.sqrt(N ** 2 - n_sub ** 2)
    # gamma_cov = k0 sqrt(N^2 - n_cov^2).
    g2 = k0 * math.sqrt(N ** 2 - n_cov ** 2)
    # TE and TM differ in the face phase.
    if pol == "TE":
        # TE uses gamma / kappa at each face.
        a1, a2 = math.atan(g1 / kap), math.atan(g2 / kap)
    else:
        # TM multiplies each gamma by n_f^2 / n_side^2.
        a1, a2 = math.atan(n_f ** 2 * g1 / (n_sub ** 2 * kap)), math.atan(n_f ** 2 * g2 / (n_cov ** 2 * kap))
    # kappa t - order pi - a1 - a2.
    return kap * t_um - order * math.pi - a1 - a2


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
    n_sub: float,  # n_sub = n_sub (1) - substrate-side index - type float scalar
    n_f: float,  # n_f = n_f (1) - film index - type float scalar
    n_cov: float,  # n_cov = n_cov (1) - cover-side index - type float scalar
    t_um: float,  # t_um = t (um) - film thickness - type float scalar
    lam_um: float,  # lam_um = lambda (um) - free-space wavelength - type float scalar
    pol: str = "TE",  # pol = polarization (1) - "TE", any other value TM - type str
    order: int = 0,  # order = m (1) - mode order - type int scalar
) -> (
    float | None  # return = N (1) - slab effective index, or None when the mode is cut off - type float | None
):
    from scipy.optimize import brentq
    # k0 = 2 pi / lambda in rad/um.
    k0 = 2 * math.pi / lam_um
    # a guided N lies between the larger side index and the film index.
    lo = max(n_sub, n_cov) + 1e-9
    hi = n_f - 1e-9
    # a film of no thickness guides nothing.
    if t_um <= 0:
        return None
    # the slab constants that brentq passes after the trial index N.
    args = (k0, n_sub, n_f, n_cov, t_um, pol, order)
    # no sign change over the guided range means the mode is cut off.
    if physics_slab_dispersion_residual(lo, *args) * physics_slab_dispersion_residual(hi, *args) > 0:
        return None
    # find the root by Brent's method.
    return brentq(physics_slab_dispersion_residual, lo, hi, args=args, xtol=1e-14)


# the mode solves (FEM)


# solve modes of one cross-section and retain at most two meshes.
# `solver_mode` selects one optical mode.
# `physics_effective_index`, `physics_group_index`, `physics_thermo_optic_slope`, and `physics_index_weights_fd` derive its properties.
# overrides use wavelength and radius in um, temperature in K, and dimensionless index changes.
# the mesh cache is keyed by geometry, domain, and scale.
# it removes the oldest entry when full.
class Extractor:

    # store the cross-section, settings, reference point, an empty mesh cache and the solve counters.
    def __init__(
        self: Extractor,  # self = extractor (mixed units) - mode solver being built - type Extractor
        xs: common.XSec,  # xs = cross-section (mixed units) - waveguide geometry and design wavelength in um - type common.XSec
        st: Settings,  # st = settings (mixed units) - mesh scale and finite-difference steps - type Settings
    ) -> (
        None  # return = None - set the cross-section, settings, reference point, cache and counters - type None
    ):
        self.xs = xs
        self.settings = st
        # reference temperature converted from C to K.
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
        self: Extractor,  # self = extractor (mixed units) - mode solver with its default cross-section - type Extractor
        xs: common.XSec | None = None,  # xs = cross-section (mixed units) - geometry, or None for the extractor's own - type common.XSec | None
        *,
        bent: bool,  # bent = bent flag (1) - True widens the outer side by 0.5 um without a PML - type bool
        pml: bool = False,  # pml = PML flag (1) - True adds the lateral PML layers - type bool
        R: float | None = None,  # R = R (um) - bend radius for the caustic, or None - type float | None
        pml_um: float = 1.0,  # pml_um = PML thickness (um) - outer PML thickness, half of it on the inner side - type float scalar
        pml_strength: float = 2.0,  # pml_strength = a (1) - PML stretch strength - type float scalar
        extra_um: float = 0.0,  # extra_um = extra (um) - additional outer room before the PML - type float scalar
    ) -> (
        common.Domain  # return = window (um) - computational window with any PML - type common.Domain
    ):
        xs = xs or self.xs
        # width converted from nm to um.
        width_um = xs.width_nm * 1e-3
        # the window bottom is at -1.5 um over a continuous BOX and -1.0 um otherwise.
        ymin = -1.5 if xs.below_box == "sio2" else -1.0
        # half-width is at least 2 um and at least 1.6 um beyond the guide edge.
        half_x_um = max(2.0, width_um / 2 + 1.6)
        # without a PML, the window is symmetric except for 0.5 um more on the outer side of a bend.
        if not pml:
            return common.Domain(-half_x_um, half_x_um + (0.5 if bent else 0.0), ymin, 1.5)
        # place the absorbing PML beyond the outer radiation caustic
        caustic_x_um = self.physics_caustic_um(xs, R)
        # the outer edge is 1.2 um beyond the caustic, plus the extra room and the PML.
        right = max(half_x_um, caustic_x_um + 1.2) + extra_um + pml_um
        # the inner PML is half the outer thickness.
        return common.Domain(-half_x_um - pml_um * 0.5, right, ymin, 1.5, pml_left_um=pml_um * 0.5, pml_right_um=pml_um,
                             pml_strength=pml_strength)

    # outer-side distance (um, from the guide centre) at which the bent mode becomes phase matched to the lateral radiation channel (the TE slab mode for a rib, the cladding for a strip).
    def physics_caustic_um(
        self: Extractor,  # self = extractor (mixed units) - mode solver with its reference point and TE0 guess - type Extractor
        xs: common.XSec,  # xs = cross-section (mixed units) - geometry and claddings - type common.XSec
        R: float | None,  # R = R (um) - bend radius, or None - type float | None
    ) -> (
        float  # return = x_c (um) - caustic distance from the guide centre, 2.0 without a radius - type float scalar
    ):
        indices = common.physics_material_indices(xs, self.lam0_um, self.t_ref_k)
        # a rib radiates into its TE slab mode, so solve the slab index with the slab thickness in um.
        n_slab = solver_slab_neff(indices["box"], indices["si"], indices["clad"], xs.slab_nm * 1e-3, self.lam0_um,
            "TE") if xs.validation_is_rib else None
        # the channel is the slab mode, or the higher cladding index for a strip or a cut-off slab.
        n_channel = n_slab if n_slab else max(indices["clad"], indices["box"])
        # n_guess is the stored TE0 n_eff, or 2.4 before the first solve.
        n_guess = getattr(self, "_neff_guess", 2.4)
        # n_guess R = n_channel (R + x) gives x = R (n_guess / n_channel - 1), and 2.0 um without a radius.
        return R * (n_guess / n_channel - 1.0) if R else 2.0

    # the cached FemProblem (mesh and assembled operators) of a geometry, window and mesh scale.
    def cache_problem(
        self: Extractor,  # self = extractor (mixed units) - mode solver with its mesh cache - type Extractor
        xs: common.XSec,  # xs = cross-section (mixed units) - geometry to mesh - type common.XSec
        dom: common.Domain,  # dom = window (um) - computational window - type common.Domain
        scale: float,  # scale = mesh scale (1) - multiplier of every element size - type float scalar
    ) -> (
        common.FemProblem  # return = problem (mixed units) - cached mesh and assembled operators - type common.FemProblem
    ):
        # the key holds every geometry field, the window and the scale.
        key = (xs.name, xs.width_nm, xs.film_nm, xs.slab_nm, xs.sidewall_deg, xs.box_um, xs.below_box,
               tuple(sorted(dom.packing_artefact_record().items())), scale)
        # mesh and assemble only on a cache miss.
        if key not in self._problems:
            started = time.time()
            mesh_spec = common.MeshSpec(scale=scale)
            mesh = common.assembly_mesh(xs, dom, mesh_spec)
            if len(self._problems) >= 2:                       # bound memory — retain at most two meshes
                # drop the oldest entry and collect its memory.
                self._problems.pop(next(iter(self._problems)))
                import gc
                gc.collect()
            self._problems[key] = common.FemProblem(mesh)
            # log the mesh size and the meshing time in s.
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
        self: Extractor,  # self = extractor (mixed units) - mode solver with its cache and TE0 guess - type Extractor
        *,
        lam: float | None = None,  # lam = lambda (um) - wavelength, or None for lambda0 - type float | None
        t_k: float | None = None,  # t_k = T (K) - temperature, or None for T_ref - type float | None
        R: float | None = None,  # R = R (um) - bend radius, or None for a straight guide - type float | None
        form: str = "exact",  # form = formulation (1) - bend formulation "exact" or "isotropic" - type str
        xs: common.XSec | None = None,  # xs = cross-section (mixed units) - geometry, or None for the extractor's own - type common.XSec | None
        scale: float | None = None,  # scale = mesh scale (1) - mesh scale, or None for settings.mesh_scale - type float | None
        dn: dict | None = None,  # dn = delta n (1) - index changes keyed by material, or None - type dict | None
        family: str = "TE0",  # family = family (1) - mode family TE0, TM0 or TE1 - type str
        pml: bool = False,  # pml = PML flag (1) - True adds the lateral PML - type bool
        pml_um: float = 1.0,  # pml_um = PML thickness (um) - outer PML thickness - type float scalar
        pml_strength: float = 2.0,  # pml_strength = a (1) - PML stretch strength - type float scalar
        extra_um: float = 0.0,  # extra_um = extra (um) - additional outer room before the PML - type float scalar
        si_level: str = "frey",  # si_level = Si level (1) - "frey" or "li" Si index level - type str
        num_modes: int | None = None,  # num_modes = modes (1) - eigenmodes to solve, or None for the default count - type int | None
        n_guess: float | None = None,  # n_guess = n_guess (1) - shift-invert guess, or None for the stored TE0 guess - type float | None
        near: float | None = None,  # near = n_near (1) - index to pick near, or None - type float | None
        near_tol: float = 0.005,  # near_tol = tolerance (1) - index tolerance of the near pick - type float scalar
    ) -> (
        common.ModeSol  # return = mode (mixed units) - selected eigenmode of the family - type common.ModeSol
    ):
        xs = xs or self.xs
        # an unset wavelength takes lambda0.
        lam = self.lam0_um if lam is None else lam
        # an unset temperature takes T_ref.
        t_k = self.t_ref_k if t_k is None else t_k
        # an unset scale takes the production mesh scale.
        scale = self.settings.mesh_scale if scale is None else scale
        # a radius makes the window bent.
        dom = self.assembly_window(xs, bent=R is not None, pml=pml, R=R, pml_um=pml_um, pml_strength=pml_strength,
                          extra_um=extra_um)
        problem = self.cache_problem(xs, dom, scale)
        indices = common.physics_material_indices(xs, lam, t_k, si_level=si_level, dn=dn)
        guess = getattr(self, "_neff_guess", None)
        # other families use only the given guess.
        if family != "TE0":
            guess = n_guess
        elif n_guess is not None:
            # a given guess replaces the stored TE0 guess.
            guess = n_guess
        # 6 modes with a PML or another family, 3 otherwise, unless num_modes is given.
        n_modes = num_modes or (6 if (pml or family != "TE0") else 3)
        started = time.time()
        # shift-invert at 1.002 times the guess when there is one.
        solutions = problem.solver_modes(indices, lam, radius_um=R, formulation=form, dom=dom, num_modes=n_modes,
                          n_guess=(guess * 1.002 if guess else None))
        # count the solve and its wall time in s.
        self.nsolves += 1
        self.solve_seconds += time.time() - started
        if self.nsolves % 4 == 0:                           # release solver buffers to limit resident memory
            import gc
            gc.collect()
        # with a PML, TE0 is picked near the n_eff of the same solve without PML.
        if near is None and family == "TE0" and pml:
            near = self.physics_effective_index(lam=lam, t_k=t_k, R=R, form=form, xs=xs, scale=scale, dn=dn, si_level=si_level)
        max_neff = None
        if family == "TE1":       # below TE0 (which may be absent from a shifted eigen window)
            # at least 0.01 below the TE0 n_eff.
            max_neff = self.physics_effective_index(lam=lam, t_k=t_k, R=R, form=form, xs=xs, scale=scale, dn=dn, si_level=si_level) - 0.01
        # TE0 needs 0.3 of its power in the core, the other families 0.05.
        selected = common.helper_pick_mode(solutions, family, core_regions=("core",),
            min_core_power=0.3 if family == "TE0" else 0.05,
                               near=near, near_tol=near_tol, max_neff=max_neff)
        # the first TE0 solve sets the shift-invert guess for the later ones.
        if family == "TE0" and guess is None:
            self._neff_guess = float(np.real(selected.n_eff))
        return selected

    # re(n_eff) of `solver_mode` with the same keywords.
    def physics_effective_index(
        self: Extractor,  # self = extractor (mixed units) - mode solver - type Extractor
        **kw: Any,  # kw = solve options (mixed units) - keywords of solver_mode - type Any
    ) -> (
        float  # return = n_eff (1) - real effective index of the selected mode - type float scalar
    ):
        # Re(n_eff) of the selected mode.
        return float(np.real(self.solver_mode(**kw).n_eff))

    # (n_eff, n_g, error estimate of n_g), with material dispersion.
    # n_g = n_eff - lambda dn_eff/dlambda, by a central difference of step h (um).
    # with rich=True a second step
    # h/2 and one Richardson step are added.
    # the error estimate is then the Richardson correction (else nan).
    def physics_group_index(
        self: Extractor,  # self = extractor (mixed units) - mode solver with its settings - type Extractor
        *,
        lam: float | None = None,  # lam = lambda (um) - wavelength, or None for lambda0 - type float | None
        h: float | None = None,  # h = h (um) - wavelength step, or None for settings.dlam_um - type float | None
        rich: bool = False,  # rich = Richardson flag (1) - True adds the h/2 step and an error estimate - type bool
        **kw: Any,  # kw = solve options (mixed units) - other keywords of solver_mode - type Any
    ) -> tuple[
        float,  # return[0] = n_eff (1) - effective index at lambda - type float scalar
        float,  # return[1] = n_g (1) - group index n_eff - lambda dn_eff/dlambda - type float scalar
        float,  # return[2] = n_g error (1) - Richardson error estimate, NaN without rich - type float scalar
    ]:
        # an unset wavelength takes lambda0.
        lam = self.lam0_um if lam is None else lam
        # an unset step takes settings.dlam_um.
        h = self.settings.dlam_um if h is None else h
        # f is n_eff as a function of wavelength l with the other keywords fixed.
        f = functools.partial(physics_effective_index_at_wavelength, extractor=self, options=kw)
        neff = f(lam)
        # dn_eff/dlambda by central difference and its error.
        d_effective_index_d_wavelength, index_wavelength_derivative_error = common.physics_central_difference(
            f, lam, h, richardson_steps=rich
        )
        # n_g = n_eff - lambda dn_eff/dlambda, with error lambda times the derivative error.
        return (
            neff,
            neff - lam * d_effective_index_d_wavelength,
            (lam * index_wavelength_derivative_error if rich else float("nan")),
        )

    # dn_eff/dT (1/K) by a central difference of step settings.dt_k about t_k (K).
    def physics_thermo_optic_slope(
        self: Extractor,  # self = extractor (mixed units) - mode solver with its settings - type Extractor
        *,
        t_k: float | None = None,  # t_k = T (K) - temperature, or None for T_ref - type float | None
        **kw: Any,  # kw = solve options (mixed units) - other keywords of solver_mode - type Any
    ) -> (
        float  # return = dn_eff/dT (1/K) - thermo-optic slope of the mode - type float scalar
    ):
        # an unset temperature takes T_ref.
        t_k = self.t_ref_k if t_k is None else t_k
        # h is the temperature step settings.dt_k in K.
        h = self.settings.dt_k
        # (n_eff(T + h) - n_eff(T - h)) / (2 h).
        return (self.physics_effective_index(t_k=t_k + h, **kw) - self.physics_effective_index(t_k=t_k - h, **kw)) / (2 * h)

    # index weights dn_eff/dn_i of each material, by central differences of step settings.dn_idx in its index.
    # the materials are si, box, clad, and air where the substrate below the BOX is removed.
    def physics_index_weights_fd(
        self: Extractor,  # self = extractor (mixed units) - mode solver with its settings - type Extractor
        **kw: Any,  # kw = solve options (mixed units) - keywords of solver_mode - type Any
    ) -> (
        dict  # return = weights (1) - dn_eff/dn_i keyed by material - type dict
    ):
        index_step = self.settings.dn_idx
        # air is a material only where the substrate below the BOX is removed.
        materials = ["si", "box", "clad"] + (["air"] if self.xs.below_box == "air" else [])
        weights = {}
        # central difference in each material index.
        for mname in materials:
            # (n_eff(n_i + dn) - n_eff(n_i - dn)) / (2 dn).
            weights[mname] = (self.physics_effective_index(dn={mname: +index_step}, **kw) - self.physics_effective_index(dn={mname: -index_step},
                **kw)) / (2 * index_step)
        return weights


# n_eff of one extractor at wavelength l (um) with its other solve keywords fixed, for a central difference in wavelength.
def physics_effective_index_at_wavelength(
    l: float,  # l = lambda (um) - wavelength - type float scalar
    *,
    extractor: Extractor,  # extractor = extractor (mixed units) - mode solver of the cross-section - type Extractor
    options: dict,  # options = solve options (mixed units) - other keywords of solver_mode - type dict
) -> (
    float  # return = n_eff (1) - real effective index of the selected mode - type float scalar
):
    # the extractor's effective index with the wavelength replaced by l.
    return extractor.physics_effective_index(lam=l, **options)
