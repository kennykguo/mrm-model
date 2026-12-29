"""Fit linewidth and heater-dependent extinction against the LIGHTMATTER_2025 spectra."""
from __future__ import annotations

from functools import partial
from mrm.validation.targets_io import Target

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any
import numpy as np
from mrm.calibration.fit_problem import Param, Problem
from mrm.validation import replicas
from mrm.calibration.protocols.inputs import (
    BENCH,
    Context,
    LEAF_ALPHA_OTHER,
    LEAF_COUPLER_DISPERSION,
    LEAF_DLN_ALPHA_DT_HEATER,
    LEAF_DLN_ALPHA_DT_RING,
    LEAF_Q_LOADED,
)


# CAL-1 + CAL-2 - Q_L, the coupling branch, the extinction mechanism
# notch depth (dB) seen through an instrument floor F (dB) — the floor adds 10^(-F/10) to the through minimum.
def physics_instrument_notch_depth(
    depth_db: float | Sequence[float] | np.ndarray,  # depth_db = D (dB) - ideal through-port notch depth at one voltage or across the voltage sweep, scalar or vector of length equal to the number of voltages - type float | Sequence[float] | np.ndarray
    floor_db: float,  # floor_db = F (dB) - instrument floor expressed as positive attenuation below the reference power - type float scalar
) -> (
    float | list[float]  # return = D_seen (dB) - notch depth with the instrumental background power included - type float | list[float]
):
    depth = np.asarray(depth_db, dtype=float)
    # Convert each positive attenuation to normalized transmitted power, add the instrument background, then convert the sum back to notch depth in dB.
    return (-10.0 * np.log10(10.0 ** (-depth / 10.0) + 10.0 ** (-float(floor_db) / 10.0))).tolist()


# the extinction mechanisms of uncertainty.er_mechanism, and the leaf each one frees.
# dispersion - the leaf declares no range, so 0-4 %/nm are fit bounds only.
# they are about 3x the femwell coupler slope of 1.3-1.5 %/nm (docs/research/05_TOOLS.md, test t02) - the rib160 artefact gives 0.77 %/nm.
# the ~2.9 %/nm estimate of the design critique must not set them - it comes from the 17 dB notch after 13 nm of tuning, which is the held-out 1.5 V point (VAL-2).
# Without a declared prior the half-prior rule cannot apply.
ER_MECHANISMS = {
    "dispersion": Param("dln_kappa2_through", LEAF_COUPLER_DISPERSION, 0.0, 0.04, 0.014, unit="1/nm",
                        declared_prior=False,
                        prior_source="fit bounds 0-4 %/nm (no declared leaf range; ~3x femwell 1.3-1.5 %/nm, 05 "
                                     "t02; rib160 artefact 0.77 %/nm)"),
    "ring_t_loss": Param("dln_alpha_dt_ring", LEAF_DLN_ALPHA_DT_RING, 0.0, 0.005, 0.002, unit="1/K",
                         prior_source="leaf range [0, 0.005]"),
    "heater_t_loss": Param("dln_alpha_dt_heater", LEAF_DLN_ALPHA_DT_HEATER, 0.0, 0.005, 0.0016, unit="1/K",
                           prior_source="leaf range [0, 0.005]"),
}
# alpha_other (dB/cm) of the two coupling branches at Q_L 3850 in lightmatter_2026_eight_ring_transmitter (used as starts)
BRANCH_START_ALPHA_OTHER_DB_PER_CM = {"under": 13.35, "over": 4.71}
# cold coupling ratio x0 that gives the 27.9 dB CAL-2 notch at 0 V on each branch (used as starts) - in the coupled-mode picture the through-port minimum is ((1 - x0) / (1 + x0))^2, about 10^(-2.79) for both values
_X0_OF_0V_NOTCH = {"under": 0.9225, "over": 1.084}


DB_PER_CM_TO_PER_M = 100.0 * math.log(10.0) / 10.0      # power loss in dB/cm -> attenuation alpha in 1/m


# what maps (Q_L, alpha_other) to the cold 0 V coupling ratio x0 of the bench ring.
# x0 = kappa_e / (kappa_i + kappa_d) — the through-coupler decay rate kappa_e over the sum of the intrinsic loss
# rate kappa_i and the drop-coupler rate kappa_d.
# kappa = kappa_e + kappa_i + kappa_d is the total decay rate
# (1/Q_L is proportional to kappa).
# x0 > 1 is the over-coupled branch.
# with the loss budget (relation R4 of mrm/params/relations.py) —
# Q_i = 2 pi n_g / (lambda alpha_i),   alpha_i = alpha_rest + alpha_other
# Q_d = Q_L / (kappa_d / kappa)
# 1/Q_t = 1/Q_L - 1/Q_i - 1/Q_d        (Q_t — the through coupler)
# fields — n_g (group index), lambda_m (cold resonance wavelength, m), alpha_rest_per_m (intrinsic attenuation without alpha_other, 1/m), kd_over_k (kappa_d / kappa).
@dataclasses.dataclass(frozen=True)
class CouplingConstants:

    n_g: float
    lambda_m: float
    alpha_rest_per_m: float
    kd_over_k: float

    # the bench ring's n_g, cold resonance, alpha_rest and kappa_d/kappa, from the context's bench config.
    @classmethod
    def assembly_from_bench(
        cls: type[CouplingConstants],  # cls = record (1) - type holding the optical constants used in this branch calculation - type type[CouplingConstants]
        ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    ) -> (
        'CouplingConstants'  # return = ring (mixed units) - fixed cold loss, wavelength, group index and drop coupling for this bench - type CouplingConstants
    ):
        cfg = ctx.assembly_device(BENCH)
        _, plant = replicas.assembly_resolved_plant(cfg)
        optics = plant.optics
        alpha_other_db_per_cm = float(cfg.helper_device_value(LEAF_ALPHA_OTHER))
        # Subtract the fitted attenuation from total intrinsic attenuation to keep the other propagation losses fixed across both coupling branches.
        return cls(n_g=float(np.asarray(optics.n_g).ravel()[0]),
                   lambda_m=float(np.asarray(optics.lambda_res_cold_m).ravel()[0]),
                   alpha_rest_per_m=float(np.asarray(optics.alpha_i_per_m).ravel()[0])
                   - alpha_other_db_per_cm * DB_PER_CM_TO_PER_M,
                   kd_over_k=float(cfg.helper_device_value("ring.optics.kappa_d_over_kappa")))

    # q_i at the given alpha_other (dB/cm).
    def physics_intrinsic_quality(
        self: CouplingConstants,  # self = ring (mixed units) - resolved cold wavelength, group index, background intrinsic loss and drop fraction - type CouplingConstants
        alpha_other_db_per_cm: float,  # alpha_other_db_per_cm = alpha_other (dB/cm) - fitted intrinsic power attenuation beyond the fixed background loss - type float scalar
    ) -> (
        float  # return = Q_i (1) - intrinsic optical quality factor from total propagation loss - type float scalar
    ):
        # Convert residual power loss from dB per centimeter to inverse meters before adding the fixed intrinsic attenuation.
        alpha_per_m = self.alpha_rest_per_m + alpha_other_db_per_cm * DB_PER_CM_TO_PER_M
        # For power attenuation alpha in inverse meters, Q_i equals 2 pi times group index divided by wavelength in meters times alpha.
        return 2.0 * math.pi * self.n_g / (self.lambda_m * alpha_per_m)

    # the cold coupling ratio x0 = (1/Q_t) / (1/Q_i + 1/Q_d).
    def physics_cold_coupling_ratio(
        self: CouplingConstants,  # self = ring (mixed units) - resolved cold wavelength, group index, background intrinsic loss and drop fraction - type CouplingConstants
        q_loaded: float,  # q_loaded = Q_L (1) - loaded optical quality factor including both couplers and intrinsic loss - type float scalar
        alpha_other_db_per_cm: float,  # alpha_other_db_per_cm = alpha_other (dB/cm) - fitted intrinsic power attenuation beyond the fixed background loss - type float scalar
    ) -> (
        float  # return = x0 (1) - through-port decay rate divided by combined intrinsic and drop loss - type float scalar
    ):
        qi = self.physics_intrinsic_quality(alpha_other_db_per_cm)
        # The drop port contributes its fraction of the total decay rate. Inverse quality factors express those rates on the same scale.
        inv_qd = self.kd_over_k / q_loaded
        # Subtract the intrinsic and drop losses from the total inverse quality factor to isolate loss through the input coupler.
        inv_qt = 1.0 / q_loaded - 1.0 / qi - inv_qd
        # Divide the through rate by the sum of intrinsic and drop rates. A ratio above one is the over-coupled branch.
        return inv_qt / (1.0 / qi + inv_qd)


# penalty scale of the branch constraint - one unit of residual per 0.2 % of x0 on the wrong side of critical coupling
BRANCH_WALL = 0.002


# Measure the cold linewidth and heated notch depths for one fitted loss mechanism.
def _validation_coupling_measurements(
    th: Mapping[str, float],  # th = estimates (parameter units) - physical fit coordinates in the units named by the problem - type Mapping[str, float]
    *,
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    cal1: Target,  # cal1 = measurement (target units) - cold loaded linewidth and the protocol to repeat it - type Target
    cal2: Target,  # cal2 = measurement (target units) - extinction versus heater voltage and the protocol to repeat it - type Target
    mech_param: Param,  # mech_param = mechanism (parameter units) - one optical coefficient allowed to change the notch with heater drive - type Param
    fixed: Mapping[str, float],  # fixed = held (field units) - optical loss and dispersion values fixed under this hypothesis - type Mapping[str, float]
    use_floor: bool,  # use_floor = floor_enabled (1) - whether the measurement includes an additive instrumental power floor - type bool scalar
) -> (
    dict[str, Any]  # return = readings (target units) - loaded quality factor and through-port depths at the specified heater voltages - type dict[str, Any]
):
    ov = dict(fixed)
    ov.update({LEAF_Q_LOADED: th["q_loaded"], LEAF_ALPHA_OTHER: th["alpha_other_abs"],
               mech_param.path: th[mech_param.name]})
    cfg = ctx.assembly_device(BENCH, ov)
    q = replicas.physics_loaded_q_from_3db_width(cfg, cal1).value
    er = replicas.physics_notch_er_vs_heater_v(cfg, cal2, topology=None).value
    # The measured notch can be shallower than the physical minimum if the instrument adds background power.
    if use_floor:
        er = physics_instrument_notch_depth(er, th["notch_floor_db"])
    # Return the measured linewidth and the separate voltage-dependent extinction readings under their target IDs.
    return {"CAL-1": q, "CAL-2": er}


# Penalize loss and coupling values that move this hypothesis across the critical-coupling point.
def _validation_coupling_branch(
    th: Mapping[str, float],  # th = estimates (parameter units) - physical fit coordinates in the units named by the problem - type Mapping[str, float]
    *,
    coupling: CouplingConstants,  # coupling = ring (mixed units) - fixed quantities that translate fitted linewidth and loss into a branch - type CouplingConstants
    regime: str,  # regime = branch (1) - under or over coupled side required for the cold state - type str scalar
) -> (
    np.ndarray  # return = penalty (1) - one residual for crossing the required cold coupling branch, shape (1,) - type np.ndarray
):
    # a wall on log(x0) - zero on the hypothesis' own branch, rising on the other side
    log_x0 = math.log(max(coupling.physics_cold_coupling_ratio(th["q_loaded"], th["alpha_other_abs"]), 1e-9))
    # A log ratio above zero violates the under-coupled hypothesis. A negative log ratio violates the over-coupled one.
    wrong_side = max(log_x0, 0.0) if regime == "under" else max(-log_x0, 0.0)
    return np.array([wrong_side / BRANCH_WALL])


# Record the intrinsic linewidth and coupling regime implied by the fitted cold loss.
def _assembly_coupling_diagnostics(
    th: Mapping[str, float],  # th = estimates (parameter units) - physical fit coordinates in the units named by the problem - type Mapping[str, float]
    *,
    coupling: CouplingConstants,  # coupling = ring (mixed units) - fixed quantities that translate fitted linewidth and loss into a branch - type CouplingConstants
) -> (
    dict[str, Any]  # return = optics (1) - cold coupling ratio, branch, intrinsic quality factor and fraction of loaded loss - type dict[str, Any]
):
    qi = coupling.physics_intrinsic_quality(th["alpha_other_abs"])
    x0 = coupling.physics_cold_coupling_ratio(th["q_loaded"], th["alpha_other_abs"])
    # The rate ratio determines the cold branch. Loaded Q divided by intrinsic Q is the fraction of total decay due to intrinsic loss.
    return {"x0_cold_0v": x0, "branch_at_0v": "over" if x0 > 1 else "under", "q_intrinsic": qi,
            "q_loaded_over_q_intrinsic": th["q_loaded"] / qi}

# fit loaded Q and the heater-dependent notch for each coupling hypothesis.
# free Q_L, other intrinsic loss, and one notch-change coefficient.
# hold the other mechanisms fixed.
# an optional instrument floor explains saturation of the deepest notch read-offs.
# the replica uses the plant's add-drop topology at negligible optical power.
# under- and over-coupled cold states are separate hypotheses.
# a constraint penalizes the wrong side of critical coupling.
# loss hypotheses explicitly restore solver dispersion so a previously fitted dispersion cannot enter them.
# fit bounds without a declared prior do not establish identifiability.
def assembly_coupling_er_problems(
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration-only measurement definitions keyed by stable ID - type Mapping[str, Target]
    *,
    floor: bool = True,  # floor = include_floor (1) - also fit the hypothesis that an instrument floor limits the deepest reading - type bool scalar
    mechanisms: Sequence[str] = ('dispersion', 'ring_t_loss', 'heater_t_loss'),  # mechanisms = mechanisms (1) - physical coefficients to test as distinct causes of extinction change - type Sequence[str]
    regimes: Sequence[str] = ('under', 'over'),  # regimes = branches (1) - cold under- or over-coupled states to fit independently - type Sequence[str]
) -> (
    list[Problem]  # return = problems (mixed units) - measurement hypotheses for fitting cold Q and extinction - type list[Problem]
):
    cal1, cal2 = targets["CAL-1"], targets["CAL-2"]
    coupling = CouplingConstants.assembly_from_bench(ctx)
    disp_solver = float(replicas.io_load_config(ctx.cache_device_parent(BENCH)).helper_device_value(LEAF_COUPLER_DISPERSION))
    probs = []
    # Only one modeled temperature- or wavelength-dependent coefficient varies in each mechanism.
    for mech in mechanisms:
        # The same observed notch can have a cold coupling solution on either side of critical coupling.
        for regime in regimes:
            # When an instrumental floor is plausible, compare the direct and background-limited readings of the same physical device.
            for use_floor in ((False, True) if floor else (False,)):
                mech_param = ER_MECHANISMS[mech]
                params = [Param("q_loaded", LEAF_Q_LOADED, 2600.0, 4200.0, 3850.0,
                                prior_source="leaf range [2600, 4200]"),
                          Param("alpha_other_abs", LEAF_ALPHA_OTHER, 0.0, 30.0,
                                BRANCH_START_ALPHA_OTHER_DB_PER_CM[regime], unit="db_per_cm",
                                prior_source="leaf range [0, 30]"),
                          mech_param]
                # Only the background-limited measurement has an additional, unobserved floor parameter.
                if use_floor:
                    params.append(Param("notch_floor_db", None, 28.0, 60.0, 31.0, unit="db", role="nuisance",
                                        prior_source="assumed instrument floor 28-60 dB (60 = no floor)"))
                fixed = {LEAF_DLN_ALPHA_DT_RING: 0.0, LEAF_DLN_ALPHA_DT_HEATER: 0.0,
                         LEAF_COUPLER_DISPERSION: disp_solver}
                fixed.pop(mech_param.path, None)

                predict = partial(_validation_coupling_measurements, ctx=ctx, cal1=cal1, cal2=cal2, mech_param=mech_param, fixed=fixed, use_floor=use_floor)

                # Bind the same cold reference loss to the constraint and to the diagnostics for this branch.
                constraint = partial(_validation_coupling_branch, coupling=coupling, regime=regime)

                derived = partial(_assembly_coupling_diagnostics, coupling=coupling)
                # Include the measurement-floor assumption in the record so equal physical settings remain distinguishable.
                hyp = f"{regime}/{mech}" + ("/floor" if use_floor else "")
                # starts - the lightmatter_2026_eight_ring_transmitter branch value, and the 27.9 dB notch at 0 V on this branch at Q_L 3700 and 4000
                starts = [{}] + [{"q_loaded": q, "alpha_other_abs": _solver_loss_for_coupling_ratio(coupling, q, _X0_OF_0V_NOTCH[regime])}
                                 for q in (3700.0, 4000.0)]
                probs.append(Problem(group="coupling_er", hypothesis=hyp, params=params, targets=[cal1, cal2],
                                     predict=predict, fixed={"preset": BENCH, **fixed, "topology": "add_drop (own)"},
                                     starts=starts,
                                     constraint=constraint, derived=derived))
    return probs


# alpha_other (dB/cm, clipped to [0, 30]) that gives the cold coupling ratio x0 at Q_L (the inverse of `CouplingConstants.x0`).
def _solver_loss_for_coupling_ratio(
    coupling: CouplingConstants,  # coupling = ring (mixed units) - fixed quantities that translate fitted linewidth and loss into a branch - type CouplingConstants
    q_loaded: float,  # q_loaded = Q_L (1) - loaded optical quality factor including both couplers and intrinsic loss - type float scalar
    x0: float,  # x0 = x0 (1) - ratio of through-coupler loss to the sum of intrinsic and drop-coupler loss - type float scalar
) -> (
    float  # return = loss (dB/cm) - fitted residual attenuation giving the specified ratio within the allowed starting range - type float scalar
):
    # kappa_i + kappa_d = kappa / (1 + x0), so 1/Q_i = (1/(1 + x0) - kappa_d/kappa) / Q_L
    inv_qi = (1.0 / (1.0 + x0) - coupling.kd_over_k) / q_loaded
    alpha_i_per_m = 2.0 * math.pi * coupling.n_g * inv_qi / coupling.lambda_m
    return float(min(max((alpha_i_per_m - coupling.alpha_rest_per_m) / DB_PER_CM_TO_PER_M, 0.0), 30.0))
