"""Use the wafer heater medians and a second device’s measured voltage sweep."""
from __future__ import annotations

from functools import partial
from mrm.validation.targets_io import Target

import math
from collections.abc import Mapping, Sequence
from typing import Any
import numpy as np
from mrm.calibration.fit_problem import Param, Problem
from mrm.validation import replicas
from mrm.validation.measurements import static_ring
from mrm.calibration.protocols.inputs import (
    BENCH,
    Context,
    LEAF_HEATER_SELF_RATIO,
    LEAF_P_FSR,
    LEAF_R_COLD,
)


# CAL-3a/b + CAL-4 - heater P_FSR (the anchor), cold R, droop y = TCR x R_th,H
# thermo-optic worlds in which the heater group is fitted.
# H_solver is the nominal - H86 (a constant 86 pm/K) is a required robustness corner of the design (docs/research/07_DESIGN_CRITIQUE.md, decision "Which thermo-optic quantity is independent, and its default").
# H86_sensor keeps the H_solver plant (only the reported degC differs).
# the weight-0 alternatives (bench, imec, ocp, textbook_derived) are not fitted - their worlds keep the H_solver heater leaves.
HEATER_THERMO = ("H_solver", "H86")

# CAL-4 - every shift is the difference of its own read-off and the SAME 0 V read-off (the target's verification note - "sigma = sqrt(2) x 0.03 (or 0.05)"), so the 14 shifts share one error.
# the diagonal keeps the target's sigma (0.04 / 0.06 nm, rounded).
# the shared part is set so that the independent part of the 0.04 nm points is their stated own read-off error of 0.03 nm - sqrt(0.04^2 - 0.03^2) = 0.026 nm.
# Before the rounding of 0.0424 to 0.04 it would be 0.03 nm exactly - the smaller value does not overstate the shape information that identifies the droop.
CAL4_COMMON_SIGMA_NM = math.sqrt(0.04 ** 2 - 0.03 ** 2)


# Repeat the wafer-median heater measurement and the voltage sweep of a second device.
def _validation_heater_measurements(
    th: Mapping[str, float],  # th = estimates (parameter units) - physical fit coordinates in the units named by the problem - type Mapping[str, float]
    *,
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    cal3a: Target,  # cal3a = measurement (target units) - median heater power for one free spectral range and the protocol to repeat it - type Target
    cal4: Target,  # cal4 = measurement (target units) - wavelength shift versus voltage on the swept device and the protocol to repeat it - type Target
    hyp: str,  # hyp = hypothesis (1) - physical assumption connecting the median heater and the voltage-swept device - type str scalar
    alts: Mapping[str, str],  # alts = choices (1) - named thermo-optic assumptions for the device under measurement - type Mapping[str, str]
) -> (
    dict[str, Any]  # return = readings (target units) - median power and voltage for one FSR and wavelength shifts of the swept device - type dict[str, Any]
):
    median_leaves = {LEAF_P_FSR: th["p_fsr_mw"], LEAF_R_COLD: th["r_cold_ohm"],
                     LEAF_HEATER_SELF_RATIO: th["heater_self_ratio"]}
    cfg = ctx.assembly_device(BENCH, median_leaves, alts=alts)
    fsr_result = replicas.physics_heater_power_per_fsr(cfg, cal3a)
    # For equal heater thermal resistance, the ratio must scale with the swept device's power per FSR. Equal-ratio transfer leaves it unchanged.
    ratio_dev = th["heater_self_ratio"] * (th["p_fsr_swept_device_mw"] / th["p_fsr_mw"]
                                           if hyp == "same_rth_heater" else 1.0)
    device_leaves = dict(median_leaves, **{LEAF_P_FSR: th["p_fsr_swept_device_mw"],
                                           LEAF_HEATER_SELF_RATIO: ratio_dev,
                                           LEAF_R_COLD: th["r_cold_ohm"] * th["r_cold_swept_device_rel"]})
    sweep_result = replicas.physics_resonance_vs_heater_v(ctx.assembly_device(BENCH, device_leaves, alts=alts), cal4)
    # The median power and voltage come from one sweep. The 14 wavelength shifts come from the separately measured device.
    return {"CAL-3a": fsr_result.value, "CAL-3b": fsr_result.variants["voltage_v"],
            "CAL-4": sweep_result.value}


# Measure how unusual the swept device’s resistance is within the measured variation of the heater population.
def _validation_heater_resistance_prior(
    th: Mapping[str, float],  # th = estimates (parameter units) - physical fit coordinates in the units named by the problem - type Mapping[str, float]
    *,
    r0_log_sigma: float,  # r0_log_sigma = sigma_log_R (1) - standard deviation of log cold-resistance ratio across devices - type float scalar
) -> (
    np.ndarray  # return = penalty (1) - standardized logarithmic resistance deviation, shape (1,) - type np.ndarray
):
    # The logarithm of the resistance ratio is Gaussian under lognormal device variation. Divide by its standard deviation for a fit residual.
    return np.array([math.log(th["r_cold_swept_device_rel"]) / r0_log_sigma])


# Translate a heater fit into thermal impedance, hot resistance and tuning efficiency for each device.
def _assembly_heater_diagnostics(
    th: Mapping[str, float],  # th = estimates (parameter units) - physical fit coordinates in the units named by the problem - type Mapping[str, float]
    *,
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    hyp: str,  # hyp = hypothesis (1) - physical assumption connecting the median heater and the voltage-swept device - type str scalar
    alts: Mapping[str, str],  # alts = choices (1) - named thermo-optic assumptions for the device under measurement - type Mapping[str, str]
    thermo_h: str,  # thermo_h = thermal_choice (1) - assumed thermo-optic response used in the heater measurement - type str scalar
) -> (
    dict[str, Any]  # return = heater (mixed units) - resistance, thermal coupling and tuning efficiencies for median and swept devices - type dict[str, Any]
):
    cfg = ctx.assembly_device(BENCH, {LEAF_P_FSR: th["p_fsr_mw"], LEAF_R_COLD: th["r_cold_ohm"],
                             LEAF_HEATER_SELF_RATIO: th["heater_self_ratio"]},
                     alts=alts)
    _, plant = replicas.assembly_resolved_plant(cfg)
    z_k_per_w = float(np.asarray(plant.thermal.z_heater_ring_k_per_w).ravel()[0])  # heater -> ring, K/W
    tcr = float(np.asarray(plant.heater.tcr_per_k).ravel()[0])                     # 1/K
    fsr_nm = float(static_ring._physics_fsr_m(replicas.StaticRing(plant)) * 1e9)
    y_per_w = tcr * th["heater_self_ratio"] * z_k_per_w                            # y = TCR x R_th,H, 1/W
    return {"z_heater_ring_k_per_mw": z_k_per_w * 1e-3, "tcr_per_k": tcr, "y_per_mw": y_per_w * 1e-3,
            "r_th_heater_k_per_mw": th["heater_self_ratio"] * z_k_per_w * 1e-3,
            "efficiency_median_nm_per_mw": fsr_nm / th["p_fsr_mw"],
            "efficiency_swept_device_nm_per_mw": fsr_nm / th["p_fsr_swept_device_mw"],
            "r_hot_at_p_fsr_ohm": th["r_cold_ohm"] * (1.0 + y_per_w * th["p_fsr_mw"] * 1e-3),
            "r_cold_swept_device_ohm": th["r_cold_ohm"] * th["r_cold_swept_device_rel"],
            "swept_device_droop_hypothesis": hyp, "thermo_optic": thermo_h}

# fit heater medians and the separate device's voltage-sweep shape.
# free leaves are P_FSR, cold resistance, and heater_self_ratio.
# the last sets
# y = TCR x R_th,H with the family's TCR.
# the data identify this product, not TCR and thermal resistance separately.
# the swept device gets its own P_FSR and resistance ratio.
# its log resistance prior comes from device variation.
# all 14 shifts share the same 0 V read-off error, represented by CAL4_COMMON_SIGMA_NM and whitened in the fit.
# `same_rth_heater` holds heater thermal resistance equal across the devices.
# `same_ratio` holds their ratio leaf equal.
# fit both in each thermo-optic world because temperature-dependent tuning also changes the sweep curvature.
# scratch ranges permit predictions for the swept device.
# they are not median priors.
# the resistance fit can extend to 35 ohm, but the half-prior rule uses the narrower declared range.
# the FSR anchor and bench FSR protocol also differ slightly because they refer to different wavelength positions.
def assembly_heater_problems(
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration-only measurement definitions keyed by stable ID - type Mapping[str, Target]
    hypotheses: Sequence[str] = ('same_rth_heater', 'same_ratio'),  # hypotheses = transfers (1) - assumptions about which heater property the swept and median devices share - type Sequence[str]
    thermo: Sequence[str] = HEATER_THERMO,  # thermo = thermal_choices (1) - thermo-optic alternatives tested with the same measurements - type Sequence[str]
) -> (
    list[Problem]  # return = problems (mixed units) - measurement hypotheses for fitting wafer heater power and the swept voltage response - type list[Problem]
):
    cal3a, cal3b, cal4 = targets["CAL-3a"], targets["CAL-3b"], targets["CAL-4"]
    # Plausible ranges of the scratch child config.
    # the swept device's own R0 (the median R0 x the nuisance ratio below) and its ratio under same_rth_heater (ratio x P_FSR,dev / P_FSR) may leave the median's ranges.
    # the fitted median leaves keep their priors (the calibrated preset restates the R0 leaf with the fit prior [35, 58]).
    for path, (lo, hi) in ((LEAF_R_COLD, (25.0, 80.0)), (LEAF_HEATER_SELF_RATIO, (1.0, 8.0))):
        old = ctx.ranges.get(path, [lo, hi])
        ctx.ranges[path] = [min(float(old[0]), lo), max(float(old[1]), hi)]
    # the swept device's cold resistance is not the median's.
    # CAL-4 (a voltage sweep) identifies the droop y / R0 of that device, so y (and the median's R0 = R_hot / (1 + y P_FSR), and the ratio) depend on its R0.
    # the preset's variation entry gives the spread from device to device (lognormal, die and ring sigma).
    # it enters as a Gaussian prior on ln(R0_dev / R0) - a constraint residual, not a datum. 0.06 is the log sigma when the entry gives none.
    bench_cfg = replicas.io_load_config(ctx.cache_device_parent(BENCH))
    r0_variation = bench_cfg.variation.get(LEAF_R_COLD)
    variation_fields = dict(getattr(r0_variation, "fields", {}) or {})
    r0_log_sigma = math.hypot(float(variation_fields.get("die_sigma", 0.0)),
                              float(variation_fields.get("ring_sigma", 0.0))) or 0.06
    # the R0 leaf's declared range ([37, 58] ohm - the LIGHTMATTER_2025 hot range divided by 1 + y P_FSR, for every droop that the thermo-optic worlds need).
    # the fit bounds reach 35 ohm - the half-prior rule takes the declared width when it is narrower (Param.declared_range).
    # read it from the preset as written, not from bench_cfg - bench_cfg is the scratch child whose R0 range was widened to [25, 80] above for the swept device, and that range is not a prior.
    r0_lo, r0_hi = (float(x) for x in replicas.io_load_config(BENCH).leaves[LEAF_R_COLD].range)
    probs = []
    # Each thermo-optic world admits both proposed ways of transferring heater droop between devices.
    for thermo_h, hyp in [(t, h) for t in thermo for h in hypotheses]:
        # The reference response is the base preset. Other responses must be pinned before evaluating the same heater inputs.
        alts = {} if thermo_h == "H_solver" else {"uncertainty.thermo_optic": thermo_h}
        # Retain the original reference hypothesis names and label alternatives with their temperature-response choice.
        name = hyp if thermo_h == "H_solver" else f"{thermo_h}/{hyp}"
        # The final two parameters represent properties of the swept device, whose voltage curve was measured separately from the wafer median.
        params = [Param("p_fsr_mw", LEAF_P_FSR, 24.9, 37.0, 25.45, unit="mw", prior_source="leaf range [24.9, 37.0]"),
                  Param("r_cold_ohm", LEAF_R_COLD, min(35.0, r0_lo), max(58.0, r0_hi), 45.41, unit="ohm",
                        declared_range=(r0_lo, r0_hi),
                        prior_source=f"leaf range [{r0_lo:g}, {r0_hi:g}] (R_hot / (1 + y P_FSR) for the droops of "
                                     f"the thermo-optic worlds, its own note) widened to 35 ohm, as R0 trades against "
                                     f"y; the half-prior rule is judged on the narrower declared width"),
                  Param("heater_self_ratio", LEAF_HEATER_SELF_RATIO, 1.0, 4.0, 1.158, prior_source="leaf range [1, 4]"),
                  Param("p_fsr_swept_device_mw", None, 22.0, 40.0, 29.5, unit="mw", role="nuisance",
                        prior_source="assumed [22, 40] mW around the LIGHTMATTER_2025 60-die range 24.9-34.1 mW"),
                  Param("r_cold_swept_device_rel", None, math.exp(-4 * r0_log_sigma), math.exp(4 * r0_log_sigma), 1.0,
                        log=True, role="nuisance",
                        prior_source=f"R0_dev / R0: Gaussian prior on its log, sigma {r0_log_sigma:.3g} (variation "
                                     f"entry of {LEAF_R_COLD}: die and ring sigma), bounds +-4 sigma")]

        predict = partial(_validation_heater_measurements, ctx=ctx, cal3a=cal3a, cal4=cal4, hyp=hyp, alts=alts)

        constraint = partial(_validation_heater_resistance_prior, r0_log_sigma=r0_log_sigma)

        derived = partial(_assembly_heater_diagnostics, ctx=ctx, hyp=hyp, alts=alts, thermo_h=thermo_h)
        # Pair each measurement model with the common read-off uncertainty of its voltage sweep.
        probs.append(Problem(group="heater", hypothesis=name, params=params, targets=[cal3a, cal3b, cal4],
                             predict=predict,
                             fixed={"preset": BENCH, "thermo_optic": thermo_h,
                                    "swept_device_r_cold": f"median x nuisance (log prior sigma {r0_log_sigma:.3g})",
                                    "driver": "bench voltage source, TCR solved",
                                    "cal4_common_readoff_sigma_nm": CAL4_COMMON_SIGMA_NM},
                             starts=[{}, {"heater_self_ratio": 2.0, "p_fsr_swept_device_mw": 31.0}],
                             constraint=constraint, derived=derived,
                             common_sigma={"CAL-4": CAL4_COMMON_SIGMA_NM}))
    return probs
