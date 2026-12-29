"""Use LIGHTMATTER_2025 resonance position, voltage tuning and bandwidth measurements."""
from __future__ import annotations

from functools import partial
from mrm.validation.targets_io import Target

from collections.abc import Mapping
from typing import Any
from mrm.calibration.fit_problem import Param, Problem
from mrm.validation import replicas
from mrm.calibration.protocols.inputs import (
    BENCH,
    Context,
    LEAF_CAPACITANCE_0V,
    LEAF_JUNCTION_EFF,
    LEAF_RESONANCE_OFFSET,
    LEAF_SERIES_RESISTANCE,
)


# Read the LIGHTMATTER_2025 cold resonance relative to the operating line at negligible optical power.
def _validation_cold_offset(
    th: Mapping[str, float],  # th = estimates (parameter units) - physical fit coordinates in the units named by the problem - type Mapping[str, float]
    *,
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    cal7: Target,  # cal7 = measurement (target units) - LIGHTMATTER_2025 zero-heater resonance offset and the protocol to repeat it - type Target
) -> (
    dict[str, float]  # return = offset (nm) - cold resonance blue offset from the LIGHTMATTER_2025 operating line under CAL-7 - type dict[str, float]
):
    cfg = ctx.assembly_device(BENCH, {LEAF_RESONANCE_OFFSET: th["resonance_offset_nm"]})
    return {"CAL-7": replicas.physics_cold_resonance_offset(cfg, cal7).value}

# CAL-7 - the cold blue offset
# cAL-7 — `ring.optics.resonance_offset_nm` (prior — the leaf range [5, 10] nm) from the low-power 0 V spectrum (the replica's primary protocol).
# the geometry relation R3 (mrm/params/relations.py) places the cold resonance by this leaf, so the fit only confirms the definition.
def assembly_offset_problems(
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration-only measurement definitions keyed by stable ID - type Mapping[str, Target]
) -> (
    list[Problem]  # return = problems (mixed units) - measurement hypotheses for fitting cold optical resonance offset - type list[Problem]
):
    cal7 = targets["CAL-7"]
    params = [Param("resonance_offset_nm", LEAF_RESONANCE_OFFSET, 5.0, 10.0, 7.6, unit="nm",
                    prior_source="leaf range [5, 10]")]

    predict = partial(_validation_cold_offset, ctx=ctx, cal7=cal7)
    return [Problem(group="offset", hypothesis="cold_cavity", params=params, targets=[cal7], predict=predict,
                    fixed={"preset": BENCH, "p_in": "-> 0 (cold cavity)", "heater_v": 0.0})]


# measurement-power hypotheses of CAL-5 (the LIGHTMATTER_2025 sweep power is not printed).
# the replica's primary is the printed LIGHTMATTER_2025 input of +4 dBm at the ring (self-heating relief included) - the alternative is P_in -> 0 (no relief).
# {hypothesis name: P_in at the ring in dBm, or None for P_in -> 0}
CAL5_POWERS = {"p_in_4dbm": 4.0, "p_in_0": None}


# Repeat the LIGHTMATTER_2025 reverse-bias sweep at the assumed measurement power.
def _validation_bias_tuning(
    th: Mapping[str, float],  # th = estimates (parameter units) - physical fit coordinates in the units named by the problem - type Mapping[str, float]
    *,
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    cal5: Target,  # cal5 = measurement (target units) - LIGHTMATTER_2025 relative shift across reverse-bias settings and the protocol to repeat it - type Target
    p_in_dbm: float | None,  # p_in_dbm = input_power (dBm) - on-ring input power or None for negligible optical heating - type float | None
) -> (
    dict[str, Any]  # return = shift (pm) - LIGHTMATTER_2025 resonance shift measured across the published reverse-bias settings - type dict[str, Any]
):
    cfg = ctx.assembly_device(BENCH, {LEAF_JUNCTION_EFF: th["eff_at_0v_pm_per_v"]})
    return {"CAL-5": replicas.physics_resonance_shift_vs_bias(cfg, cal5, p_in_dbm=[p_in_dbm]).value}

# problems of the junction group — CAL-5 (DC resonance shift against reverse bias at 0.8, 1.2 and 1.6 V).
# CAL-5 measures ring-level tuning efficiency. Active length cancels when the per-length response is scaled back to the ring.
# the shape (V_bi 0.9 V, exponent 1/2) is held.
# fit at both assumed measurement powers (`CAL5_POWERS`).
def assembly_junction_problems(
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration-only measurement definitions keyed by stable ID - type Mapping[str, Target]
) -> (
    list[Problem]  # return = problems (mixed units) - measurement hypotheses for fitting bias-dependent tuning - type list[Problem]
):
    cal5 = targets["CAL-5"]
    probs = []
    # Different measurement powers change optical self-heating and the inferred voltage tuning efficiency.
    for power_name, p_in_dbm in CAL5_POWERS.items():
        params = [Param("eff_at_0v_pm_per_v", LEAF_JUNCTION_EFF, 50.0, 95.0, 72.5, unit="pm_per_v",
                        prior_source="leaf range [50, 95]")]

        predict = partial(_validation_bias_tuning, ctx=ctx, cal5=cal5, p_in_dbm=p_in_dbm)
        probs.append(Problem(group="junction", hypothesis=f"analytic/{power_name}", params=params, targets=[cal5],
                             predict=predict, fixed={"preset": BENCH, "junction_model": "analytic",
                                                     "p_in_dbm": p_in_dbm, "v_bi_v": "preset", "exponent": "preset"}))
    return probs


# Read the small-signal electro-optic bandwidth of the simulated LIGHTMATTER_2025 measurement.
def _validation_bandwidth(
    th: Mapping[str, float],  # th = estimates (parameter units) - physical fit coordinates in the units named by the problem - type Mapping[str, float]
    *,
    series_r: Param,  # series_r = resistance (ohm) - fit variable for junction series resistance - type Param
    cap_0v: Param,  # cap_0v = capacitance (fF) - fit variable for the zero-bias junction capacitance - type Param
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    cal10: Target,  # cal10 = measurement (target units) - LIGHTMATTER_2025 electro-optic bandwidth at reverse bias and the protocol to repeat it - type Target
) -> (
    dict[str, float]  # return = bandwidth (GHz) - modeled small-signal bandwidth at the measurement bias and detuning - type dict[str, float]
):
    ov = {p.path: th[p.name] for p in (series_r, cap_0v) if p.name in th}
    r = replicas.physics_eo_bandwidth_at_bias(ctx.assembly_device(BENCH, ov), cal10, with_variants=False)
    return {"CAL-10": r.value}


# Separate the electrical pole from the optical linewidth for this fitted bandwidth.
def _assembly_bandwidth_diagnostics(
    th: Mapping[str, float],  # th = estimates (parameter units) - physical fit coordinates in the units named by the problem - type Mapping[str, float]
    *,
    series_r: Param,  # series_r = resistance (ohm) - fit variable for junction series resistance - type Param
    cap_0v: Param,  # cap_0v = capacitance (fF) - fit variable for the zero-bias junction capacitance - type Param
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    cal10: Target,  # cal10 = measurement (target units) - LIGHTMATTER_2025 electro-optic bandwidth at reverse bias and the protocol to repeat it - type Target
) -> (
    dict[str, Any]  # return = diagnostics (mixed units) - electrical pole, capacitance, resistance and optical linewidth under this fit - type dict[str, Any]
):
    ov = {p.path: th[p.name] for p in (series_r, cap_0v) if p.name in th}
    r = replicas.physics_eo_bandwidth_at_bias(ctx.assembly_device(BENCH, ov), cal10)
    max_slope = r.detail.get("max_slope", {})
    capacitance_f = max_slope.get("c_j_f")
    pole_hz = max_slope.get("rc_pole_hz")
    width_hz = max_slope.get("fwhm_hz")
    # Report the junction capacitance in femtofarads and both frequency scales in GHz when measured.
    return {"variants": dict(r.variants), "r_s_ohm_at_1v": max_slope.get("r_s_ohm"),
            "c_j_ff_at_1v": None if capacitance_f is None else capacitance_f * 1e15,
            "rc_pole_ghz": None if pole_hz is None else pole_hz / 1e9,
            "fwhm_ghz": None if width_hz is None else width_hz / 1e9}


# CAL-10 - the junction R C (waveform)
# problems of the eo group — CAL-10 (EO bandwidth 30.9 GHz at 1 V reverse bias).
# one number cannot separate R_s from C_j — it fixes the product R_s x C together with the photon-lifetime limit.
# so there are three hypotheses — `rs_free` (C_j(0) held at its assumed 15 fF, R_s free in the leaf range [15, 390] ohm, log), `c_free` (R_s held at 100 ohm, C_j(0) free in [6, 30] fF, log) and `both_free` (both free, for the profile — its valley is the identified product).
# the detuning is the replica's primary (maximum slope).
# the half-width detuning is recorded as a variant prediction.
def assembly_eo_problems(
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration-only measurement definitions keyed by stable ID - type Mapping[str, Target]
) -> (
    list[Problem]  # return = problems (mixed units) - measurement hypotheses for fitting electrical and optical bandwidth - type list[Problem]
):
    cal10 = targets["CAL-10"]
    series_r = Param("series_resistance_ohm", LEAF_SERIES_RESISTANCE, 15.0, 390.0, 150.0, unit="ohm", log=True,
                     prior_source="leaf range [15, 390]")
    cap_0v = Param("capacitance_at_0v_ff", LEAF_CAPACITANCE_0V, 6.0, 30.0, 15.0, unit="ff", log=True,
                   prior_source="leaf range [6, 30]")
    probs = []
    # One bandwidth can constrain the RC product while leaving resistance and capacitance individually ambiguous.
    for hyp, params in (("rs_free", [series_r]), ("c_free", [cap_0v]), ("both_free", [series_r, cap_0v])):
        predict = partial(_validation_bandwidth, series_r=series_r, cap_0v=cap_0v, ctx=ctx, cal10=cal10)

        derived = partial(_assembly_bandwidth_diagnostics, series_r=series_r, cap_0v=cap_0v, ctx=ctx, cal10=cal10)
        probs.append(Problem(group="eo", hypothesis=hyp, params=list(params), targets=[cal10], predict=predict,
                             fixed={"preset": BENCH, "detuning": "max_slope (primary)", "r_drv_ohm": "plant (50)"},
                             derived=derived))
    return probs
