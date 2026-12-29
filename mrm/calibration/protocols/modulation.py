"""Measure LIGHTMATTER_2026 optical modulation while changing junction swing and efficiency."""
from __future__ import annotations

from functools import partial
from mrm.params.config import Config
from mrm.validation.targets_io import Target

from collections.abc import Mapping, Sequence
from typing import Any
from mrm.calibration.fit_problem import Param, Problem
from mrm.validation import replicas
from mrm.calibration.protocols.inputs import (
    BANK,
    Context,
    LEAF_DRIVE_SWING,
    LEAF_JUNCTION_EFF,
    io_write_range_preset,
)


# CAL-14 - the lumped modulation depth
# DC bias (V) at which the CAL-14 scan reports the resonance swing and the NRZ levels - the middle of the CAL-14 bias window 1.0-1.15 V (the replica itself averages over the whole window)
CAL14_BIAS_V = 1.075


# Measure relative optical modulation under the experimental voltage and temperature conditions.
def _validation_modulation_depth(
    th: Mapping[str, float],  # th = estimates (parameter units) - physical fit coordinates in the units named by the problem - type Mapping[str, float]
    *,
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    cal14: Target,  # cal14 = measurement (target units) - stabilized LIGHTMATTER_2026 relative modulation and the protocol to repeat it - type Target
    mode: str,  # mode = lock_mode (1) - measurement convention used to choose detuning in the modulation map - type str scalar
) -> (
    dict[str, float]  # return = relative_modulation (dB) - modulation depth under the CAL-14 target protocol - type dict[str, float]
):
    r = replicas.physics_reloma_map(ctx.assembly_device(BANK, {LEAF_DRIVE_SWING: th["swing_pp_v"]}), cal14, mode=mode,
                            with_variants=False)
    return {"CAL-14": r.value}

# problems of the modulation_depth group — CAL-14 (stabilized relOMA -2.1 dB at 1.0-1.15 V and 0-105 degC. relOMA = OMA / 1 mW into the MRM).
# the lumped depth (swing x efficiency / FWHM) is carried by `driver.swing_pp_v` (prior — the leaf range [0.9, 2.6] V), with the efficiency and Q_L of the earlier groups.
# Mode `oracle` is the replica's primary — the best achievable relOMA, so a depth fitted there is a LOWER bound if LIGHTMATTER_2026 locks off the optimum.
# Mode `setpoint_lock` locks at the half-maximum drop.
def assembly_modulation_depth_problems(
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration-only measurement definitions keyed by stable ID - type Mapping[str, Target]
    modes: Sequence[str] = ('oracle', 'setpoint_lock'),  # modes = lock_modes (1) - detuning conventions for which to construct separate measurements - type Sequence[str]
) -> (
    list[Problem]  # return = problems (mixed units) - measurement hypotheses for fitting relative optical modulation - type list[Problem]
):
    cal14 = targets["CAL-14"]
    probs = []
    # The relative modulation depends on where the experiment holds the carrier on the resonance.
    for mode in modes:
        params = [Param("swing_pp_v", LEAF_DRIVE_SWING, 0.9, 2.6, 1.3, unit="v", prior_source="leaf range [0.9, 2.6]")]

        predict = partial(_validation_modulation_depth, ctx=ctx, cal14=cal14, mode=mode)
        probs.append(Problem(group="modulation_depth", hypothesis=f"mode={mode}", params=params, targets=[cal14],
                             predict=predict, fixed={"preset": BANK, "mode": mode, "p_in_dbm": 0.0,
                                                     "level_convention": "preset (centered)"}))
    return probs


# Measure a drive setting and convert its two junction levels to a resonance swing in linewidths.
def _validation_drive_scan_point(
    convention: str,  # convention = levels (1) - centered or one-sided driver voltages about the chosen bias - type str scalar
    swing_v: float,  # swing_v = swing (V) - peak-to-peak electrical drive applied at the bias - type float scalar
    eff_scale: float,  # eff_scale = scale (1) - multiplier on the base junction tuning efficiency - type float scalar
    eff_base: str,  # eff_base = source (1) - label identifying the efficiency estimate being tested - type str scalar
    *,
    base_efficiency: float,  # base_efficiency = efficiency (pm/V) - previously fitted zero-bias junction tuning slope - type float scalar
    scan_device: Config,  # scan_device = bank (mixed units) - LIGHTMATTER_2026 bank with earlier fits and physical ranges widened for the scan - type Config
    cal14: Target,  # cal14 = measurement (target units) - stabilized LIGHTMATTER_2026 relative modulation and the protocol to repeat it - type Target
    mode: str,  # mode = lock_mode (1) - measurement convention used to choose detuning in the modulation map - type str scalar
) -> (
    dict[str, Any]  # return = row (mixed units) - applied voltages, resonance swing, linewidth and relative modulation for one scan point - type dict[str, Any]
):
    # Scaling the original tuning efficiency changes the wavelength swing produced by the same two voltages.
    ov = {LEAF_DRIVE_SWING: swing_v, LEAF_JUNCTION_EFF: base_efficiency * eff_scale,
        "driver.level_convention": convention}
    cfg = replicas.io_load_config(scan_device, overrides=ov)
    r = replicas.physics_reloma_map(cfg, cal14, with_variants=False, mode=mode)
    _, plant = replicas.assembly_resolved_plant(cfg)
    ring = replicas.StaticRing(plant)
    lo, hi = ring.physics_nrz_levels(CAL14_BIAS_V)
    # Convert the difference of the two physical resonance positions from meters to picometers.
    swing_pm = float((ring.physics_junction_shift_m(hi)[0] - ring.physics_junction_shift_m(lo)[0]) * 1e12)
    fwhm_pm = float(ring.lam_line / ring.q_loaded * 1e12)
    return {"level_convention": convention, "swing_pp_v": swing_v, "eff_scale": eff_scale, "eff_base": eff_base,
            "eff_at_0v_pm_per_v": base_efficiency * eff_scale, "levels_v": [lo, hi], "swing_pm": swing_pm,
            "fwhm_pm": fwhm_pm, "depth": swing_pm / fwhm_pm, "reloma_db": r.value}

# what lumped modulation depth closes CAL-14 — relOMA (the CAL-14 replica, `mode`) on a grid.
# Inside the swing prior, the preset's drive cannot reach the printed -2.1 dB (the known gap of docs/research/07_DESIGN_CRITIQUE.md, decision "relOMA as an acceptance number". see docs/how-to/REFIT-A-DEVICE.md).
# the grid — the swing (V, beyond the prior, to find the closing value) and a junction-efficiency scale s (eff_at_0v x s, at a 1.3 Vpp swing and at the preset's swing), for both NRZ level conventions.
# `alt_effs` ({name — eff_at_0v in pm/V}, for example the CAL-5 P_in -> 0 fit) adds a swing scan at each alternative efficiency (centered levels. the rows carry the name in `eff_base`).
# each row also gives the peak-to-peak resonance swing at the CAL-14 bias (`CAL14_BIAS_V`) and the depth D = swing_pm / FWHM_pm — the lumped modulation depth.
# the junction grid of the plant clips the levels at -0.5 V (forward) and 4.0 V.
def validation_modulation_scan(
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration-only measurement definitions keyed by stable ID - type Mapping[str, Target]
    *,
    swings: Sequence[float] = (0.9, 1.3, 1.8, 2.2, 2.6, 3.1, 3.6, 4.5, 5.0, 5.5),  # swings = swings (V) - peak-to-peak driver settings to test - type Sequence[float]
    eff_scales: Sequence[float] = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0),  # eff_scales = scales (1) - tuning-efficiency multipliers to test at the reference swings - type Sequence[float]
    conventions: Sequence[str] = ('centered', 'one_sided'),  # conventions = levels (1) - electrical drive-level definitions to scan - type Sequence[str]
    mode: str = 'oracle',  # mode = lock_mode (1) - measurement convention used to choose detuning in the modulation map - type str scalar
    alt_effs: Mapping[str, float] | None = None,  # alt_effs = efficiencies (pm/V) - optional alternative junction efficiencies keyed by their measurement assumption - type Mapping[str, float] | None
) -> (
    dict  # return = scan (mixed units) - measured rows and the efficiency values used in the drive scan - type dict
):
    import tempfile
    cal14 = targets["CAL-14"]
    rows = []
    base_cfg = ctx.assembly_device(BANK)
    base_efficiency = float(base_cfg.helper_device_value(LEAF_JUNCTION_EFF))
    # a scratch child of lightmatter_2026_eight_ring_transmitter that only widens the leaves' plausible ranges (same values and provenance), so the scan may leave the priors - it is deleted after the scan and never written to the package
    with tempfile.TemporaryDirectory(prefix="mrm_cal14_scan_") as directory:
        widened_path = io_write_range_preset(BANK, {**ctx.ranges, LEAF_DRIVE_SWING: [0.1, 10.0], LEAF_JUNCTION_EFF: [1.0, 900.0]},
                                     directory)

        scan_device = replicas.io_load_config(widened_path, overrides={**ctx.device, **ctx.system})
        row = partial(_validation_drive_scan_point, base_efficiency=base_efficiency, scan_device=scan_device, cal14=cal14, mode=mode)
        # Centered and one-sided signaling place different NRZ voltages on the nonlinear junction curve.
        for convention in conventions:
            # Sweep voltage at the nominal efficiency before comparing alternative efficiency scales.
            for swing_v in swings:
                for eff_scale in eff_scales:
                    # the efficiency scales run only at a 1.3 Vpp swing and at the preset's swing - other swings only at scale 1
                    if eff_scale != 1.0 and swing_v != 1.3 and swing_v != float(base_cfg.helper_device_value(LEAF_DRIVE_SWING)):
                        continue
                    rows.append(row(convention, swing_v, eff_scale, "context"))
        # A fitted low-power junction efficiency gives an independent voltage scan at that response.
        for name, eff in (alt_effs or {}).items():
            # Sweep the same voltage values so its required swing can be compared with the reference efficiency.
            for swing_v in swings:
                # Dividing by the base efficiency expresses the alternative in the same coordinate as the main scan.
                rows.append(row("centered", swing_v, float(eff) / base_efficiency, name))
    return {"mode": mode, "eff_at_0v_base_pm_per_v": base_efficiency, "alt_effs": dict(alt_effs or {}), "rows": rows}
