"""Measure the observed spread of heater codes across rings on a single LIGHTMATTER_2026 die."""
from __future__ import annotations

from functools import partial
from mrm.validation.targets_io import Target

from collections.abc import Callable, Mapping, Sequence
from mrm.params.config import Config
from typing import Any
import numpy as np
from mrm.calibration.fit_problem import Param, Problem
from mrm.validation import replicas
from mrm.validation.measurements import aggressor, operating_point, tracking
from mrm.calibration.protocols.inputs import (
    BANK,
    Context,
    LEAF_HEATER_FULL_SCALE,
    LEAF_RESONANCE_OFFSET,
)


# CAL-9 - the heater DAC LSB under the assumed law
# the heater codes of the CAL-9 protocol, from the pieces of `mrm.validation.replicas.physics_stabilizer_code_vs_t`.
# the pieces — the A1 aggressor calibrated on the die's thermal ROM, the periodic steady-state rises, the bank locked at half maximum with every line on, and the codes through the heater law, the TCR and the realized DAC.
# with `uniform`, the aggressor rise of the victim ring is applied to every lane (the replica's variant `aggressor_model=uniform`).
# returns the statistics of each die (swing, lane offsets, code range) and their medians over the `n_dies` dies.
def validation_heater_codes(
    cfg: Config,  # cfg = device (mixed units) - bank preset with the calibration values under test - type Config
    *,
    n_dies: int = 1,  # n_dies = devices (count) - number of simulated banks used for the within-die distribution - type int scalar
    variation: str = 'off',  # variation = sampling (1) - device variation setting used to realize the heater-code population - type str scalar
    uniform: bool = True,  # uniform = uniform (1) - apply the victim ring thermal rise to every lane for the measured common aggressor - type bool scalar
    seed: int = 0,  # seed = seed (1) - reproducible source of fabrication draws within this device population - type int scalar
    referencing: str = 'resonance',  # referencing = reference (1) - calibrate the aggressor trajectory to resonance shift or ring temperature - type str scalar
) -> (
    dict  # return = codes (DAC codes) - median swings and extrema, per-die distributions, infeasible count and victim temperature rise - type dict
):
    _, plant = replicas.assembly_resolved_plant(cfg, batch=n_dies, uncertainty="nominal", variation=variation,
                                      seeds={"device": int(seed), "uncertainty": 0})
    scenario, aggressor_waveform, _site = aggressor._assembly_calibrated_aggressor(plant, which="a1", referencing=referencing)
    rises = aggressor._physics_aggressor_rises(plant, aggressor_waveform)
    t_base = float(scenario.defaults.get("thermal.t_base_k", 298.15))
    bias = tracking._helper_scenario_bias(cfg)
    die_stats, infeasible_samples = [], 0
    # Each sampled die has a separate realized device and its own eight parallel heater channels.
    for b in range(plant.batch):
        rise_ring_k, rise_heater_k = rises["ring"][:, b, :], rises["heater"][:, b, :]
        # The calibration measurement treats the victim temperature excursion as a spatially common disturbance.
        if uniform:
            rise_ring_k = np.repeat(rise_ring_k[:, :1], plant.n_rings, axis=1)
            rise_heater_k = np.repeat(rise_heater_k[:, :1], plant.n_rings, axis=1)
        bank = operating_point._solver_bank_codes(plant, b, t_base=t_base, bias=bias, mode="half_max", agg_r=rise_ring_k,
                                    agg_h=rise_heater_k)
        # Count every requested lock point that the available heater range could not reach.
        infeasible_samples += int(np.sum(bank["infeasible"]))
        die_stats.append(operating_point._helper_code_stats(bank["codes"]))
    return {"swing": operating_point._helper_median_stats(die_stats, "swing"),
            "lane_offsets": operating_point._helper_median_stats(die_stats, "lane_offsets"),
            "code_range": operating_point._helper_median_stats(die_stats, "code_range"), "per_die": die_stats,
            "infeasible_samples": infeasible_samples,
            "victim_rise_k": [float(rises["ring"][:, :, 0].min()), float(rises["ring"][:, :, 0].max())]}


# thermo-optic hypotheses compared on CAL-9 - the code range implies dlambda/dT of 71-88 pm/K for V_FS 1.40-1.60 V (docs/research/06_TEXTBOOK_AUDIT.md, item E2), so the fitted V_FS depends on the thermo-optic hypothesis
CAL9_THERMO = ("H_solver", "H86")


# Apply the measured die offset and within-die spread to this heater full-scale hypothesis.
def _assembly_dac_device(
    th: Mapping[str, float],  # th = estimates (parameter units) - physical fit coordinates in the units named by the problem - type Mapping[str, float]
    *,
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    hyp: str,  # hyp = thermal_choice (1) - thermo-optic response used to realize this LIGHTMATTER_2026 die - type str scalar
    spreads: Mapping[str, float],  # spreads = baseline_spreads (field units) - resolved device sigmas keyed by their variation settings - type Mapping[str, float]
) -> (
    Config  # return = bank (mixed units) - realized heater scale, die offset and ring spread under the selected thermo-optic assumption - type Config
):
    ov = {LEAF_HEATER_FULL_SCALE: th["full_scale_v"], LEAF_RESONANCE_OFFSET: th["die_resonance_offset_nm"]}
    # Multiply each original ring-level geometry spread by the fitted dimensionless factor.
    ov.update({k: v * th["ring_sigma_scale"] for k, v in spreads.items()})
    ov.update({f"variation.geometry.{dim}.die_sigma_nm": 0.0 for dim in ("width", "thickness")})
    return ctx.assembly_device(BANK, ov, alts={"uncertainty.thermo_optic": hyp})


# Compare the simulated code swing, lane offsets and code range with the measured die.
def _validation_dac_measurements(
    th: Mapping[str, float],  # th = estimates (parameter units) - physical fit coordinates in the units named by the problem - type Mapping[str, float]
    *,
    n_dies: int,  # n_dies = devices (count) - number of simulated banks used for the within-die distribution - type int scalar
    ref: str,  # ref = reference (1) - physical quantity used to set the aggressor trajectory - type str scalar
    bank_config_for: Callable[[Mapping[str, float]], Config],  # bank_config_for = device_builder (1) - resolve the die under this thermal hypothesis at the supplied estimates - type Callable[[Mapping[str, float]], Config]
) -> (
    dict[str, Any]  # return = measurements (DAC codes) - median swing, lane offsets and absolute code span - type dict[str, Any]
):
    d = validation_heater_codes(bank_config_for(th), referencing=ref, n_dies=n_dies, variation="sample")
    return {"CAL-9a": d["swing"], "CAL-9b": d["lane_offsets"], "CAL-9c": d["code_range"]}


# Keep both the per-die results and population summary for the heater-code fit.
def _assembly_dac_diagnostics(
    th: Mapping[str, float],  # th = estimates (parameter units) - physical fit coordinates in the units named by the problem - type Mapping[str, float]
    *,
    n_dies: int,  # n_dies = devices (count) - number of simulated banks used for the within-die distribution - type int scalar
    ref: str,  # ref = reference (1) - physical quantity used to set the aggressor trajectory - type str scalar
    bank_config_for: Callable[[Mapping[str, float]], Config],  # bank_config_for = device_builder (1) - resolve the die under this thermal hypothesis at the supplied estimates - type Callable[[Mapping[str, float]], Config]
) -> (
    dict[str, Any]  # return = diagnostics (mixed units) - sampled code ranges, temperature excursion and feasibility of the bank settings - type dict[str, Any]
):
    d = validation_heater_codes(bank_config_for(th), referencing=ref, n_dies=n_dies, variation="sample")
    return {"median_of_dies": {k: d[k] for k in ("swing", "lane_offsets", "code_range",
                                                  "infeasible_samples", "victim_rise_k")},
            "per_die": d["per_die"]}

# problems of the dac group — CAL-9a (per-lane swing), CAL-9b (lane offsets) and CAL-9c (code range) of ONE LIGHTMATTER_2026 die.
# Protocol — the pieces of the CAL-9 replica (`validation_heater_codes`) with a uniform aggressor — every lane sees the victim's rise, as the slide's ~20 k swings on all 8 lanes show.
# (The replica's primary geometry, an aggressor 30 um from ring 0, gives 3.6 k to 22.8 k and cannot reach the lower end with any DAC parameter.) The prediction is the median over `n_dies` dies that share the die-level state and differ only in their per-ring draws.
# the die-level geometry sigma is set to 0, so the median describes the lane spread of one die.
# Free — `ring.heater.full_scale_v` (the voltage law, the lightmatter_2026_eight_ring_transmitter nominal. prior — the leaf range [1.4, 1.8] V) and `ring_sigma_scale` (multiplies the per-ring geometry sigmas 2.0 / 1.3 nm, set to give the Berkeley 2 nm local resonance spread. prior [0, 1.5]).
# Nuisance, never written — the blue offset of the measured die (prior [5, 10] nm. the die-level spread is 6 nm, so the one plotted die need not sit at the LIGHTMATTER_2025 CAL-7 value).
# Hypotheses — the thermo-optic world (the code range ratio depends on the lock heater powers), and the aggressor referencing (resonance trajectory at 85.86 pm/K, the CAL-13a default, or ring temperature).
def assembly_dac_problems(
    ctx: Context,  # ctx = context (mixed units) - device and bank inputs inferred from earlier fit groups - type Context
    targets: Mapping[str, Target],  # targets = measurements (target units) - calibration-only measurement definitions keyed by stable ID - type Mapping[str, Target]
    thermo: Sequence[str] = CAL9_THERMO,  # thermo = thermal_choices (1) - thermo-optic alternatives tested with the same measurements - type Sequence[str]
    referencing: Sequence[str] = ('temperature', 'resonance'),  # referencing = references (1) - aggressor calibration quantities to compare against the DAC data - type Sequence[str]
    n_dies: int = 8,  # n_dies = devices (count) - number of simulated banks used for the within-die distribution - type int scalar
) -> (
    list[Problem]  # return = problems (mixed units) - measurement hypotheses for fitting within-die DAC code statistics - type list[Problem]
):
    geometry = ctx.assembly_device(BANK).geometry
    spreads = {f"variation.geometry.{dim}.ring_sigma_nm": float(geometry[dim]["ring_sigma_nm"])
               for dim in ("width", "thickness")}
    cal9a, cal9b, cal9c = targets["CAL-9a"], targets["CAL-9b"], targets["CAL-9c"]
    probs = []
    # The observed heater-code swing depends on whether the imposed aggressor was referenced to wavelength or temperature.
    for ref in referencing:
        # Each thermo-optic hypothesis changes how much heater power would shift the resonance across that trajectory.
        for hyp in thermo:
            params = [Param("full_scale_v", LEAF_HEATER_FULL_SCALE, 1.4, 1.8, 1.45, unit="v",
                            prior_source="leaf range [1.4, 1.8]"),
                      Param("ring_sigma_scale", "variation.geometry.ring_sigma_scale", 0.0, 1.5, 0.3,
                            declared_prior=False,
                            prior_source="fit bounds [0, 1.5] x the Berkeley local spread (no declared range)"),
                      Param("die_resonance_offset_nm", LEAF_RESONANCE_OFFSET, 5.0, 10.0, 9.0, unit="nm",
                            role="nuisance",
                            prior_source="leaf range [5, 10] (the plotted die's offset is unpublished)")]

            bank_config_for = partial(_assembly_dac_device, ctx=ctx, hyp=hyp, spreads=spreads)

            predict = partial(_validation_dac_measurements, n_dies=n_dies, ref=ref, bank_config_for=bank_config_for)

            derived = partial(_assembly_dac_diagnostics, n_dies=n_dies, ref=ref, bank_config_for=bank_config_for)
            probs.append(Problem(group="dac", hypothesis=f"voltage/{hyp}/{ref}", params=params,
                                 targets=[cal9a, cal9b, cal9c], predict=predict,
                                 fixed={"preset": BANK, "driver_mode": "voltage (lightmatter_2026_eight_ring_transmitter nominal)", "thermo_optic": hyp,
                                        "aggressor_referencing": ref, "aggressor_model": "uniform",
                                        "dies": f"{n_dies} draws of the per-ring variation, die sigma 0",
                                        "setpoint": "half_max"},
                                 starts=[{}, {"full_scale_v": 1.6, "ring_sigma_scale": 0.6,
                                              "die_resonance_offset_nm": 8.0}],
                                 derived=derived))
    return probs
