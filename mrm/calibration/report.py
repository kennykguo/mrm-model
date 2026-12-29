# compare calibration-target predictions before and after applying fitted values.
# Each target uses the same measurement protocol on the original and fitted devices.
# LIGHTMATTER_2025 targets use the original and calibrated bench.
# other targets use the original and calibrated LIGHTMATTER_2026 bank.
# The comparison table reports each residual in the target's units.
# only calibration targets are read.
# the fit adds an instrument floor for the notch data and uses a uniform aggressor for the DAC data.
# this report uses the target file's primary protocol, so its after column tests the calibrated plant under that protocol.
from __future__ import annotations

import time
from tempfile import TemporaryDirectory
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mrm.calibration import preset
from mrm.calibration.core import io_calibration_targets, packing_fit_value
from mrm.params.config import Config
from mrm.validation import replicas
from mrm.validation.targets_io import Target, validation_score_prediction

__all__ = ["validation_before_after", "helper_format_comparison", "helper_format_fit_summary"]


# compare the same measured target on its original device model and its calibrated model.
def validation_before_after(
    results: Mapping[str, Any],  # results = fit (1) - fitted device parameters and widened uncertainty ranges - type mapping
    *,
    ids: Sequence[str] | None = None,  # ids = selection (1) - target identifiers to include, all when empty - type sequence of strings or None
    preset_path: str | Path | None = None,  # preset_path = bank (1) - explicit LIGHTMATTER_2026 preset, or None to build the bank from this fit record - type str | Path | None
    bench_preset_path: str | Path | None = None,  # bench_preset_path = bench (1) - explicit LIGHTMATTER_2025 preset, or None to build the bench from this fit record - type str | Path | None
    log: Callable[[str], object] = print,  # log = emit (1) - receive a progress line for each completed comparison - type callable
) -> dict[str, dict]:  # return = comparisons (1) - predictions, residuals and device identity keyed by target - type dict
    table = {}
    # The input record can describe a new fit while the installed presets still belong to an older calibration.
    with TemporaryDirectory(prefix="mrm_fit_report_") as work, warnings.catch_warnings():
        directory = Path(work)
        # Only an explicit path requests a previously written preset. The default rebuilds each device from these decisions.
        bank_path = Path(preset_path) if preset_path is not None else preset.io_write_bank_preset(results, directory / f"{preset.PRESET_NAME}.yaml")
        # The LIGHTMATTER_2025 bench receives only fitted device leaves. The LIGHTMATTER_2026 bank also receives its own system settings.
        bench_path = Path(bench_preset_path) if bench_preset_path is not None else preset.io_write_bench_preset(results, directory / f"{preset.BENCH_PRESET_NAME}.yaml")
        bank, bench = replicas.io_load_config(bank_path), replicas.io_load_config(bench_path)
        warnings.simplefilter("ignore")
        # run the original and calibrated model under the same target protocol.
        for target_id, target in io_calibration_targets().items():
            # an empty selection requests the complete calibration table.
            if ids and target_id not in ids:
                continue
            # LIGHTMATTER_2025 targets describe the bench chip. Other targets describe the LIGHTMATTER_2026 bank.
            plant, name = (bench, bench_path.stem) if target.generation == "LIGHTMATTER_2025" else (bank, bank_path.stem)
            before = _validation_replica_record(target, None)
            after = _validation_replica_record(target, plant)
            table[target_id] = {"before": before, "after": after, "plant_after": name,
                                "plant_after_fingerprint": plant.helper_device_fingerprint(), "fit": bool(target.validation_fit)}
            log(f"  {target_id}: before {before.get('level')} (|r| {_helper_format_residual(before.get('max_abs_residual'))}) -> "
                f"after {after.get('level')} (|r| {_helper_format_residual(after.get('max_abs_residual'))})")
    return table


# a plain-text table of the before/after verdicts and residuals from the saved target comparisons.
def helper_format_comparison(
    table: Mapping[str, dict],  # table = comparisons (1) - original and fitted result keyed by target identifier - type mapping
) -> str:  # return = text (1) - one row per target with its verdicts and largest absolute residuals - type str
    rows = [f"{'id':8s} {'before':>10s} {'Max error before':>16s} {'after':>10s} {'Max error after':>15s}"]
    # keep each target in its own row so both residuals refer to the same measurement.
    for target_id, record in table.items():
        before, after = record["before"], record["after"]
        rows.append(f"{target_id:8s} {str(before.get('level')):>10s} {_helper_format_residual(before.get('max_abs_residual')):>16s} "
                    f"{str(after.get('level')):>10s} {_helper_format_residual(after.get('max_abs_residual')):>15s}")
    return "\n".join(rows)


# markdown tables of a fit record — per group, the hypothesis comparison and the leaf decisions.
def helper_format_fit_summary(
    results: Mapping[str, Any],  # results = fits (1) - hypotheses, scores and parameter decisions grouped by calibration fit - type mapping
) -> str:  # return = markdown (1) - fit comparisons and recorded uncertainty for each parameter - type str
    out = []
    # each fit group compares hypotheses against its own set of measurements.
    for g, group in results["groups"].items():
        out.append(f"### {g} ({', '.join(group['targets'])}), nominal `{group['nominal']}`\n")
        out.append("| Hypothesis | Chi-squared | Degrees of freedom | Fitted parameters | Likelihood ratio | Birge-scaled likelihood ratio | AIC difference |")
        out.append("|---|---|---|---|---|---|---|")
        comparisons = group["comparison"]["rows"]
        # Older records measured AIC differences from the best raw fit. The smallest AIC is the reference for this table.
        minimum_aic = min((row["aic"] for row in comparisons), default=0.0)
        # Each row reports one hypothesis against the same measurements.
        for r in comparisons:
            # Subtract the smallest AIC so the preferred complexity-adjusted fit scores zero.
            out.append(f"| {r['hypothesis']} | {r['chi2']:.4g} | {r['dof']} | {r['n_params']} | "
                       f"{r['likelihood_ratio']:.3g} | {r['likelihood_ratio_birge']:.3g} | {r['aic'] - minimum_aic:.3g} |")
        out.append("")
        out.append("| Parameter | Selected value | Previous value | Source | 95% profile range | Range / prior width | Decision rule |")
        out.append("|---|---|---|---|---|---|---|")
        # the range describes which parameter values the measurements can distinguish.
        for decision in group["decisions"]:
            ident = decision["identifiable"]
            hull = ident.get("profile_95")
            # a missing profile range means the fit supplied no interval.
            hull_text = f"{hull[0]:.4g} .. {hull[1]:.4g}" if hull else "-"
            v = decision["value"]
            # format continuous parameters and preserve categorical parameter names.
            value_text = f"{v:.5g}" if isinstance(v, (int, float)) else str(v)
            previous_value = decision["previous_value"]
            # the original parameter uses the same precision for comparison.
            previous_text = f"{previous_value:.5g}" if isinstance(previous_value, (int, float)) else str(previous_value)
            width_frac = ident.get("width_frac")
            # record the fit proposal even when the decision retained the previous value.
            out.append(f"| `{decision['path']}` | {value_text}{'' if decision.get('write_value',
                True) else ' (not written)'} | "
                       f"{previous_text} ({decision['previous_provenance']}) | {decision['provenance']} | {hull_text} | "
                       f"{'-' if width_frac is None else f'{width_frac:.2f}'} | {ident.get('rule', '')} |")
            # list alternative values beside the parameter that they describe.
            for an, a in (decision.get("alternatives") or {}).items():
                out.append(f"| &nbsp;&nbsp;alt `{an}` | {a['value']:.5g} | | {a.get('provenance')} | | | |")
        out.append("")
    return "\n".join(out)


# run target `t` through its replica on `plant` (None — the target's own uncalibrated preset).
def _validation_replica_record(
    t: Target,  # t = target (1) - measured quantity, experiment protocol and acceptance tolerance - type Target
    plant: Config | None,  # plant = model (1) - realized-input preset or None for the original device preset - type Config or None
) -> dict:  # return = record (1) - predicted value, elapsed seconds and any tolerance verdict - type dict
    started = time.time()
    result = replicas.assembly_target_prediction(t, plant)
    # retain the elapsed seconds and a short diagnostic even when the replica cannot produce a value.
    record: dict[str, Any] = {"status": result.status, "value": packing_fit_value(result.value), "notes": list(result.notes)[:3],
                           "runtime_s": time.time() - started}
    # only a completed prediction can be scored against the measured value.
    if result.status == "ok":
        evaluation = validation_score_prediction(t, result.value)
        record.update(level=evaluation.level, passed=evaluation.passed,
            max_abs_residual=evaluation.max_abs_residual, z=evaluation.z)
    return record


# a residual to 4 significant digits, or "-" when there is none.
def _helper_format_residual(
    x: float | None,  # x = error (target units) - largest absolute difference between measurement and prediction - type float scalar or None
) -> str:  # return = text (1) - residual rounded to four significant figures or a dash for missing data - type str
    # a dash keeps missing predictions distinct from exact agreement.
    return "-" if x is None else f"{x:.4g}"
