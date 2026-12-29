"""Physical parameters shared between the LIGHTMATTER_2025 calibration bench and LIGHTMATTER_2026 bank."""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from tempfile import NamedTemporaryFile, TemporaryDirectory
import yaml

from mrm.params.config import Config
from mrm.params.configuration.definitions import PACKAGE_DIR, PRESET_DIR
from mrm.validation import replicas


BENCH = "lightmatter_2025_single_ring_test_device"     # preset of the LIGHTMATTER_2025 bench device (CAL-1..5, 7, 10, 11)
BANK = "lightmatter_2026_eight_ring_transmitter"                   # preset of the LIGHTMATTER_2026 bank (CAL-8, 9, 12, 14)

# the preset leaves that the groups fit (override paths)
LEAF_ALPHA_OTHER = "ring.optics.loss_budget.alpha_other_abs_db_per_cm"     # dB/cm - sets Q_i, so the coupling branch
LEAF_Q_LOADED = "ring.optics.q_loaded"
LEAF_COUPLER_DISPERSION = "ring.optics.dln_kappa2_through_dlambda_per_nm"  # 1/nm
LEAF_DLN_ALPHA_DT_RING = "ring.optics.dln_alpha_dt_ring_per_k"             # 1/K, loss rise with ring temperature
LEAF_DLN_ALPHA_DT_HEATER = "ring.optics.dln_alpha_dt_heater_per_k"         # 1/K, loss rise with heater temperature
LEAF_P_FSR = "ring.heater.p_fsr_mw"                                         # mW of heater power per FSR of tuning
LEAF_R_COLD = "ring.heater.r_cold_ohm"
LEAF_HEATER_SELF_RATIO = "ring.thermal.heater_self_ratio"
LEAF_RESONANCE_OFFSET = "ring.optics.resonance_offset_nm"
LEAF_JUNCTION_EFF = "ring.junction.eff_at_0v_pm_per_v"
LEAF_SERIES_RESISTANCE = "ring.junction.series_resistance_ohm"
LEAF_CAPACITANCE_0V = "ring.junction.capacitance_at_0v_ff"
LEAF_MONITOR_GAIN = "ring.monitor.gain_scale"
LEAF_DRIVE_SWING = "driver.swing_pp_v"
LEAF_HEATER_FULL_SCALE = "ring.heater.full_scale_v"
LEAF_LINE_OFFSET = "laser.line_offset_ghz"


# Context of the earlier fits
# carry earlier fit results into later replica predictions.
# `device` overrides apply to bench and bank presets.
# `system` overrides apply to the bank.
# `ranges` widens allowed ranges in temporary child presets without changing their starting values or provenance.
# these allowed ranges are separate from the statistical priors used by the fits.
@dataclasses.dataclass
class Context:

    device: dict[str, Any] = dataclasses.field(default_factory=dict)
    system: dict[str, Any] = dataclasses.field(default_factory=dict)
    ranges: dict[str, list[float]] = dataclasses.field(default_factory=dict)
    _scratch_dir: Any = dataclasses.field(default=None, repr=False)
    _widened_children: dict = dataclasses.field(default_factory=dict, repr=False)

    # Reuse the scratch child for the same parent and range settings across all evaluations of a fit.
    def cache_device_parent(
        self: Context,  # self = context (mixed units) - earlier estimates, widened ranges and their temporary device files - type Context
        preset: str | Path,  # preset = parent (1) - shipped device name or path to a calibrated or custom device - type str | Path
    ) -> (
        str | Path  # return = parent (1) - original device or cached child with the current allowed ranges - type str | Path
    ):
        # A fit using the declared device ranges can load the original preset directly.
        if not self.ranges:
            # No temporary child is needed when all preset ranges remain usable.
            return preset
        key = (preset, tuple(sorted((k, tuple(v)) for k, v in self.ranges.items())))
        # Reuse the child only while both the parent and every requested range match.
        if key not in self._widened_children:
            # The first wider-ranging measurement creates a scratch directory owned by this fit context.
            if self._scratch_dir is None:
                self._scratch_dir = TemporaryDirectory(prefix="mrm_calibration_")
            self._widened_children[key] = io_write_range_preset(preset, self.ranges, self._scratch_dir.name)
        return self._widened_children[key]

    # Apply earlier fitted device values, bank-only values and this measurement's overrides in that order.
    def assembly_device(
        self: Context,  # self = context (mixed units) - earlier estimates, widened ranges and their temporary device files - type Context
        preset: str | Path,  # preset = parent (1) - shipped device name or path to a calibrated or custom device - type str | Path
        extra: Mapping[str, Any] | None = None,  # extra = overrides (field units) - measurement-specific values applied after previous fit decisions - type Mapping[str, Any] | None
        alts: Mapping[str, str] | None = None,  # alts = choices (1) - optional named physical alternatives pinned for this measurement - type Mapping[str, str] | None
    ) -> (
        Config  # return = device (mixed units) - resolved bank or bench for the measurement at these fit coordinates - type Config
    ):
        overrides = dict(self.device)
        # Shared chip estimates apply to both devices, while LIGHTMATTER_2026 bank settings must stay off the LIGHTMATTER_2025 measurement bench.
        if self.system and preset != BENCH:
            # The named bank can accept its system estimates without an inheritance lookup.
            if preset == BANK:
                overrides.update(self.system)
            else:
                # A custom device filename gives no indication whether its parent is the LIGHTMATTER_2025 bench or the bank.
                config = replicas.io_load_config(preset)
                # Resolve the shipped LIGHTMATTER_2025 bench identity against the paths recorded by the real preset loader.
                bench = (PRESET_DIR / f"{BENCH}.yaml").resolve()
                ancestry = {(PACKAGE_DIR.parent.parent / name).resolve() for name in config.files}
                # A descendant of the LIGHTMATTER_2025 bench retains its own laser, electronics and channel plan.
                if bench not in ancestry:
                    overrides.update(self.system)
        overrides.update(extra or {})
        return replicas.io_load_config(self.cache_device_parent(preset), overrides=overrides, alts=dict(alts or {}))


# write a scratch child preset of `preset` into `directory`.
# it restates each leaf of `ranges` with its own value, provenance, generation and source, and with the given plausible range.
# nothing else changes.
# returns the path of the file.
def io_write_range_preset(
    preset: str | Path,  # preset = parent (1) - shipped device name or path to a calibrated or custom device - type str | Path
    ranges: Mapping[str, Sequence[float]],  # ranges = ranges (field units) - permitted lower and upper physical values keyed by preset field - type Mapping[str, Sequence[float]]
    directory: str | Path,  # directory = directory (1) - scratch directory in which to create the widened child preset - type str | Path
) -> (
    Path  # return = child (1) - scratch YAML with widened measurement limits and its original parent - type Path
):
    cfg = replicas.io_load_config(preset)
    # Extend the actual input file, including a locally supplied parent whose filename differs from its declared name.
    parent = (PACKAGE_DIR.parent.parent / cfg.files[-1]).resolve()
    doc: dict = {"extends": str(parent), "meta": {"name": f"{cfg.name}_widened", "kind": "preset"}}
    # Restate only the fields whose allowed values must widen to evaluate this measurement.
    for path, rng in ranges.items():
        leaf = cfg.leaves[path]
        node = doc
        keys = path.split(".")
        # Rebuild the parent dictionaries of each field so the child YAML uses the same dotted parameter paths.
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = {"value": float(leaf.value), "provenance": leaf.provenance, "generation": leaf.generation,
                          "source": leaf.source, "range": [float(rng[0]), float(rng[1])]}
    # Allocate a unique file even when two contexts prepare different ranges in one scratch directory.
    with NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".yaml", prefix="fit_ranges_", dir=directory,
                            delete=False) as stream:
        yaml.safe_dump(doc, stream, sort_keys=False)
        # The context retains this child for each evaluation using the same physical range.
        return Path(stream.name)
