# Opt-in LIGHTMATTER_2026 TLC with dark-current handling, deep-fade recovery and sample-aligned gain correction.

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import numpy as np

from mrm.control.api import ControllerSpec

from ..controller import CORES, TlcArm2Controller
from ..faithful_core import FaithfulCore
from .dark_current import assembly_dark_current_estimator
from .moderate_fade import assembly_sample_aligned_fade
from .neighbor_hold import assembly_neighbor_hold_guard
from .power_recovery import OpticalFadeCore, assembly_optical_fade_core
from .strict_capture import assembly_strict_capture


_CORE = "aligned_thermal_fade"
_SCAN_STAGES = {"fade": 1, "map": 2, "peak": 3, "capture": 4, "timeout": 5}


# rings whose scan takes priority over the neighbor hold - sweeping rings and rings still in their relock hold.
# axes - N = rings.
def _helper_scan_priority_rings(
    ctl: OpticalFadeCore,  # ctl = controller core (mixed units) - fade core with its active sweeps and relock holds - type OpticalFadeCore
) -> np.ndarray:  # return = priority (1) - True for rings that are sweeping or still in their relock hold, shape (N,) - type bool ndarray
    scanning = np.zeros(ctl.N, dtype=bool)
    scanning[list(ctl.sweeps)] = True
    # a ring in its relock hold keeps priority until the hold step.
    return scanning | (ctl.k < ctl.relock_hold_until)


# add dark-current handling, strict capture and the neighbor hold to the adapter's fade core, in that order.
def _assembly_decorate_aligned_core(
    core: FaithfulCore,  # core = adapter (mixed units) - shipped adapter whose inner core is the optical fade core - type FaithfulCore
) -> None:  # return = None - modifies the adapter's fade core in place - type None
    assembly_dark_current_estimator(core)
    assembly_strict_capture(core)
    # the neighbor hold yields to rings whose scan has priority.
    assembly_neighbor_hold_guard(core, disable_guard=partial(_helper_scan_priority_rings, core.ctl))


# build one world's aligned thermal fade core - the decorated fade core with the sample-aligned fade monitor.
def _assembly_aligned_thermal_fade_core(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller interface with the nominal design and heater DAC range and latency - type ControllerSpec
    *,
    ts: float,  # ts = T_s (s) - core period the adapter runs the core at - type float
    n_out: int,  # n_out = n_out (samples) - heater samples the adapter emits per core step - type int
    params: AlignedThermalFadeStrictTLC.Params,  # params = settings (mixed units) - controller Params with dither, overrides, second-arm options and the fade settings - type AlignedThermalFadeStrictTLC.Params
) -> FaithfulCore:  # return = core (mixed units) - adapter whose inner core is the decorated fade core - type FaithfulCore
    core = assembly_optical_fade_core(spec, ts=ts, n_out=n_out, params=params, decorate=_assembly_decorate_aligned_core)
    # the fade monitor wraps the block step last, so it runs before every other block-step change.
    return assembly_sample_aligned_fade(core)


CORES[_CORE] = _assembly_aligned_thermal_fade_core


class AlignedThermalFadeStrictTLC(TlcArm2Controller):
    name = "tlc_software_strict_aligned_thermal_fade"

    @dataclass
    class Params(TlcArm2Controller.Params):
        core: str = field(default=_CORE, init=False)
        enable_process_model: bool = True
        enable_reacquisition: bool = True
        hold_measured_scale: bool = True
        fade_ratio: float = 0.28
        scan_step_codes: float = 320.0
        probe_step_codes: float = 56.0
        search_span_codes: float = 8500.0
        search_timeout_s: float = 0.035

    # add the scan stage, capture, dark guard, dark offset and moderate fade ratio of every ring to the adapter telemetry.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: AlignedThermalFadeStrictTLC,  # self = controller (mixed units) - multirate adapter around one aligned thermal fade core per world - type AlignedThermalFadeStrictTLC
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - TLC state, estimates and flags plus the fade fields, keyed by name - type dict[str, np.ndarray], each shape (B, N)
        data = super().telemetry()
        shape = self.helper_named_shape("B", "N")
        stage = np.zeros(shape, dtype=np.int8)
        captured = np.zeros(shape, dtype=bool)
        guarded = np.zeros(shape, dtype=bool)
        dark_active = np.zeros(shape, dtype=bool)
        # fade ratios stay zero for worlds without a core.
        fade_ratio = np.zeros(shape)
        # each world reports its core's last scan stage and capture per ring, and its dark and fade state.
        for world, core in enumerate(self.cores or []):
            ctl = core.ctl
            # later events overwrite earlier ones, so the last scan stage of each ring remains.
            for _, ring, event, *_ in ctl.events:
                # only scan events set a stage.
                if event in _SCAN_STAGES:
                    stage[world, ring] = _SCAN_STAGES[event]
                # any capture marks the ring captured.
                if event == "capture":
                    captured[world, ring] = True
            guarded[world] = getattr(ctl, "dark_guard", False)
            dark_active[world] = ctl.ukf.active
            fade_ratio[world] = ctl.moderate_fade.last_scale_ratio

        # Keep the telemetry fields used by the benchmark overlays.
        data.update(software_scan_stage=stage, software_captured=captured, software_guard=guarded,
                    software_backup=np.zeros(shape, dtype=bool), dark_offset_active=dark_active,
                    moderate_fade_ratio=fade_ratio)
        return data
