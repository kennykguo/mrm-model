# Opt-in G26 TLC with dark-current handling, deep-fade recovery and sample-aligned gain correction.

from dataclasses import dataclass, field

import numpy as np

from ..controller import CORES, TlcArm2Controller
from .dark_current import attach as attach_dark_current
from .moderate_fade import attach_sample_aligned_fade
from .neighbor_hold import attach as attach_neighbor_hold
from .power_recovery import _make_core
from .strict_capture import attach as attach_strict_capture


_CORE = "aligned_thermal_fade"
_SCAN_STAGES = {"fade": 1, "map": 2, "peak": 3, "capture": 4, "timeout": 5}


def _build_core(spec, *, ts, n_out, params):
    def decorate(core):
        attach_dark_current(core)
        ctl = core.ctl

        def scan_has_priority():
            scanning = np.zeros(ctl.N, dtype=bool)
            scanning[list(ctl.sweeps)] = True
            return scanning | (ctl.k < ctl.relock_hold_until)

        attach_strict_capture(core)
        attach_neighbor_hold(core, disable_guard=scan_has_priority)

    core = _make_core(spec, ts=ts, n_out=n_out, params=params, decorate=decorate)
    return attach_sample_aligned_fade(core)


CORES[_CORE] = _build_core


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

    def telemetry(self):
        data = super().telemetry()
        shape = self.shape("B", "N")
        stage = np.zeros(shape, dtype=np.int8)
        captured = np.zeros(shape, dtype=bool)
        guarded = np.zeros(shape, dtype=bool)
        dark_active = np.zeros(shape, dtype=bool)
        fade_ratio = np.zeros(shape)
        for world, core in enumerate(self.cores or []):
            ctl = core.ctl
            for _, ring, event, *_ in ctl.events:
                if event in _SCAN_STAGES:
                    stage[world, ring] = _SCAN_STAGES[event]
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
