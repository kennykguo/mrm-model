# Cross-check a shared fade and verify the red-flank response before tracking.

from dataclasses import dataclass, field

import numpy as np

from ..core.optics import drop_avg


@dataclass
class Candidate:
    local_ratio: float
    stable_steps: int = 0
    phase: str = "align"
    step: int = 0
    anchor: float = 0.0
    before: float = 0.0
    probe_level: float = 0.0


@dataclass
class FadeGroup:
    candidates: dict[int, Candidate] = field(default_factory=dict)
    ratio: float | None = None


class CaptureVerification:
    def __init__(self, ctl):
        self.ctl = ctl
        self.advance_original = ctl._advance_sweep
        self.capture_original = ctl._capture
        self.groups: dict[int, FadeGroup] = {}
        self.validated = np.zeros(ctl.N, dtype=bool)
        self.ratio = np.full(ctl.N, np.nan)
        self.response = np.full(ctl.N, np.nan)
        self.peak_gain = np.array([drop_avg(0.0, w, ctl.cal.mod) for w in ctl.cal.hwhm])

    def peak_ratio(self, i, sw):
        return sw.peak_level / (self.peak_gain[i] * sw.start_scale)

    def propose(self, i, sw, time):
        ratio = self.peak_ratio(i, sw)
        self.groups.setdefault(sw.start_step, FadeGroup()).candidates[i] = Candidate(ratio)
        self.validated[i] = False
        self.ratio[i] = np.nan
        self.response[i] = np.nan
        self.ctl.events.append((time, i, "capture_candidate", self.ctl._code(self.ctl.u_cmd[i]), ratio))

    def corroborate(self, group, sw, i, time):
        ctl = self.ctl
        dark_active = getattr(ctl.ukf, "active", np.zeros(ctl.N, dtype=bool))
        lanes = [(j, lane) for j, lane in ctl.sweeps.items()
                 if lane.start_step == sw.start_step and not dark_active[j]]
        peaks = np.array([self.peak_ratio(j, lane) for j, lane in lanes if lane.stage == "return"])
        peaks = np.sort(peaks[(peaks >= 0.15) & (peaks <= 1.05)])
        if peaks.size < 2:
            return
        elapsed = (ctl.k - sw.start_step) * ctl.cp.ts
        # Early agreement is accepted only after every voting lane has seen both sides of a maximum.
        if peaks.size == len(lanes) and peaks[-1] <= 1.12 * peaks[0]:
            group.ratio = float(np.median(peaks))
        elif elapsed >= 2 * ctl.cp.lockin_window:
            # Lower maxima can be truncated by the thermal fold. Take the upper supported cluster,
            # with corroboration from another lane, so a single large wrong-fringe peak cannot vote alone.
            for upper in peaks[:0:-1]:
                cluster = peaks[(peaks <= upper) & (peaks >= 0.91 * upper)]
                if cluster.size >= 2:
                    group.ratio = float(np.median(cluster))
                    break
        if group.ratio is not None:
            ctl.events.append((time, i, "capture_consensus", float(peaks.size), group.ratio))

    def advance(self, i, sw, time):
        ctl = self.ctl
        group = self.groups.get(sw.start_step)
        candidate = group.candidates.get(i) if group is not None else None
        if candidate is None or (ctl.k - sw.start_step) * ctl.cp.ts >= ctl.experiment.search_timeout_s:
            return self.advance_original(i, sw, time)
        level = ctl.level[i]
        if not np.isfinite(level):
            return
        if group.ratio is None:
            self.corroborate(group, sw, i, time)
        code = ctl._code(ctl.u_cmd[i])
        scale_ratio = candidate.local_ratio
        if group.ratio is not None and abs(scale_ratio / group.ratio - 1.0) > 0.045:
            scale_ratio = group.ratio
        target = scale_ratio * sw.start_level
        error = level / target - 1.0
        current_step = ctl.k

        if candidate.phase == "probe":
            if current_step - candidate.step < 2:
                return
            candidate.probe_level = level
            sw.command_code = candidate.anchor
            candidate.phase = "return"
            candidate.step = current_step
            return
        if candidate.phase == "return":
            if current_step - candidate.step < 2:
                return
            fall = (0.5 * (candidate.before + level) - candidate.probe_level) / target
            self.response[i] = fall
            if fall >= 0.008 and abs(error) <= 0.035:
                self.validated[i] = True
                self.ratio[i] = scale_ratio
                ctl.events.append((time, i, "capture_verified", code, fall))
                # Use a corroborated scale for both the initial UKF measurement and the thermal recalibration.
                sw.peak_level = scale_ratio * sw.start_scale * self.peak_gain[i]
                self.capture_original(i, sw, time)
                return
            ctl.events.append((time, i, "capture_probe_retry", code, fall))
            candidate.stable_steps = 0
            candidate.phase = "align"

        if group.ratio is not None and abs(error) <= 0.018:
            candidate.stable_steps += 1
        else:
            candidate.stable_steps = 0
        if candidate.stable_steps >= 3 and code + 64.0 <= sw.upper_bound:
            candidate.anchor = code
            candidate.before = level
            candidate.phase = "probe"
            candidate.step = current_step
            sw.command_code = code + 64.0
            return

        # Even while the other peaks are pending, follow the transient red setpoint to stay on its branch.
        correction = np.clip(640.0 * error, -80.0, 80.0)
        sw.command_code = float(np.clip(code + correction, sw.lower_bound, sw.upper_bound))


def attach(core):
    """Add strict optical capture to an already constructed FaithfulCore wrapper."""
    check = CaptureVerification(core.ctl)
    core.ctl.strict_capture = check
    core.ctl._advance_sweep = check.advance
    core.ctl._capture = check.propose
    return core
