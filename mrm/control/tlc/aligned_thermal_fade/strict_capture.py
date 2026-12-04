# Cross-check a shared fade and verify the red-flank response before tracking.

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.optics import physics_data_averaged_drop
from ..faithful_core import FaithfulCore
from .power_recovery import OpticalFadeCore, Sweep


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


# replace the fade core's sweep step and capture with a verified capture.
# a ring proposes a capture at its peak, aligns to a corroborated fade ratio, then probes the red flank before capturing.
class CaptureVerification:

    # keep the core's original sweep step and capture, and clear every ring's verification result.
    # axes - N = rings.
    def __init__(
        self: CaptureVerification,  # self = verifier (mixed units) - capture candidates, fade groups and per-ring verification results - type CaptureVerification
        ctl: OpticalFadeCore,  # ctl = controller core (mixed units) - fade core whose sweep step and capture are replaced - type OpticalFadeCore
    ) -> None:  # return = None - stores the original methods, empty groups and unverified rings on self - type None
        self.ctl = ctl
        self.advance_original = ctl._helper_scan_sweep
        self.capture_original = ctl._helper_capture_ring
        # groups start empty and every ring starts unverified with unknown ratio and response.
        self.groups: dict[int, FadeGroup] = {}
        self.validated = np.zeros(ctl.N, dtype=bool)
        self.ratio = np.full(ctl.N, np.nan)
        self.response = np.full(ctl.N, np.nan)
        # peak_gain is the data-averaged drop at zero detuning, the lineshape peak of each ring.
        self.peak_gain = np.array([physics_data_averaged_drop(0.0, w, ctl.cal.mod) for w in ctl.cal.hwhm])

    # ratio of a sweep's observed peak level to the peak expected at the sweep's starting optical scale.
    def helper_peak_scale_ratio(
        self: CaptureVerification,  # self = verifier (mixed units) - capture candidates, fade groups and per-ring verification results - type CaptureVerification
        i: int,  # i = ring index (1) - ring whose sweep is measured - type int
        sw: Sweep,  # sw = sweep (mixed units) - the ring's reacquisition sweep with its peak level and starting scale - type Sweep
    ) -> float:  # return = ratio (1) - peak level over drop peak times starting scale, the fade ratio this ring saw - type float
        # ratio = peak_level / (D(0) * start_scale), with D(0) the lineshape peak.
        return sw.peak_level / (self.peak_gain[i] * sw.start_scale)

    # record a capture candidate at the sweep's peak instead of capturing immediately.
    def helper_propose_capture(
        self: CaptureVerification,  # self = verifier (mixed units) - capture candidates, fade groups and per-ring verification results - type CaptureVerification
        i: int,  # i = ring index (1) - ring whose sweep reached a capture point - type int
        sw: Sweep,  # sw = sweep (mixed units) - the ring's reacquisition sweep - type Sweep
        time: float,  # time = t (s) - controller time at the end of this block - type float
    ) -> None:  # return = None - adds the candidate to its fade group, clears the ring's result and logs the event - type None
        ratio = self.helper_peak_scale_ratio(i, sw)
        # candidates whose sweeps started on the same step share one fade group.
        self.groups.setdefault(sw.start_step, FadeGroup()).candidates[i] = Candidate(ratio)
        # a new candidate clears any previous verification of this ring.
        self.validated[i] = False
        self.ratio[i] = np.nan
        self.response[i] = np.nan
        self.ctl.events.append((time, i, "capture_candidate", self.ctl._helper_heater_code(self.ctl.u_cmd[i]), ratio))

    # set the group's shared fade ratio once the returning lanes of the same fade agree on their peak ratios.
    # axes - P = plausible peak ratios.
    def helper_corroborate_shared_fade(
        self: CaptureVerification,  # self = verifier (mixed units) - capture candidates, fade groups and per-ring verification results - type CaptureVerification
        group: FadeGroup,  # group = fade group (1) - candidates that started on the same step, and their shared ratio - type FadeGroup
        sw: Sweep,  # sw = sweep (mixed units) - the requesting ring's sweep, which sets the group's start step - type Sweep
        i: int,  # i = ring index (1) - ring that requested the consensus, recorded with the event - type int
        time: float,  # time = t (s) - controller time at the end of this block - type float
    ) -> None:  # return = None - sets group.ratio and logs a consensus event when the lanes agree - type None
        ctl = self.ctl
        # rings with an active dark offset do not vote, and a filter without offsets has none active.
        dark_active = getattr(ctl.ukf, "active", np.zeros(ctl.N, dtype=bool))
        lanes = [(j, lane) for j, lane in ctl.sweeps.items()
                 if lane.start_step == sw.start_step and not dark_active[j]]
        # only lanes returning from a mapped peak have a complete peak ratio.
        peaks = np.array([self.helper_peak_scale_ratio(j, lane) for j, lane in lanes if lane.stage == "return"])
        # plausible ratios lie between 0.15 and 1.05, sorted so peaks has shape (P,) in ascending order.
        peaks = np.sort(peaks[(peaks >= 0.15) & (peaks <= 1.05)])
        # a consensus needs at least two votes.
        if peaks.size < 2:
            return
        # elapsed search time in seconds since the fade started.
        elapsed = (ctl.k - sw.start_step) * ctl.cp.ts
        # early agreement is accepted only after every voting lane has seen both sides of a maximum.
        if peaks.size == len(lanes) and peaks[-1] <= 1.12 * peaks[0]:
            group.ratio = float(np.median(peaks))
        elif elapsed >= 2 * ctl.cp.lockin_window:
            # lower maxima can be truncated by the thermal fold. Take the upper supported cluster,
            # with corroboration from another lane, so a single large wrong-fringe peak cannot vote alone.
            for upper in peaks[:0:-1]:
                # the cluster holds the peaks from 91 % of this upper peak up to it.
                cluster = peaks[(peaks <= upper) & (peaks >= 0.91 * upper)]
                # two members make a supported cluster, whose median sets the shared ratio.
                if cluster.size >= 2:
                    group.ratio = float(np.median(cluster))
                    # the highest supported cluster wins, so lower clusters are not examined.
                    break
        # a consensus, new or earlier, is logged for the requesting ring.
        if group.ratio is not None:
            ctl.events.append((time, i, "capture_consensus", float(peaks.size), group.ratio))

    # step one ring's verified capture - align to the fade ratio, probe 64 codes hotter, then capture.
    # rings without a candidate, or past the search timeout, continue the core's original sweep.
    def helper_track_capture_candidate(
        self: CaptureVerification,  # self = verifier (mixed units) - capture candidates, fade groups and per-ring verification results - type CaptureVerification
        i: int,  # i = ring index (1) - ring whose sweep is stepped - type int
        sw: Sweep,  # sw = sweep (mixed units) - the ring's reacquisition sweep, whose command code is set here - type Sweep
        time: float,  # time = t (s) - controller time at the end of this block - type float
    ) -> None:  # return = None - updates the candidate, the sweep command and the verification results in place - type None
        ctl = self.ctl
        group = self.groups.get(sw.start_step)
        # a ring has a candidate only if its fade group exists.
        candidate = group.candidates.get(i) if group is not None else None
        # without a candidate, or after the search timeout, the original sweep continues.
        if candidate is None or (ctl.k - sw.start_step) * ctl.cp.ts >= ctl.experiment.search_timeout_s:
            return self.advance_original(i, sw, time)
        level = ctl.level[i]
        # a missing monitor level gives nothing to align to in this block.
        if not np.isfinite(level):
            return
        # the group looks for a shared ratio until it has one.
        if group.ratio is None:
            self.helper_corroborate_shared_fade(group, sw, i, time)
        code = ctl._helper_heater_code(ctl.u_cmd[i])
        scale_ratio = candidate.local_ratio
        # a local ratio more than 4.5 % from the shared ratio yields to the shared ratio.
        if group.ratio is not None and abs(scale_ratio / group.ratio - 1.0) > 0.045:
            scale_ratio = group.ratio
        # target is the starting level scaled by the fade ratio, and error is the relative miss.
        target = scale_ratio * sw.start_level
        error = level / target - 1.0
        current_step = ctl.k

        # after a probe settles for two steps, record its level and return to the anchor code.
        if candidate.phase == "probe":
            # the probe needs two steps to settle.
            if current_step - candidate.step < 2:
                return
            candidate.probe_level = level
            sw.command_code = candidate.anchor
            candidate.phase = "return"
            candidate.step = current_step
            # the return to the anchor starts on the next block.
            return
        # after the return settles for two steps, judge the level change caused by the probe.
        if candidate.phase == "return":
            # the return needs two steps to settle.
            if current_step - candidate.step < 2:
                return
            # fall = (mean of the levels before and after the probe - probe level) / target.
            fall = (0.5 * (candidate.before + level) - candidate.probe_level) / target
            self.response[i] = fall
            # a fall of at least 0.8 % with the level within 3.5 % of target verifies the capture.
            if fall >= 0.008 and abs(error) <= 0.035:
                self.validated[i] = True
                self.ratio[i] = scale_ratio
                ctl.events.append((time, i, "capture_verified", code, fall))
                # use a corroborated scale for both the initial UKF measurement and the thermal recalibration.
                sw.peak_level = scale_ratio * sw.start_scale * self.peak_gain[i]
                self.capture_original(i, sw, time)
                # the core's capture has ended this ring's sweep.
                return
            # a probe that fails the test restarts the alignment.
            ctl.events.append((time, i, "capture_probe_retry", code, fall))
            candidate.stable_steps = 0
            candidate.phase = "align"

        # count consecutive blocks within 1.8 % of the shared-ratio target.
        if group.ratio is not None and abs(error) <= 0.018:
            candidate.stable_steps += 1
        else:
            # a miss, or a group without a shared ratio, restarts the count.
            candidate.stable_steps = 0
        # after three stable blocks, probe 64 codes hotter when the upper bound allows it.
        if candidate.stable_steps >= 3 and code + 64.0 <= sw.upper_bound:
            # remember the anchor code and level, then command the probe 64 codes above the anchor.
            candidate.anchor = code
            candidate.before = level
            candidate.phase = "probe"
            candidate.step = current_step
            sw.command_code = code + 64.0
            # the probe starts on the next block.
            return

        # even while the other peaks are pending, follow the transient red setpoint to stay on its branch.
        # the correction is 640 codes per unit relative error, limited to 80 codes per block.
        correction = np.clip(640.0 * error, -80.0, 80.0)
        sw.command_code = float(np.clip(code + correction, sw.lower_bound, sw.upper_bound))


# add strict optical capture to an already constructed FaithfulCore wrapper.
def assembly_strict_capture(
    core: FaithfulCore,  # core = adapter (mixed units) - shipped adapter whose inner fade core is modified - type FaithfulCore
) -> FaithfulCore:  # return = core (mixed units) - the same adapter with the verified capture installed - type FaithfulCore
    check = CaptureVerification(core.ctl)
    core.ctl.strict_capture = check
    # the fade core calls these two methods by name, so the verifier replaces them on the instance.
    core.ctl._helper_scan_sweep = check.helper_track_capture_candidate
    core.ctl._helper_capture_ring = check.helper_propose_capture
    return core
