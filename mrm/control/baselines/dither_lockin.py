# estimate drop-line slope and curvature with heater dither, then adjust the centre code.
# apply four phases around centre u_c — +A, zero, -A, zero.
# hold each for phase_steps controller updates.
# discard blank_steps for settling, then average monitor block means for each phase.
# a full cycle supplies S1, a slope estimate in ADC codes per heater code, and S2, a curvature estimate in ADC codes per squared heater code.
# see _helper_dither_ring_step for the cross-cycle formulas.
# 'peak' seeks S1=0.
# default 'inflection' seeks stable-side S2=0.
# an ideal Lorentzian inflection has delta/HWHM=1/sqrt(3), about 131 pm for nominal NRZ-averaged lightmatter_2026_eight_ring_transmitter.
# the nominal peak is only about
# 9 pm from a fold, so peak dithering can cross it and lose lock.
# inflection seeking avoids a fixed monitor-amplitude target.
# its ideal position is independent of laser power.
# strong self-heating still weakens its correction signal and slows the loop.
# default phase_steps=6 at 100 kHz gives a 240 us cycle, about 4.2 kHz, inside PAT-3's 1 kHz–1 MHz band.
# update once per cycle.
# practical bandwidth well below one-tenth dither frequency is about 400 Hz, too slow for the slide-10 aggressor's 183 pm/ms target shift.
# dithering also modulates transmitted data.
# default A=256 codes produces about 13 pm of detuning near relief R=7.
# the 2f signal falls as 1/R^3.
# _helper_dither_ring_step is the Python algorithm.
# helper_dither_lockin_compiled_step in dither_lockin_compiled is its compiled mirror with identical arithmetic.
# both start on the assigned line's stable branch, using init_codes or the applied heater register.
# fall detection enters guarded RECAPTURE, as in pi_lock.
# units are codes and s.
# see thermal/control notes C5, PAT-3, and Grimaldi et al. 2023 for the design motivation.
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from mrm.control.api import BaseController, ControllerSpec, Observation
from mrm.control.baselines.pi_lock import NominalModel, helper_block_inputs, helper_broadcast_per_ring
from mrm.control.registry import assembly_register_controller

__all__ = ["DitherLockin", "MODES", "D_LOCK", "D_RECAPTURE",
           "D_FAULT", "INFLECTION_SLOPE", "INFLECTION_WIDTH"]

MODES = {"peak": 0, "inflection": 1}
D_LOCK, D_RECAPTURE, D_FAULT = 3, 4, 5          # same numbers as pi_lock's LOCK / RECAPTURE / FAULT
INFLECTION_SLOPE = 3.0 * math.sqrt(3.0)          # d eps_L/dx at x = 1/sqrt(3) - 1/x^3 = 5.196
INFLECTION_WIDTH = 2.0 * (1.0 / math.sqrt(3.0)) / (1.0 + 1.0 / 3.0)   # |L'|/L at the inflection = 0.866


# parameters and ring state

# refuse an unknown mode, phase timing without an averaged block, or a non-positive amplitude, step limit or gain.
def _validation_dither_params(
    p: _DitherParams,  # p = params (mixed units) - resolved dither-lock settings - type _DitherParams
    name: str,  # name = name (1) - controller name used in error messages - type str
) -> None:  # return = None - raises ValueError for an invalid setting - type None
    # only the peak and inflection modes are implemented.
    if p.mode not in MODES:
        raise ValueError(f"{name}: mode must be one of {sorted(MODES)}, got {p.mode!r}")
    # refuse phase_steps below 2 or blank_steps that leave no averaged block in a phase.
    if p.phase_steps < 2 or not 0 <= p.blank_steps < p.phase_steps:
        raise ValueError(f"{name}: need phase_steps >= 2 and 0 <= blank_steps < phase_steps")
    # amplitude, step limit and gain must be positive.
    if p.dither_codes <= 0 or p.max_step_codes <= 0 or p.gain <= 0:
        raise ValueError(f"{name}: dither_codes, max_step_codes and gain must be > 0")


# set dither timing, centre-update gain, recovery rules, and lock thresholds.
# amplitude, blanking, gain, step limits, and detection thresholds are controller hyperparameters.
# phase_steps and blank_steps count controller updates.
# latency_ticks sets the digital pipeline delay.
@dataclass
class _DitherParams:
    mode: str = "inflection"        # peak (1f -> 0) | inflection (2f -> 0, red side) - see the module comments
    dither_codes: float = 256.0     # a - ~13 pm of detuning at R ~ 7 (lightmatter_2026_eight_ring_transmitter inflection) - peak mode wants ~16
    phase_steps: int = 6            # steps per dither phase (4 phases per cycle)
    blank_steps: int = 3            # blocks discarded at the start of each phase (thermal settling)
    gain: float = 1.0               # loop gain per cycle at R = 1 (deadbeat - divided by the relief R, comments)
    max_step_codes: float = 128.0   # largest centre move per cycle
    stagger: bool = True            # ring n starts at phase n mod 4
    init_codes: object = None       # hand-off heater code(s) - None = tx.heater.applied
    fall_frac: float = 0.35         # fall-off - drop > fall_frac * DC within jump_steps steps
    recapture_level: float = 0.3    # RECAPTURE ends once the monitor peaked above level * DC (before the fall) ...
    recapture_drop: float = 0.02    # ... and fell back by this fraction (red of the peak again)
    guard_codes: float = 500.0      # RECAPTURE ignores captures below u_fall + guard_codes
    recapture_step_codes: float = 32.0
    recapture_span_codes: float = 8000.0   # RECAPTURE gives up this far above the guard (-> FAULT, back to u_fall)
    jump_steps: int = 3             # J - length of the fall-off history, steps
    eps_tol: float = 0.3            # |eps| below this for lock_cycles cycles -> 'locked'
    lock_cycles: int = 5
    latency_ticks: int = 0


# State of one ring (plain Python floats - same values and order as the compiled layout in dither_lockin_compiled).
class _DitherRing:
    __slots__ = ("st", "uc", "y", "acc", "yph", "y0", "s1", "s2", "eps", "w", "u_guard", "y_ref", "y_seen", "p2",
                 "p3", "hist", "phase", "kph", "nacc", "nph", "cycles", "lock_cnt", "n_fall", "hist_n")

    # start a ring in LOCK with zero levels, four empty phase means and an empty fall-off history of length J.
    def __init__(
        self: _DitherRing,  # self = ring (mixed units) - probe phase and lock state for one ring - type _DitherRing
        J: int,  # J = J (steps) - length of the fall-off history, jump_steps - type int
    ) -> None:  # return = None - stores the initial state on self - type None
        self.st = D_LOCK
        self.uc = self.y = self.acc = self.y0 = self.s1 = self.s2 = self.eps = self.w = self.u_guard = 0.0
        self.y_ref = self.y_seen = self.p2 = self.p3 = 0.0
        self.yph = [0.0, 0.0, 0.0, 0.0]
        # the fall-off history holds J block means, newest first.
        self.hist = [0.0] * J
        self.phase = self.kph = self.nacc = self.nph = self.cycles = self.lock_cnt = self.n_fall = self.hist_n = 0


# Heater offset (codes) of a dither phase - +A, 0, -A, 0.
def _helper_dither_offset(
    phase: int,  # phase = phase (1) - dither phase 0..3 - type int
    a: float,  # a = A (codes) - dither amplitude - type float
) -> float:  # return = offset (codes) - heater offset of this phase - type float
    # phase 0 applies +A.
    if phase == 0:
        return a
    # phase 2 applies -A.
    if phase == 2:
        return -a
    # phases 1 and 3 hold the centre.
    return 0.0


# per-ring algorithm (Python)

# advance one ring's dither state and return a clipped, rounded heater code.
# let y0..y3 be current phase means and p2/p3 the previous cycle's phase-two/three means.
# S1 = (y0-y1-y2+y3)/(2*A)
# S2 = (p2-2*p3+2*y0-2*y1+y2)/(2*A^2)
# DC = (y1+y3)/2
# for a quadratic line plus linear drift per phase, S1 cancels drift and curvature.
# S2 cancels drift.
# the paired centre phases also cancel the modelled settling residue in S2.
# the shorter three-sample formula leaves a slope-dependent bias that moved measured locks by tens of pm under self-heating.
# the first cycle primes history.
# after a centre move du, shift stored p2/p3 by S1*du so the move is not mistaken for curvature.
# stagger starts each ring at phase ring%4.
# with delta=u+G*P_abs(delta), ideal shared Lorentzian absorption/monitor shapes give
# y_u=L'/R and y_uu=L''/R^3, with R=1+G*abs(P_abs').
# peak mode uses damped Newton du=gain*S1/(-S2) for S2<0, otherwise a bounded slope-sign step.
# inflection mode uses eps=S2*DC/S1^2 and W=0.866*DC/abs(S1).
# du = -gain*eps*W/5.2
# 5.2 approximates 3*sqrt(3), the normalized-curvature slope at inflection.
# near that point, relief
# reduces correction by about R.
# gain is set for R=1.
# if S1>=0, increase heater to leave the blue flank.
# limit the centre move to max_step and the code range.
# the dither offset is applied afterward.
# a monitor drop exceeding fall_frac of the reference DC within jump_steps enters RECAPTURE.
# ramp up past the guard to reject foreign lines/orders.
# wait for a rise above rec_level of old DC, then a rec_drop decline.
# restart dither after that stable-side passage.
# at a range/span limit, enter FAULT and return to the fall code.
# invalid/inactive samples hold state.
def _helper_dither_ring_step(
    r: _DitherRing,  # r = ring (mixed units) - state of this ring, updated in place - type _DitherRing
    y_blk: float,  # y_blk = y (ADC codes) - monitor block mean of this step - type float
    ok: bool,  # ok = ok (1) - the block is valid and may update the state - type bool
    first: bool,  # first = first (1) - this is the hand-off step - type bool
    u0: float,  # u0 = u_0 (codes) - hand-off heater code, used only when first is True - type float
    ring: int,  # ring = n (1) - ring index, which sets the staggered start phase - type int
    cfg: tuple,  # cfg = settings (mixed units) - per-step settings in the order of DitherLockin._packing_ring_step_settings - type tuple of 16 values
) -> float:  # return = u (codes) - clipped, rounded heater command - type float
    # unpack the settings in the order of _packing_ring_step_settings.
    (mode, amplitude_codes, phase_steps, blank, gain, max_step, stagger, fall_frac, rec_level, guard, recap,
        eps_tol, rec_drop, lo, hi,
     span) = cfg
    # both forms start on the assigned line's stable branch, using init_codes or the applied heater register.
    if first:
        r.uc = u0
        r.st = D_LOCK
        # stagger starts each ring at phase ring%4.
        r.phase = ring % 4 if stagger else 0
        r.kph = 0
        r.nph = 0
    # invalid/inactive samples hold state.
    if ok:
        y = y_blk
        r.y = y
        J = len(r.hist)
        hmax = y
        hmin = y
        # hmax and hmin span the recent block means, or y with no history.
        if r.hist_n > 0:
            hmax = r.hist[0]
            hmin = r.hist[0]
            # scan the filled history entries.
            for j in range(1, r.hist_n):
                # keep the larger block mean.
                if r.hist[j] > hmax:
                    hmax = r.hist[j]
                # keep the smaller block mean.
                if r.hist[j] < hmin:
                    hmin = r.hist[j]
        # LOCK tests for a fall, otherwise accumulates the current phase.
        if r.st == D_LOCK:
            # the fall-off test refers to the stored DC level, or to hmax before one is stored.
            reference_level = r.y_ref if r.y_ref > 0.0 else hmax
            # a monitor drop exceeding fall_frac of the reference DC within jump_steps enters RECAPTURE.
            if r.hist_n >= 1 and (hmax - y) > fall_frac * reference_level:
                r.st = D_RECAPTURE
                r.n_fall += 1
                r.lock_cnt = 0
                # the guard lies guard_codes above the code at the fall.
                r.u_guard = r.uc + guard
                r.y_seen = 0.0
                r.y_ref = reference_level          # the recapture level refers to the pre-fall level (never 0 - see RECAPTURE)
            else:
                # integrate-and-dump of this phase (the first `blank` blocks are discarded)
                if r.kph >= blank:
                    r.acc += y
                    r.nacc += 1
                # every block, blanked or not, counts toward the phase length.
                r.kph += 1
                # the last block of a phase closes its mean.
                if r.kph == phase_steps:
                    # phase mean of the accumulated blocks, or this block when all were blanked.
                    r.yph[r.phase] = r.acc / r.nacc if r.nacc > 0 else y
                    # clear the accumulators and count the completed phase.
                    r.acc = 0.0
                    r.nacc = 0
                    r.kph = 0
                    r.nph += 1
                    # the first cycle primes history.
                    if r.phase == 3 and r.nph >= 4 and r.nph < 8:
                        r.p2 = r.yph[2]                  # prime the previous cycle
                        r.p3 = r.yph[3]
                    # later cycles estimate S1, DC and S2 and move the centre.
                    elif r.phase == 3 and r.nph >= 8:
                        # a complete cycle - S1, y0, S2 (module comments), then the centre move
                        r.cycles += 1
                        # S1 = (y0-y1-y2+y3)/(2*A) and DC = (y1+y3)/2.
                        r.s1 = (r.yph[0] - r.yph[1] - r.yph[2] + r.yph[3]) / (2.0 * amplitude_codes)
                        r.y0 = 0.5 * (r.yph[1] + r.yph[3])
                        # S2 = (p2-2*p3+2*y0-2*y1+y2)/(2*A^2).
                        r.s2 = (r.p2 - 2.0 * r.p3 + 2.0 * r.yph[0] - 2.0 * r.yph[1] + r.yph[2]) / (2.0 * amplitude_codes * amplitude_codes)
                        # keep this cycle's last two phase means and DC level for the next cycle and the fall-off test.
                        r.p2 = r.yph[2]
                        r.p3 = r.yph[3]
                        r.y_ref = r.y0
                        # inflection mode seeks stable-side S2=0.
                        if mode == 1:
                            # eps and W need a negative slope.
                            if r.s1 < 0.0:
                                # inflection mode uses eps=S2*DC/S1^2 and W=0.866*DC/abs(S1), du = -gain*eps*W/5.2.
                                r.eps = r.s2 * r.y0 / (r.s1 * r.s1)
                                r.w = INFLECTION_WIDTH * r.y0 / (-r.s1)
                                du = -gain * r.eps * r.w / INFLECTION_SLOPE
                            else:
                                # if S1>=0, increase heater to leave the blue flank.
                                r.eps = math.nan
                                du = max_step
                            # count consecutive cycles with abs(eps) below eps_tol for the locked telemetry.
                            if abs(r.eps) < eps_tol:
                                r.lock_cnt += 1
                            else:
                                # a cycle outside eps_tol restarts the count.
                                r.lock_cnt = 0
                        else:
                            # peak mode uses damped Newton du=gain*S1/(-S2) for S2<0, otherwise a bounded slope-sign step.
                            if r.s2 < 0.0:
                                # damped Newton step toward S1 = 0 on a negative curvature.
                                du = gain * r.s1 / (-r.s2)
                            # a positive slope steps up by max_step.
                            elif r.s1 > 0.0:
                                du = max_step
                            # a negative slope steps down by max_step.
                            elif r.s1 < 0.0:
                                du = -max_step
                            else:
                                # a zero slope without negative curvature holds the centre.
                                du = 0.0
                            # peak-mode eps = S1*A/DC, NaN without a positive DC level.
                            r.eps = r.s1 * amplitude_codes / r.y0 if r.y0 > 0.0 else math.nan
                            # count consecutive cycles with abs(eps) below eps_tol for the locked telemetry.
                            if abs(r.eps) < eps_tol:
                                r.lock_cnt += 1
                            else:
                                # a cycle outside eps_tol restarts the count.
                                r.lock_cnt = 0
                        # limit the centre move to max_step from above.
                        if du > max_step:
                            du = max_step
                        # limit the centre move to -max_step from below.
                        if du < -max_step:
                            du = -max_step
                        # move the centre by du.
                        next_centre = r.uc + du
                        # clip the moved centre to the code range.
                        next_centre = lo if next_centre < lo else (hi if next_centre > hi else next_centre)
                        # the centre move shifts every later sample by S1 du - shift the stored previous cycle too, so the cross-cycle S2 does not read the move as curvature
                        r.p2 += r.s1 * (next_centre - r.uc)
                        r.p3 += r.s1 * (next_centre - r.uc)
                        r.uc = next_centre
                    # advance to the next of the four phases.
                    r.phase = (r.phase + 1) % 4
        # RECAPTURE ramps up past the guard to reject foreign lines/orders.
        elif r.st == D_RECAPTURE:
            # as pi_lock - past the guard, ramp until the monitor peaked (capture jump or smooth passage) and fell back
            if r.uc >= r.u_guard and y > r.y_seen:
                r.y_seen = y
            # wait for a rise above rec_level of old DC, then a rec_drop decline.
            if r.y_seen > rec_level * r.y_ref and y < (1.0 - rec_drop) * r.y_seen:
                # restart dither after that stable-side passage.
                r.st = D_LOCK
                r.kph = 0
                r.nph = 0
                r.acc = 0.0
                r.nacc = 0
                r.y_ref = 0.0
            # at a range/span limit, enter FAULT and return to the fall code.
            elif r.uc >= hi or r.uc >= r.u_guard + span:
                r.st = D_FAULT                    # give up - back to the code at the fall (see pi_lock)
                r.uc = r.u_guard - guard
            else:
                # otherwise ramp up by recapture_step_codes, at most to the highest code.
                r.uc = r.uc + recap if r.uc + recap < hi else hi
        # shift the history by one, newest first.
        for j in range(J - 1, 0, -1):
            # entry j keeps the block mean that entry j - 1 held one step ago.
            r.hist[j] = r.hist[j - 1]
        r.hist[0] = y
        # count filled entries up to J.
        if r.hist_n < J:
            r.hist_n += 1
    # the dither offset is applied afterward, in LOCK only.
    dither_offset = _helper_dither_offset(r.phase, amplitude_codes) if r.st == D_LOCK else 0.0
    # the command is the centre code plus the dither offset.
    command_code = r.uc + dither_offset
    # clip the command to the code range and round it.
    command_code = lo if command_code < lo else (hi if command_code > hi else command_code)
    return float(np.rint(command_code))


# Python controller

# run a Python heater-dither lock, seeking a peak or stable-side inflection.
# telemetry has shape (B, N).
# integrator is centre heater code.
# s1/s2 report slope and curvature in codes/code and codes/code^2.
# eps is normalized error.
# dc_codes and fall_count track signal/recovery.
# detuning_est_pm remains NaN because dither alone does not establish absolute detuning.
@assembly_register_controller("dither_lockin")
class DitherLockin(BaseController):
    name = "dither_lockin"
    Params = _DitherParams

    # resolve and check the settings and expose the declared pipeline latency before reset.
    def __init__(
        self: DitherLockin,  # self = controller (mixed units) - heater probes and demodulated monitor readings used for lock - type DitherLockin
        params: Mapping[str, Any] | _DitherParams | None = None,  # params = params (mixed units) - setting values or a Params instance, or None for defaults - type mapping, _DitherParams or None
        **overrides: Any,  # overrides = overrides (mixed units) - individual Params fields that replace those in params - type dict of keyword values
    ) -> None:  # return = None - stores the checked settings and latency_ticks on self - type None
        super().__init__(params, **overrides)
        _validation_dither_params(self.params, self.name)
        self.latency_ticks = int(self.params.latency_ticks)

    # the per-step settings tuple of `_helper_dither_ring_step` (same order as its unpacking).
    def _packing_ring_step_settings(
        self: DitherLockin,  # self = controller (mixed units) - heater probes and demodulated monitor readings used for lock - type DitherLockin
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> tuple:  # return = settings (mixed units) - mode, amplitude, timing, gain, limits, recovery thresholds and code range in unpacking order - type tuple of 16 values
        # the nominal model and the heater code range come from the spec.
        p = self.params
        self.nominal = NominalModel.assembly_from_spec(spec)
        self.code_lo, self.code_hi = float(spec.heater_dac.code_min), float(spec.heater_dac.code_max)
        return (
            MODES[p.mode],
            float(p.dither_codes),
            int(p.phase_steps),
            int(p.blank_steps),
            float(p.gain),
            float(p.max_step_codes),
            bool(p.stagger),
            float(p.fall_frac),
            float(p.recapture_level),
            float(p.guard_codes),
            float(p.recapture_step_codes),
            float(p.eps_tol),
            float(p.recapture_drop),
            self.code_lo,
            self.code_hi,
            float(p.recapture_span_codes),
        )

    # pack the ring-step settings, round the hand-off codes and build one ring state per world and ring.
    def reset(
        self: DitherLockin,  # self = controller (mixed units) - heater probes and demodulated monitor readings used for lock - type DitherLockin
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - stores the settings and per-ring state on self - type None
        super().reset(spec)
        shape = (spec.n_batch, spec.n_rings)
        self.cfg = self._packing_ring_step_settings(spec)
        init = helper_broadcast_per_ring(self.params.init_codes, shape, "init_codes")
        # without init_codes the first step reads the applied heater codes.
        self.init_codes = None if init is None else np.rint(init)      # whole codes, as the compiled port
        self.rings = [[_DitherRing(int(self.params.jump_steps)) for _ in range(shape[1])] for _ in range(shape[0])]
        # the first step starts every ring from its hand-off code.
        self.first = True
        self.y = np.zeros(shape)

    # advance every ring's dither state by one block and return its heater command.
    # axes - B = worlds, N = rings.
    def step(
        self: DitherLockin,  # self = controller (mixed units) - heater probes and demodulated monitor readings used for lock - type DitherLockin
        obs: Observation,  # obs = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    ) -> dict[str, np.ndarray]:  # return = commands (codes) - heater command for every world and ring under tx.heater - type dict[str, np.ndarray] holding an int64 ndarray, shape (B, N)
        spec = self._validation_reset_spec()
        y, ok = helper_block_inputs(obs, self.y)
        self.y = y
        u0 = None
        # on the first step each ring starts from the applied heater code or the configured init_codes.
        if self.first:
            # use the applied heater readback when published, otherwise the channel's initial code.
            applied = (np.asarray(obs.sensors["tx.heater.applied"], dtype=float) if "tx.heater.applied" in obs.sensors
                       else np.full((spec.n_batch, spec.n_rings), float(spec.channels["tx.heater"].init)))
            # configured init_codes take precedence over the applied codes.
            u0 = applied if self.init_codes is None else self.init_codes
        out = np.zeros((spec.n_batch, spec.n_rings), dtype=np.int64)
        # each world's rings carry their own state.
        for b in range(spec.n_batch):
            # visit every ring of this world.
            for n in range(spec.n_rings):
                # after the first step the hand-off code is unused and passed as zero.
                out[b, n] = int(_helper_dither_ring_step(self.rings[b][n], float(y[b, n]), bool(ok[b, n]), self.first,
                                                  0.0 if u0 is None else float(u0[b, n]), n, self.cfg))
        self.first = False
        return {"tx.heater": out}

    # (B, N) float array of one per-ring state attribute (uc, s1, s2, eps, st, ...).
    # axes - B = worlds, N = rings.
    def helper_ring_values(
        self: DitherLockin,  # self = controller (mixed units) - heater probes and demodulated monitor readings used for lock - type DitherLockin
        attr: str,  # attr = name (1) - per-ring state attribute such as uc, s1, s2, eps or st - type str
    ) -> np.ndarray:  # return = values (attribute units) - the attribute of every world and ring as floats - type float64 ndarray, shape (B, N)
        return np.array([[float(getattr(r, attr)) for r in row] for row in self.rings])

    # report the dither telemetry from the Python ring states.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: DitherLockin,  # self = controller (mixed units) - heater probes and demodulated monitor readings used for lock - type DitherLockin
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - dither arrays keyed by name - type dict[str, np.ndarray], each shape (B, N)
        # the shared helper forms the same telemetry for the Python and compiled forms.
        return _helper_dither_telemetry(self.params, self.code_lo, self.code_hi, self.helper_ring_values("st"),
                                 self.helper_ring_values("uc"), self.helper_ring_values("s1"), self.helper_ring_values("s2"),
                                 self.helper_ring_values("eps"), self.helper_ring_values("y0"), self.helper_ring_values("lock_cnt"),
                                 self.helper_ring_values("n_fall"))


# telemetry of both DitherLockin forms from the (B, N) state arrays.
# axes - B = worlds, N = rings.
def _helper_dither_telemetry(
    p: _DitherParams,  # p = params (mixed units) - resolved settings, of which lock_cycles is used - type _DitherParams
    lo: float,  # lo = u_min (codes) - lowest heater code - type float
    hi: float,  # hi = u_max (codes) - highest heater code - type float
    st: np.ndarray,  # st = state (1) - ring state, D_LOCK, D_RECAPTURE or D_FAULT - type float64 ndarray, shape (B, N)
    uc: np.ndarray,  # uc = u_c (codes) - centre heater code - type float64 ndarray, shape (B, N)
    s1: np.ndarray,  # s1 = S1 (ADC codes per heater code) - slope estimate - type float64 ndarray, shape (B, N)
    s2: np.ndarray,  # s2 = S2 (ADC codes per heater code^2) - curvature estimate - type float64 ndarray, shape (B, N)
    eps: np.ndarray,  # eps = eps (1) - normalized error - type float64 ndarray, shape (B, N)
    y0: np.ndarray,  # y0 = DC (ADC codes) - DC monitor level - type float64 ndarray, shape (B, N)
    lock_cnt: np.ndarray,  # lock_cnt = lock_count (cycles) - consecutive cycles with abs(eps) below eps_tol - type float64 ndarray, shape (B, N)
    n_fall: np.ndarray,  # n_fall = falls (1) - fall-offs seen - type float64 ndarray, shape (B, N)
) -> dict:  # return = telemetry (mixed units) - dither arrays keyed by name - type dict of float or bool ndarrays, each shape (B, N)
    # locked means LOCK for lock_cycles cycles within eps_tol, saturation means LOCK at a code limit, and detuning_est_pm is NaN.
    in_lock_state = st == D_LOCK
    return {"state": st, "locked": in_lock_state & (lock_cnt >= p.lock_cycles), "detuning_est_pm": np.full(st.shape,
        np.nan),
            "integrator": uc, "integrator_saturated": in_lock_state & ((uc <= lo) | (uc >= hi)), "s1": s1, "s2": s2,
            "eps": eps, "dc_codes": y0, "fall_count": n_fall}
