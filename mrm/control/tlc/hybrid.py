"""``tlc_wdm`` (second arm, archive/tlc/ca25c5e/docs/TLC_PORT_SPEC_AND_PLAN.md 6 Q1): mrm's WDM supervisor acquires, the TLC tracks.

The TLC's own ACQUIRE (B5) takes the first fringe it finds; on the LIGHTMATTER_2026 grid, where every cold ring sits next to a
foreign line, that is usually the wrong line (docs/tlc/results.md, R9). The WDM supervisor maps the bank, assigns
lines and acquires ring by ring. This controller runs it until a world reaches its TRACK phase (every ring locked)
and then hands that world to the TLC, warm-started at the heater codes the supervisor left. The TLC needs no line
identification afterwards: its loop is self-referenced to the line the ring sits on.

The TLC runs in the shadow from the first step (its adapter keeps the sample buffers and block timing); at a world's
hand-off its core is replaced by a fresh one, warm-started there, so nothing the shadow computed matters. With arm2 options the hand-off
counts as entering TRACK (the DC scale is re-learnt before it is held stiff). The supervisor's ``tx.assignment``
(cyclic remap) is held after the hand-off.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mrm.control.api import BaseController, ControllerSpec, Observation
from mrm.control.baselines.wdm_supervisor import PH_TRACK, WdmSupervisor
from mrm.control.tlc.controller import ARM2_CP_OVERRIDES, ARM2_OPTIONS, CORES, TlcController


# the tracking TLC's default params - tlc_arm2's settings, each mapping a fresh copy.
def assembly_tlc_arm2_params(
) -> dict:  # return = tlc (mixed units) - TlcController params with the faithful core and the second-arm overrides - type dict
    # copies keep the module defaults unchanged when one controller edits its params.
    return {"core": "faithful", "cp_overrides": dict(ARM2_CP_OVERRIDES), "arm2": dict(ARM2_OPTIONS)}


class TlcWdmController(BaseController):
    """WDM supervisor acquisition, TLC tracking. ``tlc`` / ``wdm``: the two controllers' params."""
    name = "tlc_wdm"

    @dataclass
    class Params:
        tlc: dict = field(default_factory=assembly_tlc_arm2_params)       # tlc_arm2's settings
        wdm: dict = field(default_factory=dict)

    # build and reset the supervisor and the shadow TLC, with no world handed off yet.
    # axes - B = worlds.
    def reset(
        self: TlcWdmController,  # self = controller (mixed units) - WDM supervisor acquisition with TLC tracking - type TlcWdmController
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, converter ranges and sampling schedule - type ControllerSpec
    ) -> None:  # return = None - stores both controllers, the hand-off flags and times, and the held outputs on self - type None
        super().reset(spec)
        tlc_params = dict(self.params.tlc)
        # the hand-off warm-starts the TLC, so a cold start has no meaning here.
        if tlc_params.get("start_mode", "warm") != "warm":
            raise ValueError("tlc_wdm: the TLC is always warm-started at the hand-off")
        self.wdm = WdmSupervisor(self.params.wdm)
        self.tlc = TlcController(tlc_params)
        self.wdm.reset(spec)
        self.tlc.reset(spec)
        # the combined controller waits as long as the slower of the two.
        self.latency_ticks = max(self.wdm.latency_ticks, self.tlc.latency_ticks)
        self.handed = self.assembly_zeros("B", dtype=bool)
        self.handoff_s = self.assembly_full("B", fill_value=np.nan)
        self.held: dict[str, np.ndarray] = {}

    # run the shadow TLC, let the supervisor drive worlds not yet handed off, and hand off worlds that reach TRACK.
    # axes - B = worlds, N = rings.
    def step(
        self: TlcWdmController,  # self = controller (mixed units) - WDM supervisor acquisition with TLC tracking - type TlcWdmController
        obs: Observation,  # obs = sample (mixed units) - released sensor readings, new-sample flags and active rings at this controller edge - type Observation
    ) -> dict[str, np.ndarray]:  # return = commands (codes) - heater codes of shape (B, N) under tx.heater and the supervisor's held outputs - type dict[str, np.ndarray]
        tlc_out = self.tlc.step(obs)                   # the shadow TLC keeps its buffers and timing
        # while any world is still acquiring, the supervisor runs and drives those worlds.
        if not self.handed.all():
            wdm_out = self.wdm.step(obs)
            self.held = {k: np.array(v) for k, v in wdm_out.items() if k != "tx.heater"}
            # a world is ready when the supervisor tracks it and it has not been handed off.
            ready =(self.wdm.phase == PH_TRACK) & ~self.handed
            # newly tracking worlds get fresh cores, and this edge emits the sample their new plans hold for it.
            if ready.any():
                self._helper_hand_off(np.where(ready)[0], obs)
                # the TLC already advanced its edge, so this edge's sample is plan slot (edge - 1) mod n_out.
                tlc_out = {"tx.heater": self.tlc.heater_law.physics_code_from_power_fraction(
                    self.tlc.plan[:, :, (self.tlc.edge - 1) % self.tlc.n_out])}
            # handed-off worlds follow the TLC, the rest the supervisor.
            heater = np.where(self.handed[:, None], tlc_out["tx.heater"], wdm_out["tx.heater"])
        else:
            # once every world is handed off the TLC drives them all.
            heater = tlc_out["tx.heater"]
        return {"tx.heater": heater, **self.held}

    # give each world a fresh TLC core warm-started at its applied heater codes and take its first block's plan.
    # axes - N = rings.
    def _helper_hand_off(
        self: TlcWdmController,  # self = controller (mixed units) - WDM supervisor acquisition with TLC tracking - type TlcWdmController
        worlds: np.ndarray,  # worlds = b (1) - indices of the worlds to hand off - type int64 ndarray, length at most B
        obs: Observation,  # obs = sample (mixed units) - sensor readings with the applied heater codes at this edge - type Observation
    ) -> None:  # return = None - replaces the cores and plans of the worlds and records their hand-off times - type None
        u0 = self.tlc.heater_law.physics_power_fraction_from_code(np.asarray(obs["tx.heater.applied"]))
        tlc, spec = self.tlc, self._validation_reset_spec()
        for b in worlds:
            # a fresh core: the shadow core's estimates (its DC scale above all) come from the acquisition sweeps
            core = CORES[tlc.params.core](spec, ts=tlc.core_ts, n_out=tlc.n_out, params=tlc.params)
            tlc.cores[b] = core
            core.assembly_warm_start_state(u0[b])
            # only the second-arm core tracks TRACK entry times.
            if hasattr(core.ctl, "_track_since"):
                core.ctl._track_since[:] = core.ctl.t        # arm2: re-learn the DC scale before holding it
            # the core plans (n_out, N), stored as (N, n_out) in the adapter's plan.
            self.tlc.plan[b] = np.asarray(core.helper_first_heater_plan(obs.helper_time_s), dtype=np.float64).T
            self.handed[b] = True
            self.handoff_s[b] = obs.helper_time_s

    # the TLC's telemetry with each world's hand-off flag on every ring.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: TlcWdmController,  # self = controller (mixed units) - WDM supervisor acquisition with TLC tracking - type TlcWdmController
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - TLC telemetry keyed by name plus handed_off - type dict[str, np.ndarray], each shape (B, N)
        tel = dict(self.tlc.telemetry())
        # the per-world flag is broadcast over the rings like every other field.
        tel["handed_off"] = np.broadcast_to(self.handed[:, None], tel["state"].shape).copy()
        return tel
