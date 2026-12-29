# assign laser lines to rings and acquire them sequentially within the heater-supply budget.
# a ring can lock to a foreign line and steal light from downstream rings.
# in the reference lightmatter_2026_eight_ring_transmitter cold start, seven of eight rings self-heated onto line n+3 with heaters off.
# a first-peak sweep could therefore lock the wrong map.
# the 8-line, 400 GHz grid has a distinctive empty gap over an FSR, allowing measured resonance patterns to identify crossings.
# WAIT lets laser turn-on settle.
# MAP measures crossings in bus order when cold remapping needs a bank map.
# ASSIGN chooses fixed, cyclic, or arbitrary line assignments.
# ACQUIRE takes one ring at a time.
# TRACK holds locks, rearms assigned failures, and can rotate a cyclic map toward lower heater power.
# per-ring sweeps and locks use RampFSM.
# phase helpers below explain each transition.
# wdm_line_labels stores and labels measured maps, and wdm_line_plan selects target lines and resonances.
# locked means the ring's monitor loop is closed.
# line_confident additionally requires confident map labels, sufficient peak height, and agreement between the acquired crossing and its measured map.
# a monitor lock alone does not establish which line it captured.
# sampled-world studies in archive/docs/handoff/controllers_b.md section 6 found foreign-line captures that were deliberately left unverified.
# monitor/temperature codes, applied commands, measured maps or factory tables, and granted nominal heater/supply/FSR knowledge.
# never read Truth or sampled parameters.
# sources — PAT-1 US20240405908A1, PAT-3, Hattink et al. 2024, Choi/Stojanovic 2025, and archive/docs/handoff/integrator.md section 4 on the cold-ring hazard.
# heaters can only add heat, motivating lower-power map rotations with a wrap-around ring using another longitudinal order.
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from mrm.control.api import BaseController, ControllerSpec, Observation
from mrm.control.baselines.ramp_acquire import (ST_FAIL, ST_HOLD, ST_LOCK, RampFSM,
                                                helper_monitor_mean_with_clip_flag, validation_simultaneous_schedule)
from mrm.control.baselines.wdm_line_labels import WdmMapLabelling
from mrm.control.baselines.wdm_line_plan import WdmLinePlanning
from mrm.control.baselines.wdm_parameters import WdmParams
from mrm.control.calibration import (FactoryCalTable, helper_code_from_drive, physics_heater_current_a, physics_heater_power_w,
                                     helper_law_exponents)
from mrm.control.registry import assembly_register_controller

__all__ = ["WdmParams", "WdmSupervisor", "PH_WAIT", "PH_MAP", "PH_ASSIGN", "PH_ACQUIRE", "PH_TRACK", "PHASE_NAMES"]

PH_WAIT, PH_MAP, PH_ASSIGN, PH_ACQUIRE, PH_TRACK = 0, 1, 2, 3, 4
PHASE_NAMES = ("wait", "map", "assign", "acquire", "track")


# write heater commands and controller-owned line assignments for a WDM bank.
# supply factory_table at construction or load_factory_cal before reset for warm start without bank MAP.
# telemetry has shape (B, N), including state/phase, target/assigned lines, map quality, wrong-line and supply flags, startup captures, barrel shift, and nominal power estimates.
# line_confident requires locked, map_ok, no failed height check, and no map-position uncertainty.
# locked alone does not vouch for line identity.
# p_est_mw is NaN without heater-model knowledge.
@assembly_register_controller("wdm_supervisor")
class WdmSupervisor(BaseController, WdmLinePlanning, WdmMapLabelling):
    name = "wdm_supervisor"
    Params = WdmParams

    # resolve the settings and keep an optional factory table for a warm start.
    def __init__(
        self: WdmSupervisor,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmSupervisor
        params: Mapping[str, Any] | WdmParams | None = None,  # params = params (mixed units) - setting values or a Params instance, or None for defaults - type mapping, WdmParams or None
        *,
        factory_table: FactoryCalTable | None = None,  # factory_table = table (mixed units) - factory crossings and line labels for a warm start, or None for a cold start - type FactoryCalTable or None
        **overrides: Any,  # overrides = overrides (mixed units) - individual Params fields that replace those in params - type dict of keyword values
    ) -> None:  # return = None - stores the settings and factory table on self - type None
        super().__init__(params, **overrides)
        self.table = factory_table

    # build the supervisor from the controller.params mapping, without a factory table.
    @classmethod
    def from_params(
        cls: type[WdmSupervisor],  # cls = factory (1) - class constructed by this factory - type type[WdmSupervisor]
        params: Mapping[str, Any] | None,  # params = params (mixed units) - controller.params setting values, or None for defaults - type mapping or None
    ) -> "WdmSupervisor":  # return = controller (mixed units) - cold-start supervisor built from params - type WdmSupervisor
        # a missing mapping becomes an empty one, which keeps every default.
        return cls(dict(params or {}))

    # Warm start - use this factory table at the next reset (None = cold start).
    def load_factory_cal(
        self: WdmSupervisor,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmSupervisor
        table: FactoryCalTable | None,  # table = table (mixed units) - factory crossings and line labels, or None for a cold start - type FactoryCalTable or None
    ) -> None:  # return = None - use this factory table at the next reset (None = cold start) - type None
        self.table = table

    # reset
    # build the ramp acquisition, the declared map and every per-world and per-ring bookkeeping array, with all rings held.
    def reset(
        self: WdmSupervisor,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmSupervisor
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - stores the acquisition, map, assignment and diagnostic state on self - type None
        super().reset(spec)
        validation_simultaneous_schedule(spec, self.name)
        params = self.params
        # ASSIGN chooses fixed, cyclic, or arbitrary line assignments.
        if params.policy not in ("fixed", "cyclic", "any"):
            raise ValueError(f"WdmSupervisor: policy {params.policy!r} must be fixed, cyclic or any")
        # per-ring sweeps and locks use RampFSM, which also supplies the nominal design.
        self.fsm = acquisition = RampFSM(spec, params)
        self.d = acquisition.design
        B, N, L = spec.n_batch, spec.n_rings, spec.n_lines
        self.B, self.N, self.L = B, N, L
        self.bound_assignment = "tx.assignment" in spec.helper_actuator_channels
        # no remapping is allowed without tx.assignment ownership.
        self.policy = params.policy if self.bound_assignment else "fixed"
        # the declared map is spec.ring_to_line, or ring n on line n, folded into the L lines.
        ring_to_line = spec.ring_to_line if spec.ring_to_line is not None else tuple(range(N))
        self.declared = np.array([int(x) % L for x in ring_to_line], dtype=np.int64)
        self.order = [int(x) for x in spec.bus_order]
        # map step - map_dw when set, otherwise the nominal drive FWHM / 2.5, or 0.006 without one.
        self.dw_map = float(params.map_dw) if params.map_dw is not None else (self.d.physics_fwhm_w / 2.5 if self.d.physics_fwhm_w else 0.006)
        # the acquisition's up-search passes several resonances (COUNT search) at the map's step - the peak itself is measured on the slower DOWN scan (dw_down)
        self.dw_acq = max(acquisition.dw_up0, self.dw_map) if params.dw_up is None else acquisition.dw_up0
        # WAIT lets laser turn-on settle - the start delay in plant ticks.
        self.delay_ticks = int(round(params.start_delay_s / spec.tick_s))
        self.t0: int | None = None                    # tick of the first step after reset (start delay origin)
        self._synced = False                          # codes taken from tx.heater.applied at the first step
        self.fits: list = [None] * B                  # bank pattern fit of each world (cyclic / any cold start)
        self.fresh_fits: list = [[] for _ in range(B)]   # (fsr, exponent, curvature) of confident fresh-map fits
        self.exponents = helper_law_exponents(self.d, acquisition.q)   # drive-law exponents tried by the pattern fits
        self.w_min_target = float(params.w_min_target)
        # every world starts in WAIT at the first ring of the bus order.
        self.phase = np.full(B, PH_WAIT, np.int64)
        self.cursor = np.zeros(B, np.int64)          # index into the bus order (MAP and ACQUIRE)
        self.busy = np.zeros(B, bool)                 # the cursor ring has been started
        # each ring's measured map - drives, floor drives, heights above the floor and line labels - starts empty.
        self.events = [[np.zeros(0) for _ in range(N)] for _ in range(B)]
        self.ev_floor_w = [[np.zeros(0) for _ in range(N)] for _ in range(B)]
        self.ev_height = [[np.zeros(0) for _ in range(N)] for _ in range(B)]
        self.labels = [[np.zeros(0, np.int64) for _ in range(N)] for _ in range(B)]
        self.map_ok = np.full((B, N), False, bool)
        self.map_events = np.full((B, N), 0, np.int64)
        # no target yet, and every ring assigned its declared line.
        self.target_line = np.full((B, N), -1, np.int64)
        self.target_ev = np.full((B, N), -1, np.int64)
        self.assigned = np.repeat(self.declared[None, :], B, axis=0).astype(np.int64)
        self.shift = np.zeros(B, np.int64)
        # wrong-line, supply, start-capture and retry flags start cleared.
        self.wrong = np.full((B, N), False, bool)
        self.supply_limited = np.full((B, N), False, bool)
        self.captured = np.full((B, N), False, bool)
        self.retried = np.full((B, N), False, bool)
        # lock drives, excess-demand counts and drift estimates start empty.
        self.w_lock0 = np.full((B, N), np.nan)
        self.excess = np.zeros(B, np.int64)
        self.drift = np.zeros(B)                      # drive drift since the map, from the rings acquired so far
        self.drifts = [[] for _ in range(B)]
        self.drift_ring = np.full((B, N), np.nan)                   # per-ring drift measured at an online barrel shift
        self.retarget = np.zeros(B, bool)             # ACQUIRE after an online barrel shift (rings move one by one)
        self.drift_used = np.full((B, N), 0.0)                      # drift applied to each ring's last acquisition window
        self.moved = np.full((B, N), False, bool)                   # the supervisor has moved the ring since the reset
        self.fresh = np.full((B, N), False, bool)                   # the ring's map was taken right before its acquisition
        self.mapping = np.full((B, N), False, bool)
        self.map_capped = np.full((B, N), False, bool)              # the fresh map was cut short by the supply budget
        self.drift_meas = np.full((B, N), np.nan)                   # comb drift measured at the lock (_validation_fresh_lock)
        self.acq_uncertain = np.full((B, N), False,
            bool)           # the lock does not sit where the map says (not vouched)
        self.y = np.full((B, N), np.nan)
        self.t_die_c = np.full(B, np.nan)
        # every ring holds its applied code until the supervisor moves it
        acquisition.state[:] = ST_HOLD

    # helpers
    # nominal heater power (W) at `codes` - None without the heater law.
    def _physics_heater_power_w(
        self: WdmSupervisor,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmSupervisor
        codes: np.ndarray,  # codes = u (codes) - heater codes of one world (N,) or of every world (B, N) - type int64 ndarray
    ) -> np.ndarray | None:  # return = P (W) - nominal heater power of each code, or None without the heater law - type float64 ndarray of the codes' shape, or None
        # the power law needs the nominal heater law and its full-scale power.
        if self.d.heater_law is None or self.d.physics_p_drive_fs_w is None:
            return None
        # the calibration helper evaluates the nominal heater law at each code.
        return physics_heater_power_w(codes, self.d)

    # nominal heater current (A) at `codes` - None without the heater law and the cold resistance.
    def _physics_heater_current_a(
        self: WdmSupervisor,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmSupervisor
        codes: np.ndarray,  # codes = u (codes) - heater codes of one world (N,) or of every world (B, N) - type int64 ndarray
    ) -> np.ndarray | None:  # return = I (A) - nominal heater current of each code, or None without the heater law and cold resistance - type float64 ndarray of the codes' shape, or None
        # the current needs the nominal heater law and the cold resistance.
        if self.d.heater_law is None or not self.d.r_cold_ohm:
            return None
        # the calibration helper evaluates the nominal heater current at each code.
        return physics_heater_current_a(codes, self.d)

    # nominal supply estimate of one element's heater codes against the margin x limit (True if unknown).
    # axes - N = rings.
    def _validation_supply_budget(
        self: WdmSupervisor,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmSupervisor
        codes_b: np.ndarray,  # codes_b = u_b (codes) - heater codes of one world - type int64 ndarray, shape (N,)
    ) -> bool:  # return = within (1) - the summed power and current stay within supply_margin x the supply limits, True for an unknown quantity - type bool
        power_w, current_a = self._physics_heater_power_w(codes_b), self._physics_heater_current_a(codes_b)
        ok = True
        # summed nominal power against supply_margin x the power limit, when both are known.
        if power_w is not None and self.d.supply_power_max_w is not None:
            # every ring of the element draws from the same supply.
            ok &= float(np.sum(power_w)) <= self.params.supply_margin * self.d.supply_power_max_w
        # summed nominal current against supply_margin x the current limit, when both are known.
        if current_a is not None and self.d.supply_current_max_a is not None:
            # every ring of the element draws from the same supply.
            ok &= float(np.sum(current_a)) <= self.params.supply_margin * self.d.supply_current_max_a
        return bool(ok)

    # largest drive of ring n (<= w_max) that keeps the element's nominal supply estimate within the budget
    # with every other ring at its present code (w_max when the supply is unknown).
    def _helper_supply_drive_cap(
        self: WdmSupervisor,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmSupervisor
        b: int,  # b = b (1) - world index - type int
        n: int,  # n = n (1) - ring index - type int
        w_max: float,  # w_max = w_max (normalized drive) - highest drive considered - type float
    ) -> float:  # return = w_cap (normalized drive) - largest tested drive within the budget, 0.0 when none fits - type float
        acquisition = self.fsm
        codes = acquisition.code[b].copy()
        # test 41 evenly spaced drives from 0 to w_max with the other rings at their present codes.
        ws = np.linspace(0.0, w_max, 41)
        ok_w = 0.0
        # drives are tested in increasing order.
        for w in ws:
            codes[n] = int(helper_code_from_drive(w, acquisition.code_max, acquisition.q))
            # the first drive over the budget ends the search, so ok_w keeps the last one inside it.
            if not self._validation_supply_budget(codes):
                break
            ok_w = float(w)
        return ok_w

    # start the acquisition of ring n of element b in a window around its target resonance k.
    # extend the window half a local spacing on either side of the resonance drive, then add drift.
    # a fresh cold-start map uses zero drift.
    # an online barrel shift uses that ring's drift.
    # otherwise use median drift from the rings acquired so far.
    # with a factory table (warm start) the window reaches 0.75 of the spacing below and 0.35 above, since the rings acquired before this one heat it through the crosstalk (resonances come at lower drive).
    # from_zero drops to code zero, then searches upward.
    # under bistability, that approach matches the map's sweep from the blue side.
    # otherwise start half a spacing below the window.
    def _helper_start_ring_search(
        self: WdmSupervisor,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmSupervisor
        b: int,  # b = b (1) - world index - type int
        n: int,  # n = n (1) - ring index - type int
        from_zero: bool = False,  # from_zero = from_zero (1) - drop to code zero and search upward - type bool
    ) -> bool:  # return = started (1) - the ring has a target resonance and its search started - type bool
        acquisition = self.fsm
        k = int(self.target_ev[b, n])
        w, _, _, _ = self._helper_ring_events(b, n)
        # without a recorded target resonance no window can be placed.
        if k < 0 or k >= w.size:
            return False
        # local spacing below and above the target, the median spacing at an end, or 0.05 with one resonance.
        sp = np.diff(w)
        # the median spacing, or 0.05 with one resonance.
        med = float(np.median(sp)) if sp.size else 0.05
        # spacing to the resonance below, or the median at the lowest one.
        below = float(w[k] - w[k - 1]) if k >= 1 else med
        # spacing to the resonance above, or the median at the highest one.
        above = float(w[k + 1] - w[k]) if k + 1 < w.size else med
        dr = self.drift_ring[b, n]
        # a fresh cold-start map uses zero drift.
        if self.fresh[b, n] and not self.retarget[b]:
            used = 0.0
        else:
            # an online barrel shift uses that ring's drift, otherwise the median drift of the rings acquired so far.
            used = dr if np.isfinite(dr) else float(self.drift[b])
        self.drift_used[b, n] = used
        # window centre c = target drive plus drift.
        c = float(w[k] + used)
        # with a factory table (warm start) the window reaches 0.75 of the spacing below and 0.35 above, otherwise window_frac on each side.
        lo_frac, hi_frac = (0.75, 0.35) if (self.table is not None and not self.retarget[b]) else\
            (self.params.window_frac, self.params.window_frac)
        lo = max(c - lo_frac * below, 0.0)
        hi = c + hi_frac * above
        # select only ring n of world b.
        mask = np.zeros((self.B, self.N), bool)
        mask[b, n] = True
        # otherwise start half a spacing below the window.
        cur = float(acquisition.w[b, n])
        start = max(lo - 0.5 * below, 0.0)
        # from_zero drops to code zero, then searches upward.
        if from_zero:
            acquisition.helper_start_search(mask, w_from=0.0, w_lo=lo, w_hi=hi)
        else:
            # a present drive already between that start and the window is kept as the start.
            acquisition.helper_start_search(mask, w_from=cur if start <= cur < lo else start, w_lo=lo, w_hi=hi)
        # the supervisor has moved the ring, and its new lock is not yet judged.
        self.moved[b, n] = True
        self.acq_uncertain[b, n] = False
        return True

    # check a fresh lock of ring n against its map (cold start) or table (warm start) - sets `acq_uncertain`.
    # under common comb drift d, the target drive must equal w[k]+d.
    # the last passed resonance, RampFSM.sk_w, must equal w[k-1]+d.
    # allow d within 0.3 local spacings of the window's drift estimate.
    # a fresh map uses zero drift.
    # as the ring warms after mapping, its crossings can shift in heater drive by the distance between two mapped peaks.
    # then a neighbouring resonance can enter the target window.
    # the passed resonance moves away from w[k-1], even if the found resonance looks correct.
    # this distinguishes window-A pairs whose neighbours are only 1 nm apart.
    # Such a lock is not vouched for (telemetry line_confident 0).
    # only the resonances next to the target are compared - an up-search from w = 0 often sees one or two extra resonances at its start that the map did not (the start capture depends on the ring's temperature).
    # the window itself is not moved - on the near-periodic lightmatter_2026_eight_ring_transmitter pattern a drift of one spacing cannot be told from a start one resonance later (moving the window breaks worlds that the fixed window gets right).
    def _validation_fresh_lock(
        self: WdmSupervisor,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmSupervisor
        b: int,  # b = b (1) - world index - type int
        n: int,  # n = n (1) - ring index - type int
    ) -> None:  # return = None - check a fresh lock of ring n against its map (cold start) or table (warm start) and set acq_uncertain - type None
        acquisition = self.fsm
        k = int(self.target_ev[b, n])
        w, _, _, _ = self._helper_ring_events(b, n)
        # without a target resonance or a recorded lock drive there is nothing to compare.
        if k < 0 or k >= w.size or not np.isfinite(acquisition.w_event[b, n]):
            return
        # local spacing below and above the target, the median spacing at an end, or 0.05 with one resonance.
        sp = np.diff(w)
        # the median spacing, or 0.05 with one resonance.
        med = float(np.median(sp)) if sp.size else 0.05
        # spacing to the resonance below, or the median at the lowest one.
        below = float(w[k] - w[k - 1]) if k >= 1 else med
        # spacing to the resonance above, or the median at the highest one.
        above = float(w[k + 1] - w[k]) if k + 1 < w.size else med
        # allow d within 0.3 local spacings of the window's drift estimate.
        tol = 0.3 * min(below, above)
        used = float(self.drift_used[b, n])
        found_drive = float(acquisition.w_event[b, n])
        # under common comb drift d, the target drive must equal w[k]+d.
        uncertain = abs(found_drive - w[k] - used) > tol
        # the last passed resonance, RampFSM.sk_w, is the largest recorded drive below the found one.
        passed_count = int(min(acquisition.sk_n[b, n], acquisition.sk_w.shape[2]))
        passed_drives = acquisition.sk_w[b, n, :passed_count]
        passed_drives = passed_drives[np.isfinite(passed_drives) & (passed_drives < found_drive)]
        # with a resonance below the target and a passed one, the passed resonance must equal w[k-1]+d.
        if k >= 1 and passed_drives.size:
            # measured drift = last passed drive - w[k-1].
            s_last = float(passed_drives.max())
            self.drift_meas[b, n] = s_last - float(w[k - 1])
            uncertain |= abs(self.drift_meas[b, n] - used) > tol
        else:
            # otherwise the drift is measured at the target itself.
            self.drift_meas[b, n] = found_drive - float(w[k])
        self.acq_uncertain[b, n] = bool(uncertain)

    # step
    # decode sensors, dispatch world phases in order, then advance all per-ring FSMs.
    # phase tests are sequential if statements, so a completed phase can enter the next during this call.
    # retain that order.
    # synchronize held heater codes from applied registers on the first observation.
    # return assignment commands only when that actuator is bound to the controller.
    # axes - B = worlds, N = rings.
    def step(
        self: WdmSupervisor,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmSupervisor
        obs: Observation,  # obs = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    ) -> dict[str, np.ndarray]:  # return = commands (codes) - heater codes under tx.heater and, when bound, line assignments under tx.assignment - type dict[str, np.ndarray] of int64 ndarrays, shape (B, N)
        params = self.params
        acquisition = self.fsm
        # rings with no usable sample keep their previous reading. On the first call their fallback is the latest released ADC code.
        y, valid, clip = helper_monitor_mean_with_clip_flag(obs, None if np.all(np.isnan(self.y)) else self.y)
        self.y = y
        # with a temperature sensor, update the die temperature from new positive readings.
        if self.spec.temp_sensors:
            # the first temperature sensor gives one reading per world, used when newly released and positive.
            sensor = self.spec.temp_sensors[0]
            code = np.asarray(obs.sensors[sensor.channel], dtype=float)[:, 0]
            new_reading = np.asarray(obs.new[sensor.channel], dtype=bool).reshape(self.B, -1)[:, 0] & (code > 0)
            # t_die = code x lsb_k + offset_c.
            self.t_die_c = np.where(new_reading, code * sensor.lsb_k + sensor.offset_c, self.t_die_c)
        # synchronize held heater codes from applied registers on the first observation.
        if not self._synced:
            applied_codes = np.asarray(obs.sensors["tx.heater.applied"], dtype=np.int64)
            acquisition.code = applied_codes.copy()
            acquisition.u = applied_codes.astype(float)
            self._synced = True
            self.t0 = int(obs.tick)
        # phase tests are sequential if statements, so a completed phase can enter the next during this call.
        for b in range(self.B):
            phase = self.phase[b]
            # WAIT lets laser turn-on settle.
            if phase == PH_WAIT:
                # the start delay has passed since the first step.
                if obs.tick - self.t0 >= self.delay_ticks:
                    # the bank map is needed only to plan a remap (cyclic / any) - a fixed map is acquired ring by ring from fresh maps, a warm start from the factory table
                    need_map = self.table is None and self.policy != "fixed"
                    # MAP measures crossings in bus order when cold remapping needs a bank map.
                    self.phase[b] = PH_MAP if need_map else PH_ASSIGN
                    self.cursor[b] = 0
                    self.busy[b] = False
            # MAP one ring at a time in bus order.
            if self.phase[b] == PH_MAP:
                self._helper_map_step(b, y)
            # ASSIGN chooses fixed, cyclic, or arbitrary line assignments.
            if self.phase[b] == PH_ASSIGN:
                # a cold remap labels the bank map first.
                if self.table is None and self.policy != "fixed":
                    self._helper_label_bank(b)
                # a cold fixed map targets the declared lines.
                if self.table is None and self.policy == "fixed":
                    self.target_line[b] = self.declared
                    self.assigned[b] = self.declared
                    self.target_ev[b] = -1                      # found in the ring's fresh map
                else:
                    # otherwise plan the assignment on the labelled map or factory table.
                    self._helper_plan_line_assignment(b)
                # a warm start takes the map quality from the factory labels.
                if self.table is not None:
                    self.map_ok[b] = np.asarray(self.table.ok[b], bool)     # the factory labels are the map
                acquisition.helper_up_sweep_step[b] = self.dw_acq
                # cold start - the rings stay at their map parks (between lines, low power), the state their count refers to - warm start - they have not moved since the laser turn-on
                self.drift[b] = 0.0
                self.phase[b] = PH_ACQUIRE
                self.cursor[b] = 0
                self.busy[b] = False
            # ACQUIRE takes one ring at a time.
            if self.phase[b] == PH_ACQUIRE:
                self._helper_acquire_step(b)
            # TRACK holds locks, rearms assigned failures, and can rotate a cyclic map.
            if self.phase[b] == PH_TRACK:
                self._helper_track_step(b)
        # advance all per-ring FSMs and collect the heater codes.
        codes = acquisition.helper_update_acquisition(y, valid, clip)
        out = {"tx.heater": codes}
        # return assignment commands only when that actuator is bound to the controller.
        if self.bound_assignment:
            out["tx.assignment"] = self.assigned.astype(np.int64)
        return out

    # map one ring at a time in bus order, then park it between lines from below.
    # use the floor after the first resonance.
    # a lower drive before that crossing can retain a different bistable state.
    # parking upstream rings off-line preserves light for downstream mapping.
    # axes - B = worlds, N = rings.
    def _helper_map_step(
        self: WdmSupervisor,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmSupervisor
        b: int,  # b = b (1) - world index - type int
        y: np.ndarray,  # y = y (ADC codes) - monitor block means of this step, unused by the map step - type float64 ndarray, shape (B, N)
    ) -> None:  # return = None - map one ring at a time in bus order, then park it between lines from below - type None
        acquisition = self.fsm
        # every ring of the bus order has been mapped.
        if self.cursor[b] >= self.N:
            self.phase[b] = PH_ASSIGN
            # ASSIGN runs later in the same step.
            return
        # the cursor ring of the bus order, alone in the mask.
        n = self.order[self.cursor[b]]
        mask = np.zeros((self.B, self.N), bool)
        mask[b, n] = True
        # start the map sweep of a new cursor ring from w = 0 at the map step.
        if not self.busy[b]:
            acquisition.helper_up_sweep_step[b] = self.dw_map
            # record up to L + 2 resonances below map_w_max.
            acquisition.helper_start_map_sweep(mask, w_from=0.0, w_hi=self.params.map_w_max, n_events=self.L + 2)
            self.busy[b] = True
            # the sweep runs in the per-ring FSM update of this step.
            return
        # a finished map sweep holds the ring.
        if acquisition.map_done[b, n] and acquisition.state[b, n] == ST_HOLD:
            k = self._helper_take_ring_map(b, n)
            # park between lines, approached from below - at the floor before the SECOND resonance.
            # the state at a drive below the first resonance depends on history (a line whose hot branch reaches w = 0 holds the ring after the heater drops), while the floor after the first resonance is reached on that line's far
            # red tail from any state at w = 0
            fw = self.ev_floor_w[b][n]
            # without a finite floor before a second resonance, park at w = 0.
            park = float(fw[1]) if k >= 2 and np.isfinite(fw[1]) else 0.0
            acquisition.helper_park_rings_from_below(mask, park)
            # parking upstream rings off-line preserves light for downstream mapping - advance to the next ring.
            self.moved[b, n] = True
            self.cursor[b] += 1
            self.busy[b] = False
            # after the last ring the world moves to ASSIGN.
            if self.cursor[b] >= self.N:
                self.phase[b] = PH_ASSIGN

    # acquire the cursor ring, verify it, then advance in bus order.
    # cold acquisition takes a fresh map under the current thermal state.
    # earlier locked heaters and ms tails can shift crossings by half a spacing since the bank map.
    # cap each fresh sweep by the remaining supply estimate.
    # warm acquisition instead uses temperature/drift-corrected factory events.
    # check projected held codes plus the target before starting.
    # mark an unreachable target supply-limited.
    # compare acquired peak height with its mapped height.
    # a weak peak suggests an occupied/foreign line.
    # retry once on the next order, then verify crossing positions with _validation_fresh_lock.
    # TRACK begins when every cursor ring has completed or failed.
    def _helper_acquire_step(
        self: WdmSupervisor,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmSupervisor
        b: int,  # b = b (1) - world index - type int
    ) -> None:  # return = None - acquire the cursor ring, verify it, then advance in bus order - type None
        acquisition = self.fsm
        # TRACK begins when every cursor ring has completed or failed.
        if self.cursor[b] >= self.N:
            self.phase[b] = PH_TRACK
            self.retarget[b] = False
            # TRACK runs later in the same step.
            return
        n = self.order[self.cursor[b]]
        # cold acquisition takes a fresh map under the current thermal state.
        if self.table is None and not self.retarget[b] and not self.fresh[b, n]:
            # at cold start, map each ring immediately before acquiring it.
            # already-locked rings warm it through crosstalk.
            # a bank-wide map can drift half a spacing before acquisition, invalidating its window or resonance count.
            if not self.mapping[b, n]:
                # supply sequencing - the map sweep may only climb as high as the budget left by the rings held now
                w_cap = self._helper_supply_drive_cap(b, n, self.params.map_w_max)
                # a cap below drive 0.1 marks the ring supply-limited and moves to the next ring.
                if w_cap < 0.1:
                    self.supply_limited[b, n] = True
                    self.cursor[b] += 1
                    # the next ring starts on the next step.
                    return
                # record whether the budget cut the fresh map short.
                self.map_capped[b, n] = w_cap < self.params.map_w_max
                mask = np.zeros((self.B, self.N), bool)
                mask[b, n] = True
                acquisition.helper_up_sweep_step[b] = self.dw_map
                # record up to L + 2 resonances below the cap.
                acquisition.helper_start_map_sweep(mask, w_from=0.0, w_hi=w_cap, n_events=self.L + 2)
                self.mapping[b, n] = True
                # the map sweep runs in the per-ring FSM update.
                return
            # wait until the map sweep has finished and holds the ring.
            if not (acquisition.map_done[b, n] and acquisition.state[b, n] == ST_HOLD):
                return
            # store and label the fresh map, then search at the acquisition step.
            self.mapping[b, n] = False
            self._helper_take_ring_map(b, n)
            self._helper_label_fresh_map(b, n)
            acquisition.helper_up_sweep_step[b] = self.dw_acq
            self.fresh[b, n] = True
            # the target is the lowest resonance of the target line at or above w_min_target.
            k = self._helper_target_index(b, n, int(self.target_line[b, n]))
            self.target_ev[b, n] = k
            # without a target resonance, park the ring at w = 0 and move on.
            if k < 0:
                # a capped map counts as supply-limited.
                self.supply_limited[b, n] |= bool(self.map_capped[b, n])
                # a bound assignment drops the ring's line.
                self.assigned[b, n] = -1 if self.bound_assignment else self.assigned[b, n]
                mask = np.zeros((self.B, self.N), bool)
                mask[b, n] = True
                acquisition.helper_park_rings(mask, 0.0)
                self.cursor[b] += 1
                # the next ring starts on the next step.
                return
        # check projected held codes plus the target before starting.
        if not self.busy[b]:
            # projected supply - rings already acquired at their codes + this ring at its target
            codes = acquisition.code[b].copy()
            k = int(self.target_ev[b, n])
            w, _, _, _ = self._helper_ring_events(b, n)
            # a known target adds two up-sweep steps beyond its drive, as in the assignment plan.
            if 0 <= k < w.size:
                # target code at w[k] + 2 x up-sweep step.
                codes[n] = int(helper_code_from_drive(w[k] + 2 * acquisition.helper_up_sweep_step[b, n], acquisition.code_max, acquisition.q))
            # mark an unreachable target supply-limited, and drop a ring without a target.
            if not self._validation_supply_budget(codes) or k < 0:
                self.supply_limited[b, n] = k >= 0
                # a ring without a target loses its line.
                self.assigned[b, n] = -1 if k < 0 else self.assigned[b, n]
                self.cursor[b] += 1
                # the next ring starts on the next step.
                return
            # from 0 after a fresh map or from a table (the up-search meets the target from blue, as the map did) - after an online barrel shift from the held code (the ring keeps the heat its drift was measured with)
            if self._helper_start_ring_search(b, n, from_zero=not self.retarget[b]):
                self.busy[b] = True
            else:
                # a ring without a target window is skipped.
                self.cursor[b] += 1
            # the search runs in the per-ring FSM update.
            return
        ring_state = acquisition.state[b, n]
        # compare acquired peak height with its mapped height.
        if ring_state == ST_LOCK:
            # wrong-line check - the acquired peak against the mapped height of that resonance
            w, ln, _, h = self._helper_ring_events(b, n)
            k = int(self.target_ev[b, n])
            # NaN without a finite mapped height, which skips the check.
            mapped_height = float(h[k]) if 0 <= k < h.size and np.isfinite(h[k]) else np.nan
            # a weak peak, below verify_height_frac of its mapped height, suggests an occupied/foreign line.
            acquired_height = float(acquisition.y_pk[b, n] - acquisition.y_bg[b, n])
            low = bool(np.isfinite(mapped_height) and acquired_height < self.params.verify_height_frac * mapped_height)
            self.wrong[b, n] = low                      # judged on the latest lock (a successful retry clears it)
            # retry once on the next order.
            if low and not self.retried[b, n]:
                self.retried[b, n] = True
                # occupied or wrong resonance - try the next order of the same line
                k2 = self._helper_target_index(b, n, int(self.target_line[b, n]), w_min=w[k] + 1e-9)
                # a next order exists - search for it from code zero.
                if k2 >= 0:
                    self.target_ev[b, n] = k2
                    self._helper_start_ring_search(b, n, from_zero=True)
                    # the retry runs in the per-ring FSM update.
                    return
            # then verify crossing positions with _validation_fresh_lock.
            self._validation_fresh_lock(b, n)
            k = int(self.target_ev[b, n])
            w, _, _, _ = self._helper_ring_events(b, n)
            # with a target and a recorded lock drive, the lock measures the drive drift.
            if 0 <= k < w.size and np.isfinite(acquisition.w_event[b, n]):
                # drift = lock drive - target drive.
                drive_drift = float(acquisition.w_event[b, n] - w[k])
                # only rings without a fresh map feed the median drift used by later windows.
                if not self.fresh[b, n]:
                    self.drifts[b].append(drive_drift)
                    self.drift[b] = float(np.median(self.drifts[b]))
                self.drift_used[b, n] = drive_drift
            # lock drive in map coordinates, then advance in bus order.
            self.w_lock0[b, n] = acquisition.w[b, n] - self.drift_used[b, n]      # in map coordinates
            self.cursor[b] += 1
            self.busy[b] = False
        # a failed acquisition drops the ring's line and advances in bus order.
        elif ring_state == ST_FAIL:
            self.assigned[b, n] = -1
            self.cursor[b] += 1
            self.busy[b] = False

    # rearm assigned failures and rotate a cyclic map after sustained excessive heater demand.
    # fixed/noncyclic policies only flag the excess.
    # cyclic moves each target one line bluer, wrapping one ring to a lower order.
    # measure every ring's drift before moving any ring.
    # hold all old codes until each ring's turn, preserving measured thermal history and avoiding starved-loop drift.
    # reacquire sequentially using each ring's own drift-shifted window.
    def _helper_track_step(
        self: WdmSupervisor,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmSupervisor
        b: int,  # b = b (1) - world index - type int
    ) -> None:  # return = None - rearm assigned failures and rotate a cyclic map after sustained excessive heater demand - type None
        acquisition = self.fsm
        params = self.params
        # after TRACK lock loss and a failed re-search, re-arm the ring after fail_rearm_s.
        # move its search window by the drift tracked by the RampFSM LOCK branch.
        # a laser failover or fibre re-mate can cause this failure.
        # leave rings with assigned=-1 unchanged.
        if acquisition.rearm_steps is not None:
            # assigned rings that have spent rearm_steps in FAIL.
            again = (acquisition.state[b] == ST_FAIL) & (self.assigned[b] >= 0) & (acquisition.fail_steps[b] >= acquisition.rearm_steps)
            # re-arm only when such a ring exists.
            if np.any(again):
                mask = np.zeros((self.B, self.N), bool)
                mask[b] = again
                acquisition.helper_rearm_search(mask)
        # excessive demand - a locked ring at or above excess_code_frac x code_max, or the locked codes over the supply budget.
        locked = acquisition.state[b] == ST_LOCK
        hot = np.any(locked & (acquisition.code[b] >= params.excess_code_frac * acquisition.code_max))
        over = not self._validation_supply_budget(np.where(locked, acquisition.code[b], 0))
        # count consecutive steps of excessive demand, restarting at zero otherwise.
        self.excess[b] = self.excess[b] + 1 if (hot or over) else 0
        # act only after excess_steps consecutive steps.
        if self.excess[b] < params.excess_steps:
            return
        self.excess[b] = 0
        # fixed/noncyclic policies only flag the excess.
        if self.policy != "cyclic":
            self.supply_limited[b] |= locked
            # the map is not rotated.
            return
        # PAT-1 moves each ring one line bluer to reduce power.
        # the wrap-around ring moves down one resonance order.
        # re-acquire in bus order, shifting each window by that ring's tracked drive drift.
        # the change in drive since the old lock estimates how far the crossings moved, including any shift from chip cooling.
        drift = np.where(np.isfinite(self.w_lock0[b]), acquisition.w[b] - self.w_lock0[b], 0.0)
        # measure every ring's drift while all rings still hold their old lines.
        # after ring n-1 moves to line n, it starves ring n and its loop would wander.
        # then hold each code until that ring's turn in bus order, retaining its measured thermal state.
        self.drift_ring[b] = drift
        # cyclic moves each target one line bluer, wrapping one ring to a lower order.
        next_lines = (self.target_line[b] + 1) % self.L
        # each ring targets the highest resonance of its next line below its drift-corrected drive.
        for n in range(self.N):
            # drift-corrected drive = present drive - drift.
            k = self._helper_target_index(b, n, int(next_lines[n]), w_below=float(acquisition.w[b, n] - drift[n]))
            self.target_ev[b, n] = k
        # the barrel shift advances by one line.
        self.shift[b] = (self.shift[b] + 1) % self.L
        self.target_line[b] = next_lines
        self.assigned[b] = next_lines
        # hold all old codes until each ring's turn.
        acquisition.state[b] = ST_HOLD
        acquisition.locked[b] = False
        # ACQUIRE restarts in bus order with fresh retry, verification and drift records.
        self.retarget[b] = True
        self.retried[b] = False
        self.acq_uncertain[b] = False
        self.drifts[b] = []
        self.phase[b] = PH_ACQUIRE
        self.cursor[b] = 0
        # no cursor ring has been started yet.
        self.busy[b] = False

    # telemetry
    # report state, phase, lock, target and assigned lines, map and supply flags, and nominal power of every ring.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: WdmSupervisor,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmSupervisor
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - supervisor arrays keyed by name - type dict[str, np.ndarray], each shape (B, N)
        acquisition = self.fsm
        estimated_power_w = self._physics_heater_power_w(acquisition.code)
        # line_confident requires locked, map_ok, no failed height check and no map-position uncertainty, and p_est_mw is NaN without the heater law.
        return {"state": acquisition.state.astype(float), "phase": np.repeat(self.phase[:, None], self.N,
            1).astype(float),
                "locked": acquisition.locked.astype(float), "detuning_est_pm": acquisition.physics_detuning_estimate_pm(self.y),
                "integrator": acquisition.u.copy(), "integrator_saturated": acquisition.saturated.astype(float),
                "target_line": self.target_line.astype(float), "assigned_line": self.assigned.astype(float),
                "map_events": self.map_events.astype(float), "map_ok": self.map_ok.astype(float),
                "wrong_line": self.wrong.astype(float), "supply_limited": self.supply_limited.astype(float),
                "line_confident": (acquisition.locked & self.map_ok & ~self.wrong & ~self.acq_uncertain).astype(float),
                "captured_at_start": self.captured.astype(float),
                "shift": np.repeat(self.shift[:, None], self.N, 1).astype(float),
                "p_est_mw": (np.full((self.B, self.N),
                    np.nan) if estimated_power_w is None else 1e3 * estimated_power_w)}
