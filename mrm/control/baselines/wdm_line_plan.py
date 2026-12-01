# line selection and assignment planning for the WDM supervisor.
# read each ring's resonance events from the factory table or its measured map.
# choose a target resonance of a line, and plan the bank's target lines under the fixed, cyclic or any policy.
# WdmSupervisor mixes in these methods - they read the maps, table, settings and acquisition that its reset stores.
from __future__ import annotations

import numpy as np

from mrm.control.calibration import helper_code_from_drive

__all__ = ["WdmLinePlanning"]


# resonance-event lookup, target selection and line-assignment planning of the WDM supervisor.
class WdmLinePlanning:

    # (w (K,), line (K,), floor_w (K,), height (K,)) of ring n - factory table or own map.
    # axes - K = recorded resonances of the ring.
    def _helper_ring_events(
        self: WdmLinePlanning,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmLinePlanning mixed into WdmSupervisor
        b: int,  # b = b (1) - world index - type int
        n: int,  # n = n (1) - ring index - type int
    ) -> tuple[
        np.ndarray,  # return[0] = w (normalized drive) - resonance drives sorted by drive, temperature-shifted for a table - type float64 ndarray, shape (K,)
        np.ndarray,  # return[1] = line (1) - line index of each resonance, -1 if undecoded - type ndarray, shape (K,)
        np.ndarray,  # return[2] = floor_w (normalized drive) - drive of the floor before each resonance - type float64 ndarray, shape (K,)
        np.ndarray,  # return[3] = height (ADC codes) - monitor rise of each resonance above its floor - type float64 ndarray, shape (K,)
    ]:
        # a warm start uses the factory table, a cold start the ring's own map.
        if self.table is not None:
            w, line_labels = self.table.helper_sorted_ring_events(b, n)
            floor_drives = np.full(w.size, np.nan)
            # the table heights in the same drive order as w.
            sel = np.isfinite(self.table.w[b, n])
            event_order = np.argsort(self.table.w[b, n][sel])
            peak_heights = (self.table.height[b, n] - self.table.floor[b,
                n])[sel][event_order]     # rise above the floor, as a map
            # every later resonance gets a floor 40 % into the gap below it.
            if w.size > 1:
                floor_drives[1:] = w[:-1] + 0.4 * np.diff(w)            # the table has no floor drives - 40 % into the gap
            if w.size:                                        # a ring without table entries has no events at all
                floor_drives[0] = max(w[0] - 0.6 * (np.diff(w).min() if w.size > 1 else 0.05), 0.0)
            shift = self._physics_table_drive_shift(b)
            # the table events, with drives and floors shifted to the present die temperature and floors kept non-negative.
            return (
                w + shift,
                line_labels,
                np.maximum(floor_drives + shift, 0.0),
                peak_heights,
            )
        # the ring's own map from the MAP sweep.
        return (
            self.events[b][n],
            self.labels[b][n],
            self.ev_floor_w[b][n],
            self.ev_height[b][n],
        )

    # Drive shift of the factory table to the present die temperature (nominal dlambda/dT and tuning).
    def _physics_table_drive_shift(
        self: WdmLinePlanning,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmLinePlanning mixed into WdmSupervisor
        b: int,  # b = b (1) - world index - type int
    ) -> float:  # return = dw (normalized drive) - drive shift of the factory table at the present die temperature, 0.0 without the inputs - type float
        table = self.table
        design = self.d
        # without a table, both temperatures, s0 and the tuning there is no shift.
        if (table is None or not np.isfinite(self.t_die_c[b]) or not np.isfinite(table.t_cal_c[b]) or not design.s0_m_per_k
                or not design.physics_tuning_m_per_w_drive):
            return 0.0
        # dw = -(t_die - t_cal) s0 / (dlambda/dw). A warmer die shifts the resonance red by s0 metres per kelvin, so less heater drive holds it at the same wavelength.
        return -(self.t_die_c[b] - float(table.t_cal_c[b])) * design.s0_m_per_k / design.physics_tuning_m_per_w_drive

    # return the lowest resonance of line at or above w_min.
    # w_min defaults to the headroom floor w_min_target.
    # with w_below, return the highest resonance below that drive.
    # Return -1 for an unassigned ring or if no labelled resonance meets the drive limits.
    def _helper_target_index(
        self: WdmLinePlanning,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmLinePlanning mixed into WdmSupervisor
        b: int,  # b = b (1) - world index - type int
        n: int,  # n = n (1) - ring index - type int
        line: int,  # line = line (1) - target line index, -1 for a ring without a line - type int
        w_min: float | None = None,  # w_min = w_min (normalized drive) - lowest acceptable drive, or None for w_min_target - type float or None
        w_below: float | None = None,  # w_below = w_below (normalized drive) - take the highest resonance below this drive instead, or None - type float or None
    ) -> int:  # return = k (1) - index of the chosen resonance in the ring's sorted events, -1 if none - type int
        # a ring without a line has no target resonance.
        if line < 0:
            return -1
        # w_min defaults to the headroom floor w_min_target.
        if w_min is None:
            w_min = self.w_min_target
        w, line_labels, _, _ = self._helper_ring_events(b, n)
        matching_indices = np.flatnonzero(line_labels == line)
        # no resonance of this line was recorded.
        if matching_indices.size == 0:
            return -1
        # with w_below, return the highest resonance below that drive.
        if w_below is not None:
            candidates = matching_indices[w[matching_indices] < w_below]
            # -1 when no resonance of the line lies below w_below.
            return int(candidates[np.argmax(w[candidates])]) if candidates.size else -1
        # otherwise the lowest resonance of the line at or above w_min, -1 when there is none.
        candidates = matching_indices[w[matching_indices] >= w_min]
        # -1 when no resonance of the line lies at or above w_min.
        return int(candidates[np.argmin(w[candidates])]) if candidates.size else -1

    # choose target lines and resonance events for world b.
    # fixed keeps the declared map.
    # cyclic tries it first when supply-feasible, then lower-total-drive barrel shifts.
    # if none fits, choose the least-drive available shift and let acquisition flag shortages.
    # any solves a minimum-drive linear assignment, then acquisition checks the projected supply per ring.
    # a ring without a line has assignment/event -1.
    # no remapping is allowed without tx.assignment ownership.
    def _helper_plan_line_assignment(
        self: WdmLinePlanning,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmLinePlanning mixed into WdmSupervisor
        b: int,  # b = b (1) - world index - type int
    ) -> None:  # return = None - choose target lines and resonance events for world b - type None
        # cost[n, m] is the drive of ring n's target resonance of line m, infinite when there is none.
        N, L = self.N, self.L
        cost = np.full((N, L), np.inf)
        event_indices = np.full((N, L), -1, np.int64)
        # every ring is costed against every line.
        for n in range(N):
            w, ln, _, _ = self._helper_ring_events(b, n)
            # visit every line.
            for m in range(L):
                k = self._helper_target_index(b, n, m)
                # only a ring with a target resonance of this line gets a finite cost.
                if k >= 0:
                    cost[n, m] = w[k]
                    event_indices[n, m] = k

        # fixed keeps the declared map.
        lines = self.declared.copy()
        shift = 0
        # cyclic tries it first when supply-feasible, then lower-total-drive barrel shifts.
        if self.policy == "cyclic":
            # try the declared map first, then shifts ordered by total drive and finally shift index.
            ring_indices = np.arange(N)
            ranked_shifts = []
            # rank every barrel shift of the declared map.
            for candidate_shift in range(L):
                # shift s moves ring n to line (declared_n + s) mod L.
                candidate_lines = (self.declared + candidate_shift) % L
                drives = cost[ring_indices, candidate_lines]
                # a missing crossing gets a large finite ranking penalty and fails the feasibility test below.
                total_drive = float(np.sum(np.where(np.isfinite(drives), drives, 10.0)))
                ranked_shifts.append((candidate_shift != 0, total_drive, candidate_shift))
            # test the shifts in ranked order.
            for _, _, candidate_shift in sorted(ranked_shifts):
                # shift s moves ring n to line (declared_n + s) mod L.
                candidate_lines = (self.declared + candidate_shift) % L
                drives = cost[ring_indices, candidate_lines]
                # every ring needs a measured crossing before its supply requirement can be estimated.
                if np.any(~np.isfinite(drives)):
                    continue
                # allow two acquisition steps beyond each up-sweep crossing for the eventual lock.
                codes = helper_code_from_drive(drives + 2.0 * self.dw_acq, self.fsm.code_max, self.fsm.q)
                # the first feasible map has priority under the ordering above.
                if self._validation_supply_budget(codes):
                    lines, shift = candidate_lines, candidate_shift
                    # the first feasible shift ends the search and skips the fallback below.
                    break
            else:
                # no shift fits the budget - the one with the least total drive (the supply sequencing of ACQUIRE then flags the rings that do not fit) rather than the declared map, which may be the costliest
                total_drives = [float(np.sum(cost[np.arange(N), (self.declared + s) % L])) for s in range(L)]
                # without a finite total the declared map is kept.
                if np.isfinite(min(total_drives)):
                    # take the least-drive shift.
                    shift = int(np.argmin(total_drives))
                    lines = (self.declared + shift) % L
        # any solves a minimum-drive linear assignment, then acquisition checks the projected supply per ring.
        elif self.policy == "any":
            from scipy.optimize import linear_sum_assignment
            # a missing crossing costs 1e3 in the assignment.
            c = np.where(np.isfinite(cost), cost, 1e3)
            r, col = linear_sum_assignment(c[:, :L])
            # a ring without a line has assignment -1.
            lines = np.full(N, -1, np.int64)
            lines[r] = col
        self.shift[b] = shift
        self.target_line[b] = lines
        self.assigned[b] = lines
        # a ring left without a line ('any' with more rings than lines - line -1) gets no target resonance either
        self.target_ev[b] = np.where(lines >= 0, event_indices[np.arange(N), np.clip(lines, 0, L - 1)], -1)
