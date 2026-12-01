# measured-map storage and line labelling for the WDM supervisor.
# store each ring's swept map from the acquisition and label its resonances with line indices by pattern fits.
# WdmSupervisor mixes in these methods - they read the maps, settings and acquisition that its reset stores.
from __future__ import annotations

import numpy as np

from mrm.control.calibration import (helper_drop_first_resonance, helper_fsr_prior_hz, helper_with_first_resonance,
                                     solver_label_bank_by_pattern, solver_label_lines_by_pattern)

__all__ = ["WdmMapLabelling"]


# measured-map storage and line labelling of the WDM supervisor.
class WdmMapLabelling:

    # store ring n's map (drives, floor drives, heights above the floor) from the FSM - flag a ring that sat
    # on a line at its start (the monitor high at w = 0, then falling - captured by self-heating).
    # returns the number of resonances.
    def _helper_take_ring_map(
        self: WdmMapLabelling,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmMapLabelling mixed into WdmSupervisor
        b: int,  # b = b (1) - world index - type int
        n: int,  # n = n (1) - ring index - type int
    ) -> int:  # return = k (resonances) - number of recorded resonances - type int
        acquisition = self.fsm
        # k recorded events, at most the event capacity, sorted by drive.
        k = int(min(acquisition.ev_n[b, n], acquisition.ev_w.shape[2]))
        w = acquisition.ev_w[b, n, :k].copy()
        o = np.argsort(w)
        self.events[b][n] = w[o]
        self.ev_floor_w[b][n] = acquisition.ev_wfloor[b, n, :k][o].copy()
        # heights above the floor, in the same drive order.
        self.ev_height[b][n] = (acquisition.ev_y[b, n, :k] - acquisition.ev_floor[b, n, :k])[o].copy()
        self.map_events[b, n] = k
        ys = acquisition.y_start[b, n]
        # median height, infinite without events so no start capture is flagged.
        hmed = float(np.median(self.ev_height[b][n])) if k else np.inf
        # lowest floor, or the start level without events.
        fl = float(np.nanmin(acquisition.ev_floor[b, n, :k])) if k else ys
        # a start level more than 0.3 median heights above the lowest floor flags a ring captured at its start.
        self.captured[b, n] |= bool(np.isfinite(ys) and ys - fl > 0.3 * hmed)
        return k

    # label a just-measured ring map with the most specific trusted prior available.
    # prefer the bank fit.
    # otherwise use median parameters after two confident fresh fits in this world.
    # otherwise use the knowledge-gated FSR prior.
    # narrow FSR by +/-1.5% and curvature by +/-0.15 when using a reference.
    # require the best fit to lie inside the search grid.
    # a border solution can look confident only because competing labels were excluded by the narrow window.
    # one sampled case gave ambiguity 5.8 inside the window versus 2.0 over the prior and labelled line seven as six.
    # keep such a border fit unverified.
    def _helper_label_fresh_map(
        self: WdmMapLabelling,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmMapLabelling mixed into WdmSupervisor
        b: int,  # b = b (1) - world index - type int
        n: int,  # n = n (1) - ring index - type int
    ) -> None:  # return = None - label a just-measured ring map with the most specific trusted prior available - type None
        grid = self.spec.line_grid_hz
        w = self.events[b][n]
        # without a line grid or with fewer than three resonances the map stays unlabelled and not confident.
        if grid is None or w.size < 3:
            self.labels[b][n] = np.full(w.size, -1, np.int64)
            self.map_ok[b, n] = False
            # no pattern fit is attempted.
            return
        bank = self.fits[b]
        fitted_events = helper_drop_first_resonance([w], self.L)[0]
        reference_fit = None
        # prefer the bank fit.
        if bank is not None and bank[n].get("ok", False) and np.isfinite(bank[n].get("fsr_hz", np.nan)):
            reference_fit = (float(bank[n]["fsr_hz"]), float(bank[n].get("exponent", 1.0)), float(bank[n]["curvature"]))
        # otherwise use median parameters after two confident fresh fits in this world.
        elif len(self.fresh_fits[b]) >= 2:
            previous_fits = np.array(self.fresh_fits[b])
            exponent = float(np.median(previous_fits[:, 1]))
            # median FSR and curvature over the fits with the median exponent, or over all fits when none matches it.
            matching_exponent = previous_fits[previous_fits[:, 1] == exponent] if np.any(previous_fits[:,
                1] == exponent) else previous_fits
            reference_fit = (float(np.median(matching_exponent[:, 0])), exponent,
                float(np.median(matching_exponent[:, 2])))
        # narrow FSR by +/-1.5% and curvature by +/-0.15 when using a reference.
        if reference_fit is not None:
            # narrowed around this world's confident fits - a fit on the narrow window's border is a guess, as on the prior's border (require_interior, the default)
            fsr, exponent, c = reference_fit
            fit = solver_label_lines_by_pattern(fitted_events, grid, fsr_range_hz=(0.985 * fsr, 1.015 * fsr), n_fsr=61,
                                         curvature_range=(c - 0.15, c + 0.15), n_curv=13, exponents=(exponent,))
        else:
            # otherwise use the knowledge-gated FSR prior.
            fit = solver_label_lines_by_pattern(fitted_events, grid, fsr_range_hz=helper_fsr_prior_hz(self.d),
                exponents=self.exponents)
        # without a bank fit, a confident fresh fit becomes a reference for later rings.
        if fit["ok"] and bank is None:
            self.fresh_fits[b].append((float(fit["fsr_hz"]), float(fit["exponent"]), float(fit["curvature"])))
        # label the dropped first resonance too, then store the labels and their confidence.
        fit = helper_with_first_resonance(fit, w, grid)
        self.labels[b][n] = np.asarray(fit["lines"], np.int64)
        self.map_ok[b, n] = bool(fit["ok"])

    # Line labels of every ring's map of element b, from one joint pattern fit of the bank.
    def _helper_label_bank(
        self: WdmMapLabelling,  # self = controller (mixed units) - ring acquisition and optical-line assignments for the bank - type WdmMapLabelling mixed into WdmSupervisor
        b: int,  # b = b (1) - world index - type int
    ) -> None:  # return = None - stores the labels, map quality and bank fits of world b - type None
        grid = self.spec.line_grid_hz
        evs = [self.events[b][n] for n in range(self.N)]
        # a bank map cannot be labelled without the line grid.
        if grid is None:
            # without the line grid nothing can be labelled - keep the declared map on the first resonance
            for n in range(self.N):
                # every resonance of ring n gets the unknown label -1.
                self.labels[b][n] = np.full(evs[n].size, -1, np.int64)
            # the declared map is kept.
            return
        # one joint fit of the bank with the knowledge-gated FSR prior, then the first resonances labelled too.
        fits = solver_label_bank_by_pattern(helper_drop_first_resonance(evs, self.L), grid, fsr_range_hz=helper_fsr_prior_hz(self.d),
                                     exponents=self.exponents)
        fits = [helper_with_first_resonance(fits[n], evs[n], grid) for n in range(self.N)]
        # store each ring's labels and fit confidence.
        for n in range(self.N):
            self.labels[b][n] = np.asarray(fits[n]["lines"], np.int64)
            self.map_ok[b, n] = bool(fits[n]["ok"])
        self.fits[b] = fits
