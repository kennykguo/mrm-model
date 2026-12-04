# Vendored from msilve160/ECE496_project@ae9556b, thermal_control/tlc/b6_setpoints.py (Apache-2.0, see LICENSE).
# Changes from the source are listed in mrm/control/tlc/core/README.md.
"""B6 Setpoints."""
from __future__ import annotations

import numpy as np

from .optics import physics_extinction_ratio_db, physics_oma_dbm
from .params import ControllerParams
from .b10_calibration import B10Calibration


class B6Setpoints:
    """Zero-curvature (max-slope) operating point on the long-wavelength side, shifted inside
    W-OP to balance OMA across channels using an offline map (proposal B6)."""

    # choose per-ring target shifts that equalise OMA across rings while keeping the extinction ratio above its floor.
    def __init__(
        self: B6Setpoints,  # self = setpoints (mixed units) - per-ring base, shift and target detunings with their OMA - type B6Setpoints
        cal: B10Calibration,  # cal = calibration (mixed units) - per-ring linewidths, depths, laser powers and base targets - type B10Calibration
        cp: ControllerParams,  # cp = settings (mixed units) - controller settings supplying ring count, shift range and ER limits - type ControllerParams
    ) -> None:  # return = None - base, shift, targets, oma and oma_unshifted are stored in place - type None
        self.N = cp.n_rings
        self.base = cal.targets_raw.copy()
        # 81 candidate shifts in GHz across +/- oma_shift_max, with zero at the centre.
        grid = np.linspace(-cp.oma_shift_max, cp.oma_shift_max, 81)
        oma = np.array([[physics_oma_dbm(b + s, h, d, cal.mod, p) for s in grid]
                        for b, h, d, p in zip(self.base, cal.hwhm, cal.depth, cal.p_laser)])
        # ER must stay >= er_min over +/- er_check_window around the shifted target (R13)
        w = cp.er_check_window
        er_ok = np.array([[min(physics_extinction_ratio_db(b + s + e, h, d, cal.mod) for e in (-w, 0, w)) >= cp.er_min_db
                           for s in grid] for b, h, d in zip(self.base, cal.hwhm, cal.depth)])
        oma_masked = np.where(er_ok, oma, np.nan)
        best = None
        # sweep a common OMA level and pick, per ring, the allowed shift whose OMA is closest to it.
        for target in np.linspace(np.nanmin(oma_masked), np.nanmax(oma_masked), 200):
            # idx is each ring's ER-allowed shift index nearest the level; vals is the OMA there.
            idx = np.nanargmin(np.abs(oma_masked - target), axis=1)
            vals = oma[np.arange(self.N), idx]
            # cost is the OMA spread in dB plus 0.02 per GHz of total shift magnitude.
            spread = vals.max() - vals.min()
            cost = spread + 0.02 * np.abs(grid[idx]).sum()
            # keep the lowest-cost level, the first one found on ties.
            if best is None or cost < best[0]:
                best = (cost, idx, vals)
        # apply the chosen shifts; the centre grid point is the unshifted OMA.
        self.shift = grid[best[1]]
        self.targets = self.base + self.shift
        self.oma = best[2]
        self.oma_unshifted = oma[:, len(grid) // 2]
