# Vendored from msilve160/ECE496_project@ae9556b, thermal_control/tlc/b8_output.py (Apache-2.0, see LICENSE).
# Changes from the source are listed in mrm/control/tlc/core/README.md.
"""B8 Output stage."""
from __future__ import annotations

import numpy as np

from .params import ControllerParams
from .b1_dither import B1Dither


class B8Output:
    # set the output sample timing, the slew limit and the audit counters from the controller settings.
    def __init__(
        self: B8Output,  # self = output stage (mixed units) - heater sample generator with slew limit and audit counters - type B8Output
        cp: ControllerParams,  # cp = settings (mixed units) - controller settings supplying ring count, step time and output rate - type ControllerParams
    ) -> None:  # return = None - the output stage is initialized in place - type None
        self.N = cp.n_rings
        self.cp = cp
        # output samples per control step and the time between them.
        self.n_sub = int(round(cp.ts * cp.out_rate))
        self.dt = 1.0 / cp.out_rate
        self.slew = 0.10 / 1e-3 * self.dt          # 10 % FS per ms (R19), per output sample
        self.last = np.zeros(self.N)                    # last output sample (with dither)
        self.u_prev = np.zeros(self.N)                  # last command without dither
        self.limit_hits = 0
        # slew and range audit counters start at zero hits and an empty range.
        self.slew_hits = 0
        self.max_step = 0.0          # largest output change per sample (R19 audit)
        self.out_min, self.out_max = 1.0, 0.0

    # axes - K = output samples in one control step, N = rings.
    # first-order-hold interpolation of the command + dither, clamped, slew limited.
    def helper_produce_output_samples(
        self: B8Output,  # self = output stage (mixed units) - heater sample generator with slew limit and audit counters - type B8Output
        u_new: np.ndarray,  # u_new = u (1) - requested heater command of each ring at the end of the step, fraction of full scale, shape (N,) - type float ndarray
        t_start: float,  # t_start = t_0 (s) - time of the first output sample of the step - type float
        dither: B1Dither,  # dither = dither source (1) - tone generator supplying the heater dither at the output sample times - type B1Dither
        guard_hi: np.ndarray,  # guard_hi = u_max (1) - channel-guard ceiling on each ring's command, fraction of full scale, shape (N,) - type float ndarray
    ) -> tuple[
        np.ndarray,  # return[0] = out (1) - heater samples sent to the rings with dither, fraction of full scale, shape (K, N) - type float ndarray
        np.ndarray,  # return[1] = u_c (1) - applied command at the last sample without dither, shape (N,) - type float ndarray
        np.ndarray,  # return[2] = u_mean (1) - mean applied command over the step without dither, shape (N,) - type float ndarray
    ]:
        u_c = np.clip(u_new, 0.0, guard_hi)
        # ramp linearly from the previous command to the clamped command over the K samples.
        frac = (np.arange(1, self.n_sub + 1) / self.n_sub)[:, None]
        base = self.u_prev[None, :] + frac * (u_c - self.u_prev)[None, :]
        # add the dither evaluated at the K output sample times.
        ts = t_start + np.arange(self.n_sub) * self.dt
        dith = dither.physics_dither_command_samples(ts)
        seq = base + dith
        out = np.empty_like(seq)
        prev = self.last
        # each sample is clamped to full scale, then limited to one slew step from the previous sample.
        for k in range(self.n_sub):
            # v is the clamped request and dv its move from prev, limited to +/- slew.
            v = np.clip(seq[k], 0.0, 1.0)
            dv = np.clip(v - prev, -self.slew, self.slew)
            self.slew_hits += int(np.any(np.abs(v - prev) > self.slew + 1e-12))
            v = prev + dv
            # record the largest step and the output range for the R19 audit.
            self.max_step = max(self.max_step, float(np.max(np.abs(v - prev))))
            self.out_min = min(self.out_min, float(v.min()))
            self.out_max = max(self.out_max, float(v.max()))
            out[k] = v
            prev = v
        # count steps whose clamped command sits on either limit.
        self.limit_hits += int(np.any((u_c <= 0) | (u_c >= guard_hi)))
        self.last = prev
        # what was actually applied, without the dither (the thermal model must see this, not the
        # request, or a slew-limited move would be mis-predicted on every neighbour)
        applied = out - dith
        u_mean_nodither = applied.mean(0)
        u_c = applied[-1]
        self.u_prev = u_c
        return (
            out,
            u_c,
            u_mean_nodither,
        )
