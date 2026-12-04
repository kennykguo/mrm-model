# Vendored from msilve160/ECE496_project@ae9556b, thermal_control/tlc/b2_conditioner.py (Apache-2.0, see LICENSE).
# Changes from the source are listed in mrm/control/tlc/core/README.md.
"""B2 Conditioner: FIR + decimation + validity / squelch flags."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.signal import firwin, lfilter, lfilter_zi

from .params import ControllerParams


# B2 - anti-alias filter, decimation, validity flags and noise estimate of the monitor photodiode samples.
class B2Conditioner:
    # design the low-pass FIR, zero its state and start the noise estimate at 1e-3 of full scale.
    def __init__(
        self: B2Conditioner,  # self = conditioner (FS) - FIR state, gap fill and noise estimate of the monitor inputs - type B2Conditioner
        cp: ControllerParams,  # cp = settings (mixed units) - controller settings, using n_rings, fir_taps, fir_cutoff and decim - type ControllerParams
        pd_rate: float,  # pd_rate = f_pd (S/s) - monitor photodiode sample rate - type float
    ) -> None:  # return = None - stores the filter, its state and the noise estimate on self - type None
        self.N = cp.n_rings
        self.cp = cp
        # linear-phase low-pass FIR with fir_taps taps and a fir_cutoff corner at the f_pd sample rate.
        self.h = firwin(cp.fir_taps, cp.fir_cutoff, fs=pd_rate)
        # a symmetric FIR delays every frequency by (taps - 1)/2 samples, here in seconds.
        self.delay = (cp.fir_taps - 1) / 2 / pd_rate
        self.zi = np.zeros((cp.fir_taps - 1, self.N))
        self.last_valid = np.full(self.N, np.nan)
        self.noise = np.full(self.N, 1e-3)              # running rms noise estimate (FS)
        # the FIR passes white noise with rms gain sqrt(sum h^2).
        self.noise_gain = np.sqrt(np.sum(self.h ** 2))
        # one LSB of the 12-bit ADC as a fraction of full scale.
        lsb = 1 / 4096
        self.lsb = lsb

    # fill missing samples, flag invalid rings, low-pass filter and decimate, and update the wideband noise estimate.
    # axes - S = monitor samples in this block, N = rings in the row, S_d = samples kept after decimation, ceil(S / decim)
    def physics_condition_monitor_samples(
        self: B2Conditioner,  # self = conditioner (FS) - FIR state, gap fill and noise estimate of the monitor inputs - type B2Conditioner
        x: np.ndarray,  # x = x (FS) - raw monitor samples as a fraction of ADC full scale, NaN where missing - type float ndarray, shape (S, N)
    ) -> tuple[
        NDArray[np.float64],  # y = y (FS) - filtered monitor samples, every decim-th one - type float64 ndarray, shape (S_d, N)
        NDArray[np.bool_],  # invalid = invalid (1) - True for a ring with a missing, saturated or stuck sample in this block - type bool ndarray, shape (N,)
    ]:
        missing = np.isnan(x)
        # a sample within 2 LSB of full scale or within 1 LSB of zero counts as saturated.
        sat = (x >= 1 - 2 * self.lsb) | (x <= self.lsb)
        xf = x.copy()
        # fill gaps with last valid value so the filter state stays sane
        for i in range(self.N):
            # only a ring with missing samples needs its gaps filled.
            if missing[:, i].any():
                # use the last valid sample, or zero before any valid sample has arrived.
                fill = self.last_valid[i] if np.isfinite(self.last_valid[i]) else 0.0
                col = xf[:, i]
                col[missing[:, i]] = fill
            self.last_valid[i] = xf[-1, i]
        # a ring whose samples spread by less than half an LSB is stuck.
        stuck = np.std(xf, axis=0) < 0.5 * self.lsb
        # a ring is invalid if it lost a sample, saturated in over 1 % of samples, or is stuck.
        invalid = missing.any(0) | (sat.mean(0) > 0.01) | stuck
        # on the first block, start the filter in steady state at the first sample to avoid a start-up transient.
        if not getattr(self, "_primed", False):
            # zi is the steady-state FIR state for unit input, scaled by each ring's first sample.
            self.zi = lfilter_zi(self.h, 1.0)[:, None] * xf[0][None, :]
            self._primed = True
        y, self.zi = lfilter(self.h, 1.0, xf, axis=0, zi=self.zi)
        # wideband noise from the second difference (removes the slow dither / signal)
        d2 = np.diff(xf, 2, axis=0)
        # white noise of rms sigma gives a second difference x[k+2] - 2 x[k+1] + x[k] of rms sqrt(6) sigma.
        nz = np.std(d2, axis=0) / np.sqrt(6)
        # an invalid ring keeps its running estimate - otherwise average as 0.7 old + 0.3 new.
        self.noise = np.where(invalid, self.noise, 0.7 * self.noise + 0.3 * nz)
        # the block estimate falls back to the running one for an invalid ring.
        self.noise_inst = np.where(invalid, self.noise, nz)
        # keep every decim-th filtered sample - the FIR has attenuated content above the decimated Nyquist frequency.
        return (
            y[::self.cp.decim],
            invalid,
        )
