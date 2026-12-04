# Vendored from msilve160/ECE496_project@ae9556b, thermal_control/tlc/b3_lockin.py (Apache-2.0, see LICENSE).
# Changes from the source are listed in mrm/control/tlc/core/README.md.
"""B3 Digital lock-in demodulator (fundamental and 2nd harmonic, all tones)."""
from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import NDArray

from .params import ControllerParams


# B3 - sliding-window lock-in of every ring's monitor signal at every dither tone and its second harmonic.
class B3LockIn:
    # size the sample and validity buffers to one lock-in window and store the tone angular frequencies.
    def __init__(
        self: B3LockIn,  # self = lock-in (FS) - sliding window of conditioned monitor samples - type B3LockIn
        cp: ControllerParams,  # cp = settings (mixed units) - controller settings, using n_rings, lockin_window, ts and tone_freqs - type ControllerParams
        out_delay: float,  # out_delay = tau_out (s) - delay of the applied dither behind its sample times - type float
        fs_dec: float,  # fs_dec = f_dec (S/s) - sample rate of the decimated monitor signal - type float
    ) -> None:  # return = None - stores empty buffers and the tone angular frequencies on self - type None
        self.N = cp.n_rings
        self.cp = cp
        # the window holds lockin_window seconds of decimated samples.
        self.nwin = int(round(cp.lockin_window * fs_dec))
        self.buf = deque(maxlen=self.nwin)
        self.tbuf = deque(maxlen=self.nwin)
        # one validity flag array per control update inside the window.
        self.vbuf = deque(maxlen=int(round(cp.lockin_window / cp.ts)))
        # omega = 2 pi f for each dither tone, in rad/s.
        self.w = 2 * np.pi * np.array(cp.tone_freqs)
        self.out_delay = out_delay

    # add one control update's decimated samples, their times and validity flags to the sliding window.
    # axes - K = decimated samples in this update, N = rings in the row
    def helper_queue_lockin_samples(
        self: B3LockIn,  # self = lock-in (FS) - sliding window of conditioned monitor samples - type B3LockIn
        y: np.ndarray,  # y = y (FS) - conditioned monitor samples of this update - type float ndarray, shape (K, N)
        t: np.ndarray,  # t = t (s) - sample times corrected for the FIR delay - type float ndarray, shape (K,)
        invalid: np.ndarray,  # invalid = invalid (1) - True for a ring whose block was invalid - type bool ndarray, shape (N,)
    ) -> None:  # return = None - appends to the buffers and counts the samples received - type None
        # queue samples one at a time so the deque drops the oldest beyond one window.
        for k in range(y.shape[0]):
            self.buf.append(y[k])
            self.tbuf.append(t[k])
        # n_pushed counts every sample received since construction.
        self.n_pushed = getattr(self, "n_pushed", 0) + y.shape[0]
        self.vbuf.append(invalid)

    # demodulate the window at every tone and at each ring's own second harmonic, projected on the expected phase.
    # axes - N = rings in the row, which equals the number of tones
    def physics_demodulate_lockin_tones(
        self: B3LockIn,  # self = lock-in (FS) - sliding window of conditioned monitor samples - type B3LockIn
        h_complex: np.ndarray,  # h_complex = H (GHz) - complex detuning of ring i per unit command of tone j - type complex ndarray, shape (N, N)
    ) -> tuple[
        NDArray[np.float64],  # y0 = y_0 (FS) - window-mean monitor level of each ring - type float64 ndarray, shape (N,)
        NDArray[np.float64],  # y1 = y_1 (FS) - own-tone fundamental amplitude in phase with arg H_ii - type float64 ndarray, shape (N,)
        NDArray[np.float64],  # y2 = y_2 (FS) - own-tone second-harmonic amplitude in phase with 2 arg H_ii - type float64 ndarray, shape (N,)
        NDArray[np.float64],  # y1_all = Y_1 (FS) - fundamental of ring i at tone j in phase with arg H_ij - type float64 ndarray, shape (N, N)
        NDArray[np.bool_],  # valid = valid (1) - True for a full, flag-free window with y_0 above 0.01 - type bool ndarray, shape (N,)
    ]:
        x = np.array(self.buf)                       # x is the (n, 4) sample window
        # t is the time the applied dither had at each sample, shifted by the output delay.
        t = np.array(self.tbuf) - self.out_delay
        # tone phase omega t at every sample, (n, 4 tones).
        ph = self.w[None, :] * t[:, None]
        # first harmonic references cos(omega t) and sin(omega t).
        c1, s1 = np.cos(ph), np.sin(ph)
        # second harmonic references cos(2 omega t) and sin(2 omega t).
        c2, s2 = np.cos(2 * ph), np.sin(2 * ph)
        # Hann window: suppresses leakage of slow detuning trends into the tone bins
        n = x.shape[0]                               # n is the number of samples in the window
        # rebuild the window only when the buffer length changes.
        if getattr(self, "_win", None) is None or len(self._win) != n:
            # use a rectangular window when Hann is ablated, else Hann without its two zero end points.
            self._win = np.ones(n) if getattr(self, "rect", False) else np.hanning(n + 2)[1:-1]
            # normalize to unit sum so the weighted sum is a mean.
            self._win /= self._win.sum()
        xw = x * self._win[:, None]                  # window-weighted samples
        # y0 is the weighted mean monitor level.
        y0 = xw.sum(0)
        # with unit-sum weights, 2 sum(w x cos) and 2 sum(w x sin) give the quadrature amplitudes [ring, tone].
        i1 = 2 * xw.T @ c1                           # fundamental in-phase amplitude [ring, tone]
        q1 = 2 * xw.T @ s1                           # fundamental quadrature amplitude [ring, tone]
        i2 = 2 * xw.T @ c2                           # second-harmonic in-phase amplitude [ring, tone]
        q2 = 2 * xw.T @ s2                           # second-harmonic quadrature amplitude [ring, tone]
        # project on the expected phase: wobble ~ |H| cos(w t + arg H)
        phi = np.angle(h_complex)                    # [ring, tone]
        # A cos(omega t + phi) has i = A cos phi and q = -A sin phi, so i cos phi - q sin phi = A.
        y1_all = i1 * np.cos(phi) - q1 * np.sin(phi)
        own = np.arange(self.N)
        y1 = y1_all[own, own]
        # the second harmonic of the own tone carries twice the fundamental phase.
        p2 = 2 * phi[own, own]
        # project the second harmonic the same way, at phase 2 arg H_ii.
        y2 = i2[own, own] * np.cos(p2) - q2[own, own] * np.sin(p2)
        self.n_pushed = getattr(self, "n_pushed", 0)
        # valid needs no flagged block in the window and at least 1.5 windows of samples received.
        valid = ~np.any(np.array(self.vbuf), axis=0) & (self.n_pushed >= int(1.5 * self.nwin))
        valid &= y0 > 0.01                           # below 1 % of full scale, y_0 is too small to normalize the tones
        # i - j q = A exp(j phi), the complex amplitude of the own tone.
        self.own_iq = i1[own, own] - 1j * q1[own, own]
        # the controller reads all five lock-in outputs each update.
        return (
            y0,
            y1,
            y2,
            y1_all,
            valid,
        )
