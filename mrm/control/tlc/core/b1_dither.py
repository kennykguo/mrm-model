# Vendored from msilve160/ECE496_project@ae9556b, thermal_control/tlc/b1_dither.py (Apache-2.0, see LICENSE).
# Changes from the source are listed in mrm/control/tlc/core/README.md.
"""B1 Dither tones."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .params import ControllerParams
from .common import Mode


K_HARM = (1, 3, 5, 7, 9)       # harmonics of a square dither that the estimator models


# B1 - one dither tone per ring heater, as a sine or a slew-limited sampled pattern, with a scheduled amplitude.
class B1Dither:
    # store the tone frequencies, the edge slew limit and, for a sampled pattern, an initial one-period table per tone.
    def __init__(
        self: B1Dither,  # self = dither (mixed units) - tone frequencies, wave tables and scheduled amplitudes - type B1Dither
        cp: ControllerParams,  # cp = settings (mixed units) - controller settings, using n_rings, tone_freqs, dither_shape, out_rate and the dither amplitudes - type ControllerParams
    ) -> None:  # return = None - stores the tone tables and amplitude state on self - type None
        self.N = cp.n_rings
        self.cp = cp
        self.f = np.array(cp.tone_freqs)
        # omega = 2 pi f for each tone, in rad/s.
        self.w = 2 * np.pi * self.f
        self.square = cp.dither_shape != "sine"      # True for every sampled-pattern shape
        # fundamental amplitude of a unit-peak waveform: 1 (sine), 4/pi (square)
        self.fund = np.full(self.N, 4 / np.pi) if self.square else np.ones(self.N)
        # R19 allows 10 % of full scale per ms - dither edges may use 0.35 of that per output sample,
        # the rest is left to the base command, so a square wave of large amplitude has ramped edges (trapezoid)
        self.edge_step = 0.35 * 0.10 / 1e-3 / cp.out_rate
        self.b = np.zeros((len(K_HARM), self.N), complex)     # harmonic coefficients of the actual wave
        self._built = np.zeros(self.N)
        self.phi1 = np.zeros(self.N)                          # phase of the fundamental (ramp delay), rad
        # a sampled pattern needs one table per tone, built now so b, phi1 and fund exist before the first schedule.
        if self.square:
            # one period spans out_rate / f output samples, rounded to a whole number.
            self.n_per = np.rint(cp.out_rate / self.f).astype(int)
            self.pat = [np.zeros(n) for n in self.n_per]
            # build every table for a 1e-3 full-scale command.
            self._physics_dither_pattern_harmonics(np.ones(self.N) * 1e-3, force=True)
        self.amp_ghz = np.full(self.N, cp.dither_nominal)     # scheduled fundamental detuning amplitude
        self.cmd_amp = np.zeros(self.N)                       # peak command (fraction of FS)

    # schedule the fundamental detuning amplitude between dither_min and dither_max from the estimator uncertainty (proposal B1).
    # axes - N = rings in the row
    def physics_schedule_dither_amplitude(
        self: B1Dither,  # self = dither (mixed units) - tone frequencies, wave tables and scheduled amplitudes - type B1Dither
        sigma_delta: np.ndarray | None,  # sigma_delta = sigma_delta (GHz) - estimator standard deviation of each detuning, unused when fixed is given - type float ndarray, shape (N,), or None
        modes: np.ndarray | None,  # modes = modes (1) - supervisor mode of each ring, unused when fixed is given - type Mode ndarray, shape (N,), or None
        fixed: float | None = None,  # fixed = a_fixed (GHz) - amplitude applied to every ring, or None to follow the schedule - type float or None
    ) -> None:  # return = None - stores the scheduled amplitude in amp_ghz - type None
        cp = self.cp
        # a fixed amplitude replaces the schedule for every ring.
        if fixed is not None:
            a = np.full(self.N, fixed)                # a is the scheduled amplitude in GHz
        else:
            # a_new = 0.3 + 0.5 sigma_delta GHz, clipped to [dither_min, dither_max].
            a_new = np.clip(0.3 + 0.5 * sigma_delta, cp.dither_min, cp.dither_max)
            # slow schedule: amplitude changes inside a lock-in window would smear the tone bins
            a = self.amp_ghz + 0.01 * (a_new - self.amp_ghz)
            # acquiring and reacquiring rings dither at dither_max.
            a = np.where((modes == Mode.ACQUIRE) | (modes == Mode.REACQUIRE), cp.dither_max, a)
        self.amp_ghz = a

    # convert the scheduled detuning amplitude to a peak heater command and refresh a sampled pattern's tables.
    # axes - N = rings in the row
    def physics_dither_command_amplitude(
        self: B1Dither,  # self = dither (mixed units) - tone frequencies, wave tables and scheduled amplitudes - type B1Dither
        h_own_abs: np.ndarray,  # h_own_abs = abs(H_ii) (GHz) - own-tone detuning amplitude per unit heater command - type float ndarray, shape (N,)
        theta: np.ndarray,  # theta = theta (1) - dither gain relative to the model - type float ndarray, shape (N,)
    ) -> None:  # return = None - stores the peak command in cmd_amp and may rebuild the wave tables - type None
        # the peak command whose fundamental gives amp_ghz is a / (fund * abs(H_ii) * theta).
        self.cmd_amp = self.amp_ghz / (self.fund * h_own_abs * theta)
        # only a sampled pattern has tables to rebuild.
        if self.square:
            # fixed wave shape for the largest scheduled amplitude: the edges then never exceed the
            # slew budget at smaller amplitudes, and the harmonic content only rescales
            self._physics_dither_pattern_harmonics(self.cp.dither_max / (0.7 * h_own_abs * theta))   # fund assumed >= 0.7, no feedback

    # Periodic one-period pattern (unit peak) per tone: sign(cos) with edges slew-limited to
    # edge_step, and its harmonic coefficients b[k] (wave = Re sum_k cmd * b_k e^{jk w (t - Ts/2)},
    # b_1 real positive, so the delay of the ramps is absorbed in the phase of the harmonics).
    # axes - N = rings in the row
    def _physics_dither_pattern_harmonics(
        self: B1Dither,  # self = dither (mixed units) - tone frequencies, wave tables and scheduled amplitudes - type B1Dither
        cmd_amp: np.ndarray,  # cmd_amp = c (FS) - peak command the tables are shaped for - type float ndarray, shape (N,)
        force: bool = False,  # force = force (1) - rebuild every table even if the command changed by under 10 % - type bool
    ) -> None:  # return = None - stores pat, b, phi1, fund and the built command on self - type None
        # each tone has its own period and command, so build its table separately.
        for i in range(self.N):
            c = max(cmd_amp[i], 1e-9)                # c is the peak command, kept positive
            # keep a table whose command changed by under 10 % unless a rebuild is forced.
            if not force and abs(c - self._built[i]) < 0.10 * self._built[i]:
                continue
            self._built[i] = c
            n = self.n_per[i]                        # n is the number of output samples per period
            # cs = cos(2 pi m / n), offset by 1e-6 rad so no sample sits exactly on a zero crossing.
            cs = np.cos(2 * np.pi * np.arange(n) / n + 1e-6)
            shape = self.cp.dither_shape
            # square - the sign of the cosine.
            if shape == "square":
                tgt = np.where(cs >= 0, 1.0, -1.0)
            elif shape == "triangle":                    # constant slope: best use of the slew budget
                # ph is the phase in cycles, wrapped to [-0.5, 0.5).
                ph = (np.arange(n) / n + 0.5) % 1.0 - 0.5
                # triangle peaking at +1 at zero phase and reaching -1 at half a cycle.
                tgt = 1.0 - 4.0 * np.abs(ph)
            elif shape == "three":                       # +1 / 0 / -1: no 3rd harmonic
                tgt = np.where(cs > 0.5, 1.0, np.where(cs < -0.5, -1.0, 0.0))
            else:                                        # "qsine": sine rounded to 5 levels
                # round 2 cos to an integer, then halve, for levels -1, -0.5, 0, 0.5, 1.
                tgt = np.round(2 * cs) / 2
            # lim is the largest unit-peak change per sample allowed by edge_step at command c.
            lim = self.edge_step / c
            # x is the slew-limited pattern, and v is its running value, started at the last target sample.
            x, v = np.empty(n), tgt[-1]
            # two passes over the period let the running value reach its periodic steady state.
            for rep in range(2):
                # follow the target with steps no larger than lim.
                for m in range(n):
                    # move v toward the target by at most lim.
                    v = v + np.clip(tgt[m] - v, -lim, lim)
                    x[m] = v
            self.pat[i] = x
            # Fourier coefficient of each modelled harmonic, including the zero-order hold of each sample.
            for r, k in enumerate(K_HARM):
                th = 2 * np.pi * k / n                   # th is harmonic k's phase advance per sample, rad
                # z = (2/n) sum x[m] e^{-j th m} * sinc(th / 2 pi), the held harmonic amplitude.
                z = (2.0 / n) * np.sum(x * np.exp(-1j * th * np.arange(n))) * np.sinc(th / 2 / np.pi)
                self.b[r, i] = z
            b1 = self.b[0, i]
            # phi1 is the fundamental phase, the delay the ramped edges add.
            self.phi1[i] = np.angle(b1)
            # rotate harmonic k by -k phi1 so b_1 is real and positive.
            for r, k in enumerate(K_HARM):
                # a time shift moves harmonic k by k times the fundamental phase.
                self.b[r, i] *= np.exp(-1j * k * np.angle(b1))
            # fund is the fundamental amplitude of the unit-peak pattern.
            self.fund[i] = abs(b1)

    # Dither commands at output sample times t (n,) -> (n, 4). The square wave is what an NCO
    # phase accumulator plus a sign bit gives on an FPGA: sign(cos) at the 10 us sample instants.
    # axes - S = output samples, N = rings in the row
    def physics_dither_command_samples(
        self: B1Dither,  # self = dither (mixed units) - tone frequencies, wave tables and scheduled amplitudes - type B1Dither
        t: np.ndarray,  # t = t (s) - output sample times - type float ndarray, shape (S,)
    ) -> NDArray[np.float64]:  # return = u_d (FS) - dither command of each ring at each sample - type float64 ndarray, shape (S, N)
        # a sampled pattern is read at each sample's index within its period.
        if self.square:
            # idx is the output sample number t * out_rate.
            idx = np.rint(t * self.cp.out_rate).astype(np.int64)
            wave = np.stack([self.pat[i][idx % self.n_per[i]] for i in range(self.N)], axis=1)
        else:
            # a sine is evaluated directly as cos(omega t).
            wave = np.cos(self.w[None, :] * t[:, None])
        # scale the unit-peak wave by each ring's peak command.
        return self.cmd_amp[None, :] * wave
