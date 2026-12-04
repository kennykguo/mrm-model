"""Phase 1 stand-in for the TLC core, with the source core's interface (``thermal_control/tlc/controller.py``).

It holds the warm-start command and adds the source's per-ring dither tones, so the adapter, the schedule, the
telemetry and the report can be built and tested end to end before the real core arrives (Phase 2).

Interface shared with the real core, per world:

- ``assembly_warm_start_state(u0)`` / ``assembly_cold_start_state()``: start locked at power fractions u0 (N,), or
  acquire;
- ``helper_first_heater_plan(t0) -> seq``: the heater samples (n_out, N) of the first block, from the start state
  (the source driver's ``out.produce(u_cmd, 0, ...)`` before its loop);
- ``helper_plan_next_block(pd, t_block_start) -> seq``: consume one block of PD levels (K, N) whose first sample is
  at ``t_block_start`` and return the heater power fractions (n_out, N) for the NEXT block, as the source does;
- ``helper_force_fault()``: switch to the fallback;
- ``last``: the source's telemetry dict (delta_hat and sigma in GHz, rate_hat in GHz/s, modes, u, amp in GHz,
  squelch, fault, eff).
"""
from __future__ import annotations

import numpy as np

#: ECE496 B1 tone plan (thermal_control/params.py, ControllerParams.tone_freqs): collision-free for 4 rings
SOURCE_TONES_HZ = (2.0e3, 3.0e3, 3.5e3, 4.5e3)
MODE_ACQUIRE = 1        # thermal_control/tlc/common.py, Mode
MODE_TRACK = 2


class StubCore:
    """Hold plus dither: seq = clip(u_hold + dither_amp_u sin(2 pi f_i t), 0, 1)."""

    # set up one world's stub core at zero hold, with one dither tone per ring.
    def __init__(
        self: StubCore,  # self = core (1) - hold-plus-dither stand-in for one world's TLC core - type StubCore
        n_rings: int,  # n_rings = N (1) - rings in the world - type int
        *,
        ts: float,  # ts = T_s (s) - core block period - type float
        n_out: int,  # n_out = n_out (samples) - heater output samples per core block - type int
        dither_amp_u: float = 0.0,  # dither_amp_u = a (1) - dither amplitude as a heater power fraction, 0 for no dither - type float
        tone_freqs: tuple[float, ...] = SOURCE_TONES_HZ,  # tone_freqs = f_i (Hz) - dither tone of each ring, used for the first N entries - type tuple of float
    ) -> None:  # return = None - raises ValueError when dither is on and there are fewer tones than rings - type None
        # a dithered ring without its own tone would share another ring's lock-in line.
        if dither_amp_u > 0 and n_rings > len(tone_freqs):
            raise ValueError(f"StubCore: the tone plan has {len(tone_freqs)} tones for {n_rings} rings; an "
                             f"{n_rings}-ring tone plan is Phase 3 work, so run the stub with dither_amp_u = 0")
        self.n, self.ts, self.n_out = int(n_rings), float(ts), int(n_out)
        self.amp = float(dither_amp_u)
        # rings beyond the tone plan keep a zero tone, which only happens without dither.
        self.freqs = np.zeros(self.n)
        self.freqs[:min(self.n, len(tone_freqs))] = tone_freqs[:self.n]
        self.u_hold = np.zeros(self.n)
        self.modes = np.zeros(self.n, dtype=np.int64)
        self.last = self._helper_core_telemetry(self.u_hold)

    # start locked - hold the given power fractions and report tracking.
    # axes - N = rings in the world.
    def assembly_warm_start_state(
        self: StubCore,  # self = core (1) - hold-plus-dither stand-in for one world's TLC core - type StubCore
        u0: np.ndarray,  # u0 = u_0 (1) - heater power fraction of each ring at the start, shape (N,) - type float ndarray
    ) -> None:  # return = None - store a copy of u0 as the hold and set every mode to track - type None
        self.u_hold = np.array(u0, dtype=np.float64)
        self.modes = np.full(self.n, MODE_TRACK, dtype=np.int64)

    # start unlocked - hold zero power and report acquisition.
    def assembly_cold_start_state(
        self: StubCore,  # self = core (1) - hold-plus-dither stand-in for one world's TLC core - type StubCore
    ) -> None:  # return = None - zero the hold and set every mode to acquire - type None
        self.u_hold = np.zeros(self.n)
        self.modes = np.full(self.n, MODE_ACQUIRE, dtype=np.int64)

    # refuse a forced fault - the stub has no fallback to switch to.
    def helper_force_fault(
        self: StubCore,  # self = core (1) - hold-plus-dither stand-in for one world's TLC core - type StubCore
    ) -> None:  # return = None - always raises NotImplementedError - type None
        raise NotImplementedError("the stub core has no fallback; use core = faithful")

    # heater power fractions of the block [t_start, t_start + ts), planned from the start state.
    # the adapter calls it with t0 for the first block, before any PD block was consumed.
    # axes - N = rings in the world.
    def helper_first_heater_plan(
        self: StubCore,  # self = core (1) - hold-plus-dither stand-in for one world's TLC core - type StubCore
        t_start: float,  # t_start = t_0 (s) - time of the block's first heater sample - type float
    ) -> np.ndarray:  # return = seq (1) - heater power fraction of each output sample and ring, shape (n_out, N) - type float64 ndarray
        # output samples are spaced ts / n_out apart from t_start.
        t = t_start + np.arange(self.n_out) * self.ts / self.n_out
        # hold plus dither - u_hold + a sin(2 pi f_i t) for each sample time and ring.
        seq = self.u_hold[None, :] + self.amp * np.sin(2 * np.pi * self.freqs[None, :] * t[:, None])
        # a power fraction outside [0, 1] is unreachable, so the plan is clipped to it.
        return np.clip(seq, 0.0, 1.0)

    # consume one PD block and return the heater plan of the next block, as the source core does.
    # axes - K = PD samples in the block, N = rings in the world.
    def helper_plan_next_block(
        self: StubCore,  # self = core (1) - hold-plus-dither stand-in for one world's TLC core - type StubCore
        pd: np.ndarray,  # pd = y (PD level) - monitor levels of the block, shape (K, N); the stub ignores them - type float ndarray
        t_block_start: float,  # t_block_start = t_k (s) - time of the block's first PD sample - type float
    ) -> np.ndarray:  # return = seq (1) - heater power fraction of each output sample and ring of the next block, shape (n_out, N) - type float64 ndarray
        # the stub never leaves its start state, so the next block, one period ts later, is planned from it too.
        seq = self.helper_first_heater_plan(t_block_start + self.ts)
        self.last = self._helper_core_telemetry(seq[-1])
        return seq

    # telemetry in the source core's format - zero estimates, the current modes and the given command.
    # axes - N = rings in the world.
    def _helper_core_telemetry(
        self: StubCore,  # self = core (1) - hold-plus-dither stand-in for one world's TLC core - type StubCore
        u: np.ndarray,  # u = u (1) - last heater power fraction of each ring, shape (N,) - type float ndarray
    ) -> dict:  # return = last (mixed units) - source telemetry keys, each a per-ring value of length N or a fault flag - type dict
        # the stub estimates nothing, so detuning, rate, sigma and amplitude are reported as zero.
        z = np.zeros(self.n)
        return dict(delta_hat=z, rate_hat=z, sigma=z, modes=self.modes.copy(), u=np.array(u), amp=z,
                    squelch=np.zeros(self.n, dtype=bool), fault=False, eff=np.ones(self.n))
