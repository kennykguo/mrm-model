# Vendored from msilve160/ECE496_project@ae9556b, thermal_control/tlc/b9_diagnostics.py (Apache-2.0, see LICENSE).
# Changes from the source are listed in mrm/control/tlc/core/README.md.
"""B9 Diagnostics."""
from __future__ import annotations

from collections import deque

import numpy as np


class B9Diagnostics:
    # size the rolling status buffer and start empty alarm and snapshot lists.
    def __init__(
        self: B9Diagnostics,  # self = diagnostics (mixed units) - rolling status history with alarm records - type B9Diagnostics
        rate_hz: float = 100,  # rate_hz = f_status (Hz) - rate at which the controller records status entries - type float
        history_s: float = 10.0,  # history_s = T_history (s) - span of status history kept for each alarm snapshot - type float
    ) -> None:  # return = None - the buffer and lists are initialized in place - type None
        # the buffer holds rate times span entries, dropping the oldest first.
        self.buf = deque(maxlen=int(rate_hz * history_s))
        self.alarms = []
        self.snapshots = []

    # axes - N = rings.
    # append one status entry with copies of the per-ring arrays.
    def helper_record_status(
        self: B9Diagnostics,  # self = diagnostics (mixed units) - rolling status history with alarm records - type B9Diagnostics
        t: float,  # t = t (s) - controller time of this entry - type float
        modes: np.ndarray,  # modes = mode (1) - supervisor mode code of each ring, shape (N,) - type int ndarray
        err: np.ndarray,  # err = e (GHz) - estimated detuning minus target of each ring, shape (N,) - type float ndarray
        u: np.ndarray,  # u = u (1) - heater command of each ring as a fraction of full scale, shape (N,) - type float ndarray
    ) -> None:  # return = None - the entry is appended to the rolling buffer - type None
        self.buf.append((t, modes.copy(), err.copy(), u.copy()))

    # log an alarm with a snapshot of the status history that preceded it.
    def helper_record_alarm(
        self: B9Diagnostics,  # self = diagnostics (mixed units) - rolling status history with alarm records - type B9Diagnostics
        t: float,  # t = t (s) - controller time of the alarm - type float
        ring: int,  # ring = i (1) - ring index, or -1 for a controller-wide alarm - type int
        kind: str,  # kind = alarm name (1) - event label such as locked, loss_of_lock or fallback - type str
    ) -> None:  # return = None - the alarm and its history snapshot are appended - type None
        self.alarms.append((t, ring, kind))
        self.snapshots.append(list(self.buf))
