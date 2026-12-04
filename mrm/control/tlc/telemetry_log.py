"""In-memory log of controller telemetry, one row per core step.

mrm's runner records only Truth fields, never ``controller.telemetry()``, so the adapter keeps its own log;
``tools/tlc_run.py`` saves it into the run directory as ``tlc_telemetry.npz``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


# keep one telemetry row per core step until the run saves them.
class TelemetryLog:
    # start with no rows.
    def __init__(
        self: TelemetryLog,  # self = log (mixed units) - telemetry rows recorded so far - type TelemetryLog
    ) -> None:  # return = None - store empty time and row lists - type None
        self._t: list[float] = []
        self._rows: list[dict[str, np.ndarray]] = []

    # count the recorded rows.
    def __len__(
        self: TelemetryLog,  # self = log (mixed units) - telemetry rows recorded so far - type TelemetryLog
    ) -> int:  # return = S (rows) - number of recorded core steps - type int
        # each row has exactly one time stamp.
        return len(self._t)

    # append one telemetry row and its time, copying each value so later changes do not reach the log.
    # axes - B = worlds, N = rings per world.
    def helper_record_row(
        self: TelemetryLog,  # self = log (mixed units) - telemetry rows recorded so far - type TelemetryLog
        t_s: float,  # t_s = t (s) - simulation time of the row - type float
        telemetry: dict[str, np.ndarray],  # telemetry = row (mixed units) - telemetry values by key, each shape (B, N) - type dict of float ndarray
    ) -> None:  # return = None - append the time and a copy of the row - type None
        self._t.append(float(t_s))
        self._rows.append({k: np.array(v) for k, v in telemetry.items()})

    # stack the rows into one array per key, with the time stamps under t_s.
    # axes - S = recorded rows, B = worlds, N = rings per world.
    def packing_stack_rows(
        self: TelemetryLog,  # self = log (mixed units) - telemetry rows recorded so far - type TelemetryLog
    ) -> dict[str, np.ndarray]:  # return = arrays (mixed units) - t_s with shape (S,) and each first-row key with shape (S, B, N) - type dict of ndarray
        out = {"t_s": np.asarray(self._t, dtype=np.float64)}
        # the first row fixes the keys - every core step reports the same telemetry keys.
        if self._rows:
            out.update({k: np.stack([r[k] for r in self._rows]) for k in self._rows[0]})
        else:
            # before the first row, both the world and ring counts are unknown, so all three state dimensions are zero.
            out["state"] = np.zeros((0, 0, 0))
        return out

    # write the stacked rows as a compressed npz file and return its path.
    def io_save_npz(
        self: TelemetryLog,  # self = log (mixed units) - telemetry rows recorded so far - type TelemetryLog
        path: str | Path,  # path = file (1) - destination npz file - type str or Path
    ) -> Path:  # return = file (1) - path of the written file - type Path
        path = Path(path)
        np.savez_compressed(path, **self.packing_stack_rows())
        return path
