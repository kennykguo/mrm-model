# Format the solved device inputs for ring, die and laser arrays.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mrm.params.realization.properties import RealizeError


@dataclass
class WorldInputs:
    values: dict[str, np.ndarray]
    defaults_used: list[str]

    # Give a device component its own array and record any assumption needed when the preset omits a field.
    def packing_field(
        self: WorldInputs,  # self = inputs (SI units) - solved device fields and their fallback record - type WorldInputs
        path: str,  # path = field (1) - dotted parameter name in the solved device - type str scalar
        shape: tuple[int, int],  # shape = dimensions (1) - world count followed by one, ring count or laser count - type tuple
        default: float | None = None,  # default = fallback (SI units) - value in the field's SI unit when absent - type float | None
        reason: str = "0",  # reason = explanation (1) - human-readable assumption recorded for an absent field - type str scalar
    ) -> (
        np.ndarray  # return = values (SI units) - independent float array, shape equal to the requested world and component dimensions - type np.ndarray
    ):
        # Die-wide values may supply every ring in the same world.
        if path in self.values:
            return np.broadcast_to(self.values[path], shape).astype(float, copy=True)
        # Some inputs are indispensable to the component's equations.
        if default is None:
            raise RealizeError(f"{path} is required")
        self.defaults_used.append(f"{path}: absent -> {reason}")
        return np.full(shape, default, dtype=float)
