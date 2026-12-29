# Source laws, bias conventions, physical bounds and status flags.
from __future__ import annotations

import numpy as np


# enums and flags
# driver laws - uncertainty.heater.driver_mode selects the electrical source model
LAW_VOLTAGE = 0   # V = u * V_FS


LAW_CURRENT = 1   # I = u * I_FS


LAW_POWER = 2     # P = u * P_FS (regulated power)


DRIVER_LAWS = {"voltage": LAW_VOLTAGE, "current": LAW_CURRENT, "power": LAW_POWER}


# data-level placement relative to bias - preset key driver.level_convention
LEVELS_CENTERED = 0   # V_lo,hi = V_bias -+ Vpp/2 (so the low level V_bias - Vpp/2 can reach forward bias)


LEVELS_ONE_SIDED = 1  # V_lo = V_bias - Vpp, V_hi = V_bias (DC on one terminal, rail-to-rail driver on the other)


LEVEL_MODES = {"centered": LEVELS_CENTERED, "one_sided": LEVELS_ONE_SIDED}


# status flags, OR-ed into an int8 bitfield per ring and tick
FLAG_COMPLIANCE = 1    # driver output hit its compliance voltage


FLAG_SUPPLY = 2        # array heater supply limit scaled this world's heaters down


FLAG_RUNAWAY = 4       # current-drive runaway guard when I^2*R0*alpha*g >= 1


FLAG_FORWARD_CLIP = 8  # an NRZ level was clamped at the forward-bias floor of the junction grid


FLAG_GRID_CLIP = 16    # a junction lookup fell outside the table and was held at the end value


# hardware constants (provenance stated)
LIGHTMATTER_2026_BIAS_V_MIN = 1.0         # printed (axis), LIGHTMATTER_2026 - LM26-S slide 9 / HC slide 16 bias axis 1.0 to 3.75 V


LIGHTMATTER_2026_BIAS_V_MAX = 3.75        # printed (axis), same source


JUNCTION_GRID_V_MIN = -0.5   # contract (docs/reference/ARCHITECTURE.md, 5.4 "Data diode") - the grid spans -0.5 V (forward)


JUNCTION_GRID_V_MAX = 4.0    # ... to 4.0 V reverse


_NEVER = -(1 << 62)  # "last update" tick before any update - makes the first register write always pass


# unsigned-index cast for the per-tick table lookups.
# numba adds a negative-index wraparound (a compare and a select) to every access with a signed index that it cannot prove non-negative - an unsigned index has none.
# every index cast with _as_unsigned_array_index here is non-negative by construction, so the values are the same, bit for bit.
_as_unsigned_array_index = np.uint64
