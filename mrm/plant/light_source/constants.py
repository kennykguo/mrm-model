# Channel directions, published laser limits and random stream identifiers.
from __future__ import annotations

import zlib


# line direction and polarization codes of the line table
DIR_TX = 0      # the line carries this chip's transmit data
DIR_RX = 1      # the line arrives from the far end (receive)
DIRECTIONS = {"tx": DIR_TX, "rx": DIR_RX}
POL_TE = 0
POL_TM = 1
POLS = {"te": POL_TE, "tm": POL_TM}

LIGHTMATTER_2026_CENTER_M = 1310e-9            # printed, LM26-P section 2 - "centered at 1310 nm"
LIGHTMATTER_2026_SPACING_HZ = 400e9            # printed, LM26-P section 2 - 400 GHz grid per direction
LIGHTMATTER_2026_OFFSET_HZ = 200e9             # printed, LM26-P section 2 - the two sets are offset by 200 GHz
LIGHTMATTER_2026_LINES_PER_DIRECTION = 8       # printed, LM26-P section 2 - 2 x 8 lambda
L20_LAMBDAS_M = (1311e-9, 1331e-9)  # printed, BIDI tech brief - L20 at 1311/1331 nm
LASER_ACCURACY_SPEC_HZ = 20e9     # printed, LM26-P section 4 - +-20 GHz required (and achieved)
LASER_ACCURACY_DEMONSTRATED_HZ = 15e9  # printed, YOLE - Guide VLSP "+/- 15 GHz"
LASER_ACCURACY_ROADMAP_HZ = 3e9   # printed, HOTI26 - VLSP 3 GHz frequency accuracy
LASER_DRIFT_24H_M = 0.02e-9       # printed (via textbook REF.laserDriftNm24h, YOLE) - +-0.02 nm over 24 h
LASER_POWER_DRIFT_24H_FRAC = 0.025  # printed (via textbook REF.laserPowerDrift24hPct, YOLE) - +-2.5 % over 24 h
SECONDS_PER_24H = 86400.0         # s in 24 h (the drift bounds are 24 h bounds)
DRIFT_GRID_S_DEFAULT = 1e-3       # design choice - drift interpolation grid (1 ms of scenario time)
LEVY_DEPTH = 44                   # design choice - 2^44 grid steps (557 years at 1 ms) - node ids < 2^45

# counter-RNG slots of the drift draws - the slot is also the row of the Brownian cache w_lo / w_hi (2, L + M)
_SLOT_FREQ = 0
_SLOT_POWER = 1
_SLOT_RIN = 0      # slot of the RIN draws (their own stream)
# "tick" tags of the Stream.VARIATION device draws - fixed hashes, so each kind of draw has its own numbers
_TAG_STATIC = zlib.crc32(b"laser.static_error") & 0x7FFFFFFF   # static frequency error
_TAG_RATE_F = zlib.crc32(b"laser.drift_rate_freq") & 0x7FFFFFFF  # linear frequency drift rate
_TAG_RATE_P = zlib.crc32(b"laser.drift_rate_power") & 0x7FFFFFFF  # linear power drift rate
