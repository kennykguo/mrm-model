# Traffic modes, receiver reference values and random-stream slots.
from __future__ import annotations

import math


# pattern modes of fidelity.pattern_noise (see the module comments)
PATTERN_OFF = 0        # n1 = round(rho n) - the optics sees the scenario density exactly
PATTERN_BINOMIAL = 1   # n1 ~ Binomial(n, rho) per tick
PATTERN_PRBS = 2       # the exact PRBS-k ones count (tabulated k), else binomial
# schema enum order of fidelity.pattern_noise (= mrm.params.realize FidelityFlags.pattern_noise index)
PATTERN_NAMES = ("off", "binomial", "prbs7", "prbs9", "prbs15", "prbs23", "prbs31")
# ITU-T O.150 PRBS polynomials x^k + x^t + 1 (printed in the standard) - k -> t
PRBS_TAPS = {7: 6, 9: 5, 15: 14, 23: 18, 31: 28}
PRBS_TABLE_MAX_K = 23        # design choice - 2^23 bits = 1 MB packed - prbs31 would need 256 MB

BER_REF_LIGHTMATTER_2026 = 1e-9           # printed, LIGHTMATTER_2026 sensitivity curves are read at BER 1e-9 (LM26-P Fig. 2(b))
LIGHTMATTER_2026_RX_SENS_OMA_DBM = {"best": -14.0, "worst": -12.8}          # read-off, textbook REF.rxSensLightmatter2026DbmOma
LIGHTMATTER_2026_RX_SENS_OMA_DBM_REREAD = {"best": -14.7, "worst": -12.5}   # read-off, re-read in docs/research/01 (+-0.3 dB)
LIGHTMATTER_2026_LINK_LOSS_DB = 3.0       # printed, LM26-P section 3.1 - ~3 dB chip-to-chip (6 connectors, 1 km SMF28)
ERROR_COUNT_PERIOD_S_LIGHTMATTER_2026 = 2.0  # printed, LIGHTMATTER_2026 BER sampled every 2 s (LM26-P Fig. 3(b))
BITSTAT_WINDOW_BITS_DEFAULT = 64  # assumed - inside the 16-128 bits of Sun et al.

# counter-RNG slots
_SLOT_PATTERN = 0       # Stream.PATTERN - the ones count of a tick
SLOT_PRBS_PHASE = 1     # Stream.PATTERN, tick 0 - the PRBS start phase of a lane (public - mrm.plant.bank.initial_state.assembly_reset_device_state draws it too)
_SLOT_BS_N1 = 1         # Stream.DATAPATH - the ones in a bit-statistics window (when not exact)
_SLOT_BS_A1 = 2         # Stream.DATAPATH - '1' bits read above the threshold
_SLOT_BS_A0 = 3         # Stream.DATAPATH - '0' bits read above the threshold
_SLOT_ERR = 4           # Stream.DATAPATH - the Poisson error count of a counting period
_SQRT2 = math.sqrt(2.0)
