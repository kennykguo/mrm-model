# Advance each correlated noise pole and initialize its stationary state.
from __future__ import annotations

from numpy.typing import NDArray
from numba import njit
import numpy as np
from mrm.core import rng
from mrm.plant.sensors.constants import (
    _FL_L00, _FL_L10, _FL_L11, _FL_P00, _FL_P01, _FL_P10, _FL_P11, _FL_S00, _FL_S10, _FL_S11,
)


# advance one channel's J correlated flicker states and return their total sample contribution.
# fx stores each OU value at the last sample instant.
# fc stores its contribution to the previous sample — the window mean for integrate-and-dump, or the RC output.
# each coefficient row contains transition P, noise Cholesky factor L, and stationary-start factor S.
# the update is (x, c) <- P*(x, c) + L*z.
# two standard-normal draws per pole use the same channel, sample tick, and assigned slot.
# axes - C = ten transition and noise coefficients, F = flicker poles.
@njit(cache=True, _nrt=False)
def physics_update_flicker_poles(
    key: np.uint64,  # key = key (1) - counter-based random stream key - type np.uint64
    ring: int,  # ring = n (1) - channel or physical converter index in the random stream - type int scalar
    tick: int,  # tick = k (ticks) - start of the plant interval or noise update edge - type int scalar
    slot0: int,  # slot0 = j_rng (1) - counter offset separating random draws - type int scalar
    coef: NDArray[np.float64],  # coef = F_j (mixed units) - transition, noise and stationary-start coefficients for each flicker pole - type float64 ndarray, shape (F,C)
    fx: NDArray[np.float64],  # fx = x_j (channel units) - instantaneous noise state per pole - type float64 ndarray, shape (F,)
    fc: NDArray[np.float64],  # fc = y_j (channel units) - filtered noise contribution per pole - type float64 ndarray, shape (F,)
) -> (
    float  # return = y (channel units) - sum of the filtered pole contributions - type float scalar
):
    sample_contribution = 0.0
    # each independent pole contributes one component of the detector's low-frequency noise.
    for j in range(coef.shape[0]):
        # two independent normal draws generate the correlated increments of pole and filtered output.
        z1, z2 = rng.helper_normal_pair(key, ring, tick, slot0 + j)
        previous_ou_value = fx[j]
        previous_contribution = fc[j]
        # the first transition-matrix row advances the pole state and adds its correlated noise increment.
        next_ou_value = (
            coef[j, _FL_P00] * previous_ou_value + coef[j, _FL_P01] * previous_contribution + coef[j, _FL_L00] * z1
        )
        # the second transition-matrix row advances the measured contribution with the same first draw and an independent second draw.
        next_contribution = (
            coef[j, _FL_P10] * previous_ou_value + coef[j, _FL_P11] * previous_contribution
            + coef[j, _FL_L10] * z1 + coef[j, _FL_L11] * z2
        )
        fx[j] = next_ou_value
        # retain this filtered contribution as the starting value for the next sample.
        fc[j] = next_contribution
        # sum this pole's measured current contribution with those of the other noise poles.
        sample_contribution += next_contribution
    return sample_contribution


# draw the channel's flicker states from their stationary joint distribution.
# _FL_S* columns store the Cholesky factor.
# initialization uses distinct counter-RNG slots.
# axes - C = ten transition and noise coefficients, F = flicker poles.
@njit(cache=True, _nrt=False)
def assembly_stationary_flicker_state(
    key: np.uint64,  # key = key (1) - counter-based random stream key - type np.uint64
    ring: int,  # ring = n (1) - channel or physical converter index in the random stream - type int scalar
    tick: int,  # tick = k (ticks) - start of the plant interval or noise update edge - type int scalar
    slot0: int,  # slot0 = j_rng (1) - counter offset separating random draws - type int scalar
    coef: NDArray[np.float64],  # coef = F_j (mixed units) - transition, noise and stationary-start coefficients for each flicker pole - type float64 ndarray, shape (F,C)
    fx: NDArray[np.float64],  # fx = x_j (channel units) - instantaneous noise state per pole - type float64 ndarray, shape (F,)
    fc: NDArray[np.float64],  # fc = y_j (channel units) - filtered noise contribution per pole - type float64 ndarray, shape (F,)
) -> (
    None  # return = None - initialize pole and filtered states at their joint stationary distribution - type None
):
    # draw the initial pole state and filtered contribution from their joint stationary distribution.
    for j in range(coef.shape[0]):
        # a separate counter slot gives each pole a reproducible independent draw.
        z1, z2 = rng.helper_normal_pair(key, ring, tick, slot0 + j)
        fx[j] = coef[j, _FL_S00] * z1
        fc[j] = coef[j, _FL_S10] * z1 + coef[j, _FL_S11] * z2
