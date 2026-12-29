# Convert optical modulation and receiver noise into bit-error and threshold probabilities.
from __future__ import annotations

from scipy.special import erfcinv
import math
from numba import njit
from mrm.plant.traffic.constants import (
    _SQRT2,
)


# BER, sampler
# return the Gaussian Q value for a target BER strictly between zero and 0.5.
# Q = sqrt(2)*erfcinv(2*ber).
# Q at BER 1e-9 is about 5.998.
# receiver assumptions Units - W, s, bits (int64 counts).
# Gaussian, thermal-noise-limited receiver - Q is linear in OMA -
# BER = 0.5*erfc(Q/sqrt(2)), with Q=Q_ref*OMA_rx/OMA_sens.
# Q_ref = sqrt(2)*erfcinv(2*BER_ref), and OMA_rx=OMA_tx*10^(-link_loss/10).
# OMA_sens (W) is receiver sensitivity at BER_ref, and link_loss uses dB.
# the LIGHTMATTER_2026 read-off at BER_ref=1e-9 spans -14.0 to -12.8 dBm OMA across lanes.
# the textbook stores these values in REF.rxSensLightmatter2026DbmOma.
# a re-read gives -14.7 to -12.5 dBm OMA - see docs/research/01_LIGHTMATTER_PUBLIC.md.
# the sensitivity was measured at 56 Gb/s PRBS9 (docs/research/01) - using it at 50 Gb/s is slightly pessimistic.
def physics_gaussian_margin_from_ber(
    ber: float,  # ber = BER (1) - bit error probability - type float scalar
) -> (
    float  # return = Q (1) - Gaussian receiver decision margin - type float scalar
):

    # a finite positive Gaussian decision margin requires an error probability between zero and one half.
    if not 0.0 < ber < 0.5:
        raise ValueError("ber must be in (0, 0.5)")
    # invert the Gaussian tail probability to obtain the required decision margin.
    return float(math.sqrt(2.0) * erfcinv(2.0 * ber))


# return lane BER from received OMA in W and a Gaussian receiver model.
# Q = q_ref*oma_rx_w/oma_sens_w.
# BER = 0.5*erfc(Q/sqrt(2)), bounded below by ber_floor.
# non-positive OMA or sensitivity gives 0.5.
# the model assumes thermal-noise-limited reception.
@njit(cache=True, _nrt=False)
def physics_receiver_bit_error_probability(
    oma_rx_w: float,  # oma_rx_w = OMA_rx (W) - received optical modulation amplitude - type float scalar
    oma_sens_w: float,  # oma_sens_w = OMA_sens (W) - receiver sensitivity at the reference error probability - type float scalar
    q_ref: float,  # q_ref = Q_ref (1) - Gaussian decision margin at reference sensitivity - type float scalar
    ber_floor: float,  # ber_floor = BER_min (1) - minimum modeled receiver error probability - type float scalar
) -> (
    float  # return = BER (1) - bit error probability - type float scalar
):
    # an unusable signal or sensitivity gives the random-guess error probability.
    if not (oma_rx_w > 0.0) or not (oma_sens_w > 0.0):
        return 0.5
    # scale the reference decision margin by received modulation amplitude relative to sensitivity.
    # q is the receiver decision margin measured in standard deviations.
    q = q_ref * oma_rx_w / oma_sens_w
    # ber is the one-sided Gaussian tail beyond q standard deviations.
    ber = 0.5 * math.erfc(q / _SQRT2)
    # the empirical error floor bounds how much improvement extra optical power can predict.
    return ber if ber > ber_floor else ber_floor


# return the probability that a rounded monitor code is greater than thr.
# mu and sig are the unrounded level's mean and RMS noise in codes.
# the decision edge is thr + 0.5.
# with zero noise, compare the mean directly with that edge.
@njit(cache=True, _nrt=False)
def physics_monitor_threshold_probability(
    mu: float,  # mu = mu (codes) - mean unrounded monitor reading - type float scalar
    sig: float,  # sig = sigma (codes) - RMS noise of the unrounded monitor reading - type float scalar
    thr: float,  # thr = c_thr (codes) - threshold applied to rounded monitor codes - type float scalar
) -> (
    float  # return = physics_monitor_threshold_probability (1) - probability of a rounded code exceeding the threshold - type float scalar
):
    # rounding shifts the boundary for a strictly greater integer code by half a code.
    edge = thr + 0.5
    # a noisy reading crosses the boundary with a Gaussian upper-tail probability.
    if sig > 0.0:
        # normalize the threshold distance by the RMS noise before evaluating the tail.
        return 0.5 * math.erfc((edge - mu) / (sig * _SQRT2))
    # without noise the outcome depends only on which side of the rounding edge the mean occupies.
    return 1.0 if mu >= edge else 0.0
