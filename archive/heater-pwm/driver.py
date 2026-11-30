"""Retired coarse heater DAC and clocked interpolation. See README.md."""
import numpy as np
from numba import njit
from numpy.typing import ArrayLike, NDArray

from mrm.plant.electrical import helper_shared_axis_index, physics_normalized_dac_drive

LAW_DAC_PWM = 3   # coarse voltage DAC + PWM - u = <(V/V_FS)^2> over the PWM period
PAT2_PWM_PERIOD_S = 2.56e-6  # printed, PAT-2 (US11409045) - "1/256 increments over a 2.560 us period"
PAT2_PWM_BITS = 8            # printed, PAT-2 - 8-bit PWM
PAT2_DAC_BITS = 8            # printed, PAT-2 - low-precision 8-bit DAC (8 + 8 = "about 16 bits")


# count high clocks before clock c for a left-aligned PWM waveform.
# d is the high-clock count per period.
# all three arguments are integer clock counts.
@njit(cache=True)
def helper_accumulated_pwm_high_clocks(
    c: int,  # c = k (clocks) - elapsed clocks from the PWM origin - type int scalar
    d: int,  # d = d (clocks) - high clocks in each PWM period - type int scalar
    period_clocks: int,  # period_clocks = n_period (clocks) - length of the PWM period - type int scalar
) -> (
    int  # return = n_high (clocks) - accumulated high clocks before the boundary - type int scalar
):
    # full PWM periods each contribute the same programmed number of high clocks.
    whole_periods = c // period_clocks
    remaining_clocks = c - whole_periods * period_clocks
    # only the leading high clocks of the final incomplete period contribute.
    return whole_periods * d + (remaining_clocks if remaining_clocks < d else d)

_pwm_high_clocks = helper_accumulated_pwm_high_clocks


# Heater DAC transfer for one world - code -> normalized drive u (period average) and the PWM ripple term.
# voltage/current/power - u = dac_frac(code, bits) (V/V_FS, I/I_FS or P/P_FS).
# dac_pwm (PAT-2) - code = 2^p*N + d with p = pwm_bits.
# an inner (bits - p)-bit voltage DAC outputs level N+1 for d of the 2^p PWM clocks and level N for the rest, so the period average is u = (1 - f)*x_N^2 + f*x_{N+1}^2,   f = d/2^p,   x_N = dac_frac(N, bits - p)
# (x_{N+1} is held at full scale for N = 2^(bits-p) - 1).
# with pwm_ripple = 1 the ripple term is the exact tick average of the PWM waveform minus the period average -
# ripple = (x_{N+1}^2 - x_N^2) * (h - f),  h = fraction of the tick [k*dt, (k+1)*dt) with the PWM high, counted in whole PWM clocks (dt must be dt_clk PWM clocks - PWM clock = 2.56 us / 256 = 10 ns).
# Its mean over a PWM period is zero.
# bit_err (Nx, K) - bit-weight errors in LSB of the DAC that the law uses - bow (Nx,) LSB.
# Approximations (dac_pwm) - the ripple is added after the settle filter, so a settle_tau_s comparable to the PWM clock does not attenuate it (an overestimate).
# the slew limit acts on the period-average power fraction u, so a slew in codes/s maps to u only approximately (du/dcode ~ 2*code/code_max^2 varies across the range).
# axes - K = DAC bit weights, N = rings or lanes.
@njit(cache=True)
def physics_heater_drive_target_row(
    code: NDArray[np.int64],  # code = c (codes) - requested converter code - type int64 ndarray, shape (N,)
    law: int,  # law = law (1) - voltage, current, power or PWM drive law - type int scalar
    bits: int,  # bits = n_bit (bits) - converter resolution - type int scalar
    pwm_bits: int,  # pwm_bits = n_PWM (bits) - low code bits assigned to PWM timing - type int scalar
    bit_err: NDArray[np.float64],  # bit_err = epsilon_j (LSB) - DAC weight error by ring and bit - type float64 ndarray, shape (1|N,K)
    bow: NDArray[np.float64],  # bow = b_INL (LSB) - midscale transfer bow - type float64 ndarray, shape (1|N,)
    pwm_ripple: int,  # pwm_ripple = enable_PWM (1) - include within-period PWM variation - type int scalar
    tick: int,  # tick = k (ticks) - start of the current plant interval - type int scalar
    dt_clk: int,  # dt_clk = n_clk (clocks) - PWM clocks in a plant tick - type int scalar
    out_u: NDArray[np.float64],  # out_u = u_target (1) - period-average normalized actuator target - type float64 ndarray, shape (N,)
    out_ripple: NDArray[np.float64],  # out_ripple = delta_u (1) - tick drive minus the PWM period average - type float64 ndarray, shape (N,)
) -> (
    None  # return = None - write average heater drive and PWM ripple - type None
):
    # each ring’s DAC weights and integral nonlinearity can differ.
    for n in range(code.shape[0]):
        u, rip = physics_heater_drive_target(code[n], law, bits, pwm_bits, bit_err[helper_shared_axis_index(bit_err, n)], bow[helper_shared_axis_index(bow, n)],
                                   pwm_ripple, tick, dt_clk)
        out_u[n] = u
        out_ripple[n] = rip

heater_target_row = physics_heater_drive_target_row


# return one channel's normalized drive and PWM ripple for code c.
# er holds DAC bit-weight errors in LSB.
# bw is the INL bow in LSB.
# heater_target_row defines the PWM average.
# without ripple, both outputs depend only on the code and fixed transfer parameters.
# axes - K = DAC bit weights.
@njit(cache=True, _nrt=False)
def physics_heater_drive_target(
    c: int,  # c = c (codes) - single converter code - type int scalar
    law: int,  # law = law (1) - voltage, current, power or PWM drive law - type int scalar
    bits: int,  # bits = n_bit (bits) - converter resolution - type int scalar
    pwm_bits: int,  # pwm_bits = n_PWM (bits) - low code bits assigned to PWM timing - type int scalar
    er: NDArray[np.float64],  # er = epsilon_j (LSB) - binary DAC bit-weight errors - type float64 ndarray, shape (K,)
    bw: float,  # bw = b_INL (LSB) - midscale bow of the DAC transfer - type float scalar
    pwm_ripple: int,  # pwm_ripple = enable_PWM (1) - include within-period PWM variation - type int scalar
    tick: int,  # tick = k (ticks) - start of the current plant interval - type int scalar
    dt_clk: int,  # dt_clk = n_clk (clocks) - PWM clocks in a plant tick - type int scalar
) -> tuple[
    float,  # return[0] = u (1) - period-average normalized drive - type float scalar
    float,  # return[1] = delta_u (1) - within-tick PWM deviation from the period average - type float scalar
]:
    # PWM uses the least significant bits as time fractions between adjacent analog levels.
    if law == LAW_DAC_PWM:
        # the remaining high bits select the analog DAC level for the whole PWM period.
        coarse_bits = bits - pwm_bits
        # the largest coarse code has every coarse bit set.
        coarse_max = (1 << coarse_bits) - 1
        pwm_clocks = 1 << pwm_bits                     # PWM clocks per PWM period
        coarse_code = c >> pwm_bits                         # level N of the coarse DAC
        duty_clocks = c - (coarse_code << pwm_bits)         # clocks per period at coarse level + 1
        duty = duty_clocks / pwm_clocks                # f = d / 2^p
        lower_voltage_fraction = physics_normalized_dac_drive(coarse_code, coarse_bits, er, bw)
        # the top analog level has no higher neighbor even at nonzero duty cycle.
        coarse_up = coarse_code + 1 if coarse_code < coarse_max else coarse_max
        upper_voltage_fraction = physics_normalized_dac_drive(coarse_up, coarse_bits, er, bw)
        # average squared voltage fractions over the low and high portions of the PWM period.
        average_power_fraction = (
            (1.0 - duty) * lower_voltage_fraction * lower_voltage_fraction
            + duty * upper_voltage_fraction * upper_voltage_fraction
        )
        # resolve the actual high clocks only when the ripple model is enabled.
        if pwm_ripple != 0:
            start_clock = tick * dt_clk                       # absolute PWM clock at the start of the tick
            # subtract cumulative high-clock counts at the tick boundaries and divide by the tick length.
            high_fraction = (helper_accumulated_pwm_high_clocks(start_clock + dt_clk, duty_clocks, pwm_clocks)
                    - helper_accumulated_pwm_high_clocks(start_clock, duty_clocks, pwm_clocks)) / dt_clk
            # subtract the full-period mean to isolate the ripple during this particular tick.
            return (
                average_power_fraction,
                (
                upper_voltage_fraction * upper_voltage_fraction - lower_voltage_fraction * lower_voltage_fraction
            ) * (high_fraction - duty),
            )
        # the averaged PWM model delivers the mean with zero ripple.
        return (
            average_power_fraction,
            0.0,
        )
    return (
        physics_normalized_dac_drive(c, bits, er, bw),
        0.0,
    )

heater_target_one = physics_heater_drive_target


# compute steady peak-to-peak temperature ripple from a PWM power waveform.
# each pole contributes r_j*Delta_P*(1-exp(-D*T_PWM/tau_j))*(1-exp(-(1-D)*T_PWM/tau_j))/(1-exp(-T_PWM/tau_j)).
# for positive residues, all poles peak at the falling edge, so their ripples add.
# compare the thermal time constants with the PAT-2 period of 2.56 us.
# axes - F = filter poles.
def physics_periodic_temperature_swing(
    delta_p_w: float,  # delta_p_w = delta_P (W) - difference between high and low heater power - type float scalar
    duty: float,  # duty = D (1) - high fraction of the PWM period - type float scalar
    period_s: float,  # period_s = T_PWM (s) - PWM period - type float scalar
    residues_k_per_w: ArrayLike,  # residues_k_per_w = r_j (K/W) - thermal resistance of each relaxation pole - type array-like, broadcast to (F,)
    taus_s: ArrayLike,  # taus_s = tau_j (s) - time constant of each thermal pole - type array-like, broadcast to (F,)
) -> (
    float  # return = delta_T_pp (K) - steady peak-to-peak temperature swing - type float scalar
):
    # r is the vector of steady temperature gains per watt for the thermal lags.
    r = np.atleast_1d(np.asarray(residues_k_per_w, float))
    tau = np.atleast_1d(np.asarray(taus_s, float))
    # D is the fraction of the period with the drive high.
    D = float(duty)
    # T is the full switching period in seconds.
    T = float(period_s)
    # each pole heats during the high interval and cools during the low interval of the periodic steady state.
    pp = r * (-np.expm1(-D * T / tau)) * (-np.expm1(-(1 - D) * T / tau)) / (-np.expm1(-T / tau))
    # multiply the power excursion by the sum of the thermal paths' peak-to-peak gains.
    return float(delta_p_w) * float(np.sum(pp))

pwm_ripple_pp_k = physics_periodic_temperature_swing
