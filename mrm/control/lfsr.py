# generate repeatable controller dither bits with a linear-feedback shift register.
# an FPGA can implement this integer register directly.
# Python, numba, and RTL can then use identical sequences.
# Lfsr is the Python wrapper.
# helper_lfsr_step, helper_lfsr_pm1, and helper_lfsr_fill_pm1 are compiled entry points.
# output_bit = state & 1
# next_state = (state >> 1) ^ (mask if output_bit else 0)
# the Galois register shifts right.
# its n-bit state must be nonzero, and mask bit n-1 must be set.
# a primitive characteristic polynomial gives period 2^n-1.
# see helper_characteristic_polynomial and validation_maximal_period.
# for n=16 and mask=16'hD008, the equivalent Verilog update is below.
# always @(posedge clk) s <= {1'b0, s[15:1]} ^ (s[0] ? 16'hD008 : 16'h0000);
# MAXIMAL_MASKS contains computed masks for widths 2–63, not a copied table.
# choose the first primitive trinomial x^n+x^k+1 in increasing k, or the first primitive pentanomial in lexicographic order.
# tests recheck every mask with validation_maximal_period and brute-force periods for widths 2–16.
from __future__ import annotations

import math
import random

import numba as nb
import numpy as np

__all__ = [
    "MAXIMAL_MASKS", "Lfsr", "helper_lfsr_step", "helper_lfsr_bits", "helper_lfsr_pm1", "helper_lfsr_fill_pm1", "helper_lfsr_period_bruteforce",
    "validation_maximal_period", "helper_characteristic_polynomial", "helper_default_mask",
]

# Galois toggle masks, width -> mask (computed and verified, see module comments).
MAXIMAL_MASKS: dict[int, int] = {
    2: 0x3, 3: 0x6, 4: 0xC, 5: 0x14, 6: 0x30, 7: 0x60, 8: 0xE1, 9: 0x110, 10: 0x240, 11: 0x500, 12: 0xE08,
    13: 0x1C80, 14: 0x3802, 15: 0x6000, 16: 0xD008, 17: 0x12000, 18: 0x20400, 19: 0x72000, 20: 0x90000,
    21: 0x140000, 22: 0x300000, 23: 0x420000, 24: 0xE10000, 25: 0x1200000, 26: 0x3880000, 27: 0x7200000,
    28: 0x9000000, 29: 0x14000000, 30: 0x38000040, 31: 0x48000000, 32: 0xE0000200, 33: 0x100080000,
    34: 0x380000040, 35: 0x500000000, 36: 0x801000000, 37: 0x1C08000000, 38: 0x3401000000, 39: 0x4400000000,
    40: 0xE000000010, 41: 0x12000000000, 42: 0x38000001000, 43: 0x70040000000, 44: 0xD0000000020,
    45: 0x1B0000000000, 46: 0x341000000000, 47: 0x420000000000, 48: 0xD00000080000, 49: 0x1008000000000,
    50: 0x3800200000000, 51: 0x7000000400000, 52: 0x9000000000000, 53: 0x1C400000000000, 54: 0x38001000000000,
    55: 0x40000040000000, 56: 0xE0000000002000, 57: 0x102000000000000, 58: 0x200004000000000,
    59: 0x700000400000000, 60: 0xC00000000000000, 61: 0x1C80000000000000, 62: 0x3400000200000000,
    63: 0x6000000000000000,
}


# the tabulated maximal-length mask for `width` bits (2..63).
def helper_default_mask(
    width: int,  # width = n (bits) - register width - type int scalar
) -> int:  # return = mask (1) - Galois toggle mask with period 2^n - 1 - type int scalar
    # masks are tabulated only for widths 2..63, which fit an int64 state.
    if width not in MAXIMAL_MASKS:
        raise ValueError(f"LFSR width must be in 2..63, got {width}")
    return MAXIMAL_MASKS[width]


# per-step kernels (numba - int64 state, mask < 2**63)

# one Galois right-shift step.
# returns (new_state, output_bit).
# state and mask are int64, state != 0.
@nb.njit(cache=True)
def helper_lfsr_step(
    state: int,  # state = s (1) - nonzero register state - type int scalar
    mask: int,  # mask = toggle mask (1) - Galois feedback mask with bit n-1 set - type int scalar
) -> tuple[
    int,  # return[0] = new_state (1) - register state after one right shift - type int scalar
    int,  # return[1] = output_bit (1) - bit shifted out of the register, 0 or 1 - type int scalar
]:
    # output_bit = state & 1
    output_bit = state & 1
    next_state = state >> 1
    # next_state = (state >> 1) ^ (mask if output_bit else 0)
    if output_bit:
        next_state ^= mask
    return (
        next_state,
        output_bit,
    )


# Clock the register k times (1 <= k <= 62) and collect the output bits LSB-first into an int64.
# returns (new_state, value) with 0 <= value < 2**k.
# use it for a uniform k-bit dither code.
@nb.njit(cache=True)
def helper_lfsr_bits(
    state: int,  # state = s (1) - nonzero register state - type int scalar
    mask: int,  # mask = toggle mask (1) - Galois feedback mask with bit n-1 set - type int scalar
    k: int,  # k = bit count (1) - number of clocks, 1 <= k <= 62 - type int scalar
) -> tuple[
    int,  # return[0] = new_state (1) - register state after k steps - type int scalar
    int,  # return[1] = value (1) - output bits LSB-first, 0 <= value < 2**k - type int scalar
]:
    value = np.int64(0)
    current_state = state
    # clock the register k times and collect the output bits LSB-first.
    for i in range(k):
        current_state, output_bit = helper_lfsr_step(current_state, mask)
        # output bit i becomes bit i of value.
        value |= np.int64(output_bit) << i
    return (
        current_state,
        value,
    )


# one step, mapped to a dither sign - returns (new_state, +1 or -1).
# output bit 1 -> +1, 0 -> -1.
@nb.njit(cache=True)
def helper_lfsr_pm1(
    state: int,  # state = s (1) - nonzero register state - type int scalar
    mask: int,  # mask = toggle mask (1) - Galois feedback mask with bit n-1 set - type int scalar
) -> tuple[
    int,  # return[0] = new_state (1) - register state after one step - type int scalar
    int,  # return[1] = sign (1) - dither sign +1 or -1 - type int scalar
]:
    next_state, output_bit = helper_lfsr_step(state, mask)
    # output bit 1 maps to +1 and output bit 0 to -1.
    return (
        next_state,
        2 * output_bit - 1,
    )


# Vector form - for each i, advance states[i] one step and write the sign to out[i].
# in place.
# axes - R = registers.
@nb.njit(cache=True)
def helper_lfsr_fill_pm1(
    states: np.ndarray,  # states = s (1) - nonzero register states updated in place, shape (R,) - type int64 ndarray
    mask: int,  # mask = toggle mask (1) - Galois feedback mask shared by every register - type int scalar
    out: np.ndarray,  # out = signs (1) - receives +1 or -1 for each register, shape (R,) - type int64 ndarray
) -> None:  # return = None - for each i, advance states[i] one step and write the sign to out[i] in place - type None
    # each register advances independently by one step.
    for i in range(states.shape[0]):
        next_state, sign = helper_lfsr_pm1(states[i], mask)
        states[i] = next_state
        out[i] = sign


# Steps until the state returns to `seed` (or -1 after max_steps).
# Test helper for small widths.
@nb.njit(cache=True)
def helper_lfsr_period_bruteforce(
    mask: int,  # mask = toggle mask (1) - Galois feedback mask with bit n-1 set - type int scalar
    seed: int,  # seed = s0 (1) - nonzero starting state - type int scalar
    max_steps: int,  # max_steps = limit (steps) - largest number of steps to try - type int scalar
) -> int:  # return = period (steps) - steps until the state returns to seed, or -1 after max_steps - type int scalar
    s = seed
    # step the register until it revisits its starting state.
    for k in range(1, max_steps + 1):
        s, _b = helper_lfsr_step(s, mask)
        # the first return to the seed completes one period.
        if s == seed:
            return k
    # no return within max_steps.
    return -1


# keep a Python register state with the same output bits as the numba kernels.
# width is 2–63.
# seed must be nonzero and less than 2^width.
# mask defaults to default_mask(width).
# a custom mask must fit the width and set its top bit.
# initialization does not test maximality.
class Lfsr:

    # validate the width, mask and seed and store the starting state.
    def __init__(
        self: Lfsr,  # self = register (mixed units) - feedback shift register holding the current repeatable bit sequence state - type Lfsr
        width: int,  # width = n (bits) - register width, 2 to 63 - type int
        seed: int = 1,  # seed = s0 (1) - starting state, nonzero and less than 2^width - type int
        mask: int | None = None,  # mask = toggle mask (1) - Galois feedback mask, or None for the tabulated maximal mask - type int or None
    ) -> None:  # return = None - the register is initialized in place - type None
        self.width = int(width)
        # mask defaults to default_mask(width).
        self.mask = helper_default_mask(self.width) if mask is None else int(mask)
        # a custom mask must fit the width and set its top bit.
        if not (self.mask >> (self.width - 1)) & 1 or self.mask >= (1 << self.width):
            raise ValueError(f"mask 0x{self.mask:X} must have bit {self.width - 1} set and fit in {self.width} bits")
        seed = int(seed)
        # seed must be nonzero and less than 2^width, since a zero state never leaves zero.
        if not 0 < seed < (1 << self.width):
            raise ValueError(f"LFSR seed must be in 1..2**{self.width}-1, got {seed}")
        self.state = seed

    # 2**width - 1 when the mask is maximal (see `validation_maximal_period`).
    @property
    def helper_period(
        self: Lfsr,  # self = register (mixed units) - feedback shift register holding the current repeatable bit sequence state - type Lfsr
    ) -> int:  # return = period (steps) - 2^width - 1, the period of a maximal mask - type int
        # a maximal register visits all 2^width - 1 nonzero states once per period.
        return (1 << self.width) - 1

    # advance one step and return the output bit.
    def helper_next_bit(
        self: Lfsr,  # self = register (mixed units) - feedback shift register holding the current repeatable bit sequence state - type Lfsr
    ) -> int:  # return = output_bit (1) - bit shifted out on this step, 0 or 1 - type int
        next_state, output_bit = helper_lfsr_step(np.int64(self.state), np.int64(self.mask))
        self.state = int(next_state)
        return int(output_bit)

    # advance k steps (1 <= k <= 62) and return the k output bits, LSB-first.
    def helper_next_bits(
        self: Lfsr,  # self = register (mixed units) - feedback shift register holding the current repeatable bit sequence state - type Lfsr
        k: int,  # k = bit count (1) - number of steps, 1 <= k <= 62 - type int
    ) -> int:  # return = value (1) - the k output bits LSB-first - type int
        # the compiled kernel returns the k bits in one int64.
        if not 1 <= int(k) <= 62:
            raise ValueError(f"Lfsr.bits: k must be in 1..62 (an int64 holds the result), got {k}")
        next_state, value = helper_lfsr_bits(np.int64(self.state), np.int64(self.mask), int(k))
        self.state = int(next_state)
        return int(value)

    # advance one step and return a dither sign (+1 or -1).
    def helper_next_sign(
        self: Lfsr,  # self = register (mixed units) - feedback shift register holding the current repeatable bit sequence state - type Lfsr
    ) -> int:  # return = sign (1) - dither sign +1 or -1 - type int
        # output bit 1 maps to +1 and output bit 0 to -1.
        return 2 * self.helper_next_bit() - 1


# verification utilities (plain Python integers)

# return the Galois register's characteristic polynomial as an integer bit pattern.
# bit k is the coefficient of x^k.
# p(x)=x^width+sum(mask_j*x^(width-1-j)).
# this reverses mask bits below the leading coefficient.
# tests check against brute-force periods.
def helper_characteristic_polynomial(
    width: int,  # width = n (bits) - register width and polynomial degree - type int
    mask: int,  # mask = toggle mask (1) - Galois feedback mask - type int
) -> int:  # return = p (1) - characteristic polynomial with the coefficient of x^k at bit k - type int
    reversed_mask = 0
    # mask bit j becomes the coefficient of x^(width-1-j).
    for j in range(width):
        # only set mask bits contribute a coefficient.
        if (mask >> j) & 1:
            # set the coefficient of x^(width-1-j).
            reversed_mask |= 1 << (width - 1 - j)
    # p(x)=x^width+sum(mask_j*x^(width-1-j)).
    return (1 << width) | reversed_mask


# Miller-Rabin with fixed bases (deterministic for n < 3.3e24).
def _helper_is_probable_prime(
    n: int,  # n = candidate (1) - integer to test - type int
) -> bool:  # return = prime (1) - True when every base passes, exact for n < 3.3e24 - type bool
    # integers below two are not prime.
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)   # deterministic Miller-Rabin bases for n < 3.3e24
    # a base that divides n leaves n prime only when n is that base.
    for p in small:
        # n has the small factor p.
        if n % p == 0:
            return n == p
    # write n - 1 = d * 2^s with d odd.
    d, s = n - 1, 0
    # remove each factor of two from d.
    while d % 2 == 0:
        d //= 2
        s += 1
    # each base must pass the strong probable-prime test.
    for a in small:
        x = pow(a, d, n)
        # a^d = 1 or n - 1 mod n passes this base.
        if x in (1, n - 1):
            continue
        # square up to s - 1 times, looking for n - 1.
        for _ in range(s - 1):
            # x becomes a^(d * 2^i) mod n.
            x = x * x % n
            # reaching n - 1 passes this base.
            if x == n - 1:
                break
        else:
            # no square reached n - 1, so base a proves n composite.
            return False
    return True


# return a nontrivial factor of composite n with Pollard rho, using Brent's variant.
# seed the local generator with n for repeatability.
# r doubles the search length.
# m is the gcd batch size.
# q accumulates products of differences before each gcd.
# retry when a search finds only n.
def _helper_pollard_brent(
    n: int,  # n = composite (1) - odd or even composite integer to split - type int
) -> int:  # return = factor (1) - nontrivial factor of n - type int
    # two is a factor of every even n.
    if n % 2 == 0:
        return 2
    rnd = random.Random(n)
    # retry when a search finds only n.
    while True:
        # y is the start, c the polynomial constant and m the gcd batch size.
        y, c, m = rnd.randrange(1, n), rnd.randrange(1, n), 128
        g = r = q = 1
        x = ys = y
        # r doubles the search length until a common factor appears.
        while g == 1:
            x = y
            for _ in range(r):
                # advance y by one step of y -> y^2 + c mod n.
                y = (y * y + c) % n
            k = 0
            # q accumulates products of differences before each gcd.
            while k < r and g == 1:
                ys = y
                # each batch takes at most m steps without passing r.
                for _ in range(min(m, r - k)):
                    # y -> y^2 + c mod n, then multiply q by |x - y| mod n.
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                g = math.gcd(q, n)
                k += m
            r *= 2
        # a batch whose product reached n is replayed one step at a time from ys.
        if g == n:
            g = 1
            # step ys until its single difference shares a factor with n.
            while g == 1:
                # ys -> ys^2 + c mod n, then test gcd(|x - ys|, n).
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
        # a factor other than n is nontrivial.
        if g != n:
            return g


# the distinct prime factors of n (trial division up to 1000, then Pollard-Brent).
def _helper_prime_factors(
    n: int,  # n = integer (1) - positive integer to factor - type int
) -> set[int]:  # return = primes (1) - distinct prime factors of n - type set[int]
    out: set[int] = set()
    stack = [n]
    # factor each pending cofactor until none remain.
    while stack:
        m = stack.pop()
        # one has no prime factors.
        if m == 1:
            continue
        # a prime cofactor is itself a factor.
        if _helper_is_probable_prime(m):
            out.add(m)
            # a prime cofactor needs no further splitting.
            continue
        # trial division up to 1000.
        for p in range(2, 1000):
            # p is the smallest prime factor of m.
            if m % p == 0:
                out.add(p)
                # remove every power of p before factoring the rest.
                while m % p == 0:
                    m //= p
                stack.append(m)
                # one small factor per pass, and the cofactor is handled later.
                break
        else:
            # without a factor below 1000, Pollard-Brent splits m into d and m // d.
            d = _helper_pollard_brent(m)
            stack += [d, m // d]
    return out


# multiply two binary polynomials modulo a monic polynomial of the register width.
def _helper_polynomial_product_mod(
    a: int,  # a = multiplicand (1) - reduced polynomial with coefficient of x^j stored at bit j - type int scalar
    b: int,  # b = multiplier (1) - binary coefficient mask of the second polynomial - type int scalar
    p: int,  # p = modulus (1) - monic reduction polynomial encoded as bits - type int scalar
    n: int,  # n = degree (1) - degree of the modulus - type int scalar
) -> int:  # return = residue (1) - coefficient mask of the product reduced modulo p - type int scalar
    residue = 0
    # each remaining bit of the multiplier corresponds to one shifted multiplicand.
    while b:
        # addition in GF(2) combines the selected coefficients by XOR.
        if b & 1:
            residue ^= a
        b >>= 1
        a <<= 1
        # subtracting the monic modulus cancels the degree-n term introduced by the shift.
        if (a >> n) & 1:
            a ^= p
    return residue


# x^e mod p over GF(2), p of degree n.
def _helper_x_pow_mod(
    e: int,  # e = exponent (1) - nonnegative power of x - type int
    p: int,  # p = modulus (1) - monic polynomial encoded as bits - type int
    n: int,  # n = degree (1) - degree of p - type int
) -> int:  # return = residue (1) - x^e mod p as a coefficient mask - type int
    # r starts at 1 and base at x, which is reduced modulo p when p has degree one.
    r, base = 1, 2 if n > 1 else 2 ^ p
    # square-and-multiply over the bits of e.
    while e:
        # a set bit multiplies the current power of x into r.
        if e & 1:
            r = _helper_polynomial_product_mod(r, base, p, n)
        base = _helper_polynomial_product_mod(base, base, p, n)
        e >>= 1
    return r


# test whether the register has the maximum period 2^width-1.
# with characteristic polynomial p and order=2^width-1, require x^order=1 mod p.
# for every prime divisor q of order, require x^(order/q)!=1 mod p.
# factor order with trial division, Miller-Rabin, and Pollard-Brent.
# arithmetic is over GF(2).
def validation_maximal_period(
    width: int,  # width = n (bits) - register width - type int
    mask: int,  # mask = toggle mask (1) - Galois feedback mask - type int
) -> bool:  # return = maximal (1) - True when the register period is 2^width - 1 - type bool
    # a mask must set bit width-1 and fit in width bits.
    if not (mask >> (width - 1)) & 1 or mask >= (1 << width):
        return False
    polynomial = helper_characteristic_polynomial(width, mask)
    # the maximal period is order = 2^width - 1.
    order = (1 << width) - 1
    # require x^order=1 mod p.
    if _helper_x_pow_mod(order, polynomial, width) != 1:
        return False
    # for every prime divisor q of order, require x^(order/q)!=1 mod p.
    return all(_helper_x_pow_mod(order // q, polynomial, width) != 1 for q in _helper_prime_factors(order))
