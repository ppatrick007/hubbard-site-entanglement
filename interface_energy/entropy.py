from fractions import Fraction as F
from functools import lru_cache
from math import factorial, ceil
from flint import fmpz_mat


def integer_star(d):
    if type(d) is not int or d not in range(5):
        raise ValueError("expected zero to four adjacent earlier sites")
    b = fmpz_mat(16, 16)
    for j in range(16):
        b[j, j] = 2 * int((j & 3) in (0, 3))
        if d:
            for spin in (0, 1):
                if (j >> spin ^ j >> (spin + 2)) & 1:
                    sign = 1 if j & (2 << spin) else -1
                    b[j ^ (5 << spin), j] = sign * (1 if j & (1 << spin) else d)
    return b


@lru_cache(None)
def local_proof(d, alpha, cap):
    if type(alpha) is not F or type(cap) is not F or not (0 < alpha <= F(4, 5) and cap > 0):
        raise ValueError("use exact inverse temperature and positive log cap")
    n = 64
    eye = fmpz_mat(16, 16)
    for i in range(16):
        eye[i, i] = 1
    a = 6 * eye - integer_star(d)
    partial = [F(0)] * 4
    power = eye
    coeff = F(1)
    for k in range(n + 1):
        for j in range(4):
            partial[j] += coeff * int(sum(power[i, i] for i in range(4 * j, 4 * j + 4)))
        if k < n:
            power = power * a
            coeff *= alpha / (k + 1)
    tail = F(4 * 8 ** (n + 1), factorial(n + 1)) / (1 - F(8, n + 2))
    target = 6 * alpha + cap
    lower = sum(target**k / factorial(k) for k in range(n + 1))
    gaps = tuple(lower - y - tail for y in partial)
    if min(gaps) <= 0:
        raise ValueError("local log cap not certified")
    return gaps


@lru_cache(None)
def envelope(flux):
    if type(flux) is not int or flux not in (0, 1):
        raise ValueError("use flux label zero or one")
    alpha, cap, slope = (
        (F("0.7"), F("1.3352"), F("0.209")),
        (F("0.8"), F("1.4096"), F("0.264")),
    )[flux]
    for d in range(5):
        local_proof(d, alpha, cap + slope * (d - 2))
    return alpha, cap, slope


def star_grid(q, floor, flux):
    alpha, cap, _ = envelope(flux)
    return grid(q, floor, alpha, cap)


def box_grid(q, floor, flux, rows, cols):
    if any(type(n) is not int or n < 1 for n in (rows, cols)):
        raise ValueError("positive open sample dimensions required")
    alpha, cap, slope = envelope(flux)
    return grid(q, floor, alpha, cap - slope * (F(1, rows) + F(1, cols)))


def grid(q, floor, alpha, cap):
    divisor = cap + alpha * floor
    if type(q) is not F or type(floor) is not F or divisor <= 0 or q >= floor:
        raise ValueError("requires a trial strictly below the stated floor")
    theta = F(ceil(1000 * (floor - q) / divisor) - 1, 1000)
    gap = floor - q - theta * divisor
    if not (0 <= theta and theta * alpha < 1 and 0 < gap <= divisor / 1000):
        raise ValueError("invalid temperature margin")
    return theta, gap
