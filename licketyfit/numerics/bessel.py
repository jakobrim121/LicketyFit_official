"""Fast small-argument modified Bessel functions, with the SciPy outer branch.

I0(x) = sum((x²/4)^n / n!²). From A' = A (log A)' we obtain
the exact rational coefficients of log I0. Twenty terms on |x| <= 1
give double-precision values and slopes; larger arguments retain SciPy.
"""

from fractions import Fraction
from math import factorial
import numpy as np
from numba import njit
from scipy.special import i0e, i1e

def coefficients():
    a = [Fraction(1, 4**n * factorial(n)**2) for n in range(21)]
    b = [Fraction(0)]
    for n in range(1, len(a)):
        b.append(a[n] - sum(k * b[k] * a[n - k] for k in range(1, n)) / n)
    return np.asarray(b, float)

LOG = coefficients()
SLOPE = 2 * np.arange(len(LOG)) * LOG

@njit(cache=True)
def small_values(argument, derivative):
    flat = argument.ravel()
    result = np.empty_like(flat)
    c = SLOPE if derivative else LOG
    for i in range(len(flat)):
        x = flat[i]
        if abs(x) > 1:
            result[i] = 0.0  # The wrapper evaluates this outer branch with SciPy.
            continue
        y = x * x
        value = c[-1]
        for k in range(len(c) - 2, 0, -1):
            value = value * y + c[k]
        result[i] = value * (x if derivative else y)
    return result.reshape(argument.shape)

def log_i0(argument):
    argument = np.asarray(argument, float)
    result = small_values(argument, False)
    outer = abs(argument) > 1
    if outer.any():
        x = argument[outer]
        result[outer] = abs(x) + np.log(i0e(x))
    return result

def ratio(argument):
    argument = np.asarray(argument, float)
    result = small_values(argument, True)
    outer = abs(argument) > 1
    if outer.any():
        x = argument[outer]
        result[outer] = i1e(x) / i0e(x)
    return result
