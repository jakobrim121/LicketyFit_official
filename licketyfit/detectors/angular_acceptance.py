"""PMT angular acceptance, kept separate from particle and water physics.

The supplied fits use a saturating power law in the cosine of incidence. These are response-fit constants, not a
Cherenkov-emission law. Two algebraic forms are retained because the fast electron kernel historically folded the
normalization into its coefficients; changing that rounding changes fits.
"""

from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
from numba import njit

@dataclass(frozen=True)
class AngularAcceptance:
    low: float
    high: float
    exponent: float
    half_power: float
    normalization: float
    folded_gain: float
    folded_offset: float

    def array(self):
        result = np.asarray((
            self.low, self.high, self.exponent, self.half_power, self.normalization, self.folded_gain,
            self.folded_offset
        ), dtype=np.float64)
        if (not np.all(np.isfinite(result)) or min(self.exponent, self.half_power, self.normalization) <= 0):
            raise ValueError("Invalid PMT angular-acceptance constants")
        result.flags.writeable = False
        return result

# The same historical response fit was supplied for both geometries. Keep separate detector entries so a PMT calibration
# cannot silently change both. Folded gain/offset are the supplied compiled coefficients. The offset is one
# floating-point step below a fresh low/normalization division; retain it.
IWCD_ACCEPTANCE = AngularAcceptance(
    0.1209, 1.6396999999999999, 3.0777000000000001, 0.79428866592713121, 1.002379253316015, 1.5151949673495244,
    0.12061303104592934
)
WCTE_ACCEPTANCE = AngularAcceptance(
    0.1209, 1.6396999999999999, 3.0777000000000001, 0.79428866592713121, 1.002379253316015, 1.5151949673495244,
    0.12061303104592934
)

@njit(cache=True, inline="always")
def relative_efficiency(cosine, module_type, table):
    """Measured module response and its slope; unknown types are neutral."""
    if module_type < 0 or module_type >= table.shape[0] or table.shape[1] < 2:
        return 1.0, 0.0
    bins = table.shape[1]
    if cosine <= 0.0:
        return table[module_type, 0], 0.0
    if cosine >= 1.0:
        return table[module_type, bins - 1], 0.0
    coordinate = cosine * (bins - 1)
    lower = max(0, min(int(math.floor(coordinate)), bins - 2))
    fraction = coordinate - lower
    first, second = table[module_type, lower], table[module_type, lower + 1]
    return first + fraction * (second - first), (second - first) * (bins - 1)

@lru_cache(maxsize=8)
def compiled_acceptance(acceptance, intervals=0):
    """Compile the selected detector response with fixed scalar constants.

    Constant specialization preserves the supplied kernel's arithmetic and avoids reading detector settings inside the
    source–receiver loop. These are ordinary Python functions compiled by Numba; no source is generated.
    """
    if intervals:
        return interpolated_acceptance(acceptance, intervals)
    low, high = acceptance.low, acceptance.high
    exponent, half_power = acceptance.exponent, acceptance.half_power
    normalization = acceptance.normalization

    @njit(cache=False, inline="always")
    def value(cosine):
        if cosine < 0.0:
            cosine = 0.0
        elif cosine > 1.0:
            cosine = 1.0
        power = cosine**exponent
        return (low + (high - low) * (power / (power + half_power))) / normalization

    @njit(cache=False, inline="always")
    def derivative(cosine):
        if cosine <= 0.0 or cosine >= 1.0:
            return 0.0
        power = cosine**exponent
        return ((high - low) * exponent * (cosine**(exponent - 1.0)) * half_power /
                ((power + half_power) * (power + half_power)) / normalization)

    @njit(cache=False)
    def lookup(cosine, table):
        if len(table) < 2:
            return value(cosine)
        if cosine < 0.0:
            cosine = 0.0
        elif cosine > 1.0:
            cosine = 1.0
        coordinate = cosine * (len(table) - 1)
        lower = min(int(math.floor(coordinate)), len(table) - 2)
        fraction = coordinate - lower
        return table[lower] + fraction * (table[lower + 1] - table[lower])

    return value, derivative, lookup

def acceptance_grid(acceptance, intervals=512, *, folded=False):
    """Values and analytic slopes for a cubic Hermite response table."""
    cosine = np.linspace(0.0, 1.0, intervals + 1)
    power = cosine**acceptance.exponent
    gain = (acceptance.folded_gain if folded else (acceptance.high - acceptance.low) / acceptance.normalization)
    offset = (acceptance.folded_offset if folded else acceptance.low / acceptance.normalization)
    values = gain * power / (power + acceptance.half_power) + offset
    slopes = np.zeros_like(values)
    slopes[1:] = (
        gain * acceptance.exponent * power[1:] / cosine[1:] * acceptance.half_power /
        (power[1:] + acceptance.half_power)**2
    )
    return values, slopes

def interpolated_acceptance(acceptance, intervals):
    """Shared value/slope interpolant; endpoint clamps keep zero derivatives."""
    values, slopes = acceptance_grid(acceptance, intervals)

    @njit(cache=False, inline="always")
    def pair(cosine):
        if cosine <= 0.0:
            return values[0], 0.0
        if cosine >= 1.0:
            return values[-1], 0.0
        coordinate = cosine * intervals
        cell = min(int(coordinate), intervals - 1)
        fraction = coordinate - cell
        lower, upper = values[cell], values[cell + 1]
        first, last = slopes[cell] / intervals, slopes[cell + 1] / intervals
        quadratic = 3 * (upper - lower) - 2 * first - last
        cubic = 2 * (lower - upper) + first + last
        value = lower + fraction * (first + fraction * (quadratic + fraction * cubic))
        slope = intervals * (first + fraction * (2 * quadratic + 3 * fraction * cubic))
        return value, slope

    @njit(cache=False, inline="always")
    def value(cosine):
        return pair(cosine)[0]

    @njit(cache=False, inline="always")
    def derivative(cosine):
        return pair(cosine)[1]

    return value, derivative, None

def native_acceptance(acceptance, fast, *, folded=False):
    """Pack the calibration and optional smooth table for native kernels."""
    constants = acceptance.array()
    if not fast:
        return np.r_[constants, 0.0]
    values, slopes = acceptance_grid(acceptance, folded=folded)
    return np.r_[constants, len(values) - 1, values, slopes]
