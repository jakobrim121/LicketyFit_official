"""Muon–electron collision rates and event-independent cascade tables.

Kinetic/transfer energies are MeV, ranges mm, and collision rates per cm. The physical tables are independent of
measured events and fitted residuals.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
import json
import numpy as np

MUON_MASS = 105.6583755
ELECTRON_MASS = 0.51099895
TRANSFER_CUT = 0.3518774
DATA = Path(__file__).resolve().parents[2] / "data" / "physics"
_PHYSICS_DATA = ContextVar("licketyfit_physics_data", default=DATA)

def physics_data():
    return _PHYSICS_DATA.get()

@contextmanager
def using_physics_data(path):
    """Select an immutable asset bundle for this fit context."""
    token = _PHYSICS_DATA.set(path)
    try:
        yield
    finally:
        _PHYSICS_DATA.reset(token)

def constants():
    return _constants(physics_data())

@lru_cache(maxsize=4)
def _constants(data):
    """Load the common water and finite-step light tables once per process."""
    with np.load(data / "muon_water.npz") as table:
        energy, distance, stopping = (
            table[key] for key in ("kinetic_energy_mev", "visible_range_mm", "unrestricted_stop_mev_per_mm")
        )
    with np.load(data / "electron_source_moments.npz") as table:
        electron_energy, electron_yield = (table["kinetic_energy_mev"], table["moments"][:, 0])
    with np.load(data / "electron_tail_marks.npz") as table:
        weights, light = table["intensity"].ravel(), table["source"].ravel()
        if "source_raw_moments" in table:
            raw = np.asarray(table["source_raw_moments"]).reshape(-1, 3)
            if raw.shape != (len(weights), 3) or not np.allclose(raw[:, 0], light, rtol=1e-12, atol=1e-15):
                raise ValueError("Subthreshold cascade source moments disagree")
            tail_moments = [float(weights.sum()), *[float(weights @ raw[:, power]) for power in range(3)]]
        else:
            tail_moments = [float(weights @ light**power) for power in range(4)]
    water = json.loads((data / "muon_water.json").read_text())["material"]
    coefficient = (2 * np.pi * (2.8179403262e-13)**2 * ELECTRON_MASS * 6.02214076e23 * water["electron_molar_density"])
    return (energy, distance, stopping, electron_energy, electron_yield, coefficient, tail_moments)

def cascade_source_table():
    return _cascade_source_table(physics_data())

@lru_cache(maxsize=4)
def _cascade_source_table(data):
    """Optional complete-cascade marks, never inferred from fitted residuals."""
    with np.load(data / "electron_source_moments.npz") as table:
        if "source_raw_moments" not in table:
            return None
        required = ("kinetic_energy_mev", "moments", "source_raw_moments", "source_zero_probability")
        result = {key: np.array(table[key], copy=True) for key in required}
        if "cascade_interpolation" in table:
            result["cascade_interpolation"] = np.array(table["cascade_interpolation"], copy=True)
    energy = result["kinetic_energy_mev"]
    raw = result["source_raw_moments"]
    if np.any(np.diff(energy) <= 0) or raw.shape != (len(energy), 3):
        raise ValueError("Invalid complete-cascade source grid")
    if not np.allclose(raw[:, 0], result["moments"][:, 0], rtol=1e-12, atol=1e-15):
        raise ValueError("Angular and scalar cascade source means disagree")
    return result

def cascade_mark_arguments(transfer):
    """Interpolate the same positive mixture for all raw mark moments."""
    table = cascade_source_table()
    if table is None:
        return {}
    energy = table["kinetic_energy_mev"]
    if np.min(transfer) < energy[0] or np.max(transfer) > energy[-1]:
        raise ValueError("Complete-cascade marks do not cover the physical transfer")
    from ..secondary_electrons.cascade_interpolation import prepare, enabled

    if enabled(table):
        interpolate = prepare(transfer, energy, table["moments"][:, 0])
        raw = np.stack([interpolate(table["source_raw_moments"][:, j], j + 1) for j in range(3)], axis=-1)
        zero = interpolate(table["source_zero_probability"], 0)
    else:
        raw = np.stack([np.interp(transfer, energy, table["source_raw_moments"][:, j]) for j in range(3)], axis=-1)
        zero = np.interp(transfer, energy, table["source_zero_probability"])
    return dict(raw_mark_moments=raw, zero_probability=zero)

def tail_bright_birth_intensity():
    return _tail_bright_birth_intensity(physics_data())

@lru_cache(maxsize=4)
def _tail_bright_birth_intensity(data):
    """Dark cascades still count as births, but not in the zero-light atom."""
    with np.load(data / "electron_tail_marks.npz") as table:
        weight = table["intensity"]
        if "source_zero_probability" not in table:
            return constants()[-1][0]
        zero = table["source_zero_probability"]
        if (zero.shape != weight.shape or np.any(~np.isfinite(zero)) or np.any((zero < 0) | (zero > 1))):
            raise ValueError("Invalid subthreshold cascade zero probability")
        return float(np.sum(weight * (1 - zero)))

@lru_cache(maxsize=8)
def quadrature(order):
    """Gauss-Legendre nodes and weights for integration on [-1, 1]."""
    return np.polynomial.legendre.leggauss(order)

def collisions(energy_mev, *, low=TRANSFER_CUT, high=None, order=64):
    """Return collision weights, lost range, light yield and transfer energy.

    Logarithmic transfer coordinates resolve the steep 1/T² collision rate. The Jacobian T d(log T) is included in
    ``rate``. Its rows correspond to muon energies; columns are quadrature points, not simulated particles.
    """
    energy_grid, range_grid, _, electron_energy, electron_yield, coefficient, _ = (constants())
    kinetic = np.asarray(energy_mev, dtype=float)
    gamma = 1 + kinetic / MUON_MASS
    beta_squared = 1 - 1 / gamma**2
    total = kinetic + MUON_MASS
    maximum = (
        2 * ELECTRON_MASS * (gamma**2 - 1) /
        (1 + 2 * gamma * ELECTRON_MASS / MUON_MASS + (ELECTRON_MASS / MUON_MASS)**2)
    )
    upper = np.maximum(low, maximum if high is None else np.minimum(high, maximum))
    nodes, weights = quadrature(order)
    half_width = 0.5 * np.log(upper / low)
    transfer = low * np.exp(half_width[:, None] * (1 + nodes))
    rate = (
        coefficient / beta_squared[:, None] / transfer**2 *
        (1 - beta_squared[:, None] * transfer / maximum[:, None] + transfer**2 /
         (2 * total[:, None]**2)) * transfer * half_width[:, None] * weights
    )
    correction = 1 + 1 / (137.035999139 * 2 * np.pi) * np.log1p(2 * transfer / ELECTRON_MASS) * (
        np.log(4 * total[:, None] *
               (total[:, None] - transfer) / MUON_MASS**2) - np.log1p(2 * transfer / ELECTRON_MASS)
    )
    # G4 10.7.3: MuBetheBloch radiative correction starts at1GeV and100keV transfer.
    rate *= np.where((kinetic[:, None] >= 1000.0) & (transfer > 0.1), correction, 1.0)
    lost_range = np.interp(kinetic, energy_grid, range_grid
                           )[:, None] - np.interp(kinetic[:, None] - transfer, energy_grid, range_grid, left=0.0)
    if np.max(transfer) > electron_energy[-1]:
        raise ValueError("Electron-light table does not cover the transfer energy")
    light = np.interp(transfer, electron_energy, electron_yield, left=0.0)
    return rate, lost_range, light, transfer
