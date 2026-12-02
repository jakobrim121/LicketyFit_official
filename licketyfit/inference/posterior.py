"""The physical scalar objective and its domain diagnostics."""

import numpy as np

class PhysicalPosterior:
    """Data NLL plus independent unit-normal priors on scattering coefficients.

    The first seven coordinates describe vertex, direction, range and time; the remaining coordinates are standardized
    bends. Invalid proposals get the established finite rejection value. They cannot be accepted as a fit.
    """
    def __init__(self, model_at, global_size=7):
        self.model_at = model_at
        self.global_size = global_size
        self.calls = 0
        self.diagnostics = dict(invalid_scalar_trials=0, global_stencils=[], latent_timing_stencils=[])

    def __call__(self, state):
        self.calls += 1
        try:
            n = self.global_size
            model = self.model_at(state[:n])
            return (
                float(model.data_nll(state[n:], t0=state[6]) + 0.5 *
                      (state[n:] @ state[n:])) if model is not None else 1e30
            )
        except (ValueError, FloatingPointError, RuntimeError):
            self.diagnostics["invalid_scalar_trials"] += 1
            return 1e30

def checked_state(initial_state, charge_mode, global_size=7):
    """Validate the coordinate layout shared by the search and polish."""
    state = np.asarray(initial_state, dtype=np.float64)
    if (
        state.ndim != 1 or len(state) < global_size + 2 or (len(state) - global_size) % 2
        or not np.all(np.isfinite(state))
    ):
        raise ValueError("Expected finite track coordinates and equal bend blocks")
    if charge_mode not in {"absolute", "shape"}:
        raise ValueError("charge_mode must be absolute or shape")
    return state

def checked_initial_value(objective, state, model_error):
    current = objective(state)
    if not np.isfinite(current) or current >= 1e29:
        detail = "" if model_error is None else ": " + str(model_error())
        raise RuntimeError("Observed seed has no valid muon hypothesis" + detail)
    return current

def parameter_scales(number_of_bends, global_size=7):
    """Physical units per optimization coordinate: mm, radians, mm, ns, sigma."""
    if global_size not in (7, 8):
        raise ValueError("Use seven track coordinates, plus an optional absorption endpoint")
    return np.r_[np.full(3, 50.0), 0.02, 0.02, 40.0, 0.5, np.full(global_size - 7, 40.0), np.ones(number_of_bends)]
