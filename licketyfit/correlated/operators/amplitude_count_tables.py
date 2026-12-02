"""Build unchanged photon-count tables for all amplitude nodes in one pass.

The native loop vectorizes independent integration points on one CPU. Each node keeps its full count probabilities and
the existing adaptive tail test. An unexpectedly large count support falls back to the original builder.
"""

from contextlib import contextmanager
import ctypes
from licketyfit.numerics.native import array_address
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

import licketyfit.correlated.operators.selected_correlated_posterior as fast
from licketyfit.correlated.operators.correlated_amplitude_readout import window_cache
from licketyfit.correlated.operators.correlated_charge import CorrelatedCharge, lognormal_factors

def tables(basis, nodes, cache, compiler):
    physical_count = len(nodes)
    # Six physical nodes use the eight-lane work array. Discard the duplicate columns before their values reach the
    # physical amplitude integral.
    nodes = np.r_[nodes, [nodes[0]] * 2] if physical_count == 6 else nodes
    source = Path(__file__).parent / "kernels/static_charge_tables.cpp"
    library = compiler.load(source, openmp=True)
    if library is None:
        raise RuntimeError(compiler.status[source.name])
    function = library.charge_tables
    function.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 11
    function.restype = ctypes.c_int
    nodes = np.ascontiguousarray(nodes, dtype=float)
    starts = basis.offsets[:-1][np.diff(basis.offsets) > 0]
    packed = basis.packed
    maximum = float(nodes.max(initial=0.0))
    mean = basis.norm * np.max(
        packed[0, starts] + maximum * packed[1, starts] + packed[2, starts] + maximum * packed[3, starts], initial=0.0
    )
    width, cap = min(64, basis.response.shape[1]), basis.response.shape[1]
    while width < cap and mean > 0.0:
        bound = ((width * math.log(mean) - math.lgamma(width + 1) -
                  math.log1p(-mean / (width + 1))) if mean < width else math.inf)
        if bound <= math.log(1e-12):
            break
        width = min(2 * width, cap)
    channels = len(basis.event.charge)
    total, coefficients = np.zeros((channels, len(nodes))), np.zeros((channels, width, len(nodes)))
    edge = np.ascontiguousarray(basis.tables[0][:, -1])
    arrays = (basis.offsets, packed, basis.response, basis.event.charge, *cache, edge, nodes, total, coefficients)
    assert all(a.flags.c_contiguous for a in arrays)
    status = function(channels, packed.shape[1], len(nodes), width, cap, *map(array_address, arrays))
    if status:
        raise ValueError(f"Batched photon-count tables failed: {status}")
    # Match the original NumPy pooling exactly, including its arithmetic order. A later expansion may use the scalar
    # coefficient builder, whose invariant requires this same bitwise total (native FMA can differ).
    canonical = np.zeros((len(nodes), channels))
    live = np.flatnonzero(np.diff(basis.offsets) > 0)
    for k, amplitude in enumerate(nodes):
        mass = packed[0, starts] + amplitude * packed[1, starts]
        later = packed[2, starts] + amplitude * packed[3, starts]
        canonical[k, live] = mass + later
    return canonical[:physical_count], coefficients.transpose(2, 0, 1).copy()[:physical_count]

@contextmanager
def installed():
    original = fast.SharedRatePosterior.calculate

    def calculate(self, state, *, order=32):
        key = tuple(state), order
        if key in self.corrected:
            return original(self, state, order=order)
        _, basis, _, _ = self.base.calculate(state, order=order)
        nodes, probability = basis.quadrature
        nodes = nodes[probability > 0.0]
        # The selected likelihood prepared this exact cache already.
        cache = (basis.gate_cache if isinstance(basis.gate_cache, tuple) else window_cache(basis))
        total, coefficients = tables(basis, nodes, cache, self.fitter.optics.compiler)
        parent = fast.BoundedCharge
        coefficient_bound = np.log(np.maximum(1.0, basis.response.max(axis=1)) * (1.0 + 1e-10))

        class PreparedCharge(parent):
            def __init__(self, basis, amplitude, rate_jacobian, cache, record=None):
                assert basis.norm == basis.event.fixed_light_scale
                self.node = int(np.flatnonzero(nodes == amplitude)[0])
                self.basis, self.amplitude, self.window_cache = basis, amplitude, cache
                self._inputs = None
                self.full_width = basis.response.shape[1]
                self.log_coefficient_bound = coefficient_bound
                self.prefix_builds, self.record = 0, record
                self.readout_scale = float(basis.norm)
                total, coefficient = self.prefix(min(64, self.full_width))
                mean = total * self.readout_scale
                CorrelatedCharge.__init__(
                    self, mean, coefficient, lognormal_factors(mean, rate_jacobian * self.readout_scale)
                )

            @property
            def inputs(self):
                # Only the rare support-growth fallback needs a separate amplitude-pooled copy of every photon arrival
                # array.
                if self._inputs is None:
                    basis, amplitude = self.basis, self.amplitude
                    packed = basis.packed.copy()
                    packed[0] += amplitude * packed[1]
                    packed[2] += amplitude * packed[3]
                    packed[[1, 3]] = 0.0
                    self._inputs = (
                        basis.offsets, packed, basis.response, basis.event.charge, self.window_cache,
                        basis.tables[0][:, -1]
                    )
                return self._inputs

            def prefix(self, width):
                if width <= coefficients.shape[2]:
                    self.prefix_builds += 1
                    return (total[self.node].copy(), coefficients[self.node, :, :width].copy())
                return super().prefix(width)

        with patch.object(fast, "BoundedCharge",
                          PreparedCharge), patch.object(fast, "window_cache", lambda unused: cache):
            return original(self, state, order=order)

    with patch.object(fast.SharedRatePosterior, "calculate", calculate):
        yield
