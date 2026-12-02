"""Reverse the unchanged charge likelihood across amplitude nodes together.

The latent-rate solve and its adjoint retain their checked implementation. Only the final photon-count polynomial
reverse is batched for SIMD execution. Weights are applied before that linear reverse, rather than afterwards.
"""

import ctypes
from licketyfit.numerics.native import array_address
from pathlib import Path

import numpy as np

def reverse(basis, data, coefficient, total, compiler):
    if len(coefficient) == 6:
        # Padding changes work-lane count only. The extra lanes carry exactly zero posterior weight and zero count/total
        # scores.
        data = dict(
            data, nodes=np.r_[data["nodes"], [data["nodes"][0]] * 2], probability=np.r_[data["probability"], 0.0, 0.0]
        )
        coefficient = [*coefficient, *[np.zeros_like(coefficient[0]) for _ in range(2)]]
        total = [*total, *[np.zeros_like(total[0]) for _ in range(2)]]
    source = Path(__file__).parent / "kernels/sparse_count_reverse.cpp"
    library = compiler.load(source, openmp=True)
    if library is None:
        raise RuntimeError(compiler.status[source.name])
    function = library.charge_reverse
    function.argtypes = [ctypes.c_int] * 6 + [ctypes.c_void_p] * 13
    function.restype = ctypes.c_int
    nodes, channels = len(coefficient), len(basis.event.charge)
    width = max(c.shape[1] for c in coefficient)
    scores = np.zeros((channels, width, nodes))
    for k, (weight, value) in enumerate(zip(data["probability"], coefficient)):
        scores[:, :value.shape[1], k] = weight * value
    total_score = np.ascontiguousarray(np.stack(total, axis=1) * data["probability"])
    amplitudes = np.ascontiguousarray(data["nodes"])
    edge = np.ascontiguousarray(basis.tables[0][:, -1])
    gradient, timing = np.zeros((6, basis.packed.shape[1])), np.zeros(basis.packed.shape[1])
    arrays = (
        basis.offsets, basis.packed, basis.response, basis.event.charge, *data["cache"], edge, amplitudes, scores,
        total_score, gradient, timing
    )
    assert all(a.flags.c_contiguous for a in arrays)
    status = function(
        channels, basis.packed.shape[1], nodes, width, basis.response.shape[1], data["cache"][0].shape[1],
        *map(array_address, arrays)
    )
    if status:
        raise ValueError(f"Batched charge reverse failed: {status}")
    return gradient, timing
