"""Reuse identical module-patch geometry across return-light angular modes.

This specialization changes neither quadrature points nor optical weights. The full output arrays keep their original
layout and each patch sums track segments in the original order. An ordinary blacksheet keeps its single mode.
"""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from licketyfit.physics.reflections.wall_illumination import geometry

from licketyfit.physics.reflections.wall_illumination import make_wall_illumination
from licketyfit.physics.reflections.wall_illumination_derivative import make_wall_illumination_reverse

illuminate_unique = make_wall_illumination(unique=True)
differentiate_unique = make_wall_illumination_reverse(unique=True)

@contextmanager
def installed():
    from licketyfit.physics.reflections import curved_reflection
    from licketyfit.inference import bending_derivatives

    original_forward = curved_reflection.illuminate_tree
    original_reverse = bending_derivatives.illuminate_tree_derivative
    cache = {}

    def run(original, optimized, arguments, options):
        start = options.get("albedo_start", -1)
        stride = options.get("albedo_stride", 0)
        table = options.get("albedo_table")
        if not arguments[16] or start < 0 or not stride or table is None:
            return original(*arguments, **options)
        position, normal, area = arguments[:3]
        key = id(position)
        if key not in cache:
            modes = len(table) - 1
            assert len(position) == start + modes * stride
            for data in (position, normal, area):
                assert all(
                    np.array_equal(data[start:start + stride], data[start + m * stride:start + (m + 1) * stride])
                    for m in range(1, modes)
                )
            unique = position[:start + stride].copy()
            cache[key] = position, unique, geometry(unique)
        assert cache[key][0] is position
        replaced = (*arguments[:17], *cache[key][2], *arguments[24:])
        return optimized(*replaced, **options)

    def forward(*args, **kwargs):
        return run(original_forward, illuminate_unique, args, kwargs)

    def reverse(*args, **kwargs):
        return run(original_reverse, differentiate_unique, args, kwargs)

    with patch.object(curved_reflection, "illuminate_tree",
                      forward), patch.object(bending_derivatives, "illuminate_tree_derivative", reverse):
        yield
