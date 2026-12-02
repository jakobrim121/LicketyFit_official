"""Fixed primary return-time grid, with its matching physical reverse.

Absolute bins preserve the arrival distribution when a faint source enters support. Two positive atoms preserve each
bin's first three moments. The forward rejects light outside the grid instead of clipping it. Clock slopes include
redistribution across bins through the matching reverse.
"""
from contextlib import contextmanager
import math
import os
from pathlib import Path
from unittest.mock import patch

@contextmanager
def installed(fitter, width_ns=0.5, groups=257):
    from licketyfit.inference import final_objective, optical_adjoint
    from licketyfit.numerics.native import compiler as native_compiler
    from licketyfit.readout.wall_pullback import make_wall_pullback

    assert fitter.profile.name in ("WCTE", "IWCD")
    width_ns = float(width_ns)
    if not math.isfinite(width_ns) or width_ns <= 0.0 or groups < 2:
        raise ValueError("The primary time grid needs positive width and at least two groups")
    compiler = native_compiler.NativeCompiler(
        Path(os.environ.get("LF_RESEARCH_CACHE", str(Path.home() / ".cache/licketyfit"))) / "fixed_primary_native",
        fused_arithmetic=fitter.optics.compiler.fused_arithmetic
    )
    source = Path(native_compiler.__file__).with_name("amplitude_prepare.cpp")
    library = compiler.load(source, defines=(f"LF_FIXED_PRIMARY_WIDTH={width_ns}", ))
    if library is None:
        raise RuntimeError(compiler.status[source.name])
    old_prepare = fitter.amplitude_kernels.prepare
    native = library.lf_continuous_wall_prepare
    native.argtypes, native.restype = old_prepare.argtypes, old_prepare.restype
    _, reverse = make_wall_pullback(width_ns, reuse_forward=True)
    old_reverse, old_light = optical_adjoint.wall_vjp, final_objective.PhysicalLight

    def prepare(*args):
        return (native if args[6] == groups else old_prepare)(*args)

    def wall_reverse(*args):
        return (reverse if args[8] == groups else old_reverse)(*args)

    def light(*args, **kwargs):
        if not kwargs.get("literal", False) and kwargs.get("primary_timing_bins") == 16:
            kwargs["primary_timing_bins"] = groups
        return old_light(*args, **kwargs)

    with patch.object(fitter.amplitude_kernels, "prepare",
                      prepare), patch.object(optical_adjoint, "wall_vjp",
                                             wall_reverse), patch.object(final_objective, "PhysicalLight", light):
        yield dict(width_ns=width_ns, groups=groups, span_ns=(groups - 1) * width_ns)
