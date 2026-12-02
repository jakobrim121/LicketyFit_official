"""Scope the accepted detector-clipped molecular pose derivative."""

from contextlib import contextmanager
from unittest.mock import patch

@contextmanager
def installed(detectors=("IWCD", "WCTE")):
    from licketyfit.inference import molecular_pose_derivatives as module

    original = module.derivatives
    physical = module.physical_derivatives

    def derivative(light, chart, state):
        if light.wall.optics.profile.name not in detectors:
            return original(light, chart, state)
        return physical(light, chart, state, clip_to_water=True)

    with patch.object(module, "derivatives", derivative):
        yield
