"""Reuse photon transport when only the fitted overall brightness changes.

Brightness scales the detected rate; it does not move a photon or change its arrival time. Keep a small exact-coordinate
cache of the light and its packed arrival arrays. Every brightness still gets fresh likelihood probabilities, amplitude
integration, normalization and derivatives.
"""

from copy import copy
from unittest.mock import patch

from licketyfit.correlated.operators.free_brightness_amplitude import FreeBrightnessCoordinate
from licketyfit.readout import selected_amplitude

class BrightnessTransportCache(FreeBrightnessCoordinate):
    def __init__(self, parent, fitter, event, chart, *, law="correlated"):
        photons, arrivals = {}, {}
        original_basis = selected_amplitude.SelectedAmplitude

        def packed_basis(light, kernels):
            key = getattr(light, "brightness_cache_key", None)
            if key is None:
                return original_basis(light, kernels)
            if key not in arrivals:
                arrivals[key] = original_basis(light, kernels)
                return arrivals[key]
            basis = copy(arrivals[key])
            basis.light, basis.model, basis.event = light, light.model, light.event
            # Timing gates depend on the unchanged arrival times and digit observations. The count polynomial also
            # depends on brightness.
            gates = basis.gate_cache
            basis.initialize_selected()
            basis.gate_cache = gates
            basis.polynomial_ready = False
            for name in ("_navigation_adjoint", "_normalization_feature"):
                basis.__dict__.pop(name, None)
            basis.replay, basis.empty_charge, basis.last_error = None, None, None
            light.norm = basis.norm
            return basis

        class SharedPhotons(parent):
            def light(self, state, **kwargs):
                if kwargs:
                    # Thin derivative probes use different optical options.
                    return super().light(state, **kwargs)
                key = tuple(state)
                if key not in photons:
                    photons[key] = super().light(state)
                    # Keep the centre and its four range/clock probes alive until the subsequent brightness derivative
                    # is finished.
                    while len(photons) > 6:
                        expired = next(iter(photons))
                        photons.pop(expired)
                        arrivals.pop(expired, None)
                light = copy(photons[key])
                light.event = self.event
                light.brightness_cache_key = key
                return light

            def calculate(self, *args, **kwargs):
                with patch.object(selected_amplitude, "SelectedAmplitude", packed_basis):
                    return super().calculate(*args, **kwargs)

        super().__init__(SharedPhotons, fitter, event, chart, law=law)
