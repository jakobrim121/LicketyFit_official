"""WCTE likelihood with a free global light scale.

Keep the original 38 physical coordinates and append log brightness at index 38. The brightness has no penalty. Electron
amplitude remains integrated out; one common event brightness is fitted outside that integral. This differs from the old
selected-mean normalization performed separately at each electron amplitude. The same correlated posterior is used at
every trial brightness.
"""

from copy import copy
import numpy as np

from licketyfit.inference.final_objective import SCALES
from licketyfit.inference.final_fit import estimates

class FreeBrightnessCoordinate:
    scales = np.r_[SCALES, 1.0]
    posterior_type = None  # Set by the detector-specific posterior.

    def __init__(self, parent, fitter, event, chart, *, law="correlated"):
        assert hasattr(event, "fixed_light_scale")
        self.fitter, self.event, self.chart = fitter, event, chart
        self.nominal_scale = float(event.fixed_light_scale)
        self.law = law
        self.data_objectives, self.invalid = {}, []
        self.current = None

        class FixedNormalization(parent):
            def light(self, *args, **kwargs):
                light = super().light(*args, **kwargs)
                # Scored readouts and thin optical navigation probes must use the same fitted scale before forming any
                # differences.
                light.norm = float(self.event.fixed_light_scale)
                return light

        self.parent = FixedNormalization

    def at_brightness(self, state):
        state = np.asarray(state, dtype=float)
        assert state.shape == (39, )
        beta = float(state[38])
        if beta not in self.data_objectives:
            scale = self.nominal_scale * np.exp(beta)
            if not np.isfinite(scale) or scale <= 0.0:
                raise ValueError("Invalid free light scale.")
            event = copy(self.event)
            event.fixed_light_scale = float(scale)
            event.selection_checks = dict(event.selection_checks)
            self.data_objectives[beta] = self.posterior_type(self.parent, self.fitter, event, self.chart, law=self.law)
            while len(self.data_objectives) > 4:
                self.data_objectives.pop(next(iter(self.data_objectives)))
        self.current = self.data_objectives[beta]
        return self.current, state[:38].copy()

    def calculate(self, state, *, order=32):
        data, physical = self.at_brightness(state)
        return data.calculate(physical, order=order)

    def scalar(self, state):
        try:
            value = self.calculate(state)[0]
            if np.isfinite(value):
                return float(value)
        except (ValueError, RuntimeError, FloatingPointError) as error:
            self.invalid.append(str(error))
        return 1e30

    def gradient(self, state, iteration, *, navigation):
        data, physical = self.at_brightness(state)
        gradient, old, center, precision, metadata = data.gradient(physical, iteration, navigation=navigation)
        jacobian = np.zeros((len(center), 39))
        if navigation:
            jacobian[:, :38] = old
            jacobian[:len(self.event.charge), 38] = center[:len(self.event.charge)]
        brightness = data.brightness_gradient
        fallback = brightness is None
        if fallback:
            high, low = state.copy(), state.copy()
            high[38] += 1e-5
            low[38] -= 1e-5
            brightness = (self.scalar(high) - self.scalar(low)) / 2e-5
        return (
            np.r_[gradient, brightness], jacobian, center, precision,
            dict(metadata, brightness_coordinate=38, brightness_prior="none", brightness_reverse_fallback=fallback)
        )

    def reported_estimates(self, state):
        data, physical = self.at_brightness(state)
        result = estimates(data.base, physical)
        result.update(
            fitted_light_scale=float(data.event.fixed_light_scale), charge_normalization="free_global_brightness",
            absolute_yield_constraint=False
        )
        return result
