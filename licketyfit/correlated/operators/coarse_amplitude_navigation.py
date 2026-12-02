"""Select an explicit amplitude quadrature for a posterior view.

A view forwards the same emission, priors and readout with a chosen numerical integration order. Matched-search
surrogates may add a constant offset; that offset has zero derivative.
"""

from unittest.mock import patch

class QuadratureView:
    def __init__(self, objective, nodes, offset=0.0):
        self.objective, self.nodes, self.offset = objective, nodes, offset

    def __getattr__(self, name):
        return getattr(self.objective, name)

    def calculate(self, state, *, order=32):
        with patch.object(self.fitter, "amplitude_nodes", self.nodes):
            value, *rest = self.objective.calculate(state, order=order)
        return value + self.offset, *rest

    def scalar(self, state):
        with patch.object(self.fitter, "amplitude_nodes", self.nodes):
            value = self.objective.scalar(state)
        return value + self.offset if value < 1e29 else value

    def gradient(self, state, iteration, *, navigation):
        with patch.object(self.fitter, "amplitude_nodes", self.nodes):
            return self.objective.gradient(state, iteration, navigation=navigation)

    def at_brightness(self, state):
        with patch.object(self.fitter, "amplitude_nodes", self.nodes):
            data, physical = self.objective.at_brightness(state)
        return QuadratureView(data, self.nodes), physical
