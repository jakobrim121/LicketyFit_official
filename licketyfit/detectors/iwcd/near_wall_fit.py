"""Score the joint prompt and stopping signal with the corrected near-wall optics."""

import numpy as np

from ...physics.michel_electrons.fusion import endpoint_differential, path_at, stop_information, stop_nll

class NearJoint:
    def __init__(self, prompt, tail, observed):
        self.prompt, self.tail, self.observed = prompt, tail, observed
        self.values = {}

    def __getattr__(self, name):
        return getattr(self.prompt, name)

    def stop(self, mean, noise):
        return stop_nll(self.tail, self.observed, mean, noise)

    def stop_information(self, state):
        return stop_information(self.prompt.evaluator, state, self.tail, self.observed)

    def scalar(self, state):
        key = tuple(state)
        if key not in self.values:
            path, fixed = path_at(self.prompt.evaluator, state)
            if path is None or path['clipped']:
                val = 1.e30
            else:
                val = self.prompt.scalar(state)
                if val < 1.e29:
                    mean, noise = self.tail.mean_and_noise(path, fixed['residual_covariance'][-1])
                    val += self.stop(mean, noise)
            self.values[key] = val
        return self.values[key]

    def gradient(self, state, iteration, *, navigation):
        g, J, center, precision, record = self.prompt.gradient(state, iteration, navigation=navigation)
        p = endpoint_differential(self.prompt.evaluator, state, self.tail)
        if p is None:
            return g, J, center, precision, record
        mean, noise, response = p
        delta = .05 * np.eye(3)
        partial = np.array([(self.stop(mean + axis, noise) - self.stop(mean - axis, noise)) / .1 for axis in delta])
        return g + response.T @ partial, J, center, precision, record
