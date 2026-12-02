"""Reuse identical derivative probes and their already evaluated primary field."""

from contextlib import contextmanager
from unittest.mock import patch

@contextmanager
def installed():
    from licketyfit.inference import final_objective
    import licketyfit.correlated.operators.contracted_rate_response as rate
    import licketyfit.correlated.direct_reverse as direct

    old_thin = final_objective.FinalObjective.thin_basis
    old_primary = rate.primary_model
    old_light = final_objective.PhysicalLight
    old_score = direct.primary_score

    def thin(self, state, center):
        key = (tuple(state), id(center))
        cache = getattr(self, "exact_thin_cache", None)
        if cache is None:
            cache = {}
            self.exact_thin_cache = cache
        if key not in cache:
            result = old_thin(self, state, center)
            cache[key] = (center, result)
            while len(cache) > 8:
                cache.pop(next(iter(cache)))
        result = cache[key][1]
        probes = getattr(self.evaluator, "exact_rate_probe_models", None)
        if probes is None:
            probes = {}
            self.evaluator.exact_rate_probe_models = probes
        probes[tuple(state[:6]) + (float(state[31]), )] = result.model
        while len(probes) > 8:
            probes.pop(next(iter(probes)))
        return result

    def primary(evaluator, state):
        probes = getattr(evaluator, "exact_rate_probe_models", {})
        model = probes.get(tuple(state[:6]) + (float(state[31]), ))
        return model if model is not None else old_primary(evaluator, state)

    def light(*args, **kwargs):
        model = args[0]
        original = model.direct
        calls = []

        def remember(path):
            result = original(path)
            calls.append((path, result))
            return result

        with patch.object(model, "direct", remember):
            result = old_light(*args, **kwargs)
        for path, value in calls:
            if path is result.path:
                result.exact_primary_direct_result = value
        return result

    def score(light, *args):
        cached = getattr(light, "exact_primary_direct_result", None)
        if cached is None:
            return old_score(light, *args)
        original = light.model.direct
        with patch.object(light.model, "direct", lambda path: cached if path is light.path else original(path)):
            return old_score(light, *args)

    with patch.object(final_objective.FinalObjective, "thin_basis",
                      thin), patch.object(rate, "primary_model",
                                          primary), patch.object(final_objective, "PhysicalLight",
                                                                 light), patch.object(direct, "primary_score", score):
        yield
