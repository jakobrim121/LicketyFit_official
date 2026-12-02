"""Reuse raw photons when initialization hands off to free-brightness fitting.

The preliminary selected-charge normalization and the fitted brightness use the same physical photon field. Only their
readouts differ. Scope this cache to one fit; rebuild every likelihood and normalization from its own event.
"""

from copy import copy

def cached_parent(parent):
    photons = {}

    class CachedPhotons(parent):
        def light(self, state, **options):
            if options or self.background is not None:
                return super().light(state, **options)
            key = (
                id(self.fitter), id(self.chart), id(self.event.charge), id(self.event.times), self.literal,
                self.timing_bins, self.evaluator.angular_order, tuple(state)
            )
            if key not in photons:
                photons[key] = super().light(state)
                while len(photons) > 2:
                    photons.pop(next(iter(photons)))
            light = copy(photons[key])
            light.model = copy(light.model)
            light.model.event = light.event = self.event
            if hasattr(self.event, "fixed_light_scale"):
                light.norm = float(self.event.fixed_light_scale)
            return light

    return CachedPhotons
