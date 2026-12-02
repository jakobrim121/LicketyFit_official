"""WCTE's timestamp-selected digits during straight/curved initialization.

The initializer and final fit use the same selected-digit likelihood. Its configured source-group span, fixed/event-mean
light normalization, empty-channel probability and reverse derivatives live in selected_amplitude.py.
"""

from licketyfit import NATIVE_INITIALIZER

import numpy as np
from .event_response import EventResponse
from .selected_fields import SelectedFields

class PromptSelectedResponse(EventResponse):
    requires_all_source_channels = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if ((self.settings.charge_model != "wcsim_r14374_ski" or self.settings.timing_model != "wcte_r14374")
            if NATIVE_INITIALIZER else (
                self.settings.charge_model not in {"wcsim_r14374_ski", "gaussian_censored"}
                or self.settings.timing_model != "wcte_r14374"
            )):
            raise ValueError("Prompt-selected response supports WCTE R14374 only")
        if np.any((self.charge > 0) & ~np.isfinite(self.times)):
            raise ValueError("A positive selected digit requires a finite timestamp")
        self.selection_checks = dict(
            evaluations=0, invalid_source_span=0, invalid_normalization=0, maximum_valid_source_span_ns=0.0,
            maximum_valid_charge_mean_error_pe=0.0
        )

    def charge_nll_with_score(self, expected):
        # The entire joint charge/time term is evaluated by timing_responses.
        return 0.0, np.zeros_like(expected)

    def timing_responses(
        self, prediction, *, base_mass=None, base_time=None, pe_scales=None, time_shifts=0.0, workspace=None,
        expected_pe=None
    ):
        mass = (np.asarray(prediction.base_mass)[None] if base_mass is None else base_mass)
        times = (np.asarray(prediction.base_time)[None] if base_time is None else base_time)
        scales = np.atleast_1d(prediction.pe_scale if pe_scales is None else pe_scales)
        shifts = np.broadcast_to(np.asarray(time_shifts), scales.shape)
        workspace = (self.prepare_reflections(prediction) if workspace is None else workspace)
        if not np.array_equal(workspace.active, np.arange(len(self.charge))):
            raise ValueError("Selected charge needs sources for every channel")
        values = []
        for j, shift in enumerate(shifts):
            basis = SelectedFields(self, mass[min(j, len(mass) - 1)], times[min(j, len(times) - 1)], workspace, shift)
            try:
                values.append(basis.one(1.0)[0])
            except ValueError:
                values.append(1e30)
        return np.asarray(values)

    def source_gradient(self, centre, variants, time_shift, *, field_step):
        """Differentiate branchwise; full trial scores re-sort and reselect atoms."""
        workspace = self.prepare_reflections(centre)
        basis = SelectedFields(self, centre.base_mass, centre.base_time, workspace, time_shift)
        gm, gt = basis.field_gradient()
        gradient = []
        for plus, minus in zip(variants[::2], variants[1::2]):
            dm = (plus.base_mass - minus.base_mass) / (2 * field_step)
            valid = ((centre.base_mass > 0) & np.isfinite(plus.base_time) & np.isfinite(minus.base_time))
            dt = np.zeros_like(gt)
            dt[valid] = (plus.base_time[valid] - minus.base_time[valid]) / (2 * field_step)
            gradient.append(np.sum(gm * dm + gt * dt))
        return np.asarray(gradient)
