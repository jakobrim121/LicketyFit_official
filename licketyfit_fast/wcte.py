"""Public WCTE fitting interface for simulated and calibrated measured hits."""

from contextlib import ExitStack
from pathlib import Path

from .paths import configure

class WCTEFitter:
    """Run the default fast WCTE fit or a configurable muon or species fit.

    The default uses an event-specific light scale. Real data requires that setting and a prepared
    survey-geometry data directory. Keep one instance open with ``with`` across a batch; runtime scopes are
    process-local and must not be used concurrently in threads.
    Set ``uncertainties=True`` to request approximate errors. The setting can be changed between sequential fits.
    """
    def __init__(
        self, *, absolute_yield=False, cache_directory=None, real_data_directory=None, verify_handoff=False,
        simulation_data_directory=None, options=None, uncertainties=False
    ):
        cache = configure("wcte", cache_directory or Path.home() / ".cache/licketyfit-fast/wcte")
        from licketyfit_fast.engine import DetectorEngine
        from licketyfit_fast.runtime_wcte.pipeline import WCTESearch

        self.options = options
        self.uncertainties = bool(uncertainties)
        self._search = WCTESearch() if options is None else None
        self.engine = DetectorEngine(
            search=self._search, absolute_yield=absolute_yield, cache_directory=cache / "kernels",
            real_data_directory=real_data_directory, wcte_simulation_directory=simulation_data_directory,
            wcte_options=options
        )
        self.verify_handoff = bool(verify_handoff)
        self.real_data = real_data_directory is not None
        self._stack = None

    @property
    def geometry_id(self):
        """Channel order required by :meth:`fit_arrays`."""
        return self.engine.native.layout.geometry_id

    def __enter__(self):
        if self._stack is not None:
            raise RuntimeError("This fitter already has an active batch.")
        if self.options is not None:
            self._stack = ExitStack()
            return self
        from licketyfit_fast.runtime_wcte.native_initialization import installed as cheap_start
        from licketyfit_fast.runtime_wcte.handoff_cache import installed as handoff_cache

        stack = ExitStack()
        try:
            stack.enter_context(self.engine)
            self.cache_statistics = stack.enter_context(handoff_cache(verify=self.verify_handoff))
            stack.enter_context(cheap_start(3))
            self._traces = self._search.records
        except BaseException:
            stack.close()
            raise
        self._stack = stack
        return self

    def __exit__(self, *exception):
        stack, self._stack = self._stack, None
        return stack.__exit__(*exception)

    def prepare(self, pmt_id, charge_pe, time_ns, *, prompt_bounds=None):
        """Prepare simulation digits; use real-data preparation for ADC inputs."""
        if self.engine.native.profile.response.charge_model == "gaussian_censored":
            raise ValueError("Use real_data.prepare_event and fit_arrays for real ADC data.")
        return self.engine.prepare(pmt_id, charge_pe, time_ns, prompt_bounds=prompt_bounds)

    def fit(self, pmt_id, charge_pe, time_ns, *, prompt_bounds=None):
        return self.fit_arrays(*self.prepare(pmt_id, charge_pe, time_ns, prompt_bounds=prompt_bounds))

    def fit_arrays(self, charge, times, bounds=None):
        """Fit already prepared PE, times and gate bounds in geometry-ID order."""
        if self.real_data and bounds is None:
            raise ValueError("Real-data fit_arrays requires explicit prompt bounds.")
        if self._stack is None:
            with self:
                return self.fit_arrays(charge, times, bounds)
        from licketyfit.fitter import fit_wcte_arrays

        return fit_wcte_arrays(self, charge, times, (0.0, 30.0) if bounds is None else bounds)
