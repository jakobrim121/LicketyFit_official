"""Detector construction, observed-digit preparation and batch runtime scope.

Public workflows own their search and call the shared analytic fitter. This object supplies the detector's physics and
numerical services.
"""

from .paths import limit_numerical_threads

limit_numerical_threads()
# These settings must be in place before importing the numerical operators.
from licketyfit.correlated.operators.initializer_settings import configure  # noqa: E402

configure()
import numpy as np  # noqa: E402
from licketyfit.correlated.wcte_pipeline import installed  # noqa: E402

class DetectorEngine:
    """Own detector services and scope numerical choices for a batch.

    Public workflows enter this context before fitting. The IWCD increment constructs its objective directly; WCTE
    supplies its bounded search.
    """
    def __init__(
        self, detector="WCTE", *, absolute_yield=True, cache_directory=None, geometry_file=None,
        real_data_directory=None, search=None, iwcd_options=None, wcte_options=None, wcte_simulation_directory=None
    ):
        self.search = search
        self.detector = str(detector).upper()
        self.absolute_yield = bool(absolute_yield)
        settings = dict(absolute_yield=self.absolute_yield, cache_directory=cache_directory)
        if self.detector == "IWCD":
            from licketyfit.detectors.iwcd.build import build

            if any(
                value is not None
                for value in (geometry_file, real_data_directory, wcte_options, wcte_simulation_directory)
            ):
                raise ValueError("Use IWCD-specific detector and calibration options.")
            self.native = build(**settings, iwcd_options=iwcd_options)
        elif self.detector == "WCTE":
            from licketyfit.detectors.wcte.build import build

            if iwcd_options is not None:
                raise ValueError("IWCD detector options require the IWCD detector.")
            self.native = build(
                **settings, geometry_file=geometry_file, real_data_directory=real_data_directory,
                simulation_data_directory=wcte_simulation_directory, options=wcte_options
            )
        else:
            raise ValueError("Detector must be IWCD or WCTE.")
        self._context = None

    def __enter__(self):
        if self._context is not None:
            raise RuntimeError("This fitter already has an active batch.")
        context = installed(self.native, absolute_yield=self.absolute_yield, search=self.search)
        context.__enter__()
        self._context = context
        return self

    def __exit__(self, *exception):
        context, self._context = self._context, None
        return context.__exit__(*exception)

    def prepare(self, pmt_id, charge_pe, time_ns, *, prompt_bounds=None):
        if self.detector == "IWCD":
            return self.native.prepare(pmt_id, charge_pe, time_ns, prompt_bounds=prompt_bounds)
        mapping = self.native.channels
        unknown = [
            int(tube) for tube in np.unique(pmt_id) if int(tube) + mapping.id_offset not in mapping.raw_to_channel
        ]
        if unknown:
            raise ValueError(
                f"Zero-based WCTE tubes outside the selected geometry: {unknown[:8]}. Check CDS and the WCSim geofile."
            )
        prompt_bounds = (0.0, 30.0) if prompt_bounds is None else prompt_bounds
        lower, upper = map(float, prompt_bounds)
        # Include exact gate endpoints; keep the likelihood's physical bounds.
        selection = np.nextafter(lower, -np.inf), np.nextafter(upper, np.inf)
        charge, times, _ = self.native.prepare(pmt_id, charge_pe, time_ns, prompt_bounds=selection)
        return charge, times, (lower, upper)
