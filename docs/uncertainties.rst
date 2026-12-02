Per-event parameter uncertainties
=================================

Every runner accepts ``--uncertainties`` and ``--no-uncertainties``. The
default is off. To enable it in a runner file, set
``ESTIMATE_UNCERTAINTIES = True``. For example::

    python run_wcsim_iwcd.py observations.npz --output results_with_errors --uncertainties

The legacy batch launcher accepts the same options. For sequential Python
fits, use ``licketyfit_fast.WCTEFitter(uncertainties=True)`` and set
``fitter.uncertainties`` between events as needed. The separately configured
IWCD stages can request reporting with
``licketyfit_fast.iwcd.correlated_increment(fitter, hits, native, uncertainties=True)``.

Reading the result
------------------

Each fitted record carries a ``fit["uncertainty"]`` object when requested.
Check its status before reading the values::

    errors = row["fit"]["uncertainty"]
    if errors["status"] == "approximate_uncalibrated":
        sigma_p = errors["standard_errors"]["initial_momentum_mev_c"]
        covariance = errors["covariance"]

The covariance order in ``parameters`` is x0, y0, z0, direction_u,
direction_v, initial_momentum_mev_c, and t0. Vertex errors are in mm,
momentum errors in MeV/c, and time errors in ns. The two direction
coordinates are dimensionless gnomonic coordinates. To propagate their
2-by-2 block to a Cartesian unit-vector covariance, apply
``TangentDirectionChart.direction_jacobian`` on both sides using the chart
in ``direction_chart`` and the two fitted coordinates. IWCD publishes the
fitted t0 in the input clock frame and the same time width in either frame.

``fixed_parameters`` identifies coordinates fixed by the configurable WCTE
hypothesis. They have zero reported variance conditional on that setting.
When a numerical information matrix is unusable or the correlated IWCD
fit falls back to the native estimate, ``status`` is ``unavailable``.
``reason`` describes the failure and the accepted fit is retained.

Information and parameter projection
------------------------------------

The correlated prompt fits reuse the unfloored information already assembled
for a start-of-search step. The prompt likelihood includes charge and timing
summaries, shared light-rate fluctuations, and the integrated electron
amplitude. The active nuisance dimensions include track bending, energy-loss
fluctuation, and free event brightness where fitted. A coordinate held still
for one IWCD search step retains its underlying measurement uncertainty.

For a delayed-stop update the reporter uses the compound-charge information
from the prompt metric used by the update. For a near-wall refinement it
uses that stage's detailed prompt optics. In both cases it adds local
curvature of the stopping likelihood at the returned track. The extra term
is the three-coordinate stop Hessian pulled back through the track endpoint
Jacobian. It includes the available delayed-position measurement and the
containment probability, holding the unobserved tail covariance at the fitted
path. The final report follows the selected IWCD stage.

The configurable WCTE fit builds a local information matrix at the accepted
state. The charge term uses predicted PE rates and the detector's compound
charge response. The timing term uses source-time moments and PMT time
spread. The selected charge and timing switches determine which terms enter.
When the fit normalizes brightness from the event, the charge term profiles
the common light scale. The bending prior and any free absorption endpoint
enter through the full set of free coordinates.

For scaled active coordinates, let I be the resulting precision and R the
Jacobian of the seven reported parameters with respect to those coordinates.
The reporter solves a Cholesky system for R I^-1 R^T, retaining the nuisance
correlations. For the stochastic loss model it includes the derivatives of
momentum with respect to both range and the loss coordinate. The configured
WCTE mean-loss fit uses its particle's mean range-energy relation. The
reporting step accepts finite positive-definite information with a scaled
condition number of at most 1e12. It uses the raw eigenvalues and preserves
the exact zeros from fixed coordinates.

Interpretation
--------------

These are symmetric local error estimates. The correlated search reuses
its approximate prompt curvature at the start, and the configurable WCTE
path uses a light-response approximation. ``information_evaluation``
gives the reference point, and ``information_displacement`` gives the
returned state's displacement in the scaled information metric. Empirical
coverage and stationarity are unverified. The output labels both explicitly.
Use the fit-reconstruction residuals to assess sample-level R68.

Run the covariance, loss, stopping-point, and clock checks with::

    python -m unittest discover -s tests
