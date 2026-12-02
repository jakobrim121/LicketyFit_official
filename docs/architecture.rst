Architecture and reading map
============================

Open ``licketyfit/fitter.py`` first. It is the event-level controller for
observed digits, the primary track likelihood, IWCD's correlated and
delayed-stop updates, and the WCTE estimator. ``licketyfit/config.py`` builds
the reusable material, detector and native-kernel services.

Event flow
----------

1. A runner selects a detector, input source, measured response and physics
   switches. The worker loads digit IDs, charge and timing. WCTE can also
   accept arrays prepared in survey channel order.
2. The fitter prepares a prompt event and obtains a starting state from
   observed hits. ``seeding/`` owns the starting proposals. The fit moves the
   common muon model with likelihood and physical priors.
3. WCTE's default simulation fit performs three short native updates and a
   complete correlated update. Its configurable fit uses the earlier
   selectable particle, endpoint and readout path. IWCD runs the native and
   correlated stages in separate one-CPU processes. The second stage receives
   the freshly fitted incumbent and the same observed hits.
4. IWCD builds a delayed stopping-point observation when a qualifying burst
   is present. It can also refine a near-wall track with a more resolved
   detector optical model. The runtime publishes the final estimate,
   diagnostics and failure or fallback status.
5. When requested, ``inference/uncertainty.py`` reports errors for that
   estimate using a local information matrix. IWCD includes the stopping
   term when it contributes to the returned track.

Package map
-----------

* ``physics/cherenkov`` models primary emission, the wavelength-dependent
  cone and the integrated receiver rate.
* ``physics/energy_loss`` builds range, stopping power and stochastic
  collision loss. ``physics/multiple_scattering`` builds muon bending modes
  and the covariance of the modes that were integrated out.
* ``physics/secondary_electrons`` models the optical emission of knock-on
  electrons along the track and the fluctuations tied to energy loss.
* ``physics/rayleigh`` builds the first molecular interaction and
  ``physics/reflections`` builds photon returns from optical surfaces.
* ``physics/michel_electrons`` extracts the delayed burst, models its shower,
  and combines a stopping-point measurement with the prompt fit.
* ``physics/module_crossing`` models light emitted in the WCTE mPMT structure.
* ``detectors/iwcd`` and ``detectors/wcte`` wire detector geometry, clock
  preparation, PMT and vessel response into the common physics. Shared
  geometry and PMT types live in ``detectors/``.
* ``trajectory/`` turns material physics and fit coordinates into the path
  and its derivatives. ``optics/`` combines physical source and transport
  terms into light predictions.
* ``readout/`` evaluates observed charge and timing and maps derivatives
  between the likelihood and each photon contribution.
* ``inference/`` assembles and refines the physical objective. ``correlated/``
  adds the shared photon-rate likelihood and its search operators.
* ``io/`` reads measured data and publishes physical results.
  ``numerics/`` owns interpolation, floating-point scope and native kernels.
* ``licketyfit_fast/`` runs batches, assembles detector contexts and selects
  the numerical settings for each stage. ``runtime_wcte/`` contains WCTE
  selection, measured-hit preparation and cosmic fitting. ``results.py``
  exports the compact result after reconstruction and optional truth matching.

Native kernels use the shared C++ sources and cache by
compiler, CPU, ABI and transitive source hash. Compiled kernels and reusable
optical geometry may be cached across events. Worker roles have separate
Numba caches. Each worker's runtime settings are scoped to that process.

Physics tables live in ``licketyfit/data/physics``. Detector assets live in
``licketyfit/data/detectors``, with the measured WCTE run-2079 overlay under
``calibration/``. See ``PHYSICS.rst`` for model assumptions and edit points.
