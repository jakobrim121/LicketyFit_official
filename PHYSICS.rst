Reading and changing the fitter
==============================

Start with ``licketyfit/fitter.py`` for the event-level sequence. The four
editable runners set the detector, input, and physics switches. The generic
fitter also supports pion, kaon, proton, and abrupt absorption hypotheses.

Read the packages in this order:

1. ``config.py`` constructs detector services once. ``io/hits.py`` maps
   measured tube IDs, PE charge and timestamps into an event.
2. ``physics/energy_loss/material.py`` and ``trajectory/particle.py`` define energy, range,
   visible support and particle identity.
3. ``trajectory/path_factory.py`` and ``trajectory/curved_path.py`` construct
   the bent particle path and its derivatives.
4. ``optics/services.py`` assembles the light models below.
5. ``physics/secondary_electrons/statistics.py`` assembles conditional electron-light statistics.
6. ``readout/amplitude.py`` prepares the observed charge/time likelihood.
7. ``inference/final_objective.py`` combines that likelihood with physical
   priors. ``correlated/iwcd_posterior.py`` adds shared primary-rate fluctuations.
8. ``inference/`` and ``correlated/bounded_search.py`` search this posterior.
   ``io/fit_result.py`` translates coordinates into reported physical values.

Units and fitted coordinates
----------------------------

Geometry and arclength are mm, clocks ns, energy MeV, momentum MeV/c, and charge
uses the detector's reported PE convention. Electron emission tables use yield
per cm. The source-cell width converts the units.

The full muon state has 38 coordinates.

* ``0:3`` gives the vertex and ``3:5`` gives direction in a local tangent chart.
* ``5`` gives the full water-equivalent Cherenkov range. ``6`` is the event clock.
* ``7:31`` holds twelve standardized bending coefficients in each transverse plane.
* ``31`` is the stochastic loss coordinate.
* ``32:34`` holds two electron-source azimuth coordinates.
* ``34`` to ``37`` give polar brightness, longitudinal brightness, angular spread,
  and subthreshold-tail brightness.

The source-field vector is ordered ``[35, 36, 34, 37]`` where it enters the
four-field closure. WCTE's free-brightness fit appends an unregularized log
brightness coordinate at 38. The accepted WCTE source-shape policy fixes the
six coordinates 32:38 to zero. The explicit IWCD correlated increment retains
all six coordinates from its observed-data initializer.

Other species use mean stopping loss. Absorption adds an independent endpoint
after the seven global track coordinates, before the 24 bends. Full range sets
initial energy. Visible emitting arclength follows the bent trajectory to its
first water exit, the Cherenkov threshold, or that abrupt endpoint.

Particle motion and loss
------------------------

``physics/energy_loss/material.py`` owns particle masses and stopping/range tables.
``physics/energy_loss/energy_fluctuations.py`` adds the muon loss coordinate to the mean
energy profile. ``collision_process.py`` constructs physical collision marks.
``loss_density.py`` evaluates their compound-Poisson loss density. The reverse
energy profile fixes the threshold endpoint and changes initial energy and
particle flight time consistently. Invalid or nonmonotone profiles are rejected.

``physics/multiple_scattering/scattering_basis.py`` constructs Fermi--Eyges displacement and slope
modes. Two transverse slope fields define a unit tangent with a positive
longitudinal component. Trapezoidal integration of that tangent defines the
same positions used by emission, geometry clipping and derivatives. Retained
coefficients have independent standard-normal priors.

``physics/multiple_scattering/residual_scattering.py`` supplies the position/slope covariance of
omitted modes. It broadens primary cone residuals. A separate low-rank rate
model describes the correlations that the pointwise broadening alone misses.

Primary Cherenkov light
-----------------------

``physics/cherenkov/emission.py`` supplies the Frank--Tamm threshold/yield factor.
``physics/cherenkov/primary_spectrum.py`` combines each wavelength's cone angle, water
attenuation and group velocity. ``optics/shared_medium.py`` interpolates the
pinned Geant4 group-velocity table in photon energy. The separate IAPWS law
in ``optics/water_dispersion.py`` supplies the inherited molecular model.
QE remains a detector response.

The native spectrum declares WCSim QE method 3. Production ROOT saves a
``PMTQEMethod`` value of 1, but the pinned upstream setter accepts a Boolean:
that value cannot distinguish runtime methods 1--4. The constructor defaults
to method 3. Production macro overrides remain unverified. The saved tuning
factors agree with the tables, and the checked photons do not contradict
method 3's wavelength support. Neither observation proves the full QE law.
See the pinned ``WCSimRootOptions.hh`` and ``WCSimDetectorConstruction.cc``
at https://github.com/WCSim/WCSim/tree/70b5128 for this metadata limitation.

``physics/cherenkov/primary_backend.py`` is the checked array boundary. The C++ family in
``numerics/native/primary_integral.hpp`` integrates a Gaussian cone residual
between path endpoints. Midpoint geometry supplies distance, incidence and
attenuation. Residual scattering and the finite photocathode disk supply its width. Wavelengths and then path intervals accumulate in their defined order.
Output specializations select values, Jacobians or contractions of this same
integral. ``primary_reverse.hpp`` maps weighted rates back to path coordinates.

The primary interval in equations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For receiver ray ``rhat`` and track tangent ``t``, wavelength ``lambda`` has
cone residual ``f = dot(t,rhat) - 1/(beta*n_phase(lambda))``. Its start/end
values are ``f0,f1``. The midpoint cone gradient with respect to receiver
position is ``g = (t - dot(t,rhat)*rhat)/distance``. Project displacement and
slope covariance onto that residual with coefficients ``a=-dot(g,e)`` and
``b=dot(rhat,e)`` in each transverse axis ``e``. The finite disk contributes
``aperture_mm**2 * |g_perpendicular_to_PMT_normal|**2 / 4`` to variance.
This is the Gaussian second-moment approximation to the finite disk.

With that total width ``sigma``, the source interval averages a normal density
along its linearly changing residual. For distinct endpoints this is
``[Phi(f1/sigma)-Phi(f0/sigma)]/(f1-f0)``. Nearly equal endpoints use a stable
three-point integral instead of subtracting almost equal CDFs. The tiny width
floor regularizes the calculation numerically.

Each positive wavelength term then multiplies interval length, Frank--Tamm
emission, QE weight, water survival ``exp(-removal_per_mm*distance)``, PMT
acceptance and the retained inverse-distance/reference-radius factor. Its
arrival time is particle flight to the midpoint plus photon flight using that
wavelength's Geant4 group velocity. Mass and mass-times-time accumulate before
a mean is formed. These pieces are separately named in the native interval
and detector-owned settings. The reverse differentiates those same pieces.

Electron light and source fluctuations
--------------------------------------

``physics/secondary_electrons/electron_cells.py`` partitions the emitting path, including the
subthreshold component. ``electron_kernel.py`` contains one source--receiver
calculation for resolved light, path derivatives and the weighted reverse.
``numerics/native/electron_forward.hpp`` supplies the straight and curved
forwards. Its compile-time policies preserve their interpolation, acceptance
and accumulation arithmetic.
The angular emission table, finite-disk factor, PMT incidence, visible fraction
of a source cell, water absorption and source clock are separate factors.

``physics/secondary_electrons/native_source.py`` constructs a positive angular measure from the
physical collision moments, then applies QE to that same measure.
``positive_rotation.py``, ``quadrature.py`` and ``covariance_projection.py``
control its angular representation, positivity and coherent fluctuations.
``physical_grid.py`` interpolates physical source calculations. Unsupported
cells retain direct solves. ``implicit_response.py`` differentiates those
solves and ``physical_slope_response.py`` selects consistent grid slopes.

Electron amplitude has a gamma continuous component and a zero-source atom.
The likelihood integrates over this amplitude.
The remaining source fields multiply light by positive exponential factors.
``physics/secondary_electrons/fields.py`` maps their coordinates to physical ray weights.

Direct electron timing currently uses one group velocity. Its absorption is
spectrally averaged. A wavelength-dependent electron timing extension remains
research until its ordering, derivatives, fit accuracy and CPU are qualified.

Molecular and wall light
-----------------------

``physics/rayleigh/molecular_transport.py`` constructs indirect light.
``physics/rayleigh/molecular_scattering.py`` supplies the material laws.
``physics/rayleigh/molecular_nodes.py`` builds first-interaction quadrature. With domes,
``physics/cherenkov/cone_panels.py`` splits azimuth at shadow edges. Each
region defaults to four Gauss points unless a caller requests another order. Without domes, fixed-angle sampling
is retained. ``molecular_receiver.py`` integrates receiver response and timing.
IWCD's configured Raman component is off. Electron molecular depletion is not
added independently of a matching scattered-electron component.

``physics/reflections/curved_reflection.py`` separates wall illumination from transfer to
PMTs. ``wall_interval_geometry.py`` owns the emitting interval, conservative
ray support and projected cone width. ``wall_illumination.py`` and its reverse
accumulate their requested outputs. The module geometry can be shared across
outgoing angular modes without merging their physical weights.

Primary and electron return light have separate positive time groupings.
``readout/wall_pullback.py`` differentiates moving adaptive endpoints or a
fixed grid, including redistribution between bins. Matching forward/reverse
policies are essential: changing a time grid requires changing both.

Delayed Michel-electron light
-----------------------------

``physics/michel_electrons/measurement.py`` searches mapped digits from 115 ns
to 18 microseconds after the fitted muon time. It finds a time-of-flight
consistent cluster using the prompt stopping-point prediction, keeps the first
digit per PMT, and makes a robust point-timing estimate. Its measured charge
pattern and acceptance model give a shower direction and approximate electron
energy. The energy proxy chooses a shower profile. The muon's momentum follows
from its fitted range.

``cascade_wavefront.py`` integrates electron energy loss, rotational
scattering, and first-generation bremsstrahlung followed by Compton scattering
or pair conversion. The wavefront delay includes electron flight and the
projection of where photons start. ``finite_shower_geometry.py`` uses two
positive longitudinal quadrature points for the finite-distance change in
receiving area and travel time. The model uses the `NIST liquid-water photon
attenuation coefficients <https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/water.html>`_.

``electron_fit.py`` fits position, direction, and time at the shower energy
estimated above. It profiles the overall charge scale in the spatial pattern.
``late_photoelectron_order.py`` uses observed charge to weight possible
photoelectron counts. At each count it evaluates earliest-photon timing using
the direct pulse and a broad delayed component, convolved with measured PMT
transit-time spread. Low-support or poorly conditioned bursts keep the
simpler estimate and its wider covariance.

``stop_law.py`` propagates the muon from the Cherenkov threshold to its
physical stop using the subthreshold mean displacement and covariance.
``fusion.py`` combines the delayed position and covariance with the prompt
track in the local likelihood metric. A broad outlier component limits
the leverage of mismatched or diffuse bursts. The prompt fit constrains
the visible trajectory and yield. The late flash provides a geometric
constraint on the far endpoint, so it can reduce uncertainty in the range
when the prompt-only fit confounds range with vertex, angle, or light yield.
Near a wall, IWCD can apply the resolved prompt optics and the stop
likelihood together. The subthreshold range table comes from the
`PDG liquid-water muon stopping-power and range tables
<https://pdg.lbl.gov/2024/AtomicNuclearProperties/HTML/water_liquid.html>`_.

Observed likelihood and shared rates
------------------------------------

For a predicted PE mean, detected photoelectron count is Poisson. A detector-specific
response gives measured charge conditional on that count. Timing uses the
charge-conditioned count posterior in ``numerics/native/count_math.hpp``.
``readout/timing_backend.py`` documents the probability model.
``count_timing.cpp`` and ``count_derivative.cpp`` share that count law.
Its generating function assigns the
probability that each physical photon source arrived first. PMT timing spread
is applied after selecting that earliest physical photon. The prompt window
then conditions the measured timing density.

WCTE's selected-digit law also accounts for empty channels whose digit would
fall outside the timestamp window. IWCD retains its compound-charge law and
its event-dependent prompt gate. Repeated IWCD digits combine into charge-weighted timestamps. The likelihood
approximates them with a first-arrival timing law.
The reflection-occupancy mixture in the timing law is also an approximation. WCTE's fitted global brightness differs from
the ordinary initializer's selected-mean normalization.

``correlated/operators/correlated_charge.py`` represents shared positive rates:

    rate_i = mean_i * exp(A_i @ eta - ||A_i||^2 / 2),  eta ~ Normal(0, I).

The response matrix comes from the 56 omitted bending coordinates. Its
lognormal mapping preserves each mean and diagonal variance. Off-diagonal
correlations are approximate. Only direct primary-rate fluctuations enter this
closure. Unresolved return-light and timing fluctuations are limitations.
The latent-rate integral uses a Laplace approximation with mode and
log-Hessian derivatives retained.

``readout/amplitude_integral.py`` integrates electron amplitude. The IWCD
runtime may compress a positive measure within intervals whose charge-floor
branches are unchanged. It retains the full native measure for ordinary
charge, timing and source priors. Count-support growth, integration bounds and
literal fallbacks guard numerical errors.

Search, reconstruction boundaries and edits
-------------------------------------------

Neural networks propose IWCD starting states from observed detector inputs.
Analytic seed searches and recovery also use observations. Truth, photon
ancestry and generator labels belong to external validation tools.
The event clock is fitted and its origin is arbitrary.

Search metrics supply the local curvature used to propose fit updates.
Complete posterior scores decide acceptance. A bounded number of updates does
not certify stationarity. Failure records and fallback diagnostics remain part
of qualification alongside resolution and CPU measurements.

The optional parameter-error report uses a local information matrix and
retains nuisance correlations. IWCD incorporates the stopping likelihood
when it contributes to the returned track. The reported conditional errors
and covariance use the approximation described in ``docs/uncertainties.rst``.

The physics subfolders own the individual emission and propagation laws.
Change detector geometry and calibration in ``detectors/``, observed likelihoods
in ``readout/``, and search logic in ``inference/`` or the detector pipeline.
Physical tables live under ``data/physics`` and detector assets under
``data/detectors``. Their generating assumptions must accompany regenerated
assets. Event truth must never become a runtime input or fitted correction.

For source-model development, ``Fitter(..., exact_source=True)`` selects the
direct IWCD closure instead of its compact physical-source grid. It is a
physics-development control with a different computational cost. It does not
regenerate the underlying scalar, cascade or angular collision assets.
Changing a material, QE or collision law requires regenerating its dependent
physical assets consistently. Construct a fresh fitter and cache after the
change so the cached closures reflect the revised physics.

Native code requires Linux x86_64 with AVX512. Its cache hashes compiler flags,
CPU features, source and transitive local headers. Use a fresh process and
versioned cache when changing physics or imported numerical constants. IWCD's
initializer and correlated stage use separate processes and Numba caches because
their qualified numerical policies differ.
