LicketyFit
==========

LicketyFit reconstructs particle tracks from water-Cherenkov detector digits.
Open the appropriate runner to set the input, output, worker count, and physics
switches. Start with the `LicketyFit user and source guide <docs/fitter-guide.md>`_
for a first fit, a reference to every runner setting, and a map of the fitting code.

Installation
------------

Use Python 3.11 on Linux x86-64 with AVX-512F and AVX-512DQ. The native
kernels also require GNU C++17 with OpenMP and glibc's vector math library.
Install the pinned dependencies from the source directory::

    python3.11 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python check_environment.py

The source tree includes the detector layouts, response tables and IWCD
seeder weights. Supply your own event data. The first fit on a CPU and
compiler combination builds and caches the native kernels.

On CERN lxplus, select a Python 3.11 environment and start with a small
interactive fit. For larger samples, submit the same runner through HTCondor.
Run ``python check_environment.py`` in the environment and on the host that
will execute the fit. See the
`CERN Batch Service quickstart <https://batchdocs.web.cern.ch/local/quick.html>`_.

For collaboration WCTE ROOT input, initialize the pinned ``analysis_tools``
submodule. The `submodule setup guide <SUBMODULE_SETUP.md>`_ also describes
the pinned WCTE Geometry checkout and the event display.

Running fits
------------

The editable runners also accept command-line paths and overrides. Start with
three events and one CPU worker::

    python run_wcsim_iwcd.py iwcd_digits.npz --limit 3 --output fits_iwcd
    python run_wcsim_wcte.py wcte_digits.npz --limit 3 --output fits_wcte
    python run_wcsim_wcte.py wcte_digits.npz --absolute-yield --limit 3 --output fits_wcte_absolute
    python run_real_wcte.py run2079_observations.npz --limit 3 --output fits_run2079
    python run_real_wcte.py --root /path/to/run2079.root --run 2079 --limit 3
    python run_real_iwcd.py iwcd_digits.npz --calibration iwcd_calibration.json --limit 3

Use ``--start`` and ``--limit`` for a range or ``--events 0 5 23`` for individual
zero-based indices. Each run writes to a new results directory. When increasing
``--workers``, allocate one CPU per worker and size memory from a representative
run on the execution host. Use ``--cache-directory`` to choose a writable location
for compiled kernels and reusable tables. If a job has node-local storage,
set ``LF_LOCAL_WALL_CACHE`` to an existing private directory there to stage
IWCD wall tables for its workers.

For Slurm sites, see the `example job <examples/fit.sbatch>`_.

Simulation inputs
-----------------

The two WCSim runners take trusted NPZ files with one array per event in each
field: ``digi_hit_pmt``, ``digi_hit_charge`` (PE) and ``digi_hit_time`` (ns).
They use WCSim tube IDs and the selected detector's mapping. The IWCD runner
finds its prompt gate from the measured digits. The WCTE runner preserves the
qualified WCSim digit window. Select any simulation truth cuts before
launching. Use truth separately to score fits.

The IWCD simulation preset uses a charge-only ML proposal by default. Set
``USE_ML_SEEDER = False`` for analytic seeding. The fit evaluates all
proposals with the same observed-data likelihood. WCTE uses analytic seeding.

For WCTE, match ``CDS`` in ``run_wcsim_wcte.py`` to the simulation. ``--cds``
uses 97 modules (1,843 PMTs), and ``--no-cds`` uses 106 modules (2,014 PMTs).
WCSim tube numbering changes between the two. Pass ``--wcsim-geofile`` with
the source geometry export to verify the mapping, including for events whose
tube numbers fit inside either range. Digit NPZ tube IDs are zero-based here.

WCTE cosmic muons
-----------------

Set ``COSMIC = True`` in either WCTE runner, or pass ``--cosmic``::

    python run_wcsim_wcte.py digits.npz --cosmic --output fits_cosmic
    python run_real_wcte.py cosmic_hits.npz --cosmic --output fits_cosmic_data

The cosmic fit uses the same WCTE detector layout, source models and
charge-and-time likelihood as the configurable general muon fit. It combines a
finite-track causal timing search with point multilateration. It tries internal
and boundary starts, with a stopping-range search that covers both stopping and
exiting within each start family. The fitted range and the visible water path
are separate.

The fit then tests Cherenkov light from the transparent parts of nearby mPMTs at
water entry, exit, or both. The comparison penalizes extra fitted amplitudes and
the number of crossing hypotheses. In a selected crossing, the timing likelihood
uses PMTs outside the crossed modules. With ``ENABLE_MCS = True``, the current
Fermi--Eyges basis bends the path while keeping the fitted entry line fixed.
That step jointly refines the full range, clock and bends and reprofiles the local
light from crossed modules.

WCTE defaults to an event-specific light scale. WCSim can use its calibration
with ``ABSOLUTE_YIELD = True`` or ``--absolute-yield``. The cosmic fit with free
yield includes reflected light in timing and uses direct and scattered light
for the charge shape. For measured cosmic triggers, supply a preselected hit
file. The ROOT beam input applies the run's beam selection, and cosmic
reconstruction uses the measured prompt window to bound its event clock.
``fit.cosmic`` includes the selected hypothesis and kinematics at the
first water passage, including the tangent of the curved path at exit.
``CDS`` selects the WCSim tube map. ``RETURN_TRUTH`` joins the simulation steps
after reconstruction.
``--uncertainties`` reports local momentum and clock errors conditional on the fitted
line and crossing choice. Coverage of these conditional errors is uncalibrated.
The cosmic batch workers use the system allocator for compatibility with the
native likelihood libraries.

WCTE simulation truth
---------------------

Set ``RETURN_TRUTH = True`` and ``TRUTH_ROOT_FILE`` in ``run_wcsim_wcte.py``,
or use the command line with Uproot installed::

    python run_wcsim_wcte.py digits.npz --truth --truth-root simulation.root --output fits_truth

Use the companion ROOT file from the same WCSim production, with the
``AllSecondaries`` tree of per-step pre/post kinematics. The join uses
``source_event_id`` or ``event_id`` from the NPZ when present and the original
zero-based NPZ row otherwise. Set ``TRUTH_EVENT_ID_OFFSET`` if the ROOT's
``evt`` numbering is shifted. ``TRUTH_PRIMARY_TRACK_ID`` can select a
specific primary when there is more than one.

The runner adds a ``truth`` object to each event in ``results.json``.
``entry`` and ``exit`` describe the first continuous passage through the
selected LF active-water geometry, including its mPMT dome exclusions.
They have a position in mm, time in the WCSim clock in ns, kinetic energy
in MeV, momentum in MeV/c for supported species, and a unit direction.
Values between pre/post step points are interpolated. The step chord
provides a direction when stored directions are unavailable. The output
also includes the primary start, its recorded end, and the chord length
in that water passage. Entry is null for a particle born in active water.
Exit is null for a track whose last recorded point is still in that
passage. The ``status`` field distinguishes missing or ambiguous truth.

By default the spatial conversion uses the selected WCTE layout's water
centre for the WCSim y origin. Supply ``TRUTH_POSITION_OFFSET_MM`` for a
different frame. ``run.source.truth`` records the join and geometry
settings. Fit and worker timing cover reconstruction, with truth joined
after the workers finish.

Real WCTE inputs
----------------

The real WCTE runner accepts collaboration ROOT windows or preselected
NPY, NPZ and pickle hit tables. Use trusted files for pickle-backed data.
In ROOT mode, set ``RUN`` and optionally the ROOT location and
``ANALYSIS_TOOLS_PATH``. The runner loads the collaboration DataLoader and
BeamSelection. Run quality cuts and ACT/TOF or explicit custom PID are applied
before the requested event slice. ``USE_ROOT_GOOD_PMTS = True`` selects the
active PMTs from ``Configuration/good_wcte_pmts`` in the event ROOT. Supply
a survey calibration that covers the listed channels. ``--no-root-good-pmts``
uses the calibration mask and requires it to match the ROOT list.
Initialize ``analysis_tools`` with ``git submodule update --init analysis_tools``.
The runner finds that checkout automatically. Use ``--analysis-tools-path``
to select a different checkout.
``--root`` also accepts ROOT URIs. The preselected-file path accepts these forms:

* Hit rows have geometry ID, ADC charge and calibrated time in ns. An optional
  fourth column supplies a source entry index and a fifth supplies the
  original event number. For a container with several arrays, use ``USER_EVENT_KEY``.
* Prepared NPZ files have numeric ``charge``, ``times`` of shape
  (events, active PMTs), ``bounds`` of shape (events, 2), and the matching
  ``geometry_id`` vector. Optional ``root_entry_index`` and
  ``source_event_id`` fields carry the event identity through the fit.

Run 2079 comes with its 1,579-channel survey mask and calibrated hit
preparation. For another run, set ``CALIBRATION_DIRECTORY`` to the equivalent
survey, active mask, receiver geometry and ``preparation.json`` assets. Real
WCTE profiles the event brightness. The runner exposes particle hypothesis,
general or beam seeding, full-length or absorption fits, charge/time modes,
and fixed parameters. The configurable path uses the established mean-loss
fit. The all-on WCTE WCSim muon preset uses the complete fast likelihood.

Real IWCD inputs
----------------

The real IWCD runner uses analytic seeding and requires an explicit
calibration JSON. Supply trusted NPZ fields ``hit_pmt_id`` (raw acquisition
ID), ``hit_charge_pe`` and ``hit_time_ns``, each indexed by event. Calibrate the
digits to PE and ns before fitting. The prompt time origin is derived from
the mapped digits and the fitted time is reported in the input clock.

The calibration JSON accepts paths relative to the JSON file:

* ``assets_directory`` is an IWCD model root with ``physics/`` and
  ``detectors/``. Its optical assets and QE-weighted tables must agree with the supplied
  layout, water, and measured QE.
* ``layout`` is the flat geometry NPZ with its companion SHA-256 manifest.
  It must be compatible with the IWCD module response assets.
* ``mapping_file`` has columns for raw ID, module slot and one-based PMT
  position in the module.
* ``response`` holds ``gain_pe``, ``spe_width_pe``, ``threshold_pe`` and
  ``digitizer_output_factor``.
* ``timing`` holds arrays ``charge_pe`` and ``sigma_ns`` of the same length.
  ``quantum_efficiency`` holds ``wavelength_nm`` and ``efficiency``, where
  efficiency is a probability from 0 to 1.
* ``seed_light_scale`` and ``refined_light_scale`` are positive scales in
  the fitter's light convention. Optional ``angular_acceptance`` and
  ``reflection_optics`` overrides use the corresponding dataclass fields.

The real IWCD runner requires commissioning of the supplied detector calibration.

Physics switches
----------------

Edit ``ENABLE_DELTA_ELECTRONS``, ``ENABLE_MCS``, ``ENABLE_REFLECTION``,
``ENABLE_PHOTON_SCATTERING`` or ``ENABLE_MICHEL_ELECTRONS`` in the runner.
Delta electrons switch the light produced along the primary track. MCS
switches its transverse bending and residual covariance. Reflection switches
the modeled wall and vessel returns. Photon scattering switches first
molecular interactions and their depletion of direct light. The calibrated
local PMT and vessel response stays active. Michel fitting is enabled for
IWCD and disabled for WCTE, where a delayed-electron model remains unqualified.
Stopping-range and energy-loss physics are required for the fitted momentum.

Optional estimate errors
------------------------

Pass ``--uncertainties`` to any runner, or set ``ESTIMATE_UNCERTAINTIES = True``
in its settings. The default is off. ``fit.uncertainty`` provides per-event
standard errors and the 7-by-7 covariance for vertex, two direction
coordinates, initial momentum, and t0. These are approximate local errors
with unverified coverage. See ``docs/uncertainties.rst`` for the result
fields, units, and Python interface.

Outputs and Python interfaces
-----------------------------

Each batch runner writes one ``results.json`` in the chosen output directory.
``run`` records the source, clock reference, effective settings and units.
``summary`` holds the event counts and CPU and wall timings. Load the result
with ``json.load(stream)["events"]`` to get events in request order.

Each event has an index, an original event ID when available, and a status.
For real WCTE ROOT files it also has the original ROOT entry index.
``fit.estimates`` holds the vertex in mm, unit direction, start time in ns,
initial kinetic energy in MeV and initial momentum in MeV/c. ``fit.track``
gives the visible length, full fitted range and track topology. ``fit.quality``
gives the objective value and its scope, with actual optimizer iterations or
objective evaluations where applicable. The analytic IWCD stop update gives a
null score. Failed events carry a short error. An IWCD fallback can retain a
freshly fitted native track with status ``fallback_native``.

Set ``RETURN_MCS_COEFFICIENTS = True`` or pass ``--mcs-coefficients`` to add
``fit.mcs`` to successful fits. The two arrays of dimensionless fitted
Fermi–Eyges coefficients follow the two reported transverse axes in order.
``ENABLE_MCS`` controls the physics. Worker logs and stage files are temporary.

The existing ``fit.py`` and ``python -m licketyfit_fast`` entry points are
available. In Python, use ``licketyfit.fitter.Fitter`` for the general analytic
model, or reuse a ``licketyfit_fast.WCTEFitter`` context for a sequential WCTE
batch. Use ``WCTEFitter.fit_arrays(charge, times, bounds)`` for prepared data,
with channels in ``fitter.geometry_id`` order. Use worker processes for
concurrent fitting. Use the IWCD runners to get both production fit stages.

``docs/architecture.rst`` maps the code. ``PHYSICS.rst`` explains the
equations and units. Run ``python -m unittest discover -s tests`` for the
source tests and ``python verify_release.py`` to check this snapshot's files.
