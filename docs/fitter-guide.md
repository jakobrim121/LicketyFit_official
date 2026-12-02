# LicketyFit user and source guide

LicketyFit (LF) reconstructs charged-particle tracks from digitized photomultiplier tube (PMT) charge and time in water-Cherenkov detectors. Each digit identifies the PMT and records its charge and time. A fit estimates where a track begins, which way it points, when it begins, and its initial momentum and kinetic energy. LF uses a common analytic model of particle transport and light production with separate detector geometry, optical response, and input preparation for two detectors, the Intermediate Water Cherenkov Detector (IWCD) and the Water Cherenkov Test Experiment (WCTE). [IWCD overview](https://www-neutrino.kek.jp/en/project/iwcd/) · [WCTE overview](https://be-dep-ea.web.cern.ch/water-cherenkov-test-experiment)

- [Run your first fit](#run-your-first-fit)
- [Prepare event data and calibration](#prepare-event-data-and-calibration)
- [Set the runner options](#set-the-runner-options)
- [Follow an event through LF](#follow-an-event-through-lf)
- [Read the results](#read-the-results)
- [Find the code by task](#find-the-code-by-task)
- [File reference](#file-reference)

## Run your first fit

Choose the runner that matches the detector and the source of your digits. Edit the settings near the top of that file or use the command-line overrides described below.

| My input | Runner | What to supply |
| --- | --- | --- |
| IWCD WCSim digits | [`run_wcsim_iwcd.py`](../run_wcsim_iwcd.py) | A digit NPZ with WCSim tube IDs |
| WCTE WCSim digits | [`run_wcsim_wcte.py`](../run_wcsim_wcte.py) | A digit NPZ and the matching CDS setting |
| Measured IWCD digits | [`run_real_iwcd.py`](../run_real_iwcd.py) | A calibrated digit NPZ and a detector calibration JSON |
| Measured WCTE hits | [`run_real_wcte.py`](../run_real_wcte.py) | A run number and a collaboration ROOT file or preselected hits. Supply a calibration for runs other than 2079. |

Use Linux x86-64 with AVX-512F and AVX-512DQ, Python 3.11, and GNU C++17 with OpenMP and glibc vector math. From the repository root, create the environment and check that the runtime is available. LF builds the native kernels on first use and reuses the cached libraries on compatible machines. [Pinned dependencies](../requirements.txt) · [Environment check](../check_environment.py)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_environment.py
```

Start with a few events and a new output directory. The examples assume that you have supplied the input paths shown. Each runner also accepts `--help`.

```bash
python run_wcsim_iwcd.py iwcd_digits.npz --limit 3 --output iwcd_first_fit
python run_wcsim_wcte.py wcte_digits.npz --cds --limit 3 --output wcte_first_fit
python run_real_iwcd.py iwcd_hits.npz --calibration iwcd_calibration.json \
    --limit 3 --output iwcd_data_first_fit
python run_real_wcte.py run2079_hits.npz --run 2079 --limit 3 \
    --output wcte_data_first_fit
```

Open `results.json` in the output directory to see the run settings and event records. To scale up, allocate one CPU per worker and use a representative fit on the execution host to size the memory request. Use `--cache-directory` to choose a writable location for compiled kernels and reusable tables. [Slurm example](../examples/fit.sbatch)

When a job has node-local storage, `LF_LOCAL_WALL_CACHE` can point to an existing private directory there. The IWCD workers then share staged copies of the wall tables.

On CERN lxplus, start with a small interactive fit in a Python 3.11 environment. Submit larger samples through HTCondor using the same runner commands, and run the environment check on the execution host. [CERN Batch Service quickstart](https://batchdocs.web.cern.ch/local/quick.html)

## Prepare event data and calibration

### Simulated digits

Both WCSim runners read a trusted NumPy NPZ archive with three aligned fields. Each field contains one array per event. Within an event, the three arrays have the same length and their elements correspond to the same digits.

| Field | Meaning |
| --- | --- |
| `digi_hit_pmt` | WCSim tube ID. Use one-based IDs for the bundled IWCD map and zero-based IDs for WCTE. |
| `digi_hit_charge` | Digitized charge in photoelectrons (PE) |
| `digi_hit_time` | Digitized time in ns |
| `source_event_id` or `event_id` | Optional vector with one integer original event ID per NPZ row |

IWCD derives the prompt window and a temporary time origin from observed light. Its fitted time is converted back to the input clock. WCTE simulation uses a 0–30 ns digit window, so supply digits in the clock convention of that simulation. Apply any desired sample cuts before launching the runner. [Digit mapping](../licketyfit/io/hits.py) · [IWCD event clock](../licketyfit/detectors/iwcd/event_clock.py) · [Batch detector construction](../licketyfit_fast/engine.py)

**WCTE tube numbering depends on the CDS configuration in WCSim.** The digit NPZ uses zero-based tube IDs. With CDS on, the map covers 97 modules and 1,843 PMTs. With CDS off, it covers 106 modules and 2,014 PMTs. The two layouts can assign different tube numbers to the same physical PMT. LF's `CDS` setting selects the layout and map used to interpret the digits. Pass the source geometry export with `--wcsim-geofile` to check the mapping even when all observed tube numbers would fit within both numerical ranges. [Simulation geometry selection](../licketyfit_fast/runtime_wcte/simulation.py) · [CDS-off asset notes](../calibration/wcte_no_cds/README.rst)

### Measured WCTE hits

Choose one of three input forms.

| Form | Required content |
| --- | --- |
| Collaboration ROOT | The runner loads WCTE's `DataLoader` and `BeamSelection`. It applies run quality and particle selection before taking your event slice. Pass a local path or URI with `--root`, or use the configured collaboration path for the run. |
| Preselected NPY, NPZ, or pickle | Supply hit tables with geometry ID, charge in ADC, and time in ns. Optional fourth and fifth columns carry the source ROOT entry and the original event number. Use `USER_EVENT_KEY` to choose the array in a named container. |
| Prepared numeric NPZ | Supply `charge` and `times` arrays of shape `(events, active_pmts)`, `bounds` of shape `(events, 2)` in ns, and the matching `geometry_id` channel vector. Charge is in PE. Optional `root_entry_index` and `source_event_id` vectors preserve event identity. |

Use trusted preselected files, including object-backed NPZ and pickle inputs. For ROOT selection, run `git submodule update --init analysis_tools` from the repository root. LF finds that pinned checkout automatically. To use a different checkout, pass `--analysis-tools-path`. For measured cosmic triggers, supply a preselected hit file so you can choose the triggers independently of the runner's beam selection. [Submodule setup](../SUBMODULE_SETUP.md) · [ROOT selection](../licketyfit_fast/runtime_wcte/selection.py) · [Preselected input formats](../licketyfit_fast/runtime_wcte/event_files.py)

A WCTE geometry ID is `100 * slot + position`, with PMT positions numbered from 0 within each multi-PMT module (mPMT). The bundled run-2079 calibration has a 1,579-channel mask. In ROOT mode the runner can use the ROOT list of good channels, provided the survey covers them. For a new run, provide the corresponding survey, receiver geometry, active mask, and `preparation.json` in `CALIBRATION_DIRECTORY`. [Run-2079 calibration files](../calibration/run2079/README.rst) · [Mask and calibration application](../licketyfit_fast/runtime_wcte/run.py)

For raw hit tables or ROOT windows, LF finds the modal prompt peak and retains a narrow time window about it. For run 2079, the fit preparation takes hits strictly inside the window from 20 ns before the peak to 5 ns after it, clipped to the acquisition interval. The charge conversion uses 143 ADC per PE. A time-of-flight correction from a reference point produces a hit-based event clock. The fitted vertex is free unless you constrain it in the fit options. Prepared numeric inputs supply their own clock and window. [Measured hit preparation](../licketyfit_fast/real_data.py)

### Measured IWCD digits

Supply a trusted NPZ with `hit_pmt_id` (acquisition ID), `hit_charge_pe`, and `hit_time_ns`, each indexed by event. Convert charge and time to PE and ns before fitting. LF uses the calibration to map the active channels. It derives the prompt clock from the hits and uses analytic seeds. Supply an explicit calibration JSON with the following fields. Relative asset paths are resolved from the JSON location. [Measured IWCD calibration loader](../licketyfit/detectors/iwcd/settings.py)

| Calibration field | Content |
| --- | --- |
| `assets_directory` | Root of the detector-specific `physics/` and `detectors/` assets. The optical tables and the tables weighted by quantum efficiency (QE) must match the supplied water, layout, and QE curve. |
| `layout` | Flat geometry NPZ and its companion SHA-256 metadata |
| `mapping_file` | Acquisition ID, module slot, and one-based PMT number in the module |
| `response` | `gain_pe`, `spe_width_pe`, `threshold_pe`, and `digitizer_output_factor` |
| `timing` | Matched arrays `charge_pe` and `sigma_ns` |
| `quantum_efficiency` | Matched arrays `wavelength_nm` and `efficiency`, with efficiencies in `[0, 1]` |
| `seed_light_scale`, `refined_light_scale` | Positive scales in LF's light convention for the seed and refined stages |
| `angular_acceptance`, `reflection_optics` | Optional overrides named for the corresponding response dataclass fields |

## Set the runner options

A **Python setting** is the name to edit near the top of the runner. A **CLI override** is the equivalent option on the command line. Settings with an em dash are edited in Python. The defaults below are the settings shipped with LF.

### Settings shared by all runners

| Python setting | Default | CLI override | What it controls |
| --- | --- | --- | --- |
| `DATA_FILE` | `None` | Positional input path | Digit or hit data to fit. Real WCTE can also resolve a ROOT source from the run settings. |
| `OUTPUT_DIRECTORY` | `results_wcsim_iwcd`, `results_real_iwcd`, `results_wcsim_wcte`, or `results_real_wcte` | `--output` | New directory for `results.json`. |
| `WORKERS` | `1` | `--workers` | Number of independent single-CPU workers. |
| `EVENT_START` | `0` | `--start` | Zero-based first row to fit. For ROOT it counts rows that pass event selection. |
| `MAX_EVENTS` | `None` | `--limit` | Maximum rows from `EVENT_START`. `None` takes the rest. |
| `CACHE_DIRECTORY` | `None` | `--cache-directory` | Persistent numerical cache. `None` uses `~/.cache/licketyfit-fast` by default. |
| `ESTIMATE_UNCERTAINTIES` | `False` | `--uncertainties` / `--no-uncertainties` | Report local standard errors and covariance for the fitted parameters. |
| `RETURN_MCS_COEFFICIENTS` | `False` | `--mcs-coefficients` / `--no-mcs-coefficients` | Report fitted bending coefficients and their two transverse axes. |

Use `--events 0 5 23` to select individual distinct zero-based rows. With `--events`, keep the start at zero and the limit unset. The real WCTE runner applies row selection after ROOT beam selection, or directly to preselected input. [Common parser](../licketyfit_fast/runners.py) · [Batch runtime](../licketyfit_fast/__main__.py)

### Physics switches shared by all runners

The fit always needs particle transport, Cherenkov emission, and detector readout. These five optional effects are set in the runner.

| Python setting | Default | Effect when enabled |
| --- | --- | --- |
| `ENABLE_DELTA_ELECTRONS` | `True` | Include Cherenkov light from knock-on electrons produced along the primary track. |
| `ENABLE_MCS` | `True` | Include multiple Coulomb scattering through fitted transverse modes and the contribution of unresolved modes. |
| `ENABLE_REFLECTION` | `True` | Include modeled photon returns from the detector's optical surfaces. The calibrated local PMT response remains part of the detector model. |
| `ENABLE_PHOTON_SCATTERING` | `True` | Include first molecular interactions in water and the corresponding depletion of direct primary light. |
| `ENABLE_MICHEL_ELECTRONS` | `True` for IWCD, `False` for WCTE | Let a qualifying delayed electron flash constrain the IWCD muon stop. WCTE requires this switch to be `False`. |

[Physics switch definitions](../licketyfit/physics/processes.py) · [Detector and optics services](../licketyfit/config.py)

### IWCD-only settings

| Runner | Python setting | Default | CLI override | What it controls |
| --- | --- | --- | --- | --- |
| WCSim | `USE_ML_SEEDER` | `True` | — | Use the charge-based IWCD neural proposal. The fitter scores seeds with the observed-data likelihood. Set it to `False` for the analytic proposal. |
| Measured | `CALIBRATION_FILE` | `None` | `--calibration` | Required calibration JSON. Measured IWCD always uses analytic seeding. |

[IWCD simulation runner](../run_wcsim_iwcd.py) · [Measured IWCD runner](../run_real_iwcd.py)

### Settings shared by both WCTE runners

| Python setting | Default | CLI override | What it controls |
| --- | --- | --- | --- |
| `FIT_PARTICLE` | `"muon"` | — | Particle hypothesis used for light and transport. Also accepts `"pion"`, `"kaon"`, and `"proton"`. |
| `SEEDING_MODE` | `"general"` | — | Analytic initial poses. `"beam"` uses proposals for the WCTE beam direction and entry region. |
| `INTERACTION_MODE` | `"full_length"` | — | Follow the track to threshold or the water boundary. `"absorption"` adds a free endpoint for an abrupt termination before its full range. |
| `LIKELIHOOD_MODE` | `"charge_time"` | — | Include charge and timing. Alternatives are `"charge_only"` and `"timing_only"`. Timing still uses measured charge to condition the photoelectron count. In `"charge_only"`, the clock defaults to zero unless fixed explicitly. |
| `FIXED_PARAMETERS` | `{}` | — | Hold chosen parameters fixed. A direction example is `{"direction": [0, 0, 1]}`. See allowed keys below. |
| `COSMIC` | `False` | `--cosmic` / `--no-cosmic` | Compare internal and boundary starts and test light from crossed mPMTs. Requires a general, full-length muon fit with charge and free vertex coordinates. |

In the configurable fit, `FIXED_PARAMETERS` accepts `x0_mm`, `y0_mm`, `z0_mm`, `t0_ns`, and a finite, nonzero, three-component `direction`. For general full-length fits, fix at most one of `length_mm`, `full_range_mm`, and `kinetic_energy_mev`. For beam full-length fits, a fixed `length_mm` constrains both fitted range and visible length. For absorption fits, `visible_length_mm` controls the absorption endpoint, and you may independently fix either `full_range_mm` or `kinetic_energy_mev`. Length, range, and energy values must be finite and positive and within the emitting material model's domain. [WCTE option validation](../licketyfit_fast/runtime_wcte/options.py) · [Configurable hypothesis](../licketyfit_fast/runtime_wcte/hypothesis.py)

### WCTE simulation-only settings

| Python setting | Default | CLI override | What it controls |
| --- | --- | --- | --- |
| `ABSOLUTE_YIELD` | `False` | `--absolute-yield` / `--no-yield` | Use the simulation's absolute-light calibration when true. By default the fit determines an overall light scale for the event. |
| `RETURN_TRUTH` | `False` | `--truth` / `--no-truth` | Attach primary-track information from the matching ROOT file after fitting. |
| `TRUTH_ROOT_FILE` | `None` | `--truth-root` | Companion WCSim ROOT file with per-step truth. Required when truth is enabled. |
| `TRUTH_TREE` | `"AllSecondaries"` | `--truth-tree` | Name of the per-step ROOT tree. |
| `TRUTH_EVENT_ID_OFFSET` | `0` | `--truth-event-id-offset` | Integer added to the digit event ID or input row index to match the ROOT `evt` number. |
| `TRUTH_POSITION_OFFSET_MM` | `None` | `--truth-position-offset-mm X Y Z` | Translation in mm from WCSim to the LF frame. The default aligns the WCSim y origin to the selected water centre. |
| `TRUTH_PRIMARY_TRACK_ID` | `None` | `--truth-primary-track-id` | Select a primary track ID when the event has several primaries. |
| `CDS` | `True` | `--cds` / `--no-cds` | Choose the mapping and layout for the CDS setting used to produce the WCSim file. |
| `WCSIM_GEOFILE` | `None` | `--wcsim-geofile` | Source WCSim geometry export used to check tube-to-channel numbering. |

[WCTE simulation runner](../run_wcsim_wcte.py) · [Simulation layout and truth setup](../licketyfit_fast/runtime_wcte/simulation.py)

### Measured WCTE-only settings

| Python setting | Default | CLI override | What it controls |
| --- | --- | --- | --- |
| `RUN` | `2079` | `--run` | Run number used for source resolution, selection, and calibration. |
| `MAX_ROOT_ENTRIES` | `None` | `--root-entries` | Optional cap on input ROOT entries scanned. `MAX_EVENTS` limits the rows fitted after selection. |
| `PARTICLE_SELECTION_LABEL` | `"muon"` | — | Label for ROOT beam event selection. `FIT_PARTICLE` sets the reconstruction hypothesis separately. |
| `SELECTION_MODE` | `"nominal"` | — | Use run-dependent PID cuts, or set `"custom"` to supply explicit cuts. Kaon selection requires custom cuts. |
| `LIGHT_PARTICLE_PID_MODE` | `"act_tof"` | — | Use aerogel Cherenkov (ACT) and time of flight (TOF) for nominal light-particle selection. Also accepts `"act"` and `"tof"`. |
| `CUSTOM_SELECTION_CUTS` | `[]` | — | For custom mode, give a nonempty list of `[branch, comparison, threshold]` lists accepted by the collaboration selector. |
| `USE_ROOT_GOOD_PMTS` | `True` | `--root-good-pmts` / `--no-root-good-pmts` | In ROOT mode, use `Configuration/good_wcte_pmts` as the active channel list. With `False`, the calibration mask must match that list. |
| `COLLABORATION_ROOT_FILE` | `None` | `--root` | Explicit ROOT path or URI. Leave the positional input and `DATA_FILE` unset when using this setting. |
| `USER_EVENT_KEY` | `""` | `--event-key` | Array or object key for a preselected event container. |
| `CALIBRATION_DIRECTORY` | `None` | `--calibration-directory` | WCTE calibration directory. The built-in default is for run 2079. |
| `ANALYSIS_TOOLS_PATH` | `None` | `--analysis-tools-path` | Override the pinned submodule location for collaboration ROOT selection. |

The measured runner fits an event-specific light scale in all modes. ROOT selection settings apply to collaboration ROOT inputs. Prepared hit tables and numeric NPZ inputs carry events already selected by the caller. [Measured WCTE runner](../run_real_wcte.py) · [ROOT source and PID](../licketyfit_fast/runtime_wcte/selection.py) · [Measured launch](../licketyfit_fast/runtime_wcte/run.py)

## Follow an event through LF

Start in [`licketyfit/fitter.py`](../licketyfit/fitter.py) to follow a single event. [`licketyfit/config.py`](../licketyfit/config.py) constructs the detector, material, and optics once per fitting context. The [batch runtime](../licketyfit_fast/__main__.py) schedules the event workers and publishes the results.

```mermaid
---
config:
  flowchart:
    nodeSpacing: 28
    rankSpacing: 28
    padding: 9
    wrappingWidth: 180
---
flowchart TD
    accTitle: Fit workflow
    accDescr: Prompt hits seed an iterated fit. WCTE simulation truth can join the output after fitting.
    digits["PMT digits"] --> seed["Prepare hits and seed a track"]
    seed --> fit["Predict light and score"]
    fit -->|"Update"| fit
    fit -->|"Accept"| export["Track estimates in results.json"]
    truth["Optional WCTE truth"] -.-> export
```

*Figure 1. Event reconstruction. The optional ROOT truth join happens after the reconstruction and uses the event identity.*

### 1. Prepare hits and propose a track

The detector map translates acquisition IDs or WCSim tube IDs into the ordered geometry used by the likelihood. Prompt preparation combines selected digits into per-channel charge and time and retains empty channels. The empty channels help distinguish a track that illuminates the detector correctly from one that predicts hits where none were recorded. IWCD also keeps the original mapped digits available for the delayed-light search. [Channel mapping and prompt preparation](../licketyfit/io/hits.py) · [IWCD event clock](../licketyfit/detectors/iwcd/event_clock.py) · [Observed event response](../licketyfit/readout/observed_event.py)

Seeding proposes a vertex, a direction, a range, and a start time for the search. General WCTE seeding gets candidate poses from timing and the light pattern. Beam seeding uses the known beam arrangement to propose poses. IWCD has analytic finite-track wavefront seeds. Its simulation runner can also use a charge-based neural proposal, which is evaluated and refined using the physical likelihood. [WCTE analytic poses](../licketyfit/seeding/wcte.py) · [IWCD wavefront seed](../licketyfit/seeding/iwcd/wavefront_seed.py) · [IWCD network](../licketyfit/seeding/iwcd/network.py)

### 2. Turn the fitted coordinates into a track

The track starts at $\mathbf{x}_0$ with fitted time $t_0$. Its direction is a unit vector. Inside the optimizer, two coordinates $u,v$ vary the direction around a local anchor $\mathbf{a}$ with perpendicular axes $\mathbf{e}_1,\mathbf{e}_2$. In a fixed chart,

```math
\widehat{\mathbf{d}}(u,v) =
\frac{\mathbf{a}+u\mathbf{e}_1+v\mathbf{e}_2}{\sqrt{1+u^2+v^2}}.
```

The range coordinate determines the initial kinetic energy $K_0$ through the material model. The conversion includes a stochastic loss coordinate in the full muon fit. The configurable WCTE model uses the particle’s mean range–energy relation. With rest energy $mc^2$, the momentum and particle flight time obey

```math
p_0 c = \sqrt{K_0(K_0+2mc^2)},
\qquad
\frac{\mathrm{d}t_{\mathrm{particle}}}{\mathrm{d}s} = \frac{1}{\beta(s)c}.
```

Here $s$ is arclength, $c$ is the vacuum speed of light, and $\beta$ is the particle speed as a fraction of $c$. As the particle loses energy, the light yield and cone angle change. LF keeps the full water-equivalent Cherenkov range distinct from the arclength that actually emits in active water. [Direction chart](../licketyfit/trajectory/direction.py) · [Stopping tables](../licketyfit/physics/energy_loss/material.py) · [Stochastic loss](../licketyfit/physics/energy_loss/energy_fluctuations.py)

```mermaid
---
config:
  flowchart:
    nodeSpacing: 28
    rankSpacing: 28
    padding: 9
    wrappingWidth: 180
---
flowchart TD
    accTitle: Visible length and range for an exiting track
    accDescr: Emission follows the track to the water exit. Equivalent range extends to Cherenkov threshold.
    start["Fitted start"] -->|"Visible path"| edge["Water exit"]
    edge -.->|"Equivalent range"| endp["Cherenkov threshold"]
```

*Figure 2. An exiting track. The full fitted range extends to threshold in the water model. The dotted segment represents equivalent range for reporting energy. The light prediction uses the path through active water. A contained track reaches threshold in the water, and an absorption hypothesis can terminate its light earlier.* [Track and clipping coordinates](../licketyfit/trajectory/particle.py) · [Curved path](../licketyfit/trajectory/curved_path.py)

**Multiple Coulomb scattering (MCS).** LF builds transverse position and slope modes from Fermi–Eyges scattering along the energy-loss profile. The full muon model retains twelve bending coefficients per transverse plane. The configurable WCTE model uses four per plane when MCS is enabled. Each coefficient has a unit-normal prior. An omitted-mode covariance describes unresolved displacement and slope, which broaden the predicted cone. The correlated muon likelihood also propagates part of that covariance into common light-rate fluctuations across channels. [Bending basis](../licketyfit/physics/multiple_scattering/scattering_basis.py) · [Omitted-mode covariance](../licketyfit/physics/multiple_scattering/residual_scattering.py) · [Path assembly](../licketyfit/trajectory/path_factory.py)

### 3. Predict photoelectrons and arrival times

Cherenkov emission starts where the track speed exceeds the phase speed of light in water. At wavelength $\lambda$, the cone and the local Frank–Tamm yield factor are

```math
\cos\theta_C(\lambda,s) = \frac{1}{\beta(s)n_{\mathrm{phase}}(\lambda)},
\qquad
w(\lambda,s) = \left[1-\frac{1}{\beta(s)^2n_{\mathrm{phase}}(\lambda)^2}\right]_+.
```

The brackets denote the positive part. The cone formula applies above threshold. The spectral integration weights the emitted photons by wavelength, attenuation, and PMT quantum efficiency (QE). LF integrates emission over track intervals and accounts for receiver incidence, the finite photocathode, and detector-specific shadowing and response. For spectrally resolved primary light, a photon’s propagation time uses the group velocity at its wavelength. [Emission factor](../licketyfit/physics/cherenkov/emission.py) · [Primary spectrum](../licketyfit/physics/cherenkov/primary_spectrum.py) · [Primary interval kernel](../licketyfit/numerics/native/primary_integral.hpp)

```mermaid
---
config:
  flowchart:
    nodeSpacing: 28
    rankSpacing: 28
    padding: 9
    wrappingWidth: 180
---
flowchart TD
    accTitle: Prompt optical prediction
    accDescr: Primary and secondary sources travel by direct or indirect paths before the detector response is applied.
    track["Track and speed"] --> primary["Primary cone"]
    track --> delta["Delta electrons"]
    primary --> direct["Direct light"]
    delta --> direct
    primary --> scatter["Scattered light"]
    primary --> wall["Surface returns"]
    delta --> wall
    direct --> receiver["PMT response"]
    scatter --> receiver
    wall --> receiver
    receiver --> pe["Predicted PE and times"]
```

*Figure 3. Prompt light in the full optical model. The transport paths depend on the detector and enabled physics. The diagram describes direct and reflected electron light and the primary molecular-scattering term.*

| Model | Contribution to the prediction |
| --- | --- |
| Primary Cherenkov emission | Shape, brightness, and time of the primary particle’s cone along the path. [Primary integration interface](../licketyfit/physics/cherenkov/primary_backend.py) |
| Knock-on electrons | Additional prompt light when collisions along the track send secondary electrons above threshold. Uses a positive angular source with collision-linked fluctuations. This light belongs to the same prompt event as the primary cone. [Electron source](../licketyfit/physics/secondary_electrons/native_source.py) · [Electron propagation](../licketyfit/physics/secondary_electrons/electron_kernel.py) |
| Molecular transport | Direct primary light depleted by scattering and a first-interaction calculation for photons redirected towards PMTs. Rayleigh scattering is the main configured contribution. [Molecular transport](../licketyfit/physics/rayleigh/molecular_transport.py) |
| Reflections and local detector optics | Model the redistribution and additional flight time of surface returns. The detector supplies the walls, shadowing, PMT optics, and local collection details. [Curved reflection](../licketyfit/physics/reflections/curved_reflection.py) · [IWCD optical settings](../licketyfit/detectors/iwcd/settings.py) · [WCTE optical settings](../licketyfit/detectors/profiles.py) |

[`optics/services.py`](../licketyfit/optics/services.py) assembles the source and transport models. [`optics/physical_light.py`](../licketyfit/optics/physical_light.py) assembles optical predictions for the full physics fit. The optical models supply rates and times that the electronics models convert into digit probabilities. The packaged simulation presets use distinct response models for the IWCD R12199 and WCTE R14374 PMTs. [Detector presets](../licketyfit/detectors/profiles.py)

### 4. Score the observed digits and update the track

For a predicted mean photoelectron count, LF uses a Poisson count law and the detector’s charge response conditional on that count. The model accounts for signals below digitization threshold. Timing uses the count distribution conditional on observed charge to model the earliest photon from the predicted light components, then applies the PMT time spread and the prompt-window condition. The selected-digit WCTE law includes hits that would fall outside the time window in its empty-channel probability. In IWCD, repeated digits in the prompt gate become charge-weighted times and are modeled with an approximate first-arrival law. [Count and timing model](../licketyfit/readout/timing_backend.py) · [Charge and amplitude setup](../licketyfit/readout/amplitude.py)

Let $\theta$ be the fitted state and $D$ the selected digits and empty-channel observations. The optimizer minimizes a negative log posterior of the form

```math
\mathcal{J}(\theta) = -\log p(D\mid\theta) - \log p(\theta) + \mathrm{constant}.
```

The likelihood and prior terms depend on the route and switches. The full correlated muon fit accounts for shared variation in direct primary light with a positive latent-rate model. It also integrates over an uncertain electron-light amplitude. A WCTE fit with free yield adjusts a common event brightness, so relative illumination and arrival times can constrain the track even when the total PE is uncertain. [Full objective](../licketyfit/inference/final_objective.py) · [Correlated rate model](../licketyfit/correlated/operators/correlated_charge.py) · [Amplitude integral](../licketyfit/readout/amplitude_integral.py)

| Route | How the search proceeds |
| --- | --- |
| IWCD, simulated or measured | Fit a native prompt incumbent. Pass it and the same observed event to the correlated worker for a bounded increment. Use the delayed-stop and near-wall stages when applicable. These stages run in separate one-CPU processes with separate numerical caches. [Stage controller](../licketyfit_fast/iwcd.py) · [Event fitter](../licketyfit/fitter.py) |
| WCTE WCSim with default hypothesis and physics options | Use three short native initialization updates and one complete correlated update. The light-scale and optional reporting settings can be changed within this route. [Native initialization](../licketyfit_fast/runtime_wcte/native_initialization.py) · [Correlated search](../licketyfit_fast/runtime_wcte/pipeline.py) |
| Configurable WCTE | Use the selected species, mean-loss transport, endpoint, and charge/time settings. This is the route for measured WCTE and nondefault WCTE simulation fit options, with a dedicated search for cosmic mode. [Configurable likelihood and optimizer](../licketyfit_fast/runtime_wcte/hypothesis.py) |

A local metric proposes track updates in the correlated fit, and likelihood scores determine acceptance. These searches have a bounded update budget. Configurable WCTE fits use BOBYQA for local optimization. [Bounded search](../licketyfit/correlated/bounded_search.py) · [Optimizer adapter](../licketyfit/_vendor/nlopt/nlopt.py)

### 5. Refine the stop or test a boundary-start hypothesis

#### IWCD delayed Michel electron

A stopped muon can decay to a charged electron or positron. That secondary particle can make a delayed flash near the muon’s **physical stop**. The prompt Cherenkov track only extends down to threshold. LF estimates the short unobserved tail using subthreshold muon range and scattering and propagates its uncertainty into the stop prediction. [Tail model](../licketyfit/physics/michel_electrons/stop_law.py)

```mermaid
---
config:
  flowchart:
    nodeSpacing: 28
    rankSpacing: 28
    padding: 9
    wrappingWidth: 180
---
flowchart TD
    accTitle: IWCD delayed stop constraint
    accDescr: Predict the stop from the prompt track and estimate it from the delayed flash, then combine the constraints.
    prompt["Fitted prompt track"] --> tail["Propagate to the stop"]
    tail --> predicted["Predicted stop"]
    digits["Delayed digits"] --> flash["Cluster and fit the electron flash"]
    flash --> observed["Measured stop"]
    predicted --> update["Update the prompt track"]
    observed --> update
```

*Figure 4. The predicted and measured stops each carry a position covariance. The delayed flash supplies a second spatial constraint on the endpoint. The prompt track provides the initial location for finding the delayed cluster.*

1. For a prompt track that stops in water, search digits from 115 ns to 18 µs after the fitted muon time. Use photon-flight-corrected times to find a coherent burst. Keep the first digit per selected PMT and fit an initial point and time. [Burst selection](../licketyfit/physics/michel_electrons/measurement.py)
2. Use the angular charge pattern to estimate an electron direction and energy proxy. The proxy selects a shower profile. The shower model includes rotational electron scattering and bremsstrahlung conversions, and the detailed flash fit combines the charge pattern with a count-dependent earliest-photon timing model. It fits the flash position, direction, and time, with the common charge scale profiled out. When the detailed fit has insufficient support, LF can use a simpler position estimate and covariance. [Shower transport](../licketyfit/physics/michel_electrons/cascade_wavefront.py) · [Flash fit](../licketyfit/physics/michel_electrons/electron_fit.py) · [First-photoelectron timing](../licketyfit/physics/michel_electrons/late_photoelectron_order.py)
3. Compare the measured flash position with the predicted muon stop. The local track covariance gives the correlation of the stop with range, vertex, and direction. A narrow component models an associated flash, and a broad component reduces the influence of displaced or unrelated light. Near boundaries the update also uses containment information. The result can change range and hence the inferred muon momentum. [Stop updater](../licketyfit/physics/michel_electrons/stop_update.py) · [Stop likelihood and update](../licketyfit/physics/michel_electrons/fusion.py)

In the linear, narrow-component limit, let $C_\theta$ be the local prompt track covariance, $H$ the Jacobian of the predicted stop with respect to the track state, and $\mathbf r$ the measured minus predicted stop position. The basic update is

```math
\Delta\theta = C_\theta H^{\mathsf T}
\left(H C_\theta H^{\mathsf T}+C_{\mathrm{tail}}+C_{\mathrm{flash}}\right)^{-1}\mathbf r.
```

$C_{\mathrm{tail}}$ describes the unobserved part of the muon trajectory and $C_{\mathrm{flash}}$ describes the delayed measurement. The implementation weights narrow and broad updates, accounts for containment, and checks that the updated path remains feasible. It can apply a containment-only update when a delayed measurement is unavailable or disabled. The near-wall stage can instead update the track using the detailed prompt optics and the stopping likelihood together. [Fusion implementation](../licketyfit/physics/michel_electrons/fusion.py) · [IWCD near-wall stage](../licketyfit/detectors/iwcd/wall_refinement.py)

#### WCTE cosmic muons

Set `COSMIC = True` in either WCTE runner or pass `--cosmic`. LF compares tracks that start inside the tank with tracks that enter from outside. It considers stopping and exiting for each start family. A causal track-timing search and point multilateration propose poses. For nearby mPMTs at the water interfaces, it tests additional Cherenkov light from transparent module materials. A complexity penalty accounts for the extra amplitudes and tested hypotheses. In a selected crossing, timing uses PMTs outside the crossed modules. With MCS enabled, the fit can refine the full range, time, and bends conditional on the entry line, with the crossing light reprofiled. [Cosmic fitting](../licketyfit_fast/runtime_wcte/cosmic_fit.py) · [Module hypothesis selection](../licketyfit_fast/runtime_wcte/cosmic.py) · [Module crossing models](../licketyfit/physics/module_crossing/)

With a free event light scale, the cosmic charge shape uses direct and scattered light, and the timing includes reflected light. The fitted start of a boundary-entry event is its first active-water entry. The reported exit direction accounts for the tangent of the fitted path there. [Cosmic optical model and crossings](../licketyfit_fast/runtime_wcte/cosmic.py)

```mermaid
---
config:
  flowchart:
    nodeSpacing: 28
    rankSpacing: 28
    padding: 9
    wrappingWidth: 180
---
flowchart TD
    accTitle: WCTE cosmic track hypotheses
    accDescr: Compare internal or boundary starts, test module light, then refine the selected fit.
    seed["Seed cosmic tracks"] --> inside["Internal start"]
    seed --> boundary["Boundary start"]
    inside --> water["Compare stopping and exiting tracks"]
    boundary --> water
    water --> modules["Test module-crossing light"]
    modules --> fit["Select and refine the fit"]
```

*Figure 5. WCTE cosmic search. A fit can select the water-only hypothesis or a model with entry, exit, or both module crossings.*

## Read the results

Each of the four runners writes one `results.json`. The root object contains `schema_version`, `run`, `summary`, and `events`. Results appear in the requested order. [Batch exporter](../licketyfit_fast/results.py)

| Top-level field | How to read it |
| --- | --- |
| `schema_version` | Result format version. This package writes version 1. |
| `run` | Detector, source, clock reference, effective settings, and units. A release identifier is included when `RELEASE.json` is available. |
| `summary` | Counts of requested, complete, failed, and native-fallback events. Includes mean event CPU, worker CPU, total CPU, and wall time. Event CPU covers preparation, fitting, and collection in the worker. Total CPU includes setup and compiler children. The reported timing ends before the truth join and result export. |
| `events` | Event records with an index, status, and fit if a track is available. Original event and ROOT entry IDs are included when supplied. |

Read `index` as a zero-based row in the input to the batch fitter. When the measured WCTE runner prepares a selection from ROOT or hit tables, it writes the selected events into a temporary batch, so the index counts those prepared rows. Use `source_event_id` and `root_entry_index` when available to join back to the source, and consult `run.source.selection` for the requested slice or pick list. [Measured preparation](../licketyfit_fast/runtime_wcte/run.py) · [Result identities](../licketyfit_fast/results.py)

| Event status | Meaning |
| --- | --- |
| `complete` | The fit finished and the record contains `fit`. |
| `fallback_native` | IWCD retained the native prompt fit after the correlated stage failed for this event. |
| `failed` | The event has an `error` field with a short failure message. |

### Track estimates and fit quality

| Field | Contents |
| --- | --- |
| `fit.estimates` | `x0`, `y0`, `z0` in mm. `cx`, `cy`, `cz` are direction cosines. `t0` is in ns in the reported clock. `initial_momentum_mev_c` and `initial_kinetic_energy_mev` use the energy reference reported below. |
| `fit.track` | `visible_length_mm`, `full_range_mm`, `topology`, and `energy_reference`. An absorption fit includes `absorption_length_mm`. A boundary-entry cosmic uses energy at the first water entry. |
| `fit.quality` | `posterior_nll`, `score_scope`, and optimizer information when available. The optimizer may report `iterations` or `objective_evaluations`, depending on the search. |

Read `score_scope` alongside the objective value. An analytic IWCD delayed-stop update can return a final track with `posterior_nll: null` because it applies a local update to the prompt state. A near-wall joint fit reports its joint score. [Physical quantities](../licketyfit/io/fit_result.py) · [Score reporting](../licketyfit_fast/results.py)

The following example reads the successful and native-fallback tracks and keeps their status available.

```python
import json
from pathlib import Path

path = Path("wcte_first_fit/results.json")
with path.open() as stream:
    result = json.load(stream)

for event in result["events"]:
    event_id = event.get("source_event_id", event["index"])
    if "fit" not in event:
        print(event_id, event["status"], event.get("error", ""))
        continue
    track = event["fit"]["estimates"]
    print(event_id, event["status"], track["initial_momentum_mev_c"])
```

### Optional fit fields

- **`fit.mcs`** appears with `--mcs-coefficients`. If fitted, the basis is `fermi_eyges_kl`, and the two arrays of dimensionless `coefficients` follow the reported `transverse_axes` in order. The stochastic muon model can also return `energy_loss_coordinate`. Check `status` for `fitted`, `disabled`, or `unavailable`. The reporting flag leaves the model controlled by `ENABLE_MCS`. [MCS export](../licketyfit_fast/results.py)
- **`fit.uncertainty`** appears with `--uncertainties`. Check `status` before using `standard_errors` or `covariance`. See [Parameter uncertainty](#parameter-uncertainty).
- **`fit.cosmic`** reports the selected `start_hypothesis`, first `water_entry`, and `water_exit` in a cosmic fit. When a module crossing is selected, `interfaces` identifies the crossed slots at the water boundaries. An internal start has a null entry. A track that stops in its first water passage has a null exit. [Cosmic geometry reporting](../licketyfit_fast/runtime_wcte/cosmic_fit.py)

### Parameter uncertainty

The uncertainty report describes local curvature around the chosen fit or its information reference. The seven-parameter covariance is ordered by the `parameters` field. Its usual order is `x0`, `y0`, `z0`, `direction_u`, `direction_v`, `initial_momentum_mev_c`, and `t0`. Vertex errors use mm, momentum uses MeV/c, and time uses ns. Direction coordinates are dimensionless. To express their covariance in Cartesian direction cosines, project it with the direction Jacobian at the fitted coordinates in the reported chart. [Direction Jacobian](../licketyfit/trajectory/direction.py)

LF uses the local precision on the free fit coordinates, including nuisance parameters that are active in the model. If $I$ is that precision and $J$ maps from the active coordinates to the reported quantities, the projected approximation is

```math
C_{\mathrm{reported}} \simeq J I^{-1} J^{\mathsf T}.
```

LF solves a linear system to get this covariance. An accepted IWCD delayed or near-wall update adds local information from the stop model. The configurable WCTE route builds its local information at the accepted state using the chosen charge and timing terms. [Uncertainty implementation](../licketyfit/inference/uncertainty.py) · [WCTE information](../licketyfit/inference/wcte_information.py)

- `approximate_uncalibrated` supplies symmetric local errors and their covariance. Check `information_evaluation` for the reference point. These errors have unverified coverage. A deliberately fixed fit parameter has zero conditional variance.
- `partial` describes the cosmic result. It supplies a two-parameter `conditional_covariance` for momentum and time conditional on the fitted geometry and selected crossing hypothesis. Vertex and direction errors are null.
- `unavailable` can occur if the information is unusable or IWCD falls back to its native track. Keep the track and use the optional `reason` to diagnose the error report.

[Detailed uncertainty fields and methods](uncertainties.rst) · [Cosmic uncertainty](../licketyfit_fast/runtime_wcte/cosmic_uncertainty.py)

### WCTE WCSim truth

For digits from one WCSim production, pass its matching per-step ROOT file. Preserve original event IDs when filtering or reordering the digit NPZ.

```bash
python run_wcsim_wcte.py wcte_digits.npz --truth --truth-root wcte_steps.root \
    --limit 3 --output wcte_with_truth
```

The join matches the digit source event ID, or its original row index if absent, plus `TRUTH_EVENT_ID_OFFSET` to the ROOT `evt` value. It identifies the primary by parent and track ID and intersects the recorded step chords with the first continuous passage through active water, including mPMT dome exclusions. The input tree needs `evt`, `parent`, `trk`, `x_cm`, `y_cm`, `z_cm`, `t_ns`, and `ke_MeV`, plus the `post_` counterparts of the position, time, and energy branches. Stored step directions are used when available, with the step chord as a fallback. [Truth schema and join](../licketyfit_fast/runtime_wcte/truth.py) · [Active-water steps](../licketyfit/detectors/wcte/segments.py)

An event's `truth` record contains its match status and IDs. When available, `primary_start` and `primary_end` describe the full recorded primary, and `entry`, `exit`, and `active_water_length_mm` describe the active-water passage. A kinematic point can include `position_mm`, `time_ns`, `kinetic_energy_mev`, `momentum_mev_c`, and a unit `direction`. `entry` is null for a particle born in active water. `exit` is null when the last recorded point is still in that passage. Compare fitted and true kinematics at the same physical reference. If a ROOT join fails at the run level, the exporter preserves the completed fits in `results.json` and records the error under `run.source.truth`. [Truth point construction](../licketyfit_fast/runtime_wcte/truth.py) · [Batch export](../licketyfit_fast/__main__.py)

## Find the code by task

| I want to understand or change… | Start here |
| --- | --- |
| Which fit an input runs | [Four runner settings](#set-the-runner-options), [shared launcher](../licketyfit_fast/runners.py), and [event controller](../licketyfit/fitter.py) |
| Which PMTs exist and which channels participate | [Detector layout](../licketyfit/detectors/layout.py), [digit mapping](../licketyfit/io/hits.py), [WCTE simulation map](../licketyfit_fast/runtime_wcte/simulation.py), and [WCTE measured mask](../licketyfit_fast/real_data.py) |
| How LF seeds a track | [Seeding reference](#seeding) |
| How energy, range, and scattering determine the path | [Energy loss](#energy-loss), [multiple coulomb scattering](#multiple-coulomb-scattering), and [trajectory](#trajectory) |
| Where a photon yield or arrival time comes from | [Optical assembly](#optical-assembly), then [Cherenkov emission](#cherenkov-emission), [prompt secondary electrons](#prompt-secondary-electrons), [molecular scattering](#molecular-scattering), or [reflections](#reflections) |
| How a PMT signal becomes a likelihood | [Detector response](#shared-detector-models), [readout](#readout), and [correlated likelihood and search](#correlated-likelihood-and-search) |
| How delayed IWCD light or WCTE cosmic light is fitted | [Delayed Michel electrons](#delayed-michel-electrons), [module crossing](#module-crossing), and [WCTE runtime](#wcte-runtime) |
| How LF chooses the track and reports errors | [Inference](#inference), [parameter uncertainty](#parameter-uncertainty), and [input and result translation](#input-and-result-translation) |
| Which tables describe the physics and geometry | [Bundled fitting assets](#bundled-fitting-assets) and [WCTE calibration overlays](#wcte-calibration-overlays) |

**Python entry points.** Use [`licketyfit.fitter.Fitter`](../licketyfit/fitter.py) to build a shared analytic fitter, or use [`licketyfit_fast.WCTEFitter`](../licketyfit_fast/wcte.py) as a context manager for sequential WCTE events. `WCTEFitter.fit_arrays(charge, times, bounds)` takes prepared arrays in `fitter.geometry_id` order. Use separate worker processes to fit concurrently. For the production two-stage IWCD workflow, start with its runner. [Detector-engine setup](../licketyfit_fast/engine.py)

**Command-line interfaces.** [`fit.py`](../fit.py) and [`python -m licketyfit_fast`](../licketyfit_fast/__main__.py) both invoke the shared batch launcher and use the batch JSON format. [`python -m licketyfit`](../licketyfit/__main__.py) calls the direct analytic CLI and writes one JSON record per line. Use the four editable runners for the workflows in this guide. [Direct CLI](../licketyfit/cli.py)

**Changing the underlying physics.** Follow the material, detector, and response assets through their loaders before altering a table or calibration. Several tables share assumptions about water, QE, geometry, and collision physics. Keep those assumptions consistent across regenerated tables and their metadata. Use a fresh fitting context and cache for a changed model. [Model equations and dependencies](../PHYSICS.rst) · [Native cache keys](../licketyfit/numerics/native/compiler.py)

## File reference

Paths are relative to the repository root. Each group covers the files in the named directory, with separate groups for subdirectories. Click a file name to open it on GitHub.

- [Entry points and batch runtime](#entry-points-and-batch-runtime) · [Core fitter and optimizer bindings](#core-fitter-and-optimizer-bindings) · [Input and result translation](#input-and-result-translation)
- [Seeding](#seeding) · [Trajectory](#trajectory) · [Shared detector models](#shared-detector-models)
- [Particle and light physics](#particle-and-light-physics) · [Optical assembly](#optical-assembly) · [Readout](#readout)
- [Inference](#inference) · [Correlated likelihood and search](#correlated-likelihood-and-search) · [Numerics](#numerics)
- [Bundled fitting assets](#bundled-fitting-assets) · [WCTE calibration overlays](#wcte-calibration-overlays) · [Batch example](#batch-example)

### Entry points and batch runtime

Editable runners configure a fit. The shared launcher stages work and coordinates the numerical processes.

| File | Role in fitting |
| --- | --- |
| [`RELEASE.json`](../RELEASE.json) | Release identifier and supported workflows. The exporter includes the snapshot name in run metadata. |
| [`check_environment.py`](../check_environment.py) | Reports the installed runtime, compiler, optimizer, and required CPU features before fitting. |
| [`fit.py`](../fit.py) | Calls the shared batch launcher used by the runner scripts. |
| [`requirements.txt`](../requirements.txt) | Pins Python libraries for numerics, optimization, and ROOT input. |
| [`run_real_iwcd.py`](../run_real_iwcd.py) | User settings and CLI for measured IWCD digits with measured calibration and analytic seeding. |
| [`run_real_wcte.py`](../run_real_wcte.py) | User settings and CLI for measured WCTE. Selects the input run, event selection, channel mask, calibration, and track hypothesis. |
| [`run_wcsim_iwcd.py`](../run_wcsim_iwcd.py) | User settings and CLI for simulated IWCD digits, including IWCD physics and the optional network seeder. |
| [`run_wcsim_wcte.py`](../run_wcsim_wcte.py) | User settings and CLI for simulated WCTE digits, including CDS geometry, event light scale, and optional truth. |

| File | Role in fitting |
| --- | --- |
| [`licketyfit_fast/__init__.py`](../licketyfit_fast/__init__.py) | Makes the WCTE fitting context available as `licketyfit_fast.WCTEFitter`. |
| [`licketyfit_fast/__main__.py`](../licketyfit_fast/__main__.py) | Executes batch fits. Validates options, dispatches stages and workers, collects fit records, and invokes result export. |
| [`licketyfit_fast/engine.py`](../licketyfit_fast/engine.py) | Builds detector contexts and prepares per-event observations for the shared fitter. |
| [`licketyfit_fast/iwcd.py`](../licketyfit_fast/iwcd.py) | Builds the two IWCD numerical contexts and passes the observed digits and prompt result to the correlated update. |
| [`licketyfit_fast/paths.py`](../licketyfit_fast/paths.py) | Configures each worker's thread count, stage-specific numerical mode, and Numba cache directory. |
| [`licketyfit_fast/real_data.py`](../licketyfit_fast/real_data.py) | Loads the measured WCTE survey and mask, prepares calibrated channel charge and times, and derives a clock from the observed hits. |
| [`licketyfit_fast/results.py`](../licketyfit_fast/results.py) | Builds the public result fields, preserves input IDs, and streams one versioned JSON document. |
| [`licketyfit_fast/runners.py`](../licketyfit_fast/runners.py) | Shares CLI flags and selection arguments between the four runners and launches the batch runtime. |
| [`licketyfit_fast/wcte.py`](../licketyfit_fast/wcte.py) | Provides the reusable WCTE context for simulated digits or prepared measured arrays. |
| [`licketyfit_fast/worker.py`](../licketyfit_fast/worker.py) | Runs one isolated fit stage, handles per-event failures, and returns worker receipts and staged fit records. |

#### IWCD runtime

Numerical policies for the correlated IWCD worker, including support bounds and reuse of expensive calculations.

`licketyfit_fast/runtime_iwcd/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit_fast/runtime_iwcd/__init__.py) | Package namespace for the IWCD runtime policies. |
| [`adaptive_support.py`](../licketyfit_fast/runtime_iwcd/adaptive_support.py) | Retries a correlated update with a larger count table if the previous support bound fails. |
| [`amplitude_panels.py`](../licketyfit_fast/runtime_iwcd/amplitude_panels.py) | Compresses the electron-amplitude integration measure within intervals that share the same charge-floor branches. |
| [`empty_charge_polynomial.py`](../licketyfit_fast/runtime_iwcd/empty_charge_polynomial.py) | Assembles empty-PMT charge polynomials with reusable response data. |
| [`empty_charge_workspace.py`](../licketyfit_fast/runtime_iwcd/empty_charge_workspace.py) | Caches preparation for evaluating the empty-channel charge law. |
| [`literal_arbitration.py`](../licketyfit_fast/runtime_iwcd/literal_arbitration.py) | Accelerates the full scalar score used to choose between competing native seeds. |
| [`optical_reverse_runtime.py`](../licketyfit_fast/runtime_iwcd/optical_reverse_runtime.py) | Installs a scalar optical reverse pass for physical fit gradients. |
| [`positive_amplitude_quadrature.py`](../licketyfit_fast/runtime_iwcd/positive_amplitude_quadrature.py) | Builds positive Gaussian quadrature for marginalizing the electron amplitude. |
| [`primary_wall_reverse.py`](../licketyfit_fast/runtime_iwcd/primary_wall_reverse.py) | Differentiates IWCD wall light on its adaptive time grid using the prepared time moments. |
| [`wall_reverse_runtime.py`](../licketyfit_fast/runtime_iwcd/wall_reverse_runtime.py) | Selects the wall-light reverse calculation during the IWCD correlated stage. |

#### WCTE runtime

Detector-specific input adapters, configurable likelihoods, the cosmic search, and the optional simulation truth join.

`licketyfit_fast/runtime_wcte/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit_fast/runtime_wcte/__init__.py) | Package namespace for the WCTE runtime and input adapters. |
| [`cosmic.py`](../licketyfit_fast/runtime_wcte/cosmic.py) | Builds and scores water and module-crossing alternatives, profiles the extra light, and reports water interfaces. |
| [`cosmic_fit.py`](../licketyfit_fast/runtime_wcte/cosmic_fit.py) | Compares internal and boundary-start candidates that stop or exit, then refines the selected cosmic track. |
| [`cosmic_search.py`](../licketyfit_fast/runtime_wcte/cosmic_search.py) | Implements the local cosmic-pose optimizer and the refinement of range, clock, and bends. |
| [`cosmic_uncertainty.py`](../licketyfit_fast/runtime_wcte/cosmic_uncertainty.py) | Reports local momentum and time uncertainty conditional on the chosen cosmic geometry. |
| [`event_files.py`](../licketyfit_fast/runtime_wcte/event_files.py) | Reads trusted preselected WCTE hit containers and writes prepared observation arrays. |
| [`handoff_cache.py`](../licketyfit_fast/runtime_wcte/handoff_cache.py) | Reuses an identical likelihood evaluation during the WCTE native-to-correlated handoff. |
| [`hypothesis.py`](../licketyfit_fast/runtime_wcte/hypothesis.py) | Applies particle, range, endpoint, fixed-parameter, and charge/time selections in configurable WCTE fits. |
| [`native_initialization.py`](../licketyfit_fast/runtime_wcte/native_initialization.py) | Sets the cheaper native initialization budget for the default WCTE simulation path. |
| [`options.py`](../licketyfit_fast/runtime_wcte/options.py) | Validates WCTE hypothesis options, allowed fixed parameters, and restrictions on cosmic mode. |
| [`pipeline.py`](../licketyfit_fast/runtime_wcte/pipeline.py) | Chooses the free coordinates of the default correlated WCTE search and applies its bounded update. |
| [`run.py`](../licketyfit_fast/runtime_wcte/run.py) | Resolves measured WCTE input, calibration, and PMT mask, then prepares and launches the batch. |
| [`selection.py`](../licketyfit_fast/runtime_wcte/selection.py) | Reads collaboration ROOT windows and runs data quality cuts and particle selection using calibrated ACT or TOF information. |
| [`simulation.py`](../licketyfit_fast/runtime_wcte/simulation.py) | Chooses CDS-on or CDS-off geometry and checks tube numbering against an optional WCSim geometry export. |
| [`truth.py`](../licketyfit_fast/runtime_wcte/truth.py) | Matches simulation events to primary ROOT steps and interpolates kinematics at first active-water crossings after fitting. |

### Core fitter and optimizer bindings

An event enters the shared physics through the fitter. The optimizer adapter makes the external NLopt dependency available to the searches.

| File | Role in fitting |
| --- | --- |
| [`licketyfit/__init__.py`](../licketyfit/__init__.py) | Defines the numerical mode selected when the shared package loads. |
| [`licketyfit/__main__.py`](../licketyfit/__main__.py) | Entry point for the direct analytic CLI at `python -m licketyfit`. |
| [`licketyfit/cli.py`](../licketyfit/cli.py) | Runs the direct analytic fit on selected digit events and writes JSON lines. |
| [`licketyfit/config.py`](../licketyfit/config.py) | Assembles reusable detector, material, optical, and numerical services for a fitter. |
| [`licketyfit/fitter.py`](../licketyfit/fitter.py) | Controls event preparation, seeding, primary track optimization, and IWCD or WCTE-specific fit stages. |

| File | Role in fitting |
| --- | --- |
| [`licketyfit/_vendor/__init__.py`](../licketyfit/_vendor/__init__.py) | Namespace for wrappers around external numerical dependencies. |

| File | Role in fitting |
| --- | --- |
| [`licketyfit/_vendor/nlopt/__init__.py`](../licketyfit/_vendor/nlopt/__init__.py) | Makes the NLopt wrapper available under the fitter's established imports. |
| [`licketyfit/_vendor/nlopt/nlopt.py`](../licketyfit/_vendor/nlopt/nlopt.py) | Imports the BOBYQA optimizer interface from the pinned external NLopt package. |

### Input and result translation

The shared input layer converts observed digits to channel arrays. Result helpers convert internal track coordinates to physical units.

`licketyfit/io/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/io/__init__.py) | Namespace for observed data input and fit-result translation. |
| [`fit_result.py`](../licketyfit/io/fit_result.py) | Converts fit coordinates into public vertex, direction, energy, range, time, and topology. |
| [`hits.py`](../licketyfit/io/hits.py) | Defines digit inputs, reads NPZ observations, maps PMT IDs, and combines hits in a prompt window. |
| [`json_output.py`](../licketyfit/io/json_output.py) | Converts NumPy values and non-finite numbers into JSON-compatible values. |

### Seeding

Propose a physically plausible starting track from the measurements. The fitted result comes from the subsequent likelihood search.

`licketyfit/seeding/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/seeding/__init__.py) | Namespace for observed-data track proposals. |
| [`analytic.py`](../licketyfit/seeding/analytic.py) | Searches analytic starting states for fits and recovery attempts. |
| [`block_search.py`](../licketyfit/seeding/block_search.py) | Searches small groups of pose or range parameters in a straight-track frame. |
| [`causal_time.py`](../licketyfit/seeding/causal_time.py) | Estimates a starting clock using the finite track and photon flight times. |
| [`cosmic.py`](../licketyfit/seeding/cosmic.py) | Builds WCTE cosmic line proposals using causal digit times and receiver positions. |
| [`initialization.py`](../licketyfit/seeding/initialization.py) | Chooses a detector-specific seed and checks for anomalous fitted event times. |
| [`objective.py`](../licketyfit/seeding/objective.py) | Evaluates the straight seed likelihood in seven local coordinates. |
| [`physical_refinement.py`](../licketyfit/seeding/physical_refinement.py) | Ranks IWCD network outputs and refines them with a straight physical track. |
| [`point_energy_bank.py`](../licketyfit/seeding/point_energy_bank.py) | Proposes a bank of ranges and nearby vertices from the point-timing solution. |
| [`point_source.py`](../licketyfit/seeding/point_source.py) | Localizes a point-like light source by robust timing multilateration. |
| [`projection.py`](../licketyfit/seeding/projection.py) | Projects proposed vertices into water while preserving the seed energy. |
| [`search_context.py`](../licketyfit/seeding/search_context.py) | Assembles observed event inputs and shared services used by the seed searches. |
| [`time_profile.py`](../licketyfit/seeding/time_profile.py) | Varies the seed clock while reusing the optical rates and relative arrival times. |
| [`wcte.py`](../licketyfit/seeding/wcte.py) | Proposes general or beam track poses for configurable WCTE fitting. |

#### IWCD seed proposals

IWCD includes a network proposal, an analytic wavefront seed, and specialized proposals for concentrated light.

`licketyfit/seeding/iwcd/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/seeding/iwcd/__init__.py) | Namespace for IWCD-specific starting hypotheses. |
| [`concentrated_runtime.py`](../licketyfit/seeding/iwcd/concentrated_runtime.py) | Offers an additional seed for events whose prompt charge is concentrated on a few modules. |
| [`concentrated_seed.py`](../licketyfit/seeding/iwcd/concentrated_seed.py) | Uses delayed light geometry to propose a seed for concentrated prompt events. |
| [`module_wavefront_seed.py`](../licketyfit/seeding/iwcd/module_wavefront_seed.py) | Uses the pattern within IWCD modules to localize the prompt front. |
| [`network.py`](../licketyfit/seeding/iwcd/network.py) | Loads network weights, computes proposals from observed charge, and connects them to physical seed refinement. |
| [`wavefront_seed.py`](../licketyfit/seeding/iwcd/wavefront_seed.py) | Constructs an analytic finite-track seed using measured arrival times and charge. |

### Trajectory

The trajectory layer exposes track state, kinematics, water clipping, and fitted path coordinates to the optical model.

`licketyfit/trajectory/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/trajectory/__init__.py) | Namespace for track coordinates, kinematics, and path construction. |
| [`curved_path.py`](../licketyfit/trajectory/curved_path.py) | Integrates the fitted scattering slopes into a curve and clips the emitting path. |
| [`direction.py`](../licketyfit/trajectory/direction.py) | Maps two local gnomonic fit coordinates to a unit direction and evaluates their Jacobian. |
| [`kinematics.py`](../licketyfit/trajectory/kinematics.py) | Samples slowing, particle flight time, and Cherenkov cone on the path grid. |
| [`particle.py`](../licketyfit/trajectory/particle.py) | Defines the common physical track state for muons, pions, kaons, and protons. |
| [`path_factory.py`](../licketyfit/trajectory/path_factory.py) | Combines material-dependent path arrays with bends and boundary navigation. |
| [`path_interpolation.py`](../licketyfit/trajectory/path_interpolation.py) | Evaluates path coordinates and their bend derivatives at optical source locations. |
| [`straight_extent.py`](../licketyfit/trajectory/straight_extent.py) | Resolves the emission interval of a straight track from its range and water chord. |
| [`transverse_frame.py`](../licketyfit/trajectory/transverse_frame.py) | Constructs the right-handed frame used by fitted bends. |

### Shared detector models

Detector profiles supply geometry, active water, acceptance, and PMT properties. The common code consumes these through the shared interfaces below.

`licketyfit/detectors/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/detectors/__init__.py) | Namespace for shared and detector-specific geometry and response. |
| [`angular_acceptance.py`](../licketyfit/detectors/angular_acceptance.py) | Evaluates detector-specific angular acceptance of incident light. |
| [`convex_intersections.py`](../licketyfit/detectors/convex_intersections.py) | Performs half-space containment and finds the first crossed surface of a convex region. |
| [`layout.py`](../licketyfit/detectors/layout.py) | Loads the flat detector geometry, tube and module properties, and active-water arrays. |
| [`path_boundary.py`](../licketyfit/detectors/path_boundary.py) | Clips a sampled curved path at its first exit from the active water. |
| [`photocathode.py`](../licketyfit/detectors/photocathode.py) | Provides the IWCD R12199-02 effective photocathode surface for primary light. |
| [`photon_boundary.py`](../licketyfit/detectors/photon_boundary.py) | Builds boundary arrays for optical photon navigation and first interactions. |
| [`pmt_tables.py`](../licketyfit/detectors/pmt_tables.py) | Contains WCSim single-photoelectron charge CDFs used by the digit response. |
| [`profiles.py`](../licketyfit/detectors/profiles.py) | Defines the packaged detector presets and their geometry, calibration, PMT, and physics settings. |
| [`quantum_efficiency.py`](../licketyfit/detectors/quantum_efficiency.py) | Evaluates wavelength-dependent detection efficiency for stock and measured curves. |
| [`receiver_geometry.py`](../licketyfit/detectors/receiver_geometry.py) | Matches a response atlas to the geometry by PMT coordinates and orientation. |
| [`reflection_surfaces.py`](../licketyfit/detectors/reflection_surfaces.py) | Constructs the blacksheet patches and their orientations for wall return light. |
| [`transit_time.py`](../licketyfit/detectors/transit_time.py) | Defines measured or parameterized first-digit time spread as a function of charge. |
| [`volume.py`](../licketyfit/detectors/volume.py) | Implements the active-water envelope, boundary queries, and constrained fit steps. |

#### IWCD detector

IWCD-specific calibration, time preparation, PMT and module optics, and the detailed near-wall stage.

`licketyfit/detectors/iwcd/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/detectors/iwcd/__init__.py) | Namespace for IWCD detector adaptations. |
| [`build.py`](../licketyfit/detectors/iwcd/build.py) | Connects the IWCD material, response, and detector optics to the correlated fitter. |
| [`event_clock.py`](../licketyfit/detectors/iwcd/event_clock.py) | Finds the observed prompt time origin and transforms states between local and input clocks. |
| [`medium.py`](../licketyfit/detectors/iwcd/medium.py) | Configures the detector's Rayleigh, Raman, and direct survival settings and their spectral tables. |
| [`module_return.py`](../licketyfit/detectors/iwcd/module_return.py) | Computes primary-light returns from IWCD module reflectors. |
| [`multiple_returns.py`](../licketyfit/detectors/iwcd/multiple_returns.py) | Computes additional positive groups for successive returns inside IWCD. |
| [`native_receiver_derivatives.py`](../licketyfit/detectors/iwcd/native_receiver_derivatives.py) | Differentiates incidence and the original photocathode geometry with respect to track pose. |
| [`near_pupil.py`](../licketyfit/detectors/iwcd/near_pupil.py) | Evaluates a near-field correction to the solid angle of the refracted pupil. |
| [`near_wall_fit.py`](../licketyfit/detectors/iwcd/near_wall_fit.py) | Builds the objective that combines detailed near-wall prompt optics with stop information. |
| [`receiver_derivatives.py`](../licketyfit/detectors/iwcd/receiver_derivatives.py) | Provides pose derivatives for the refracted and original IWCD pupils. |
| [`reflector_response.py`](../licketyfit/detectors/iwcd/reflector_response.py) | Loads the angular receiver throughput with the IWCD reflector-cone contribution. |
| [`settings.py`](../licketyfit/detectors/iwcd/settings.py) | Loads IWCD process flags and translates a measured-calibration JSON into a detector configuration. |
| [`wall_refinement.py`](../licketyfit/detectors/iwcd/wall_refinement.py) | Selects the near-wall regime, applies resolved optics, and runs the joint prompt-and-stop refinement. |
| [`wavefront_centroid.py`](../licketyfit/detectors/iwcd/wavefront_centroid.py) | Loads the effective direct-light receiver from the refracted pupil's position and time moments. |

#### WCTE detector

WCTE-specific geometry and receiver setup, including the dome exclusions used by track reconstruction and truth.

`licketyfit/detectors/wcte/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/detectors/wcte/__init__.py) | Namespace for WCTE detector adaptations. |
| [`build.py`](../licketyfit/detectors/wcte/build.py) | Configures WCTE calibration, receiver optics, and prompt source services. |
| [`initializer.py`](../licketyfit/detectors/wcte/initializer.py) | Sets up the WCTE analytic initializer and compact collision-light model. |
| [`intersections.py`](../licketyfit/detectors/wcte/intersections.py) | Implements compiled water intersections with the WCTE mPMT dome exclusions. |
| [`photocathode.py`](../licketyfit/detectors/wcte/photocathode.py) | Defines WCTE module constituent geometry and finite photocathode receiver placement. |
| [`segments.py`](../licketyfit/detectors/wcte/segments.py) | Clips step chords to find continuous passages through WCTE active water. |

### Particle and light physics

Each physics subpackage owns a production, propagation, or material model. The process settings are shared across detectors.

`licketyfit/physics/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/physics/__init__.py) | Namespace for particle transport and light-production models. |
| [`processes.py`](../licketyfit/physics/processes.py) | Defines and checks the five independent physics switches passed by the runners. |

#### Cherenkov emission

Primary yield, cone geometry, receiver rates, and the fast straight-seed approximation.

`licketyfit/physics/cherenkov/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/physics/cherenkov/__init__.py) | Namespace for primary Cherenkov emission and seed integrations. |
| [`cone_panels.py`](../licketyfit/physics/cherenkov/cone_panels.py) | Splits azimuth quadrature at dome shadow boundaries and cap rim crossings. |
| [`cone_roots.py`](../licketyfit/physics/cherenkov/cone_roots.py) | Solves for Cherenkov emission positions with the selected slowing curve. |
| [`cone_scan.py`](../licketyfit/physics/cherenkov/cone_scan.py) | Locates the straight-track Cherenkov root for each receiver in the seed model. |
| [`emission.py`](../licketyfit/physics/cherenkov/emission.py) | Computes the local Frank–Tamm threshold and yield factor. |
| [`emission_units.py`](../licketyfit/physics/cherenkov/emission_units.py) | Defines a common light normalization for primary and secondary emission. |
| [`primary_backend.py`](../licketyfit/physics/cherenkov/primary_backend.py) | Passes spectrum, geometry, and path arrays to the native primary-light integrals. |
| [`primary_field.py`](../licketyfit/physics/cherenkov/primary_field.py) | Combines the physical path, spectrum, and receiver data into curved primary light. |
| [`primary_spectrum.py`](../licketyfit/physics/cherenkov/primary_spectrum.py) | Builds wavelength-resolved cone, attenuation, weight, and timing inputs. |
| [`seed_endpoint.py`](../licketyfit/physics/cherenkov/seed_endpoint.py) | Computes the finite-PMT overlap near the end of a straight seed track. |
| [`seed_primary.py`](../licketyfit/physics/cherenkov/seed_primary.py) | Predicts fast approximate primary light for straight-track initialization. |
| [`source_normalization.py`](../licketyfit/physics/cherenkov/source_normalization.py) | Matches source-resolved electron predictions to the reference expected charge. |

#### Energy loss

Stopping power, range, flight time, and stochastic collision loss.

`licketyfit/physics/energy_loss/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/physics/energy_loss/__init__.py) | Namespace for mean and stochastic charged-particle energy loss. |
| [`collision_process.py`](../licketyfit/physics/energy_loss/collision_process.py) | Loads collision and cascade tables and constructs physical muon–electron collision marks. |
| [`energy_fluctuations.py`](../licketyfit/physics/energy_loss/energy_fluctuations.py) | Connects stochastic muon energy loss and electron light to the fitted range. |
| [`flight_time.py`](../licketyfit/physics/energy_loss/flight_time.py) | Integrates primary flight time along the slowing track. |
| [`loss_density.py`](../licketyfit/physics/energy_loss/loss_density.py) | Evaluates the compound-Poisson loss and light distribution by Fourier inversion. |
| [`material.py`](../licketyfit/physics/energy_loss/material.py) | Loads mean stopping data and maps between kinetic energy, range, and stopping properties. |
| [`seed_material.py`](../licketyfit/physics/energy_loss/seed_material.py) | Loads the simpler mean-loss and timing approximation used by the straight seed. |

#### Multiple Coulomb scattering

Represent the systematic deviations of a fitted path and the uncertainty in its unresolved bends.

`licketyfit/physics/multiple_scattering/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/physics/multiple_scattering/__init__.py) | Namespace for coherent and unresolved multiple Coulomb scattering. |
| [`residual_scattering.py`](../licketyfit/physics/multiple_scattering/residual_scattering.py) | Computes the remaining position and slope covariance after retaining fitted bend modes. |
| [`scattering_basis.py`](../licketyfit/physics/multiple_scattering/scattering_basis.py) | Builds Fermi–Eyges trajectory covariance and the retained Karhunen–Loève modes. |

#### Prompt secondary electrons

Knock-on electron light along the primary track, its shape and fluctuations, and its propagation to receivers.

`licketyfit/physics/secondary_electrons/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/physics/secondary_electrons/__init__.py) | Namespace for prompt secondary-electron production and transport. |
| [`angular_bins.py`](../licketyfit/physics/secondary_electrons/angular_bins.py) | Evaluates Legendre integrals over the electron light angular bins. |
| [`azimuth.py`](../licketyfit/physics/secondary_electrons/azimuth.py) | Maps two normal coordinates to coherent azimuthal source changes. |
| [`cascade_interpolation.py`](../licketyfit/physics/secondary_electrons/cascade_interpolation.py) | Interpolates cascade emission measures while keeping their angular and spectral weights positive. |
| [`collision_backend.py`](../licketyfit/physics/secondary_electrons/collision_backend.py) | Batches recoil moment calculations through the native collision kernel. |
| [`conditional_moments.py`](../licketyfit/physics/secondary_electrons/conditional_moments.py) | Builds joint light, birth-position, and angular moments conditional on particle loss. |
| [`configuration.py`](../licketyfit/physics/secondary_electrons/configuration.py) | Configures IWCD collision-linked source moments and their derivatives. |
| [`controls.py`](../licketyfit/physics/secondary_electrons/controls.py) | Centers birth-position and angular moments to construct source controls. |
| [`covariance_projection.py`](../licketyfit/physics/secondary_electrons/covariance_projection.py) | Fits a positive source field representation to target physical covariance moments. |
| [`electron_absorption.py`](../licketyfit/physics/secondary_electrons/electron_absorption.py) | Computes the QE-weighted water absorption for direct secondary-electron light. |
| [`electron_backend.py`](../licketyfit/physics/secondary_electrons/electron_backend.py) | Dispatches direct secondary-electron light to the finite-receiver integrals. |
| [`electron_cells.py`](../licketyfit/physics/secondary_electrons/electron_cells.py) | Builds emitting cells and their weights along the visible portion of the path. |
| [`electron_field.py`](../licketyfit/physics/secondary_electrons/electron_field.py) | Connects the source-cell quadrature to optical receiver calculations. |
| [`electron_kernel.py`](../licketyfit/physics/secondary_electrons/electron_kernel.py) | Evaluates electron source-to-receiver light and its derivatives through a common calculation. |
| [`electron_timing.py`](../licketyfit/physics/secondary_electrons/electron_timing.py) | Packs reflected electron arrival times into resolvable time groups. |
| [`fields.py`](../licketyfit/physics/secondary_electrons/fields.py) | Evaluates positive source fluctuations used for both direct and reflected electron light. |
| [`implicit_response.py`](../licketyfit/physics/secondary_electrons/implicit_response.py) | Uses the local optimality equations to differentiate the physical covariance solution. |
| [`interpolation.py`](../licketyfit/physics/secondary_electrons/interpolation.py) | Shares interpolation brackets between source tables. |
| [`kernel.py`](../licketyfit/physics/secondary_electrons/kernel.py) | Computes second moments and coefficient derivatives of a positive Gaussian source field. |
| [`local_response.py`](../licketyfit/physics/secondary_electrons/local_response.py) | Uses tabulated local derivatives to approximate changes in the source covariance solution. |
| [`native_source.py`](../licketyfit/physics/secondary_electrons/native_source.py) | Builds the conditional electron emission model and applies the corresponding QE weighting. |
| [`physical_grid.py`](../licketyfit/physics/secondary_electrons/physical_grid.py) | Interpolates the source covariance solution on the range and loss grid with a direct-solve fallback. |
| [`physical_slope_response.py`](../licketyfit/physics/secondary_electrons/physical_slope_response.py) | Interpolates tabulated source-model slopes as a function of range and loss coordinate. |
| [`positive_rotation.py`](../licketyfit/physics/secondary_electrons/positive_rotation.py) | Builds a positive normalized quadrature for angular rotations. |
| [`quadrature.py`](../licketyfit/physics/secondary_electrons/quadrature.py) | Represents source light with positive points that match prescribed moments. |
| [`series_fallback.py`](../licketyfit/physics/secondary_electrons/series_fallback.py) | Constructs fallback positive source fields for brightness, birth position, and two angular moments. |
| [`statistics.py`](../licketyfit/physics/secondary_electrons/statistics.py) | Assembles the joint secondary light and amplitude statistics used by the likelihood. |
| [`tail_coupling.py`](../licketyfit/physics/secondary_electrons/tail_coupling.py) | Connects visible and subthreshold electron-source fluctuations through their second moments. |

#### Molecular scattering

First interactions in water, the surviving direct beam, and integration of the scattered photons.

`licketyfit/physics/rayleigh/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/physics/rayleigh/__init__.py) | Namespace for first molecular interactions and direct-light survival. |
| [`direct_survival.py`](../licketyfit/physics/rayleigh/direct_survival.py) | Builds zero-interaction survival weights and the effective group index of the surviving photons. |
| [`molecular_nodes.py`](../licketyfit/physics/rayleigh/molecular_nodes.py) | Constructs positive first-interaction quadrature nodes for Rayleigh and Raman light. |
| [`molecular_quadrature.py`](../licketyfit/physics/rayleigh/molecular_quadrature.py) | Integrates first interactions on photons from a straight-track Cherenkov cone. |
| [`molecular_rays.py`](../licketyfit/physics/rayleigh/molecular_rays.py) | Constructs the continuous photon rays used by the first-interaction integration. |
| [`molecular_receiver.py`](../licketyfit/physics/rayleigh/molecular_receiver.py) | Evaluates scattered light and its arrival times at detector receivers through native kernels. |
| [`molecular_scattering.py`](../licketyfit/physics/rayleigh/molecular_scattering.py) | Defines material laws for Rayleigh and Raman scattering. |
| [`molecular_spectrum.py`](../licketyfit/physics/rayleigh/molecular_spectrum.py) | Computes detected spectral moments for Rayleigh and Raman light. |
| [`molecular_transport.py`](../licketyfit/physics/rayleigh/molecular_transport.py) | Assembles scattered light for selected PMTs and the atlas-based total for other channels. |

#### Reflections

Illumination and transport of light returned from detector surfaces.

`licketyfit/physics/reflections/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/physics/reflections/__init__.py) | Namespace for photon returns from detector walls and modules. |
| [`curved_reflection.py`](../licketyfit/physics/reflections/curved_reflection.py) | Assembles wall return light from a curved primary track and its secondary electrons. |
| [`factorized_return_timing.py`](../licketyfit/physics/reflections/factorized_return_timing.py) | Shares propagation times among outgoing angular components while retaining their weights. |
| [`module_return.py`](../licketyfit/physics/reflections/module_return.py) | Models approximate diffuse light returns from the module domes. |
| [`reflection_charge.py`](../licketyfit/physics/reflections/reflection_charge.py) | Computes reflected charge and the first time moment through sparse patch-to-PMT transport. |
| [`reflection_model.py`](../licketyfit/physics/reflections/reflection_model.py) | Prepares the detector geometry and composes the one-bounce blacksheet model. |
| [`reflection_source.py`](../licketyfit/physics/reflections/reflection_source.py) | Predicts incident primary light on wall patches for the reflection model. |
| [`reflection_transfer.py`](../licketyfit/physics/reflections/reflection_transfer.py) | Builds the static transfer from reflecting patches to the PMTs. |
| [`selected_return_timing.py`](../licketyfit/physics/reflections/selected_return_timing.py) | Builds reflected arrival measures for the WCTE selected-digit likelihood. |
| [`wall_illumination.py`](../licketyfit/physics/reflections/wall_illumination.py) | Integrates curved primary illumination on wall points within conservative support. |
| [`wall_illumination_derivative.py`](../licketyfit/physics/reflections/wall_illumination_derivative.py) | Differentiates the curved wall illumination integral for fitting. |
| [`wall_interval_geometry.py`](../licketyfit/physics/reflections/wall_interval_geometry.py) | Builds interval geometry and cone width shared by wall predictions and gradients. |

#### Delayed Michel electrons

IWCD stop inference from delayed flash reconstruction and subthreshold transport.

`licketyfit/physics/michel_electrons/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/physics/michel_electrons/__init__.py) | Namespace for delayed-electron reconstruction and muon stop inference. |
| [`cascade_wavefront.py`](../licketyfit/physics/michel_electrons/cascade_wavefront.py) | Includes bremsstrahlung and subsequent conversion in the delayed electron's optical wavefront. |
| [`electron_fit.py`](../licketyfit/physics/michel_electrons/electron_fit.py) | Fits delayed flash position, direction, and time using observed charge and timing. |
| [`electron_wavefront.py`](../licketyfit/physics/michel_electrons/electron_wavefront.py) | Computes photon arrival moments from a slowing electron with rotational scattering. |
| [`finite_shower_geometry.py`](../licketyfit/physics/michel_electrons/finite_shower_geometry.py) | Accounts for finite-distance changes in light collection and timing across the shower. |
| [`fusion.py`](../licketyfit/physics/michel_electrons/fusion.py) | Applies the delayed stop likelihood and containment to the prompt track in its local metric. |
| [`late_photoelectron_order.py`](../licketyfit/physics/michel_electrons/late_photoelectron_order.py) | Evaluates earliest-photon timing conditional on the flash charge. |
| [`measurement.py`](../licketyfit/physics/michel_electrons/measurement.py) | Finds delayed clusters and estimates a flash position, direction, and energy proxy from IWCD digits. |
| [`shower_covariance.py`](../licketyfit/physics/michel_electrons/shower_covariance.py) | Propagates scattering and radiative conversion into the delayed position covariance. |
| [`stop_law.py`](../licketyfit/physics/michel_electrons/stop_law.py) | Models the muon's mean displacement and covariance from Cherenkov threshold to its physical stop. |
| [`stop_update.py`](../licketyfit/physics/michel_electrons/stop_update.py) | Connects delayed flash measurement, containment, stop fusion, and uncertainty reporting. |

#### Module crossing

Cherenkov light from material crossings in the WCTE cosmic hypothesis.

`licketyfit/physics/module_crossing/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/physics/module_crossing/__init__.py) | Namespace for Cherenkov light from WCTE mPMT material crossings. |
| [`geometry.py`](../licketyfit/physics/module_crossing/geometry.py) | Finds crossed material segments in the WCTE vessel and PMT components. |
| [`light.py`](../licketyfit/physics/module_crossing/light.py) | Predicts charge patterns from the finite Cherenkov cones in the vessel shell and phototube materials. |

### Optical assembly

Compose the individual physics laws and detector response into photons per channel and source arrival times.

`licketyfit/optics/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/optics/__init__.py) | Namespace for assembling and evaluating photon predictions. |
| [`cell_backend.py`](../licketyfit/optics/cell_backend.py) | Dispatches receiver-cell integrations to the native implementation or its scalar fallback. |
| [`component_mixture.py`](../licketyfit/optics/component_mixture.py) | Builds a combined prediction from primary, electron, and indirect light. |
| [`native_medium.py`](../licketyfit/optics/native_medium.py) | Configures optical units, water transport, and the native electron light model. |
| [`native_spectrum.py`](../licketyfit/optics/native_spectrum.py) | Loads WCSim optical tables and prepares positive spectral integration weights. |
| [`physical_light.py`](../licketyfit/optics/physical_light.py) | Assembles positive prompt light components for the full stochastic energy-loss and electron-source fit. |
| [`receiver_atlas.py`](../licketyfit/optics/receiver_atlas.py) | Loads a detector's precomputed receiver-moment atlas and checks compatibility. |
| [`receiver_cell_integral.py`](../licketyfit/optics/receiver_cell_integral.py) | Integrates molecular photon rays through the cells of the receiver atlas. |
| [`receiver_moments.py`](../licketyfit/optics/receiver_moments.py) | Interpolates atlas moments at points for the point-node integration fallback. |
| [`receiver_support.py`](../licketyfit/optics/receiver_support.py) | Finds conservative receiver support before integrating primary light. |
| [`reference_light.py`](../licketyfit/optics/reference_light.py) | Assembles the straight reference prediction used by seeding and as input to curved hypotheses. |
| [`services.py`](../licketyfit/optics/services.py) | Constructs reusable source, transport, and receiver services from the selected assets. |
| [`shared_medium.py`](../licketyfit/optics/shared_medium.py) | Supplies the shared WCSim optical medium, including phase and group speed interpolators. |
| [`source_variations.py`](../licketyfit/optics/source_variations.py) | Reuses optical Jacobians between information and gradient calculations. |
| [`water_dispersion.py`](../licketyfit/optics/water_dispersion.py) | Evaluates the IAPWS water dispersion used by the molecular-light model. |

### Readout

Map expected photons and their times to the measured charge and timing likelihood.

`licketyfit/readout/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/readout/__init__.py) | Namespace for the digit charge and timing models. |
| [`amplitude.py`](../licketyfit/readout/amplitude.py) | Assembles the charge and timing likelihood at specified secondary-electron amplitudes. |
| [`amplitude_integral.py`](../licketyfit/readout/amplitude_integral.py) | Integrates the likelihood over the positive amplitude law and its zero-light atom. |
| [`amplitude_pullback.py`](../licketyfit/readout/amplitude_pullback.py) | Differentiates the amplitude-marginalized charge and timing score. |
| [`arrival_moments.py`](../licketyfit/readout/arrival_moments.py) | Computes charge-conditioned first-arrival moments for the optimizer metric. |
| [`arrival_prediction.py`](../licketyfit/readout/arrival_prediction.py) | Defines source-resolved mass and arrival-time arrays supplied to timing. |
| [`atom_pullback.py`](../licketyfit/readout/atom_pullback.py) | Differentiates packing of arrival components and compression of reflected times. |
| [`background_arrivals.py`](../licketyfit/readout/background_arrivals.py) | Prepares a reusable primary-wall arrival measure during the inner search. |
| [`charge_backend.py`](../licketyfit/readout/charge_backend.py) | Allocates event-local charge buffers and dispatches guarded native computations. |
| [`charge_grids.py`](../licketyfit/readout/charge_grids.py) | Builds low-count convolutions for the WCSim charge response. |
| [`charge_mixture.py`](../licketyfit/readout/charge_mixture.py) | Evaluates compound-Poisson charge and its derivatives with respect to expected PE. |
| [`compound_charge_information.py`](../licketyfit/readout/compound_charge_information.py) | Calculates the local expected PE-rate information of the analog charge response. |
| [`counts.py`](../licketyfit/readout/counts.py) | Computes photoelectron-count probabilities conditioned on observed digit charge. |
| [`derivative_backend.py`](../licketyfit/readout/derivative_backend.py) | Differentiates the count-conditioned first-arrival law through the native kernel. |
| [`empty_charge_sum.py`](../licketyfit/readout/empty_charge_sum.py) | Evaluates a bounded polynomial for the empty-channel charge law at low expected PE. |
| [`event_response.py`](../licketyfit/readout/event_response.py) | Holds observed channel charge and time and detector electronics settings. |
| [`gaussian_charge.py`](../licketyfit/readout/gaussian_charge.py) | Evaluates a threshold-censored Gaussian single-photoelectron response. |
| [`gaussian_timing.py`](../licketyfit/readout/gaussian_timing.py) | Provides Gaussian time densities and stable prompt-window probabilities. |
| [`literal_polynomial.py`](../licketyfit/readout/literal_polynomial.py) | Evaluates fully resolved photon fields with bounded count polynomials. |
| [`observed_event.py`](../licketyfit/readout/observed_event.py) | Builds the observed likelihood inputs and seed-search context for an event. |
| [`prompt_selected.py`](../licketyfit/readout/prompt_selected.py) | Applies the WCTE time-window selection model during native initialization. |
| [`reflection_arrivals.py`](../licketyfit/readout/reflection_arrivals.py) | Creates a discrete arrival measure from modeled reflected photons. |
| [`seed_reflections.py`](../licketyfit/readout/seed_reflections.py) | Compresses reflected times for the straight seed. |
| [`seed_response.py`](../licketyfit/readout/seed_response.py) | Defines the event response used during straight-track seeding. |
| [`seed_timing.py`](../licketyfit/readout/seed_timing.py) | Evaluates the straight seed's approximate fractional-count timing likelihood. |
| [`selected_amplitude.py`](../licketyfit/readout/selected_amplitude.py) | Evaluates WCTE selected-digit likelihoods with fixed or event-normalized brightness. |
| [`selected_counts.py`](../licketyfit/readout/selected_counts.py) | Factors the count probabilities used by WCTE selected-digit readout. |
| [`selected_fields.py`](../licketyfit/readout/selected_fields.py) | Passes the initializer's optical components into the selected-digit charge/time law. |
| [`selected_fixed.py`](../licketyfit/readout/selected_fixed.py) | Wraps native fixed-brightness WCTE selected-digit scoring. |
| [`selected_tables.py`](../licketyfit/readout/selected_tables.py) | Integrates count-conditioned timing-window probabilities over charge. |
| [`selected_window_cache.py`](../licketyfit/readout/selected_window_cache.py) | Caches prompt-window probabilities and time slopes that are independent of electron amplitude. |
| [`source_gradient.py`](../licketyfit/readout/source_gradient.py) | Combines light-model Jacobians with digit charge and timing gradients. |
| [`spe_moments.py`](../licketyfit/readout/spe_moments.py) | Computes single-photoelectron charge cumulants and threshold acceptance. |
| [`timing_backend.py`](../licketyfit/readout/timing_backend.py) | Wraps native integer-count first-arrival timing and its window normalization. |
| [`wall_pullback.py`](../licketyfit/readout/wall_pullback.py) | Differentiates grouped wall arrival times, including shifts of the time-bin endpoints. |
| [`wcsim_charge.py`](../licketyfit/readout/wcsim_charge.py) | Models the threshold-censored WCSim compound single-photoelectron charge response. |

### Inference

Build the physical objective, propose updates and recovery states, and estimate local parameter uncertainty.

`licketyfit/inference/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/inference/__init__.py) | Namespace for objective construction, optimization, and errors. |
| [`bending_derivatives.py`](../licketyfit/inference/bending_derivatives.py) | Calculates curved direct and reflected light derivatives with respect to path bends. |
| [`curved_evaluator.py`](../licketyfit/inference/curved_evaluator.py) | Resolves and caches global track hypotheses for one event. |
| [`curved_objective.py`](../licketyfit/inference/curved_objective.py) | Scores the curved path and bends at a fixed global track pose and range. |
| [`curved_search.py`](../licketyfit/inference/curved_search.py) | Coordinates bounded steps over pose, range, time, and bends. |
| [`final_fit.py`](../licketyfit/inference/final_fit.py) | Builds the full-fit state from the initializer and selects among physical results. |
| [`final_objective.py`](../licketyfit/inference/final_objective.py) | Constructs the full muon posterior in the 38-coordinate physical state. |
| [`final_search.py`](../licketyfit/inference/final_search.py) | Runs bounded full-physics updates and refreshes the search metric. |
| [`finite_difference.py`](../licketyfit/inference/finite_difference.py) | Builds finite-difference stencils that respect the model's valid domain. |
| [`fit_stage.py`](../licketyfit/inference/fit_stage.py) | Constructs and runs a curved search stage and reports its physical state. |
| [`molecular_pose_derivatives.py`](../licketyfit/inference/molecular_pose_derivatives.py) | Differentiates the scattered photon prediction as the track pose changes. |
| [`molecular_tangent_alignment.py`](../licketyfit/inference/molecular_tangent_alignment.py) | Aligns molecular timing quadrature labels for stable pose derivatives. |
| [`optical_adjoint.py`](../licketyfit/inference/optical_adjoint.py) | Maps likelihood derivatives back to photon masses and arrival times. |
| [`particle_fit.py`](../licketyfit/inference/particle_fit.py) | Fits particle species and absorption hypotheses using the common optical and MCS models. |
| [`physical_polish.py`](../licketyfit/inference/physical_polish.py) | Runs damped physical-gradient steps and bounded recovery refinement. |
| [`pose_derivatives.py`](../licketyfit/inference/pose_derivatives.py) | Adds vertex and direction tangents to the path derivatives used for bends. |
| [`posterior.py`](../licketyfit/inference/posterior.py) | Evaluates the scalar physical objective and describes out-of-domain states. |
| [`ray_derivatives.py`](../licketyfit/inference/ray_derivatives.py) | Contracts angular ray derivatives with their weights without forming full ray Jacobians. |
| [`recovery.py`](../licketyfit/inference/recovery.py) | Makes an independent initialization attempt for low-light events when indicated. |
| [`schur_search.py`](../licketyfit/inference/schur_search.py) | Couples a bounded pose and range search with a cheaper clock and bend search. |
| [`search_metric.py`](../licketyfit/inference/search_metric.py) | Builds an observed-light Fisher approximation to scale optimization steps. |
| [`source_derivatives.py`](../licketyfit/inference/source_derivatives.py) | Differentiates the six fitted electron-source shape coordinates. |
| [`uncertainty.py`](../licketyfit/inference/uncertainty.py) | Projects local information onto the seven physical parameters reported to the user. |
| [`wcte_information.py`](../licketyfit/inference/wcte_information.py) | Builds charge and timing information for the selected configurable WCTE model. |

### Correlated likelihood and search

Extensions for shared primary-rate fluctuations, full-likelihood gradients, and bounded correlated updates.

`licketyfit/correlated/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/correlated/__init__.py) | Namespace for shared-light likelihoods and correlated search. |
| [`amplitude_node_cache.py`](../licketyfit/correlated/amplitude_node_cache.py) | Caches individual electron-amplitude nodes along with their replay error bounds. |
| [`bounded_count_sums.py`](../licketyfit/correlated/bounded_count_sums.py) | Bounds and evaluates count sums for IWCD's fixed charge coefficients. |
| [`bounded_search.py`](../licketyfit/correlated/bounded_search.py) | Proposes and accepts a bounded number of complete-score updates on selected coordinates. |
| [`covariance_reverse.py`](../licketyfit/correlated/covariance_reverse.py) | Pulls the receiver-rate covariance derivative back to fitted track pose and bends. |
| [`direct_reverse.py`](../licketyfit/correlated/direct_reverse.py) | Differentiates direct primary and electron light from a weighted scalar score to physical coordinates. |
| [`electron_reverse.py`](../licketyfit/correlated/electron_reverse.py) | Pulls detector weights back through the electron source calculation without allocating a full receiver Jacobian. |
| [`iwcd_charge_adjoint.py`](../licketyfit/correlated/iwcd_charge_adjoint.py) | Computes the IWCD shared-rate Laplace derivative for its compound-charge law. |
| [`iwcd_pipeline.py`](../licketyfit/correlated/iwcd_pipeline.py) | Builds the correlated IWCD objective and its numerical services. |
| [`iwcd_posterior.py`](../licketyfit/correlated/iwcd_posterior.py) | Combines shared MCS light-rate fluctuations with IWCD charge and timing. |
| [`optical_reuse.py`](../licketyfit/correlated/optical_reuse.py) | Reuses identical optical computations across derivative probes. |
| [`path_reverse.py`](../licketyfit/correlated/path_reverse.py) | Propagates a charge derivative through the unclipped primary path. |
| [`support_safe_pose.py`](../licketyfit/correlated/support_safe_pose.py) | Uses complete-score pose derivatives when the scattered-light timing support changes. |
| [`track_interpolation.py`](../licketyfit/correlated/track_interpolation.py) | Shares interpolation brackets across physical path coordinates. |
| [`visible_pose.py`](../licketyfit/correlated/visible_pose.py) | Installs pose derivatives of molecular light that respect detector clipping. |
| [`wcte_pipeline.py`](../licketyfit/correlated/wcte_pipeline.py) | Installs the WCTE shared-light objective and its numerical policies for a fitting context. |
| [`wcte_transfer.py`](../licketyfit/correlated/wcte_transfer.py) | Connects the WCTE digit likelihood to shared-rate fluctuations and physical gradients. |

#### Physical reverse kernels

Native specializations used when pulling optical rate derivatives back to the track.

`licketyfit/correlated/kernels/`

| File | Role in fitting |
| --- | --- |
| [`receiver_path_reverse.cpp`](../licketyfit/correlated/kernels/receiver_path_reverse.cpp) | Builds the receiver-resolved primary rate reverse from the common C++ implementation. |
| [`weighted_primary_reverse.cpp`](../licketyfit/correlated/kernels/weighted_primary_reverse.cpp) | Builds the contracted, receiver-weighted primary rate reverse. |

#### Correlated operators

Count and optical operators used by the two detector-specific correlated objectives.

`licketyfit/correlated/operators/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/correlated/operators/__init__.py) | Namespace for numerical operators used by shared-light objectives. |
| [`amplitude_count_tables.py`](../licketyfit/correlated/operators/amplitude_count_tables.py) | Builds photon-count tables for multiple secondary-light amplitudes in one pass. |
| [`batched_charge_reverse.py`](../licketyfit/correlated/operators/batched_charge_reverse.py) | Reverses charge computations in a batch across amplitude nodes. |
| [`bounded_charge_readout.py`](../licketyfit/correlated/operators/bounded_charge_readout.py) | Increases the photoelectron-count support when moment-based tail bounds call for it. |
| [`brightness_transport_cache.py`](../licketyfit/correlated/operators/brightness_transport_cache.py) | Reuses photon transport when a trial changes only the overall event brightness. |
| [`charge_adjoint_rate_factors.py`](../licketyfit/correlated/operators/charge_adjoint_rate_factors.py) | Factors charge Jacobians through independent track coordinates. |
| [`coarse_amplitude_navigation.py`](../licketyfit/correlated/operators/coarse_amplitude_navigation.py) | Chooses an explicit amplitude quadrature for the search metric. |
| [`constant_return_reverse.py`](../licketyfit/correlated/operators/constant_return_reverse.py) | Combines derivative work for a photon group with a constant readout weight. |
| [`continuous_return_timing.py`](../licketyfit/correlated/operators/continuous_return_timing.py) | Groups electron return photons into a smooth positive arrival-time measure. |
| [`contracted_rate_response.py`](../licketyfit/correlated/operators/contracted_rate_response.py) | Contracts derivatives of primary rates without materializing the full omitted-mode response. |
| [`correlated_amplitude_readout.py`](../licketyfit/correlated/operators/correlated_amplitude_readout.py) | Evaluates the selected charge marginal at a specified secondary-electron amplitude. |
| [`correlated_charge.py`](../licketyfit/correlated/operators/correlated_charge.py) | Marginalizes correlated positive rates using a latent normal model and a Laplace approximation. |
| [`correlated_charge_adjoints.py`](../licketyfit/correlated/operators/correlated_charge_adjoints.py) | Differentiates the latent-rate Laplace marginal. |
| [`correlated_charge_pullback.py`](../licketyfit/correlated/operators/correlated_charge_pullback.py) | Maps derivatives of the positive rate factors to physical light and its rate response. |
| [`correlated_fit_stage.py`](../licketyfit/correlated/operators/correlated_fit_stage.py) | Builds the correlated WCTE fit stage with selected search and brightness rules. |
| [`correlated_navigation.py`](../licketyfit/correlated/operators/correlated_navigation.py) | Assembles a positive local metric for proposals in the correlated posterior. |
| [`fine_receiver_pose.py`](../licketyfit/correlated/operators/fine_receiver_pose.py) | Uses a fine feasible stencil for changes to the WCTE receiver geometry. |
| [`fixed_source_derivatives.py`](../licketyfit/correlated/operators/fixed_source_derivatives.py) | Omits gradient work for source coordinates held fixed by the WCTE model. |
| [`fixed_source_model.py`](../licketyfit/correlated/operators/fixed_source_model.py) | Sets WCTE source-shape coordinates and residual-scattering policy. |
| [`fixed_window_reuse.py`](../licketyfit/correlated/operators/fixed_window_reuse.py) | Avoids constructing timing workspaces unused by the fixed-scale likelihood. |
| [`free_brightness_amplitude.py`](../licketyfit/correlated/operators/free_brightness_amplitude.py) | Builds the WCTE amplitude likelihood when the global light scale is fitted. |
| [`indexed_primary_reverse.py`](../licketyfit/correlated/operators/indexed_primary_reverse.py) | Differentiates fixed-grid primary wall arrivals through indexed moment contractions. |
| [`initial_count_support.py`](../licketyfit/correlated/operators/initial_count_support.py) | Uses the readout bound to choose viable initial photon-count table support. |
| [`initializer_settings.py`](../licketyfit/correlated/operators/initializer_settings.py) | Sets parameters used by the WCTE correlated path's native initializer. |
| [`native_count_expansion.py`](../licketyfit/correlated/operators/native_count_expansion.py) | Expands the count table using the native charge-table kernel. |
| [`optical_gradient_objective.py`](../licketyfit/correlated/operators/optical_gradient_objective.py) | Supplies physical range, time, and brightness derivatives to a correlated objective. |
| [`ordinary_fit_start.py`](../licketyfit/correlated/operators/ordinary_fit_start.py) | Transfers an ordinary native fit into the starting state for shared-rate refinement. |
| [`posterior_gradients.py`](../licketyfit/correlated/operators/posterior_gradients.py) | Combines posterior-weighted derivatives of WCTE selected-digit likelihood terms. |
| [`primary_rate_model.py`](../licketyfit/correlated/operators/primary_rate_model.py) | Builds the primary optics used by derivatives of the omitted-mode rate response. |
| [`primary_return_time_grid.py`](../licketyfit/correlated/operators/primary_return_time_grid.py) | Constructs a fixed primary wall time grid and its matching derivative. |
| [`rate_covariance_gradient.py`](../licketyfit/correlated/operators/rate_covariance_gradient.py) | Supplies covariance gradient probes and optional analytic contractions when selected. |
| [`return_time_grids.py`](../licketyfit/correlated/operators/return_time_grids.py) | Chooses photon arrival-time compression for the correlated detector workflows. |
| [`reuse_initial_photons.py`](../licketyfit/correlated/operators/reuse_initial_photons.py) | Passes prepared raw photon components through the handoff to the free-brightness objective. |
| [`reuse_path_boundaries.py`](../licketyfit/correlated/operators/reuse_path_boundaries.py) | Reuses the same water-boundary crossing across evaluations of two path Jacobians. |
| [`scattering_rate_factors.py`](../licketyfit/correlated/operators/scattering_rate_factors.py) | Builds low-rank responses of predicted photon rates to 56 omitted scattering coordinates. |
| [`selected_correlated_posterior.py`](../licketyfit/correlated/operators/selected_correlated_posterior.py) | Marginalizes shared primary rates at the electron amplitudes in the selected-digit posterior. |
| [`source_coordinate_policy.py`](../licketyfit/correlated/operators/source_coordinate_policy.py) | Defines which of the six electron-source shape coordinates are held fixed in WCTE. |
| [`unique_return_geometry.py`](../licketyfit/correlated/operators/unique_return_geometry.py) | Shares module-patch positions across outgoing return modes with the same geometry. |
| [`wcte_joint_seed.py`](../licketyfit/correlated/operators/wcte_joint_seed.py) | Refines a WCTE point-timing proposal with the joint straight seed likelihood. |

#### Native correlated operators

C++ specializations for the correlated operators above.

`licketyfit/correlated/operators/kernels/`

| File | Role in fitting |
| --- | --- |
| [`count_tables.hpp`](../licketyfit/correlated/operators/kernels/count_tables.hpp) | Shares photon-count recurrences and pooling in regions of constant timing acceptance. |
| [`dynamic_count_tables.cpp`](../licketyfit/correlated/operators/kernels/dynamic_count_tables.cpp) | Builds photon-count tables with variable support for adaptive expansion. |
| [`primary_contract.cpp`](../licketyfit/correlated/operators/kernels/primary_contract.cpp) | Builds the contracted derivative specialization of the native primary-light integral. |
| [`primary_rate_adjoint.cpp`](../licketyfit/correlated/operators/kernels/primary_rate_adjoint.cpp) | Builds the path-Jacobian specialization of the same primary integral. |
| [`sparse_count_reverse.cpp`](../licketyfit/correlated/operators/kernels/sparse_count_reverse.cpp) | Reverses the selected-charge polynomial over the electron-amplitude nodes. |
| [`static_charge_tables.cpp`](../licketyfit/correlated/operators/kernels/static_charge_tables.cpp) | Evaluates charge tables using fixed work arrays for common four-node and eight-node amplitude rules. |

### Numerics

Shared numerical routines and floating-point conventions.

`licketyfit/numerics/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/numerics/__init__.py) | Namespace for common numerical code and native interfaces. |
| [`arithmetic.py`](../licketyfit/numerics/arithmetic.py) | Provides an x86 floating-point scope controlling subnormal handling. |
| [`bessel.py`](../licketyfit/numerics/bessel.py) | Evaluates small-argument modified Bessel functions and delegates the outer branch to SciPy. |
| [`interpolation.py`](../licketyfit/numerics/interpolation.py) | Provides scalar interpolation without temporary array allocation. |

#### Native kernels

The C++ sources perform repeated optical and readout integrals. Python wrappers in the calling packages manage their buffers and arguments.

`licketyfit/numerics/native/`

| File | Role in fitting |
| --- | --- |
| [`__init__.py`](../licketyfit/numerics/native/__init__.py) | Defines array pointer and argument helpers for the C++ interfaces. |
| [`acceptance_table.hpp`](../licketyfit/numerics/native/acceptance_table.hpp) | Interpolates calibrated detector acceptance with a cubic Hermite rule. |
| [`amplitude_exact.cpp`](../licketyfit/numerics/native/amplitude_exact.cpp) | Evaluates charge-conditioned timing on packed photon components at each amplitude node. |
| [`amplitude_math.hpp`](../licketyfit/numerics/native/amplitude_math.hpp) | Defines the packed photon convention and shared generating-function arithmetic for first arrivals. |
| [`amplitude_polynomial.cpp`](../licketyfit/numerics/native/amplitude_polynomial.cpp) | Builds and evaluates positive amplitude polynomials with explicit truncation bounds. |
| [`amplitude_prepare.cpp`](../licketyfit/numerics/native/amplitude_prepare.cpp) | Packs photon components and prepares positive moment quadrature and timing-window factors. |
| [`amplitude_pullback.cpp`](../licketyfit/numerics/native/amplitude_pullback.cpp) | Reverses selected-digit score derivatives through the packed photon components. |
| [`arrival_moments.cpp`](../licketyfit/numerics/native/arrival_moments.cpp) | Computes first-arrival moments and their contractions for the search metric. |
| [`charge.cpp`](../licketyfit/numerics/native/charge.cpp) | Evaluates Poisson compound-charge mixtures across PMTs. |
| [`charge_amplitudes.cpp`](../licketyfit/numerics/native/charge_amplitudes.cpp) | Evaluates the compound-charge likelihood across secondary-light amplitudes. |
| [`collision_moments.cpp`](../licketyfit/numerics/native/collision_moments.cpp) | Computes recoil and Legendre moments of the electron-light source measures. |
| [`compiler.py`](../licketyfit/numerics/native/compiler.py) | Compiles and caches native libraries keyed by CPU, compiler, flags, and source dependencies. |
| [`count_derivative.cpp`](../licketyfit/numerics/native/count_derivative.cpp) | Differentiates the count-conditioned timing law across several bend coordinates. |
| [`count_math.hpp`](../licketyfit/numerics/native/count_math.hpp) | Shares count-law and Gaussian-window arithmetic between native timing kernels. |
| [`count_timing.cpp`](../licketyfit/numerics/native/count_timing.cpp) | Computes first-arrival timing for integer photon counts. |
| [`direct_survival.cpp`](../licketyfit/numerics/native/direct_survival.cpp) | Averages direct-light survival over the detected Frank–Tamm spectrum. |
| [`electron_common.hpp`](../licketyfit/numerics/native/electron_common.hpp) | Shares receiver-lane arithmetic among electron-light kernels. |
| [`electron_curved.cpp`](../licketyfit/numerics/native/electron_curved.cpp) | Builds the electron integration specialized for curved paths. |
| [`electron_forward.hpp`](../licketyfit/numerics/native/electron_forward.hpp) | Defines shared straight and curved secondary-electron receiver integration. |
| [`electron_straight.cpp`](../licketyfit/numerics/native/electron_straight.cpp) | Builds the electron integration specialized for straight paths. |
| [`floating_point.cpp`](../licketyfit/numerics/native/floating_point.cpp) | Reads and sets x86 floating-point handling of subnormals used in numerical scopes. |
| [`molecular_receiver.cpp`](../licketyfit/numerics/native/molecular_receiver.cpp) | Computes molecular-light charge and time deposits in receiver lanes. |
| [`primary_derivative.cpp`](../licketyfit/numerics/native/primary_derivative.cpp) | Builds the Jacobian specialization of the primary-light integral. |
| [`primary_integral.hpp`](../licketyfit/numerics/native/primary_integral.hpp) | Defines the primary Cherenkov integral and its derivative specializations. |
| [`primary_interval.hpp`](../licketyfit/numerics/native/primary_interval.hpp) | Averages the Gaussian cone residual over a wavelength-resolved path interval. |
| [`primary_reverse.hpp`](../licketyfit/numerics/native/primary_reverse.hpp) | Defines native reverse calculations for the primary-light rates. |
| [`primary_scalar.cpp`](../licketyfit/numerics/native/primary_scalar.cpp) | Builds the forward specialization of the primary-light integral. |
| [`receiver_cells.cpp`](../licketyfit/numerics/native/receiver_cells.cpp) | Integrates detector receiver-atlas moments along photon rays. |
| [`seed_molecular_receiver.cpp`](../licketyfit/numerics/native/seed_molecular_receiver.cpp) | Uses a single arrival-time bin for the straight seed's molecular light. |
| [`selected_fixed.cpp`](../licketyfit/numerics/native/selected_fixed.cpp) | Evaluates the fixed-scale WCTE selected-digit charge and timing law. |
| [`source_covariance.cpp`](../licketyfit/numerics/native/source_covariance.cpp) | Integrates positive Gaussian source-field covariance. |
| [`source_fields.cpp`](../licketyfit/numerics/native/source_fields.cpp) | Applies mean-preserving exponential fluctuations to source-to-receiver weights. |
| [`wall_charge.cpp`](../licketyfit/numerics/native/wall_charge.cpp) | Accumulates reflected charge and its time moment using sparse source support. |

### Bundled fitting assets

Model tables, detector calibration, and seeder weights are loaded by the fitting code. Their metadata records grid conventions or provenance and may also supply required parameters and fingerprints.

#### Detector assets

The base geometries, maps, receiver tables, and calibration used to assemble the detector profiles.

`licketyfit/data/detectors/`

| File | Role in fitting |
| --- | --- |
| [`iwcd_delayed_aperture.json`](../licketyfit/data/detectors/iwcd_delayed_aperture.json) | Angular and wavelength aperture moments used to model delayed light from Michel electrons. |
| [`iwcd_detailed_stop_reflection.json`](../licketyfit/data/detectors/iwcd_detailed_stop_reflection.json) | Angular, spectral, and time moments for resolved module returns in the IWCD near-wall stop fit. |
| [`iwcd_mapping.txt`](../licketyfit/data/detectors/iwcd_mapping.txt) | Maps IWCD WCSim tube IDs to module slots and PMT positions. |
| [`iwcd_ml_augmented.npz`](../licketyfit/data/detectors/iwcd_ml_augmented.npz) | Network weights and normalization arrays for the augmented IWCD seed proposal. |
| [`iwcd_ml_compatibility.json`](../licketyfit/data/detectors/iwcd_ml_compatibility.json) | Geometry and response compatibility for the saved IWCD seed networks and seed model. |
| [`iwcd_ml_original.npz`](../licketyfit/data/detectors/iwcd_ml_original.npz) | Network weights and normalization arrays for the original IWCD seed proposal. |
| [`iwcd_module_reflection.json`](../licketyfit/data/detectors/iwcd_module_reflection.json) | Angular and spectral module-return moments for standard IWCD prompt optics. |
| [`iwcd_near_pupil.jsonl`](../licketyfit/data/detectors/iwcd_near_pupil.jsonl) | Tabulated near-field acceptance corrections for the refracted IWCD pupil. |
| [`iwcd_negative_cap.npz`](../licketyfit/data/detectors/iwcd_negative_cap.npz) | Centroid correction tables for the original IWCD photocathode map. |
| [`iwcd_receiver_atlas.npz`](../licketyfit/data/detectors/iwcd_receiver_atlas.npz) | Receiver moment grid used for IWCD molecular-light transport. |
| [`iwcd_refined_yield.json`](../licketyfit/data/detectors/iwcd_refined_yield.json) | Reference and refined absolute-light normalizations for the IWCD prompt model. |
| [`iwcd_reflector_area.json`](../licketyfit/data/detectors/iwcd_reflector_area.json) | Angular and spectral projected areas used for the IWCD reflector response. |
| [`iwcd_seed_yield.json`](../licketyfit/data/detectors/iwcd_seed_yield.json) | Absolute light scale and its calibration metadata for the IWCD straight seed. |
| [`iwcd_simulation.json`](../licketyfit/data/detectors/iwcd_simulation.json) | Layout metadata, channel conventions, and geometry fingerprint for IWCD simulation. |
| [`iwcd_simulation.npz`](../licketyfit/data/detectors/iwcd_simulation.npz) | IWCD simulation PMT positions, axes, IDs, module slots, and tank geometry. |
| [`iwcd_wavefront_centroid.json`](../licketyfit/data/detectors/iwcd_wavefront_centroid.json) | Angular and spectral position and timing moments of the effective refracted IWCD receiver. |
| [`wcte_calibrated_dome_return.json`](../licketyfit/data/detectors/wcte_calibrated_dome_return.json) | WCTE dome-return strength, delays, and incidence dependence used with calibrated geometry. |
| [`wcte_est_receiver_atlas.json`](../licketyfit/data/detectors/wcte_est_receiver_atlas.json) | Metadata and layout fingerprint for the survey-position WCTE receiver atlas. |
| [`wcte_est_receiver_atlas.npz`](../licketyfit/data/detectors/wcte_est_receiver_atlas.npz) | Molecular-light receiver moments on the survey-position WCTE geometry. |
| [`wcte_est_simulation.json`](../licketyfit/data/detectors/wcte_est_simulation.json) | Metadata and geometry fingerprint for the WCTE survey-position layout. |
| [`wcte_est_simulation.npz`](../licketyfit/data/detectors/wcte_est_simulation.npz) | WCTE layout with survey estimates for PMT and water geometry. |
| [`wcte_mapping.txt`](../licketyfit/data/detectors/wcte_mapping.txt) | Maps CDS-on WCSim tube IDs to WCTE module slots and PMT positions. |
| [`wcte_module_return.json`](../licketyfit/data/detectors/wcte_module_return.json) | Baseline WCTE module-return weights and delays. |
| [`wcte_mpmt_2026_primary.json`](../licketyfit/data/detectors/wcte_mpmt_2026_primary.json) | WCTE photocathode correction conventions, dimensions, and geometry fingerprint. |
| [`wcte_mpmt_2026_primary.npz`](../licketyfit/data/detectors/wcte_mpmt_2026_primary.npz) | Local WCTE photocathode centre, dome, and normal corrections by channel ID. |
| [`wcte_receiver_atlas.npz`](../licketyfit/data/detectors/wcte_receiver_atlas.npz) | Molecular-light receiver moments for the CDS-on design layout. |
| [`wcte_simulation.json`](../licketyfit/data/detectors/wcte_simulation.json) | Metadata and geometry fingerprint for the CDS-on WCTE layout. |
| [`wcte_simulation.npz`](../licketyfit/data/detectors/wcte_simulation.npz) | CDS-on WCTE design positions, PMT axes and IDs, and active-water geometry. |
| [`wcte_wcsim_receivers.npz`](../licketyfit/data/detectors/wcte_wcsim_receivers.npz) | WCSim primary photocathode sphere centres and axes, keyed by geometry ID for CDS-on WCTE. |

#### Physics assets

Material and photon tables shared by the particle and optical models.

`licketyfit/data/physics/`

| File | Role in fitting |
| --- | --- |
| [`electron_angular_covariance.npz`](../licketyfit/data/physics/electron_angular_covariance.npz) | Electron-source angular covariance coefficients and source moments on a kinetic-energy grid. |
| [`electron_azimuth.npz`](../licketyfit/data/physics/electron_azimuth.npz) | Electron-source moments used by the azimuth fluctuation model. |
| [`electron_conditional_angular.npz`](../licketyfit/data/physics/electron_conditional_angular.npz) | Conditional electron emission versus kinetic energy and angle, including a coarse grid. |
| [`electron_kaon.json`](../licketyfit/data/physics/electron_kaon.json) | Provenance and table fingerprint for the kaon knock-on electron model. |
| [`electron_kaon.npz`](../licketyfit/data/physics/electron_kaon.npz) | Kaon knock-on electron light versus projectile kinetic energy and emission angle. |
| [`electron_pion.json`](../licketyfit/data/physics/electron_pion.json) | Provenance and table fingerprint for the pion knock-on electron model. |
| [`electron_pion.npz`](../licketyfit/data/physics/electron_pion.npz) | Pion knock-on electron light versus projectile kinetic energy and emission angle. |
| [`electron_proton.json`](../licketyfit/data/physics/electron_proton.json) | Provenance and table fingerprint for the proton knock-on electron model. |
| [`electron_proton.npz`](../licketyfit/data/physics/electron_proton.npz) | Proton knock-on electron light versus projectile kinetic energy and emission angle. |
| [`electron_refined.npz`](../licketyfit/data/physics/electron_refined.npz) | Refined muon knock-on electron light table on a kinetic-energy and angular grid. |
| [`electron_seed.npz`](../licketyfit/data/physics/electron_seed.npz) | Coarser muon electron-light table for straight-track seeding. |
| [`electron_source_moments.npz`](../licketyfit/data/physics/electron_source_moments.npz) | Spectral and statistical moments of the conditional electron emission and zero-source probability. |
| [`electron_source_reference_moments.npz`](../licketyfit/data/physics/electron_source_reference_moments.npz) | Reference electron source moments used in the native source normalization. |
| [`electron_tail_marks.npz`](../licketyfit/data/physics/electron_tail_marks.npz) | Energy-transfer and source-light marks for the subthreshold collision tail. |
| [`kaon_water.json`](../licketyfit/data/physics/kaon_water.json) | Kaon rest energy, Cherenkov threshold, material conventions, and stopping-table fingerprint. |
| [`kaon_water.npz`](../licketyfit/data/physics/kaon_water.npz) | Kaon kinetic energy, visible range, and unrestricted stopping power in water. |
| [`molecular_moments.npz`](../licketyfit/data/physics/molecular_moments.npz) | Detected spectral moments and direct-survival grids for molecular transport. |
| [`muon_water.json`](../licketyfit/data/physics/muon_water.json) | Muon and electron masses, water and threshold conventions, and stopping-table fingerprint. |
| [`muon_water.npz`](../licketyfit/data/physics/muon_water.npz) | Muon kinetic energy, visible range, and restricted and unrestricted stopping power in water. |
| [`native_physical_slope_grid65_v1.npz`](../licketyfit/data/physics/native_physical_slope_grid65_v1.npz) | Tabulated Jacobians of the physical source model over logarithmic range and loss coordinate. |
| [`native_qe_coefficients.npz`](../licketyfit/data/physics/native_qe_coefficients.npz) | QE-weighted cascade moments and spectral attenuation coefficients for electron light. |
| [`native_scalar_coefficients.npz`](../licketyfit/data/physics/native_scalar_coefficients.npz) | Scalar cascade moments and normalization used by the native electron source. |
| [`native_source_provenance.json`](../licketyfit/data/physics/native_source_provenance.json) | Records the water, optical, and collision assumptions of the bundled native electron source. |
| [`physical_source_grid.json`](../licketyfit/data/physics/physical_source_grid.json) | Axes, value order, and fingerprint for the physical covariance closure table. |
| [`physical_source_grid.npz`](../licketyfit/data/physics/physical_source_grid.npz) | Tabulated physical source covariance closure on range and stochastic loss coordinates. |
| [`pion_water.json`](../licketyfit/data/physics/pion_water.json) | Pion rest energy, Cherenkov threshold, material conventions, and stopping-table fingerprint. |
| [`pion_water.npz`](../licketyfit/data/physics/pion_water.npz) | Pion kinetic energy, visible range, and unrestricted stopping power in water. |
| [`proton_water.json`](../licketyfit/data/physics/proton_water.json) | Proton rest energy, Cherenkov threshold, material conventions, and stopping-table fingerprint. |
| [`proton_water.npz`](../licketyfit/data/physics/proton_water.npz) | Proton kinetic energy, visible range, and unrestricted stopping power in water. |
| [`seed_kaon.json`](../licketyfit/data/physics/seed_kaon.json) | Kaon seed normalization, material conventions, and table fingerprint. |
| [`seed_kaon.npz`](../licketyfit/data/physics/seed_kaon.npz) | Kaon mean range, stopping, clock, and cone tables used by the seed. |
| [`seed_muon.json`](../licketyfit/data/physics/seed_muon.json) | Muon seed normalization, reference quantities, and table fingerprint. |
| [`seed_muon.npz`](../licketyfit/data/physics/seed_muon.npz) | Muon mean range, stopping, clock, and cone tables used by the seed. |
| [`seed_pion.json`](../licketyfit/data/physics/seed_pion.json) | Pion seed normalization, material conventions, and table fingerprint. |
| [`seed_pion.npz`](../licketyfit/data/physics/seed_pion.npz) | Pion mean range, stopping, clock, and cone tables used by the seed. |
| [`seed_proton.json`](../licketyfit/data/physics/seed_proton.json) | Proton seed normalization, material conventions, and table fingerprint. |
| [`seed_proton.npz`](../licketyfit/data/physics/seed_proton.npz) | Proton mean range, stopping, clock, and cone tables used by the seed. |
| [`source_derivative_map.json`](../licketyfit/data/physics/source_derivative_map.json) | Coordinate conventions and fingerprint for the local source derivative table. |
| [`source_derivative_map.npz`](../licketyfit/data/physics/source_derivative_map.npz) | Local electron-source changes tabulated over range and loss. |
| [`wcsim_water_optics.json`](../licketyfit/data/physics/wcsim_water_optics.json) | WCSim wavelength-dependent water and PMT data, including the group velocity grid and QE. |

### WCTE calibration overlays

The WCTE runtime selects one of these overlays for an alternate detector or measured run.

#### Measured run 2079

The measured overlay sets the survey geometry, run mask, and receiver positions.

| File | Role in fitting |
| --- | --- |
| [`calibration/run2079/README.rst`](../calibration/run2079/README.rst) | Documents the run-2079 survey, active mask, ADC conversion, and clock preparation. |

| File | Role in fitting |
| --- | --- |
| [`calibration/run2079/detectors/real_primary_geometry.npz`](../calibration/run2079/detectors/real_primary_geometry.npz) | Measured WCTE photocathode sphere centres and inward axes keyed by geometry ID. |
| [`calibration/run2079/detectors/wcte_est_receiver_atlas.npz`](../calibration/run2079/detectors/wcte_est_receiver_atlas.npz) | Receiver-moment atlas for the run-2079 active PMTs. |
| [`calibration/run2079/detectors/wcte_est_simulation.json`](../calibration/run2079/detectors/wcte_est_simulation.json) | Measured layout metadata, source survey identity, and fingerprints. |
| [`calibration/run2079/detectors/wcte_est_simulation.npz`](../calibration/run2079/detectors/wcte_est_simulation.npz) | Run-2079 active channel layout with the survey and complete module geometry. |

#### CDS-off WCSim

The simulation overlay supplies the 106-module WCTE map and geometry.

| File | Role in fitting |
| --- | --- |
| [`calibration/wcte_no_cds/README.rst`](../calibration/wcte_no_cds/README.rst) | Documents the CDS-off geometry export, mapping, and receiver placement. |

| File | Role in fitting |
| --- | --- |
| [`calibration/wcte_no_cds/detectors/wcte_mapping.txt`](../calibration/wcte_no_cds/detectors/wcte_mapping.txt) | Tube-to-module and PMT map for 106-module CDS-off WCSim numbering. |
| [`calibration/wcte_no_cds/detectors/wcte_receiver_atlas.npz`](../calibration/wcte_no_cds/detectors/wcte_receiver_atlas.npz) | Receiver-moment atlas for the CDS-off design layout. |
| [`calibration/wcte_no_cds/detectors/wcte_simulation.json`](../calibration/wcte_no_cds/detectors/wcte_simulation.json) | CDS-off layout metadata, source geometry, and fingerprints. |
| [`calibration/wcte_no_cds/detectors/wcte_simulation.npz`](../calibration/wcte_no_cds/detectors/wcte_simulation.npz) | Positions, axes, channel IDs, and water geometry for all 106 CDS-off modules. |
| [`calibration/wcte_no_cds/detectors/wcte_wcsim_receivers.npz`](../calibration/wcte_no_cds/detectors/wcte_wcsim_receivers.npz) | WCSim photocathode sphere centres and inward axes for the CDS-off layout. |

### Batch example

A fitting job template for a SLURM cluster.

`examples/`

| File | Role in fitting |
| --- | --- |
| [`fit.sbatch`](../examples/fit.sbatch) | SLURM example for running `run_wcsim_iwcd.py` on a simulation NPZ with one CPU per worker. |
