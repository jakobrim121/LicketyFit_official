"""Fit observed IWCD muon digits from a trusted WCSim NPZ."""

from pathlib import Path

from licketyfit_fast.runners import command_line, parse_run, run_iwcd

# Input NPZ has digi_hit_pmt, digi_hit_charge (PE), and digi_hit_time (ns).
DATA_FILE = None
OUTPUT_DIRECTORY = Path("results_wcsim_iwcd")
WORKERS = 1
EVENT_START = 0
MAX_EVENTS = None
CACHE_DIRECTORY = None  # None uses the shared user cache.
ESTIMATE_UNCERTAINTIES = False  # Optional per-track local errors and covariance.
RETURN_MCS_COEFFICIENTS = False  # Save the fitted bends in both transverse planes.

# The optional network uses prompt charges to propose a track. The analytic fit evaluates the proposal.
USE_ML_SEEDER = True
ENABLE_DELTA_ELECTRONS = True
ENABLE_MCS = True
ENABLE_REFLECTION = True
ENABLE_PHOTON_SCATTERING = True  # IWCD water includes Rayleigh scattering.
ENABLE_MICHEL_ELECTRONS = True

def main():
    parser = command_line(
        __doc__, input_path=DATA_FILE, output=OUTPUT_DIRECTORY, workers=WORKERS, start=EVENT_START, limit=MAX_EVENTS,
        cache_directory=CACHE_DIRECTORY, uncertainties=ESTIMATE_UNCERTAINTIES,
        return_mcs_coefficients=RETURN_MCS_COEFFICIENTS
    )
    args = parse_run(parser)
    run_iwcd(
        args,
        dict(
            delta_electrons=ENABLE_DELTA_ELECTRONS, mcs=ENABLE_MCS, reflection=ENABLE_REFLECTION,
            photon_scattering=ENABLE_PHOTON_SCATTERING, michel_electrons=ENABLE_MICHEL_ELECTRONS
        ), use_ml=USE_ML_SEEDER
    )

if __name__ == "__main__":
    main()
