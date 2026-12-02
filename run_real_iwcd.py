"""Fit calibrated IWCD muon digits using measured detector assets and analytic seeding."""

from pathlib import Path

from licketyfit_fast.runners import command_line, parse_run, run_iwcd

# Use hit_pmt_id (acquisition ID), hit_charge_pe, and hit_time_ns in a trusted NPZ.
DATA_FILE = None
CALIBRATION_FILE = None  # JSON with measured PMT response, geometry, mapping, and optical assets.
OUTPUT_DIRECTORY = Path("results_real_iwcd")
WORKERS = 1
EVENT_START = 0
MAX_EVENTS = None
CACHE_DIRECTORY = None
ESTIMATE_UNCERTAINTIES = False  # Optional per-track local errors and covariance.
RETURN_MCS_COEFFICIENTS = False  # Save the fitted bends in both transverse planes.

ENABLE_DELTA_ELECTRONS = True
ENABLE_MCS = True
ENABLE_REFLECTION = True
ENABLE_PHOTON_SCATTERING = True
ENABLE_MICHEL_ELECTRONS = True

def main():
    parser = command_line(
        __doc__, input_path=DATA_FILE, output=OUTPUT_DIRECTORY, workers=WORKERS, start=EVENT_START, limit=MAX_EVENTS,
        cache_directory=CACHE_DIRECTORY, uncertainties=ESTIMATE_UNCERTAINTIES,
        return_mcs_coefficients=RETURN_MCS_COEFFICIENTS
    )
    parser.add_argument("--calibration", type=Path, default=CALIBRATION_FILE)
    args = parse_run(parser)
    if args.calibration is None:
        parser.error("Supply --calibration or edit CALIBRATION_FILE.")
    run_iwcd(
        args,
        dict(
            delta_electrons=ENABLE_DELTA_ELECTRONS, mcs=ENABLE_MCS, reflection=ENABLE_REFLECTION,
            photon_scattering=ENABLE_PHOTON_SCATTERING, michel_electrons=ENABLE_MICHEL_ELECTRONS
        ), use_ml=False, calibration=args.calibration
    )

if __name__ == "__main__":
    main()
