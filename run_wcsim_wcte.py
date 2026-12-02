"""Fit observed WCTE digits from a trusted WCSim NPZ."""

from argparse import BooleanOptionalAction
from dataclasses import asdict
from pathlib import Path

from licketyfit_fast.runners import command_line, parse_run, wcte_yield_flags
from licketyfit_fast.runtime_wcte.options import FitOptions, Processes

# Track hypothesis.
FIT_PARTICLE = "muon"  # muon, pion, kaon, or proton
SEEDING_MODE = "general"  # general or beam
INTERACTION_MODE = "full_length"  # full_length or absorption

# Event selection.
EVENT_START = 0
MAX_EVENTS = None

# Input file.
DATA_FILE = None  # NPZ with digi_hit_pmt, digi_hit_charge (PE) and digi_hit_time (ns).

# Output and execution.
OUTPUT_DIRECTORY = Path("results_wcsim_wcte")
WORKERS = 1
CACHE_DIRECTORY = None
ESTIMATE_UNCERTAINTIES = False  # Report per-track local errors and covariance.
RETURN_MCS_COEFFICIENTS = False  # Save the fitted bends in both transverse planes.

# Additional fit settings.
COSMIC = False  # Compare internal and boundary starts and allow light from crossed mPMTs.
ABSOLUTE_YIELD = False  # True uses the simulation's absolute-light calibration.
LIKELIHOOD_MODE = "charge_time"  # charge_time, charge_only, or timing_only
FIXED_PARAMETERS = {}  # E.g. {"direction": [0, 0, 1]}.

# Optional physics processes.
ENABLE_DELTA_ELECTRONS = True
ENABLE_MCS = True
ENABLE_REFLECTION = True
ENABLE_PHOTON_SCATTERING = True
ENABLE_MICHEL_ELECTRONS = False

# Optional simulation truth.
RETURN_TRUTH = False  # Attach primary-track truth to results.json after fitting.
TRUTH_ROOT_FILE = None  # Matching WCSim ROOT file containing per-step truth.
TRUTH_TREE = "AllSecondaries"
TRUTH_EVENT_ID_OFFSET = 0  # ROOT evt = NPZ event ID + this offset.
TRUTH_POSITION_OFFSET_MM = None  # None aligns the WCSim y origin to the LF water centre.
TRUTH_PRIMARY_TRACK_ID = None  # Optional choice if a ROOT event has several primaries.

# WCSim geometry.
CDS = True  # 97 modules with CDS on, 106 with CDS off. Match the WCSim production.
WCSIM_GEOFILE = None  # Optional geometry export to verify the tube numbering.

def main():
    parser = command_line(
        __doc__, input_path=DATA_FILE, output=OUTPUT_DIRECTORY, workers=WORKERS, start=EVENT_START, limit=MAX_EVENTS,
        cache_directory=CACHE_DIRECTORY, uncertainties=ESTIMATE_UNCERTAINTIES,
        return_mcs_coefficients=RETURN_MCS_COEFFICIENTS
    )
    wcte_yield_flags(parser, no_yield=not ABSOLUTE_YIELD)
    parser.add_argument(
        "--cds", action=BooleanOptionalAction, default=CDS, help="Match WCSim: --cds uses 97 modules, --no-cds uses 106"
    )
    parser.add_argument(
        "--wcsim-geofile", type=Path, default=WCSIM_GEOFILE,
        help="Verify tube-to-PMT numbering against the WCSim geometry export"
    )
    parser.add_argument(
        "--cosmic", action=BooleanOptionalAction, default=COSMIC,
        help="Use LF cosmic reconstruction with boundary hypotheses and mPMT light"
    )
    parser.add_argument(
        "--truth", action=BooleanOptionalAction, default=RETURN_TRUTH,
        help="Attach primary-track water crossings after reconstruction"
    )
    parser.add_argument("--truth-root", type=Path, default=TRUTH_ROOT_FILE, help="Matching WCSim per-step ROOT file")
    parser.add_argument("--truth-tree", default=TRUTH_TREE)
    parser.add_argument("--truth-event-id-offset", type=int, default=TRUTH_EVENT_ID_OFFSET)
    parser.add_argument("--truth-position-offset-mm", type=float, nargs=3, default=TRUTH_POSITION_OFFSET_MM)
    parser.add_argument("--truth-primary-track-id", type=int, default=TRUTH_PRIMARY_TRACK_ID)
    args = parse_run(parser)
    from licketyfit_fast.runtime_wcte.simulation import run_wcsim_wcte

    try:
        options = FitOptions(
            FIT_PARTICLE, SEEDING_MODE, INTERACTION_MODE, LIKELIHOOD_MODE, FIXED_PARAMETERS,
            Processes(
                ENABLE_DELTA_ELECTRONS, ENABLE_MCS, ENABLE_REFLECTION, ENABLE_PHOTON_SCATTERING, ENABLE_MICHEL_ELECTRONS
            ), cosmic=args.cosmic
        )
        # The default muon hypothesis uses the fast correlated fitter.
        settings = None if options == FitOptions() else asdict(options)
        run_wcsim_wcte(args, settings)
    except (ValueError, OSError) as error:
        parser.error(str(error))

if __name__ == "__main__":
    main()
