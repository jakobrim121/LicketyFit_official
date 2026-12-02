"""Fit measured WCTE tracks from beam selection or a preselected hit file."""

from argparse import BooleanOptionalAction
from pathlib import Path

from licketyfit_fast.runners import command_line, parse_run
from licketyfit_fast.runtime_wcte.options import FitOptions, Processes

# Run and track hypothesis.
RUN = 2079
FIT_PARTICLE = "muon"  # muon, pion, kaon, or proton
SEEDING_MODE = "general"  # general or beam
INTERACTION_MODE = "full_length"  # full_length or absorption

# ROOT and event selection.
EVENT_START = 0  # Index after particle selection.
MAX_EVENTS = None
MAX_ROOT_ENTRIES = None  # None reads all available ROOT entries when necessary.
PARTICLE_SELECTION_LABEL = "muon"
SELECTION_MODE = "nominal"  # nominal or custom; kaon selection requires explicit cuts.
LIGHT_PARTICLE_PID_MODE = "act_tof"  # act_tof, act, or tof
CUSTOM_SELECTION_CUTS = []  # Triples of branch name, comparison and threshold.
USE_ROOT_GOOD_PMTS = True  # ROOT only. Take the active channels from Configuration/good_wcte_pmts.

# Input files and calibration.
# Pass a ROOT path for collaboration selection, or NPY, NPZ or pickle for preselected hits.
# With no DATA_FILE, use the collaboration ROOT path for RUN unless COLLABORATION_ROOT_FILE is set.
DATA_FILE = None
COLLABORATION_ROOT_FILE = None
USER_EVENT_KEY = ""  # Optional NPZ/pickle key for hit tables.
CALIBRATION_DIRECTORY = None  # By default use the bundled survey and response for run 2079.
ANALYSIS_TOOLS_PATH = None  # Optional path to the collaboration DataLoader and BeamSelection.

# Output and execution.
OUTPUT_DIRECTORY = Path("results_real_wcte")
WORKERS = 1
CACHE_DIRECTORY = None
ESTIMATE_UNCERTAINTIES = False  # Optional per-track local errors and covariance.
RETURN_MCS_COEFFICIENTS = False  # Save the fitted bends in both transverse planes.

# Additional fit settings.
COSMIC = False  # Compare internal and boundary starts and allow light from crossed mPMTs.
LIKELIHOOD_MODE = "charge_time"  # charge_time, charge_only, or timing_only
FIXED_PARAMETERS = {}  # E.g. {"direction": [0, 0, 1]}.

# Optional physics processes.
ENABLE_DELTA_ELECTRONS = True
ENABLE_MCS = True
ENABLE_REFLECTION = True
ENABLE_PHOTON_SCATTERING = True
ENABLE_MICHEL_ELECTRONS = False

def main():
    parser = command_line(
        __doc__, input_path=DATA_FILE, output=OUTPUT_DIRECTORY, workers=WORKERS, start=EVENT_START, limit=MAX_EVENTS,
        cache_directory=CACHE_DIRECTORY, uncertainties=ESTIMATE_UNCERTAINTIES,
        return_mcs_coefficients=RETURN_MCS_COEFFICIENTS
    )
    parser.add_argument("--root", default=COLLABORATION_ROOT_FILE, help="Collaboration ROOT path or URI")
    parser.add_argument("--run", type=int, default=RUN)
    parser.add_argument("--calibration-directory", type=Path, default=CALIBRATION_DIRECTORY)
    parser.add_argument(
        "--root-good-pmts", action=BooleanOptionalAction, default=USE_ROOT_GOOD_PMTS,
        help="Use the ROOT good-PMT list. With --no-root-good-pmts, require the calibration mask to match."
    )
    parser.add_argument("--analysis-tools-path", type=Path, default=ANALYSIS_TOOLS_PATH)
    parser.add_argument("--root-entries", type=int, default=MAX_ROOT_ENTRIES)
    parser.add_argument("--event-key", default=USER_EVENT_KEY)
    parser.add_argument(
        "--cosmic", action=BooleanOptionalAction, default=COSMIC,
        help="Use LF cosmic muon reconstruction with boundary hypotheses and mPMT light"
    )
    args = parse_run(parser, input_required=False)
    if args.run < 1 or (args.root_entries is not None and args.root_entries < 1):
        parser.error("Run and root-entries must be positive.")
    from licketyfit_fast.runtime_wcte.run import run_real_wcte

    try:
        options = FitOptions(
            FIT_PARTICLE, SEEDING_MODE, INTERACTION_MODE, LIKELIHOOD_MODE, FIXED_PARAMETERS,
            Processes(
                ENABLE_DELTA_ELECTRONS, ENABLE_MCS, ENABLE_REFLECTION, ENABLE_PHOTON_SCATTERING, ENABLE_MICHEL_ELECTRONS
            ), cosmic=args.cosmic
        )
        run_real_wcte(
            args, options, particle=PARTICLE_SELECTION_LABEL, mode=SELECTION_MODE, pid=LIGHT_PARTICLE_PID_MODE,
            custom=CUSTOM_SELECTION_CUTS
        )
    except (ImportError, KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))

if __name__ == "__main__":
    main()
