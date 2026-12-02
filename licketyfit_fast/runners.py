"""Shared command-line and batch wiring for the four editable runners."""

from dataclasses import asdict
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .paths import limit_numerical_threads

def command_line(
    description, *, input_path, output, workers, start, limit, cache_directory, uncertainties=False,
    return_mcs_coefficients=False
):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("input", nargs="?", type=Path, default=input_path)
    parser.add_argument("--output", type=Path, default=output, help="New directory for results.json")
    parser.add_argument("--workers", type=int, default=workers, help="Number of independent CPU workers")
    parser.add_argument("--start", type=int, default=start, help="First zero-based event index")
    parser.add_argument("--limit", type=int, default=limit, help="Maximum event count")
    parser.add_argument("--events", type=int, nargs="+", help="Explicit zero-based event indices")
    parser.add_argument("--cache-directory", type=Path, default=cache_directory)
    parser.add_argument(
        "--uncertainties", action=argparse.BooleanOptionalAction, default=uncertainties,
        help="Report approximate per-event parameter errors and covariance"
    )
    mcs_output_flag(parser, default=return_mcs_coefficients)
    return parser

def mcs_output_flag(parser, *, default=False):
    parser.add_argument(
        "--mcs-coefficients", action=argparse.BooleanOptionalAction, default=default,
        help="Report fitted MCS coefficients and their transverse axes"
    )

def parse_run(parser, *, input_required=True):
    args = parser.parse_args()
    if input_required and args.input is None:
        parser.error("Supply an input file or edit DATA_FILE.")
    if args.workers < 1 or args.start < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Workers and limit must be positive and start must be nonnegative.")
    if args.events is not None:
        if args.start or args.limit is not None:
            parser.error("Choose explicit --events or --start/--limit.")
        if min(args.events) < 0 or len(args.events) != len(set(args.events)):
            parser.error("Event indices must be nonnegative and unique.")
    limit_numerical_threads()
    return args

def wcte_yield_flags(parser, *, no_yield=None):
    """Expose the WCTE light scale with its existing free-yield switch."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--no-yield", action="store_true", help="Use an event-specific WCTE light scale")
    group.add_argument(
        "--absolute-yield", dest="no_yield", action="store_false",
        help="Use the absolute-light calibration for WCTE simulation"
    )
    parser.set_defaults(no_yield=no_yield)

def event_slice(args):
    """The same slice applies to selected ROOT entries and prepared arrays."""
    return slice(args.start, None if args.limit is None else args.start + args.limit)

def launch(args, detector, *, no_yield=None, settings=None, calibration_flags=(), source=None, truth_reader=None):
    from .__main__ import main as run

    command = [
        str(args.input), "--detector", detector, "--output",
        str(args.output), "--workers",
        str(args.workers), *calibration_flags
    ]
    if args.cache_directory is not None:
        command += ["--cache-directory", str(args.cache_directory)]
    if no_yield is not None:
        command.append("--no-yield" if no_yield else "--absolute-yield")
    if args.uncertainties:
        command.append("--uncertainties")
    if args.mcs_coefficients:
        command.append("--mcs-coefficients")
    if args.events is not None:
        command += ["--events", *map(str, args.events)]
    selection = event_slice(args)
    if settings is None:
        return run(command, event_slice=selection, source=source, truth_reader=truth_reader)
    with TemporaryDirectory(prefix="licketyfit-settings-") as temporary:
        options = Path(temporary) / "options.json"
        options.write_text(json.dumps(settings))
        return run(
            command + [f"--{detector.lower()}-options", str(options)], event_slice=selection, source=source,
            truth_reader=truth_reader
        )

def run_iwcd(args, processes, *, use_ml, calibration=None):
    from licketyfit.physics.processes import Processes

    choices = Processes(**processes)
    settings = None
    if choices != Processes(michel_electrons=True) or not use_ml or calibration is not None:
        settings = dict(processes=asdict(choices), use_ml=use_ml)
    if calibration is not None:
        settings["calibration"] = str(Path(calibration).resolve())
    launch(args, "IWCD", settings=settings)
