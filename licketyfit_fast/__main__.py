"""Fit selected muon observations using the accepted fast detector workflows."""

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
import resource
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from .paths import ROOT, limit_numerical_threads
from .runners import mcs_output_flag, wcte_yield_flags

def main(argv=None, *, event_slice=slice(None), source=None, truth_reader=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Trusted observed-digit NPZ; prepared arrays for real data")
    parser.add_argument("--detector", choices=("WCTE", "IWCD"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for results.json")
    parser.add_argument("--events", type=int, nargs="+", help="Selected zero-based event indices; default all")
    parser.add_argument("--workers", type=int, default=1, help="Independent single-CPU workers")
    wcte_yield_flags(parser)
    parser.add_argument(
        "--uncertainties", action=argparse.BooleanOptionalAction, default=False,
        help="Report approximate per-event parameter errors and covariance"
    )
    mcs_output_flag(parser)
    parser.add_argument("--real-data-directory", type=Path, help="Prepared WCTE survey and active-PMT calibration")
    parser.add_argument("--wcte-simulation-directory", type=Path, help="WCTE simulation geometry and physics assets")
    parser.add_argument("--run2079", action="store_true", help="Use bundled run-2079 survey/mask calibration")
    parser.add_argument("--wcte-options", type=Path, help="JSON settings for selectable WCTE reconstruction")
    parser.add_argument("--iwcd-options", type=Path, help="JSON settings for IWCD physics and data calibration")
    parser.add_argument("--cache-directory", type=Path, default=Path.home() / ".cache/licketyfit-fast")
    args = parser.parse_args(argv)
    if args.no_yield is None:
        args.no_yield = args.detector == "WCTE"
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.detector == "IWCD" and (args.no_yield or args.run2079 or args.real_data_directory):
        parser.error("Accepted IWCD mode requires yield ON and its own detector geometry")
    if (args.run2079 or args.real_data_directory) and not args.no_yield:
        parser.error("Real WCTE data uses an event-specific light scale.")
    if args.run2079 and args.real_data_directory:
        parser.error("Choose --run2079 or --real-data-directory")
    if args.wcte_simulation_directory and (args.detector != "WCTE" or args.run2079 or args.real_data_directory):
        parser.error("--wcte-simulation-directory applies only to simulated WCTE inputs")
    limit_numerical_threads()
    options = None
    option_flag = None
    if args.wcte_options is not None:
        if args.detector != "WCTE":
            parser.error("--wcte-options applies only to WCTE")
        from .runtime_wcte.options import FitOptions

        try:
            options = asdict(FitOptions.from_dict(json.loads(args.wcte_options.read_text())))
        except (OSError, TypeError, ValueError) as error:
            parser.error(str(error))
        option_flag = "--wcte-options"
    if args.iwcd_options is not None:
        if args.detector != "IWCD":
            parser.error("--iwcd-options applies only to IWCD")
        from licketyfit.detectors.iwcd.settings import snapshot

        try:
            path = args.iwcd_options.resolve()
            options = snapshot(json.loads(path.read_text()), path.parent)
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(str(error))
        option_flag = "--iwcd-options"
    args.input = args.input.resolve()
    args.output = args.output.resolve()
    args.cache_directory = args.cache_directory.resolve()
    import numpy as np

    from licketyfit.io.hits import IWCD_DATA_DIGIT_FIELDS, WCSIM_DIGIT_FIELDS
    from .results import event_record, input_event_ids, write_results

    iwcd_data = option_flag == "--iwcd-options" and "calibration" in options
    key = (
        "charge" if args.run2079 or args.real_data_directory else
        IWCD_DATA_DIGIT_FIELDS[0] if iwcd_data else WCSIM_DIGIT_FIELDS[0]
    )
    with np.load(args.input, allow_pickle=True) as data:
        if key not in data.files:
            parser.error(f"Input requires the {key!r} observation array")
        count = len(data[key])
        source_ids = input_event_ids(data, count)
    indices = list(range(count)[event_slice]) if args.events is None else args.events
    if (not indices or len(set(indices)) != len(indices) or any(i < 0 or i >= count for i in indices)):
        parser.error("Event indices must be nonempty, unique and inside the input file")
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = run_metadata(args, options, source, event_slice, iwcd_data=iwcd_data)
    output = args.output / "results.json"
    truth, truth_error = {}, None
    with TemporaryDirectory(prefix="licketyfit-fit-") as temporary:
        work = Path(temporary)
        final_stage = fit_batch(args, work, indices, options, option_flag)
        summary = summarize(work, final_stage.name, len(indices), started)
        if truth_reader is not None:
            report = dict(metadata["source"].get("truth", {}))
            metadata["source"]["truth"] = report
            try:
                truth = truth_reader(args.input, indices)
                report["status"] = "complete"
            except Exception as error:
                # Preserve the fitted tracks if the optional ROOT join fails.
                truth_error = error
                report.update(status="failed", error=f"{type(error).__name__}: {error}")
        events = (
            event_record(
                json.loads((final_stage / f"{index:05d}.json").read_text()),
                source_event_id=None if source_ids is None else source_ids[index], truth=truth.get(index),
                uncertainty=args.uncertainties, mcs=args.mcs_coefficients,
                mcs_enabled=metadata["settings"]["processes"]["mcs"]
            ) for index in indices
        )
        write_results(output, metadata, summary, events)
    print(json.dumps(summary, indent=2))
    print(f"Results written to {output}")
    if truth_error is not None:
        raise truth_error

def run_metadata(args, options, source, selection, *, iwcd_data):
    """Record effective settings once, including the implicit default fit options."""
    from .results import UNITS

    settings = dict(options or {})
    if args.detector == "WCTE":
        if options is None:
            from .runtime_wcte.options import FitOptions

            settings.update(asdict(FitOptions()))
    else:
        if options is None:
            from licketyfit.detectors.profiles import IWCD_SIMULATION

            settings.update(processes=asdict(IWCD_SIMULATION.processes), use_ml=IWCD_SIMULATION.use_iwcd_ml)
        settings["particle"] = "muon"
    settings.update(
        absolute_yield=not args.no_yield, estimate_uncertainties=args.uncertainties,
        return_mcs_coefficients=args.mcs_coefficients
    )
    if source is None:
        measured = bool(args.run2079 or args.real_data_directory or iwcd_data)
        source = dict(
            type="real" if measured else "wcsim", file=str(args.input),
            time_reference="prepared_hit_clock" if args.run2079 or args.real_data_directory else "input_hit_clock"
        )
        if args.run2079:
            source.update(run_number=2079, calibration=str(ROOT / "calibration/run2079"))
        elif args.real_data_directory or args.wcte_simulation_directory:
            source["calibration"] = str((args.real_data_directory or args.wcte_simulation_directory).resolve())
    source = dict(source)
    source.setdefault(
        "selection",
        dict(
            start_index=selection.start or 0,
            limit=None if selection.stop is None else selection.stop - (selection.start or 0), indices=args.events
        )
    )
    record = dict(
        detector=args.detector, source=source, settings=settings, units=UNITS, truth_used_for_fit=False,
        trained_correction_used=False
    )
    if (ROOT / "RELEASE.json").is_file():
        record["snapshot"] = json.loads((ROOT / "RELEASE.json").read_text())["snapshot"]
    return record

def fit_batch(args, work, indices, options, option_flag):
    """Run isolated numerical stages and keep their working files in scratch space."""
    if options is not None:
        # Workers read the same validated settings snapshot, even if the input config is edited during a run.
        option_snapshot = work / "fit_options.json"
        option_snapshot.write_text(json.dumps(options, indent=2) + "\n")
    if args.run2079:
        from .real_data import run2079_directory

        args.real_data_directory = run2079_directory(work / "real_data")
    elif args.real_data_directory:
        args.real_data_directory = args.real_data_directory.resolve()
    workers = min(args.workers, len(indices))
    chunks = [indices[i::workers] for i in range(workers)]
    stages = ("native", "increment") if args.detector == "IWCD" else ("wcte", )
    cosmic = option_flag == "--wcte-options" and options.get("cosmic", False)
    # The native cosmic fit uses the system allocator.
    worker_environment = dict(os.environ, PYTHONMALLOC="malloc") if cosmic else None
    for number, chunk in enumerate(chunks):
        (work / f"indices_{number:04d}.json").write_text(json.dumps(chunk))

    def run_chunk(number):
        for stage in stages:
            command = [
                sys.executable, "-m", "licketyfit_fast.worker", "--stage", stage, "--input",
                str(args.input), "--output",
                str(work), "--indices",
                str(work / f"indices_{number:04d}.json"), "--chunk",
                str(number), "--cache",
                str(args.cache_directory / args.detector.lower() / stage / str(number))
            ]
            if args.no_yield:
                command.append("--no-yield")
            if args.uncertainties and stage != "native":
                command.append("--uncertainties")
            if args.real_data_directory:
                command += ["--real-data-directory", str(args.real_data_directory)]
            if args.wcte_simulation_directory:
                command += ["--wcte-simulation-directory", str(args.wcte_simulation_directory.resolve())]
            if option_flag is not None:
                command += [option_flag, str(option_snapshot)]
            log_path = work / f"worker_{stage}_{number:04d}.log"
            try:
                with log_path.open("x") as log:
                    subprocess.run(
                        command, cwd=ROOT, env=worker_environment, stdout=log, stderr=subprocess.STDOUT, check=True
                    )
            except subprocess.CalledProcessError:
                with log_path.open(errors="replace") as log:
                    sys.stderr.writelines(deque(log, maxlen=30))
                raise

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run_chunk, range(workers)))
    return work / stages[-1]

def summarize(work, final_stage, requested, started):
    """Collect the counts and timing before optional truth and export."""
    receipts = [json.loads(path.read_text()) for path in sorted(work.glob("receipt_*.json"))]
    final_receipts = [receipt for receipt in receipts if receipt["stage"] == final_stage]
    events = [event for receipt in final_receipts for event in receipt["events"]]
    if len(events) != requested:
        raise RuntimeError("Incomplete worker receipts")
    statuses = Counter(event["status"] for event in events)
    own_cpu = resource.getrusage(resource.RUSAGE_SELF)
    child_cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    total_cpu = (own_cpu.ru_utime + own_cpu.ru_stime + child_cpu.ru_utime + child_cpu.ru_stime)
    return dict(
        requested=requested, complete=statuses["complete"], failed=statuses["failed"],
        fallback_native=statuses["fallback_native"], workers=len(final_receipts),
        mean_event_cpu_s=sum(event["cpu_s"] for event in events) / requested,
        worker_process_cpu_s=sum(receipt["process_cpu_s"] for receipt in receipts), total_cpu_s_at_summary=total_cpu,
        mean_total_cpu_s_at_summary=total_cpu / requested, elapsed_wall_s=time.monotonic() - started,
        timing_note="Event CPU covers preparation, fitting and collection. Worker CPU also includes setup and warmup. "
        "Total CPU includes the launcher, workers and compiler children. Timing ends before truth and export."
    )

if __name__ == "__main__":
    main()
