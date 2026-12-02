"""One isolated, single-thread batch stage. Invoked by the public launcher."""

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
from pathlib import Path
import signal
import time
import traceback

from .paths import configure

class FitBudgetExceeded(BaseException):
    """A numerical stage exceeded its explicit CPU or wall-clock budget."""

@contextmanager
def budget(cpu_seconds, wall_seconds):
    def expired(*unused):
        raise FitBudgetExceeded("Event exceeded CPU/wall budget")

    previous_cpu = signal.signal(signal.SIGPROF, expired)
    previous_wall = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_PROF, cpu_seconds)
    signal.alarm(wall_seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.alarm(0)
        signal.signal(signal.SIGPROF, previous_cpu)
        signal.signal(signal.SIGALRM, previous_wall)

def save(path, data):
    from licketyfit.io.json_output import json_values

    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(json_values(data), allow_nan=False) + "\n")
    temporary.replace(path)

def main():
    started = time.process_time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("wcte", "native", "increment"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--indices", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--chunk", type=int, required=True)
    parser.add_argument("--no-yield", action="store_true")
    parser.add_argument("--uncertainties", action="store_true")
    parser.add_argument("--real-data-directory", type=Path)
    parser.add_argument("--wcte-simulation-directory", type=Path)
    parser.add_argument("--wcte-options", type=Path)
    parser.add_argument("--iwcd-options", type=Path)
    args = parser.parse_args()
    cache = configure(args.stage, args.cache)

    import numpy as np

    # Select the numerical settings before loading the shared I/O and model modules. Each IWCD stage runs in its own
    # worker process.
    iwcd_data = False
    if args.stage == "wcte":
        from .wcte import WCTEFitter
        from .runtime_wcte.options import FitOptions

        options = None if args.wcte_options is None else FitOptions.from_dict(json.loads(args.wcte_options.read_text()))
        context = WCTEFitter(
            absolute_yield=not args.no_yield, cache_directory=cache, real_data_directory=args.real_data_directory,
            simulation_data_directory=args.wcte_simulation_directory, options=options, uncertainties=args.uncertainties
        )
    else:
        from .iwcd import stage_fitter

        settings = None
        if args.iwcd_options is not None:
            from licketyfit.detectors.iwcd.settings import model_options

            snapshot = json.loads(args.iwcd_options.read_text())
            iwcd_data = "calibration" in snapshot
            settings = model_options(snapshot)
        context = stage_fitter(args.stage, cache, iwcd_options=settings)
        if args.stage == "increment":
            from . import engine  # noqa: F401  Configure the correlated numerical settings before I/O.
            from licketyfit.fitter import advance_iwcd

    from licketyfit.io.hits import IWCD_DATA_DIGIT_FIELDS, WCSIM_DIGIT_FIELDS, load_observations

    indices = json.loads(args.indices.read_text())
    out = args.output / args.stage
    out.mkdir(exist_ok=True)
    if args.real_data_directory:
        with np.load(args.input, allow_pickle=False) as data:
            observations = {name: data[name] for name in ("geometry_id", "charge", "times", "bounds")}
            for name in ("preparation_error", "source_event_id", "root_entry_index"):
                if name in data:
                    observations[name] = data[name]
        if not np.array_equal(observations["geometry_id"], context.geometry_id):
            raise ValueError("Observation channels do not match the active survey geometry")
    else:
        observations = load_observations(args.input, fields=IWCD_DATA_DIGIT_FIELDS if iwcd_data else WCSIM_DIGIT_FIELDS)

    def input_hash(index):
        digest = hashlib.sha256()
        if args.real_data_directory:
            arrays = [observations[name][index] for name in ("charge", "times", "bounds")]
        else:
            hit = observations[index]
            arrays = (hit.pmt_id, hit.charge_pe, hit.time_ns)
        for array in arrays:
            digest.update(array.tobytes())
        return digest.hexdigest()

    def native_result(index):
        result = json.loads((args.output / "native" / f"{index:05d}.json").read_text())
        if result["input_sha256"] != input_hash(index):
            raise ValueError("IWCD native and correlated stages received different observations")
        return result

    def fit_one(fitter, index, native=None):
        if args.real_data_directory:
            errors = observations.get("preparation_error")
            if errors is not None and errors[index]:
                raise ValueError(str(errors[index]))
            return fitter.fit_arrays(*(observations[name][index] for name in ("charge", "times", "bounds")))
        hit = observations[index]
        if args.stage == "native":
            return fitter.fit_iwcd_native(hit)
        if args.stage == "increment":
            return advance_iwcd(fitter, hit, native["fit"], uncertainties=args.uncertainties)
        return fitter.fit(hit.pmt_id, hit.charge_pe, hit.time_ns)

    receipt = dict(stage=args.stage, chunk=args.chunk, events=[], status="running")
    receipt_path = args.output / f"receipt_{args.stage}_{args.chunk:04d}.json"
    # Warm up from this worker's assigned hits and freshly reconstructed native states.
    warmup = indices[:1] if args.stage == "wcte" else indices[:3]
    if args.stage == "increment":
        event_budget = (90, 120)
    elif args.real_data_directory:
        event_budget = (120, 180)
    else:
        event_budget = (180, 240)
    frozen = False
    try:
        with context as fitter:
            warmup_errors = []
            for index in warmup:
                try:
                    with budget(900, 1200):
                        native = (native_result(index) if args.stage == "increment" else None)
                        if native is None or native["status"] == "complete":
                            fit_one(fitter, index, native)
                except (Exception, FitBudgetExceeded):
                    warmup_errors.append(dict(index=index, error=traceback.format_exc()))
                gc.collect()
            if gc.get_freeze_count():
                raise RuntimeError("Worker entered with already frozen garbage collector")
            gc.freeze()
            frozen = True
            receipt.update(
                setup_and_warmup_cpu_s=time.process_time() - started, warmup_indices=warmup, warmup_errors=warmup_errors
            )
            for index in indices:
                path = out / f"{index:05d}.json"
                if path.exists():
                    raise FileExistsError(path)
                row = dict(
                    index=index, stage=args.stage, input_sha256=input_hash(index), truth_used_for_fit=False,
                    trained_correction_used=False
                )
                if args.real_data_directory:
                    for name in ("source_event_id", "root_entry_index"):
                        if name in observations:
                            row[name] = int(observations[name][index])
                native = None
                tick, wall = time.process_time(), time.monotonic()
                try:
                    with budget(*event_budget):
                        if args.stage == "increment":
                            native = native_result(index)
                            if native["status"] != "complete":
                                raise ValueError("Native stage failed; no valid incumbent")
                        row.update(status="complete", fit=fit_one(fitter, index, native))
                except (Exception, FitBudgetExceeded) as error:
                    row.update(
                        status="failed", error=traceback.format_exc(), error_message=f"{type(error).__name__}: {error}"
                    )
                    if native is not None and native["status"] == "complete":
                        row.update(status="fallback_native", fit=native["fit"])
                finally:
                    gc.collect()
                if args.uncertainties and row["status"] == "fallback_native":
                    from licketyfit.inference.uncertainty import unavailable

                    row["fit"]["uncertainty"] = unavailable("Correlated stage failed; native estimate retained")
                stage_cpu = time.process_time() - tick
                row.update(stage_cpu_s=stage_cpu, cpu_s=stage_cpu, wall_s=time.monotonic() - wall)
                if native is not None:
                    row.update(
                        native_cpu_s=native["cpu_s"], increment_cpu_s=stage_cpu, cpu_s=native["cpu_s"] + stage_cpu,
                        wall_s=native["wall_s"] + row["wall_s"]
                    )
                save(path, row)
                receipt["events"].append(dict(index=index, status=row["status"], cpu_s=row["cpu_s"]))
                save(receipt_path, receipt)
                print(json.dumps(receipt["events"][-1]), flush=True)
    finally:
        if frozen:
            gc.unfreeze()
        gc.collect()
    receipt.update(status="complete", process_cpu_s=time.process_time() - started)
    save(receipt_path, receipt)

if __name__ == "__main__":
    main()
