"""Fit measured NPZ digits and write one independently usable JSON line/event.

This interface handles file selection and progress only. Event preparation, physics, optimization and output coordinates
belong to their own modules.
"""

import argparse
import json
import os
from pathlib import Path
import time

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", choices=["IWCD", "WCTE"], required=True)
    parser.add_argument("--particle", choices=["muon", "pion", "kaon", "proton"], default="muon")
    parser.add_argument("--interaction-mode", choices=["full_length", "absorption"], default="full_length")
    parser.add_argument("--input", type=Path, required=True, help="Trusted WCSim digit NPZ file")
    parser.add_argument("--output", type=Path, required=True, help="New JSON-lines output file")
    parser.add_argument("--events", type=int, nargs="+", help="Zero-based indices; default: all events")
    parser.add_argument("--cache", type=Path, help="Directory for locally compiled kernels")
    parser.add_argument("--exact-source", action="store_true", help="Solve IWCD source closures directly")
    parser.add_argument("--geometry", choices=["design", "est"], help="WCTE PMT placement; default design")
    args = parser.parse_args(argv)
    # The supplied Fir fitter is measured with one numerical thread per worker. Set this before NumPy/Numba import: many
    # tiny parallel regions otherwise cost more than their arithmetic. Parallelize separate events in separate processes
    # when processing a cohort.
    for name in (
        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS"
    ):
        os.environ[name] = "1"
    args.cache = args.cache or Path.cwd() / ".licketyfit_cache"
    os.environ["NUMBA_CACHE_DIR"] = str(args.cache.resolve() / "numba")
    from .fitter import Fitter
    from .io.hits import load_wcsim_observations
    from .io.json_output import json_values

    observations = load_wcsim_observations(args.input)
    indices = list(range(len(observations))) if args.events is None else args.events
    if len(indices) != len(set(indices)) or any(i < 0 or i >= len(observations) for i in indices):
        parser.error("Event indices must be unique and within the input event count")
    if args.output.exists():
        parser.error("Output already exists; choose a new filename")
    fitter = Fitter(
        args.detector, cache_directory=args.cache, geometry=args.geometry, particle=args.particle,
        interaction_mode=args.interaction_mode, exact_source=args.exact_source
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with args.output.open("x") as stream:
        for index in indices:
            hits = observations[index]
            start = time.monotonic()
            record = {"event_index": index, "input_file": str(args.input.resolve())}
            try:
                record["fit"] = fitter.fit_hits(hits.pmt_id, hits.charge_pe, hits.time_ns)
            except (ValueError, FloatingPointError, RuntimeError) as error:
                failed += 1
                record["error"] = f"{type(error).__name__}: {error}"
            record["elapsed_seconds"] = time.monotonic() - start
            stream.write(json.dumps(json_values(record), allow_nan=False) + "\n")
            stream.flush()
            state = record.get("error", "complete")
            print(f"Event {index}: {state} ({record['elapsed_seconds']:.3f} s)", flush=True)
    fitter.close()
    return int(failed > 0)
