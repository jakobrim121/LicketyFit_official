"""Prepare selected measured WCTE hits before launching the common fit workers."""

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..paths import ROOT
from ..runners import event_slice, launch

def run_real_wcte(args, options, *, particle, mode, pid, custom):
    import numpy as np
    from licketyfit.detectors.layout import DetectorLayout
    from ..real_data import Preparation, apply_good_pmts, assemble_calibration
    from .event_files import event_tables, write_observations

    bundled = ROOT / "calibration/run2079"
    if args.calibration_directory is None and args.run != 2079:
        raise ValueError(f"Supply a calibration directory for run {args.run}.")
    calibration = Path(args.calibration_directory or bundled).resolve()
    layout = DetectorLayout.load(calibration / "detectors/wcte_est_simulation.npz", detector="WCTE")
    if args.input is not None and args.root:
        raise ValueError("Choose a data file or --root.")
    selection = event_slice(args)
    selected = dict(start_index=args.start, limit=args.limit, indices=args.events)
    metadata = dict(type="real", run_number=args.run, calibration=str(calibration), selection=selected)
    active_ids = None

    if args.input is None or str(args.input).lower().endswith(".root"):
        from .selection import PRODUCTION_ROOT, selected_events

        if mode not in {"nominal", "custom"} or pid not in {"act_tof", "act", "tof"}:
            raise ValueError("Use nominal/custom selection and act_tof/act/tof PID.")
        root = args.root or (str(args.input) if args.input is not None else PRODUCTION_ROOT.format(run=args.run))
        needed = max(args.events) + 1 if args.events is not None else selection.stop
        events, identities, pid_metadata = selected_events(
            root, run=args.run, particle=particle, mode=mode, pid=pid, custom=custom, root_entries=args.root_entries,
            needed=needed, geometry_id=None if args.root_good_pmts else layout.geometry_id,
            tools_path=args.analysis_tools_path
        )
        active_ids = pid_metadata.pop("good_pmts")
        metadata.update(input_format="ROOT", file=root)
        selected.update(
            particle=particle, mode=mode, light_particle_pid_mode=pid, max_root_entries=args.root_entries,
            **pid_metadata
        )
    else:
        args.input = Path(args.input).resolve()
        events, identities = event_tables(args.input, args.event_key)
        metadata.update(input_format=args.input.suffix.lstrip("."), file=str(args.input), key=args.event_key or None)

    metadata["time_reference"] = "hit_derived_event_origin" if events is not None else "prepared_hit_clock"
    with TemporaryDirectory(prefix="licketyfit-wcte-") as temporary:
        work = Path(temporary)
        prepared = None
        mask_source = "calibration"
        if args.root_good_pmts and active_ids is not None:
            mask_source = "Configuration/good_wcte_pmts"
            if not np.array_equal(active_ids, np.sort(layout.geometry_id)):
                prepared = assemble_calibration(work / "real_data", calibration)
                layout = apply_good_pmts(prepared, active_ids, use_bundled_survey=calibration == bundled)
        metadata["good_pmts"] = dict(
            source=mask_source, active_pmt_count=len(layout.geometry_id),
            active_geometry_ids=layout.geometry_id.tolist()
        )
        metadata["geometry_sha256"] = layout.metadata["sha256"]
        if events is not None:
            prep_file = calibration / "preparation.json"
            prep = Preparation() if calibration == bundled and not prep_file.is_file() else Preparation(
                **json.loads(prep_file.read_text())
            )
            indices = list(range(len(events))[selection]) if args.events is None else args.events
            if any(i >= len(events) for i in indices):
                raise ValueError("Selected event index is outside the data.")
            args.input = work / "observations.npz"
            chosen = [events[i] for i in indices]
            if args.root_good_pmts and active_ids is not None:
                # Inactive channels must not move the prompt peak either.
                chosen = [event[np.isin(event[:, 0], layout.geometry_id)] for event in chosen]
            write_observations(args.input, chosen, [identities[i] for i in indices], layout, prep)
            args.start, args.limit, args.events = 0, None, None
        flags = ["--run2079"]
        if prepared is not None or calibration != bundled:
            if prepared is None:
                prepared = assemble_calibration(work / "real_data", calibration)
            flags = ["--real-data-directory", str(prepared)]
        launch(args, "WCTE", no_yield=True, calibration_flags=flags, settings=asdict(options), source=metadata)
