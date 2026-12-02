"""Match WCTE simulation tube numbers to the selected detector geometry."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..paths import CORE, ROOT
from ..real_data import assemble_calibration
from ..runners import launch

def tube_table(path, *, header_lines=0):
    rows = np.loadtxt(path, skiprows=header_lines, usecols=(0, 1, 2), ndmin=2)
    return rows[np.argsort(rows[:, 0])]

def truth_configuration(args, data):
    """Validate the companion tree and bind reporting to the selected layout."""
    from licketyfit.detectors.layout import DetectorLayout
    from .truth import TruthSource

    if not args.truth_root:
        raise ValueError("Set TRUTH_ROOT_FILE or pass --truth-root when truth reporting is enabled")
    root = Path(args.truth_root).expanduser().resolve()
    layout = DetectorLayout.load(data / "detectors/wcte_simulation.npz", detector="WCTE")
    offset = args.truth_position_offset_mm
    if offset is None:
        water = layout.water
        offset = (0.0, 0.5 * (water.prism_y_min_mm + water.prism_y_max_mm), 0.0)
    offset = np.asarray(offset, dtype=float)
    if offset.shape != (3, ) or not np.isfinite(offset).all():
        raise ValueError("TRUTH_POSITION_OFFSET_MM must be three finite numbers in mm")
    if args.truth_primary_track_id is not None and args.truth_primary_track_id < 1:
        raise ValueError("TRUTH_PRIMARY_TRACK_ID must be positive")
    truth = TruthSource(
        root, args.truth_tree, args.truth_event_id_offset, tuple(offset.tolist()), args.truth_primary_track_id
    )
    with truth.open() as file:
        truth.schema(file)
    return truth, layout

def run_wcsim_wcte(args, settings):
    calibration = ROOT / "calibration/wcte_no_cds"
    data = CORE / "data" if args.cds else calibration
    mapping = data / "detectors/wcte_mapping.txt"
    expected = tube_table(mapping)
    source = dict(
        type="wcsim", file=str(Path(args.input).resolve()), cds=args.cds, active_pmt_count=len(expected),
        time_reference="input_hit_clock"
    )
    if args.wcsim_geofile is not None:
        if not np.array_equal(tube_table(args.wcsim_geofile, header_lines=5), expected):
            raise ValueError(
                f"The WCSim geofile has different tube numbering from CDS={args.cds}. Check the CDS setting."
            )
        source["wcsim_geofile"] = str(Path(args.wcsim_geofile).resolve())
    truth_reader = None
    if args.truth:
        from .truth import read_truth

        truth, layout = truth_configuration(args, data)
        source["truth"] = dict(
            root=str(truth.root), tree=truth.tree, event_id_offset=truth.event_id_offset,
            position_offset_mm=truth.position_offset_mm, primary_track_id=truth.primary_track_id,
            geometry_sha256=layout.metadata["sha256"], boundary="WCTE prism minus configured mPMT domes"
        )
        truth_reader = partial(read_truth, source=truth, layout=layout)
    if args.cds:
        return launch(args, "WCTE", no_yield=args.no_yield, settings=settings, source=source, truth_reader=truth_reader)
    with TemporaryDirectory(prefix="licketyfit-wcte-no-cds-") as temporary:
        assets = assemble_calibration(Path(temporary) / "data", calibration)
        return launch(
            args, "WCTE", no_yield=args.no_yield, settings=settings, source=source, truth_reader=truth_reader,
            calibration_flags=("--wcte-simulation-directory", str(assets))
        )
