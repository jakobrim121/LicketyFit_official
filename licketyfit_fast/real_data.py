"""Run-2079 survey calibration and the historical measured-hit preparation.

The input is already selected, calibrated data: geometry IDs, ADC charge and calibrated time in ns. Beam/VME particle
selection is upstream of this module. The beam reference below sets only the event time origin, not a vertex prior.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
import shutil

from .paths import CORE, ROOT

@dataclass(frozen=True)
class Preparation:
    adc_per_pe: float = 143.0
    beam_reference_mm: tuple = (0.0, 0.0, -1350.0)
    water_speed_mm_ns: float = 223.0598645833333

    def __post_init__(self):
        if (
            len(self.beam_reference_mm) != 3 or not all(map(math.isfinite, self.beam_reference_mm))
            or not all(math.isfinite(x) and x > 0 for x in (self.adc_per_pe, self.water_speed_mm_ns))
        ):
            raise ValueError("Invalid real-data ADC scale, beam reference or light speed")

def run2079_directory(destination):
    """Assemble full physics assets plus the frozen run-2079 est geometry/mask."""
    return assemble_calibration(destination, ROOT / "calibration/run2079")

def assemble_calibration(destination, calibration):
    """Overlay a run's verified survey and response assets on the common physics tables."""
    destination = Path(destination)
    shutil.copytree(CORE / "data", destination)
    shutil.copytree(calibration, destination, dirs_exist_ok=True)
    return destination

def apply_good_pmts(directory, ids, *, use_bundled_survey=False):
    """Apply a run mask to staged receivers while keeping the physical detector surfaces."""
    import numpy as np
    from licketyfit.detectors.layout import DetectorLayout

    detectors = Path(directory) / "detectors"
    layout_file = detectors / "wcte_est_simulation.npz"
    primary_file = detectors / "real_primary_geometry.npz"
    layout = DetectorLayout.load(layout_file, detector="WCTE")
    with np.load(primary_file, allow_pickle=False) as archive:
        primary = {key: archive[key] for key in ("geometry_id", "sphere_center_mm", "inward_axis")}
    if not np.array_equal(primary["geometry_id"], layout.geometry_id):
        raise ValueError("Primary receiver geometry does not match the survey calibration")
    survey_file = layout_file
    if use_bundled_survey and np.setdiff1d(ids, layout.geometry_id).size:
        survey_file = CORE / "data/detectors/wcte_est_simulation.npz"
        layout = DetectorLayout.load(survey_file, detector="WCTE")
    missing = np.setdiff1d(ids, layout.geometry_id)
    if missing.size:
        raise ValueError(
            f"ROOT good PMTs lack survey calibration: {missing[:8].tolist()}. Supply a matching calibration directory."
        )

    if survey_file != layout_file:
        from licketyfit.detectors.wcte.photocathode import WCTEPrimaryReceiver

        receiver = WCTEPrimaryReceiver(layout, survey_file.with_name("wcte_mpmt_2026_primary.npz"))
        old_rows = np.searchsorted(layout.geometry_id, primary["geometry_id"])
        receiver.center[old_rows] = primary["sphere_center_mm"]
        receiver.normal[old_rows] = primary["inward_axis"]
        primary = dict(geometry_id=layout.geometry_id, sphere_center_mm=receiver.center, inward_axis=receiver.normal)
        # The atlas loader subtracts masked sensors from this survey superset.
        atlas = "wcte_est_receiver_atlas.npz"
        shutil.copy2(survey_file.with_name(atlas), detectors / atlas)

    keep = np.isin(layout.geometry_id, ids)
    with np.load(survey_file, allow_pickle=False) as archive:
        arrays = dict(archive)
    for name in ("pmt_geometry_id", "pmt_module_slot", "pmt_position_mm", "pmt_inward_normal"):
        arrays[name] = arrays[name][keep]
    np.savez_compressed(layout_file, **arrays)
    manifest = dict(
        layout.metadata, pmt_count=int(keep.sum()), parent_geometry_sha256=layout.metadata["sha256"],
        sha256=hashlib.sha256(layout_file.read_bytes()).hexdigest()
    )
    manifest.pop("good_pmt_sha256", None)
    layout_file.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    np.savez_compressed(primary_file, **{key: value[keep] for key, value in primary.items()})
    return DetectorLayout.load(layout_file, detector="WCTE")

def prepare_event(pmt_id, charge_adc, calibrated_time_ns, layout, *, calibration=Preparation()):
    """Return charge PE, channel times and strict prompt bounds for one event.

    Keep the original per-channel summation and histogram order: these details affect floating-point rounding and
    optimizer tie-breaking. Use only with the run-2079 calibration; 143 ADC/PE is not a universal detector constant.
    """
    import numpy as np
    from licketyfit.io.hits import ChannelMapping, DigitizedHits

    event = np.column_stack((pmt_id, charge_adc, calibrated_time_ns))
    clean = event[np.isfinite(event).all(1)]
    counts, edges = np.histogram(clean[:, 2], bins=np.arange(0.0, 4001.0, 1.0))
    if counts.max() <= 0:
        raise ValueError("No calibrated hit in the real-data prompt search window")
    peak = float(edges[int(counts.argmax())])
    lower, upper = max(0.0, peak - 20.0), min(4000.0, peak + 5.0)
    ids = layout.geometry_id
    keep = ((clean[:, 2] > lower) & (clean[:, 2] < upper) & np.isin(clean[:, 0].astype(int), ids))
    hit = clean[keep]
    if not len(hit):
        raise ValueError("No active prompt hit")
    pmt, charge, times = hit[:, 0].astype(int), hit[:, 1] / calibration.adc_per_pe, hit[:, 2]
    lookup = {int(g): p for g, p in zip(ids, layout.position_mm)}
    corrected = np.array([
        t - np.linalg.norm(lookup[int(g)] - calibration.beam_reference_mm) / calibration.water_speed_mm_ns
        for g, t in zip(pmt, times)
    ])
    low = math.floor(float(corrected.min()) / 0.5) * 0.5 - 0.5
    high = math.ceil(float(corrected.max()) / 0.5) * 0.5 + 0.5
    counts, edges = np.histogram(corrected, bins=np.arange(low, high + 0.75, 0.5))
    index = int(counts.argmax())
    offset = float(0.5 * (edges[index] + edges[index + 1]))
    mapping = ChannelMapping.from_geometry_ids(ids)
    charge, times = mapping.combine(
        DigitizedHits(pmt, charge, times - offset), prompt_min_ns=lower - offset, prompt_max_ns=upper - offset
    )
    return charge, times, (lower - offset, upper - offset)
