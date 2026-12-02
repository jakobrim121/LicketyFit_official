"""Load IWCD fit switches and, for data, the measured detector calibration."""

from dataclasses import asdict, replace
import json
import math
from pathlib import Path

from ..layout import DetectorLayout
from ..profiles import IWCD_SIMULATION
from ..quantum_efficiency import QuantumEfficiencyCalibration
from ..transit_time import TransitTimeCalibration
from ...readout.event_response import ResponseSettings

def snapshot(values, base_directory):
    """Resolve calibration paths before writing the worker configuration."""
    switches = replace(IWCD_SIMULATION.processes, **values.get("processes", {}))
    use_ml = values.get("use_ml", "calibration" not in values)
    if type(use_ml) is not bool or values.keys() - {"processes", "use_ml", "calibration"}:
        raise ValueError("IWCD options are processes, use_ml and calibration")
    result = dict(processes=asdict(switches), use_ml=use_ml)
    if "calibration" in values:
        if use_ml:
            raise ValueError("Calibrated IWCD data requires the analytic seeder")
        path = (base_directory / Path(values["calibration"])).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        # Snapshot the measured settings with absolute asset paths for both worker stages.
        calibration = json.loads(path.read_text())
        for key in ("assets_directory", "layout", "mapping_file"):
            if key not in calibration:
                raise ValueError(f"IWCD calibration requires {key}")
            calibration[key] = str((path.parent / Path(calibration[key])).resolve())
        result.update(calibration=calibration, calibration_source=str(path))
    return result

def model_options(settings):
    """Build the same detector profile for both worker stages."""
    profile = replace(
        IWCD_SIMULATION, use_iwcd_ml=settings["use_ml"],
        processes=replace(IWCD_SIMULATION.processes, **settings["processes"])
    )
    calibration = settings.get("calibration")
    if calibration is None:
        return {"profile": profile}
    timing = TransitTimeCalibration(**calibration["timing"])
    readout = calibration["response"]
    if readout.keys() != {"gain_pe", "spe_width_pe", "threshold_pe", "digitizer_output_factor"}:
        raise ValueError("Supply measured IWCD gain, SPE width, threshold and digitizer output factor")
    scales = {name: calibration[name] for name in ("seed_light_scale", "refined_light_scale")}
    if not all(math.isfinite(value) and value > 0 for value in scales.values()):
        raise ValueError("IWCD light scales must be finite and positive")
    profile = replace(
        profile, response=ResponseSettings("gaussian_censored", timing, **readout),
        quantum_efficiency=QuantumEfficiencyCalibration(**calibration["quantum_efficiency"]),
        acceptance=replace(profile.acceptance, **calibration.get("angular_acceptance", {})),
        reflection_optics=replace(profile.reflection_optics, **calibration.get("reflection_optics", {})), **scales
    )
    return dict(
        profile=profile, data_directory=Path(calibration["assets_directory"]),
        layout=DetectorLayout.load(calibration["layout"],
                                   detector="IWCD"), mapping_file=Path(calibration["mapping_file"])
    )
