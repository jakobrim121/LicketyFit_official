"""Frozen IWCD neural-network proposals, followed by physical fit refinement.

These small dense networks consume observed charge and fixed PMT normals. They propose a vertex, direction and energy;
they never supply a likelihood or a final fitted value. Their geometry, gain and training calibration are specific to
IWCD. WCTE must use the analytic seeder instead.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

ORIGINAL_WEIGHTS_SHA256 = ("a0f197ba5427bd509f9121b5a9fa5873b76248b5ffa76d92ce8ab7be576b6095")
AUGMENTED_WEIGHTS_SHA256 = ("89c7a809c9cd37ec271c12314ccd6e4fcd8372153bb0c9fa6640bde8d5ca2669")

def charge_features(charge, pmt_normals):
    """One module amplitude and three angular moments, plus two event totals.

    Each IWCD mPMT contains 19 PMTs in fixed geometry order. The network was trained on float32 features; preserve that
    cast and the reduction order.
    """
    charge = np.asarray(charge, dtype=np.float64)
    if charge.ndim != 1 or len(charge) % 19:
        raise ValueError("The IWCD network requires complete 19-PMT modules")
    total = max(float(charge.sum()), 1.0)
    module_charge = charge.reshape(-1, 19).sum(axis=1)
    amplitude = np.sqrt(module_charge / total)
    vector = (charge[:, None] * pmt_normals).reshape(-1, 19, 3).sum(axis=1)
    angular = vector / np.maximum(module_charge[:, None], 1.0) * amplitude[:, None]
    return np.r_[amplitude, angular.ravel(), np.log(total), np.log(1.0 + np.count_nonzero(charge))].astype(np.float32)

def predict(features, weights):
    """Three dense layers, with ReLU after the first two layers."""
    value = ((features - weights["x_mean"]) / weights["x_scale"]).astype(np.float32)
    for layer in range(3):
        value = value @ weights[f"w{layer}"] + weights[f"b{layer}"]
        if layer < 2:
            value = np.maximum(value, 0.0)
    return value * weights["y_scale"] + weights["y_mean"]

def read_weights(path, expected_sha256):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f"IWCD seed weight checksum mismatch: {path.name}")
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}

@dataclass(frozen=True)
class TrackProposal:
    name: str
    vertex_mm: np.ndarray
    direction: np.ndarray
    kinetic_energy_mev: float

class IWCDNetwork:
    """The original, augmented, and fixed ensemble starting points."""
    def __init__(self, original_weights, augmented_weights, compatibility_file, receiver_table):
        self.original = read_weights(original_weights, ORIGINAL_WEIGHTS_SHA256)
        self.augmented = read_weights(augmented_weights, AUGMENTED_WEIGHTS_SHA256)
        self.metadata = json.loads(Path(compatibility_file).read_text())
        if self.metadata["weights_sha256"] != AUGMENTED_WEIGHTS_SHA256:
            raise ValueError("IWCD seed compatibility manifest does not match weights")
        with np.load(receiver_table, allow_pickle=False) as data:
            self.reference_geometry = {
                "P_LOCATIONS": data["pmt_positions_mm"].copy(),
                "PMT_NORMALS": data["pmt_normals"].copy()
            }
        for name, array in self.reference_geometry.items():
            digest = hashlib.sha256(np.asarray(array, dtype="<f8").tobytes()).hexdigest()
            if digest != self.metadata["array_sha256"][name]:
                raise ValueError(f"IWCD seed reference geometry checksum mismatch: {name}")
            array.flags.writeable = False

    def validate_geometry(self, positions, normals):
        """Reject changed geometry or PMT ordering; tolerate placement roundoff."""
        report = {}
        for name, values in (("P_LOCATIONS", positions), ("PMT_NORMALS", normals)):
            actual = np.asarray(values, dtype="<f8")
            reference = self.reference_geometry[name]
            tolerance = 1e-7 if name == "P_LOCATIONS" else 1e-10
            if actual.shape != reference.shape or not np.all(np.isfinite(actual)):
                raise ValueError(f"IWCD seed geometry/order mismatch: {name}")
            maximum = float(np.max(np.abs(actual - reference)))
            if maximum > tolerance:
                raise ValueError(f"IWCD seed geometry/order mismatch: {name}, difference {maximum}")
            report[name] = dict(
                same_index_verified=True, maximum_absolute_difference=maximum, absolute_tolerance=tolerance,
                actual_sha256=hashlib.sha256(actual.tobytes()).hexdigest()
            )
        return report

    def validate(
        self, *, detector_name, positions, normals, geometry_sha256, reference_center_mm, seed_light_scale, charge_gain
    ):
        if detector_name != "IWCD":
            raise ValueError("The supplied ML seeder is specific to IWCD")
        if geometry_sha256 != self.metadata["geometry_sha256"]:
            raise ValueError("IWCD seed geometry fingerprint mismatch")
        if len(positions) != self.metadata["n_pmt"]:
            raise ValueError("IWCD seed receiver count mismatch")
        if not np.isclose(seed_light_scale, self.metadata["scale"], rtol=1e-12, atol=0.0):
            raise ValueError("IWCD seed light calibration mismatch")
        if not np.isclose(charge_gain, self.metadata["response_gain"], rtol=1e-12, atol=0.0):
            raise ValueError("IWCD seed charge gain mismatch")
        if not np.array_equal(np.asarray(reference_center_mm), self.metadata["reference_center_mm"]):
            raise ValueError("IWCD seed coordinate origin mismatch")
        return self.validate_geometry(positions, normals)

    def proposals(self, charge, normals, center):
        features = charge_features(charge, normals)
        original = predict(features, self.original)
        augmented = predict(features, self.augmented)
        # Frozen validation-selected ensemble weights, not fit parameters.
        blend = np.array([0.7078182621846346] * 3 + [0.7419495336798229] * 3 + [0.8598517871547429], dtype=np.float64)
        alternatives = [("original", original), ("augmented", augmented),
                        ("ensemble", (1.0 - blend) * original + blend * augmented)]
        return [
            TrackProposal(
                name,
                np.asarray(center) + 4000 * value[:3], value[3:6] / max(np.linalg.norm(value[3:6]), 1e-20),
                float(250.0 * np.exp(value[6]))
            ) for name, value in alternatives
        ]
