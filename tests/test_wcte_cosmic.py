"""Check crossed-module light and isolation of its timing channels."""

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from licketyfit.detectors.layout import DetectorLayout
from licketyfit.physics.module_crossing.geometry import ModuleGeometry
from licketyfit.physics.module_crossing.light import charge_modes, cone_fraction
from licketyfit.readout.arrival_prediction import ArrivalPrediction
from licketyfit.seeding.cosmic import LIGHT_SPEED_MM_NS, _arrival
from licketyfit_fast.runtime_wcte.cosmic import MAX_HARDWARE_FRACTION, _outside_module, _profile_charge
from licketyfit_fast.runtime_wcte.options import FitOptions

class WCTECosmicTests(unittest.TestCase):
    def test_causal_time_respects_both_segment_ends(self):
        pmts = np.array([[-50.0, 0, 0], [100.0, 50, 0], [400.0, 0, 0]])
        index, length = 1.344, 200.0
        emission = 100.0 - 50.0 / np.sqrt(index**2 - 1)
        expected = np.array([index * 50, emission + index * np.hypot(100.0 - emission, 50.0), length + index * 200])
        times = _arrival(pmts, np.zeros(3), np.array([1.0, 0, 0]), length, index)
        np.testing.assert_allclose(times, expected / LIGHT_SPEED_MM_NS)

    def test_hardware_light_needs_transparent_track_above_threshold(self):
        layouts = (
            "licketyfit/data/detectors/wcte_simulation.npz", "calibration/wcte_no_cds/detectors/wcte_simulation.npz",
            "calibration/run2079/detectors/wcte_est_simulation.npz"
        )
        for path in layouts:
            filename = Path(__file__).resolve().parents[1] / path
            layout = DetectorLayout.load(filename, detector="WCTE")
            module = ModuleGeometry.from_layout(layout, 100)
            self.assertIsNotNone(module)
            axis = module.axis
            point = module.centre + module.outer_radius * axis
            hit = layout.water.ray_exit_hit(point + axis, -axis)
            self.assertEqual(hit.slot, 100)
            parameters = dict(mass=105.6583755, light_per_mm=1000.0)
            light = charge_modes(module, hit.point_mm, axis, entry=True, kinetic_energy=900.0, **parameters)
            self.assertGreater(light[0].sum(), 1)
            self.assertTrue(np.all(light >= 0))
            # The reversed outward segment is in water. The charged track is below threshold in the second case.
            for entry, energy in ((False, 900.0), (True, 1.0)):
                light = charge_modes(module, hit.point_mm, axis, entry=entry, kinetic_energy=energy, **parameters)
                np.testing.assert_array_equal(light, 0)

    def test_symmetric_cone_through_half_aperture(self):
        np.testing.assert_allclose(
            cone_fraction(np.array([0.0, 1.0, 1.0]), 0.6, np.array([0.0, 0.4, 0.7])), [0.5, 1.0, 0.0]
        )

    def test_profile_keeps_the_charge_sum_and_obeys_amplitude_caps(self):
        observed = np.array([1.0, 1000.0, 1000.0])
        optical = SimpleNamespace(expected_pe=np.array([100.0, 5.0, 5.0]), pe_scale=1.0)
        components = {"local": np.array([0.0, 50.0, 0.0]), "shell": np.array([0.0, 0.0, 200.0])}

        class Response:
            def charge_nll(self, expected):
                return self.charge_nll_with_score(expected)[0]

            def charge_nll_with_score(self, expected):
                return np.sum(expected - observed * np.log(expected)), 1 - observed / expected

        response = Response()
        expected, amplitudes = _profile_charge(response, optical, components, relative_yield=True)
        self.assertAlmostEqual(expected.sum(), optical.expected_pe.sum())
        self.assertLessEqual(sum(amplitudes.values()), optical.expected_pe.sum() * MAX_HARDWARE_FRACTION + 1e-7)
        self.assertLess(response.charge_nll(expected), response.charge_nll(optical.expected_pe))
        self.assertEqual(float(optical.expected_pe[0]), 100.0)

    def test_timing_mask_keeps_alignment_of_reflected_and_direct_light(self):
        active = np.array([3, 4, 6])
        base = np.arange(12).reshape(4, 3)
        transfer = np.arange(6).reshape(3, 2)
        prediction = ArrivalPrediction(active, base, base + 1, 2.0, np.ones(2), np.zeros(2), transfer, transfer + 1)
        masked = _outside_module(prediction, [4, 5], 0.8)
        np.testing.assert_array_equal(masked.active, [3, 6])
        np.testing.assert_array_equal(masked.base_mass, base[:, [0, 2]])
        np.testing.assert_array_equal(masked.reflection_transfer, transfer[[0, 2]])
        self.assertEqual(masked.pe_scale, 1.6)
        np.testing.assert_array_equal(prediction.active, [3, 4, 6])

    def test_mode_parameters(self):
        self.assertFalse(FitOptions().cosmic)
        self.assertTrue(FitOptions.from_dict({"cosmic": True}).cosmic)
        for invalid in ({
            "particle": "pion"
        }, {
            "seeding": "beam"
        }, {
            "interaction": "absorption"
        }, {
            "likelihood": "timing_only"
        }, {
            "fixed": {
                "x0_mm": 1.0
            }
        }):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "COSMIC"):
                FitOptions(cosmic=True, **invalid)

if __name__ == "__main__":
    unittest.main()
