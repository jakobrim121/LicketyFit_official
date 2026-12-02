"""Check covariance projection, physical derivatives, and clock conversion."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from licketyfit.detectors.iwcd.event_clock import publish_clock
from licketyfit.inference.uncertainty import Information, covariance, estimate, parameter_response
from licketyfit.physics.michel_electrons.fusion import stop_information
from licketyfit.physics.michel_electrons.stop_update import updater

class UncertaintyTests(unittest.TestCase):
    def test_profiles_nuisance(self):
        # Minimizing (4 x^2 + 2 x y + y^2) / 2 over y gives 3 x^2 / 2.
        result, _ = covariance(np.array([[4., 1.], [1., 1.]]), np.array([[1., 0.]]))
        self.assertAlmostEqual(result[0, 0], 1. / 3.)

    def test_retains_range_loss_cross_term(self):
        info = np.eye(38)
        info[np.ix_([5, 31], [5, 31])] = [[5., 2.], [2., 2.]]
        response = np.eye(7, 38)
        response[5, [5, 31]] = [2., 3.]
        result, _ = covariance(info, response)
        self.assertAlmostEqual(result[5, 5], (8. - 24. + 45.) / 6.)

    def test_profiles_free_brightness(self):
        axes = np.r_[np.arange(32), 38]
        info = np.eye(39)
        info[np.ix_([0, 38], [0, 38])] = [[2., 1.], [1., 1.]]
        result, _ = covariance(info[np.ix_(axes, axes)], np.eye(7, 39)[:, axes])
        self.assertAlmostEqual(result[0, 0], 1.)

    def test_rejects_unusable_information(self):
        for diagonal in ([1., -1.], [1., 0.], [1., 1e-15], [1., np.nan]):
            with self.subTest(diagonal=diagonal), self.assertRaises(ValueError):
                covariance(np.diag(diagonal), np.eye(2))

    def test_momentum_response(self):
        material = SimpleNamespace(mass_mev=100., energy_to_range_mm=lambda e: e, range_mm_to_energy=lambda r: r)
        state = np.zeros(39)
        state[5], state[31] = 500., .5
        with patch(
            "licketyfit.physics.energy_loss.energy_fluctuations.law", side_effect=lambda radius: {
                "k": [.2 * radius],
                "phi": [.01 * radius]
            }
        ):
            values, response = parameter_response(state, material, .0004)
        kinetic = 102.5
        momentum = np.sqrt(kinetic * (kinetic + 200.))
        self.assertAlmostEqual(values[5], momentum)
        self.assertAlmostEqual(response[5, 5], (kinetic + 100.) / momentum * .205, places=8)
        self.assertAlmostEqual(response[5, 31], (kinetic + 100.) / momentum * 5.)
        np.testing.assert_array_equal(response[:, 38], 0.)

    def test_fixed_parameters_and_absolute_clock(self):
        state = np.array([0., 0., 0., 0., 0., 500., 1.125])
        material = SimpleNamespace(mass_mev=100., range_mm_to_energy=lambda r: .2 * r)
        chart = SimpleNamespace(as_metadata=lambda: {})
        axes = np.r_[np.arange(3), 5, 6]
        found = estimate(
            state, {"initial_momentum_mev_c": np.sqrt(30000.)}, chart, material,
            lambda: Information(np.eye(5), state, axes, np.ones(7)), method="test", evaluation="accepted",
            mean_loss=True
        )
        self.assertEqual(found["status"], "approximate_uncalibrated")
        self.assertEqual(found["fixed_parameters"], ["direction_u", "direction_v"])
        self.assertEqual(found["standard_errors"]["direction_u"], 0.)
        self.assertEqual(found["standard_errors"]["t0"], 1.)
        original_covariance = found["covariance"]
        shifted = publish_clock(dict(state=state.tolist(), uncertainty=found), 1024.)
        self.assertEqual(shifted["uncertainty"]["values"]["t0"], 1025.125)
        self.assertEqual(shifted["uncertainty"]["standard_errors"]["t0"], 1.)
        self.assertEqual(shifted["uncertainty"]["covariance"], original_covariance)

    def test_reporting_failure_preserves_result_schema(self):
        def bad_information():
            raise ValueError("unresolved fit information")

        result = estimate(np.zeros(7), None, None, None, bad_information, method="test", evaluation="accepted")
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["standard_errors"])
        self.assertIsNone(result["covariance"])
        self.assertIn("unresolved fit information", result["reason"])
        json.dumps(result, allow_nan=False)

    def test_joint_stop_curvature_tracks_the_gaussian_mixture(self):
        tail = SimpleNamespace(constraints=lambda point: np.array([1000.]))
        response = np.eye(3, 7)
        observed = dict(point=np.zeros(3), covariance=20. * np.eye(3))
        with patch(
            "licketyfit.physics.michel_electrons.fusion.endpoint_differential",
            return_value=(np.zeros(3), 10. * np.eye(3), response)
        ):
            info = stop_information(None, np.zeros(7), tail, observed)
        variances = np.array([30., 30. + 250.**2])
        weights = np.array([.82, .18]) / variances**1.5
        expected = np.average(1. / variances, weights=weights)
        np.testing.assert_allclose(info, expected * (response.T @ response), atol=1e-8)

    def test_joint_michel_report_uses_the_selected_covariance(self):
        fitter = SimpleNamespace(
            profile=SimpleNamespace(processes=SimpleNamespace(michel_electrons=True)),
            delayed_tail=SimpleNamespace(tail_length=0.)
        )
        hits = SimpleNamespace(pmt_id=[], charge_pe=[], time_ns=np.array([]))
        prompt = dict(exits_detector=False, t0=0.)
        prompt.update({f"{prefix}{axis}": 0. for prefix in ("endpoint_", "c") for axis in "xyz"})
        burst = {"corrected": np.zeros(3), "corrected_covariance": np.eye(3), "t_ns": 12., "n_channels": 16}
        measurement = SimpleNamespace(estimate=lambda *args, **kw: burst.copy(), cluster=lambda *args: object())
        joint = dict(joint_point=np.ones(3), joint_covariance=2. * np.eye(3))
        electron = SimpleNamespace(estimate=lambda *args: joint)
        fitted = {"status": "adjusted", "fits": {"joint_point": {"state": np.zeros(38), "estimates": {}}}}

        def report(*args, stop_information, analog):
            self.assertTrue(analog)
            stop_information(np.zeros(38))
            return {"status": "approximate_uncalibrated"}

        with (
            patch(
                "licketyfit.physics.michel_electrons.stop_update.measurement_tools_for",
                return_value=(measurement, None, electron)
            ), patch("licketyfit.physics.michel_electrons.stop_update.update_endpoint",
                     return_value=fitted), patch("licketyfit.physics.michel_electrons.fusion.stop_information") as
            local, patch("licketyfit.inference.uncertainty.from_correlated", side_effect=report)
        ):
            result = updater(fitter,
                             hits)(SimpleNamespace(evaluator=None), np.zeros(38), prompt, None, information=object())
        self.assertEqual(result["uncertainty"]["status"], "approximate_uncalibrated")
        np.testing.assert_array_equal(local.call_args.args[-1]["covariance"], joint["joint_covariance"])

if __name__ == "__main__":
    unittest.main()
