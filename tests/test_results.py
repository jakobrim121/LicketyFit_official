"""Keep the public batch document compact, ordered and tied to the final fit."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from licketyfit_fast.results import event_record, write_results

def fitted_row():
    estimates = dict(
        x0=1.234567890123, y0=2., z0=3., cx=0., cy=0., cz=1., t0=4., initial_momentum_mev_c=350.,
        initial_kinetic_energy_mev=260., visible_length=1000., full_range=1200., track_topology="internal_exit",
        energy_reference="initial_particle_at_fitted_vertex", endpoint_x=1.
    )
    fit = dict(
        estimates=estimates, posterior_nll=42., score_scope="charge_time",
        optimizer=dict(method="BOBYQA", objective_evaluations=25), coefficients_mean=[1., 2., 3., 4.],
        uncertainty=dict(status="approximate_uncalibrated"), trace=[{}]
    )
    return dict(index=5, source_event_id=91, root_entry_index=90, status="complete", fit=fit)

class ResultsTests(unittest.TestCase):
    def test_default_and_optional_records(self):
        row = fitted_row()
        base = event_record(row)
        self.assertEqual(set(base["fit"]), {"estimates", "track", "quality"})
        self.assertEqual(base["fit"]["estimates"]["x0"], row["fit"]["estimates"]["x0"])
        self.assertNotIn("endpoint_x", base["fit"]["estimates"])
        self.assertEqual(base["fit"]["quality"]["optimizer"]["objective_evaluations"], 25)
        truth = dict(status="ok", entry=None, exit=dict(position_mm=[0., 0., 4.]))
        options = event_record(row, uncertainty=True, mcs=True, truth=truth)
        self.assertEqual(options["fit"]["mcs"]["coefficients"], [[1., 2.], [3., 4.]])
        self.assertEqual(options["fit"]["mcs"]["transverse_axes"], [[1., 0., 0.], [0., 1., 0.]])
        self.assertEqual(options["fit"]["uncertainty"], row["fit"]["uncertainty"])
        self.assertEqual(options["truth"], truth)
        self.assertEqual(event_record(row, mcs=True, mcs_enabled=False)["fit"]["mcs"], {"status": "disabled"})

        failed = event_record(
            dict(index=1, status="failed", error="Traceback\nValueError: No prompt hits"), source_event_id=44
        )
        self.assertEqual(failed, dict(index=1, source_event_id=44, status="failed", error="ValueError: No prompt hits"))
        with TemporaryDirectory() as directory:
            output = Path(directory) / "results.json"
            write_results(output, dict(detector="WCTE"), dict(requested=2), iter((options, failed)))
            result = json.loads(output.read_text())
            self.assertEqual(result["events"], [options, failed])
            self.assertEqual(list(output.parent.iterdir()), [output])

    def test_iwcd_quality_follows_returned_stage(self):
        row = fitted_row()
        fit = row["fit"]
        fit.pop("optimizer")
        fit.update(posterior_nll=None, prompt_fit=dict(posterior_nll=42.))
        quality = event_record(row)["fit"]["quality"]
        self.assertIsNone(quality["posterior_nll"])
        self.assertEqual(quality["optimizer"]["method"], "analytic_stop_update")
        fit["wall_refinement"] = dict(status="refined", joint_nll=43., trace=[{}])
        quality = event_record(row)["fit"]["quality"]
        self.assertEqual(quality["posterior_nll"], 43.)
        self.assertEqual(quality["optimizer"]["iterations"], 1)

if __name__ == "__main__":
    unittest.main()
