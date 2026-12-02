"""Check WCTE truth crossings and the post-fit event join."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from licketyfit.detectors.volume import ConvexDetectorVolume
from licketyfit.detectors.wcte.segments import ActiveWaterSegments
from licketyfit_fast.runtime_wcte.truth import TruthSource, read_truth, track_truth

def water_volume(dome=False):
    geometry = dict(
        locations=np.empty((0, 3)), inward_axes=np.empty((0, 3)), axis_lo=np.full(3, -10.0), axis_hi=np.full(3, 10.0),
        boundary_model="wcte_prism", prism_n_sides=4, prism_apothem_mm=10.0
    )
    if dome:
        geometry.update(
            exclusion_centres_mm=np.zeros((1, 3)), exclusion_axes=np.array([[0.0, 0.0, 1.0]]),
            exclusion_slots=np.array([4]), exclusion_radius_mm=3.0, exclusion_cap_cut_mm=0.0
        )
    return ConvexDetectorVolume(**geometry)

def step(event, track, number, begin_z, end_z, start_ke, end_ke, *, parent=0):
    return dict(
        evt=event, trk=track, parent=parent, pdg=13, step=number, x_cm=0.0, y_cm=0.0, z_cm=begin_z / 10, post_x_cm=0.0,
        post_y_cm=0.0, post_z_cm=end_z / 10, t_ns=float(number - 1), post_t_ns=float(number), ke_MeV=start_ke,
        post_ke_MeV=end_ke
    )

def columns(*rows):
    return {name: np.array([row[name] for row in rows]) for name in rows[0]}

class WCTETruthTests(unittest.TestCase):
    def test_single_step_crosses_both_boundaries(self):
        steps = columns(step(0, 1, 1, -20, 20, 1000, 900))
        for prefix, vector in (("", (0.0, 0.0, 1.0)), ("post_", (0.6, 0.0, 0.8))):
            steps.update({prefix + "dir_" + axis: np.array([value]) for axis, value in zip("xyz", vector)})
        source = TruthSource(Path("unused.root"), "AllSecondaries", 0, (0.0, 0.0, 0.0), None)
        record = track_truth([steps], ActiveWaterSegments(water_volume()), source)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["active_water_length_mm"], 20.0)
        for name, fraction, z, energy in (("entry", 0.25, -10, 975), ("exit", 0.75, 10, 925)):
            point = record[name]
            self.assertEqual(point["position_mm"], [0.0, 0.0, z])
            self.assertEqual(point["time_ns"], fraction)
            self.assertEqual(point["kinetic_energy_mev"], energy)
            self.assertAlmostEqual(np.linalg.norm(point["direction"]), 1.0)
            self.assertGreater(point["momentum_mev_c"], energy)
            self.assertEqual(point["step_fraction"], fraction)
        self.assertGreater(record["exit"]["direction"][0], record["entry"]["direction"][0])

    def test_dome_breaks_the_first_water_passage(self):
        volume = water_volume(dome=True)
        path = ActiveWaterSegments(volume)
        start = np.array([[-12.0, 0.0, 1.0]])
        end = np.array([[12.0, 0.0, 1.0]])
        entry, exit_boundary, length = path.first_passage(start, end)
        self.assertAlmostEqual(entry[1] * 24 - 12, -10)
        expected = volume.ray_exit_hit(np.array([-6.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
        self.assertEqual(expected.surface_kind, "mpmt_dome")
        self.assertAlmostEqual(exit_boundary[1] * 24 - 12, expected.point_mm[0])
        self.assertAlmostEqual(length, expected.point_mm[0] + 10)
        inside_entry, inside_exit, _ = path.first_passage(np.array([[-5.0, 0.0, 1.0]]), end)
        self.assertIsNone(inside_entry)
        self.assertIsNotNone(inside_exit)

    @unittest.skipUnless(importlib.util.find_spec("uproot"), "ROOT join requires uproot")
    def test_join_preserves_event_identity_and_digit_order(self):
        import uproot

        with TemporaryDirectory() as work:
            directory = Path(work)
            truth_file, digits = directory / "truth.root", directory / "digits.npz"
            rows = columns(
                step(11, 1, 2, 0, 20, 950, 900), step(21, 2, 1, -30, 30, 520, 440),
                step(11, 9, 1, 2, 4, 5, 4, parent=1), step(31, 1, 1, 0, 2, 232, 0), step(21, 1, 1, -20, 20, 1000, 900),
                step(11, 1, 1, -20, 0, 1000, 950), step(41, 9, 1, 0, 4, 5, 4, parent=1)
            )
            with uproot.recreate(truth_file) as store:
                store.mktree("AllSecondaries", {name: values.dtype for name, values in rows.items()}).extend(rows)
            np.savez(digits, digi_hit_pmt=np.zeros((5, 1), dtype=int), event_id=[20, 40, 10, 30, 50])
            indices = [2, 0, 3, 1, 4]
            source = TruthSource(truth_file, "AllSecondaries", 1, (0.0, 0.0, 0.0), None)
            joined = read_truth(digits, indices, source=source, layout=SimpleNamespace(water=water_volume()))
            self.assertEqual(list(joined), indices)
            truth = list(joined.values())
            self.assertEqual([row["root_event_id"] for row in truth], [11, 21, 31, 41, 51])
            self.assertEqual([row["status"] for row in truth],
                             ["ok", "ambiguous_primary", "ok", "no_primary", "event_missing"])
            self.assertEqual(truth[0]["entry"]["direction_source"], "step_chord")
            self.assertEqual(truth[0]["exit"]["kinetic_energy_mev"], 925.0)
            self.assertIsNone(truth[2]["entry"])
            self.assertIsNone(truth[2]["exit"])
            self.assertEqual(truth[2]["primary_end"]["kinetic_energy_mev"], 0.0)

if __name__ == "__main__":
    unittest.main()
