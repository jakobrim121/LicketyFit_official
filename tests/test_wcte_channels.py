"""Regression checks for authoritative active channels and both WCSim mappings."""

from importlib.util import find_spec
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from licketyfit.detectors.layout import DetectorLayout
from licketyfit.io.hits import ChannelMapping
from licketyfit_fast.paths import CORE, ROOT
from licketyfit_fast.real_data import apply_good_pmts
from licketyfit_fast.runtime_wcte.selection import collaboration_tools, root_good_pmts

class WCTEChannels(unittest.TestCase):
    def test_finds_analysis_tools_in_submodule_checkout(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = root / "analysis_tools" / "analysis_tools"
            package.mkdir(parents=True)
            (package / "data_loader.py").write_text("class DataLoader: pass\n")
            (package / "beam_selection.py").write_text("class BeamSelection: pass\n")
            with patch("licketyfit_fast.runtime_wcte.selection.ROOT", root), patch.dict("sys.modules"):
                loader, selector = collaboration_tools(None)
            self.assertEqual(loader.__name__, "DataLoader")
            self.assertEqual(selector.__name__, "BeamSelection")

    def test_wcsim_tube_153_changes_module(self):
        directories = (CORE / "data/detectors", ROOT / "calibration/wcte_no_cds/detectors")
        for path, count, geometry_id in zip(directories, (1843, 2014), (4600, 4500)):
            layout = DetectorLayout.load(path / "wcte_simulation.npz", detector="WCTE")
            mapping = ChannelMapping.from_wcsim_file(path / "wcte_mapping.txt", layout.geometry_id, id_offset=1)
            self.assertEqual(len(mapping.raw_to_channel), count)
            self.assertEqual(layout.geometry_id[mapping.raw_to_channel[153]], geometry_id)
            self.assertEqual(len(layout.water.exclusion_slots), count // 19)

    def test_root_mask_can_add_calibrated_receivers(self):
        original = ROOT / "calibration/run2079/detectors"
        before = DetectorLayout.load(original / "wcte_est_simulation.npz", detector="WCTE")
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            shutil.copytree(original, directory / "detectors")
            # 415 is surveyed and was inactive in the frozen run-2079 mask.
            requested = np.r_[before.geometry_id[1:], 415]
            fitted = apply_good_pmts(directory, requested, use_bundled_survey=True)
            np.testing.assert_array_equal(fitted.geometry_id, np.sort(requested))
            np.testing.assert_array_equal(fitted.water.exclusion_slots, before.water.exclusion_slots)
            with np.load(directory / "detectors/real_primary_geometry.npz") as primary:
                np.testing.assert_array_equal(primary["geometry_id"], fitted.geometry_id)
                rows = np.searchsorted(fitted.geometry_id, before.geometry_id[1:])
                with np.load(original / "real_primary_geometry.npz") as old:
                    np.testing.assert_array_equal(primary["sphere_center_mm"][rows], old["sphere_center_mm"][1:])

    @unittest.skipUnless(find_spec("uproot") and find_spec("awkward"), "WCTE ROOT dependencies are optional")
    def test_split_root_mask_reads_payload_instead_of_counters(self):
        import awkward as ak
        import uproot

        with TemporaryDirectory() as temporary:
            file = Path(temporary) / "mask.root"
            with uproot.recreate(file) as root:
                root.mktree(
                    "Configuration", {
                        "good_wcte_pmts_slot": "var * int64",
                        "good_wcte_pmts_position": "var * int64"
                    }
                )
                root["Configuration"].extend({
                    "good_wcte_pmts_slot": ak.Array([[1, 2, 27]]),
                    "good_wcte_pmts_position": ak.Array([[18, 4, 0]])
                })
            with uproot.open(file) as root:
                np.testing.assert_array_equal(root_good_pmts(root["Configuration"]), [118, 204, 2700])

if __name__ == "__main__":
    unittest.main()
